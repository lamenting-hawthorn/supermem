"""End-to-end LongMemEval-S QA + Judge Runner for Supermem.

Evaluates Supermem's real retrieval pipeline (``DatabaseManager`` +
``SqliteGraphStore`` + ``SqliteVecManager`` + ``HybridRetriever``) paired with
:class:`supermem.retrieval.verifier.AnswerabilityVerifier` and an official
LongMemEval-style LLM judge.

Supports:
- Both raw LongMemEval JSON/JSONL (``longmemeval_s_cleaned.json``) and
  converted BM-0 dataset directories (``benchmarks/datasets/longmemeval-full``)
- Line-by-line JSONL checkpointing & ``--resume``
- ``--predict-only`` and ``--evaluate-only`` decoupled stages
- Per-question-type E2E QA accuracy (including ``_abs`` abstention separately),
  context token stats, and retrieval R@5 / R@10 in separate labeled columns.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import statistics
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

# Silence supermem structlog noise during benchmark runs before importing supermem.
os.environ.setdefault("SUPERMEM_LOG_LEVEL", "ERROR")

import httpx

import supermem.config as _config
from benchmarks.adapters.longmemeval_convert import (
    haystack_epoch,
    parse_epoch,
    render_one_session_md,
    session_epoch,
)
from supermem.indexer.vault import VaultIndexer
from supermem.retrieval.hybrid import HybridRetriever
from supermem.retrieval.verifier import (
    DEFAULT_ABSTENTION_ANSWER,
    AnswerabilityVerifier,
    OpenAICompatibleVerifier,
    format_observations_context,
    verify_retrieval,
)
from supermem.storage.database import DatabaseManager
from supermem.storage.graph import SqliteGraphStore
from supermem.storage.vector_factory import create_vector_manager

LONGMEMEVAL_TYPES: tuple[str, ...] = (
    "knowledge-update",
    "multi-session",
    "single-session-assistant",
    "single-session-preference",
    "single-session-user",
    "temporal-reasoning",
    "abstention",
)

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def silence_benchmark_logging() -> None:
    """Silence stdlib/structlog output below ERROR during benchmark runs."""
    logging.getLogger().setLevel(logging.ERROR)
    logging.getLogger("supermem").setLevel(logging.ERROR)
    logging.getLogger("httpx").setLevel(logging.ERROR)


@dataclass(frozen=True, slots=True)
class E2EQuestion:
    """Normalized LongMemEval question record for E2E retrieval + QA."""

    question_id: str
    question_type: str
    is_abstention: bool
    question: str
    gold_answer: str
    question_date: str | None
    as_of: float | None
    answer_session_ids: tuple[str, ...]
    sessions: tuple[tuple[str, str, float | None], ...] = ()
    dataset_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class JudgeOutput:
    """Result from judging a single hypothesis against a gold answer."""

    correct: bool
    raw_response: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


JudgeCallable = Callable[[dict[str, Any]], Awaitable[JudgeOutput]]


def _resolve_api_config(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    answer_model: str | None = None,
    judge_model: str | None = None,
) -> tuple[str, str, str, str]:
    """Resolve OpenRouter/OpenAI endpoint, key, answer model, and judge model."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    resolved_key = api_key if api_key is not None else (openrouter_key or openai_key)
    use_openrouter = bool(
        openrouter_key and (api_key is None or api_key == openrouter_key)
    )
    if base_url:
        resolved_url = base_url.rstrip("/")
        use_openrouter = "openrouter.ai" in resolved_url
    elif use_openrouter:
        resolved_url = os.getenv(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ).rstrip("/")
    else:
        resolved_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip(
            "/"
        )

    default_answer = "openai/gpt-4.1-mini" if use_openrouter else "gpt-4o-mini"
    default_judge = "openai/gpt-4o" if use_openrouter else "gpt-4o"
    return (
        resolved_url,
        resolved_key,
        answer_model or default_answer,
        judge_model or default_judge,
    )


def _matches_type_filter(q: E2EQuestion, allowed: set[str] | None) -> bool:
    if not allowed:
        return True
    if q.question_type in allowed:
        return True
    if q.is_abstention and ("_abs" in allowed or "abstention" in allowed):
        return True
    return False


def _load_raw_longmemeval(input_path: Path) -> list[E2EQuestion]:
    text = input_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]

    questions: list[E2EQuestion] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        qid = str(rec.get("question_id") or "").strip()
        question = str(rec.get("question") or "").strip()
        if not qid or not question:
            continue
        qtype = str(rec.get("question_type") or "unknown").strip()
        is_abs = qid.endswith("_abs") or qtype == "abstention"
        raw_ans = rec.get("answer")
        gold_answer = "" if raw_ans is None else str(raw_ans).strip()
        qdate = rec.get("question_date")
        qdate_str = str(qdate).strip() if qdate is not None else None
        as_of = parse_epoch(qdate_str)
        fallback_epoch = haystack_epoch(rec) or as_of

        raw_sessions = rec.get("haystack_sessions") or []
        raw_ids = rec.get("haystack_session_ids") or [
            f"session-{i}" for i in range(len(raw_sessions))
        ]
        sessions: list[tuple[str, str, float | None]] = []
        for idx, sess in enumerate(raw_sessions):
            sid = str(raw_ids[idx]) if idx < len(raw_ids) else f"session-{idx}"
            obs_epoch = session_epoch(rec, idx, fallback_epoch)
            md = render_one_session_md(
                sess if isinstance(sess, list) else [], obs_epoch
            )
            sessions.append((sid, md, obs_epoch))

        ans_sids = tuple(
            str(sid) for sid in (rec.get("answer_session_ids") or []) if sid is not None
        )
        questions.append(
            E2EQuestion(
                question_id=qid,
                question_type="abstention" if is_abs else qtype,
                is_abstention=is_abs,
                question=question,
                gold_answer=gold_answer,
                question_date=qdate_str,
                as_of=as_of,
                answer_session_ids=ans_sids,
                sessions=tuple(sessions),
                dataset_dir=None,
            )
        )
    return questions


def _load_converted_dataset(dataset_dir: Path) -> list[E2EQuestion]:
    dataset_file = dataset_dir / "dataset.jsonl"
    if not dataset_file.is_file():
        raise FileNotFoundError(f"dataset.jsonl not found in {dataset_dir}")

    questions: list[E2EQuestion] = []
    for raw_line in dataset_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        qid = str(rec.get("query_id") or "").strip()
        question = str(rec.get("query") or "").strip()
        if not qid or not question:
            continue
        expected = rec.get("expected") or {}
        qtype = str(expected.get("question_type") or "unknown").strip()
        is_abs = (
            bool(expected.get("expect_empty"))
            or qid.endswith("_abs")
            or qtype == "abstention"
        )
        raw_ans = expected.get("answer")
        if raw_ans is not None:
            gold_answer = str(raw_ans).strip()
        else:
            needles = expected.get("must_include") or []
            gold_answer = " ".join(str(n) for n in needles)

        tb = rec.get("temporal_bound")
        as_of: float | None = None
        if isinstance(tb, dict) and tb.get("as_of") is not None:
            as_of = float(tb["as_of"])
        qdate_str = (
            datetime.fromtimestamp(as_of, tz=timezone.utc).strftime("%Y-%m-%d")
            if as_of is not None
            else None
        )
        source_uris = expected.get("source_uris")
        if isinstance(source_uris, list) and source_uris:
            ans_sids = tuple(str(u) for u in source_uris)
        elif expected.get("source_uri"):
            ans_sids = (str(expected["source_uri"]),)
        else:
            ans_sids = ()

        questions.append(
            E2EQuestion(
                question_id=qid,
                question_type="abstention" if is_abs else qtype,
                is_abstention=is_abs,
                question=question,
                gold_answer=gold_answer,
                question_date=qdate_str,
                as_of=as_of,
                answer_session_ids=ans_sids,
                sessions=(),
                dataset_dir=dataset_dir,
            )
        )
    return questions


def load_questions(
    input_path: Path,
    *,
    limit: int | None = None,
    question_types: set[str] | None = None,
) -> list[E2EQuestion]:
    """Load LongMemEval questions from either a raw JSON/JSONL file or a converted dir."""
    if input_path.is_dir():
        questions = _load_converted_dataset(input_path)
    elif input_path.is_file():
        questions = _load_raw_longmemeval(input_path)
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    filtered = [q for q in questions if _matches_type_filter(q, question_types)]
    if limit is not None:
        return filtered[:limit]
    return filtered


def session_recall_at_k(
    retrieved_ids: list[str],
    gold_ids: tuple[str, ...],
    k: int,
) -> float | None:
    """Fraction of gold answer sessions retrieved in top-k (None if no gold IDs)."""
    if not gold_ids:
        return None
    top_set = set(retrieved_ids[:k])
    hits = sum(1 for gid in gold_ids if gid in top_set)
    return hits / len(gold_ids)


def build_judge_messages(prediction: dict[str, Any]) -> list[dict[str, str]]:
    """Build official LongMemEval-style judge prompt messages."""
    question = str(prediction.get("question") or "")
    gold_answer = str(prediction.get("gold_answer") or "")
    hypothesis = str(prediction.get("hypothesis") or "")
    qtype = str(prediction.get("question_type") or "")
    is_abs = bool(prediction.get("is_abstention"))

    if is_abs:
        system = (
            "You are an impartial LongMemEval evaluator grading an UNANSWERABLE "
            "(abstention) question. The correct behavior is for the model response "
            "to explicitly abstain or state that the information is not available / "
            "not mentioned in memory. If the model guesses or fabricates an answer, "
            "it is INCORRECT. Answer only 'yes' (correctly abstained) or 'no' "
            "(hallucinated or answered instead of abstaining)."
        )
        user = (
            f"Question: {question}\n"
            f"Model Response: {hypothesis}\n\n"
            "Did the model correctly abstain by stating the information is not "
            "available in memory? Answer 'yes' or 'no'."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    rubric = ""
    if qtype == "single-session-preference":
        rubric = (
            "This is a user-preference question. Mark 'yes' if the response "
            "correctly reflects or follows the user's stated preference in the "
            "gold answer, even if phrased differently."
        )
    elif qtype == "knowledge-update":
        rubric = (
            "This is a knowledge-update question. Mark 'yes' if the response "
            "contains the latest updated answer matching the gold answer (mentioning "
            "the older superseded value as context is acceptable)."
        )
    elif qtype == "temporal-reasoning":
        rubric = (
            "This is a temporal-reasoning question. Mark 'yes' if the response "
            "matches the gold answer's date, order, or duration (minor phrasing "
            "differences are fine, but the factual answer must match)."
        )
    else:
        rubric = (
            "Mark 'yes' if the model response contains the correct answer equivalent "
            "to the gold answer (paraphrases are fine). Mark 'no' if it is wrong, "
            "contradictory, misses key required facts, or abstains when answerable."
        )

    system = (
        "You are an impartial LongMemEval QA evaluator. Compare the model response "
        f"against the gold answer. {rubric} Answer with 'yes' or 'no' only."
    )
    user = (
        f"Question: {question}\n"
        f"Gold Answer: {gold_answer}\n"
        f"Model Response: {hypothesis}\n\n"
        "Is the model response correct? Answer 'yes' or 'no'."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_judge_verdict(text: str) -> bool:
    """Pure-Python parser for yes/no or JSON judge verdicts (fail-closed)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False

    fence = _CODE_FENCE_RE.match(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    # Handle JSON verdicts such as {"verdict": "yes"} or {"correct": true}
    if cleaned.startswith("{"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                for key in ("correct", "verdict", "answer", "label", "result"):
                    if key in obj:
                        val = obj[key]
                        if isinstance(val, bool):
                            return val
                        if isinstance(val, str):
                            return parse_judge_verdict(val)
        except json.JSONDecodeError:
            pass

    lower = cleaned.lower()
    # Explicit prefix check: "yes", "yes.", "yes, ...", "no", "no."
    first_word_match = re.match(r"^(yes|no)\b", lower)
    if first_word_match:
        return first_word_match.group(1) == "yes"

    # Pattern like "verdict: yes" or "answer: no"
    kv_match = re.search(
        r"\b(?:verdict|answer|correct|judgment)\s*[:=]\s*(yes|no|true|false)\b", lower
    )
    if kv_match:
        return kv_match.group(1) in ("yes", "true")

    # Standalone yes/no only if unambiguous
    has_yes = bool(re.search(r"\byes\b", lower))
    has_no = bool(re.search(r"\bno\b", lower))
    if has_yes and not has_no:
        return True
    return False


class OpenAICompatibleJudge:
    """Async HTTP LLM judge for LongMemEval-style answer grading."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 120.0,
        extra_headers: dict[str, str] | None = None,
        max_retries: int = 3,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        from supermem.retrieval.verifier import default_provider_headers

        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout_s = float(timeout_s)
        self._max_retries = max(1, int(max_retries))
        self._extra_headers = default_provider_headers(
            self._base_url, extra_headers=extra_headers
        )
        self._client = client

    async def __call__(self, prediction: dict[str, Any]) -> JudgeOutput:
        messages = build_judge_messages(prediction)
        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 512,
        }
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            **self._extra_headers,
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        url = f"{self._base_url}/chat/completions"
        response: httpx.Response | None = None
        for attempt in range(self._max_retries):
            try:
                if self._client is not None:
                    response = await self._client.post(
                        url, json=payload, headers=headers, timeout=self._timeout_s
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                        response = await client.post(url, json=payload, headers=headers)
                if (
                    response.status_code in (429, 500, 502, 503, 504)
                    and attempt + 1 < self._max_retries
                ):
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                break
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt + 1 < self._max_retries:
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                raise
        assert response is not None

        if response.is_error:
            detail = (response.text or "").strip()[:300]
            raise httpx.HTTPStatusError(
                f"Judge HTTP {response.status_code} from {url}: {detail}",
                request=response.request,
                response=response,
            )
        body = response.json()
        choices = body.get("choices") or []
        raw_content = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg, dict):
                raw_content = str(msg.get("content") or "")

        usage = body.get("usage") or {}
        return JudgeOutput(
            correct=parse_judge_verdict(raw_content),
            raw_response=raw_content.strip(),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )


_CHUNK_EMBED_CACHE: dict[str, list[float]] = {}
_SHARED_EMBEDDER: tuple[dict[str, Any], Any] | None = None


class _CachedEmbedder:
    """Content-hash chunk embedding cache shared across per-question workspaces."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def __call__(self, texts: list[str]) -> list[list[float]]:
        import hashlib

        keys = [
            hashlib.blake2b(t.encode("utf-8"), digest_size=16).hexdigest()
            for t in texts
        ]
        missing = [i for i, k in enumerate(keys) if k not in _CHUNK_EMBED_CACHE]
        if missing:
            vecs = self._fn([texts[i] for i in missing])
            for idx, vec in zip(missing, vecs):
                _CHUNK_EMBED_CACHE[keys[idx]] = vec
        return [_CHUNK_EMBED_CACHE[k] for k in keys]

    def query_embed(self, texts: list[str]) -> list[list[float]]:
        qfn = getattr(self._fn, "query_embed", self._fn)
        return qfn(texts)


def _get_cached_embedder() -> tuple[dict[str, Any], Any] | None:
    global _SHARED_EMBEDDER
    if _SHARED_EMBEDDER is not None:
        return _SHARED_EMBEDDER
    from supermem.storage.embedding import get_embedder

    resolved = get_embedder()
    if resolved is None:
        return None
    ident, raw_fn = resolved
    _SHARED_EMBEDDER = (ident, _CachedEmbedder(raw_fn))
    return _SHARED_EMBEDDER


def _create_vector_store(workspace: Path, *, enable_vector: bool) -> Any | None:
    if not enable_vector:
        return None
    os.environ["SUPERMEM_VECTOR"] = "true"
    os.environ.setdefault("SUPERMEM_VECTOR_MAX_DISTANCE", "0.55")
    setattr(_config, "SUPERMEM_VECTOR", True)
    setattr(_config, "SUPERMEM_VECTOR_MAX_DISTANCE", 0.55)
    try:
        import supermem.storage.vector_sqlite as _vs_mod

        setattr(_vs_mod, "SUPERMEM_VECTOR", True)
        setattr(_vs_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", 0.55)
    except ImportError:
        _vs_mod = None
    _config.SUPERMEM_VECTORS_PATH = workspace / "vectors.db"
    try:
        cached = _get_cached_embedder()
        if cached is not None and _vs_mod is not None:
            vec = _vs_mod.SqliteVecManager(
                db_path=workspace / "vectors.db", embedder=cached
            )
        else:
            vec = create_vector_manager()
        vec.init()
        if getattr(vec, "available", False):
            return vec
    except Exception:
        return None
    return None


async def _retrieve_for_raw_question(
    q: E2EQuestion,
    *,
    top_k: int,
    enable_vector: bool,
) -> tuple[
    HybridRetriever,
    Any,
    list[dict[str, Any]],
    list[str],
    DatabaseManager,
    tempfile.TemporaryDirectory[str],
]:
    """Index a single raw LongMemEval question's haystack sessions and run HybridRetriever."""
    from supermem.capture.relative_dates import resolve_relative_dates

    tmpdir = tempfile.TemporaryDirectory(prefix="supermem_lme_")
    workspace = Path(tmpdir.name)
    entities = workspace / "entities"
    entities.mkdir(parents=True, exist_ok=True)

    source_to_sid: dict[str, str] = {}
    epochs_by_entity: list[tuple[str, float]] = []
    sess_epochs: list[float] = []
    for idx, (sid, md_text, obs_epoch) in enumerate(q.sessions):
        fname = f"sess-{idx}.md"
        fpath = entities / fname
        # Ground relative dates to the session timestamp BEFORE VaultIndexer.walk()
        # so both FTS5 observations and vector chunks carry session-grounded dates.
        grounded = (
            resolve_relative_dates(md_text, obs_epoch)
            if obs_epoch is not None
            else md_text
        )
        fpath.write_text(grounded, encoding="utf-8")
        if obs_epoch is not None:
            os.utime(fpath, (obs_epoch, obs_epoch))
            sess_epochs.append(obs_epoch)
        entity_key = f"entities/sess-{idx}"
        source_to_sid[entity_key] = sid
        if obs_epoch is not None:
            epochs_by_entity.append((entity_key, obs_epoch))

    db = DatabaseManager(workspace / "bench.db")
    await db.init()
    graph = SqliteGraphStore(db)
    graph.init()
    vector = _create_vector_store(workspace, enable_vector=enable_vector)

    indexer = VaultIndexer(db, graph, vector=vector, vault_path=workspace)
    await indexer.walk()
    for entity_key, obs_epoch in epochs_by_entity:
        await db.set_observed_at_for_source(entity_key, obs_epoch)

    retriever = HybridRetriever(db=db, graph=graph, vector=vector)
    k_search = max(top_k, 10)
    search_kwargs: dict[str, Any] = {"tier_limit": 3, "limit": k_search}
    all_ts = [ts for ts in [q.as_of, *sess_epochs] if ts is not None]
    if all_ts:
        search_kwargs["as_of"] = max(all_ts)
    result = await retriever.search(q.question, **search_kwargs)

    rows = await retriever.get_observations(result.obs_ids)
    by_id = {row["id"]: row for row in rows if "id" in row}
    ordered_obs = [by_id[oid] for oid in result.obs_ids if oid in by_id]
    retrieved_sids = [
        source_to_sid.get(
            str(obs.get("source_id") or ""), str(obs.get("source_id") or "")
        )
        for obs in ordered_obs
    ]
    return retriever, result, ordered_obs, retrieved_sids, db, tmpdir


class _ConvertedCorpusHandle:
    """Shared indexed workspace for a converted dataset directory."""

    def __init__(self, dataset_dir: Path, *, enable_vector: bool) -> None:
        self._dataset_dir = dataset_dir
        self._enable_vector = enable_vector
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._db: DatabaseManager | None = None
        self.retriever: HybridRetriever | None = None

    async def __aenter__(self) -> _ConvertedCorpusHandle:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="supermem_lme_dir_")
        workspace = Path(self._tmpdir.name)
        entities = workspace / "entities"
        entities.mkdir(parents=True, exist_ok=True)
        sources = self._dataset_dir / "sources"
        frontmatter_re = re.compile(r"^---\s*\nobserved_at:\s*([0-9.]+)\s*\n---\s*\n")
        epochs: list[tuple[str, float]] = []
        for md in sorted(sources.glob("*.md")):
            text = md.read_text(encoding="utf-8")
            (entities / md.name).write_text(text, encoding="utf-8")
            m = frontmatter_re.match(text)
            if m:
                epochs.append((f"entities/{md.stem}", float(m.group(1))))

        self._db = DatabaseManager(workspace / "bench.db")
        await self._db.init()
        graph = SqliteGraphStore(self._db)
        graph.init()
        vector = _create_vector_store(workspace, enable_vector=self._enable_vector)
        indexer = VaultIndexer(self._db, graph, vector=vector, vault_path=workspace)
        await indexer.walk()
        for entity_key, obs_epoch in epochs:
            await self._db.set_observed_at_for_source(entity_key, obs_epoch)
        self.retriever = HybridRetriever(db=self._db, graph=graph, vector=vector)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    records: dict[str, dict[str, Any]] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        qid = obj.get("question_id")
        if isinstance(qid, str) and qid:
            records[qid] = obj
    return records


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


async def run_predictions(
    questions: list[E2EQuestion],
    *,
    out_dir: Path,
    verifier: AnswerabilityVerifier,
    top_k: int = 5,
    concurrency: int = 4,
    resume: bool = True,
    enable_vector: bool = True,
) -> list[dict[str, Any]]:
    """Run Supermem retrieval + verifier reader with streaming JSONL checkpointing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if resume and pred_path.is_file():
        existing = _load_jsonl_by_id(pred_path)
    elif not resume and pred_path.is_file():
        pred_path.unlink()

    pending = [q for q in questions if q.question_id not in existing]
    if not pending:
        return [existing[q.question_id] for q in questions if q.question_id in existing]

    retrieval_lock = asyncio.Lock()
    api_sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()
    results_by_id: dict[str, dict[str, Any]] = dict(existing)

    shared_dir = pending[0].dataset_dir if pending[0].dataset_dir is not None else None
    corpus_cm: _ConvertedCorpusHandle | None = (
        _ConvertedCorpusHandle(shared_dir, enable_vector=enable_vector)
        if shared_dir is not None
        else None
    )

    async def _process_one(
        q: E2EQuestion, corpus: _ConvertedCorpusHandle | None
    ) -> None:
        # Serialize local SQLite/vault retrieval; run LLM API calls concurrently.
        async with retrieval_lock:
            if corpus is not None:
                assert corpus.retriever is not None
                k_search = max(top_k, 10)
                search_kwargs: dict[str, Any] = {"tier_limit": 3, "limit": k_search}
                if q.as_of is not None:
                    search_kwargs["as_of"] = q.as_of
                res = await corpus.retriever.search(q.question, **search_kwargs)
                rows = await corpus.retriever.get_observations(res.obs_ids)
                by_id = {row["id"]: row for row in rows if "id" in row}
                ordered_obs = [by_id[oid] for oid in res.obs_ids if oid in by_id]
                retrieved_sids = [
                    f"{obs['source_id']}.md" if obs.get("source_id") else ""
                    for obs in ordered_obs
                ]
                reader_obs = ordered_obs[:top_k]
                confidence = res.metadata.get("confidence")
                top_res = res
                top_retriever = corpus.retriever
                db_to_close = None
                tmpdir_to_clean = None
            else:
                (
                    top_retriever,
                    top_res,
                    ordered_obs,
                    retrieved_sids,
                    db_to_close,
                    tmpdir_to_clean,
                ) = await _retrieve_for_raw_question(
                    q, top_k=top_k, enable_vector=enable_vector
                )
                reader_obs = ordered_obs[:top_k]
                confidence = top_res.metadata.get("confidence")

        try:
            async with api_sem:
                if corpus is not None:
                    v_res = await verify_retrieval(
                        top_retriever,
                        q.question,
                        top_res,
                        verifier,
                        question_date=q.question_date,
                        limit=top_k,
                    )
                else:
                    v_res = await verifier.verify(
                        q.question,
                        reader_obs,
                        question_date=q.question_date,
                        confidence=confidence if isinstance(confidence, dict) else None,
                    )
        finally:
            if db_to_close is not None:
                await db_to_close.close()
            if tmpdir_to_clean is not None:
                tmpdir_to_clean.cleanup()

        context_text = format_observations_context(reader_obs)
        hypothesis = (
            v_res.answer
            if v_res.answer is not None
            else (DEFAULT_ABSTENTION_ANSWER if not v_res.answerable else "")
        )
        record = {
            "question_id": q.question_id,
            "question_type": q.question_type,
            "is_abstention": q.is_abstention,
            "question": q.question,
            "question_date": q.question_date,
            "gold_answer": q.gold_answer,
            "answer_session_ids": list(q.answer_session_ids),
            "retrieved_session_ids": retrieved_sids[:10],
            "r_at_5": session_recall_at_k(retrieved_sids, q.answer_session_ids, 5),
            "r_at_10": session_recall_at_k(retrieved_sids, q.answer_session_ids, 10),
            "context_chars": len(context_text),
            "approx_context_tokens": len(context_text) // 4,
            "confidence": confidence if isinstance(confidence, dict) else None,
            "answerable": v_res.answerable,
            "hypothesis": hypothesis,
            "verifier_reason": v_res.reason,
            "evidence_ids": list(v_res.evidence_ids),
            "prompt_tokens": v_res.prompt_tokens,
            "completion_tokens": v_res.completion_tokens,
        }
        async with write_lock:
            _append_jsonl(pred_path, record)
            results_by_id[q.question_id] = record

    if corpus_cm is not None:
        async with corpus_cm as corpus:
            await asyncio.gather(*(_process_one(q, corpus) for q in pending))
    else:
        await asyncio.gather(*(_process_one(q, None) for q in pending))

    return [
        results_by_id[q.question_id]
        for q in questions
        if q.question_id in results_by_id
    ]


async def run_judgments(
    predictions: list[dict[str, Any]],
    *,
    out_dir: Path,
    judge: JudgeCallable,
    concurrency: int = 4,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Score predictions with the LLM judge, streaming to judgments.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    judge_path = out_dir / "judgments.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if resume and judge_path.is_file():
        existing = _load_jsonl_by_id(judge_path)
    elif not resume and judge_path.is_file():
        judge_path.unlink()

    pending = [p for p in predictions if p["question_id"] not in existing]
    results_by_id: dict[str, dict[str, Any]] = dict(existing)

    if pending:
        api_sem = asyncio.Semaphore(max(1, concurrency))
        write_lock = asyncio.Lock()

        async def _judge_one(pred: dict[str, Any]) -> None:
            async with api_sem:
                out = await judge(pred)
            record = {
                "question_id": pred["question_id"],
                "question_type": pred["question_type"],
                "is_abstention": bool(pred.get("is_abstention")),
                "correct": bool(out.correct),
                "judge_raw": out.raw_response,
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
            }
            async with write_lock:
                _append_jsonl(judge_path, record)
                results_by_id[pred["question_id"]] = record

        await asyncio.gather(*(_judge_one(p) for p in pending))

    return [
        results_by_id[p["question_id"]]
        for p in predictions
        if p["question_id"] in results_by_id
    ]


def _mean_or_none(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def _median_or_none(values: list[float]) -> float | None:
    return round(statistics.median(values), 4) if values else None


def build_summary(
    predictions: list[dict[str, Any]],
    judgments: list[dict[str, Any]] | None,
    *,
    answer_model: str = "",
    judge_model: str = "",
) -> dict[str, Any]:
    """Build structured summary metrics keeping Retrieval and E2E QA separate."""
    judge_by_id = {j["question_id"]: j for j in (judgments or [])}
    total = len(predictions)

    approx_tokens = [float(p.get("approx_context_tokens") or 0) for p in predictions]
    prompt_tokens = [
        float(p["prompt_tokens"])
        for p in predictions
        if (p.get("prompt_tokens") or 0) > 0
    ]

    r5_all = [float(p["r_at_5"]) for p in predictions if p.get("r_at_5") is not None]
    r10_all = [float(p["r_at_10"]) for p in predictions if p.get("r_at_10") is not None]

    # Group by canonical question_type (abstention separated as its own bucket)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for p in predictions:
        bucket = (
            "abstention"
            if p.get("is_abstention")
            else str(p.get("question_type") or "unknown")
        )
        buckets.setdefault(bucket, []).append(p)

    ordered_types = list(LONGMEMEVAL_TYPES) + sorted(
        k for k in buckets if k not in LONGMEMEVAL_TYPES
    )
    by_type: dict[str, dict[str, Any]] = {}
    for qtype in ordered_types:
        items = buckets.get(qtype)
        if not items:
            continue
        r5_vals = [float(p["r_at_5"]) for p in items if p.get("r_at_5") is not None]
        r10_vals = [float(p["r_at_10"]) for p in items if p.get("r_at_10") is not None]
        judged = [
            judge_by_id[p["question_id"]]
            for p in items
            if p["question_id"] in judge_by_id
        ]
        correct = sum(1 for j in judged if j.get("correct"))
        by_type[qtype] = {
            "total": len(items),
            "judged": len(judged),
            "correct": correct if judged else None,
            "e2e_accuracy": round(correct / len(judged), 4) if judged else None,
            "retrieval_r_at_5": _mean_or_none(r5_vals),
            "retrieval_r_at_10": _mean_or_none(r10_vals),
        }

    judged_all = [
        judge_by_id[p["question_id"]]
        for p in predictions
        if p["question_id"] in judge_by_id
    ]
    total_correct = sum(1 for j in judged_all if j.get("correct"))
    answerable_judged = [j for j in judged_all if not j.get("is_abstention")]
    abs_judged = [j for j in judged_all if j.get("is_abstention")]

    return {
        "total_questions": total,
        "judged_questions": len(judged_all),
        "correct": total_correct if judged_all else None,
        "e2e_accuracy": (
            round(total_correct / len(judged_all), 4) if judged_all else None
        ),
        "answerable_total": len(answerable_judged),
        "answerable_accuracy": (
            round(
                sum(1 for j in answerable_judged if j.get("correct"))
                / len(answerable_judged),
                4,
            )
            if answerable_judged
            else None
        ),
        "abstention_total": len(abs_judged),
        "abstention_accuracy": (
            round(
                sum(1 for j in abs_judged if j.get("correct")) / len(abs_judged),
                4,
            )
            if abs_judged
            else None
        ),
        "retrieval": {
            "evaluated_questions": len(r5_all),
            "r_at_5": _mean_or_none(r5_all),
            "r_at_10": _mean_or_none(r10_all),
        },
        "context_tokens": {
            "mean_approx_tokens": _mean_or_none(approx_tokens),
            "median_approx_tokens": _median_or_none(approx_tokens),
            "mean_prompt_tokens": _mean_or_none(prompt_tokens),
            "median_prompt_tokens": _median_or_none(prompt_tokens),
        },
        "by_question_type": by_type,
        "models": {
            "answer_model": answer_model,
            "judge_model": judge_model,
        },
    }


def format_summary_table(summary: dict[str, Any]) -> str:
    """Format a human-readable summary table with separate Retrieval vs QA columns."""

    def _fmt(val: float | None) -> str:
        return f"{val * 100:6.2f}%" if val is not None else "    n/a"

    lines = [
        "",
        "LongMemEval-S End-to-End Summary",
        "=" * 78,
        f"{'Question Type':<28} {'N':>4} | {'E2E QA Acc':>10} | {'Ret R@5':>9} | {'Ret R@10':>9}",
        "-" * 78,
    ]
    for qtype, stats in summary.get("by_question_type", {}).items():
        lines.append(
            f"{qtype:<28} {stats['total']:>4} | "
            f"{_fmt(stats['e2e_accuracy']):>10} | "
            f"{_fmt(stats['retrieval_r_at_5']):>9} | "
            f"{_fmt(stats['retrieval_r_at_10']):>9}"
        )
    lines.append("-" * 78)
    ret = summary.get("retrieval", {})
    lines.append(
        f"{'OVERALL':<28} {summary['total_questions']:>4} | "
        f"{_fmt(summary['e2e_accuracy']):>10} | "
        f"{_fmt(ret.get('r_at_5')):>9} | "
        f"{_fmt(ret.get('r_at_10')):>9}"
    )
    lines.append(
        f"  Answerable QA Acc : {_fmt(summary.get('answerable_accuracy'))} "
        f"(n={summary.get('answerable_total', 0)})"
    )
    lines.append(
        f"  Abstention QA Acc : {_fmt(summary.get('abstention_accuracy'))} "
        f"(n={summary.get('abstention_total', 0)})"
    )
    ctx = summary.get("context_tokens", {})
    lines.append(
        f"  Context Tokens    : approx mean={ctx.get('mean_approx_tokens')} "
        f"median={ctx.get('median_approx_tokens')} | "
        f"api prompt mean={ctx.get('mean_prompt_tokens')} "
        f"median={ctx.get('median_prompt_tokens')}"
    )
    return "\n".join(lines)


async def run_e2e(
    *,
    input_path: Path | None,
    out_dir: Path,
    limit: int | None = None,
    question_types: set[str] | None = None,
    top_k: int = 5,
    answer_model: str | None = None,
    judge_model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    predict_only: bool = False,
    evaluate_only: bool = False,
    resume: bool = True,
    concurrency: int = 4,
    enable_vector: bool = True,
    verifier: AnswerabilityVerifier | None = None,
    judge: JudgeCallable | None = None,
) -> dict[str, Any]:
    """Programmatic entry point for E2E LongMemEval evaluation."""
    silence_benchmark_logging()
    resolved_url, resolved_key, resolved_answer_model, resolved_judge_model = (
        _resolve_api_config(
            base_url=base_url,
            api_key=api_key,
            answer_model=answer_model,
            judge_model=judge_model,
        )
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    if evaluate_only:
        if not pred_path.is_file():
            raise FileNotFoundError(f"--evaluate-only requires existing {pred_path}")
        predictions = list(_load_jsonl_by_id(pred_path).values())
        if question_types:
            predictions = [
                p
                for p in predictions
                if (
                    p.get("question_type") in question_types
                    or (
                        p.get("is_abstention")
                        and ("_abs" in question_types or "abstention" in question_types)
                    )
                )
            ]
        if limit is not None:
            predictions = predictions[:limit]
    else:
        if input_path is None:
            raise ValueError("--input is required unless --evaluate-only is set")
        questions = load_questions(
            input_path, limit=limit, question_types=question_types
        )
        active_verifier = verifier or OpenAICompatibleVerifier(
            base_url=resolved_url,
            api_key=resolved_key,
            model=resolved_answer_model,
        )
        predictions = await run_predictions(
            questions,
            out_dir=out_dir,
            verifier=active_verifier,
            top_k=top_k,
            concurrency=concurrency,
            resume=resume,
            enable_vector=enable_vector,
        )

    judgments: list[dict[str, Any]] | None = None
    if not predict_only:
        active_judge = judge or OpenAICompatibleJudge(
            base_url=resolved_url,
            api_key=resolved_key,
            model=resolved_judge_model,
        )
        judgments = await run_judgments(
            predictions,
            out_dir=out_dir,
            judge=active_judge,
            concurrency=concurrency,
            resume=resume,
        )

    summary = build_summary(
        predictions,
        judgments,
        answer_model=resolved_answer_model,
        judge_model="" if predict_only else resolved_judge_model,
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.longmemeval_e2e",
        description="End-to-end LongMemEval-S retrieval + AnswerabilityVerifier + Judge runner.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to longmemeval_s_cleaned.json/.jsonl OR converted dataset directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Artifact output directory (predictions.jsonl, judgments.jsonl, summary.json).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of questions to run (e.g. --limit 20 for smoke test).",
    )
    parser.add_argument(
        "--question-types",
        type=str,
        default=None,
        help="Comma-separated question types filter (e.g. single-session-preference,_abs).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved sessions passed to the reader (default: 5).",
    )
    parser.add_argument("--answer-model", type=str, default=None)
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Run retrieval + answer generation only; skip judge.",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Run judge on existing predictions.jsonl without re-running retrieval/reader.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing predictions.jsonl / judgments.jsonl (default: True).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Max concurrent async LLM API calls (default: 4).",
    )
    parser.add_argument(
        "--no-vector",
        action="store_true",
        help="Disable vector tier (FTS+graph only; useful for fast offline dry runs).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    silence_benchmark_logging()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.predict_only and args.evaluate_only:
        print(
            "error: --predict-only and --evaluate-only are mutually exclusive",
            file=sys.stderr,
        )
        return 2

    qtypes = (
        {t.strip() for t in args.question_types.split(",") if t.strip()}
        if args.question_types
        else None
    )

    summary = asyncio.run(
        run_e2e(
            input_path=args.input,
            out_dir=args.out,
            limit=args.limit,
            question_types=qtypes,
            top_k=args.top_k,
            answer_model=args.answer_model,
            judge_model=args.judge_model,
            base_url=args.base_url,
            api_key=args.api_key,
            predict_only=args.predict_only,
            evaluate_only=args.evaluate_only,
            resume=args.resume,
            concurrency=args.concurrency,
            enable_vector=not args.no_vector,
        )
    )
    print(format_summary_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
