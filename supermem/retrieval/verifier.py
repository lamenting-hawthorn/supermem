"""Opt-in LLM answerability verifier for retrieved memory evidence.

Keeps ``HybridRetriever.search()`` 100% pure retrieval with zero LLM latency.
Callers that want grounded answer generation + explicit abstention invoke
:func:`verify_retrieval` (or :class:`AnswerabilityVerifier` directly) when
``SUPERMEM_ANSWER_VERIFIER`` is enabled.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx

from supermem.config import (
    verifier_api_key_from_env,
    verifier_base_url_from_env,
    verifier_model_from_env,
)
from supermem.logging import get_logger

if TYPE_CHECKING:
    from supermem.core.retriever import RetrievalResult
    from supermem.retrieval.hybrid import HybridRetriever

log = get_logger(__name__)

DEFAULT_ABSTENTION_ANSWER = "I don't have enough information in memory to answer that."

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)

_SYSTEM_PROMPT = """You are an evidence-grounded memory reader and answerability verifier.

Rules:
1. Ground every factual answer in the provided memory excerpts — never invent or guess unstated facts, entities, names, or numbers. However, DO synthesize across multiple excerpts whenever the question asks to count, total, compare, list, or order events/items that are individually evidenced across excerpts: enumerate every matching item/event with its `obs_id` and date in `reason`, then give the derived total/comparison/ordered answer.
2. For open-ended recommendation, suggestion, or advice queries (e.g. "recommend a movie", "suggest accessories for my setup", "suggest a hotel", "any tips for..."), check whether the memories reveal relevant user preferences, gear, tastes, constraints, location, or background. If they do, set `"answerable": true` and give a concise, personalized recommendation explicitly grounded in those retrieved user preferences and constraints.
3. Each memory excerpt includes an observation ID (`obs_id`) and may include a UTC timestamp (`observed_at`) and source ID. Excerpts are NOT guaranteed to be sorted chronologically: scan ALL excerpts and compare their `observed_at` dates. If a later dated memory updates, replaces, or supersedes an earlier fact, answer using the latest dated state.
4. For temporal questions, compute relative dates, elapsed durations, and chronological order carefully from `observed_at` timestamps, grounded `[YYYY-MM-DD]` tags, and the Question Date (if provided). When two dated events are both present in the excerpts, computing the days/weeks/months between them is required synthesis, not guessing.
5. Treat the advisory retrieval confidence block (`low_confidence`, `missing_focal_terms`) as a lexical hint only — category words or synonyms (e.g. "plants" vs "succulent", "clothing" vs "blazer", "museums" vs specific museum names) can trigger `missing_focal_terms` even when full evidence is present. Abstain ONLY when the actual subject, event, or requested attribute is genuinely absent or contradicted by a different entity (e.g. asking about an uncle when only mom is mentioned, or asking for a specific name/duration/cost that was never stated).
6. When abstaining, set `"answerable": false` and `"answer": "I don't have enough information in memory to answer that."` (or `null`).
7. Respond with a single valid JSON object matching this exact schema and nothing else:
{"answerable": true | false, "answer": string | null, "reason": string, "evidence_ids": [int, ...]}
"""


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Grounded answer or explicit abstention returned by a verifier."""

    answerable: bool
    answer: str | None
    reason: str
    evidence_ids: tuple[int, ...]
    prompt_tokens: int = 0
    completion_tokens: int = 0


@runtime_checkable
class AnswerabilityVerifier(Protocol):
    """Protocol for opt-in answerability verification over retrieved observations."""

    async def verify(
        self,
        query: str,
        observations: list[dict[str, Any]],
        *,
        question_date: str | None = None,
        confidence: dict[str, Any] | None = None,
    ) -> VerificationResult:
        """Answer ``query`` strictly from ``observations`` or explicitly abstain."""
        ...


def _format_timestamp(value: Any) -> str | None:
    """Format an epoch float/int or ISO string into a readable UTC date string."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
            return dt.strftime("%Y-%m-%d %H:%M UTC")
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    return text or None


def format_observations_context(observations: list[dict[str, Any]]) -> str:
    """Render observation dicts into a grounded, timestamped context block."""
    blocks: list[str] = []
    for idx, obs in enumerate(observations, start=1):
        obs_id = obs.get("id", obs.get("obs_id", idx))
        ts = _format_timestamp(obs.get("observed_at")) or _format_timestamp(
            obs.get("created_at")
        )
        source_id = obs.get("source_id")
        header_parts = [f"obs_id={obs_id}"]
        if ts:
            header_parts.append(f"observed_at={ts}")
        if source_id:
            header_parts.append(f"source={source_id}")
        header = "[" + " | ".join(header_parts) + "]"
        content = str(obs.get("content") or "").strip()
        blocks.append(f"{header}\n{content}")
    return "\n\n".join(blocks)


def build_verification_messages(
    query: str,
    observations: list[dict[str, Any]],
    *,
    question_date: str | None = None,
    confidence: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for OpenAI-compatible answerability verification."""
    user_lines: list[str] = []
    if question_date:
        user_lines.append(f"Question Date: {question_date}")
    user_lines.append(f"Question: {query}")

    if confidence:
        low_conf = confidence.get("low_confidence")
        missing = confidence.get("missing_focal_terms") or []
        focal_cov = confidence.get("focal_coverage")
        overlap = confidence.get("lexical_overlap")
        hint_parts = [f"low_confidence={bool(low_conf)}"]
        if missing:
            hint_parts.append(
                "missing_focal_terms=" + ", ".join(str(t) for t in missing)
            )
        if focal_cov is not None:
            hint_parts.append(f"focal_coverage={float(focal_cov):.2f}")
        if overlap is not None:
            hint_parts.append(f"lexical_overlap={float(overlap):.2f}")
        user_lines.append("Advisory Retrieval Confidence: " + "; ".join(hint_parts))
        if low_conf or missing:
            user_lines.append(
                "Note: Advisory confidence flagged lexical gaps (which can occur for "
                "superordinate categories or synonyms). Check all excerpts for matching "
                "concrete instances or dates; abstain only if the actual subject or "
                "requested detail is genuinely absent."
            )

    context_block = format_observations_context(observations)
    user_lines.append("")
    user_lines.append("Retrieved Memory Excerpts:")
    user_lines.append(context_block or "(none)")

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(user_lines)},
    ]


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _coerce_evidence_ids(
    value: Any, *, allowed_ids: set[int] | None = None
) -> tuple[int, ...]:
    if not isinstance(value, list):
        return ()
    ids: list[int] = []
    seen: set[int] = set()
    for item in value:
        if isinstance(item, bool):
            continue
        parsed_id: int | None = None
        if isinstance(item, int):
            parsed_id = item
        elif isinstance(item, str):
            try:
                parsed_id = int(item.strip())
            except ValueError:
                continue
        if parsed_id is None or parsed_id in seen:
            continue
        if allowed_ids is not None and parsed_id not in allowed_ids:
            continue
        seen.add(parsed_id)
        ids.append(parsed_id)
    return tuple(ids)


def parse_verification_response(
    raw_text: str,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    allowed_evidence_ids: set[int] | None = None,
) -> VerificationResult:
    """Parse strict JSON verifier output with resilient fence/malformed fallbacks."""
    text = (raw_text or "").strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()

    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                parsed = None

    if not isinstance(parsed, dict):
        return VerificationResult(
            answerable=False,
            answer=None,
            reason="Failed to parse verifier JSON response.",
            evidence_ids=(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    answerable = _coerce_bool(parsed.get("answerable", False))
    raw_answer = parsed.get("answer")
    if raw_answer is None:
        answer: str | None = None
    elif isinstance(raw_answer, str):
        answer = raw_answer.strip() or None
    else:
        answer = str(raw_answer).strip() or None

    raw_reason = parsed.get("reason")
    reason = str(raw_reason).strip() if raw_reason is not None else ""
    evidence_ids = _coerce_evidence_ids(
        parsed.get("evidence_ids"), allowed_ids=allowed_evidence_ids
    )

    return VerificationResult(
        answerable=answerable,
        answer=answer,
        reason=reason,
        evidence_ids=evidence_ids,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def default_provider_headers(
    base_url: str,
    *,
    session_id: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build provider-specific default headers (e.g. OpenCode Go session affinity)."""
    headers: dict[str, str] = {}
    host = (urlparse(base_url).hostname or "").lower()
    if host == "opencode.ai" or host.endswith(".opencode.ai"):
        headers["x-opencode-session"] = (
            session_id or f"supermem-{uuid.uuid4().hex[:16]}"
        )
        headers["x-opencode-client"] = "supermem"
    if extra_headers:
        headers.update(extra_headers)
    return headers


class OpenAICompatibleVerifier:
    """Lightweight async HTTP verifier for OpenAI / OpenRouter / vLLM / MLX endpoints."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        use_json_mode: bool = True,
        max_retries: int = 3,
        extra_headers: dict[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = (base_url or verifier_base_url_from_env()).rstrip("/")
        self._api_key = api_key if api_key is not None else verifier_api_key_from_env()
        self._model = model or verifier_model_from_env()
        self._timeout_s = float(timeout_s)
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._use_json_mode = bool(use_json_mode)
        self._max_retries = max(1, int(max_retries))
        self._session_id = f"supermem-{uuid.uuid4().hex[:16]}"
        self._extra_headers = default_provider_headers(
            self._base_url,
            session_id=self._session_id,
            extra_headers=extra_headers,
        )
        self._client = client

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

    async def verify(
        self,
        query: str,
        observations: list[dict[str, Any]],
        *,
        question_date: str | None = None,
        confidence: dict[str, Any] | None = None,
    ) -> VerificationResult:
        if not observations:
            return VerificationResult(
                answerable=False,
                answer=DEFAULT_ABSTENTION_ANSWER,
                reason="No retrieved observations available.",
                evidence_ids=(),
            )

        messages = build_verification_messages(
            query,
            observations,
            question_date=question_date,
            confidence=confidence,
        )
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if self._use_json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            **self._extra_headers,
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        url = f"{self._base_url}/chat/completions"

        async def _post(body_payload: dict[str, Any]) -> httpx.Response:
            last_exc: Exception | None = None
            for attempt in range(self._max_retries):
                try:
                    if self._client is not None:
                        resp = await self._client.post(
                            url,
                            json=body_payload,
                            headers=headers,
                            timeout=self._timeout_s,
                        )
                    else:
                        async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                            resp = await client.post(
                                url, json=body_payload, headers=headers
                            )
                    if (
                        resp.status_code in (429, 500, 502, 503, 504)
                        and attempt + 1 < self._max_retries
                    ):
                        await asyncio.sleep(2.0 * (attempt + 1))
                        continue
                    return resp
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc = exc
                    if attempt + 1 < self._max_retries:
                        await asyncio.sleep(2.0 * (attempt + 1))
                        continue
                    raise
            assert last_exc is not None
            raise last_exc

        response = await _post(payload)
        if response.status_code == 400 and "response_format" in payload:
            # Many OpenAI-compatible gateways reject response_format=json_object
            # on open-weight or reasoning models; retry once without it since
            # parse_verification_response already extracts JSON from plain text.
            fallback_payload = {
                k: v for k, v in payload.items() if k != "response_format"
            }
            response = await _post(fallback_payload)

        if response.is_error:
            detail = (response.text or "").strip()[:300]
            raise httpx.HTTPStatusError(
                f"Verifier HTTP {response.status_code} from {url}: {detail}",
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
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)

        allowed_ids = {
            int(obs["id"])
            for obs in observations
            if isinstance(obs.get("id"), int) and not isinstance(obs.get("id"), bool)
        }
        return parse_verification_response(
            raw_content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            allowed_evidence_ids=allowed_ids if allowed_ids else None,
        )


async def verify_retrieval(
    retriever: HybridRetriever,
    query: str,
    result: RetrievalResult,
    verifier: AnswerabilityVerifier,
    *,
    question_date: str | None = None,
    limit: int | None = None,
) -> VerificationResult:
    """Verify answerability of ``query`` against a ``HybridRetriever`` result.

    Fetches the full observation records for ``result.obs_ids`` in ranked order
    and forwards ``result.metadata.get("confidence")`` as advisory metadata to
    ``verifier``. ``HybridRetriever.search()`` itself remains pure retrieval
    with zero LLM latency.
    """
    obs_ids = list(result.obs_ids[:limit] if limit is not None else result.obs_ids)
    if not obs_ids:
        observations: list[dict[str, Any]] = []
    else:
        rows = await retriever.get_observations(obs_ids)
        by_id = {row["id"]: row for row in rows if "id" in row}
        observations = [by_id[oid] for oid in obs_ids if oid in by_id]

    raw_conf = result.metadata.get("confidence")
    confidence = raw_conf if isinstance(raw_conf, dict) else None
    return await verifier.verify(
        query,
        observations,
        question_date=question_date,
        confidence=confidence,
    )
