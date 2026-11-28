"""Embedding-provider resolution and identity persistence for vector stores.

Single source of truth for ``get_embedder()``: resolve the active embedding
provider (fastembed / OpenAI-compatible local endpoint) into an
``(identity, embedding_function)`` pair shared by all vector backends.
Identity dicts always carry ``provider`` + ``model`` (+ ``dim`` when known)
so receipts are comparable across backends.

Embedding-provider semantics:
- provider "" (default): fastembed when importable, else no explicit
  provider. Chroma then falls back to its built-in ONNX MiniLM; the sqlite
  backend has no built-in embedder, so it reports available=False.
- provider "fastembed": same as above but a missing/failing fastembed install
  is treated as an error (warn once, report unavailable).
- provider "local-endpoint": sync OpenAI client POSTs to
  {SUPERMEM_EMBEDDING_BASE_URL}/embeddings; dim is inferred from the first
  real response (no network probe at construction) and attached to persisted
  identities by the backends once known.
"""

from __future__ import annotations

import json
import time
from typing import Any, Mapping

from supermem.config import (
    DEFAULT_FASTEMBED_MODEL,
    SUPERMEM_EMBEDDING_BASE_URL,
    embedding_api_key_from_env,
    embedding_base_url_from_env,
    embedding_model_from_env,
    embedding_provider_from_env,
)
from supermem.logging import get_logger

log = get_logger(__name__)

_LEGACY_IDENTITY: dict[str, Any] = {"provider": "unknown-legacy"}

_fallback_warned = False


# ── Identity persistence helpers ─────────────────────────────────────────────


def format_identity(identity: Mapping[str, Any]) -> str:
    """Canonical JSON string used for persistence and equality comparison."""
    return json.dumps(dict(identity), sort_keys=True, separators=(",", ":"))


def parse_stored_identity(raw: Any) -> dict[str, Any]:
    """Parse a persisted identity string; anything unusable reports legacy."""
    if raw:
        try:
            data = json.loads(str(raw))
            if isinstance(data, dict) and data.get("provider"):
                return data
        except (TypeError, ValueError):
            pass
    return dict(_LEGACY_IDENTITY)


def identity_matches(
    identity_a: Mapping[str, Any] | None,
    identity_b: Mapping[str, Any] | None,
) -> bool:
    """True when both identities are present and canonically equal.

    Seam for callers that must detect mismatched stores before mixing
    vectors from different embedding models.
    """
    if not identity_a or not identity_b:
        return False
    return format_identity(identity_a) == format_identity(identity_b)


# ── Embedding providers ──────────────────────────────────────────────────────


def _to_float_list(vec: Any) -> list[float]:
    return vec.tolist() if hasattr(vec, "tolist") else [float(x) for x in vec]


class FastembedEmbeddingFunction:
    """Adapter exposing fastembed's TextEmbedding via the shared
    embedding-function protocol: callable taking documents, returning
    lists of float vectors."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def __call__(self, input: Any) -> list[list[float]]:  # noqa: A002
        docs = list(input)
        return [_to_float_list(vec) for vec in self._model.embed(docs)]

    def query_embed(self, input: Any) -> list[list[float]]:  # noqa: A002
        """Query-side embedding for asymmetric retrieval.

        fastembed's ``query_embed`` prepends the model's retrieval
        instruction prefix (e.g. BGE's "Represent this sentence for
        searching relevant passages: ...") — embedding queries with plain
        ``embed()`` loses that signal and badly degrades question→document
        ranking. Falls back to plain ``embed()`` when the model does not
        support a query path.
        """
        queries = list(input)
        embed_query = getattr(self._model, "query_embed", None)
        if callable(embed_query):
            return [_to_float_list(vec) for vec in embed_query(queries)]
        return self(queries)


class LocalEndpointEmbeddingFunction:
    """OpenAI-compatible /embeddings client (LM Studio, Ollama serve, ...).

    Uses the sync ``openai`` client; callers wrap invocations in
    ``asyncio.to_thread`` to keep their APIs async. Inputs are batched into
    a single request. ``dim`` is set from the first successful response so
    backends can persist it with the embedding identity.
    """

    def __init__(self, base_url: str, model: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._client: Any = None
        self.dim: int | None = None

    def _ensure_client(self) -> Any:
        if self._client is None:
            import httpx
            from openai import OpenAI

            # No keepalive pooling: NATs/VPNs reset idle pooled connections and
            # the next request dies with APIConnectionError. A fresh connection
            # per request is the robust default for intermittent endpoints.
            self._client = OpenAI(
                base_url=self._base_url,
                api_key=embedding_api_key_from_env(),
                http_client=httpx.Client(
                    limits=httpx.Limits(max_keepalive_connections=0)
                ),
            )
        return self._client

    def _embed(self, texts: list[str], input_type: str | None) -> list[list[float]]:
        kwargs: dict[str, Any] = {"model": self._model, "input": texts}
        if input_type is not None:
            # NIM-style asymmetric embedders (Nemotron etc.) take
            # input_type=query|passage; extra_body forwards it through the
            # OpenAI-compatible envelope.
            kwargs["extra_body"] = {"input_type": input_type}
        # Remote endpoints throttle (429) and blip (5xx) — bounded retry so a
        # long indexing pass isn't killed by one rate-limit window.
        for attempt in range(4):
            try:
                resp = self._ensure_client().embeddings.create(**kwargs)
                vecs = [[float(x) for x in item.embedding] for item in resp.data]
                if vecs and self.dim is None:
                    self.dim = len(vecs[0])
                return vecs
            except Exception as exc:  # openai raises APIStatusError subclasses
                status = getattr(exc, "status_code", 0)
                if status and status not in (429,) and status < 500:
                    raise  # non-throttle 4xx: fail fast
                if attempt == 3:
                    raise
                time.sleep(min(2**attempt * 2, 20))
        raise RuntimeError("unreachable")

    def __call__(self, input: Any) -> list[list[float]]:  # noqa: A002
        from supermem.config import SUPERMEM_EMBEDDING_INPUT_TYPE

        docs = [str(d) for d in input]
        return self._embed(docs, "passage" if SUPERMEM_EMBEDDING_INPUT_TYPE else None)

    def query_embed(self, input: Any) -> list[list[float]]:  # noqa: A002
        """Query-side embedding — passes ``input_type="query"`` when the
        provider advertises asymmetric modes (SUPERMEM_EMBEDDING_INPUT_TYPE=1).
        Symmetric endpoints get identical output to ``__call__``."""
        from supermem.config import SUPERMEM_EMBEDDING_INPUT_TYPE

        queries = [str(q) for q in input]
        return self._embed(queries, "query" if SUPERMEM_EMBEDDING_INPUT_TYPE else None)


def probe_embedding_dim(model: Any) -> int | None:
    """Best-effort output-dimension probe for a locally constructed model."""
    for attr in ("embedding_size", "dim"):
        val = getattr(model, attr, None)
        if isinstance(val, int):
            return val
    getter = getattr(model, "get_embedding_size", None)
    if callable(getter):
        try:
            return int(getter())
        except Exception:
            pass
    try:
        first = next(iter(model.embed([""])), None)
        return len(first) if first is not None else None
    except Exception:
        return None


def _build_fastembed(model_name: str) -> tuple[dict[str, Any], Any] | None:
    from fastembed import TextEmbedding

    fe_model = TextEmbedding(**({"model_name": model_name} if model_name else {}))
    identity: dict[str, Any] = {
        "provider": "fastembed",
        "model": model_name or DEFAULT_FASTEMBED_MODEL,
    }
    dim = probe_embedding_dim(fe_model)
    if dim is not None:
        identity["dim"] = dim
    return identity, FastembedEmbeddingFunction(fe_model)


def get_embedder(
    provider: str | None = None, model: str | None = None
) -> tuple[dict[str, Any], Any] | None:
    """Resolve the active embedder → ``(identity, embedding_function)``.

    Returns ``None`` when no explicit provider can be provided; each backend
    then applies its own fallback (Chroma built-in ONNX vs. unavailable).
    Never raises: failures constructing the requested provider log a
    structured warning once and report no provider.
    """
    global _fallback_warned

    if provider is None:
        provider = embedding_provider_from_env()
    if model is None:
        model = embedding_model_from_env()

    if provider == "local-endpoint":
        # Read live like provider/model — the module-level constant froze at
        # config import, so env set after startup (tests, bench adapters)
        # silently pointed at the localhost default and got ECONNREFUSED.
        base_url = embedding_base_url_from_env() or SUPERMEM_EMBEDDING_BASE_URL
        fn = LocalEndpointEmbeddingFunction(base_url, model)
        # dim intentionally omitted until the first real response.
        return {"provider": "local-endpoint", "model": model}, fn

    # "" (auto) and "fastembed" both land here: use fastembed when possible.
    try:
        built = _build_fastembed(model)
        if built is not None:
            return built
    except Exception as exc:
        if not _fallback_warned:
            log.warning(
                "fastembed_unavailable",
                error=str(exc),
                requested_provider=provider,
                hint=(
                    "Install fastembed, or set "
                    "SUPERMEM_EMBEDDING_PROVIDER=local-endpoint with "
                    "SUPERMEM_EMBEDDING_BASE_URL/SUPERMEM_EMBEDDING_MODEL"
                ),
            )
            _fallback_warned = True
        else:
            log.debug("fastembed_unavailable", error=str(exc))
    return None
