"""Centralized configuration for supermem.

All environment variables consumed by supermem are defined here.
Other modules import from this file — they do NOT call os.getenv() directly.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── LLM provider ──────────────────────────────────────────────────────────────


def llm_provider_from_env() -> str:
    return os.getenv("SUPERMEM_LLM_PROVIDER", "openrouter").strip().lower()


SUPERMEM_LLM_PROVIDER: str = llm_provider_from_env()
SUPERMEM_LLM_MODEL: str = os.getenv("SUPERMEM_LLM_MODEL", "")

OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL: str = os.getenv(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
)
OPENROUTER_DEFAULT_MODEL: str = "anthropic/claude-sonnet-4"

OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_DEFAULT_MODEL: str = os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.2")

VLLM_HOST: str = os.getenv("VLLM_HOST", "0.0.0.0")
VLLM_PORT: int = int(os.getenv("VLLM_PORT", "8000"))
VLLM_DEFAULT_MODEL: str = os.getenv("VLLM_DEFAULT_MODEL", "driaforall/mem-agent")

ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_DEFAULT_MODEL: str = os.getenv("ANTHROPIC_DEFAULT_MODEL", "claude-sonnet-4-5")

LMSTUDIO_HOST: str = os.getenv("LMSTUDIO_HOST", "http://localhost:1234")
LMSTUDIO_DEFAULT_MODEL: str = os.getenv("LMSTUDIO_DEFAULT_MODEL", "")

# ── Storage ───────────────────────────────────────────────────────────────────

_default_db = Path.home() / ".supermem" / "supermem.db"
SUPERMEM_DB_PATH: Path = Path(os.getenv("SUPERMEM_DB_PATH", str(_default_db)))

_repo_root = Path(__file__).resolve().parent.parent
_memory_path_file = _repo_root / ".memory_path"


def _read_vault_path() -> Path:
    default = _repo_root / "memory" / "mcp-server"
    try:
        if _memory_path_file.exists():
            raw = _memory_path_file.read_text().strip()
            raw = os.path.expanduser(os.path.expandvars(raw))
            p = Path(raw) if os.path.isabs(raw) else (_repo_root / raw).resolve()
            if p.is_dir():
                return p
    except Exception:
        pass
    return default


SUPERMEM_VAULT_PATH: Path = Path(
    os.getenv("SUPERMEM_VAULT_PATH", str(_read_vault_path()))
)

_default_chroma = Path.home() / ".supermem" / "chroma"
SUPERMEM_CHROMA_PATH: Path = Path(
    os.getenv("SUPERMEM_CHROMA_PATH", str(_default_chroma))
)

# ── Embedding (tier 3 vector store) ──────────────────────────────────────────
# SUPERMEM_EMBEDDING_PROVIDER: "" → auto: fastembed when importable (declared
#   dependency; the default embedder for the sqlite-vec backend), else Chroma's
#   built-in ONNX MiniLM for the legacy chroma backend, else unavailable;
# "fastembed" → require fastembed's TextEmbedding (bge-small-en-v1.5 default;
#   a missing/failing install reports unavailable rather than falling back);
# "local-endpoint" → POST to an OpenAI-compatible /embeddings endpoint
#   (LM Studio / Ollama serve bge/nomic-embed models) configured via
#   SUPERMEM_EMBEDDING_BASE_URL + SUPERMEM_EMBEDDING_MODEL.
# Unknown values normalize to "".
_EMBEDDING_PROVIDERS = {"", "fastembed", "local-endpoint"}
DEFAULT_FASTEMBED_MODEL: str = "BAAI/bge-small-en-v1.5"
DEFAULT_LOCAL_ENDPOINT_BASE_URL: str = "http://localhost:1234/v1"


def _parse_embedding_provider(raw: str | None) -> str:
    val = (raw or "").strip().lower()
    return val if val in _EMBEDDING_PROVIDERS else ""


def _parse_embedding_model(raw: str | None) -> str:
    return (raw or "").strip()


def _parse_embedding_base_url(raw: str | None) -> str:
    return (raw or "").strip()


def embedding_provider_from_env() -> str:
    return _parse_embedding_provider(os.getenv("SUPERMEM_EMBEDDING_PROVIDER"))


def embedding_model_from_env() -> str:
    return _parse_embedding_model(os.getenv("SUPERMEM_EMBEDDING_MODEL"))


def embedding_base_url_from_env() -> str:
    return _parse_embedding_base_url(os.getenv("SUPERMEM_EMBEDDING_BASE_URL"))


SUPERMEM_EMBEDDING_PROVIDER: str = embedding_provider_from_env()
SUPERMEM_EMBEDDING_MODEL: str = embedding_model_from_env()
SUPERMEM_EMBEDDING_BASE_URL: str = (
    embedding_base_url_from_env() or DEFAULT_LOCAL_ENDPOINT_BASE_URL
)
# Optional API key for the local-endpoint provider (OpenRouter, hosted NIM,
# etc.). Falls back to OPENAI_API_KEY at call time when unset.
SUPERMEM_EMBEDDING_API_KEY: str = os.getenv("SUPERMEM_EMBEDDING_API_KEY") or ""


def embedding_api_key_from_env() -> str:
    """Canonical live resolution of the embedding-endpoint credential.

    ``SUPERMEM_EMBEDDING_API_KEY`` wins, then the conventional
    ``OPENAI_API_KEY`` for OpenAI-compatible hosted endpoints, then the
    sentinel ``"local-not-required"`` for unauthenticated local endpoints.
    Resolution is deliberately live (not the import-time constant above):
    embedding clients are constructed lazily and tests/harnesses set the
    environment after import.
    """
    return (
        os.getenv("SUPERMEM_EMBEDDING_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or "local-not-required"
    )


# Asymmetric-retrieval providers (NVIDIA NIM, Voyage) require an
# input_type="query"|"passage" hint for full retrieval accuracy — the model
# applies a different encoding path per side. Set SUPERMEM_EMBEDDING_INPUT_TYPE=1
# when the configured endpoint supports it; off by default since generic
# OpenAI-compatible endpoints reject unknown fields.
SUPERMEM_EMBEDDING_INPUT_TYPE: bool = os.getenv(
    "SUPERMEM_EMBEDDING_INPUT_TYPE", ""
).strip().lower() in ("1", "true")

# ── Vector backend ────────────────────────────────────────────────────────────
# SUPERMEM_VECTOR_BACKEND: "" → auto-select (sqlite backend when sqlite-vec is
# importable, else legacy chroma backend when chromadb is importable, else an
# always-unavailable manager); explicit "sqlite" / "chroma" / "none" overrides.
_VECTOR_BACKENDS = {"", "sqlite", "chroma", "none"}


def _parse_vector_backend(raw: str | None) -> str:
    val = (raw or "").strip().lower()
    return val if val in _VECTOR_BACKENDS else ""


def vector_backend_from_env() -> str:
    return _parse_vector_backend(os.getenv("SUPERMEM_VECTOR_BACKEND"))


SUPERMEM_VECTOR_BACKEND: str = vector_backend_from_env()


# ── Vector recall floor ─────────────────────────────────────────────────────
# SUPERMEM_VECTOR_MAX_DISTANCE: generous cosine-distance recall floor for the
# sqlite-vec tier. KNN otherwise always returns top-k nearest rows — including
# irrelevant hits for out-of-scope queries — so hits worse than this are
# dropped before fusion. This is NOT an abstention/confidence gate: real
# bge-small-en-v1.5 hits on conversational memory reach distances near 0.48,
# while unanswerable queries overlap the same range. The 0.55 default is
# calibrated only for the default embedder (BAAI/bge-small-en-v1.5); other
# embedders use different similarity scales and need their own calibration.
# "off"/"none" disables the floor.
def _parse_vector_max_distance(raw: str | None) -> float | None:
    val = (raw or "").strip().lower()
    if val in {"off", "none", "disabled", "false"}:
        return None
    try:
        return float(val) if val else 0.55
    except ValueError:
        return 0.55


def vector_max_distance_from_env() -> float | None:
    return _parse_vector_max_distance(os.getenv("SUPERMEM_VECTOR_MAX_DISTANCE"))


SUPERMEM_VECTOR_MAX_DISTANCE: float | None = vector_max_distance_from_env()


def canonicalize_storage_path(path: "str | Path") -> Path:
    """Expand ``~``, anchor relative paths at the current cwd, resolve aliases.

    Applied when a path is captured by a constructor or used by an operation —
    never frozen at config import time — so tests and embedding applications
    retain their monkeypatch seams while literal-tilde and relative spellings
    can no longer split one logical database into divergent physical files.
    Relative configured paths are interpreted against the process working
    directory at open time and then frozen inside that manager instance;
    absolute paths are recommended for daemons.
    """
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    return p.resolve(strict=False)


# Path of the sqlite-vec store (default: vectors.db beside the main DB). This
# derived cache is rebuildable and is not required in authoritative backups.
SUPERMEM_VECTORS_PATH: Path = Path(
    os.getenv("SUPERMEM_VECTORS_PATH", str(SUPERMEM_DB_PATH.parent / "vectors.db"))
)

# ── Feature flags ─────────────────────────────────────────────────────────────


def _bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment flag with explicit true/false spellings."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


SUPERMEM_VECTOR: bool = os.getenv("SUPERMEM_VECTOR", "false").lower() == "true"

# Write-time memory transformations. Deterministic features default ON; the
# provider-dependent fact-extraction seam defaults OFF. Runtime code uses the
# live helpers below so tests and embedding applications can change the
# environment after module import.
SUPERMEM_RESOLVE_RELATIVE_DATES: bool = _bool_env(
    "SUPERMEM_RESOLVE_RELATIVE_DATES", True
)
SUPERMEM_AUTO_RELATED_EDGES: bool = _bool_env("SUPERMEM_AUTO_RELATED_EDGES", True)
SUPERMEM_EXACT_DEDUP: bool = _bool_env("SUPERMEM_EXACT_DEDUP", True)
SUPERMEM_SEMANTIC_DEDUP: bool = _bool_env("SUPERMEM_SEMANTIC_DEDUP", False)
SUPERMEM_FACT_EXTRACTION: bool = _bool_env("SUPERMEM_FACT_EXTRACTION", False)
SUPERMEM_PREFERENCE_EXTRACTION: bool = _bool_env(
    "SUPERMEM_PREFERENCE_EXTRACTION", False
)


def resolve_relative_dates_enabled_from_env() -> bool:
    return _bool_env("SUPERMEM_RESOLVE_RELATIVE_DATES", True)


def auto_related_edges_enabled_from_env() -> bool:
    return _bool_env("SUPERMEM_AUTO_RELATED_EDGES", True)


def exact_dedup_enabled_from_env() -> bool:
    return _bool_env("SUPERMEM_EXACT_DEDUP", True)


def semantic_dedup_enabled_from_env() -> bool:
    return _bool_env("SUPERMEM_SEMANTIC_DEDUP", False)


def fact_extraction_enabled_from_env() -> bool:
    return _bool_env("SUPERMEM_FACT_EXTRACTION", False)


def preference_extraction_enabled_from_env() -> bool:
    return _bool_env("SUPERMEM_PREFERENCE_EXTRACTION", False)


# ── Agent / sandbox ───────────────────────────────────────────────────────────

SUPERMEM_MAX_TOOL_TURNS: int = int(os.getenv("SUPERMEM_MAX_TOOL_TURNS", "20"))
SUPERMEM_SANDBOX_TIMEOUT: int = int(os.getenv("SUPERMEM_SANDBOX_TIMEOUT", "20"))

# ── Memory limits ─────────────────────────────────────────────────────────────

SUPERMEM_FILE_SIZE_LIMIT: int = 1 * 1024 * 1024
SUPERMEM_DIR_SIZE_LIMIT: int = 10 * 1024 * 1024
SUPERMEM_MEMORY_SIZE_LIMIT: int = 100 * 1024 * 1024
# Maximum vault-file body characters persisted as one entity_content
# observation. Vector chunking still uses the full privacy-filtered source text;
# this cap only bounds the FTS/observation representation.
SUPERMEM_MAX_OBS_CHARS: int = max(
    1024, int(os.getenv("SUPERMEM_MAX_OBS_CHARS", "65536"))
)

# ── Capture / compression ─────────────────────────────────────────────────────

SUPERMEM_COMPRESS_EVERY: int = int(os.getenv("SUPERMEM_COMPRESS_EVERY", "50"))
SUPERMEM_COMPRESS_BUDGET_CHARS: int = int(
    os.getenv("SUPERMEM_COMPRESS_BUDGET_CHARS", "2000")
)
SUPERMEM_COMPRESS_MIN_COVERAGE: float = float(
    os.getenv("SUPERMEM_COMPRESS_MIN_COVERAGE", "0.6")
)
# TTL for regular observations in days (0 = no expiry)
SUPERMEM_OBS_TTL_DAYS: int = int(os.getenv("SUPERMEM_OBS_TTL_DAYS", "90"))

# ── Auth & rate limiting ──────────────────────────────────────────────────────

SUPERMEM_API_KEY: str = os.getenv("SUPERMEM_API_KEY", "")
SUPERMEM_RATE_LIMIT: int = int(os.getenv("SUPERMEM_RATE_LIMIT", "60"))

# ── Worker ────────────────────────────────────────────────────────────────────

SUPERMEM_WORKER_PORT: int = int(os.getenv("SUPERMEM_WORKER_PORT", "37777"))
SUPERMEM_WORKER_HOST: str = os.getenv("SUPERMEM_WORKER_HOST", "127.0.0.1")

# ── Retrieval ─────────────────────────────────────────────────────────────────

# Supported retrieval is capped at tier 3; this setting can only narrow the
# lifecycle-aware ladder further. Tier 4 agent retrieval has been removed.
SUPERMEM_MAX_RETRIEVAL_TIER: int = int(os.getenv("SUPERMEM_MAX_RETRIEVAL_TIER", "3"))
SUPERMEM_DEFAULT_TIER_LIMIT: int = min(
    int(os.getenv("SUPERMEM_DEFAULT_TIER_LIMIT", "3")),
    SUPERMEM_MAX_RETRIEVAL_TIER,
)


def fusion_mode_from_env() -> str:
    """Return the validated fusion mode selected by the environment."""
    value = os.getenv("SUPERMEM_FUSION_MODE", "score_interp").strip().lower()
    if value not in ("rrf", "score_interp"):
        raise ValueError(f"Unknown fusion mode: {value!r}")
    return value


# Deterministic preference-intent query sharpening and bounded cue boosting.
# Fires only when is_preference_query(query) is True; zero overhead otherwise.
SUPERMEM_PREFERENCE_BOOST: bool = _bool_env("SUPERMEM_PREFERENCE_BOOST", True)


def preference_boost_enabled_from_env() -> bool:
    return _bool_env("SUPERMEM_PREFERENCE_BOOST", True)


# Opt-in intent-gated ACT-R-style activation heat (OFF by default). When on,
# retrieval surfaces touch access metadata and current-state queries receive a
# bounded freshness/frequency ordering boost; aggregation, temporal-window,
# and historical intents are denylisted so heat never reorders their evidence.
SUPERMEM_ACTIVATION_HEAT: bool = _bool_env("SUPERMEM_ACTIVATION_HEAT", False)


def activation_heat_enabled_from_env() -> bool:
    return _bool_env("SUPERMEM_ACTIVATION_HEAT", False)


def activation_heat_weight_from_env() -> float:
    try:
        return max(
            0.0, min(0.5, float(os.getenv("SUPERMEM_ACTIVATION_WEIGHT", "0.08")))
        )
    except ValueError:
        return 0.08


def activation_half_life_days_from_env() -> float:
    try:
        return max(1.0, float(os.getenv("SUPERMEM_ACTIVATION_HALF_LIFE_DAYS", "30")))
    except ValueError:
        return 30.0


# Opt-in LLM answerability verifier (OFF by default). Keeps HybridRetriever.search()
# pure retrieval with zero LLM latency; callers invoke verify_retrieval() explicitly.
SUPERMEM_ANSWER_VERIFIER: bool = _bool_env("SUPERMEM_ANSWER_VERIFIER", False)


def answer_verifier_enabled_from_env() -> bool:
    return _bool_env("SUPERMEM_ANSWER_VERIFIER", False)


def verifier_api_key_from_env() -> str:
    """Resolve API key for OpenAICompatibleVerifier (OpenRouter first, then OpenAI)."""
    return (
        os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    ).strip()


def verifier_base_url_from_env() -> str:
    """Resolve OpenAI-compatible base URL for the answerability verifier."""
    explicit = os.getenv("SUPERMEM_VERIFIER_BASE_URL", "").strip()
    if explicit:
        return explicit
    if os.getenv("OPENROUTER_API_KEY"):
        return os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
    return os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()


def verifier_model_from_env() -> str:
    """Resolve default model ID for the answerability verifier."""
    explicit = os.getenv("SUPERMEM_VERIFIER_MODEL", "").strip()
    if explicit:
        return explicit
    if os.getenv("OPENROUTER_API_KEY"):
        return "openai/gpt-4.1-mini"
    return "gpt-4o-mini"


# ── Logging ───────────────────────────────────────────────────────────────────
# Consumed once by supermem/logging.py at import time, matching its previous
# inline reads exactly.

SUPERMEM_LOG_LEVEL: str = os.getenv("SUPERMEM_LOG_LEVEL", "INFO").upper()
SUPERMEM_LOG_FORMAT: str = os.getenv("SUPERMEM_LOG_FORMAT", "json").lower()

# ── Reranker ──────────────────────────────────────────────────────────────────
# supermem/retrieval/rerank.py copies these into its own mutable module
# attributes at import time; tests and benchmark harnesses patch those
# attributes, so the values must not be re-read from config at call time.

SUPERMEM_RERANK_MODEL: str = os.getenv(
    "SUPERMEM_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"
)
SUPERMEM_RERANKER: bool = os.getenv("SUPERMEM_RERANKER", "false").strip().lower() in (
    "1",
    "true",
)

# ── MCP transport ─────────────────────────────────────────────────────────────
# Live helpers: the MCP entry point resolves transport settings when main()
# runs, not at import time.


def mcp_transport_from_env() -> str:
    return os.getenv("MCP_TRANSPORT", "stdio").strip().lower()


def mcp_host_from_env() -> str | None:
    return os.getenv("MCP_HOST")


def mcp_path_from_env() -> str:
    return os.getenv("MCP_PATH", "/mcp/")


def mcp_port_from_env() -> str:
    return os.getenv("MCP_PORT", "")
