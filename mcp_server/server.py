"""supermem MCP server — FastMCP with lifecycle-aware three-tier retrieval.

Tools:
  use_memory_agent   — original tool, now routes through HybridRetriever first
  supermem_hybrid      — explicit tiered search with source_tier metadata
  supermem_remember   — atomic belief revision with slot supersession
  supermem_history    — inspect observation revision chains
  get_timeline       — chronological context around an observation
  get_observations   — batch fetch full observation content by IDs
  list_open_tasks    — local open-loop/task extraction
  suggest_followups  — actionable follow-up suggestions
  list_day_summaries — local daily summaries
  retract_observation — mark a memory retracted/forgotten

Auth:    Trusted local stdio is unauthenticated; HTTP requires configured Bearer auth.
Rate:    SUPERMEM_RATE_LIMIT requests/min per client (default 60).
Session: Created on startup, closed with AI summary on shutdown.

Apache 2.0 — original implementation.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import hashlib
import ipaddress
import json
import os
import secrets
import signal
import socket
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

from fastmcp import FastMCP, Context
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

FILTERS_PATH = os.path.join(REPO_ROOT, ".filters")

from supermem.config import (  # noqa: E402
    SUPERMEM_API_KEY,
    SUPERMEM_DEFAULT_TIER_LIMIT,
    SUPERMEM_MAX_RETRIEVAL_TIER,
    SUPERMEM_RATE_LIMIT,
    SUPERMEM_VAULT_PATH,
    mcp_host_from_env,
    mcp_path_from_env,
    mcp_port_from_env,
    mcp_transport_from_env,
)  # noqa: E402
from supermem.errors import ConflictError  # noqa: E402
from supermem.logging import get_logger, bind_request_id  # noqa: E402

log = get_logger(__name__)

# ── Shared state (initialised in lifespan) ────────────────────────────────────


@dataclasses.dataclass
class ServerContext:
    stores: Any = None  # MemoryStores
    db: Any = None  # DatabaseManager
    graph: Any = None  # GraphStore
    vector: Any = None  # VectorStore
    retriever: Any = None  # HybridRetriever
    capture: Any = None  # ObservationCapture
    session_mgr: Any = None  # SessionManager
    session_id: int = -1
    model_client: Any = None  # BaseModelClient (None in personal mode)


_ctx = ServerContext()

# ── Rate limiter (token bucket per client identifier) ─────────────────────────

_rate_buckets: dict[str, list[float]] = collections.defaultdict(list)


def _check_rate(client_id: str) -> bool:
    """Return True if client is within rate limit, False if exceeded."""
    now = time.monotonic()
    window = 60.0
    bucket = _rate_buckets[client_id]
    # Remove timestamps older than 1 minute
    while bucket and now - bucket[0] > window:
        bucket.pop(0)
    if len(bucket) >= SUPERMEM_RATE_LIMIT:
        return False
    bucket.append(now)
    return True


# ── Legacy helpers (preserved from v1) ───────────────────────────────────────


def _repo_root() -> str:
    return REPO_ROOT


def _read_filters() -> str:
    try:
        return open(FILTERS_PATH).read().strip()
    except Exception:
        return ""


def _transport_is_stdio() -> bool:
    return mcp_transport_from_env() == "stdio"


_TRUSTED_LOCAL_STDIO = object()


def _request_context(ctx: Context | object | None) -> tuple[Any | None, bool]:
    """Return ``(HTTP request, is trusted local stdio)`` for an MCP context."""
    if ctx is _TRUSTED_LOCAL_STDIO:
        return None, _transport_is_stdio()
    if type(ctx) is not Context:
        # Absent and compatibility-only objects are not transport identities.
        return None, False
    primary_context = cast(Context, ctx)
    try:
        if primary_context.fastmcp is not mcp:
            # Exact contexts owned by a different FastMCP instance are not ours.
            return None, False
    except Exception:
        return None, False
    try:
        request = primary_context.request_context.request
    except (LookupError, RuntimeError, ValueError):
        # A Context object outside an active FastMCP request is not stdio proof.
        return None, False
    except Exception as exc:
        log.warning("auth_context_error", error=str(exc))
        return None, False
    if request is None:
        return None, _transport_is_stdio()
    if type(request) is Request:
        return request, False
    return None, False


def _auth_ok(ctx: Context | object | None) -> bool:
    """Allow trusted local stdio or HTTP with the configured Bearer token."""
    request, is_stdio = _request_context(ctx)
    if is_stdio:
        return True
    if request is None or not SUPERMEM_API_KEY:
        return False
    auth_header = request.headers.get("authorization", "")
    return secrets.compare_digest(auth_header, f"Bearer {SUPERMEM_API_KEY}")


class PrimaryHTTPAuthMiddleware:
    """Reject unauthenticated HTTP before FastMCP allocates a session."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            auth_header = Request(scope).headers.get("authorization", "")
            expected = f"Bearer {SUPERMEM_API_KEY}"
            if not SUPERMEM_API_KEY or not secrets.compare_digest(
                auth_header, expected
            ):
                response = JSONResponse(
                    {"error": "unauthorized", "detail": "Bearer token required."},
                    status_code=401,
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def primary_http_middleware() -> list[Middleware]:
    """Return primary-server ASGI middleware for authenticated HTTP only."""
    return [Middleware(PrimaryHTTPAuthMiddleware)]


def create_primary_http_app(
    path: str = "/mcp",
    *,
    json_response: bool | None = None,
):
    """Build the authenticated, stateless primary HTTP ASGI application.

    This helper is deliberately the same middleware configuration passed to
    ``mcp.run_async(transport="http", ...)`` below, so ASGI tests cover the
    primary server boundary rather than a tool-only approximation of it. The
    local HTTP profile deliberately does not retain MCP transport sessions.
    """
    return mcp.http_app(
        path=path,
        middleware=primary_http_middleware(),
        json_response=json_response,
        stateless_http=True,
    )


def _validated_loopback_host(value: str | None) -> str:
    """Return an allowed loopback bind host or reject it before socket setup."""
    host = (value or "127.0.0.1").strip()
    if not host:
        host = "127.0.0.1"
    if host.lower() == "localhost":
        return "localhost"
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(
            "MCP_HOST must be localhost or a loopback IP literal."
        ) from exc
    if not address.is_loopback:
        raise ValueError("MCP_HOST must be localhost or a loopback IP literal.")
    return host


def _loopback_socket_family(host: str) -> socket.AddressFamily:
    """Choose the matching address family for an already validated host."""
    if host.lower() != "localhost" and ipaddress.ip_address(host).version == 6:
        return socket.AF_INET6
    return socket.AF_INET


def _ephemeral_loopback_port(host: str) -> int:
    """Reserve an available loopback port long enough to select it for FastMCP."""
    with socket.socket(_loopback_socket_family(host), socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _client_id(ctx: Context | object | None) -> str:
    """Best-effort client identity for rate limiting, shared across all tools."""
    request, is_stdio = _request_context(ctx)
    if is_stdio:
        return "local"
    if request is not None:
        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer "):
            digest = hashlib.sha256(auth_header[7:].encode()).hexdigest()[:16]
            return f"bearer:{digest}"
        host = getattr(request.client, "host", "unknown")
        return f"http:{host}"
    return "unknown"


def _retrieval_tier_limit(ctx: Context | object | None, requested: int) -> int:
    """Cap every caller at the lifecycle-aware Tier 3 retrieval boundary."""
    del ctx
    return min(requested, SUPERMEM_MAX_RETRIEVAL_TIER)


def _guard_tool(ctx: Context | object | None, tool_name: str) -> str | None:
    """Apply common MCP auth and rate limiting; return an error string on denial."""
    if not _auth_ok(ctx):
        return "auth_error: Bearer token required. Set SUPERMEM_API_KEY."
    if not _check_rate(_client_id(ctx)):
        return (
            f"rate_limit_error: Too many requests. Limit is {SUPERMEM_RATE_LIMIT}/min."
        )
    return None


def _validate_int_bounds(
    value: int, name: str, minimum: int, maximum: int
) -> str | None:
    if value < minimum or value > maximum:
        return f"{name} must be between {minimum} and {maximum}."
    return None


# ── MCP application ───────────────────────────────────────────────────────────


def _source_file_for_uri(source_uri: str) -> Any | None:
    """Resolve a vault-relative source URI to an existing file inside the vault.

    Returns ``None`` for absolute/traversal paths, non-.md files, or anything
    that resolves outside ``SUPERMEM_VAULT_PATH``.
    """
    from pathlib import Path

    relative = Path(source_uri)
    if relative.is_absolute() or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        return None
    try:
        root = SUPERMEM_VAULT_PATH.resolve(strict=True)
        candidate = (root / relative).resolve()
    except OSError:
        return None
    if candidate.suffix.lower() != ".md" or not candidate.is_file():
        return None
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate


def _citation_for_row(row: dict[str, Any]) -> dict[str, Any]:
    """Build a digest-verifiable citation for an observation row.

    ``content_digest`` is the observation's stored ``content_hash``, re-verified
    by re-hashing the returned content. ``source_digest`` is the sha256 of the
    cited vault file at query time — a client can independently recompute it.
    ``source_revision`` is reported as ``None``: the observations store does
    not track source revisions (the BM-0 ledger does). ``verified`` is True
    only when the content digest matches AND, when a source is cited, its
    digest could be recomputed from the vault.
    """
    content = str(row.get("content") or "")
    content_digest = (
        row.get("content_hash") or hashlib.sha256(content.encode()).hexdigest()
    )
    content_verified = hashlib.sha256(content.encode()).hexdigest() == content_digest

    source_id = row.get("source_id")
    source_uri = f"{source_id}.md" if source_id else None
    source_digest = None
    if source_uri is not None:
        path = _source_file_for_uri(source_uri)
        if path is not None:
            source_digest = hashlib.sha256(path.read_bytes()).hexdigest()

    source_verified: bool | None
    if source_uri is None:
        source_verified = None
    else:
        source_verified = source_digest is not None

    return {
        "source_uri": source_uri,
        "source_span": row.get("source_span")
        or (f"{source_uri}#whole" if source_uri else None),
        "source_revision": None,
        "source_digest": source_digest,
        "content_digest": content_digest,
        "content_verified": content_verified,
        "source_verified": source_verified,
        "verified": content_verified and (source_verified is not False),
    }


@asynccontextmanager
async def _supermem_lifespan(_: FastMCP) -> AsyncIterator[dict[str, object]]:
    """Let FastMCP own startup and shutdown for every supported transport."""
    try:
        await _startup()
        yield {}
    finally:
        await _shutdown()


mcp = FastMCP("supermem-server", lifespan=_supermem_lifespan)


# ── Tools ─────────────────────────────────────────────────────────────────────


@mcp.tool
async def use_memory_agent(question: str, ctx: Context) -> str:
    """
    Query the supermem memory system.

    Routes through lifecycle-aware HybridRetriever tiers 1-3. Tier 4 / raw
    Agent vault navigation is unavailable until a source-aware broker exists.
    Pass the user query AS IS.

    Args:
        question: The user query to process.

    Returns:
        The answer from memory, annotated with the retrieval tier used.
    """
    correlation_id = str(uuid.uuid4())
    bind_request_id(correlation_id)
    t0 = time.monotonic()

    denial = _guard_tool(ctx, "use_memory_agent")
    if denial:
        return denial

    # Legacy .filters entries were free-form Agent prompt guidance, not a
    # structured retrieval predicate. Never splice their markup into FTS.
    query = question

    try:
        # ── Supported path: lifecycle-aware HybridRetriever tiers 1-3 ───────
        if _ctx.retriever is not None:
            result = await _ctx.retriever.search(
                query=query,
                tier_limit=_retrieval_tier_limit(ctx, SUPERMEM_DEFAULT_TIER_LIMIT),
            )

            if result.obs_ids:
                obs_list = await _ctx.retriever.get_observations(result.obs_ids)
                reply = _format_obs_reply(obs_list, result.source_tier)
                confidence = result.metadata.get("confidence")
                if isinstance(confidence, dict) and confidence.get("low_confidence"):
                    reply += (
                        "\n[confidence advisory: weak topical evidence for this"
                        " query — these memories may not answer it; prefer saying"
                        " you don't know or asking a clarifying question over"
                        " guessing.]"
                    )

                if _ctx.capture is not None and _ctx.session_id >= 0:
                    await _ctx.capture.record(
                        content=f"Q: {question}\nA: {reply}",
                        session_id=_ctx.session_id,
                        tool_name="use_memory_agent",
                        tier_used=result.source_tier,
                        latency_ms=(time.monotonic() - t0) * 1000,
                    )
                return reply

        return "No eligible memory results found."

    except Exception as exc:
        log.warning("use_memory_agent_error", error=str(exc))
        return f"agent_error: {type(exc).__name__}: {exc}"


@mcp.tool
async def supermem_hybrid(
    query: str,
    tier_limit: int = SUPERMEM_MAX_RETRIEVAL_TIER,
    ctx: Context = None,  # type: ignore[assignment]
    as_of: float | None = None,
    valid_at: float | None = None,
    min_confidence: float | None = None,
    max_sensitivity: str | None = None,
    search_mode: str = "hybrid",
    fusion: str | None = None,
) -> dict[str, Any]:
    """
    Hybrid memory search (calibrated fusion over tiers) with digest-verifiable citations.

    Runs the lifecycle-aware tiers concurrently (FTS5 1, entity graph 2,
    vector 3) and fuses them with calibrated score interpolation (default)
    or RRF; the optional reranker only re-orders the fused set. Raw Agent
    vault navigation (Tier 4) is unavailable until a source-aware lifecycle
    broker exists.

    Args:
        query: Natural language search query.
        tier_limit: Maximum tier to try (1–3). Requests above 3 are capped.
        as_of: Optional observation-time upper bound.
        valid_at: Optional timestamp at which expiry/validity are evaluated.
        min_confidence: Optional minimum observation confidence.
        max_sensitivity: Optional maximum visible sensitivity level.
        search_mode: hybrid, fts_only, vector_only, or fts_vector.
        fusion: Optional fusion algorithm override (rrf or score_interp).

    Returns:
        Structured result (MCP ``structuredContent``): obs_ids, source_tier,
        latency_ms, advisory ``confidence`` metadata (top_score, score_margin,
        lexical_overlap, low_confidence; score_margin is null with one distinct
        fused source), and per-observation ``citation``
        objects carrying source_uri/source_span, the sha256 source digest
        (recomputable from the vault file), the stored content digest, and
        ``verified`` flags. Confidence metadata is advisory only and never
        filters retrieval: ``low_confidence=True`` means the top result has
        weak topical evidence (little query-term overlap AND a topical score
        below the calibrated midpoint) — prefer answering "I don't know",
        asking a clarifying question, or verifying with ``verify_citation``
        rather than treating it as a reliable memory. ``low_confidence=False``
        is NOT proof of answerability: incidental shared vocabulary can clear
        the overlap check. ``top_score`` is the content-only topical score;
        ``fusion_score`` (when present) is the ordering score including any
        bounded time-window boost. Re-verify any citation later with the
        ``verify_citation`` tool.
    """
    denial = _guard_tool(ctx, "supermem_hybrid")
    if denial:
        return {"error": denial, "obs_ids": []}
    if _ctx.retriever is None:
        return {"error": "HybridRetriever not initialised", "obs_ids": []}

    try:
        result = await _ctx.retriever.search(
            query=query,
            tier_limit=_retrieval_tier_limit(ctx, tier_limit),
            as_of=as_of,
            valid_at=valid_at,
            min_confidence=min_confidence,
            max_sensitivity=max_sensitivity,
            search_mode=search_mode,
            fusion=fusion,
        )
        obs_list = (
            await _ctx.retriever.get_observations(result.obs_ids)
            if result.obs_ids
            else []
        )

        response: dict[str, Any] = {
            "query": query,
            "source_tier": result.source_tier,
            "tier_label": {1: "FTS5", 2: "entity graph", 3: "vector"}.get(
                result.source_tier, "none"
            ),
            "latency_ms": round(result.latency_ms, 1),
            "obs_ids": result.obs_ids,
            "observations": [
                {
                    "id": o.get("id"),
                    "content": o.get("content", "")[:500],
                    "citation": _citation_for_row(o),
                }
                for o in obs_list
            ],
        }
        confidence = result.metadata.get("confidence")
        if isinstance(confidence, dict):
            response["confidence"] = confidence
        return response
    except Exception as exc:
        log.warning("supermem_hybrid_error", error=str(exc))
        return {"error": str(exc), "obs_ids": []}


@mcp.tool
async def supermem_remember(
    content: str,
    slot_key: str | None = None,
    replaces_obs_id: int | None = None,
    expected_obs_id: int | None = None,
    confidence: float = 1.0,
    sensitivity: str = "normal",
    ctx: Context = None,  # type: ignore[assignment]
) -> dict[str, Any]:
    """Atomically remember a belief revision with optional slot supersession.

    ``slot_key`` identifies a mutable fact slot (for example ``user.editor``);
    the new value atomically supersedes prior active values for that slot.
    ``expected_obs_id`` is an optimistic CAS guard against stale concurrent
    revisions. Vector synchronization is best-effort and never weakens the
    authoritative SQLite lifecycle update.
    """
    denial = _guard_tool(ctx, "supermem_remember")
    if denial:
        return {"error": denial, "conflict": False}
    if _ctx.stores is None:
        return {"error": "Memory stores not initialised", "conflict": False}
    try:
        result = await _ctx.stores.write_observation_with_revision(
            content,
            slot_key=slot_key,
            replaces_obs_id=replaces_obs_id,
            expected_obs_id=expected_obs_id,
            session_id=_ctx.session_id if _ctx.session_id >= 0 else None,
            confidence=confidence,
            sensitivity=sensitivity,
        )
        result["conflict"] = False
        return result
    except ConflictError as exc:
        return {"error": str(exc), "conflict": True}
    except Exception as exc:
        log.warning("supermem_remember_error", error=str(exc))
        return {"error": str(exc), "conflict": False}


@mcp.tool
async def supermem_history(
    obs_id: int,
    ctx: Context = None,  # type: ignore[assignment]
) -> dict[str, Any]:
    """Return the complete revision chain containing an observation."""
    denial = _guard_tool(ctx, "supermem_history")
    if denial:
        return {"error": denial, "obs_id": obs_id, "history": []}
    if _ctx.db is None:
        return {"error": "Database not initialised", "obs_id": obs_id, "history": []}
    try:
        history = await _ctx.db.get_revision_history(obs_id)
        return {"obs_id": obs_id, "history": history}
    except Exception as exc:
        log.warning("supermem_history_error", obs_id=obs_id, error=str(exc))
        return {"error": str(exc), "obs_id": obs_id, "history": []}


@mcp.tool
async def verify_citation(
    obs_id: int,
    source_uri: str | None = None,
    source_digest: str | None = None,
    ctx: Context = None,  # type: ignore[assignment]
) -> dict[str, Any]:
    """Re-verify the citation for an observation.

    Recomputes the observation's content digest and the cited vault file's
    source digest, then reports whether they match the stored/claimed values.
    Pass the ``source_uri``/``source_digest`` from a previously returned
    citation to check they still match what the vault contains now.

    Args:
        obs_id: Observation id returned by supermem_hybrid.
        source_uri: Optional claimed source URI to compare.
        source_digest: Optional claimed sha256 of the source file to compare.

    Returns:
        ``{"valid": bool, "citation": {...}, "reasons": [...]}`` — ``valid``
        is True only when every recomputed/claimed field matches.
    """
    denial = _guard_tool(ctx, "verify_citation")
    if denial:
        return {"error": denial, "valid": False}
    if _ctx.db is None:
        return {"error": "Database not initialised", "valid": False}

    try:
        rows = await _ctx.db.get_observations([obs_id])
    except Exception as exc:
        log.warning("verify_citation_error", obs_id=obs_id, error=str(exc))
        return {"error": str(exc), "valid": False}
    if not rows:
        return {"valid": False, "obs_id": obs_id, "reasons": ["observation_not_found"]}

    citation = _citation_for_row(rows[0])
    reasons: list[str] = []
    if not citation["content_verified"]:
        reasons.append("content_digest_mismatch")
    if citation["source_uri"] and not citation["source_verified"]:
        reasons.append("source_unverifiable")
    if source_uri is not None and source_uri != citation["source_uri"]:
        reasons.append("source_uri_mismatch")
    if source_digest is not None and source_digest != citation["source_digest"]:
        reasons.append("source_digest_mismatch")

    return {
        "valid": not reasons,
        "obs_id": obs_id,
        "citation": citation,
        "reasons": reasons,
    }


@mcp.tool
async def get_timeline(
    obs_id: int,
    window: int = 5,
    ctx: Context = None,  # type: ignore[assignment]
) -> str:
    """
    Return chronological context around an observation.

    Provides the N observations before and after obs_id so the AI can
    understand what was happening at that point in time.

    Args:
        obs_id: The anchor observation ID (from supermem_hybrid results).
        window: Number of observations to return on each side. Default 5.

    Returns:
        JSON list of observation dicts ordered by created_at.
    """
    denial = _guard_tool(ctx, "get_timeline")
    if denial:
        return json.dumps({"error": denial})
    if _ctx.retriever is None:
        return json.dumps({"error": "HybridRetriever not initialised"})
    try:
        timeline = await _ctx.retriever.get_timeline(obs_id, window)
        return json.dumps(timeline, indent=2, default=str)
    except Exception as exc:
        log.warning("get_timeline_error", obs_id=obs_id, error=str(exc))
        return json.dumps({"error": str(exc)})


@mcp.tool
async def get_observations(
    ids: list[int],
    ctx: Context = None,  # type: ignore[assignment]
) -> str:
    """
    Batch fetch full observation content by IDs.

    Token-efficient pattern: use supermem_hybrid first to get candidate IDs,
    then call this to fetch full content only for the relevant ones.

    Args:
        ids: List of observation IDs to fetch.

    Returns:
        JSON list of full observation records.
    """
    denial = _guard_tool(ctx, "get_observations")
    if denial:
        return json.dumps({"error": denial})
    if _ctx.retriever is None:
        return json.dumps({"error": "HybridRetriever not initialised"})
    try:
        obs_list = await _ctx.retriever.get_observations(ids)
        return json.dumps(obs_list, indent=2, default=str)
    except Exception as exc:
        log.warning("get_observations_error", ids=ids, error=str(exc))
        return json.dumps({"error": str(exc)})


@mcp.tool
async def list_open_tasks(
    days: int = 14,
    limit: int = 20,
    ctx: Context = None,  # type: ignore[assignment]
) -> str:
    """List likely unresolved tasks/open loops from recent local memory."""
    denial = _guard_tool(ctx, "list_open_tasks")
    if denial:
        return json.dumps({"error": denial, "tasks": []})
    for error in (
        _validate_int_bounds(days, "days", 1, 90),
        _validate_int_bounds(limit, "limit", 1, 100),
    ):
        if error:
            return json.dumps({"error": error, "tasks": []})
    if _ctx.db is None:
        return json.dumps({"error": "Database not initialised", "tasks": []})
    try:
        from supermem.capture.insights import extract_open_tasks

        observations = await _ctx.db.get_recent_observations_by_age(
            days=days, limit=1000
        )
        tasks = extract_open_tasks(observations, limit=limit)
        return json.dumps({"days": days, "tasks": tasks}, indent=2, default=str)
    except Exception as exc:
        log.warning("list_open_tasks_error", error=str(exc))
        return json.dumps({"error": str(exc), "tasks": []})


@mcp.tool
async def suggest_followups(
    days: int = 14,
    limit: int = 10,
    ctx: Context = None,  # type: ignore[assignment]
) -> str:
    """Suggest next actions for likely unresolved tasks in recent memory."""
    denial = _guard_tool(ctx, "suggest_followups")
    if denial:
        return json.dumps({"error": denial, "suggestions": []})
    for error in (
        _validate_int_bounds(days, "days", 1, 90),
        _validate_int_bounds(limit, "limit", 1, 50),
    ):
        if error:
            return json.dumps({"error": error, "suggestions": []})
    if _ctx.db is None:
        return json.dumps({"error": "Database not initialised", "suggestions": []})
    try:
        from supermem.capture.insights import (
            extract_open_tasks,
            suggest_followups as build,
        )

        observations = await _ctx.db.get_recent_observations_by_age(
            days=days, limit=1000
        )
        tasks = extract_open_tasks(observations, limit=limit)
        suggestions = build(tasks, limit=limit)
        return json.dumps(
            {"days": days, "suggestions": suggestions}, indent=2, default=str
        )
    except Exception as exc:
        log.warning("suggest_followups_error", error=str(exc))
        return json.dumps({"error": str(exc), "suggestions": []})


@mcp.tool
async def list_day_summaries(
    days: int = 7,
    ctx: Context = None,  # type: ignore[assignment]
) -> str:
    """Return local day summaries with keywords, highlights, and open-loop counts."""
    denial = _guard_tool(ctx, "list_day_summaries")
    if denial:
        return json.dumps({"error": denial, "summaries": []})
    error = _validate_int_bounds(days, "days", 1, 31)
    if error:
        return json.dumps({"error": error, "summaries": []})
    if _ctx.db is None:
        return json.dumps({"error": "Database not initialised", "summaries": []})
    try:
        from supermem.capture.insights import summarize_days

        observations = await _ctx.db.get_recent_observations_by_age(
            days=days, limit=2000
        )
        summaries = summarize_days(observations, days=days)
        return json.dumps({"days": days, "summaries": summaries}, indent=2, default=str)
    except Exception as exc:
        log.warning("list_day_summaries_error", error=str(exc))
        return json.dumps({"error": str(exc), "summaries": []})


@mcp.tool
async def retract_observation(
    obs_id: int,
    reason: str = "",
    ctx: Context = None,  # type: ignore[assignment]
) -> str:
    """Retract an observation so it no longer appears in retrieval results."""
    denial = _guard_tool(ctx, "retract_observation")
    if denial:
        return json.dumps({"error": denial, "retracted": False})
    if _ctx.db is None:
        return json.dumps({"error": "Database not initialised", "retracted": False})
    try:
        retracted = await _ctx.stores.retract_observation(obs_id, reason=reason or None)
        return json.dumps({"obs_id": obs_id, "retracted": retracted}, indent=2)
    except Exception as exc:
        log.warning("retract_observation_error", obs_id=obs_id, error=str(exc))
        return json.dumps({"error": str(exc), "retracted": False})


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────


async def _startup() -> None:
    """Initialise storage, indexer, retriever, and session on server start.

    Critical failures (database and its embedded entity graph unavailable) are
    re-raised so the caller knows the server is non-functional. Non-critical
    failures (vector, vault indexer) are logged and the server continues in
    degraded mode.
    """
    from supermem.composition import open_memory_stores
    from supermem.capture.session import SessionManager
    from supermem.capture.compressor import MemoryCompressor
    from supermem.capture.observation import ObservationCapture
    from supermem.indexer.vault import VaultIndexer

    # Canonical store wiring: database failure is critical and propagates;
    # the entity graph shares that database lifecycle, while vector degradation
    # policy is owned by the composition module.
    _ctx.stores = await open_memory_stores()
    _ctx.db = _ctx.stores.db
    _ctx.graph = _ctx.stores.graph
    _ctx.vector = _ctx.stores.vector
    _ctx.retriever = _ctx.stores.retriever

    # ── Non-critical: model client (optional, for compression/summaries) ─────
    try:
        from supermem.model.base import create_model_client_from_env

        _ctx.model_client = create_model_client_from_env()
    except Exception as exc:
        log.info("model_client_unavailable", reason=str(exc))
        _ctx.model_client = None

    compressor = MemoryCompressor(db=_ctx.db, model_client=_ctx.model_client)
    _ctx.capture = ObservationCapture(db=_ctx.db, compressor=compressor)
    _ctx.session_mgr = SessionManager(_ctx.db)
    _ctx.session_id = await _ctx.session_mgr.start(correlation_id=str(uuid.uuid4()))

    # ── Non-critical: vault indexer ───────────────────────────────────────────
    try:
        vault = VaultIndexer(
            db=_ctx.db,
            graph=_ctx.graph,
            vector=_ctx.vector,
            vault_path=SUPERMEM_VAULT_PATH,
        )
        await vault.walk()
        vault.start_watcher()
    except Exception as exc:
        log.warning("vault_indexer_unavailable", error=str(exc))

    log.info(
        "supermem_server_ready",
        session_id=_ctx.session_id,
        vault=str(SUPERMEM_VAULT_PATH),
    )


async def _shutdown() -> None:
    """Close session with summary and clean up on server stop."""
    if _ctx.session_mgr is not None and _ctx.session_id >= 0:
        try:
            await _ctx.session_mgr.end(_ctx.session_id, _ctx.model_client)
        except Exception as exc:
            log.warning("shutdown_session_error", error=str(exc))
    if _ctx.stores is not None:
        try:
            await _ctx.stores.close()
        except Exception:
            pass
    log.info("supermem_server_stopped")


# ── Helpers ───────────────────────────────────────────────────────────────────


def _source_annotation(obs: dict) -> str:
    """Build a compact provenance annotation for a cited observation."""
    source_id = obs.get("source_id")
    observed_at = obs.get("observed_at")
    fragments: list[str] = []
    if source_id:
        fragments.append(str(source_id))
    if observed_at is not None:
        try:
            fragments.append(
                f"observed {time.strftime('%Y-%m-%d', time.gmtime(float(observed_at)))}"
            )
        except (TypeError, ValueError, OverflowError):
            pass
    if not fragments:
        return ""
    return f"[source: {' | '.join(fragments)}]"


def _format_obs_reply(obs_list: list[dict], tier: int) -> str:
    """Format retrieved observations into a human-readable reply."""
    tier_label = {1: "FTS5", 2: "graph", 3: "vector"}.get(tier, "?")
    parts = [f"[from {tier_label} memory]"]
    for obs in obs_list[:5]:  # cap at 5 to keep context size reasonable
        content = obs.get("content", "").strip()
        if content:
            annotation = _source_annotation(obs)
            parts.append(f"{content}\n{annotation}" if annotation else content)
    return "\n\n".join(parts)


# ── Entry point ───────────────────────────────────────────────────────────────


async def _main() -> None:
    """Run one supported FastMCP transport inside its own async lifecycle."""
    transport = mcp_transport_from_env()
    if transport == "http":
        if not SUPERMEM_API_KEY:
            raise ValueError(
                "SUPERMEM_API_KEY is required for the primary MCP HTTP transport."
            )
        host = _validated_loopback_host(mcp_host_from_env())
        path = mcp_path_from_env()
        port_str = mcp_port_from_env()
        if not port_str or port_str == "0":
            port = _ephemeral_loopback_port(host)
        else:
            try:
                port = int(port_str)
            except ValueError:
                port = _ephemeral_loopback_port(host)
        await mcp.run_async(
            transport="http",
            host=host,
            port=port,
            path=path,
            middleware=primary_http_middleware(),
            stateless_http=True,
        )
    elif transport == "stdio":
        await mcp.run_async(transport="stdio")
    else:
        raise ValueError("Unsupported MCP_TRANSPORT; expected 'stdio' or 'http'.")


def _run_entrypoint() -> None:
    """Bridge Uvicorn's restored SIGTERM into FastMCP lifespan cleanup."""
    termination_signal: int | None = None

    def _sigterm_bridge(signum: int, _frame: object) -> None:
        nonlocal termination_signal
        termination_signal = signum
        raise KeyboardInterrupt

    previous_sigterm = signal.signal(signal.SIGTERM, _sigterm_bridge)
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        # Preserve ordinary Ctrl-C behavior; consume only the SIGTERM bridge.
        if termination_signal is None:
            raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)

    if termination_signal is not None:
        raise SystemExit(128 + termination_signal)


if __name__ == "__main__":
    _run_entrypoint()
