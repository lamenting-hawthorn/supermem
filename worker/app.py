"""
Recall v2 Worker HTTP API — optional service on port 37777.

If this service is NOT running, the MCP stdio server operates normally
with zero degradation. Start with: supermem serve --worker

Endpoints:
  GET  /              static/index.html — session viewer + search UI
  GET  /health        liveness + readiness
  GET  /.well-known/oauth-protected-resource  RFC 9728 metadata stub
  GET  /sessions      recent sessions with summaries (paginated)
  GET  /observations  paginated active observations, filterable
  POST /search        FTS5 + graph + vector hybrid search
  POST /index/rebuild re-index entire vault
  GET  /backup        stream tar.gz of vault + SQLite snapshot
  GET  /stats         memory metrics
  GET  /open-tasks    local open-loop/task extraction
  GET  /followups     actionable follow-up suggestions
  GET  /day-summaries local daily summaries
  POST /observations/{id}/retract mark an observation retracted

Auth: Bearer token from SUPERMEM_API_KEY header. The authenticated search
surface fails closed when the key is unset and never invokes retrieval Tier 4.
"""

from __future__ import annotations

import asyncio
import io
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from supermem.config import (
    SUPERMEM_API_KEY,
    SUPERMEM_DB_PATH,
    SUPERMEM_DEFAULT_TIER_LIMIT,
    SUPERMEM_MAX_RETRIEVAL_TIER,
    SUPERMEM_VAULT_PATH,
    SUPERMEM_WORKER_HOST,
    SUPERMEM_WORKER_PORT,
)
from supermem.indexer.vault import VaultIndexer
from supermem.logging import get_logger
from supermem.retrieval.hybrid import HybridRetriever
from supermem.storage.database import DatabaseManager, backup_database_file
from supermem import __version__ as supermem_version
from supermem.composition import MemoryStores, open_memory_stores
from supermem.core.graph_store import GraphStore
from supermem.core.vector_store import VectorStore

log = get_logger(__name__)

# ── Shared state ──────────────────────────────────────────────────────────────

_stores: MemoryStores | None = None
_db: DatabaseManager | None = None
_graph: GraphStore | None = None
_vector: VectorStore | None = None
_retriever: HybridRetriever | None = None

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(title="supermem Worker", version=supermem_version, docs_url="/docs")

_STATIC_DIR = Path(__file__).parent / "static"


@app.on_event("startup")
async def _startup() -> None:
    global _stores, _db, _graph, _vector, _retriever
    _stores = await open_memory_stores()
    _db = _stores.db
    _graph = _stores.graph
    _vector = _stores.vector
    _retriever = _stores.retriever
    log.info("worker_started", port=SUPERMEM_WORKER_PORT)


@app.on_event("shutdown")
async def _shutdown() -> None:
    if _stores:
        await _stores.close()
    log.info("worker_stopped")


# ── Auth dependency ───────────────────────────────────────────────────────────


async def _require_auth(request: Request) -> None:
    if not SUPERMEM_API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Worker HTTP API requires SUPERMEM_API_KEY",
        )
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer ") or auth[7:] != SUPERMEM_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> HTMLResponse:
    html_path = _STATIC_DIR / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text())
    return HTMLResponse("<h1>Recall Worker</h1><p>static/index.html not found.</p>")


@app.get("/.well-known/oauth-protected-resource")
async def oauth_protected_resource_metadata(request: Request) -> JSONResponse:
    """Return protected-resource metadata without claiming OAuth validation."""
    resource = str(request.base_url).rstrip("/")
    payload: dict[str, Any] = {
        "resource": resource,
        "bearer_methods_supported": ["header"],
        "authorization_details": "Static SUPERMEM_API_KEY bearer tokens only; OAuth issuer, audience, and scope validation are not implemented yet.",
    }
    return JSONResponse(payload)


@app.get("/health")
async def health() -> JSONResponse:
    db_ok = await _db.health() if _db else False
    graph_ok = db_ok if _graph else False
    vector_ok = _vector.available if _vector else False
    status = "ok" if db_ok else "degraded"
    return JSONResponse(
        {
            "status": status,
            "db": db_ok,
            "graph": graph_ok,
            "vector": vector_ok,
            "timestamp": time.time(),
        }
    )


@app.get("/sessions")
async def list_sessions(
    limit: int = Query(20, ge=1, le=200),
    _: None = Depends(_require_auth),
) -> JSONResponse:
    if not _db:
        raise HTTPException(503, "Database not available")
    try:
        return JSONResponse(await _db.list_recent_sessions(limit=limit))
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.get("/observations")
async def list_observations(
    session_id: int | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    obs_type: str | None = Query(None),
    _: None = Depends(_require_auth),
) -> JSONResponse:
    if not _db:
        raise HTTPException(503, "Database not available")
    try:
        rows = await _db.list_active_observations(
            session_id=session_id,
            obs_type=obs_type,
            limit=limit,
            offset=offset,
        )
        return JSONResponse(rows)
    except Exception as exc:
        raise HTTPException(500, str(exc))


class SearchRequest(BaseModel):
    query: str
    tier_limit: int = SUPERMEM_DEFAULT_TIER_LIMIT


@app.post("/search")
async def search(
    body: SearchRequest,
    _: None = Depends(_require_auth),
) -> JSONResponse:
    if not _retriever:
        raise HTTPException(503, "Retriever not available")
    try:
        # The source-aware retrieval product profile stops at Tier 3.
        tier_limit = min(body.tier_limit, SUPERMEM_MAX_RETRIEVAL_TIER)
        result = await _retriever.search(body.query, tier_limit=tier_limit)
        obs_list = (
            await _retriever.get_observations(result.obs_ids) if result.obs_ids else []
        )
        payload: dict[str, Any] = {
            "query": body.query,
            "source_tier": result.source_tier,
            "tier_label": {1: "FTS5", 2: "graph", 3: "vector"}.get(
                result.source_tier, "none"
            ),
            "latency_ms": round(result.latency_ms, 1),
            "obs_ids": result.obs_ids,
            "observations": [
                {
                    "id": o.get("id"),
                    "content": o.get("content", ""),
                    "type": o.get("type"),
                }
                for o in obs_list
            ],
        }
        confidence = result.metadata.get("confidence")
        if isinstance(confidence, dict):
            payload["confidence"] = confidence
        return JSONResponse(payload)
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.get("/open-tasks")
async def open_tasks(
    days: int = Query(14, ge=1, le=90),
    limit: int = Query(20, ge=1, le=100),
    _: None = Depends(_require_auth),
) -> JSONResponse:
    if not _db:
        raise HTTPException(503, "Database not available")
    from supermem.capture.insights import extract_open_tasks

    observations = await _db.get_recent_observations_by_age(days=days, limit=1000)
    return JSONResponse(
        {"days": days, "tasks": extract_open_tasks(observations, limit=limit)}
    )


@app.get("/followups")
async def followups(
    days: int = Query(14, ge=1, le=90),
    limit: int = Query(10, ge=1, le=50),
    _: None = Depends(_require_auth),
) -> JSONResponse:
    if not _db:
        raise HTTPException(503, "Database not available")
    from supermem.capture.insights import extract_open_tasks, suggest_followups

    observations = await _db.get_recent_observations_by_age(days=days, limit=1000)
    tasks = extract_open_tasks(observations, limit=limit)
    return JSONResponse(
        {"days": days, "suggestions": suggest_followups(tasks, limit=limit)}
    )


@app.get("/day-summaries")
async def day_summaries(
    days: int = Query(7, ge=1, le=31),
    _: None = Depends(_require_auth),
) -> JSONResponse:
    if not _db:
        raise HTTPException(503, "Database not available")
    from supermem.capture.insights import summarize_days

    observations = await _db.get_recent_observations_by_age(days=days, limit=2000)
    return JSONResponse(
        {"days": days, "summaries": summarize_days(observations, days=days)}
    )


class RetractionRequest(BaseModel):
    reason: str = ""


@app.post("/observations/{obs_id}/retract")
async def retract_observation_endpoint(
    obs_id: int,
    body: RetractionRequest | None = None,
    _: None = Depends(_require_auth),
) -> JSONResponse:
    if not _stores:
        raise HTTPException(503, "Database not available")
    retracted = await _stores.retract_observation(
        obs_id, reason=(body.reason if body else None)
    )
    if not retracted:
        raise HTTPException(404, "Observation not found")
    return JSONResponse({"obs_id": obs_id, "retracted": True})


@app.post("/index/rebuild")
async def rebuild_index(_: None = Depends(_require_auth)) -> JSONResponse:
    if not _db or not _graph:
        raise HTTPException(503, "Storage not available")
    try:
        indexer = VaultIndexer(
            db=_db, graph=_graph, vector=_vector, vault_path=SUPERMEM_VAULT_PATH
        )
        count = await asyncio.wait_for(indexer.walk(force=True), timeout=300)
        return JSONResponse({"status": "ok", "files_indexed": count})
    except asyncio.TimeoutError:
        raise HTTPException(504, "Index rebuild timed out (>300s)")
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.get("/backup")
async def backup(_: None = Depends(_require_auth)) -> StreamingResponse:
    """Stream a tar.gz of the vault markdown files + SQLite snapshot."""
    import datetime

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"supermem_backup_{timestamp}.tar.gz"

    def _build_archive(buf: io.BytesIO, snapshot_path: Path | None) -> bytes:
        """Synchronously build the tar.gz payload (runs in a worker thread)."""
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            # Add vault markdown files
            if SUPERMEM_VAULT_PATH.exists():
                for md in SUPERMEM_VAULT_PATH.rglob("*.md"):
                    try:
                        tar.add(
                            str(md),
                            arcname=f"vault/{md.relative_to(SUPERMEM_VAULT_PATH)}",
                        )
                    except Exception:
                        pass
            if snapshot_path is not None:
                tar.add(str(snapshot_path), arcname="supermem.db")
        buf.seek(0)
        return buf.read()

    buf = io.BytesIO()
    with tempfile.TemporaryDirectory(prefix="supermem-backup-") as tmpdir:
        # Take a transactionally consistent SQLite snapshot first. Copying the
        # base file directly would silently omit committed pages still in its WAL.
        snapshot: Path | None = None
        if SUPERMEM_DB_PATH.exists():
            snapshot = Path(tmpdir) / "supermem.db"
            await backup_database_file(SUPERMEM_DB_PATH, snapshot)
        # Vault walking, file reads, and gzip compression are blocking work;
        # keep them off the event loop so other endpoints stay responsive.
        payload = await asyncio.to_thread(_build_archive, buf, snapshot)

    def _generate():
        yield payload

    return StreamingResponse(
        _generate(),
        media_type="application/gzip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/stats")
async def stats(_: None = Depends(_require_auth)) -> JSONResponse:
    if not _db:
        raise HTTPException(503, "Database not available")
    try:
        s = await _db.get_stats()
        return JSONResponse(s)
    except Exception as exc:
        raise HTTPException(500, str(exc))


# ── Run ───────────────────────────────────────────────────────────────────────


def run() -> None:
    import uvicorn

    uvicorn.run(app, host=SUPERMEM_WORKER_HOST, port=SUPERMEM_WORKER_PORT)


if __name__ == "__main__":
    run()
