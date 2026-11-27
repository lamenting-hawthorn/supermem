"""Canonical composition of the memory stores and retrieval stack.

Single owner of construction order, degradation policy, and cross-store
operations for the storage substrate shared by the MCP server and the
Worker HTTP API:

- database initialisation is critical — failure propagates;
- graph/vector initialisation degrade gracefully (logged, never fatal);
- the hybrid retriever is wired from the same instances;
- retraction is a cross-store operation: lifecycle status in SQLite first,
  vector cleanup after, and vector failure never undoes a retraction.

Composition roots (MCP server, Worker) destructure the result; they must
not re-implement the wiring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from supermem.core.vector_store import VectorStore
from supermem.logging import get_logger
from supermem.retrieval.hybrid import HybridRetriever
from supermem.storage.database import DatabaseManager
from supermem.storage.graph import KuzuGraphManager
from supermem.storage.vector_factory import create_vector_manager

log = get_logger(__name__)


@dataclass
class MemoryStores:
    """The wired storage substrate: stores plus their fused retriever."""

    db: DatabaseManager
    graph: KuzuGraphManager
    vector: VectorStore | None
    retriever: HybridRetriever

    async def retract_observation(self, obs_id: int, reason: str | None = None) -> bool:
        """Retract an observation across every store.

        Lifecycle status is authoritative in SQLite; vector cleanup is
        best-effort and its failure never undoes the retraction. Returns
        False when no such observation exists — vector cleanup is skipped
        in that case.
        """
        retracted = await self.db.retract_observation(obs_id, reason=reason)
        if retracted and self.vector is not None:
            try:
                await self.vector.delete_obs(obs_id)
            except Exception as exc:
                log.warning(
                    "retract_vector_delete_failed", obs_id=obs_id, error=str(exc)
                )
        return retracted

    async def close(self) -> None:
        await self.db.close()


async def open_memory_stores(
    db_path: Path | None = None,
    graph_path: Path | None = None,
) -> MemoryStores:
    """Open the canonical store stack with consistent degradation policy.

    Database failure is critical and propagates; graph and vector failures
    are logged and degrade to unavailable/None so a partial backend never
    prevents the memory system from serving.
    """
    db = DatabaseManager(db_path)
    await db.init()

    graph = KuzuGraphManager(graph_path)
    try:
        graph.init()
    except Exception as exc:
        log.warning("graph_init_failed", error=str(exc))

    vector = create_vector_manager()
    try:
        vector.init()
    except Exception as exc:
        log.warning("vector_init_failed", error=str(exc))
        vector = None

    retriever = HybridRetriever(db=db, graph=graph, vector=vector)
    return MemoryStores(db=db, graph=graph, vector=vector, retriever=retriever)
