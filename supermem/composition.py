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
from typing import Any

from supermem.core.vector_store import VectorStore
from supermem.logging import get_logger
from supermem.privacy import PrivacyFilter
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

    async def write_observation_with_revision(
        self,
        content: str,
        *,
        slot_key: str | None = None,
        replaces_obs_id: int | None = None,
        expected_obs_id: int | None = None,
        conflict_threshold: float = 0.82,
        session_id: int | None = None,
        tool_name: str = "supermem_remember",
        obs_type: str = "observation",
        source_id: str | None = None,
        observed_at: float | None = None,
        confidence: float = 1.0,
        trust_level: str = "agent",
        sensitivity: str = "normal",
    ) -> dict[str, Any]:
        """Write an atomic belief revision and best-effort vector synchronization.

        SQLite is authoritative. Near-duplicate surfacing and vector cleanup are
        advisory/best-effort: a vector backend failure never rolls back a
        committed supersession.
        """
        content = PrivacyFilter.strip(content)
        conflict_candidates: list[dict[str, Any]] = []
        if self.vector is not None and self.vector.available:
            try:
                vector_hits = await self.vector.search(content, limit=5)
                candidate_ids = [oid for oid, _dist in vector_hits]
                active_ids = set(await self.db.active_obs_ids(candidate_ids))
                rows_by_id = {
                    int(row["id"]): row
                    for row in await self.db.get_observations(list(active_ids))
                }
                seen_candidates: set[int] = set()
                for oid, dist in vector_hits:
                    similarity = 1.0 - float(dist)
                    row = rows_by_id.get(oid)
                    if (
                        oid in seen_candidates
                        or oid not in active_ids
                        or row is None
                        or similarity < conflict_threshold
                        or oid == replaces_obs_id
                        or (slot_key is not None and row.get("slot_key") == slot_key)
                    ):
                        continue
                    seen_candidates.add(oid)
                    conflict_candidates.append(
                        {
                            "id": oid,
                            "content": row.get("content", ""),
                            "similarity": round(similarity, 4),
                            "slot_key": row.get("slot_key"),
                        }
                    )
            except Exception as exc:
                log.warning("belief_conflict_scan_failed", error=str(exc))

        new_id, superseded_ids = await self.db.write_belief_update(
            content,
            session_id=session_id,
            tool_name=tool_name,
            obs_type=obs_type,
            source_id=source_id,
            observed_at=observed_at,
            confidence=confidence,
            trust_level=trust_level,
            sensitivity=sensitivity,
            slot_key=slot_key,
            replaces_obs_id=replaces_obs_id,
            expected_obs_id=expected_obs_id,
        )

        if self.vector is not None and self.vector.available:
            try:
                await self.vector.upsert_chunks([content], obs_id=new_id)
            except Exception as exc:
                log.warning(
                    "belief_vector_upsert_failed", obs_id=new_id, error=str(exc)
                )
            for superseded_id in superseded_ids:
                try:
                    await self.vector.delete_obs(superseded_id)
                except Exception as exc:
                    log.warning(
                        "belief_vector_delete_failed",
                        obs_id=superseded_id,
                        error=str(exc),
                    )

        return {
            "obs_id": new_id,
            "superseded_ids": superseded_ids,
            "conflict_candidates": conflict_candidates,
        }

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
