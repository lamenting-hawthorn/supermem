"""Public Python SDK facade — the supported embedding surface for supermem.

``Memory`` wraps the canonical composition root so integrators never wire
``DatabaseManager``/graph/vector/retriever internals themselves:

    from supermem import Memory

    mem = await Memory.open("./brain.db")
    await mem.remember("Switched to the Sony A7III", slot_key="camera")
    hits = await mem.recall("suggest lenses for my camera", limit=5)
    await mem.close()

The surface is deliberately five methods deep. Everything lifecycle-aware
(supersession, retraction, validity windows, sensitivity, confidence
metadata) behaves exactly as it does through the MCP/Worker adapters —
those adapters are thin shells over this same composition.

Apache 2.0 — original implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from supermem.composition import MemoryStores, open_memory_stores
from supermem.config import canonicalize_storage_path


class Memory:
    """Lifecycle-aware embedded memory engine — the supported SDK surface."""

    def __init__(self, stores: MemoryStores, db_path: Path):
        self._stores = stores
        self._db_path = db_path
        self._closed = False

    @classmethod
    async def open(cls, db_path: str | Path, *, vector: bool = True) -> "Memory":
        """Open (or create) a memory database with the canonical store stack.

        The vector store derives beside ``db_path``
        (``<full-name>.vectors.db``, e.g. ``brain.db.vectors.db``),
        so independent memory databases never share vector state. Paths are
        canonicalized at open, so relative spellings survive later chdir()
        and symlink aliases converge on one vector sidecar. ``vector``
        defaults to True because hybrid semantic recall is the core product
        surface; the first open with a local embedder may download the
        embedding model once. Vector initialisation degrades gracefully to
        FTS+graph when no embedding provider is available — opening never
        fails because an embedder is missing.

        ``":memory:"`` is rejected explicitly: the sqlite-vec backend opens
        per-operation connections, so an in-memory vector store cannot
        persist across operations — use a temporary file path instead.
        """
        if str(db_path) == ":memory:":
            raise ValueError(
                "Memory does not support ':memory:': the sqlite-vec backend "
                "opens per-operation connections, so in-memory vector state "
                "cannot persist across operations. Use a temporary file path."
            )
        if str(db_path).endswith(".vectors.db"):
            raise ValueError(
                "database names ending in '.vectors.db' are reserved for "
                "vector sidecar files; choose another name"
            )
        path = canonicalize_storage_path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stores = await open_memory_stores(path, vector_enabled=vector)
        return cls(stores, path)

    async def __aenter__(self) -> "Memory":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                "Memory is closed; open a new instance with Memory.open()"
            )

    async def remember(
        self,
        content: str,
        *,
        slot_key: str | None = None,
        observed_at: float | None = None,
        obs_type: str = "observation",
        confidence: float = 1.0,
        sensitivity: str = "normal",
    ) -> dict[str, Any]:
        """Persist content as an atomic memory unit.

        Passing a ``slot_key`` turns the write into a belief revision: any
        active memory owning the same slot is superseded atomically (CAS),
        so ``remember(..., slot_key="camera")`` is also the update path.
        Exact duplicates dedup to the existing row. Returns the write
        receipt: ``obs_id``, ``superseded_ids``, dedup flags.
        """
        self._ensure_open()
        return await self._stores.write_observation_with_revision(
            content,
            slot_key=slot_key,
            observed_at=observed_at,
            obs_type=obs_type,
            confidence=confidence,
            sensitivity=sensitivity,
        )

    async def recall(
        self,
        query: str,
        *,
        limit: int = 5,
        search_mode: str = "hybrid",
        min_confidence: float | None = None,
        max_sensitivity: str | None = None,
        enable_activation: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid-retrieve memories for a query, ranked by fused relevance.

        Returns observation dicts (``id``, ``content``, ``observed_at``,
        ``type``, ``slot_key`` …) in ranking order — empty when nothing
        matches. Lifecycle filtering is always enforced: retracted,
        superseded, expired, or over-sensitivity memories never surface.
        """
        bundle = await self.recall_with_confidence(
            query,
            limit=limit,
            search_mode=search_mode,
            min_confidence=min_confidence,
            max_sensitivity=max_sensitivity,
            enable_activation=enable_activation,
        )
        return bundle["hits"]

    async def recall_with_confidence(
        self,
        query: str,
        *,
        limit: int = 5,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Recall plus the retrieval metadata (confidence, fusion, heat flags).

        Convenience for integrators that gate downstream behavior on the
        advisory confidence block rather than reading it off the wire.
        """
        self._ensure_open()
        result = await self._stores.retriever.search(query, limit=limit, **kwargs)
        rows = await self._stores.retriever.get_observations(result.obs_ids)
        by_id = {int(row["id"]): row for row in rows if "id" in row}
        ordered = [
            dict(by_id[int(oid)], rank=rank + 1)
            for rank, oid in enumerate(result.obs_ids)
            if int(oid) in by_id
        ]
        return {"hits": ordered, "metadata": dict(result.metadata)}

    async def forget(self, obs_id: int, *, reason: str | None = None) -> bool:
        """Retract a memory across every store.

        Returns False when no such memory exists or it is already retracted
        — a second ``forget`` of the same id is a no-op, not a repeated
        retraction.
        """
        self._ensure_open()
        return await self._stores.retract_observation(obs_id, reason=reason)

    async def close(self) -> None:
        """Close the underlying stores. Idempotent."""
        if self._closed:
            return
        self._closed = True
        await self._stores.close()


__all__ = ["Memory"]
