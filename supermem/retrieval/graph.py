"""GraphRetriever — Tier 2: entity-graph expansion of FTS hits."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from supermem.core.retriever import BaseRetriever, RetrievalResult
from supermem.logging import get_logger

if TYPE_CHECKING:
    from supermem.core.graph_store import GraphStore
    from supermem.storage.database import DatabaseManager

log = get_logger(__name__)


class GraphRetriever(BaseRetriever):
    """
    Tier 2 — entity-graph expansion.

    Takes obs_ids from tier 1, seeds the entity graph with their mentions,
    expands via BFS to related entities, then resolves back to obs_ids.
    Returns NEW obs_ids not already found by FTS.
    """

    def __init__(self, db: "DatabaseManager", graph: "GraphStore") -> None:
        self._db = db
        self._graph = graph

    @property
    def tier(self) -> int:
        return 2

    @property
    def available(self) -> bool:
        return self._graph.available

    async def search(self, query: str, limit: int = 10) -> RetrievalResult:
        """
        Graph expansion is not a standalone search — it is seeded by tier 1 hits.
        When called standalone (e.g. in tests), falls back to empty result.
        Use expand_from() to provide seed obs_ids.
        """
        return RetrievalResult(source_tier=self.tier)

    async def expand_from(
        self,
        seed_obs_ids: list[int],
        exclude_ids: set[int] | None = None,
        hops: int = 2,
        limit: int = 20,
        edge_types: Iterable[str] | str | None = None,
        *,
        edge_type: str | None = None,
    ) -> RetrievalResult:
        """Expand seeds through row-level and entity-level typed adjacency.

        ``obs_edges`` supplies direct observation relationships learned at write
        time (``related``/``supersedes``). The original entity path still maps
        seed observations to vault entity mentions, traverses ``entity_edges``,
        and resolves entity names back to observations. Row-level hits are
        ordered first because they are explicit relationships rather than
        mention-mediated evidence; both paths are merged without duplicates.
        """
        t0 = self._now_ms()
        if not self.available or not seed_obs_ids:
            return RetrievalResult(
                source_tier=self.tier, latency_ms=self._now_ms() - t0
            )

        try:
            exclude = exclude_ids or set()
            requested_types = edge_types if edge_types is not None else edge_type
            obs_edge_ids = await self._db.expand_obs_ids(
                seed_obs_ids,
                hops=hops,
                edge_types=requested_types,
            )

            entity_names = await self._db.entities_for_obs_ids(seed_obs_ids)
            related_entities: list[str] = []
            entity_obs_ids: list[int] = []
            if entity_names:
                related_entities = await self._graph.expand(
                    entity_names,
                    hops=hops,
                    edge_types=requested_types,
                )
                if related_entities:
                    entity_obs_ids = await self._db.obs_ids_for_entities(
                        related_entities
                    )

            new_ids: list[int] = []
            seen: set[int] = set()
            for obs_id in [*obs_edge_ids, *entity_obs_ids]:
                if obs_id in exclude or obs_id in seen:
                    continue
                seen.add(obs_id)
                new_ids.append(obs_id)
                if len(new_ids) >= limit:
                    break

            latency = self._now_ms() - t0
            log.debug(
                "graph_expand",
                seeds=len(seed_obs_ids),
                entities=len(entity_names),
                related=len(related_entities),
                obs_edges=len(obs_edge_ids),
                new_obs=len(new_ids),
                latency_ms=round(latency, 2),
            )
            return RetrievalResult(
                obs_ids=new_ids,
                source_tier=self.tier,
                latency_ms=latency,
                metadata={
                    "entity_seeds": entity_names,
                    "related_entities": related_entities,
                    "obs_edge_ids": obs_edge_ids,
                },
            )
        except Exception as exc:
            log.warning("graph_retriever_failed", error=str(exc))
            return RetrievalResult(
                source_tier=self.tier, latency_ms=self._now_ms() - t0
            )
