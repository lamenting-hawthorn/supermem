"""VectorRetriever — Tier 3: semantic vector search (optional)."""

from __future__ import annotations

from supermem.core.retriever import BaseRetriever, RetrievalResult
from supermem.core.vector_store import VectorStore
from supermem.logging import get_logger

log = get_logger(__name__)


class VectorRetriever(BaseRetriever):
    """
    Tier 3 — semantic vector search.

    Optional. Disabled by default (SUPERMEM_VECTOR=false).
    Finds semantically related content that keyword search would miss.
    """

    def __init__(self, vector: VectorStore | None = None) -> None:
        self._vector = vector

    @property
    def tier(self) -> int:
        return 3

    @property
    def available(self) -> bool:
        return self._vector is not None and self._vector.available

    async def search(self, query: str, limit: int = 10) -> RetrievalResult:
        t0 = self._now_ms()
        if not self.available or self._vector is None:
            return RetrievalResult(
                source_tier=self.tier, latency_ms=self._now_ms() - t0
            )
        try:
            results = await self._vector.search(query, limit=limit)
            obs_ids = []
            scores: dict[int, float] = {}
            for oid, dist in results:
                similarity = max(0.0, 1.0 - float(dist))
                if oid not in scores:
                    obs_ids.append(oid)
                scores[oid] = max(scores.get(oid, 0.0), similarity)
            latency = self._now_ms() - t0
            log.debug(
                "vector_search",
                query=query,
                found=len(obs_ids),
                latency_ms=round(latency, 2),
            )
            return RetrievalResult(
                obs_ids=obs_ids,
                source_tier=self.tier,
                latency_ms=latency,
                metadata={"scores": scores},
            )
        except Exception as exc:
            log.warning("vector_retriever_failed", error=str(exc))
            return RetrievalResult(
                source_tier=self.tier, latency_ms=self._now_ms() - t0
            )
