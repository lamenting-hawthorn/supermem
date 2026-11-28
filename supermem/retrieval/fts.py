"""FTSRetriever — Tier 1: SQLite FTS5 keyword search."""

from __future__ import annotations

from typing import TYPE_CHECKING

from supermem.core.retriever import BaseRetriever, RetrievalResult
from supermem.logging import get_logger

if TYPE_CHECKING:
    from supermem.storage.database import DatabaseManager

log = get_logger(__name__)


class FTSRetriever(BaseRetriever):
    """
    Tier 1 — SQLite FTS5 full-text search.

    Always on. Sub-millisecond. No external dependencies.
    Returns candidate observation IDs ranked by BM25.
    """

    def __init__(self, db: "DatabaseManager") -> None:
        self._db = db

    @property
    def tier(self) -> int:
        return 1

    @property
    def available(self) -> bool:
        return True  # SQLite FTS5 always available

    async def search(
        self,
        query: str,
        limit: int = 10,
        *,
        as_of: float | None = None,
        valid_at: float | None = None,
        min_confidence: float | None = None,
        max_sensitivity: str | None = None,
    ) -> RetrievalResult:
        t0 = self._now_ms()
        try:
            scored = await self._db.fts_search_scored(
                query,
                limit=limit,
                as_of=as_of,
                valid_at=valid_at,
                min_confidence=min_confidence,
                max_sensitivity=max_sensitivity,
            )
            latency = self._now_ms() - t0
            log.debug(
                "fts_search",
                query=query,
                found=len(scored),
                latency_ms=round(latency, 2),
            )
            return RetrievalResult(
                obs_ids=[oid for oid, _sc in scored],
                source_tier=self.tier,
                latency_ms=latency,
                metadata={"scores": {oid: sc for oid, sc in scored}},
            )
        except ValueError:
            raise
        except Exception as exc:
            log.warning("fts_retriever_failed", error=str(exc))
            return RetrievalResult(
                source_tier=self.tier, latency_ms=self._now_ms() - t0
            )
