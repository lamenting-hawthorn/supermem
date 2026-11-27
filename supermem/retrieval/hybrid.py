"""HybridRetriever — RRF-fused lifecycle-aware retrieval over tiers 1–3.

Content tiers (FTS5, vector) run concurrently and their ranked
id-lists are fused with Reciprocal Rank Fusion (RRF). Lifecycle/authority
filtering is applied AFTER fusion so retracted/superseded/archived/expired/
out-of-validity rows can never surface regardless of where a tier ranked
them. The Kuzu graph tier is not a query-ranked signal — it expands entity
neighbours from seeds — so it stays as a post-fusion enrichment step that
appends related ids behind the fused ranking.

Tier 4 (raw-vault Agent) remains outside the fusion ladder: requests are
capped at tier 3 and no agent fallback is invoked.

Apache 2.0 — original implementation.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from typing import TYPE_CHECKING

from supermem.config import SUPERMEM_MAX_RETRIEVAL_TIER
from supermem.core.retriever import RetrievalResult
from supermem.core.vector_store import VectorStore
from supermem.logging import get_logger
from supermem.storage.database import allowed_sensitivities

if TYPE_CHECKING:
    from supermem.storage.database import DatabaseManager
    from supermem.storage.graph import KuzuGraphManager

log = get_logger(__name__)

RRF_K = 60
"""Reciprocal Rank Fusion smoothing constant (standard k=60)."""

SEARCH_MODES: tuple[str, ...] = (
    "hybrid",
    "fts_only",
    "vector_only",
    "fts_vector",
)
"""Supported channel-selection modes for hybrid retrieval."""

_TIER_NAMES = {1: "fts", 2: "graph", 3: "vector"}
_TIER_NUMBERS = {name: num for num, name in _TIER_NAMES.items()}


def rrf_fuse(*ranked_lists: list[int]) -> list[int]:
    """Fuse ranked id-lists with Reciprocal Rank Fusion.

    score(d) = Σ 1/(RRF_K + rankᵢ(d)) over every list containing d,
    where rank starts at 1. Results are ordered by fused score descending;
    ties break deterministically by first-seen order across the lists
    in call order.
    """
    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    for ranked in ranked_lists:
        for rank, obs_id in enumerate(ranked, start=1):
            if obs_id not in first_seen:
                first_seen[obs_id] = len(first_seen)
            scores[obs_id] = scores.get(obs_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores, key=lambda oid: (-scores[oid], first_seen[oid]))


class HybridRetriever:
    """
    Fuses the supported lifecycle-aware retrieval tiers with RRF.

    Usage:
        retriever = HybridRetriever(db=db, graph=graph, vector=vector_store)
        result = await retriever.search("who is alice?", tier_limit=3)
        obs = await retriever.get_observations(result.obs_ids)
    """

    def __init__(
        self,
        db: "DatabaseManager",
        graph: "KuzuGraphManager",
        vector: VectorStore | None = None,
    ) -> None:
        from supermem.retrieval.fts import FTSRetriever
        from supermem.retrieval.graph import GraphRetriever
        from supermem.retrieval.vector import VectorRetriever

        self._db = db
        self._fts = FTSRetriever(db)
        self._graph_retriever = GraphRetriever(db, graph)
        self._vector = VectorRetriever(vector)

    # ── Main entry point ──────────────────────────────────────────────────────

    async def search(
        self,
        query: str,
        tier_limit: int = SUPERMEM_MAX_RETRIEVAL_TIER,
        limit: int = 20,
        *,
        search_mode: str = "hybrid",
        as_of: float | None = None,
        valid_at: float | None = None,
        min_confidence: float | None = None,
        max_sensitivity: str | None = None,
    ) -> RetrievalResult:
        """
        Search through supported tiers 1 → 3 with explicit channel selection.

        - ``hybrid`` runs available content tiers and graph expansion;
          ``fts_only`` and ``vector_only`` isolate one channel; ``fts_vector``
          fuses FTS+vector without graph expansion.
        - Lifecycle/bi-temporal filters are pushed into FTS and enforced
          through the post-fusion authority filter for every channel.
        - Graph expansion only fills spare capacity in the requested ``limit``
          and is attribution-visible only when accepted neighbours survive the
          lifecycle filter into the final result.
        - Optional cross-encoder rerank (SUPERMEM_RERANKER=1) re-orders the
          top fused candidates after the lifecycle filter; default OFF.
        - Skips unavailable tiers (logs WARNING); graceful degradation.
        """
        if search_mode not in SEARCH_MODES:
            raise ValueError(f"Unknown search_mode: {search_mode!r}")
        if max_sensitivity is not None:
            allowed_sensitivities(max_sensitivity)

        tier_limit = min(tier_limit, SUPERMEM_MAX_RETRIEVAL_TIER)
        t0 = time.monotonic() * 1000

        # ── Concurrent content tiers: FTS5 (+ Vector when selected) ─────────
        # Fusion needs deeper candidate pools than the final k: evidence ranked
        # 11-30 within a leg is otherwise invisible to RRF and can never surface
        # in the fused top-`limit`.
        leg_limit = max(limit * 3, 30)
        run_fts = search_mode in ("hybrid", "fts_only", "fts_vector")
        run_vector = search_mode in ("hybrid", "vector_only", "fts_vector")

        tasks = []
        channels: list[str] = []
        if run_fts:
            filters_requested = any(
                value is not None
                for value in (as_of, valid_at, min_confidence, max_sensitivity)
            )
            fts_parameters = inspect.signature(self._fts.search).parameters
            fts_accepts_lifecycle = any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in fts_parameters.values()
            ) or all(
                name in fts_parameters
                for name in (
                    "as_of",
                    "valid_at",
                    "min_confidence",
                    "max_sensitivity",
                )
            )
            if filters_requested and fts_accepts_lifecycle:
                tasks.append(
                    self._fts.search(
                        query,
                        limit=leg_limit,
                        as_of=as_of,
                        valid_at=valid_at,
                        min_confidence=min_confidence,
                        max_sensitivity=max_sensitivity,
                    )
                )
            else:
                # Narrow test doubles implement only BaseRetriever.search. The
                # post-fusion authority filter still enforces every lifecycle
                # predicate, so omitting pushdown there cannot broaden results.
                tasks.append(self._fts.search(query, limit=leg_limit))
            channels.append("fts")

        vector_selected = run_vector and tier_limit >= 3 and self._vector.available
        if vector_selected:
            tasks.append(self._vector.search(query, limit=leg_limit))
            channels.append("vector")
        elif run_vector:
            log.warning("tier3_skipped", reason="unavailable or above tier_limit")

        results = await asyncio.gather(*tasks) if tasks else []
        r1 = RetrievalResult(source_tier=1)
        r3 = RetrievalResult(source_tier=3)
        for channel, result in zip(channels, results):
            if channel == "fts":
                r1 = result
            elif channel == "vector":
                r3 = result

        r1_ids = list(r1.obs_ids)
        r3_ids = list(r3.obs_ids)
        fused_ids = rrf_fuse(r1_ids, r3_ids)

        # ── Lifecycle authority filter AFTER fusion ──────────────────────────
        fused_ids = await self._active_ids(
            fused_ids,
            as_of=as_of,
            valid_at=valid_at,
            min_confidence=min_confidence,
            max_sensitivity=max_sensitivity,
        )

        # ── Optional local cross-encoder rerank (flag-gated, default OFF) ────
        # Re-ranks the top fused candidates by query-document relevance.
        # Never re-introduces filtered ids: it only reorders the active set.
        fused_ids, rerank_applied = await self._rerank_fused(query, fused_ids)

        # ── Graph enrichment (Tier 2): entity expansion from fused seeds ─────
        # The graph tier does not rank by query relevance — it BFS-expands
        # entities mentioned in seed observations — so it appends new ids
        # behind the fused ordering rather than participating in RRF. It only
        # runs when the fused content tiers leave capacity inside the caller's
        # requested limit; otherwise expansion cannot affect the final page.
        graph_added: list[int] = []
        remaining = limit - len(fused_ids)
        if (
            search_mode == "hybrid"
            and tier_limit >= 2
            and self._graph_retriever.available
            and remaining > 0
            and fused_ids
        ):
            r2 = await self._graph_retriever.expand_from(
                seed_obs_ids=fused_ids,
                exclude_ids=set(fused_ids),
                limit=remaining,
            )
            if r2.obs_ids:
                enriched = await self._active_ids(
                    r2.obs_ids,
                    as_of=as_of,
                    valid_at=valid_at,
                    min_confidence=min_confidence,
                    max_sensitivity=max_sensitivity,
                )
                seen = set(fused_ids)
                for obs_id in enriched:
                    if obs_id in seen or obs_id in graph_added:
                        continue
                    graph_added.append(obs_id)
                    if len(graph_added) >= remaining:
                        break
                fused_ids += graph_added

        final_ids = fused_ids[:limit]
        final_set = set(final_ids)
        contributing: list[str] = []
        if final_set.intersection(r1_ids):
            contributing.append("fts")
        if final_set.intersection(r3_ids):
            contributing.append("vector")
        if graph_added and final_set.intersection(graph_added):
            contributing.append("graph")
        if rerank_applied and final_ids:
            contributing.append("rerank")

        highest_tier = max(
            (_TIER_NUMBERS[name] for name in contributing if name in _TIER_NUMBERS),
            default=0,
        )
        return self._build(
            final_ids,
            highest_tier,
            t0,
            tiers=contributing,
            search_mode=search_mode,
        )

    # ── Convenience pass-throughs ─────────────────────────────────────────────

    async def get_observations(self, ids: list[int]) -> list[dict]:
        """Batch fetch full observation records by IDs."""
        return await self._db.get_observations(ids)

    async def _active_ids(
        self,
        ids: list[int],
        *,
        as_of: float | None = None,
        valid_at: float | None = None,
        min_confidence: float | None = None,
        max_sensitivity: str | None = None,
    ) -> list[int]:
        """Filter candidate ids through the database lifecycle status."""
        return await self._db.active_obs_ids(
            ids,
            as_of=as_of,
            valid_at=valid_at,
            min_confidence=min_confidence,
            max_sensitivity=max_sensitivity,
        )

    async def get_timeline(self, obs_id: int, window: int = 5) -> list[dict]:
        """Chronological context around an observation."""
        return await self._db.get_timeline(obs_id, window)

    # ── Private ───────────────────────────────────────────────────────────────

    async def _rerank_fused(
        self, query: str, fused_ids: list[int]
    ) -> tuple[list[int], bool]:
        """Re-rank fused candidates with the local cross-encoder (if enabled).

        Flag-gated by ``SUPERMEM_RERANKER`` (default OFF) and by reranker
        availability. Input is capped at ``RERANK_CAP`` (top 50) fused ids;
        the remainder keeps fused order behind the reranked block. Returns
        ``(reordered_ids, applied)`` — ``applied`` is True only when the
        reranker actually ran, so metadata["tiers"] attribution stays truthful.
        Never raises; degrades to the fused ordering on any failure.
        """
        import supermem.retrieval.rerank as _rerank

        if not _rerank.RERANKER_ENABLED or len(fused_ids) <= 1:
            return fused_ids, False
        reranker = _rerank.get_reranker()
        if not reranker.available:
            return fused_ids, False
        try:
            cap = fused_ids[: _rerank.RERANK_CAP]
            records = await self.get_observations(cap)
            by_id = {r["id"]: r for r in records}
            candidates = [by_id[oid] for oid in cap if oid in by_id]
            if len(candidates) <= 1:
                return fused_ids, False
            reranked = await reranker.rerank(query, candidates)
            if not reranked:
                return fused_ids, False
            reranked_ids = [c["id"] for c in reranked]
            seen = set(reranked_ids)
            remainder = [oid for oid in fused_ids if oid not in seen]
            return reranked_ids + remainder, True
        except Exception as exc:
            log.warning("hybrid_rerank_failed", error=str(exc))
            return fused_ids, False

    @staticmethod
    def _build(
        obs_ids: list[int],
        tier: int,
        t0: float,
        tiers: list[str],
        *,
        search_mode: str,
    ) -> RetrievalResult:
        latency = time.monotonic() * 1000 - t0
        log.info(
            "hybrid_search_done",
            results=len(obs_ids),
            highest_tier=tier,
            tiers=tiers,
            search_mode=search_mode,
            latency_ms=round(latency, 1),
        )
        return RetrievalResult(
            obs_ids=obs_ids,
            source_tier=tier,
            latency_ms=latency,
            metadata={"fusion": "rrf", "search_mode": search_mode, "tiers": tiers},
        )
