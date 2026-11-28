"""HybridRetriever — lifecycle-aware calibrated retrieval over tiers 1–3.

Content tiers (FTS5, vector) run concurrently and their ranked candidates are
fused either with Reciprocal Rank Fusion or calibrated score interpolation.
Lifecycle/authority filtering is applied after fusion so retracted,
superseded, archived, expired, or out-of-validity rows can never surface
regardless of where a tier ranked them. Explicit temporal expressions can add
a bounded observed-time boost; duration questions are deliberately excluded.
The Kuzu graph tier remains post-fusion enrichment rather than a ranked query
signal.

Tier 4 (raw-vault Agent) remains outside the fusion ladder: requests are
capped at tier 3 and no agent fallback is invoked.

Apache 2.0 — original implementation.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from typing import TYPE_CHECKING, Any, TypedDict

from supermem.config import SUPERMEM_MAX_RETRIEVAL_TIER, fusion_mode_from_env
from supermem.core.retriever import RetrievalResult
from supermem.core.vector_store import VectorStore
from supermem.logging import get_logger
from supermem.retrieval.temporal import TemporalRetriever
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

FUSION_MODES: tuple[str, ...] = ("rrf", "score_interp")
"""Supported fusion algorithms."""

_TIER_NAMES = {1: "fts", 2: "graph", 3: "vector"}
_TIER_NUMBERS = {name: num for num, name in _TIER_NAMES.items()}
_TIER_NUMBERS["time"] = 1


class _LifecycleKwargs(TypedDict):
    as_of: float | None
    valid_at: float | None
    min_confidence: float | None
    max_sensitivity: str | None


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


def score_interpolate(
    fts_scored: list[tuple[int, float]],
    vec_scored: list[tuple[int, float]],
    *,
    fts_weight: float = 0.20,
    vec_weight: float = 0.80,
    time_scored: list[tuple[int, float]] | None = None,
    time_weight: float = 0.08,
) -> list[int]:
    """Fuse calibrated lexical/vector/time scores into one ranking.

    BM25 magnitudes on tiny stores are dominated by IDF noise, so the lexical
    leg is confidence-scaled by its best score before interpolation. Vector
    cosine similarity and explicit time-window scores are already bounded;
    they are clamped rather than rank-flattened. The exact formulas are
    intentionally simple and deterministic for benchmark reproducibility.
    """
    best_bm25 = max((s for _, s in fts_scored), default=0.0)
    bm25_conf = min(best_bm25, 1.0) if best_bm25 > 0 else 0.0
    fts_norm = (
        {oid: (s / best_bm25) * bm25_conf for oid, s in fts_scored}
        if best_bm25 > 0
        else {}
    )
    vec_norm = {oid: max(0.0, min(1.0, s)) for oid, s in vec_scored}
    time_norm = {oid: max(0.0, min(1.0, s)) for oid, s in (time_scored or [])}

    first_seen: dict[int, int] = {}
    for scored in (fts_scored, vec_scored, time_scored or []):
        for oid, _score in scored:
            if oid not in first_seen:
                first_seen[oid] = len(first_seen)

    combined = {
        oid: vec_weight * vec_norm.get(oid, 0.0)
        + fts_weight * fts_norm.get(oid, 0.0)
        + (time_weight * time_norm.get(oid, 0.0) if time_scored else 0.0)
        for oid in first_seen
    }
    return sorted(first_seen, key=lambda oid: (-combined[oid], first_seen[oid]))


def _scored_pairs(result: RetrievalResult) -> list[tuple[int, float]]:
    """Extract channel scores, falling back to reciprocal-rank test-double proxies."""
    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    raw_scores = metadata.get("scores")
    pairs: list[tuple[int, float]] = []
    if isinstance(raw_scores, dict):
        for rank, oid in enumerate(result.obs_ids, start=1):
            value = raw_scores.get(oid, raw_scores.get(str(oid)))
            if value is None:
                value = 1.0 / rank
            pairs.append((oid, float(value)))
    else:
        pairs = [(oid, 1.0 / rank) for rank, oid in enumerate(result.obs_ids, start=1)]
    return pairs


class HybridRetriever:
    """Fuses the supported lifecycle-aware retrieval tiers."""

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
        self._temporal = TemporalRetriever(db)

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
        fusion: str | None = None,
        enable_time_channel: bool = True,
    ) -> RetrievalResult:
        """Search tiers 1–3 with explicit channel selection and fusion."""
        resolved_fusion = self._validate_search_inputs(
            search_mode, fusion, max_sensitivity
        )

        tier_limit = min(tier_limit, SUPERMEM_MAX_RETRIEVAL_TIER)
        t0 = time.monotonic() * 1000
        leg_limit = max(limit * 3, 30)
        lifecycle: _LifecycleKwargs = {
            "as_of": as_of,
            "valid_at": valid_at,
            "min_confidence": min_confidence,
            "max_sensitivity": max_sensitivity,
        }

        r1, r3 = await self._dispatch_content_tiers(
            query, search_mode, tier_limit, leg_limit, **lifecycle
        )
        r1_ids = list(r1.obs_ids)
        r3_ids = list(r3.obs_ids)
        time_scored, time_window = await self._collect_time_channel(
            query,
            search_mode,
            leg_limit,
            set(r1_ids).union(r3_ids),
            enable_time_channel,
            **lifecycle,
        )
        fused_ids = self._fuse_candidates(
            resolved_fusion,
            _scored_pairs(r1),
            _scored_pairs(r3),
            r1_ids,
            r3_ids,
            time_scored,
        )
        fused_ids = await self._active_ids(fused_ids, **lifecycle)
        fused_ids, rerank_applied = await self._rerank_fused(query, fused_ids)
        fused_ids, graph_added = await self._enrich_with_graph(
            fused_ids, search_mode, tier_limit, limit, **lifecycle
        )

        final_ids = fused_ids[:limit]
        contributing, highest_tier = self._attribute_tiers(
            final_ids, r1_ids, r3_ids, time_scored, graph_added, rerank_applied
        )
        metadata: dict[str, Any] = {}
        if time_window is not None:
            metadata["time_window"] = [time_window[0], time_window[1]]
        return self._build(
            final_ids,
            highest_tier,
            t0,
            tiers=contributing,
            search_mode=search_mode,
            fusion=resolved_fusion,
            extra_metadata=metadata,
        )

    @staticmethod
    def _validate_search_inputs(
        search_mode: str, fusion: str | None, max_sensitivity: str | None
    ) -> str:
        """Validate channel, fusion, and sensitivity inputs."""
        if search_mode not in SEARCH_MODES:
            raise ValueError(f"Unknown search_mode: {search_mode!r}")
        resolved_fusion = (
            fusion_mode_from_env() if fusion is None else fusion.strip().lower()
        )
        if resolved_fusion not in FUSION_MODES:
            raise ValueError(f"Unknown fusion mode: {resolved_fusion!r}")
        if max_sensitivity is not None:
            allowed_sensitivities(max_sensitivity)
        return resolved_fusion

    async def _dispatch_content_tiers(
        self,
        query: str,
        search_mode: str,
        tier_limit: int,
        leg_limit: int,
        as_of: float | None,
        valid_at: float | None,
        min_confidence: float | None,
        max_sensitivity: str | None,
    ) -> tuple[RetrievalResult, RetrievalResult]:
        """Run the selected FTS and vector legs concurrently."""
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
        return r1, r3

    async def _collect_time_channel(
        self,
        query: str,
        search_mode: str,
        leg_limit: int,
        content_ids: set[int],
        enable_time_channel: bool,
        as_of: float | None,
        valid_at: float | None,
        min_confidence: float | None,
        max_sensitivity: str | None,
    ) -> tuple[list[tuple[int, float]], tuple[float, float] | None]:
        """Collect bounded observed-time evidence for an explicit window."""
        time_scored: list[tuple[int, float]] = []
        time_window: tuple[float, float] | None = None
        if not (enable_time_channel and search_mode in ("hybrid", "fts_vector")):
            return time_scored, time_window

        temporal_result = await self._temporal.search(
            query,
            limit=leg_limit,
            as_of=as_of,
            valid_at=valid_at,
            min_confidence=min_confidence,
            max_sensitivity=max_sensitivity,
            candidate_ids=list(content_ids) if content_ids else None,
        )
        raw_window = temporal_result.metadata.get("time_window")
        if raw_window is None:
            return time_scored, time_window

        time_window = (float(raw_window[0]), float(raw_window[1]))
        window_ids = list(temporal_result.obs_ids)
        if content_ids:
            time_scored = [(oid, 1.0) for oid in window_ids if oid in content_ids]
        else:
            time_scored = [(oid, 0.5) for oid in window_ids]
        return time_scored, time_window

    @staticmethod
    def _fuse_candidates(
        resolved_fusion: str,
        fts_scored: list[tuple[int, float]],
        vec_scored: list[tuple[int, float]],
        r1_ids: list[int],
        r3_ids: list[int],
        time_scored: list[tuple[int, float]],
    ) -> list[int]:
        """Dispatch calibrated interpolation or reciprocal-rank fusion."""
        if resolved_fusion == "score_interp":
            return score_interpolate(
                fts_scored,
                vec_scored,
                time_scored=time_scored or None,
            )
        ranked_lists = [r1_ids, r3_ids]
        if time_scored:
            ranked_lists.append([oid for oid, _score in time_scored])
        return rrf_fuse(*ranked_lists)

    async def _enrich_with_graph(
        self,
        fused_ids: list[int],
        search_mode: str,
        tier_limit: int,
        limit: int,
        as_of: float | None,
        valid_at: float | None,
        min_confidence: float | None,
        max_sensitivity: str | None,
    ) -> tuple[list[int], list[int]]:
        """Expand fused seeds through Tier 2 within remaining result capacity."""
        graph_added: list[int] = []
        remaining = limit - len(fused_ids)
        if not (
            search_mode == "hybrid"
            and tier_limit >= 2
            and self._graph_retriever.available
            and remaining > 0
            and fused_ids
        ):
            return fused_ids, graph_added

        r2 = await self._graph_retriever.expand_from(
            seed_obs_ids=fused_ids,
            exclude_ids=set(fused_ids),
            limit=remaining,
        )
        if not r2.obs_ids:
            return fused_ids, graph_added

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
        return fused_ids + graph_added, graph_added

    @staticmethod
    def _attribute_tiers(
        final_ids: list[int],
        r1_ids: list[int],
        r3_ids: list[int],
        time_scored: list[tuple[int, float]],
        graph_added: list[int],
        rerank_applied: bool,
    ) -> tuple[list[str], int]:
        """Attribute final results to the channels that actually contributed."""
        final_set = set(final_ids)
        contributing: list[str] = []
        if final_set.intersection(r1_ids):
            contributing.append("fts")
        if final_set.intersection(r3_ids):
            contributing.append("vector")
        if final_set.intersection(oid for oid, _score in time_scored):
            contributing.append("time")
        if graph_added and final_set.intersection(graph_added):
            contributing.append("graph")
        if rerank_applied and final_ids:
            contributing.append("rerank")
        highest_tier = max(
            (_TIER_NUMBERS[name] for name in contributing if name in _TIER_NUMBERS),
            default=0,
        )
        return contributing, highest_tier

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

    async def _rerank_fused(
        self, query: str, fused_ids: list[int]
    ) -> tuple[list[int], bool]:
        """Re-rank fused candidates with the local cross-encoder if enabled."""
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
        fusion: str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> RetrievalResult:
        latency = time.monotonic() * 1000 - t0
        log.info(
            "hybrid_search_done",
            results=len(obs_ids),
            highest_tier=tier,
            tiers=tiers,
            search_mode=search_mode,
            fusion=fusion,
            latency_ms=round(latency, 1),
        )
        metadata: dict[str, Any] = {
            "fusion": fusion,
            "search_mode": search_mode,
            "tiers": tiers,
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        return RetrievalResult(
            obs_ids=obs_ids,
            source_tier=tier,
            latency_ms=latency,
            metadata=metadata,
        )
