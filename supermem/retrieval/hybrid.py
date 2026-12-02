"""HybridRetriever — lifecycle-aware calibrated retrieval over tiers 1–3.

Content tiers (FTS5, vector) run concurrently and their ranked candidates are
fused either with Reciprocal Rank Fusion or calibrated score interpolation.
Lifecycle/authority filtering is applied after fusion so retracted,
superseded, archived, expired, or out-of-validity rows can never surface
regardless of where a tier ranked them. Explicit temporal expressions can add
a bounded observed-time boost; duration questions are deliberately excluded.
The entity-graph tier remains post-fusion enrichment rather than a ranked query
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

from supermem.config import (
    SUPERMEM_MAX_RETRIEVAL_TIER,
    activation_half_life_days_from_env,
    activation_heat_enabled_from_env,
    activation_heat_weight_from_env,
    fusion_mode_from_env,
    preference_boost_enabled_from_env,
)
from supermem.core.retriever import RetrievalResult
from supermem.core.vector_store import VectorStore
from supermem.logging import get_logger
from supermem.retrieval.activation import (
    activation_gate_open,
    activation_heat_scores,
)
from supermem.retrieval.confidence import (
    SCORE_INTERP_CONFIDENCE_MIDPOINT,
    confidence_metadata,
)
from supermem.retrieval.preference import (
    PREFERENCE_BOOST_WEIGHT,
    is_preference_query,
    preference_cue_score,
    sharpen_preference_query,
)
from supermem.retrieval.temporal import TemporalRetriever
from supermem.storage.database import allowed_sensitivities

if TYPE_CHECKING:
    from supermem.core.graph_store import GraphStore
    from supermem.storage.database import DatabaseManager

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


def _rrf_score_details(
    *ranked_lists: list[int],
) -> tuple[dict[int, float], dict[int, int]]:
    """Compute RRF scores and deterministic first-seen tie-break positions."""
    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    for ranked in ranked_lists:
        for rank, obs_id in enumerate(ranked, start=1):
            if obs_id not in first_seen:
                first_seen[obs_id] = len(first_seen)
            scores[obs_id] = scores.get(obs_id, 0.0) + 1.0 / (RRF_K + rank)
    return scores, first_seen


def rrf_fuse(*ranked_lists: list[int]) -> list[int]:
    """Fuse ranked id-lists with Reciprocal Rank Fusion.

    score(d) = Σ 1/(RRF_K + rankᵢ(d)) over every list containing d,
    where rank starts at 1. Results are ordered by fused score descending;
    ties break deterministically by first-seen order across the lists
    in call order.
    """
    scores, first_seen = _rrf_score_details(*ranked_lists)
    return sorted(scores, key=lambda oid: (-scores[oid], first_seen[oid]))


def _score_interpolation_details(
    fts_scored: list[tuple[int, float]],
    vec_scored: list[tuple[int, float]],
    *,
    fts_weight: float = 0.20,
    vec_weight: float = 0.80,
    time_scored: list[tuple[int, float]] | None = None,
    time_weight: float = 0.08,
) -> tuple[dict[int, float], dict[int, float], dict[int, int]]:
    """Compute ordering scores, content-only topical scores, and tie-breaks.

    ``combined`` drives ordering and includes the bounded time boost;
    ``topical`` excludes it so confidence gating measures only topical
    evidence — a weak disjoint hit must not escape ``low_confidence`` just
    because the query happened to mention a time window.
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

    topical = {
        oid: vec_weight * vec_norm.get(oid, 0.0) + fts_weight * fts_norm.get(oid, 0.0)
        for oid in first_seen
    }
    combined = {
        oid: topical[oid]
        + (time_weight * time_norm.get(oid, 0.0) if time_scored else 0.0)
        for oid in first_seen
    }
    return combined, topical, first_seen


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
    combined, _topical, first_seen = _score_interpolation_details(
        fts_scored,
        vec_scored,
        fts_weight=fts_weight,
        vec_weight=vec_weight,
        time_scored=time_scored,
        time_weight=time_weight,
    )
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


def _merge_scored_legs(
    primary: list[tuple[int, float]],
    secondary: list[tuple[int, float]],
) -> tuple[list[int], list[tuple[int, float]]]:
    """Merge two scored candidate lists taking max score per obs_id.

    Preserves all recall from both legs and breaks score ties deterministically
    by first-seen order (primary before secondary).
    """
    best: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    for leg in (primary, secondary):
        for oid, score in leg:
            if oid not in first_seen:
                first_seen[oid] = len(first_seen)
                best[oid] = score
            elif score > best[oid]:
                best[oid] = score
    ordered = sorted(first_seen, key=lambda oid: (-best[oid], first_seen[oid]))
    return ordered, [(oid, best[oid]) for oid in ordered]


class HybridRetriever:
    """Fuses the supported lifecycle-aware retrieval tiers."""

    def __init__(
        self,
        db: "DatabaseManager",
        graph: "GraphStore",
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
        enable_activation: bool | None = None,
    ) -> RetrievalResult:
        """Search tiers 1–3 with explicit channel selection and fusion."""
        resolved_fusion = self._validate_search_inputs(
            search_mode, fusion, max_sensitivity
        )
        activation_on = (
            activation_heat_enabled_from_env()
            if enable_activation is None
            else enable_activation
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

        pref_query = preference_boost_enabled_from_env() and is_preference_query(query)
        sharpened_query = sharpen_preference_query(query) if pref_query else query
        run_sharpened = (
            pref_query and sharpened_query.strip().lower() != query.strip().lower()
        )
        if run_sharpened:
            (r1, r3), (r1_sharp, r3_sharp) = await asyncio.gather(
                self._dispatch_content_tiers(
                    query, search_mode, tier_limit, leg_limit, **lifecycle
                ),
                self._dispatch_content_tiers(
                    sharpened_query, search_mode, tier_limit, leg_limit, **lifecycle
                ),
            )
            r1_ids, fts_scored = _merge_scored_legs(
                _scored_pairs(r1), _scored_pairs(r1_sharp)
            )
            r3_ids, vec_scored = _merge_scored_legs(
                _scored_pairs(r3), _scored_pairs(r3_sharp)
            )
        else:
            r1, r3 = await self._dispatch_content_tiers(
                query, search_mode, tier_limit, leg_limit, **lifecycle
            )
            r1_ids = list(r1.obs_ids)
            r3_ids = list(r3.obs_ids)
            fts_scored = _scored_pairs(r1)
            vec_scored = _scored_pairs(r3)

        time_scored, time_window = await self._collect_time_channel(
            query,
            search_mode,
            leg_limit,
            set(r1_ids).union(r3_ids),
            enable_time_channel,
            **lifecycle,
        )
        fused_ids, fusion_scores, topical_scores = self._fuse_candidates(
            resolved_fusion,
            fts_scored,
            vec_scored,
            r1_ids,
            r3_ids,
            time_scored,
        )
        fused_ids = await self._active_ids(fused_ids, **lifecycle)
        activation_applied = False
        if (
            activation_on
            and fused_ids
            and activation_gate_open(query, as_of=as_of, valid_at=valid_at)
        ):
            fused_ids, activation_applied = await self._apply_activation_heat(
                fused_ids,
                fusion_scores,
                resolved_fusion,
                leg_limit,
                now=as_of,
            )
        if pref_query and fused_ids:
            fused_ids = await self._apply_preference_boost(
                fused_ids, fusion_scores, resolved_fusion, leg_limit
            )
        fused_ids, rerank_applied = await self._rerank_fused(query, fused_ids)
        content_ranked_ids = list(fused_ids)
        fused_ids, graph_added = await self._enrich_with_graph(
            fused_ids, search_mode, tier_limit, limit, **lifecycle
        )

        final_ids = fused_ids[:limit]
        contributing, highest_tier = self._attribute_tiers(
            final_ids, r1_ids, r3_ids, time_scored, graph_added, rerank_applied
        )
        metadata: dict[str, Any] = {}
        if pref_query:
            metadata["preference_query"] = True
        if activation_applied:
            metadata["activation_heat"] = True
        if time_window is not None:
            metadata["time_window"] = [time_window[0], time_window[1]]
        fts_channel_active = search_mode in ("hybrid", "fts_only", "fts_vector")
        vector_channel_active = (
            search_mode in ("hybrid", "vector_only", "fts_vector")
            and tier_limit >= 3
            and self._vector.available
        )
        metadata["confidence"] = await self._confidence_metadata(
            query,
            final_ids,
            content_ranked_ids,
            fusion_scores,
            topical_scores,
            resolved_fusion,
            rrf_channel_count=(
                int(fts_channel_active)
                + int(vector_channel_active)
                + int(bool(time_scored))
            ),
        )
        if activation_on and final_ids:
            try:
                await self._db.record_access(final_ids)
            except Exception as exc:
                log.warning("activation_access_record_failed", error=str(exc))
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
    ) -> tuple[list[int], dict[int, float], dict[int, float]]:
        """Dispatch fusion: ordering, ordering scores, and topical scores.

        Score maps are metadata only; ordering remains exactly the selected
        fusion algorithm's ordering. ``topical`` excludes the time channel so
        confidence gating reflects content evidence only. RRF has no separate
        time-free scale, so its topical map is the ordering map itself.
        """
        if resolved_fusion == "score_interp":
            scores, topical, first_seen = _score_interpolation_details(
                fts_scored,
                vec_scored,
                time_scored=time_scored or None,
            )
        else:
            ranked_lists = [r1_ids, r3_ids]
            if time_scored:
                ranked_lists.append([oid for oid, _score in time_scored])
            scores, first_seen = _rrf_score_details(*ranked_lists)
            topical = dict(scores)
        return (
            sorted(first_seen, key=lambda oid: (-scores[oid], first_seen[oid])),
            scores,
            topical,
        )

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

    async def _confidence_metadata(
        self,
        query: str,
        final_ids: list[int],
        content_ranked_ids: list[int],
        fusion_scores: dict[int, float],
        topical_scores: dict[int, float],
        resolved_fusion: str,
        *,
        rrf_channel_count: int,
    ) -> dict[str, Any]:
        """Compute advisory confidence signals without affecting recall.

        Fusion candidates are already deduplicated observation/source IDs, so
        distinct scored IDs are distinct sources for margin purposes. With one
        candidate the margin is null rather than a fake perfect 1.0. The margin
        is the nonnegative gap between the two best fusion scores, independent
        of optional reranker ordering or result truncation — it describes the
        strength of evidence separation in the fused candidate set, not the
        returned top/second pair. ``top_score`` is the content-only topical
        score of the returned-first result; ``fusion_score`` is the ordering
        score including any time-channel boost. Empty searches use the explicit
        zero-evidence sentinel ``top_score=0.0, lexical_overlap=0.0,
        low_confidence=True``.
        """
        if resolved_fusion == "rrf":
            # The best possible RRF score is first place in every participating
            # channel: channel_count / (RRF_K + 1). Use half that achievable
            # range as the weak-evidence midpoint for this rank-based mode.
            channel_count = max(1, rrf_channel_count)
            score_midpoint = (channel_count / (RRF_K + 1)) / 2.0
        else:
            # score_interp's content evidence is calibrated to 0.80 vector +
            # 0.20 FTS = 1.0. Its midpoint is 0.5; the optional 0.08 time boost
            # is temporal supporting evidence, not part of the topical range.
            score_midpoint = SCORE_INTERP_CONFIDENCE_MIDPOINT

        if not final_ids:
            return confidence_metadata(
                query=query,
                top_text="",
                top_score=0.0,
                score_margin=None,
                score_midpoint=score_midpoint,
            )

        top_id = final_ids[0]
        top_score = float(fusion_scores.get(top_id, 0.0))
        topical_score = float(topical_scores.get(top_id, 0.0))
        distinct_scores = sorted(
            (
                float(fusion_scores[oid])
                for oid in content_ranked_ids
                if oid in fusion_scores
            ),
            reverse=True,
        )
        margin = (
            distinct_scores[0] - distinct_scores[1]
            if len(distinct_scores) >= 2
            else None
        )

        top_text = ""
        try:
            rows = await self.get_observations([top_id])
            if rows:
                top_text = str(rows[0].get("content", ""))
        except Exception as exc:
            # Confidence is advisory metadata; a provenance/content lookup
            # failure must never turn an otherwise successful search into an
            # error. Missing text simply means no lexical evidence.
            log.warning("confidence_top_fetch_failed", obs_id=top_id, error=str(exc))

        return confidence_metadata(
            query=query,
            top_text=top_text,
            top_score=topical_score,
            score_margin=margin,
            score_midpoint=score_midpoint,
            fusion_score=top_score,
        )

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

    async def _apply_preference_boost(
        self,
        fused_ids: list[int],
        fusion_scores: dict[int, float],
        resolved_fusion: str,
        cap: int,
    ) -> list[int]:
        """Add a small bounded boost to preference-rich candidates.

        Mutates ``fusion_scores`` for ordering only; ``topical_scores`` is left
        untouched so advisory confidence gating remains purely topical.
        """
        candidates = fused_ids[:cap]
        try:
            records = await self.get_observations(candidates)
        except Exception as exc:
            log.warning("preference_boost_fetch_failed", error=str(exc))
            return fused_ids

        scale = (
            PREFERENCE_BOOST_WEIGHT
            if resolved_fusion == "score_interp"
            else PREFERENCE_BOOST_WEIGHT / (RRF_K + 1)
        )
        boosted_any = False
        for row in records:
            oid = int(row["id"])
            cue = preference_cue_score(
                str(row.get("content", "")),
                obs_type=row.get("type"),
            )
            if cue > 0.0:
                fusion_scores[oid] = fusion_scores.get(oid, 0.0) + scale * cue
                boosted_any = True
        if not boosted_any:
            return fused_ids
        order_index = {oid: idx for idx, oid in enumerate(fused_ids)}
        return sorted(
            fused_ids,
            key=lambda oid: (-fusion_scores.get(oid, 0.0), order_index[oid]),
        )

    async def _apply_activation_heat(
        self,
        fused_ids: list[int],
        fusion_scores: dict[int, float],
        resolved_fusion: str,
        cap: int,
        *,
        now: float | None = None,
    ) -> tuple[list[int], bool]:
        """Add the bounded ACT-R-style heat term to current-state ordering.

        Same contract as the preference boost: mutates ``fusion_scores`` for
        ordering only; ``topical_scores`` stays purely topical so advisory
        confidence gating cannot be inflated by freshness or popularity.
        Uniformly cold candidate sets produce uniform heat, which leaves the
        original ordering untouched through the stable tie-break.
        """
        candidates = fused_ids[:cap]
        try:
            records = await self.get_observations(candidates)
        except Exception as exc:
            log.warning("activation_heat_fetch_failed", error=str(exc))
            return fused_ids, False
        if not records:
            return fused_ids, False
        heat = activation_heat_scores(
            records,
            now=now if now is not None else time.time(),
            half_life_days=activation_half_life_days_from_env(),
        )
        weight = activation_heat_weight_from_env()
        scale = weight if resolved_fusion == "score_interp" else weight / (RRF_K + 1)
        for oid, value in heat.items():
            if value > 0.0:
                fusion_scores[oid] = fusion_scores.get(oid, 0.0) + scale * value
        order_index = {oid: idx for idx, oid in enumerate(fused_ids)}
        return (
            sorted(
                fused_ids,
                key=lambda oid: (-fusion_scores.get(oid, 0.0), order_index[oid]),
            ),
            True,
        )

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
