"""Intent-gated ACT-R-style activation heat for retrieval ordering.

Zero-LLM, deterministic helpers that activate ONLY when a query asks about
current state (what is true *now*). Counting, aggregation, ordering,
historical, and temporal-window queries never receive heat — unconditional
recency bias is known to bury older gold evidence in exactly those slices
(qenlo-memory finding: "recency bonus hurts ranking; validity/supersession is
what matters").

Two signals combine into a bounded heat term, echoing ACT-R base-level
activation B_i = ln(Σ t_k^-d) without storing full access history:

* frequency — ln(1 + access_count): memories that keep being retrieved stay hot
* recency — exponential decay with a configurable half-life over the age of
  the evidence itself (``observed_at`` falling back to ``created_at``), so a
  fresh benchmark vault with zero access counts degenerates gracefully to
  evidence freshness rather than going silent

The heat term is bounded (``ACTIVATION_HEAT_WEIGHT``, same 0.08 scale as the
temporal tie-breaker), max-normalized across candidates, added to ordering
scores ONLY, and never touches topical scores — confidence gating must keep
measuring content evidence alone.

Apache 2.0 — original implementation.
"""

from __future__ import annotations

import math
import re

ACTIVATION_HEAT_WEIGHT = 0.08
"""Bounded additive weight matching the temporal tie-breaker scale."""

ACTIVATION_HALF_LIFE_DAYS = 30.0
"""Evidence-freshness half-life; a month-old fact is half as hot as a new one."""

FREQUENCY_WEIGHT = 0.5
"""Share of the heat term contributed by access frequency (vs recency)."""

# --- Denylist: heat is NEVER applied to these intents ----------------------
# Counting / aggregation / ordering / temporal-window / historical queries
# need complete evidence sets in their original ranking; re-ordering by
# freshness actively harms them.
_DENY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhow\s+(?:many|much)\b", re.IGNORECASE),
    re.compile(r"\b(?:count|total|number)\s+of\b", re.IGNORECASE),
    re.compile(
        r"\b(?:in\s+what\s+order|order\s+of|chronological|sequence)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:first|last|most\s+recent(?:ly)?)\s+(?:time|did|was|were)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bwhen\s+(?:did|was|were|do)\b", re.IGNORECASE),
    re.compile(r"\bhow\s+(?:long|many\s+(?:days|weeks|months|years))\b", re.IGNORECASE),
    re.compile(
        r"\b(?:days|weeks|months|years)\s+(?:ago|between|since|passed)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:last|past|this)\s+(?:week|month|year|quarter)\b", re.IGNORECASE),
    re.compile(r"\b(?:since|before|after|until|between)\s+\w*\d{4}\b", re.IGNORECASE),
    re.compile(
        r"\b(?:in|of|during)\s+(?:january|february|march|april|may|june|"
        r"july|august|september|october|november|december)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bover\s+the\s+(?:years?|months?|weeks?)\b", re.IGNORECASE),
    re.compile(r"\b(?:originally|initially|previously|used\s+to)\b", re.IGNORECASE),
    re.compile(r"\bever\s+(?:since|since\b)", re.IGNORECASE),
    re.compile(r"\bhow\s+often\b", re.IGNORECASE),
    re.compile(r"\b(?:first|last)\b", re.IGNORECASE),
    re.compile(r"\b(?:all|every|each)\s+(?:of\s+)?the\b", re.IGNORECASE),
)

# --- Allowlist: heat applies ONLY to clear current-state intent ------------
_ALLOW_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:current(?:ly)?|right\s+now|at\s+the\s+moment|these\s+days|"
        r"nowadays|lately|at\s+present|presently)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bmy\s+(?:current|latest|newest)\b", re.IGNORECASE),
    re.compile(r"\b(?:do|does|am|is|are)\s+\w*\s*still\b", re.IGNORECASE),
    re.compile(
        r"\bstill\s+(?:use|using|have|like|love|prefer|work|live)\b", re.IGNORECASE
    ),
    re.compile(
        r"\b(?:new|latest)\s+(?:job|phone|car|laptop|camera|"
        r"apartment|address|hobby|project|favorite)\b",
        re.IGNORECASE,
    ),
)


def is_denylisted_intent(query: str) -> bool:
    """True when the query needs complete/unmodified evidence ordering."""
    return any(pattern.search(query) for pattern in _DENY_PATTERNS)


def is_current_state_intent(query: str) -> bool:
    """True when the query explicitly asks what is true *now*."""
    return any(pattern.search(query) for pattern in _ALLOW_PATTERNS)


def activation_gate_open(
    query: str,
    *,
    as_of: float | None = None,
    valid_at: float | None = None,
) -> bool:
    """High-precision gate: heat only for current-state intent, never for
    aggregation/temporal/historical intent.

    ``as_of`` does NOT close the gate: it pins the temporal frame (the
    benchmark harness sets it to the question's "now" on every search), and
    heat freshness is anchored to it so ordering stays coherent inside the
    frame. ``valid_at`` closes it because validity-pinned lifecycle queries
    are exactly the historical audit shape heat must never touch."""
    if valid_at is not None:
        return False
    if is_denylisted_intent(query):
        return False
    return is_current_state_intent(query)


def evidence_age_days(
    *,
    now: float,
    observed_at: float | None,
    created_at: float | None,
) -> float:
    """Age of the evidence in days, clamped at zero for future timestamps."""
    anchor = observed_at if observed_at is not None else created_at
    if anchor is None:
        return 3650.0  # unknown age decays to the floor
    return max(0.0, (now - float(anchor)) / 86400.0)


def activation_heat_scores(
    rows: list[dict],
    *,
    now: float,
    half_life_days: float = ACTIVATION_HALF_LIFE_DAYS,
    frequency_weight: float = FREQUENCY_WEIGHT,
) -> dict[int, float]:
    """Compute max-normalized heat in [0, 1] for each row's ``id``.

    ``rows`` are observation dicts carrying ``access_count``,
    ``last_accessed_at``, ``observed_at`` and ``created_at``. Frequency uses
    ``ln(1 + access_count)`` (diminishing returns, ACT-R-style); freshness is
    ``exp(-ln2 * age / half_life)`` exponential decay over evidence age.
    Rows missing from the map imply zero heat. All-zero input yields all-zero
    output so heat never invents signal on a uniformly cold vault.
    """
    if not rows:
        return {}
    decay = math.log(2.0) / max(half_life_days, 1e-6)
    frequency: dict[int, float] = {}
    freshness: dict[int, float] = {}
    for row in rows:
        oid = int(row["id"])
        frequency[oid] = math.log1p(float(row.get("access_count") or 0))
        age = evidence_age_days(
            now=now,
            observed_at=row.get("observed_at"),
            created_at=row.get("created_at"),
        )
        freshness[oid] = math.exp(-decay * age)
    max_freq = max(frequency.values(), default=0.0)
    heat: dict[int, float] = {}
    for oid in frequency:
        freq_norm = frequency[oid] / max_freq if max_freq > 0.0 else 0.0
        heat[oid] = (
            frequency_weight * freq_norm + (1.0 - frequency_weight) * freshness[oid]
        )
    return heat
