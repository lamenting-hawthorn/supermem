"""Deterministic preference-intent detection, query sharpening, and cue scoring.

Zero-LLM, zero-dependency helpers that activate ONLY when a query asks for
recommendations or personalized suggestions. Ordinary factual queries bypass
this module completely.
"""

from __future__ import annotations

import re

from supermem.capture.preference_extractor import count_preference_cues

PREFERENCE_BOOST_WEIGHT = 0.08
"""Bounded additive boost matching the temporal tie-breaker scale."""

# High-precision recommendation / personalized-suggestion query patterns.
# Deliberately narrow so ordinary factual recall queries never trigger.
_PREFERENCE_QUERY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:can|could|would)\s+you\s+(?:please\s+)?(?:recommend|suggest)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bany\s+(?:\w+\s+)?(?:recommendations?|suggestions?|tips|advice)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:recommend|suggest)\s+" r"(?:some|a|an|me|any|good|great|nice|new)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bmight\s+(?:find\s+interesting|enjoy|like)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bcomplement\s+my\b", re.IGNORECASE),
    re.compile(
        r"\bfor\s+me\s+to\s+"
        r"(?:watch|read|listen|visit|try|eat|play|check\s+out|explore|"
        r"buy|cook|make|use|learn|serve)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+(?:should|could|can)\s+i\s+"
        r"(?:watch|read|eat|buy|try|play|visit|listen|cook|get|wear|use|"
        r"serve|bake|check\s+out)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:tips|advice|ideas|resources)\s+(?:for|on)\s+my\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+(?:are\s+)?some\s+(?:good\s+)?"
        r"(?:recommendations?|suggestions?|tips|advice)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdo\s+you\s+have\s+any\s+(?:\w+\s+)?"
        r"(?:recommendations?|suggestions?|tips|ideas|advice)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:trying\s+to\s+decide\s+whether|what\s+do\s+you\s+think\b|"
        r"good\s+idea\s+to\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi(?:'|\u2019)?m\s+looking\s+for\s+"
        r"(?:recommendations?|suggestions?|a\s+(?:good|new)|some\s+(?:good|new))\b",
        re.IGNORECASE,
    ),
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")

# Request framing and generic filler words stripped during query sharpening.
_SHARPEN_STRIP_WORDS = frozenset("""
    a about advice all also am an and any anything are as at be based been
    before being best better between big but by can check complement could
    current currently did do does doing done during each enjoy even ever find
    for from get give good great had has have having help her here hers him
    his how i ideas if in interesting into is it its just know learn like
    little look looking make many may me might more most much must my need
    new nice not now of off on once one only options or other our ours out
    over places please really recommend recommendation recommendations
    resources right same see shall she should since some someone something
    still suggest suggestion suggestions sure take tell than that the their
    them then there these they thing things think this those through time
    tips to try under up upcoming use using very want was we well were what
    when where which while who whom will with would you your yours
    """.split())


_PAST_RECALL_GUARD_RE = re.compile(
    r"\b(?:did|had|was|were)\b[^?.!]*\b(?:recommend|suggest|recommended|suggested)\b",
    re.IGNORECASE,
)


def is_preference_query(query: str) -> bool:
    """Return True when ``query`` seeks recommendations or personalized advice."""
    if not query or not query.strip():
        return False
    if _PAST_RECALL_GUARD_RE.search(query):
        return False
    return any(pattern.search(query) for pattern in _PREFERENCE_QUERY_PATTERNS)


def sharpen_preference_query(query: str) -> str:
    """Strip request framing to isolate the core domain topic.

    Falls back to the original query when stripping leaves fewer than 2
    content tokens so recall is never degraded on short queries.
    """
    if not query or not query.strip():
        return query
    kept: list[str] = []
    seen_lower: set[str] = set()
    for token in _TOKEN_RE.findall(query):
        low = token.lower()
        if len(low) <= 1 or low in _SHARPEN_STRIP_WORDS:
            continue
        if low in seen_lower:
            continue
        seen_lower.add(low)
        kept.append(token)
    if len(kept) < 2:
        return query
    return " ".join(kept)


def preference_cue_score(text: str, *, obs_type: str | None = None) -> float:
    """Score how strongly an observation expresses user preferences in [0.0, 1.0].

    Observations tagged ``obs_type == "preference"`` receive 1.0 immediately.
    Otherwise, user-authored first-person preference/setup cues are counted
    (assistant lines are ignored when role prefixes are present).
    """
    if obs_type == "preference":
        return 1.0
    if not text:
        return 0.0
    cues = count_preference_cues(text)
    if cues <= 0:
        return 0.0
    if cues == 1:
        return 0.6
    if cues == 2:
        return 0.85
    return 1.0


__all__ = [
    "PREFERENCE_BOOST_WEIGHT",
    "is_preference_query",
    "preference_cue_score",
    "sharpen_preference_query",
]
