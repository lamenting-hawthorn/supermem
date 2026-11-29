"""Advisory confidence signals for fused retrieval results.

The signals in this module are metadata for callers and answer-generation
models. They must never be used by the retriever to drop or re-rank results:
recall remains governed by the vector floor and lifecycle policy, while
abstention decisions need independent evidence.
"""

from __future__ import annotations

import re
from typing import Any

# Unicode alphabetic tokens only: \w minus digits and underscore. The regex is
# linear in the input and is applied only to the top result's text.
_ALPHA_TOKEN_RE = re.compile(r"[^\W\d_]+")

# Small built-in English stopword list. This intentionally includes common
# question/auxiliary words whose presence in memory text is not evidence of an
# answer (for example "what", "did", or "have").
_STOPWORDS = frozenset("""
    a an and are as at be been but by can could did do does for from had has
    have how if in into is it its of on or shall should so than that the their
    them then there these they this to was were what when where which who whom
    why will with would you your about after before between during each just
    not once out over under very
    """.split())

LOW_LEXICAL_OVERLAP = 0.15
"""Below this fraction, query/content token agreement is treated as absent."""

SCORE_INTERP_CONFIDENCE_MIDPOINT = 0.5
"""Midpoint of score_interp's calibrated content-evidence range.

The content legs contribute at most 0.80 (vector) + 0.20 (FTS) = 1.0 in
``score_interpolate``. The optional time channel is a small additive
validity-window boost, not topical evidence, so it is deliberately excluded
from this midpoint.
"""


def content_tokens(text: str) -> set[str]:
    """Lowercased, deduplicated alphabetic content tokens of length >= 3."""
    return {
        token
        for raw in _ALPHA_TOKEN_RE.findall(text)
        if len(token := raw.lower()) >= 3 and token not in _STOPWORDS
    }


def lexical_overlap(query: str, candidate_text: str) -> float:
    """Fraction of the query's content tokens present in candidate text.

    The denominator is the deduplicated query content-token set. A query with
    no such tokens returns 0.0 because there is no lexical evidence to measure;
    the score channel can still prevent ``low_confidence`` from firing.
    """
    query_tokens = content_tokens(query)
    if not query_tokens:
        return 0.0
    candidate_tokens = content_tokens(candidate_text)
    return len(query_tokens.intersection(candidate_tokens)) / len(query_tokens)


def confidence_metadata(
    *,
    query: str,
    top_text: str,
    top_score: float,
    score_margin: float | None,
    score_midpoint: float,
    fusion_score: float | None = None,
) -> dict[str, Any]:
    """Build the advisory confidence metadata block for one search response.

    ``score_margin`` is ``None`` when there is only one distinct fused
    observation/source to compare; a null is more honest than inventing a
    perfect margin. ``low_confidence`` is deliberately advisory and callers
    must not treat it as a retrieval filter.

    ``top_score`` is the content-only topical score — the time channel is
    deliberately excluded so temporal boosts cannot mask absent topical
    evidence. ``fusion_score``, when present, is the ordering score that
    actually ranked the result first (including any bounded time boost).
    Neither flag is proof of answerability in either direction: a high
    overlap can still be incidental shared vocabulary, and a low one can
    still reflect a real paraphrase match.
    """
    overlap = lexical_overlap(query, top_text)
    out: dict[str, Any] = {
        "top_score": float(top_score),
        "score_margin": None if score_margin is None else float(score_margin),
        "lexical_overlap": float(overlap),
        "low_confidence": bool(
            overlap < LOW_LEXICAL_OVERLAP and top_score < score_midpoint
        ),
    }
    if fusion_score is not None:
        out["fusion_score"] = float(fusion_score)
    return out
