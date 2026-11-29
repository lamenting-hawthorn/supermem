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
# question/auxiliary words, pronouns, and high-frequency verbs whose presence
# in memory text is not evidence of an answer (for example "what", "did", or "have").
_STOPWORDS = frozenset("""
    a an and are as at be been being but by came can come could did do does
    doing done ever for from gave get give got had has have her hers him his
    how if in into is it its just know like long made make many more most much
    name never not of on once or our ours out over really shall she should so
    some still take tell than that the their them then there these they this
    time to took under very was went were what when where which who whom why
    will with would you your about after before between during each
    """.split())

# Generic question framing words that are not specific focal entities even when
# length >= 4.
_GENERIC_QUERY_WORDS = frozenset("""
    able actually again already always another anyone anything around asked
    back best better check could different else even everyone everything feel
    felt find first found going good great happen happened happening heard hear
    help here keep kept kind last learn little look looking maybe mean meant
    mention mentioned might must need needed next nice nothing often only other
    please recall recommend recommendation recommendations recently remember
    right said same second seem seemed several should since someone something
    sometimes sort start started suggest suggestion suggestions sure talk
    talked thank thanks thing things think thought through told type upcoming
    used using usually want wanted well while whose
    """.split())

_STEM_SUFFIXES = (
    "ingly",
    "edly",
    "ness",
    "ment",
    "able",
    "ible",
    "ing",
    "ers",
    "ed",
    "es",
    "er",
    "e",
    "s",
)

LOW_LEXICAL_OVERLAP = 0.15
"""Below this fraction, query/content token agreement is treated as absent."""

SCORE_INTERP_CONFIDENCE_MIDPOINT = 0.5
"""Midpoint of score_interp's calibrated content-evidence range.

The content legs contribute at most 0.80 (vector) + 0.20 (FTS) = 1.0 in
``score_interpolate``. The optional time channel is a small additive
validity-window boost, not topical evidence, so it is deliberately excluded
from this midpoint.
"""

# Ratio applied to score_midpoint to obtain the topical-score ceiling below
# which missing focal terms trigger advisory low_confidence. For score_interp
# (midpoint 0.5) this is 0.72; for RRF it scales proportionally to the RRF range.
_FOCAL_SCORE_CEILING_RATIO = 1.44


def _normalize_term(token: str) -> str:
    """Lightweight suffix normalization for plural/possessive/verb matching."""
    t = token.lower()
    if len(t) >= 5 and (t.endswith("ies") or t.endswith("ied")):
        return t[:-3] + "y"
    for suffix in _STEM_SUFFIXES:
        if suffix == "s" and t.endswith(("ss", "us", "is")):
            continue
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            t = t[: -len(suffix)]
            break
    if len(t) >= 4 and t[-1] == t[-2] and t[-1].isalpha() and t[-1] not in "aeiou":
        t = t[:-1]
    return t


def content_tokens(text: str) -> set[str]:
    """Lowercased, deduplicated alphabetic content tokens of length >= 3."""
    return {
        token
        for raw in _ALPHA_TOKEN_RE.findall(text)
        if len(token := raw.lower()) >= 3 and token not in _STOPWORDS
    }


def focal_terms(query: str) -> set[str]:
    """Extract high-specificity focal terms from a query.

    Includes mid-sentence capitalized proper nouns (length >= 2) and
    non-stopword, non-generic alphabetic terms of length >= 4.
    """
    terms: set[str] = set()
    for match in _ALPHA_TOKEN_RE.finditer(query):
        raw = match.group(0)
        low = raw.lower()
        if low in _STOPWORDS or low in _GENERIC_QUERY_WORDS:
            continue
        is_mid_proper = match.start() > 0 and raw[0].isupper() and len(low) >= 2
        if is_mid_proper or len(low) >= 4:
            terms.add(low)
    return terms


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
    focal = focal_terms(query)
    if not top_text.strip():
        missing_focal: list[str] = []
        focal_cov = 0.0
    elif not focal:
        missing_focal = []
        focal_cov = 1.0
    else:
        candidate_norm = {
            _normalize_term(raw)
            for raw in _ALPHA_TOKEN_RE.findall(top_text)
            if len(raw) >= 2
        }
        missing_focal = sorted(
            term for term in focal if _normalize_term(term) not in candidate_norm
        )
        focal_cov = (len(focal) - len(missing_focal)) / len(focal)

    proper_nouns = {
        raw.lower()
        for match in _ALPHA_TOKEN_RE.finditer(query)
        if match.start() > 0
        and (raw := match.group(0))[0].isupper()
        and raw.lower() not in _STOPWORDS
        and raw.lower() not in _GENERIC_QUERY_WORDS
    }
    missing_proper = bool(proper_nouns.intersection(missing_focal))

    lexical_low = overlap < LOW_LEXICAL_OVERLAP and top_score < score_midpoint
    focal_score_ceiling = score_midpoint * _FOCAL_SCORE_CEILING_RATIO
    # Flag low_confidence when topical score is below the ceiling AND either
    # a majority of focal terms are missing (focal_cov < 0.5) or a named
    # proper-noun entity from the query is completely absent. Single-word
    # paraphrases of common nouns/verbs stay low_confidence=False while still
    # surfacing missing_focal_terms as advisory metadata.
    focal_low = (
        bool(missing_focal)
        and top_score < focal_score_ceiling
        and (focal_cov < 0.5 or missing_proper)
    )

    out: dict[str, Any] = {
        "top_score": float(top_score),
        "score_margin": None if score_margin is None else float(score_margin),
        "lexical_overlap": float(overlap),
        "low_confidence": bool(lexical_low or focal_low),
        "missing_focal_terms": missing_focal,
        "focal_coverage": float(focal_cov),
    }
    if fusion_score is not None:
        out["fusion_score"] = float(fusion_score)
    return out
