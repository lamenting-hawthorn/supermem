"""Deterministic, zero-LLM user preference extractor.

Extracts concise first-person preference, profile, and setup statements from
user-authored turns (ignoring assistant/model lines when role prefixes are
present). Implements the :class:`~supermem.capture.fact_extractor.FactExtractor`
protocol so it can be used standalone or plugged into ``MemoryStores``.
"""

from __future__ import annotations

import re

from supermem.capture.fact_extractor import ExtractedFact

# Role-prefixed transcript lines, e.g. "user: ...", "- assistant: ...",
# "Human: ...", "[2024-01-01] User: ...".
_ROLE_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\[[^\]]*\]\s+)?(?:\*\*)?"
    r"(user|human|assistant|ai|bot|model|system)(?:\*\*)?\s*:\s*(.*)$",
    re.IGNORECASE,
)
_USER_ROLES = frozenset({"user", "human"})
_TRANSCRIPT_ANCHOR_ROLES = frozenset({"user", "human", "assistant"})

# Split on sentence-ending punctuation followed by whitespace, or on newlines.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_LEADING_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
_WHITESPACE_RE = re.compile(r"\s+")
_TRAILING_PUNCT_RE = re.compile(r"[.!?,;:\s]+$")

# Reject pure yes/no questions like "Do I like spicy food?" where the cue
# appears inside an interrogative rather than a first-person statement.
_QUESTION_START_RE = re.compile(
    r"^\s*(?:do|did|does|would|could|should|can|will|may|might|"
    r"have|has|had|am|are|is|was|were)\s+i\b",
    re.IGNORECASE,
)

# High-precision first-person preference, dislike, profile, and setup cues.
PREFERENCE_CUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Likes / dislikes / preferences
    re.compile(
        r"\bi\s+(?:also\s+|really\s+|actually\s+|definitely\s+|absolutely\s+|especially\s+)?"
        r"prefer\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi\s+(?:also\s+|really\s+|actually\s+|absolutely\s+)?(?:like|love|enjoy)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi\s+(?:really\s+|absolutely\s+)?(?:hate|dislike|detest)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bi\s+can(?:'|\u2019)t\s+stand\b", re.IGNORECASE),
    re.compile(
        r"\bi(?:'|\u2019)?m\s+a\s+(?:big\s+|huge\s+|massive\s+)?fan\s+of\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bmy\s+(?:all[- ]time\s+)?favou?rite\b", re.IGNORECASE),
    re.compile(r"\bi\s+tend\s+to\b", re.IGNORECASE),
    re.compile(r"\bi\s+usually\b", re.IGNORECASE),
    re.compile(
        r"\bi(?:'|\u2019)?m\s+(?:really\s+|very\s+)?(?:into|interested\s+in)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi\s+don(?:'|\u2019)t\s+(?:really\s+)?(?:like|enjoy|care\s+for)\b",
        re.IGNORECASE,
    ),
    # Setup / gear / tools / profile / dietary
    re.compile(r"\bi\s+currently\s+use\b", re.IGNORECASE),
    re.compile(r"\bi(?:'|\u2019)?m\s+currently\s+using\b", re.IGNORECASE),
    re.compile(r"\bi\s+use\b.{1,80}\bfor\b", re.IGNORECASE),
    re.compile(r"\bmy\s+current\b.{0,40}\bsetup\b", re.IGNORECASE),
    re.compile(r"\bi\s+shoot\s+(?:on|with)\b", re.IGNORECASE),
    re.compile(r"\bi\s+work\s+as\b", re.IGNORECASE),
    re.compile(r"\bi\s+live\s+in\b", re.IGNORECASE),
    re.compile(r"\bi(?:'|\u2019)?m\s+based\s+in\b", re.IGNORECASE),
    re.compile(r"\bi(?:'|\u2019)?m\s+allergic\s+to\b", re.IGNORECASE),
    re.compile(
        r"\bi(?:'|\u2019)?m\s+(?:a\s+)?"
        r"(?:vegetarian|vegan|pescatarian|gluten[- ]free|lactose[- ]intolerant)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi\s+follow\s+a\s+(?:vegetarian|vegan|keto|paleo|gluten[- ]free)\b",
        re.IGNORECASE,
    ),
)


def extract_user_authored_text(text: str) -> str:
    """Return user-authored lines when role prefixes exist, else the full text.

    Prevents assistant boilerplate ("I recommend...", "I love that idea!") from
    being mistaken for user preferences in multi-turn chat transcripts.
    """
    if not text:
        return ""
    lines = text.splitlines()
    has_role_prefix = any(
        (m := _ROLE_LINE_RE.match(line)) is not None
        and m.group(1).lower() in _TRANSCRIPT_ANCHOR_ROLES
        for line in lines
    )
    if not has_role_prefix:
        return text

    user_lines: list[str] = []
    current_role: str | None = None
    for line in lines:
        match = _ROLE_LINE_RE.match(line)
        if match:
            current_role = match.group(1).lower()
            body = match.group(2).strip()
            if current_role in _USER_ROLES and body:
                user_lines.append(body)
        elif current_role in _USER_ROLES and line.strip():
            user_lines.append(line.strip())
    return "\n".join(user_lines)


def count_preference_cues(text: str) -> int:
    """Count distinct high-precision first-person preference cues in text."""
    user_text = extract_user_authored_text(text)
    if not user_text:
        return 0
    matched = 0
    for sentence in _SENTENCE_SPLIT_RE.split(user_text):
        cleaned = _WHITESPACE_RE.sub(" ", _LEADING_BULLET_RE.sub("", sentence)).strip()
        if not cleaned or _QUESTION_START_RE.match(cleaned):
            continue
        if any(pattern.search(cleaned) for pattern in PREFERENCE_CUE_PATTERNS):
            matched += 1
    return matched


def _truncate_cleanly(text: str, max_chars: int) -> str:
    """Truncate text to at most ``max_chars`` on a word boundary."""
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rsplit(" ", 1)[0].strip()
    return clipped if clipped else text[:max_chars].strip()


def _normalize_dedup_key(text: str) -> str:
    return _TRAILING_PUNCT_RE.sub("", _WHITESPACE_RE.sub(" ", text).strip().lower())


class PreferenceExtractor:
    """Deterministic zero-LLM extractor compatible with :class:`FactExtractor`."""

    def __init__(
        self,
        *,
        obs_type: str = "preference",
        max_preferences: int = 10,
        min_chars: int = 15,
        max_chars: int = 300,
    ) -> None:
        self.obs_type = obs_type
        self.max_preferences = max(1, max_preferences)
        self.min_chars = max(1, min_chars)
        self.max_chars = max(self.min_chars, max_chars)

    def extract(
        self, episode_text: str, reference_timestamp: float | None = None
    ) -> list[ExtractedFact]:
        """Extract deduplicated first-person preference/setup sentences."""
        user_text = extract_user_authored_text(episode_text)
        if not user_text:
            return []

        results: list[ExtractedFact] = []
        seen: set[str] = set()
        for raw_sentence in _SENTENCE_SPLIT_RE.split(user_text):
            cleaned = _WHITESPACE_RE.sub(
                " ", _LEADING_BULLET_RE.sub("", raw_sentence)
            ).strip()
            if len(cleaned) < self.min_chars:
                continue
            if _QUESTION_START_RE.match(cleaned):
                continue
            if not any(pattern.search(cleaned) for pattern in PREFERENCE_CUE_PATTERNS):
                continue
            bounded = _truncate_cleanly(cleaned, self.max_chars)
            if len(bounded) < self.min_chars:
                continue
            key = _normalize_dedup_key(bounded)
            if not key or key in seen:
                continue
            seen.add(key)
            results.append(
                ExtractedFact(
                    text=bounded,
                    slot_key=None,
                    observed_at=reference_timestamp,
                    obs_type=self.obs_type,
                )
            )
            if len(results) >= self.max_preferences:
                break
        return results

    def __call__(
        self, episode_text: str, reference_timestamp: float
    ) -> list[ExtractedFact]:
        return self.extract(episode_text, reference_timestamp)


def extract_preferences(
    episode_text: str,
    reference_timestamp: float | None = None,
    *,
    obs_type: str = "preference",
    max_preferences: int = 10,
) -> list[ExtractedFact]:
    """Convenience helper to extract user preference statements from text."""
    return PreferenceExtractor(
        obs_type=obs_type, max_preferences=max_preferences
    ).extract(episode_text, reference_timestamp)


__all__ = [
    "PREFERENCE_CUE_PATTERNS",
    "PreferenceExtractor",
    "count_preference_cues",
    "extract_preferences",
    "extract_user_authored_text",
]
