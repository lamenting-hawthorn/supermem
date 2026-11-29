"""Deterministic write-time grounding for high-value relative date expressions.

The resolver is deliberately small and dependency-free. It never rewrites or
removes the original wording: a resolvable expression is followed by an ISO
calendar-date annotation, for example ``"yesterday"`` becomes
``"yesterday [2023-05-07]"``. Vague expressions such as "recently" are not
matched because no honest date can be derived from them.

Period expressions use the same calendar day shifted by the requested period
(``last week`` = seven days earlier; ``last month`` = same day one month
earlier, clamped at month end). ``last weekend`` is anchored to the Saturday
of the most recently completed weekend.
"""

from __future__ import annotations

import re
import time
from datetime import date, datetime, timedelta

_NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty-one": 21,
    "twenty one": 21,
    "twenty-two": 22,
    "twenty two": 22,
    "twenty-three": 23,
    "twenty three": 23,
    "twenty-four": 24,
    "twenty four": 24,
    "twenty-five": 25,
    "twenty five": 25,
    "twenty-six": 26,
    "twenty six": 26,
    "twenty-seven": 27,
    "twenty seven": 27,
    "twenty-eight": 28,
    "twenty eight": 28,
    "twenty-nine": 29,
    "twenty nine": 29,
    "thirty": 30,
}

# Longest number spellings first so "twenty one" wins over "one". The regex
# remains finite and dependency-free; numeric digits cover arbitrary values.
_NUMBER_PATTERN = (
    "(?:"
    + "|".join(
        sorted((re.escape(word) for word in _NUMBER_WORDS), key=len, reverse=True)
    )
    + r"|\d+)"
)

_ISO_ANNOTATION_LOOKAHEAD = r"(?!\s*\[\d{4}-\d{2}-\d{2}\])"

_RELATIVE_DATE_RE = re.compile(
    rf"""
    (?:
        \bthe\s+day\s+before\s+yesterday\b
      | \blast\s+weekend\b
      | \blast\s+night\b
      | \bthis\s+morning\b
      | \bthis\s+evening\b
      | \blast\s+week\b
      | \bnext\s+week\b
      | \blast\s+month\b
      | \bnext\s+month\b
      | \blast\s+year\b
      | \byesterday\b
      | \btomorrow\b
      | \btonight\b
      | \btoday\b
      | \b(?P<days_ago_n>{_NUMBER_PATTERN})\s+days?\s+ago\b
      | \b(?P<weeks_ago_n>{_NUMBER_PATTERN})\s+weeks?\s+ago\b
      | \b(?P<months_ago_n>{_NUMBER_PATTERN})\s+months?\s+ago\b
      | \bin\s+(?P<in_days_n>{_NUMBER_PATTERN})\s+days?\b
    )
    {_ISO_ANNOTATION_LOOKAHEAD}
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _coerce_reference(reference: datetime | date | float | int | None) -> datetime:
    """Coerce a datetime/date/epoch timestamp to a local datetime."""
    if reference is None:
        return datetime.fromtimestamp(time.time())
    if isinstance(reference, datetime):
        return reference
    if isinstance(reference, date):
        return datetime(reference.year, reference.month, reference.day)
    return datetime.fromtimestamp(float(reference))


def _number(value: str | None) -> int | None:
    if value is None:
        return None
    normalized = " ".join(value.strip().lower().replace("-", " ").split())
    if normalized.isdigit():
        return int(normalized)
    return _NUMBER_WORDS.get(normalized)


def _add_months(day: date, months: int) -> date:
    """Add signed calendar months, clamping the day at the target month end."""
    month_index = day.year * 12 + (day.month - 1) + months
    year, month_zero = divmod(month_index, 12)
    month = month_zero + 1
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    last_day = (next_month - timedelta(days=1)).day
    return date(year, month, min(day.day, last_day))


def _last_completed_weekend_start(today: date) -> date:
    """Saturday of the most recently completed weekend."""
    weekday = today.weekday()  # Monday=0, Saturday=5, Sunday=6
    if weekday == 5:
        return today - timedelta(days=7)
    if weekday == 6:
        return today - timedelta(days=8)
    days_since_saturday = (weekday - 5) % 7
    return today - timedelta(days=days_since_saturday)


def _resolution_for_match(match: re.Match[str], today: date) -> date | None:
    """Map one regex match to its deterministic calendar date."""
    text = " ".join(match.group(0).lower().split())

    days_ago = _number(match.group("days_ago_n"))
    if days_ago is not None:
        return today - timedelta(days=days_ago)
    weeks_ago = _number(match.group("weeks_ago_n"))
    if weeks_ago is not None:
        return today - timedelta(days=weeks_ago * 7)
    months_ago = _number(match.group("months_ago_n"))
    if months_ago is not None:
        return _add_months(today, -months_ago)
    in_days = _number(match.group("in_days_n"))
    if in_days is not None:
        return today + timedelta(days=in_days)

    if text == "the day before yesterday":
        return today - timedelta(days=2)
    if text in {"yesterday", "last night"}:
        return today - timedelta(days=1)
    if text == "tomorrow":
        return today + timedelta(days=1)
    if text in {"today", "tonight", "this morning", "this evening"}:
        return today
    if text == "last week":
        return today - timedelta(days=7)
    if text == "next week":
        return today + timedelta(days=7)
    if text == "last month":
        return _add_months(today, -1)
    if text == "next month":
        return _add_months(today, 1)
    if text == "last year":
        return _add_months(today, -12)
    if text == "last weekend":
        return _last_completed_weekend_start(today)
    return None


def resolve_relative_dates(
    text: str,
    reference: datetime | date | float | int | None = None,
) -> str:
    """Annotate resolvable relative dates with ``[YYYY-MM-DD]`` in ``text``.

    The original expression is always preserved. Absolute dates and vague
    expressions are left untouched. Supplying a datetime/date/epoch timestamp
    makes the transformation deterministic; omitting it uses the current local
    time. Running the function on already annotated text is idempotent.
    """
    if not text:
        return text
    today = _coerce_reference(reference).date()

    def replace(match: re.Match[str]) -> str:
        resolved = _resolution_for_match(match, today)
        if resolved is None:
            return match.group(0)
        return f"{match.group(0)} [{resolved.isoformat()}]"

    return _RELATIVE_DATE_RE.sub(replace, text)


# Readable alias for callers that describe the operation as annotation rather
# than resolution. The implementation is intentionally shared.
annotate_relative_dates = resolve_relative_dates


def resolution_reference_timestamp(
    observed_at: float | None,
    session_started_at: float | None,
    *,
    fallback: float | None = None,
) -> float:
    """Choose the write-time reference timestamp using observed/session/write order."""
    if observed_at is not None:
        return float(observed_at)
    if session_started_at is not None:
        return float(session_started_at)
    return time.time() if fallback is None else float(fallback)


__all__ = [
    "annotate_relative_dates",
    "resolve_relative_dates",
    "resolution_reference_timestamp",
]
