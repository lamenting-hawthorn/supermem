"""Temporal expression parsing and observed-time retrieval support."""

from __future__ import annotations

import calendar
import re
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from supermem.core.retriever import BaseRetriever, RetrievalResult
from supermem.logging import get_logger

if TYPE_CHECKING:
    from supermem.storage.database import DatabaseManager

log = get_logger(__name__)

_DURATION_RE = re.compile(
    r"\bhow\s+many\s+(?:days?|weeks?|months?|years?)\s+"
    r"(?:ago|since|have\s+passed|passed|between)\b"
    r"|\bhow\s+long\s+(?:ago|has|have|since)\b",
    re.IGNORECASE,
)
_MONTHS = "|".join(calendar.month_name[1:])


def _utc(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, tzinfo=timezone.utc)


def parse_time_window(
    query: str, *, now: float | None = None
) -> tuple[float, float] | None:
    """Resolve a named temporal expression in ``query`` to a UTC window.

    Duration questions are intentionally not windows: "how many weeks ago..."
    asks for an arithmetic answer, while this parser only boosts retrieval
    inside explicitly named intervals.
    """
    if _DURATION_RE.search(query):
        return None
    ref = datetime.fromtimestamp(
        now if now is not None else time.time(), tz=timezone.utc
    )
    today = _utc(ref.year, ref.month, ref.day)
    lowered = query.lower()

    def emit(start: datetime, end: datetime) -> tuple[float, float]:
        return start.timestamp(), end.timestamp()

    if re.search(r"\btoday\b", lowered):
        return emit(today, ref)
    if re.search(r"\byesterday\b", lowered):
        return emit(today - timedelta(days=1), today)

    week_start = today - timedelta(days=today.weekday())
    if re.search(r"\bthis week\b", lowered):
        return emit(week_start, ref)
    if re.search(r"\blast week\b", lowered):
        return emit(week_start - timedelta(days=7), week_start)

    month_start = _utc(ref.year, ref.month, 1)
    if re.search(r"\bthis month\b", lowered):
        return emit(month_start, ref)
    if re.search(r"\bin\s+the\s+(?:last|past)\s+month\b", lowered):
        return emit(ref - timedelta(days=30), ref)
    if re.search(r"\blast month\b", lowered):
        if ref.month == 1:
            previous = _utc(ref.year - 1, 12, 1)
        else:
            previous = _utc(ref.year, ref.month - 1, 1)
        return emit(previous, month_start)

    if re.search(
        r"\b(?:this\s+year|since\s+the\s+(?:start|beginning)\s+of\s+(?:the|this)\s+year)\b",
        lowered,
    ):
        return emit(_utc(ref.year, 1, 1), ref)
    if re.search(r"\blast year\b", lowered):
        return emit(_utc(ref.year - 1, 1, 1), _utc(ref.year, 1, 1))

    match = re.search(r"\b(\d+)\s+days?\s+ago\b", lowered)
    if match:
        target = today - timedelta(days=int(match.group(1)))
        target_start = _utc(target.year, target.month, target.day)
        target_end = target_start + timedelta(days=1)
        return emit(target_start - timedelta(days=1), target_end + timedelta(days=1))

    if re.search(r"\bpast week\b", lowered):
        return emit(ref - timedelta(days=7), ref)

    match = re.search(r"\b(?:past|last)\s+(\d+)\s+(day|days|week|weeks)\b", lowered)
    if match:
        amount = int(match.group(1))
        days = amount * (7 if match.group(2).startswith("week") else 1)
        return emit(ref - timedelta(days=days), ref)

    match = re.search(
        rf"\bin\s+({_MONTHS})(?:\s+((?:199\d|20\d{{2}})))?\b", query, re.IGNORECASE
    )
    if match:
        month = list(calendar.month_name).index(match.group(1).capitalize())
        year = int(match.group(2)) if match.group(2) else ref.year
        if not match.group(2) and month > ref.month:
            year -= 1
        start = _utc(year, month, 1)
        if month == 12:
            end = _utc(year + 1, 1, 1)
        else:
            end = _utc(year, month + 1, 1)
        return emit(start, end)

    match = re.search(r"\bin\s+((?:199\d|20\d{2}))\b", lowered)
    if match:
        year = int(match.group(1))
        return emit(_utc(year, 1, 1), _utc(year + 1, 1, 1))

    return None


class TemporalRetriever(BaseRetriever):
    """Observed-time retrieval channel for explicitly named time windows."""

    def __init__(self, db: "DatabaseManager") -> None:
        self._db = db

    @property
    def tier(self) -> int:
        return 1

    @property
    def available(self) -> bool:
        return True

    async def search(
        self,
        query: str,
        limit: int = 10,
        *,
        as_of: float | None = None,
        valid_at: float | None = None,
        min_confidence: float | None = None,
        max_sensitivity: str | None = None,
        candidate_ids: list[int] | None = None,
    ) -> RetrievalResult:
        t0 = self._now_ms()
        try:
            window = parse_time_window(query, now=as_of)
            if window is None:
                return RetrievalResult(
                    source_tier=self.tier, latency_ms=self._now_ms() - t0
                )
            ids = await self._db.obs_ids_in_time_window(
                window[0],
                window[1],
                limit=limit,
                as_of=as_of,
                valid_at=valid_at,
                min_confidence=min_confidence,
                max_sensitivity=max_sensitivity,
                candidate_ids=candidate_ids,
            )
            return RetrievalResult(
                obs_ids=ids,
                source_tier=self.tier,
                latency_ms=self._now_ms() - t0,
                metadata={"scores": {oid: 0.5 for oid in ids}, "time_window": window},
            )
        except Exception as exc:
            log.warning("temporal_retriever_failed", error=str(exc))
            return RetrievalResult(
                source_tier=self.tier, latency_ms=self._now_ms() - t0
            )
