"""Deterministic write-time relative-date resolution tests."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
import pytest_asyncio

from supermem.capture.relative_dates import resolve_relative_dates
from supermem.storage.database import DatabaseManager

REFERENCE = datetime(2023, 5, 8, 15, 30)  # Monday


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("I went yesterday", "I went yesterday [2023-05-07]"),
        ("I went today", "I went today [2023-05-08]"),
        ("dinner tonight", "dinner tonight [2023-05-08]"),
        ("flight tomorrow", "flight tomorrow [2023-05-09]"),
        ("called last night", "called last night [2023-05-07]"),
        ("saw her last week", "saw her last week [2023-05-01]"),
        ("due next week", "due next week [2023-05-15]"),
        ("moved last month", "moved last month [2023-04-08]"),
        ("renew next month", "renew next month [2023-06-08]"),
        ("switched last year", "switched last year [2022-05-08]"),
        ("left 3 days ago", "left 3 days ago [2023-05-05]"),
        ("left two weeks ago", "left two weeks ago [2023-04-24]"),
        ("left 2 months ago", "left 2 months ago [2023-03-08]"),
        ("this morning I ran", "this morning [2023-05-08] I ran"),
        ("this evening I cook", "this evening [2023-05-08] I cook"),
        (
            "the day before yesterday was wet",
            "the day before yesterday [2023-05-06] was wet",
        ),
        ("arrives in 3 days", "arrives in 3 days [2023-05-11]"),
        ("visited last weekend", "visited last weekend [2023-05-06]"),
    ],
)
def test_relative_date_patterns_resolve_deterministically(
    source: str, expected: str
) -> None:
    assert resolve_relative_dates(source, REFERENCE) == expected


def test_non_date_and_vague_text_is_untouched() -> None:
    source = "We may meet recently, soon, or later; no calendar was named."
    assert resolve_relative_dates(source, REFERENCE) == source


def test_already_absolute_date_text_is_untouched() -> None:
    source = "I went on 2023-05-07 and wrote it on 05/07/2023."
    assert resolve_relative_dates(source, REFERENCE) == source


def test_double_application_is_idempotent() -> None:
    once = resolve_relative_dates("I went yesterday", REFERENCE)
    assert once == "I went yesterday [2023-05-07]"
    assert resolve_relative_dates(once, REFERENCE) == once


def test_month_end_clamps_deterministically() -> None:
    reference = datetime(2024, 3, 31)
    assert resolve_relative_dates("last month", reference) == "last month [2024-02-29]"
    assert (
        resolve_relative_dates("next month", datetime(2024, 1, 31))
        == "next month [2024-02-29]"
    )


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> DatabaseManager:
    database = DatabaseManager(tmp_path / "dates.db")
    await database.init()
    yield database
    await database.close()


@pytest.mark.asyncio
async def test_write_resolves_against_observed_at(db: DatabaseManager) -> None:
    observed = datetime(2023, 5, 8, 12).timestamp()
    obs_id = await db.write_observation("I went yesterday", observed_at=observed)

    rows = await db.get_observations([obs_id])
    assert rows[0]["content"] == "I went yesterday [2023-05-07]"


@pytest.mark.asyncio
async def test_write_uses_session_timestamp_when_observed_at_missing(
    db: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = await db.create_session()
    assert db._conn is not None
    session_ts = datetime(2023, 5, 8, 9).timestamp()
    await db._conn.execute(
        "UPDATE sessions SET started_at = ? WHERE id = ?", (session_ts, session_id)
    )
    await db._conn.commit()

    obs_id = await db.write_observation("I went yesterday", session_id=session_id)

    rows = await db.get_observations([obs_id])
    assert rows[0]["content"] == "I went yesterday [2023-05-07]"


@pytest.mark.asyncio
async def test_write_double_application_is_idempotent(db: DatabaseManager) -> None:
    observed = datetime(2023, 5, 8, 12).timestamp()
    obs_id = await db.write_observation(
        "I went yesterday [2023-05-07]", observed_at=observed
    )

    rows = await db.get_observations([obs_id])
    assert rows[0]["content"] == "I went yesterday [2023-05-07]"


@pytest.mark.asyncio
async def test_write_resolution_can_be_disabled(
    db: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SUPERMEM_RESOLVE_RELATIVE_DATES", "false")
    observed = datetime(2023, 5, 8, 12).timestamp()
    obs_id = await db.write_observation("I went yesterday", observed_at=observed)

    rows = await db.get_observations([obs_id])
    assert rows[0]["content"] == "I went yesterday"
