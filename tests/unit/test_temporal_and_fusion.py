"""Regression tests for calibrated fusion and explicit temporal retrieval."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from supermem.retrieval.hybrid import HybridRetriever, score_interpolate
from supermem.retrieval.temporal import parse_time_window
from supermem.storage.database import DatabaseManager
from supermem.storage.graph import SqliteGraphStore


def ts(year: int, month: int, day: int, hour: int = 12) -> float:
    return datetime(year, month, day, hour, tzinfo=timezone.utc).timestamp()


NOW = ts(2024, 11, 15, 15)


def test_parse_time_window_today() -> None:
    start, end = parse_time_window("what happened today", now=NOW)  # type: ignore[misc]
    assert start == ts(2024, 11, 15, 0)
    assert end == NOW


def test_parse_time_window_yesterday() -> None:
    start, end = parse_time_window("what happened yesterday", now=NOW)  # type: ignore[misc]
    assert start == ts(2024, 11, 14, 0)
    assert end == ts(2024, 11, 15, 0)


def test_parse_time_window_last_week() -> None:
    start, end = parse_time_window("what did we decide last week", now=NOW)  # type: ignore[misc]
    assert start == ts(2024, 11, 4, 0)
    assert end == ts(2024, 11, 11, 0)


def test_parse_time_window_last_month() -> None:
    start, end = parse_time_window("what changed last month", now=NOW)  # type: ignore[misc]
    assert start == ts(2024, 10, 1, 0)
    assert end == ts(2024, 11, 1, 0)


def test_parse_time_window_n_days_ago_uses_tolerance() -> None:
    start, end = parse_time_window("what happened 3 days ago", now=NOW)  # type: ignore[misc]
    assert start == ts(2024, 11, 11, 0)
    assert end == ts(2024, 11, 14, 0)


def test_parse_time_window_month_name() -> None:
    start, end = parse_time_window("what did I do in September", now=NOW)  # type: ignore[misc]
    assert start == ts(2024, 9, 1, 0)
    assert end == ts(2024, 10, 1, 0)


def test_parse_time_window_month_with_explicit_year() -> None:
    start, end = parse_time_window("what happened in September 2023", now=NOW)  # type: ignore[misc]
    assert start == ts(2023, 9, 1, 0)
    assert end == ts(2023, 10, 1, 0)


def test_parse_time_window_year() -> None:
    start, end = parse_time_window("what did I do in 2024", now=NOW)  # type: ignore[misc]
    assert start == ts(2024, 1, 1, 0)
    assert end == ts(2025, 1, 1, 0)


@pytest.mark.parametrize(
    "query",
    [
        "how many weeks ago did I mention alpha?",
        "how long ago did I mention alpha?",
        "how many days since we decided alpha?",
    ],
)
def test_duration_questions_do_not_open_time_channel(query: str) -> None:
    assert parse_time_window(query, now=NOW) is None


def test_parse_time_window_longmemeval_count_within_last_month() -> None:
    start, end = parse_time_window(
        "How many plants did I acquire in the last month?", now=NOW
    )  # type: ignore[misc]
    assert end == NOW
    assert end - start == 30 * 86400


@pytest.mark.parametrize(
    "query",
    [
        "How many days did I spend on camping trips in the United States this year?",
        "How much total money have I spent on bike-related expenses since the start of the year?",
    ],
)
def test_parse_time_window_longmemeval_count_within_current_year(query: str) -> None:
    start, end = parse_time_window(query, now=NOW)  # type: ignore[misc]
    assert start == ts(2024, 1, 1, 0)
    assert end == NOW


@pytest.mark.parametrize(
    "query",
    [
        "How many months have passed since I last visited a museum?",
        "How many days passed between my visit to MoMA and the Met?",
    ],
)
def test_elapsed_duration_questions_remain_guarded(query: str) -> None:
    assert parse_time_window(query, now=NOW) is None


def test_score_interpolate_tiny_bm25_does_not_overpower_vector() -> None:
    ranked = score_interpolate([(1, 1e-5)], [(2, 0.9)])
    assert ranked[0] == 2


def test_score_interpolate_preserves_score_margin() -> None:
    ranked = score_interpolate([(1, 1.0), (2, 0.1)], [])
    assert ranked == [1, 2]
    reversed_ranked = score_interpolate([(1, 0.1), (2, 1.0)], [])
    assert reversed_ranked == [2, 1]


def test_score_interpolate_time_window_boost() -> None:
    # Equal content scores become strictly ordered by the explicit time boost.
    ranked = score_interpolate(
        [(1, 0.5), (2, 0.5)], [], time_scored=[(2, 1.0)], time_weight=0.25
    )
    assert ranked == [2, 1]


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> DatabaseManager:
    database = DatabaseManager(tmp_path / "temporal_fusion.db")
    await database.init()
    yield database
    await database.close()


@pytest_asyncio.fixture
async def graph(db: DatabaseManager) -> SqliteGraphStore:
    manager = SqliteGraphStore(db)
    manager.init()
    return manager


@pytest.mark.asyncio
async def test_score_interp_end_to_end_real_database(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    alpha = await db.write_observation("project alpha uses calibrated retrieval")
    await db.write_observation("unrelated project beta note")
    retriever = HybridRetriever(db=db, graph=graph, vector=None)
    result = await retriever.search(
        "project alpha calibrated", tier_limit=1, limit=5, fusion="score_interp"
    )
    assert result.metadata["fusion"] == "score_interp"
    assert result.obs_ids[0] == alpha
    assert "fts" in result.metadata["tiers"]


@pytest.mark.asyncio
async def test_invalid_fusion_raises(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    retriever = HybridRetriever(db=db, graph=graph, vector=None)
    with pytest.raises(ValueError, match="Unknown fusion mode"):
        await retriever.search("alpha", fusion="bogus")


@pytest.mark.asyncio
async def test_time_window_channel_end_to_end(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    now_utc = datetime.now(timezone.utc)
    today_start = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday_noon = today_start.timestamp() - 12 * 3600
    inside = await db.write_observation(
        "release checklist alpha was updated",
        observed_at=yesterday_noon,
    )
    outside = await db.write_observation(
        "release checklist alpha older duplicate",
        observed_at=yesterday_noon - 20 * 86400,
    )
    retriever = HybridRetriever(db=db, graph=graph, vector=None)
    result = await retriever.search(
        "release alpha yesterday",
        tier_limit=1,
        limit=5,
        fusion="score_interp",
        enable_time_channel=True,
    )
    assert result.obs_ids[0] == inside
    assert outside not in result.obs_ids[:1]
    assert "time" in result.metadata["tiers"]
    assert "time_window" in result.metadata


@pytest.mark.asyncio
async def test_time_window_checks_all_content_candidates_without_recency_truncation(
    db: DatabaseManager, graph: SqliteGraphStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_utc = datetime.now(timezone.utc)
    today_start = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday_start = today_start.timestamp() - 86400
    yesterday_end = today_start.timestamp()

    gold_ids: list[int] = []
    for i in range(5):
        gold_ids.append(
            await db.write_observation(
                f"alpha gold evidence {i}",
                observed_at=yesterday_start + i * 60,
            )
        )
    distractor_ids: list[int] = []
    for i in range(35):
        distractor_ids.append(
            await db.write_observation(
                f"alpha newer overlapping distractor {i} with shared padding",
                observed_at=yesterday_start + 3600 + i * 60,
            )
        )

    candidates = gold_ids + distractor_ids
    limited_window = await db.obs_ids_in_time_window(
        yesterday_start, yesterday_end, limit=30
    )
    assert gold_ids[0] not in limited_window  # setup reproduces the old bias

    candidate_window = await db.obs_ids_in_time_window(
        yesterday_start,
        yesterday_end,
        limit=30,
        candidate_ids=candidates,
    )
    assert set(candidate_window) == set(candidates)
    assert gold_ids[0] in candidate_window

    retriever = HybridRetriever(db=db, graph=graph, vector=None)
    original_window_query = db.obs_ids_in_time_window
    captured_candidate_ids: list[list[int] | None] = []

    async def spy_window_query(*args: Any, **kwargs: Any) -> list[int]:
        candidate_ids = kwargs.get("candidate_ids")
        assert candidate_ids is None or isinstance(candidate_ids, list)
        captured_candidate_ids.append(candidate_ids)
        return await original_window_query(*args, **kwargs)

    monkeypatch.setattr(db, "obs_ids_in_time_window", spy_window_query)
    result = await retriever.search(
        "alpha yesterday",
        tier_limit=1,
        limit=5,
        fusion="score_interp",
        enable_time_channel=True,
    )
    assert captured_candidate_ids and captured_candidate_ids[0] is not None
    assert gold_ids[0] in captured_candidate_ids[0]
    assert gold_ids[0] in result.obs_ids
    assert "time" in result.metadata["tiers"]


@pytest.mark.asyncio
async def test_duration_guard_prevents_time_channel(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await db.write_observation("release alpha was updated", observed_at=time.time())
    retriever = HybridRetriever(db=db, graph=graph, vector=None)
    result = await retriever.search(
        "how many weeks ago did I update release alpha?",
        tier_limit=1,
        fusion="score_interp",
    )
    assert "time_window" not in result.metadata
    assert "time" not in result.metadata["tiers"]


def test_parse_time_window_past_week_and_year_bounds() -> None:
    start, end = parse_time_window("what happened past week", now=NOW)  # type: ignore[misc]
    assert end == NOW
    assert end - start == 7 * 86400
    assert parse_time_window("in 1905", now=NOW) is None
    assert parse_time_window("in 1990", now=NOW) is not None
    assert parse_time_window("in 2099", now=NOW) is not None
    assert parse_time_window("in 2100", now=NOW) is None


@pytest.mark.asyncio
async def test_temporal_retriever_database_failure_degrades_empty(
    db: DatabaseManager,
) -> None:
    from supermem.retrieval.temporal import TemporalRetriever

    async def fail(*args: object, **kwargs: object) -> list[int]:
        raise RuntimeError("database down")

    db.obs_ids_in_time_window = fail  # type: ignore[method-assign]
    result = await TemporalRetriever(db).search("what happened yesterday")
    assert result.obs_ids == []
    assert result.source_tier == 1


@pytest.mark.asyncio
async def test_pure_time_window_results_are_tier_one_when_content_channels_empty(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    now_utc = datetime.now(timezone.utc)
    today_start = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    inside = await db.write_observation(
        "zqxv release note", observed_at=today_start.timestamp() - 3600
    )
    retriever = HybridRetriever(db=db, graph=graph, vector=None)
    result = await retriever.search("yesterday", tier_limit=1, fusion="score_interp")
    assert result.obs_ids == [inside]
    assert result.source_tier == 1
    assert result.metadata["tiers"] == ["time"]


def test_fusion_mode_from_env_normalizes_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from supermem.config import fusion_mode_from_env

    monkeypatch.delenv("SUPERMEM_FUSION_MODE", raising=False)
    assert fusion_mode_from_env() == "score_interp"
    monkeypatch.setenv("SUPERMEM_FUSION_MODE", " RRF ")
    assert fusion_mode_from_env() == "rrf"
    monkeypatch.setenv("SUPERMEM_FUSION_MODE", " SCORE_INTERP ")
    assert fusion_mode_from_env() == "score_interp"
    monkeypatch.setenv("SUPERMEM_FUSION_MODE", "bogus")
    with pytest.raises(ValueError, match="Unknown fusion mode"):
        fusion_mode_from_env()
