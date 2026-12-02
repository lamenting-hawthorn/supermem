"""Unit tests for intent-gated ACT-R-style activation heat."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import pytest_asyncio

from supermem.retrieval.activation import (
    ACTIVATION_HEAT_WEIGHT,
    activation_gate_open,
    activation_heat_scores,
    is_current_state_intent,
    is_denylisted_intent,
)
from supermem.retrieval.hybrid import HybridRetriever
from supermem.storage.database import DatabaseManager
from supermem.storage.graph import SqliteGraphStore
from supermem.storage.vector import ChromaManager

# ── Gate: denylisted intents never receive heat ──────────────────────────────


@pytest.mark.parametrize(
    "query",
    [
        "How many plants did I acquire in the last month?",
        "How many days passed between the FarmFresh and Instacart gigs?",
        "What is the order of the six museums I visited?",
        "What is the total number of concerts I attended?",
        "When did I buy my camera?",
        "How long have I been learning piano?",
        "What did I originally study in college?",
        "How often do I go running?",
        "List all of the books I read in 2023",
        "What trips did I take in March?",
    ],
)
def test_gate_denies_aggregation_temporal_historical(query: str) -> None:
    assert is_denylisted_intent(query)
    assert not activation_gate_open(query)


# ── Gate: current-state intents receive heat ─────────────────────────────────


@pytest.mark.parametrize(
    "query",
    [
        "What is my current camera?",
        "Do I still use the Sony A7III?",
        "Am I still learning Italian?",
        "What is my latest project at work?",
        "What phone do I currently use?",
        "What is my newest hobby?",
        "Where am I living nowadays?",
    ],
)
def test_gate_allows_current_state(query: str) -> None:
    assert is_current_state_intent(query)
    assert activation_gate_open(query)


# ── Gate: default OFF for unmarked factual queries ───────────────────────────


@pytest.mark.parametrize(
    "query",
    [
        "What camera do I use?",
        "Suggest lenses for my camera",
        "What brand of boots did I buy?",
        "Where does Alice work?",
    ],
)
def test_gate_defaults_closed_without_explicit_marker(query: str) -> None:
    assert not activation_gate_open(query)


# ── Gate: time-travel filters force-close regardless of intent ───────────────


def test_gate_closed_under_validity_pin() -> None:
    # valid_at pins a historical validity audit frame: heat stays off.
    assert not activation_gate_open("What is my current camera?", valid_at=1000.0)


@pytest.mark.parametrize(
    "query",
    [
        "Where did I buy my new car?",
        "How much did my new laptop cost?",
        "When did I get my new phone?",
    ],
)
def test_gate_closed_for_new_noun_object_descriptions(query: str) -> None:
    # "new car/phone/laptop" as object descriptions must not trigger heat —
    # the noisy (new|latest)-noun allowlist pattern was removed for this.
    assert not activation_gate_open(query)


def test_gate_open_under_as_of_clock_pin() -> None:
    # as_of pins the frame clock (benchmark harnesses set it on every search);
    # freshness anchoring inside the frame keeps ordering coherent.
    assert activation_gate_open("What is my current camera?", as_of=1000.0)


# ── Heat math ────────────────────────────────────────────────────────────────


def test_heat_empty_rows() -> None:
    assert activation_heat_scores([], now=time.time()) == {}


def test_heat_bounded_zero_one() -> None:
    now = time.time()
    rows = [
        {
            "id": i,
            "access_count": i * 3,
            "observed_at": now - 86400 * i,
            "created_at": now - 86400 * i,
        }
        for i in range(1, 10)
    ]
    heat = activation_heat_scores(rows, now=now)
    assert all(0.0 <= value <= 1.0 for value in heat.values())


def test_heat_freshness_monotonic_when_frequency_equal() -> None:
    now = time.time()
    rows = [
        {
            "id": 1,
            "access_count": 0,
            "observed_at": now - 86400,
            "created_at": now - 86400,
        },
        {
            "id": 2,
            "access_count": 0,
            "observed_at": now - 86400 * 60,
            "created_at": now - 86400 * 60,
        },
    ]
    heat = activation_heat_scores(rows, now=now)
    assert heat[1] > heat[2]


def test_heat_frequency_beats_staleness() -> None:
    now = time.time()
    rows = [
        {
            "id": 1,
            "access_count": 0,
            "observed_at": now - 86400,
            "created_at": now - 86400,
        },
        {
            "id": 2,
            "access_count": 20,
            "observed_at": now - 86400 * 90,
            "created_at": now - 86400 * 90,
        },
    ]
    heat = activation_heat_scores(rows, now=now)
    assert heat[2] > heat[1]


def test_heat_uniform_input_uniform_output() -> None:
    now = time.time()
    rows = [
        {
            "id": i,
            "access_count": 0,
            "observed_at": now - 86400 * 10,
            "created_at": now - 86400 * 10,
        }
        for i in range(5)
    ]
    heat = activation_heat_scores(rows, now=now)
    assert len({round(value, 9) for value in heat.values()}) == 1


def test_heat_falls_back_to_created_at() -> None:
    now = time.time()
    rows = [
        {"id": 1, "access_count": 0, "observed_at": None, "created_at": now - 86400},
        {
            "id": 2,
            "access_count": 0,
            "observed_at": None,
            "created_at": now - 86400 * 60,
        },
    ]
    heat = activation_heat_scores(rows, now=now)
    assert heat[1] > heat[2]


def test_weight_is_bounded_temporal_scale() -> None:
    assert ACTIVATION_HEAT_WEIGHT == 0.08


# ── Integration: retrieval ordering ─────────────────────────────────────────


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> DatabaseManager:
    d = DatabaseManager(tmp_path / "activation_test.db")
    await d.init()
    yield d
    await d.close()


@pytest_asyncio.fixture
async def retriever(db: DatabaseManager) -> HybridRetriever:
    graph = SqliteGraphStore(db)
    graph.init()
    return HybridRetriever(db=db, graph=graph, vector=ChromaManager())


async def _seed_camera_beliefs(db: DatabaseManager) -> tuple[int, int]:
    """Older stale belief + newer current belief, both lexically similar."""
    now = time.time()
    stale = await db.write_observation(
        "I use the Canon EOS R5 as my camera",
        observed_at=now - 86400 * 120,
    )
    fresh = await db.write_observation(
        "I use the Sony A7III as my camera",
        observed_at=now - 86400 * 2,
    )
    return stale, fresh


@pytest.mark.asyncio
async def test_current_state_query_promotes_fresh_evidence(
    db: DatabaseManager, retriever: HybridRetriever
) -> None:
    stale, fresh = await _seed_camera_beliefs(db)
    baseline = await retriever.search(
        "What is my current camera?", tier_limit=1, enable_activation=False
    )
    heated = await retriever.search(
        "What is my current camera?", tier_limit=1, enable_activation=True
    )
    assert set(baseline.obs_ids) == set(heated.obs_ids)
    assert heated.obs_ids[0] == fresh
    assert heated.metadata.get("activation_heat") is True
    if baseline.obs_ids[0] == stale:
        assert heated.obs_ids != baseline.obs_ids  # ordering actually changed
    assert "activation_heat" not in baseline.metadata


@pytest.mark.asyncio
async def test_aggregation_query_never_heated(
    db: DatabaseManager, retriever: HybridRetriever
) -> None:
    await _seed_camera_beliefs(db)
    result = await retriever.search(
        "How many cameras have I owned?", tier_limit=1, enable_activation=True
    )
    assert "activation_heat" not in result.metadata


@pytest.mark.asyncio
async def test_unmarked_query_never_heated(
    db: DatabaseManager, retriever: HybridRetriever
) -> None:
    await _seed_camera_beliefs(db)
    result = await retriever.search(
        "What camera do I use?", tier_limit=1, enable_activation=True
    )
    assert "activation_heat" not in result.metadata


@pytest.mark.asyncio
async def test_disabled_by_default(
    db: DatabaseManager, retriever: HybridRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SUPERMEM_ACTIVATION_HEAT", raising=False)
    await _seed_camera_beliefs(db)
    result = await retriever.search("What is my current camera?", tier_limit=1)
    assert "activation_heat" not in result.metadata


@pytest.mark.asyncio
async def test_access_count_increments_when_enabled(
    db: DatabaseManager, retriever: HybridRetriever
) -> None:
    _stale, fresh = await _seed_camera_beliefs(db)
    await retriever.search(
        "What is my current camera?", tier_limit=1, enable_activation=True
    )
    rows = await retriever.get_observations([fresh])
    assert rows[0]["access_count"] == 1
    assert rows[0]["last_accessed_at"] is not None


@pytest.mark.asyncio
async def test_access_count_untouched_when_disabled(
    db: DatabaseManager, retriever: HybridRetriever
) -> None:
    _stale, fresh = await _seed_camera_beliefs(db)
    await retriever.search(
        "What is my current camera?", tier_limit=1, enable_activation=False
    )
    rows = await retriever.get_observations([fresh])
    assert rows[0]["access_count"] == 0


@pytest.mark.asyncio
async def test_frequency_signal_accumulates_and_heats(
    db: DatabaseManager, retriever: HybridRetriever
) -> None:
    now = time.time()
    popular = await db.write_observation(
        "I often hike the alpine ridge trail", observed_at=now - 86400 * 45
    )
    niche = await db.write_observation(
        "I hike the riverside trail sometimes", observed_at=now - 86400 * 45
    )
    for _ in range(5):
        await db.record_access([popular])
    heated = await retriever.search(
        "What trail do I currently hike?", tier_limit=1, enable_activation=True
    )
    assert heated.obs_ids[0] == popular
    assert heated.obs_ids.index(popular) < heated.obs_ids.index(niche)


@pytest.mark.asyncio
async def test_validity_pinned_query_not_heated(
    db: DatabaseManager, retriever: HybridRetriever
) -> None:
    await _seed_camera_beliefs(db)
    result = await retriever.search(
        "What is my current camera?",
        tier_limit=1,
        valid_at=time.time() - 86400 * 30,
        enable_activation=True,
    )
    assert "activation_heat" not in result.metadata


@pytest.mark.asyncio
async def test_confidence_metadata_unaffected_by_heat(
    db: DatabaseManager, retriever: HybridRetriever
) -> None:
    """Heat must never inflate topical confidence scoring."""
    await _seed_camera_beliefs(db)
    cold = await retriever.search(
        "What is my current camera?", tier_limit=1, enable_activation=False
    )
    hot = await retriever.search(
        "What is my current camera?", tier_limit=1, enable_activation=True
    )
    cold_conf = cold.metadata.get("confidence", {})
    hot_conf = hot.metadata.get("confidence", {})
    assert cold_conf.get("low_confidence") == hot_conf.get("low_confidence")


@pytest.mark.asyncio
async def test_migration_columns_exist(db: DatabaseManager) -> None:
    oid = await db.write_observation("migration column check")
    record = (await db.get_observations([oid]))[0]
    assert "access_count" in record
    assert "last_accessed_at" in record
    assert record["access_count"] == 0
