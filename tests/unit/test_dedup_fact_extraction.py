"""Exact/semantic write deduplication and provider-based fact extraction tests."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from supermem.capture.fact_extractor import ExtractedFact
from supermem.composition import MemoryStores
from supermem.retrieval.hybrid import HybridRetriever
from supermem.storage.database import DatabaseManager, normalized_content_hash
from supermem.storage.graph import SqliteGraphStore


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> DatabaseManager:
    database = DatabaseManager(tmp_path / "dedup_facts.db")
    await database.init()
    yield database
    await database.close()


@pytest_asyncio.fixture
async def graph(db: DatabaseManager) -> SqliteGraphStore:
    store = SqliteGraphStore(db)
    store.init()
    return store


class FakeVector:
    def __init__(self, hits: list[tuple[int, float]] | None = None):
        self.available = True
        self.hits = hits or []
        self.searches = 0
        self.upserts: list[tuple[list[str], int | None]] = []
        self.deleted: list[int] = []

    async def search(self, query: str, limit: int = 10) -> list[tuple[int, float]]:
        self.searches += 1
        return self.hits[:limit]

    async def upsert_chunks(
        self,
        chunks: list[str],
        *,
        obs_id: int | None = None,
        source_uri: str | None = None,
        source_kind=None,
    ) -> None:
        self.upserts.append((chunks, obs_id))

    async def delete_obs(self, obs_id: int) -> None:
        self.deleted.append(obs_id)


def make_stores(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    vector: FakeVector | None = None,
    fact_extractor: Any = None,
) -> MemoryStores:
    return MemoryStores(
        db=db,
        graph=graph,
        vector=vector,  # type: ignore[arg-type]
        retriever=HybridRetriever(db=db, graph=graph, vector=None),
        fact_extractor=fact_extractor,
    )


async def row(db: DatabaseManager, obs_id: int) -> dict[str, Any]:
    assert db._conn is not None
    async with db._conn.execute(
        "SELECT * FROM observations WHERE id = ?", (obs_id,)
    ) as cur:
        result = await cur.fetchone()
    assert result is not None
    return dict(result)


async def rows_of_type(db: DatabaseManager, obs_type: str) -> list[dict[str, Any]]:
    assert db._conn is not None
    async with db._conn.execute(
        "SELECT * FROM observations WHERE type = ? ORDER BY id", (obs_type,)
    ) as cur:
        return [dict(row) for row in await cur.fetchall()]


@pytest.mark.asyncio
async def test_normalized_hash_migration_backfills_existing_rows(
    tmp_path: Path,
) -> None:
    path = tmp_path / "legacy_normalized.db"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                created_at REAL NOT NULL DEFAULT 0,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                tier_used INTEGER,
                latency_ms REAL,
                tool_name TEXT,
                type TEXT NOT NULL DEFAULT 'observation',
                source_id TEXT,
                source_span TEXT,
                observed_at REAL,
                valid_from REAL,
                valid_until REAL,
                confidence REAL NOT NULL DEFAULT 1.0,
                trust_level TEXT NOT NULL DEFAULT 'unknown',
                sensitivity TEXT NOT NULL DEFAULT 'normal',
                status TEXT NOT NULL DEFAULT 'active',
                expires_at REAL,
                slot_key TEXT,
                replaces_obs_id INTEGER,
                superseded_by INTEGER
            )""")
        conn.execute(
            "INSERT INTO observations (content, content_hash) VALUES (?, ?)",
            ("Legacy   Mixed CASE content", "raw-hash"),
        )
        conn.commit()

    database = DatabaseManager(path)
    await database.init()
    try:
        assert database._conn is not None
        async with database._conn.execute(
            "SELECT normalized_content_hash FROM observations WHERE id = 1"
        ) as cur:
            row = await cur.fetchone()
        assert row is not None
        assert row[0] == normalized_content_hash("legacy mixed case content")
        found = await database.find_active_observation_by_normalized_hash(
            normalized_content_hash("LEGACY mixed     case content")
        )
        assert found is not None and found["id"] == 1
    finally:
        await database.close()


@pytest.mark.asyncio
async def test_exact_dedup_normalizes_case_and_whitespace_without_vector_work(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_EXACT_DEDUP", "true")
    vector = FakeVector()
    stores = make_stores(db, graph, vector)
    first = await stores.write_observation_with_revision("User likes   Green Tea")
    second = await stores.write_observation_with_revision("user likes green tea")

    assert second["obs_id"] == first["obs_id"]
    assert second["exact_duplicate"] is True
    assert vector.searches == 1  # only the first, non-duplicate write searched vectors
    observations = await rows_of_type(db, "observation")
    assert len(observations) == 1


@pytest.mark.asyncio
async def test_concurrent_exact_duplicate_writes_are_atomic(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_EXACT_DEDUP", "true")
    stores = make_stores(db, graph, None)

    results = await asyncio.gather(
        *[
            stores.write_observation_with_revision("concurrent duplicate content")
            for _ in range(8)
        ]
    )

    assert {result["obs_id"] for result in results} == {results[0]["obs_id"]}
    assert len(await rows_of_type(db, "observation")) == 1


@pytest.mark.asyncio
async def test_exact_dedup_never_swallows_explicit_revision_writes(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: slot-keyed rewrites must execute even when the new content
    duplicates an unrelated active row — dedup is for plain captures only."""
    monkeypatch.setenv("SUPERMEM_EXACT_DEDUP", "true")
    stores = make_stores(db, graph, None)

    unrelated = await stores.write_observation_with_revision(
        "deploy target is production"
    )
    first = await stores.write_observation_with_revision(
        "deploy target is staging", slot_key="deploy.target"
    )
    # Rewrite the slot with content identical to the unrelated active row:
    # the slot update must still supersede the stale slot row.
    rewrite = await stores.write_observation_with_revision(
        "deploy target is production", slot_key="deploy.target"
    )

    assert rewrite["obs_id"] != unrelated["obs_id"]
    assert rewrite["obs_id"] != first["obs_id"]
    assert rewrite["exact_duplicate"] is False
    assert first["obs_id"] in rewrite["superseded_ids"]
    rows = await rows_of_type(db, "observation")
    assert len(rows) == 3  # unrelated + superseded stale slot row + rewrite
    by_id = {row["id"]: row for row in rows}
    assert by_id[unrelated["obs_id"]]["status"] == "active"
    assert by_id[first["obs_id"]]["status"] == "superseded"
    assert by_id[rewrite["obs_id"]]["status"] == "active"


@pytest.mark.asyncio
async def test_exact_dedup_disabled_and_distinct_content_insert_rows(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_EXACT_DEDUP", "false")
    stores = make_stores(db, graph, FakeVector())
    first = await stores.write_observation_with_revision("same content")
    duplicate = await stores.write_observation_with_revision("SAME   CONTENT")
    distinct = await stores.write_observation_with_revision("different content")

    assert duplicate["obs_id"] != first["obs_id"]
    assert distinct["obs_id"] not in {first["obs_id"], duplicate["obs_id"]}
    assert len(await rows_of_type(db, "observation")) == 3


@pytest.mark.asyncio
async def test_superseded_or_expired_exact_duplicate_does_not_block_rewrite(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_EXACT_DEDUP", "true")
    stores = make_stores(db, graph, FakeVector())
    original = await stores.write_observation_with_revision(
        "deploy target is staging", slot_key="deploy.target"
    )
    replacement = await stores.write_observation_with_revision(
        "deploy target is production", slot_key="deploy.target"
    )
    assert replacement["superseded_ids"] == [original["obs_id"]]

    rewritten = await stores.write_observation_with_revision(
        "Deploy target   is staging"
    )
    assert rewritten["obs_id"] != original["obs_id"]
    assert rewritten["exact_duplicate"] is False
    assert (await row(db, rewritten["obs_id"]))["status"] == "active"

    # Expired rows are lifecycle-invisible even if their status remains active.
    assert db._conn is not None
    await db._conn.execute(
        "UPDATE observations SET expires_at = 1 WHERE id = ?",
        (rewritten["obs_id"],),
    )
    await db._conn.commit()
    after_expiry = await stores.write_observation_with_revision(
        "deploy target is staging"
    )
    assert after_expiry["obs_id"] not in {original["obs_id"], rewritten["obs_id"]}
    assert after_expiry["exact_duplicate"] is False


@pytest.mark.asyncio
async def test_semantic_dedup_supersedes_near_duplicate_when_enabled(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_SEMANTIC_DEDUP", "true")
    monkeypatch.setenv("SUPERMEM_EXACT_DEDUP", "true")
    stores = make_stores(db, graph, FakeVector())
    first = await stores.write_observation_with_revision("user likes green tea")

    vector = FakeVector([(first["obs_id"], 0.15)])  # cosine similarity .85 boundary
    semantic_stores = make_stores(db, graph, vector)
    second = await semantic_stores.write_observation_with_revision(
        "the user likes drinking green tea"
    )

    assert second["semantic_duplicate_of"] == first["obs_id"]
    assert second["superseded_ids"] == [first["obs_id"]]
    assert (await row(db, first["obs_id"]))["status"] == "superseded"
    new_row = await row(db, second["obs_id"])
    assert new_row["status"] == "active"
    assert new_row["replaces_obs_id"] == first["obs_id"]
    edges = await db.list_obs_edges(edge_type="supersedes")
    assert (edges[-1]["src_obs"], edges[-1]["dst_obs"]) == (
        first["obs_id"],
        second["obs_id"],
    )


@pytest.mark.asyncio
async def test_semantic_dedup_below_threshold_does_not_supersede(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_SEMANTIC_DEDUP", "true")
    stores = make_stores(db, graph, FakeVector())
    first = await stores.write_observation_with_revision("user likes green tea")
    vector = FakeVector([(first["obs_id"], 0.151)])  # similarity .849

    second = await make_stores(db, graph, vector).write_observation_with_revision(
        "the user likes drinking green tea"
    )

    assert second["semantic_duplicate_of"] is None
    assert second["superseded_ids"] == []
    assert (await row(db, first["obs_id"]))["status"] == "active"


@pytest.mark.asyncio
async def test_semantic_dedup_disabled_keeps_near_duplicate_active(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_SEMANTIC_DEDUP", "false")
    stores = make_stores(db, graph, FakeVector())
    first = await stores.write_observation_with_revision("user likes green tea")
    vector = FakeVector([(first["obs_id"], 0.10)])

    second = await make_stores(db, graph, vector).write_observation_with_revision(
        "the user likes drinking green tea"
    )

    assert second["semantic_duplicate_of"] is None
    assert second["superseded_ids"] == []
    assert (await row(db, first["obs_id"]))["status"] == "active"
    assert (await row(db, second["obs_id"]))["status"] == "active"


class EpisodeFactProvider:
    def __init__(self, fail: bool = False):
        self.calls: list[tuple[str, float]] = []
        self.fail = fail

    async def __call__(
        self, episode_text: str, reference_timestamp: float
    ) -> list[tuple[str, str | None, float | None]]:
        self.calls.append((episode_text, reference_timestamp))
        if self.fail:
            raise RuntimeError("provider unavailable")
        if "first episode" in episode_text:
            return [("user editor is vscode", "user.editor", reference_timestamp)]
        if "second episode" in episode_text:
            return [("user editor is neovim", "user.editor", reference_timestamp)]
        return []


@pytest.mark.asyncio
async def test_fact_extraction_preserves_provenance_and_supersedes_stale_fact(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_FACT_EXTRACTION", "true")
    provider = EpisodeFactProvider()
    stores = make_stores(db, graph, FakeVector(), fact_extractor=provider)

    first_episode = await stores.write_observation_with_revision("first episode")
    first_fact_id = first_episode["fact_ids"][0]
    first_fact = await row(db, first_fact_id)
    assert first_fact["type"] == "fact"
    assert first_fact["slot_key"] == "user.editor"
    assert first_fact["source_id"] == str(first_episode["obs_id"])
    assert first_fact["observed_at"] == pytest.approx(first_fact["created_at"])

    second_episode = await stores.write_observation_with_revision("second episode")
    second_fact_id = second_episode["fact_ids"][0]
    second_fact = await row(db, second_fact_id)
    assert second_fact["source_id"] == str(second_episode["obs_id"])
    assert (await row(db, first_fact_id))["status"] == "superseded"
    supersession_edges = await db.list_obs_edges(edge_type="supersedes")
    assert (supersession_edges[-1]["src_obs"], supersession_edges[-1]["dst_obs"]) == (
        first_fact_id,
        second_fact_id,
    )
    assert await db.fts_search("vscode") == []
    assert await db.fts_search("neovim") == [second_fact_id]
    assert len(provider.calls) == 2


@pytest.mark.asyncio
async def test_fact_extraction_disabled_is_zero_behavior_change(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_FACT_EXTRACTION", "false")
    provider = EpisodeFactProvider()
    stores = make_stores(db, graph, FakeVector(), fact_extractor=provider)

    result = await stores.write_observation_with_revision("first episode")

    assert result["fact_ids"] == []
    assert provider.calls == []
    assert await rows_of_type(db, "fact") == []
    assert len(await rows_of_type(db, "observation")) == 1


@pytest.mark.asyncio
async def test_fact_extraction_failure_preserves_episode_write(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_FACT_EXTRACTION", "true")
    provider = EpisodeFactProvider(fail=True)
    stores = make_stores(db, graph, FakeVector(), fact_extractor=provider)

    result = await stores.write_observation_with_revision("first episode")

    assert result["obs_id"] > 0
    assert result["fact_ids"] == []
    assert (await row(db, result["obs_id"]))["status"] == "active"
    assert await rows_of_type(db, "fact") == []


@pytest.mark.asyncio
async def test_fact_exactly_matching_episode_still_writes_typed_fact_row(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_FACT_EXTRACTION", "true")

    def provider(
        episode_text: str, reference_timestamp: float
    ) -> list[tuple[str, str | None, float | None]]:
        return [(episode_text, None, reference_timestamp)]

    result = await make_stores(
        db, graph, FakeVector(), fact_extractor=provider
    ).write_observation_with_revision("the whole episode is one atomic fact")

    assert len(result["fact_ids"]) == 1
    fact = await row(db, result["fact_ids"][0])
    assert fact["type"] == "fact"
    assert fact["id"] != result["obs_id"]
    assert fact["source_id"] == str(result["obs_id"])


@pytest.mark.asyncio
async def test_structured_provider_extract_method_is_supported(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_FACT_EXTRACTION", "true")

    class MethodProvider:
        async def extract(
            self, episode_text: str, reference_timestamp: float
        ) -> list[tuple[str, str | None, float | None]]:
            return [("user timezone is UTC", "user.timezone", reference_timestamp)]

    result = await make_stores(
        db, graph, FakeVector(), fact_extractor=MethodProvider()
    ).write_observation_with_revision("episode")

    assert len(result["fact_ids"]) == 1


@pytest.mark.asyncio
async def test_sync_provider_and_extracted_fact_objects_are_supported(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_FACT_EXTRACTION", "true")

    def provider(episode_text: str, reference_timestamp: float) -> list[ExtractedFact]:
        return [
            ExtractedFact("user timezone is UTC", "user.timezone", reference_timestamp),
            ExtractedFact("", None, reference_timestamp),
        ]

    result = await make_stores(
        db, graph, FakeVector(), fact_extractor=provider
    ).write_observation_with_revision("episode")

    assert len(result["fact_ids"]) == 1
    fact = await row(db, result["fact_ids"][0])
    assert fact["content"] == "user timezone is UTC"
    assert fact["slot_key"] == "user.timezone"
