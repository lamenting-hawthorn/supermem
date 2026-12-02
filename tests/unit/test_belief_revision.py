"""Atomic belief revision, revision history, CAS, and conflict surfacing tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

import mcp_server.server as srv
from supermem.composition import MemoryStores
from supermem.errors import ConflictError
from supermem.retrieval.hybrid import HybridRetriever
from supermem.storage.database import DatabaseManager
from supermem.storage.graph import SqliteGraphStore


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> DatabaseManager:
    database = DatabaseManager(tmp_path / "belief.db")
    await database.init()
    yield database
    await database.close()


@pytest_asyncio.fixture
async def graph(db: DatabaseManager) -> SqliteGraphStore:
    manager = SqliteGraphStore(db)
    manager.init()
    return manager


async def row(db: DatabaseManager, obs_id: int) -> dict[str, Any]:
    assert db._conn is not None
    async with db._conn.execute(
        "SELECT * FROM observations WHERE id = ?", (obs_id,)
    ) as cur:
        result = await cur.fetchone()
    assert result is not None
    return dict(result)


async def audit_reasons(db: DatabaseManager, obs_id: int) -> list[str]:
    assert db._conn is not None
    async with db._conn.execute(
        "SELECT reason FROM retraction_audit WHERE obs_id = ?", (obs_id,)
    ) as cur:
        return [str(r[0]) for r in await cur.fetchall()]


@pytest.mark.asyncio
async def test_slot_key_atomic_supersession(db: DatabaseManager) -> None:
    old_id, old_superseded = await db.write_belief_update(
        "user editor is vscode", slot_key="user.editor"
    )
    assert old_superseded == []
    new_id, superseded = await db.write_belief_update(
        "user editor is neovim", slot_key="user.editor"
    )

    assert superseded == [old_id]
    old = await row(db, old_id)
    new = await row(db, new_id)
    assert old["status"] == "superseded"
    assert old["valid_until"] is not None
    assert old["superseded_by"] == new_id
    assert new["slot_key"] == "user.editor"
    assert await db.fts_search("vscode") == []
    assert await db.fts_search("neovim") == [new_id]
    reasons = await audit_reasons(db, old_id)
    assert reasons == [f"superseded_by:{new_id}:slot:user.editor"]


@pytest.mark.asyncio
async def test_replaces_obs_id_supersession_and_multi_hop_history(
    db: DatabaseManager,
) -> None:
    v1, _ = await db.write_belief_update("deployment region is us-east")
    v2, superseded2 = await db.write_belief_update(
        "deployment region is us-west", replaces_obs_id=v1
    )
    v3, superseded3 = await db.write_belief_update(
        "deployment region is eu-central", replaces_obs_id=v2
    )
    assert superseded2 == [v1]
    assert superseded3 == [v2]

    history = await db.get_revision_history(v2)
    assert [item["id"] for item in history] == [v1, v2, v3]
    assert history[0]["superseded_by"] == v2
    assert history[1]["superseded_by"] == v3
    assert history[2]["status"] == "active"
    assert history[1]["replaces_obs_id"] == v1
    assert history[2]["replaces_obs_id"] == v2
    assert {item["content"] for item in history} == {
        "deployment region is us-east",
        "deployment region is us-west",
        "deployment region is eu-central",
    }


@pytest.mark.asyncio
async def test_optimistic_cas_success_and_stale_conflict_without_mutation(
    db: DatabaseManager,
) -> None:
    v1, _ = await db.write_belief_update(
        "favorite color is blue", slot_key="user.color"
    )
    v2, superseded = await db.write_belief_update(
        "favorite color is green", slot_key="user.color", expected_obs_id=v1
    )
    assert superseded == [v1]

    before_count = len(await db.get_recent_observations_by_age(days=1, limit=100))
    with pytest.raises(ConflictError):
        await db.write_belief_update(
            "favorite color is red", slot_key="user.color", expected_obs_id=v1
        )
    after_count = len(await db.get_recent_observations_by_age(days=1, limit=100))
    assert after_count == before_count
    assert (await row(db, v2))["status"] == "active"
    assert await db.fts_search("red") == []


@pytest.mark.asyncio
async def test_expected_obs_id_replacement_target_success(db: DatabaseManager) -> None:
    v1, _ = await db.write_belief_update("api endpoint is v1")
    v2, superseded = await db.write_belief_update(
        "api endpoint is v2", replaces_obs_id=v1, expected_obs_id=v1
    )
    assert superseded == [v1]
    assert (await row(db, v2))["status"] == "active"


class FakeVector:
    def __init__(self, hits: list[tuple[int, float]], fail_delete: bool = False):
        self.available = True
        self.hits = hits
        self.fail_delete = fail_delete
        self.upserts: list[tuple[list[str], int | None]] = []
        self.deleted: list[int] = []

    async def search(self, query: str, limit: int = 10) -> list[tuple[int, float]]:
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
        if self.fail_delete:
            raise RuntimeError("vector backend down")
        self.deleted.append(obs_id)


def stores_for(
    db: DatabaseManager, graph: SqliteGraphStore, vector: FakeVector | None
) -> MemoryStores:
    return MemoryStores(
        db=db,
        graph=graph,
        vector=vector,  # type: ignore[arg-type]
        retriever=HybridRetriever(db=db, graph=graph, vector=None),
    )


@pytest.mark.asyncio
async def test_revision_write_surfaces_conflicts_and_syncs_vectors(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    unrelated = await db.write_observation("user prefers dark themes in editors")
    same_slot, _ = await db.write_belief_update(
        "user editor is vscode", slot_key="user.editor"
    )
    vector = FakeVector([(unrelated, 0.15), (same_slot, 0.01)])
    result = await stores_for(db, graph, vector).write_observation_with_revision(
        "user editor is neovim", slot_key="user.editor"
    )

    assert result["superseded_ids"] == [same_slot]
    assert result["conflict_candidates"] == [
        {
            "id": unrelated,
            "content": "user prefers dark themes in editors",
            "similarity": 0.85,
            "slot_key": None,
        }
    ]
    assert vector.upserts == [(["user editor is neovim"], result["obs_id"])]
    assert vector.deleted == [same_slot]


@pytest.mark.asyncio
async def test_duplicate_vector_chunk_hits_produce_one_conflict_candidate(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    existing = await db.write_observation("user prefers keyboard-driven editing")
    vector = FakeVector([(existing, 0.1), (existing, 0.15)])
    result = await stores_for(db, graph, vector).write_observation_with_revision(
        "user prefers mouse-driven editing"
    )
    assert result["conflict_candidates"] == [
        {
            "id": existing,
            "content": "user prefers keyboard-driven editing",
            "similarity": 0.9,
            "slot_key": None,
        }
    ]


@pytest.mark.asyncio
async def test_expected_obs_id_requires_revision_target(db: DatabaseManager) -> None:
    with pytest.raises(ValueError, match="requires slot_key or replaces_obs_id"):
        await db.write_belief_update("targetless guarded write", expected_obs_id=1)


@pytest.mark.asyncio
async def test_superseded_valid_until_uses_revision_temporal_timestamp(
    db: DatabaseManager,
) -> None:
    observed_ts = 1_700_000_100.0
    valid_from_ts = 1_700_000_200.0

    observed_old, _ = await db.write_belief_update(
        "observed old value", slot_key="revision.observed"
    )
    await db.write_belief_update(
        "observed new value",
        slot_key="revision.observed",
        observed_at=observed_ts,
    )
    assert (await row(db, observed_old))["valid_until"] == observed_ts

    valid_old, _ = await db.write_belief_update(
        "valid old value", slot_key="revision.valid"
    )
    await db.write_belief_update(
        "valid new value",
        slot_key="revision.valid",
        observed_at=observed_ts,
        valid_from=valid_from_ts,
    )
    assert (await row(db, valid_old))["valid_until"] == valid_from_ts


@pytest.mark.asyncio
async def test_vector_delete_failure_does_not_undo_sqlite_supersession(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    old, _ = await db.write_belief_update("deploy target is staging", slot_key="deploy")
    vector = FakeVector([], fail_delete=True)
    result = await stores_for(db, graph, vector).write_observation_with_revision(
        "deploy target is production", slot_key="deploy"
    )
    assert result["superseded_ids"] == [old]
    assert (await row(db, old))["status"] == "superseded"
    assert (await row(db, result["obs_id"]))["status"] == "active"


@pytest.mark.asyncio
async def test_h5_slot_revision_eliminates_stale_fact_recall(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    slots = [f"fact{i}" for i in range(20)]
    revised_ids: dict[str, int] = {}
    stale_ids: dict[str, int] = {}
    for slot in slots:
        old, _ = await db.write_belief_update(
            f"{slot} value is stale-token-{slot}", slot_key=slot
        )
        new, superseded = await db.write_belief_update(
            f"{slot} value is current-token-{slot}", slot_key=slot
        )
        assert superseded == [old]
        stale_ids[slot] = old
        revised_ids[slot] = new
    for i in range(100):
        await db.write_observation(f"distractor memory {i} ordinary project notes")

    retriever = HybridRetriever(db=db, graph=graph, vector=None)
    new_r1 = 0
    stale_seen = 0
    for slot in slots:
        result = await retriever.search(
            f"{slot} value", tier_limit=1, limit=1, search_mode="fts_only"
        )
        if result.obs_ids and result.obs_ids[0] == revised_ids[slot]:
            new_r1 += 1
        if stale_ids[slot] in result.obs_ids:
            stale_seen += 1
    assert new_r1 == 20
    assert stale_seen == 0

    # Append-only contrast: inactive lifecycle status is what removes stale facts.
    append_db = DatabaseManager(db._path.parent / "append_only.db")
    await append_db.init()
    try:
        append_stale = []
        append_new = []
        for slot in slots:
            append_stale.append(
                await append_db.write_observation(f"{slot} value is stale-token-{slot}")
            )
            append_new.append(
                await append_db.write_observation(
                    f"{slot} value is current-token-{slot}"
                )
            )
        for i in range(100):
            await append_db.write_observation(f"distractor memory {i} ordinary notes")
        append_graph = SqliteGraphStore(append_db)
        append_graph.init()
        append_retriever = HybridRetriever(
            db=append_db, graph=append_graph, vector=None
        )
        stale_surfaces = 0
        for index, slot in enumerate(slots):
            result = await append_retriever.search(
                f"{slot} value stale-token-{slot}",
                tier_limit=1,
                limit=5,
                search_mode="fts_only",
            )
            if append_stale[index] in result.obs_ids:
                stale_surfaces += 1
        assert stale_surfaces == 20
    finally:
        await append_db.close()


@pytest.mark.asyncio
async def test_mcp_remember_history_auth_and_conflict(
    db: DatabaseManager, graph: SqliteGraphStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores = stores_for(db, graph, None)
    old_stores, old_db = srv._ctx.stores, srv._ctx.db
    srv._ctx.stores = stores
    srv._ctx.db = db
    try:
        denied = await srv.supermem_remember.fn("secret fact", ctx=object())
        assert "auth_error" in denied["error"]

        first = await srv.supermem_remember.fn(
            "user editor is vscode",
            slot_key="user.editor",
            ctx=srv._TRUSTED_LOCAL_STDIO,
        )
        assert first["conflict"] is False
        second = await srv.supermem_remember.fn(
            "user editor is neovim",
            slot_key="user.editor",
            expected_obs_id=first["obs_id"],
            ctx=srv._TRUSTED_LOCAL_STDIO,
        )
        assert second["superseded_ids"] == [first["obs_id"]]

        stale = await srv.supermem_remember.fn(
            "user editor is emacs",
            slot_key="user.editor",
            expected_obs_id=first["obs_id"],
            ctx=srv._TRUSTED_LOCAL_STDIO,
        )
        assert stale["conflict"] is True

        history = await srv.supermem_history.fn(
            second["obs_id"], ctx=srv._TRUSTED_LOCAL_STDIO
        )
        assert history["obs_id"] == second["obs_id"]
        assert [item["id"] for item in history["history"]] == [
            first["obs_id"],
            second["obs_id"],
        ]
    finally:
        srv._ctx.stores = old_stores
        srv._ctx.db = old_db


@pytest.mark.asyncio
async def test_concurrent_slot_writes_serialize_to_one_active_head(
    db: DatabaseManager,
) -> None:
    import asyncio

    async def write(index: int) -> tuple[int, list[int]]:
        return await db.write_belief_update(
            f"concurrent value {index}", slot_key="concurrent.slot"
        )

    results = await asyncio.gather(*(write(i) for i in range(12)))
    assert len({new_id for new_id, _ in results}) == 12
    assert db._conn is not None
    async with db._conn.execute(
        "SELECT COUNT(*) FROM observations WHERE slot_key = ? AND status = 'active'",
        ("concurrent.slot",),
    ) as cur:
        active_count = (await cur.fetchone())[0]
    assert active_count == 1


@pytest.mark.asyncio
async def test_revision_schema_migrates_existing_database(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            created_at REAL NOT NULL,
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            tier_used INTEGER,
            latency_ms REAL,
            tool_name TEXT,
            type TEXT NOT NULL DEFAULT 'observation'
        )""")
    conn.commit()
    conn.close()

    migrated = DatabaseManager(path)
    await migrated.init()
    try:
        assert migrated._conn is not None
        async with migrated._conn.execute("PRAGMA table_info(observations)") as cur:
            columns = {row[1] for row in await cur.fetchall()}
        assert {"slot_key", "replaces_obs_id", "superseded_by"}.issubset(columns)
        async with migrated._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' "
            "AND name='idx_observations_slot_key'"
        ) as cur:
            assert await cur.fetchone() is not None
    finally:
        await migrated.close()


@pytest.mark.asyncio
async def test_revision_write_never_persists_private_content_to_vectors(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    vector = FakeVector([])
    result = await stores_for(db, graph, vector).write_observation_with_revision(
        "public belief <private>private-canary", slot_key="privacy.slot"
    )
    assert vector.upserts == [(["public belief"], result["obs_id"])]
    rows = await db.get_observations([result["obs_id"]])
    assert rows[0]["content"] == "public belief"
