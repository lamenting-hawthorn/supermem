"""Unit tests for SqliteGraphStore — entity edges and recursive expansion."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import pytest_asyncio

from supermem.errors import StorageError
from supermem.storage.database import DatabaseManager
from supermem.storage.graph import SqliteGraphStore


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> DatabaseManager:
    database = DatabaseManager(tmp_path / "graph_test.db")
    await database.init()
    yield database
    await database.close()


@pytest_asyncio.fixture
async def graph(db: DatabaseManager) -> SqliteGraphStore:
    store = SqliteGraphStore(db)
    store.init()
    return store


@pytest.mark.asyncio
async def test_available_after_init(graph: SqliteGraphStore) -> None:
    assert graph.available is True


@pytest.mark.asyncio
async def test_edge_upsert_is_idempotent(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("alice", "bob", anchor="first")
    await graph.add_edge("alice", "bob", anchor="second")

    assert await graph.expand(["alice"], hops=1) == ["bob"]


@pytest.mark.asyncio
async def test_incremental_update_replaces_outgoing_edges(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("alice", "bob", anchor="bob")

    await graph.incremental_update("alice", ["carol", "dana"])

    assert set(await graph.expand(["alice"], hops=1)) == {"carol", "dana"}


@pytest.mark.asyncio
async def test_incremental_update_with_empty_targets_still_removes_edges(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("alice", "bob", anchor="bob")

    await graph.incremental_update("alice", [])

    assert await graph.expand(["alice"], hops=1) == []


@pytest.mark.asyncio
async def test_incremental_update_accepts_duplicate_targets(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.incremental_update("alice", ["bob", "bob"])

    assert await graph.expand(["alice"], hops=1) == ["bob"]


@pytest.mark.asyncio
async def test_replace_entity_edges_rolls_back_delete_on_insert_failure(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("alice", "bob", anchor="bob")

    with pytest.raises(StorageError):
        await db.replace_entity_edges(
            "alice", [("carol", "carol"), (None, "invalid")]  # type: ignore[list-item]
        )

    assert await graph.get_neighbors("alice") == ["bob"]


@pytest.mark.asyncio
async def test_remove_entity_clears_incoming_and_outgoing_edges(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("bob", "alice", anchor="alice")
    await graph.add_edge("alice", "carol", anchor="carol")

    await graph.remove_entity("alice")

    assert await graph.expand(["bob"], hops=1) == []
    assert await graph.expand(["alice"], hops=1) == []


@pytest.mark.asyncio
async def test_expand_one_hop_vs_two_hops(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("alice", "bob", anchor="bob")
    await graph.add_edge("bob", "carol", anchor="carol")

    assert await graph.expand(["alice"], hops=1) == ["bob"]
    assert set(await graph.expand(["alice"], hops=2)) == {"bob", "carol"}


@pytest.mark.asyncio
async def test_expand_excludes_seeds_even_through_cycles(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("alice", "bob", anchor="bob")
    await graph.add_edge("bob", "alice", anchor="alice")

    assert await graph.expand(["alice"], hops=2) == ["bob"]


@pytest.mark.asyncio
async def test_dangling_edges_still_traverse(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await db.upsert_entity("alice", "/vault/alice.md")
    await db.upsert_entity("carol", "/vault/carol.md")
    await graph.add_edge("alice", "ghost", anchor="ghost")
    await graph.add_edge("ghost", "carol", anchor="carol")

    assert set(await graph.expand(["alice"], hops=2)) == {"ghost", "carol"}


@pytest.mark.asyncio
async def test_expand_empty_seeds_returns_empty(graph: SqliteGraphStore) -> None:
    assert await graph.expand([], hops=2) == []


@pytest.mark.asyncio
async def test_expand_unknown_entity_returns_empty(graph: SqliteGraphStore) -> None:
    assert await graph.expand(["nonexistent_entity_xyz"], hops=2) == []


@pytest.mark.asyncio
async def test_expand_rejects_nonpositive_hops(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("alice", "bob", anchor="bob")

    assert await graph.expand(["alice"], hops=0) == []


@pytest.mark.asyncio
async def test_get_neighbors_returns_direct_edges(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("alice", "bob", anchor="bob")
    await graph.add_edge("bob", "carol", anchor="carol")

    assert await graph.get_neighbors("alice") == ["bob"]


@pytest.mark.asyncio
async def test_delete_entity_cascade_removes_edges_and_metadata(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await db.upsert_entity("alice", "/vault/alice.md")
    await graph.add_edge("alice", "bob", anchor="bob")
    await graph.add_edge("carol", "alice", anchor="alice")
    await graph.add_edge("carol", "dana", anchor="dana")

    assert await db.delete_entity_cascade("alice") is True

    assert await db.get_entity_last_indexed("alice") is None
    assert await graph.expand(["alice"], hops=1) == []
    assert await graph.expand(["carol"], hops=1) == ["dana"]
    assert await db.delete_entity_cascade("alice") is False


@pytest.mark.asyncio
async def test_expand_chunks_large_seed_sets(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    seeds = [f"seed{i}" for i in range(1200)]
    await graph.add_edge("seed0", "target-a", anchor="target-a")
    await graph.add_edge("seed0", "seed600", anchor="seed600")
    await graph.add_edge("seed1199", "target-z", anchor="target-z")

    expanded = await db.expand_entity_names(seeds, hops=1)

    assert set(expanded) == {"target-a", "target-z"}


@pytest.mark.asyncio
async def test_entity_edges_schema_upgrade_forces_one_reindex(tmp_path: Path) -> None:
    legacy_path = tmp_path / "legacy.db"
    with sqlite3.connect(legacy_path) as conn:
        conn.execute("""CREATE TABLE entity_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                file_path TEXT NOT NULL,
                last_indexed REAL NOT NULL,
                wikilink_count INTEGER NOT NULL DEFAULT 0
            )""")
        conn.execute(
            "INSERT INTO entity_metadata (name, file_path, last_indexed) "
            "VALUES ('alice', '/vault/alice.md', 123.0)"
        )

    database = DatabaseManager(legacy_path)
    await database.init()
    assert await database.get_entity_last_indexed("alice") == -1.0
    await database.upsert_entity("alice", "/vault/alice.md")
    await database.close()

    reopened = DatabaseManager(legacy_path)
    await reopened.init()
    try:
        assert await reopened.get_entity_last_indexed("alice") != -1.0
    finally:
        await reopened.close()
