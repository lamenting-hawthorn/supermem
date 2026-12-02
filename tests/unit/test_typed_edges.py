"""Typed entity/observation edge schema, writing, and expansion tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import pytest_asyncio

from supermem.composition import MemoryStores
from supermem.retrieval.graph import GraphRetriever
from supermem.retrieval.hybrid import HybridRetriever
from supermem.storage.database import DatabaseManager
from supermem.storage.graph import SqliteGraphStore


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> DatabaseManager:
    database = DatabaseManager(tmp_path / "typed_edges.db")
    await database.init()
    yield database
    await database.close()


@pytest_asyncio.fixture
async def graph(db: DatabaseManager) -> SqliteGraphStore:
    store = SqliteGraphStore(db)
    store.init()
    return store


def make_stores(
    db: DatabaseManager, graph: SqliteGraphStore, vector: object | None
) -> MemoryStores:
    return MemoryStores(
        db=db,
        graph=graph,
        vector=vector,  # type: ignore[arg-type]
        retriever=HybridRetriever(db=db, graph=graph, vector=None),
    )


class FakeVector:
    def __init__(self, hits: list[tuple[int, float]]):
        self.available = True
        self.hits = hits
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


@pytest.mark.asyncio
async def test_legacy_entity_edges_migration_preserves_wikilink_rows(
    tmp_path: Path,
) -> None:
    path = tmp_path / "legacy_edges.db"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE entity_edges (
                src TEXT NOT NULL,
                dst TEXT NOT NULL,
                anchor TEXT,
                PRIMARY KEY (src, dst)
            )""")
        conn.execute(
            "INSERT INTO entity_edges (src, dst, anchor) VALUES ('alice', 'bob', 'bob')"
        )
        conn.commit()

    database = DatabaseManager(path)
    await database.init()
    assert database._conn is not None
    async with database._conn.execute(
        "SELECT src, dst, anchor, edge_type FROM entity_edges"
    ) as cur:
        rows = await cur.fetchall()
    assert [(row[0], row[1], row[2], row[3]) for row in rows] == [
        ("alice", "bob", "bob", "wikilink")
    ]
    async with database._conn.execute("PRAGMA table_info(entity_edges)") as cur:
        pk = [
            row[1]
            for row in sorted(
                (row for row in await cur.fetchall() if row[5]),
                key=lambda item: item[5],
            )
        ]
    assert pk == ["src", "dst", "edge_type"]
    await database.close()

    # A second initialization is a no-op and preserves the migrated row.
    reopened = DatabaseManager(path)
    await reopened.init()
    try:
        assert await reopened.expand_entity_names(["alice"], hops=1) == ["bob"]
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_entity_expansion_defaults_all_types_and_filters_by_type(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("alice", "bob", anchor="bob", edge_type="wikilink")
    await graph.add_edge("alice", "carol", anchor="carol", edge_type="related")

    assert set(await graph.expand(["alice"], hops=1)) == {"bob", "carol"}
    assert await graph.expand(["alice"], hops=1, edge_types=["wikilink"]) == ["bob"]
    assert await graph.expand(["alice"], hops=1, edge_type="related") == ["carol"]
    assert await db.expand_entity_names(["alice"], hops=1, edge_types=[]) == []


@pytest.mark.asyncio
async def test_replace_entity_edges_is_type_scoped(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    await graph.add_edge("alice", "semantic", edge_type="related")
    await graph.incremental_update("alice", ["wikilinked"])

    assert set(await graph.expand(["alice"], hops=1)) == {"semantic", "wikilinked"}
    assert await graph.expand(["alice"], hops=1, edge_type="related") == ["semantic"]


@pytest.mark.asyncio
async def test_auto_related_writes_top_three_only_above_threshold(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_AUTO_RELATED_EDGES", "true")
    existing = [
        await db.write_observation(f"semantic neighbor {index}") for index in range(5)
    ]
    hits = [
        (existing[0], 0.10),  # similarity .90 — accepted
        (existing[1], 0.45),  # similarity .55 — accepted
        (existing[2], 0.55),  # similarity .45 — accepted
        (existing[3], 0.20),  # fourth acceptable hit — outside top 3
        (existing[4], 0.56),  # similarity .44 — below threshold
    ]
    vector = FakeVector(hits)

    result = await make_stores(db, graph, vector).write_observation_with_revision(
        "newly written semantic episode"
    )

    edges = await db.list_obs_edges(result["obs_id"], edge_type="related")
    assert [edge["dst_obs"] for edge in edges] == existing[:3]
    assert all(edge["src_obs"] == result["obs_id"] for edge in edges)
    assert [edge["similarity"] for edge in edges] == pytest.approx([0.9, 0.55, 0.45])
    assert vector.searches == 1


@pytest.mark.asyncio
async def test_auto_related_does_not_backfill_past_first_three_vector_hits(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_AUTO_RELATED_EDGES", "true")
    existing = [await db.write_observation(f"candidate {index}") for index in range(4)]
    vector = FakeVector(
        [
            (existing[0], 0.20),  # rank 1 accepted
            (existing[1], 0.60),  # rank 2 below threshold
            (existing[2], 0.60),  # rank 3 below threshold; no backfill
            (existing[3], 0.10),  # rank 4 is outside the top-3 scan window
        ]
    )

    result = await make_stores(db, graph, vector).write_observation_with_revision(
        "new semantic episode"
    )

    edges = await db.list_obs_edges(result["obs_id"], edge_type="related")
    assert [edge["dst_obs"] for edge in edges] == [existing[0]]


@pytest.mark.asyncio
async def test_auto_related_disabled_does_no_edge_work(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SUPERMEM_AUTO_RELATED_EDGES", "false")
    existing = await db.write_observation("existing close semantic memory")
    vector = FakeVector([(existing, 0.0)])

    result = await make_stores(db, graph, vector).write_observation_with_revision(
        "new close semantic memory"
    )

    assert vector.searches == 1  # the pre-existing conflict scan only
    assert await db.list_obs_edges(result["obs_id"], edge_type="related") == []


@pytest.mark.asyncio
async def test_supersession_writes_typed_old_to_new_edge(
    db: DatabaseManager,
) -> None:
    old_id, _ = await db.write_belief_update(
        "user editor is vscode", slot_key="user.editor"
    )
    new_id, superseded = await db.write_belief_update(
        "user editor is neovim", slot_key="user.editor"
    )

    assert superseded == [old_id]
    edges = await db.list_obs_edges(edge_type="supersedes")
    assert [
        (edge["src_obs"], edge["dst_obs"], edge["edge_type"]) for edge in edges
    ] == [(old_id, new_id, "supersedes")]


@pytest.mark.asyncio
async def test_observation_related_edges_expand_bidirectionally_and_filter(
    db: DatabaseManager,
) -> None:
    first = await db.write_observation("first related node")
    second = await db.write_observation("second related node")
    third = await db.write_observation("third related node")
    await db.write_obs_edge(first, second, "related", 0.7)
    await db.write_obs_edge(second, third, "related", 0.6)

    assert await db.expand_obs_ids([first], hops=1, edge_type="related") == [second]
    assert set(await db.expand_obs_ids([first], hops=2, edge_types=["related"])) == {
        second,
        third,
    }
    assert await db.expand_obs_ids([third], hops=1, edge_type="related") == [second]
    assert await db.expand_obs_ids([first], hops=2, edge_type="supersedes") == []


@pytest.mark.asyncio
async def test_graph_retriever_uses_obs_edges_without_entity_mentions(
    db: DatabaseManager, graph: SqliteGraphStore
) -> None:
    seed = await db.write_observation("a conversational seed with no vault entity")
    neighbor = await db.write_observation("a semantic neighbor with no vault entity")
    await db.write_obs_edge(seed, neighbor, "related", 0.8)

    result = await GraphRetriever(db, graph).expand_from([seed], hops=1)

    assert result.obs_ids == [neighbor]
    assert result.metadata["obs_edge_ids"] == [neighbor]
    filtered = await GraphRetriever(db, graph).expand_from(
        [seed], hops=1, edge_type="supersedes"
    )
    assert filtered.obs_ids == []
