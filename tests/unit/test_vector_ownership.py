"""Adversarial regression tests for the vector ownership/namespace redesign.

Each test encodes a bug class found by the round-2 verifier or the Builder B
red-team: namespace collisions between vault entities and SDK observations,
cross-database cache clobbering, disabled-open invalidation, stale-row leaks,
and reconciliation correctness. These tests must keep passing; deleting one
because it is inconvenient is a correctness regression.
"""

import sqlite3
from pathlib import Path

import pytest

from supermem.composition import open_memory_stores
from supermem.indexer.vault import VaultIndexer, is_reserved_entity_name
from supermem.memory import Memory
from supermem.storage.database import DatabaseManager
from supermem.storage.vector_sqlite import SqliteVecManager


def _rows(db_path: Path, sql: str, params=()):
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute(sql, params).fetchall()
    except sqlite3.OperationalError as exc:
        # Post-invalidation the derived tables are dropped and lazily recreated
        # on the next write — a missing table is an empty cache.
        if "no such table" in str(exc):
            return []
        raise
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_remember_end_to_end_writes_obs_kind_vector_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 regression: Memory.remember must produce searchable obs-kind rows."""
    monkeypatch.setenv("SUPERMEM_VECTOR", "true")
    mem = await Memory.open(tmp_path / "brain.db", vector=True)
    try:
        receipt = await mem.remember("I switched to the Sony A7III camera")
        assert receipt["obs_id"] is not None
        hits = await mem.recall("Sony camera equipment", limit=5)
        assert any("Sony" in h["content"] for h in hits), hits
        vdb = tmp_path / "brain.db.vectors.db"
        assert vdb.exists()
        rows = _rows(vdb, "SELECT source_kind, source_uri, obs_id FROM chunks")
        assert rows, "no vector rows written"
        assert all(r[0] == "observation" for r in rows), rows
        assert all(r[1] == f"/supermem/observations/{r[2]}" for r in rows), rows
    finally:
        await mem.close()


@pytest.mark.asyncio
async def test_vault_entity_named_like_obs_uri_cannot_clobber_observations(
    tmp_path: Path,
) -> None:
    """A vault file crafted as ``obs:\\1.md`` must never reach the obs namespace.

    POSIX backslash is an ordinary filename character; as_posix() preserves it,
    so the entity name keeps its backslash and never becomes ``obs:/1``.
    Direct misuse of reserved names is rejected before any writes.
    """
    assert is_reserved_entity_name("/supermem/observations/1")
    assert is_reserved_entity_name("obs://1")
    assert not is_reserved_entity_name("obs:\\1")  # POSIX filename, harmless
    assert not is_reserved_entity_name("ordinary-note")

    db = DatabaseManager(tmp_path / "brain.db")
    await db.init()
    from supermem.storage.graph import SqliteGraphStore

    graph = SqliteGraphStore(db)
    graph.init()
    vec = SqliteVecManager(
        db_path=tmp_path / "brain.db.vectors.db",
        owner_db_path=tmp_path / "brain.db",
        enabled=True,
    )
    vec.init()
    vault = tmp_path / "vault"
    vault.mkdir()
    indexer = VaultIndexer(db, graph, vec, vault_path=vault)

    # Direct API misuse with a reserved name must raise before writes.
    forged = vault / "forged.md"
    forged.write_text("# nothing")
    # simulate: entity name computed from a path that would produce reserved shape
    # — validation fires inside _index_file_core regardless of path spelling.
    import unittest.mock as mock

    with mock.patch.object(
        indexer, "_path_to_entity_name", return_value="/supermem/observations/1"
    ):
        with pytest.raises(Exception):
            await indexer._index_file_core(forged)
    await db.close()


@pytest.mark.asyncio
async def test_owner_mismatch_invalidates_derived_cache(tmp_path: Path) -> None:
    """A vector cache owned by db-A must not silently serve db-B."""
    vdb = tmp_path / "shared.vectors.db"
    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"

    vec_a = SqliteVecManager(db_path=vdb, owner_db_path=db_a, enabled=True)
    vec_a.init()
    await vec_a.upsert_chunks(["alpha memory"], obs_id=1, source_kind="observation")
    assert _rows(vdb, "SELECT COUNT(*) FROM chunks")[0][0] == 1

    # Opening the same cache owned by a different db invalidates + restamps.
    vec_b = SqliteVecManager(db_path=vdb, owner_db_path=db_b, enabled=True)
    vec_b.init()
    assert _rows(vdb, "SELECT COUNT(*) FROM chunks") in ([], [(0,)])
    owner = _rows(vdb, "SELECT value FROM vec_meta WHERE key='owner_db'")
    assert owner and owner[0][0] == str(db_b.expanduser().resolve())


@pytest.mark.asyncio
async def test_disabled_open_does_not_invalidate_cache(tmp_path: Path) -> None:
    """Opening with vector disabled must never destroy the derived cache."""
    vdb = tmp_path / "brain.db.vectors.db"
    vec = SqliteVecManager(
        db_path=vdb, owner_db_path=tmp_path / "brain.db", enabled=True
    )
    vec.init()
    await vec.upsert_chunks(["keep me"], obs_id=1, source_kind="observation")
    before = _rows(vdb, "SELECT COUNT(*) FROM chunks")[0][0]
    assert before == 1

    # Disabled construction must be a pure no-op for state.
    disabled = SqliteVecManager(
        db_path=vdb, owner_db_path=tmp_path / "other.db", enabled=False
    )
    disabled.init()
    assert _rows(vdb, "SELECT COUNT(*) FROM chunks")[0][0] == before


@pytest.mark.asyncio
async def test_obs_reconciliation_excludes_entity_content(tmp_path: Path) -> None:
    """entity_content rows are vault-owned; obs reconciliation must skip them."""
    db = DatabaseManager(tmp_path / "brain.db")
    await db.init()
    # ordinary observation — reconcilable
    oid = await db.write_observation(
        "ordinary memory", obs_type="fact", observed_at=1.0
    )
    # entity_content row — must be excluded from obs reconciliation
    eid = await db.write_observation(
        "full file body", obs_type="entity_content", observed_at=1.0
    )
    ids = await db.list_vectorizable_observation_ids()
    assert oid in ids
    assert eid not in ids
    rows = await db.get_vectorizable_observations([oid, eid])
    assert [r["id"] for r in rows] == [oid]
    await db.close()


@pytest.mark.asyncio
async def test_kind_scoped_obs_replacement_preserves_source_rows(
    tmp_path: Path,
) -> None:
    """Re-writing obs 5 must not delete vault rows that share obs_id 5."""
    vec = SqliteVecManager(
        db_path=tmp_path / "v.db", owner_db_path=tmp_path / "b.db", enabled=True
    )
    vec.init()
    # vault-owned source row carrying obs_id 5 (vault passes the entity obs id)
    await vec.upsert_chunks(
        ["vault file chunk"],
        obs_id=5,
        source_uri="notes/entity.md",
        source_kind="source",
    )
    # obs-kind row for the same numeric obs id
    await vec.upsert_chunks(["obs memory"], obs_id=5, source_kind="observation")
    rows = _rows(
        tmp_path / "v.db", "SELECT source_kind, COUNT(*) FROM chunks GROUP BY 1"
    )
    counts = dict(rows)
    assert counts.get("source") == 1 and counts.get("observation") == 1

    # replacing the obs row must leave the source row intact
    await vec.upsert_chunks(["obs memory revised"], obs_id=5, source_kind="observation")
    rows = _rows(
        tmp_path / "v.db", "SELECT source_kind, text FROM chunks ORDER BY source_kind"
    )
    kinds = {r[0]: r[1] for r in rows}
    assert kinds["source"] == "vault file chunk"
    assert kinds["observation"] == "obs memory revised"

    # delete_obs (retraction path) is intentionally unscoped — removes both
    await vec.delete_obs(5)
    assert _rows(tmp_path / "v.db", "SELECT COUNT(*) FROM chunks")[0][0] == 0


@pytest.mark.asyncio
async def test_empty_vault_file_deletes_stale_vectors(tmp_path: Path) -> None:
    """Editing a note down to zero chunks must remove its prior vectors."""
    db = DatabaseManager(tmp_path / "brain.db")
    await db.init()
    from supermem.storage.graph import SqliteGraphStore

    graph = SqliteGraphStore(db)
    graph.init()
    vec = SqliteVecManager(
        db_path=tmp_path / "brain.db.vectors.db",
        owner_db_path=tmp_path / "brain.db",
        enabled=True,
    )
    vec.init()
    vault = tmp_path / "vault"
    vault.mkdir()
    note = vault / "note.md"
    note.write_text("# Heading\n\nsubstantial content for chunking " * 10)
    indexer = VaultIndexer(db, graph, vec, vault_path=vault)
    await indexer.index_file(note)
    vdb = tmp_path / "brain.db.vectors.db"
    initial = _rows(vdb, "SELECT COUNT(*) FROM chunks")
    assert initial and initial[0][0] > 0

    # empty the file (whitespace-only / private-only content yields no chunks)
    note.write_text("")
    import os, time

    os.utime(note, (time.time() + 2, time.time() + 2))
    await indexer.index_file(note)
    final = _rows(vdb, "SELECT COUNT(*) FROM chunks")
    assert final in ([], [(0,)]), final
    await db.close()
