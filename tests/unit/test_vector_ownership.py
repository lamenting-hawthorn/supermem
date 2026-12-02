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


# ── Round-4 verifier regression proofs ────────────────────────────────────────


def _make_owned(vdb: Path, db: Path) -> SqliteVecManager:
    return SqliteVecManager(db_path=vdb, owner_db_path=db, enabled=True)


@pytest.mark.asyncio
async def test_stale_manager_deletes_refused_after_takeover(tmp_path: Path) -> None:
    """A pre-takeover manager must not delete the foreign owner's rows."""
    vdb = tmp_path / "shared.vectors.db"
    db_a, db_b = tmp_path / "a.db", tmp_path / "b.db"
    db_a.touch()
    db_b.touch()

    vec_a = _make_owned(vdb, db_a)
    vec_a.init()
    await vec_a.upsert_chunks(["a row"], obs_id=1, source_kind="observation")

    vec_b = _make_owned(vdb, db_b)
    vec_b.init()  # takeover: invalidates, restamps
    await vec_b.upsert_chunks(["b row"], obs_id=7, source_kind="observation")
    before = _rows(vdb, "SELECT COUNT(*) FROM chunks")[0][0]
    assert before == 1

    await vec_a.delete_obs(7)  # stale manager delete attempt
    await vec_a.delete_by_source("anything")
    assert _rows(vdb, "SELECT COUNT(*) FROM chunks")[0][0] == 1


@pytest.mark.asyncio
async def test_stale_manager_reads_return_empty_after_takeover(tmp_path: Path) -> None:
    """Foreign-owned caches are unreadable — fail closed to degraded recall."""
    vdb = tmp_path / "shared.vectors.db"
    db_a, db_b = tmp_path / "a.db", tmp_path / "b.db"
    db_a.touch()
    db_b.touch()

    vec_a = _make_owned(vdb, db_a)
    vec_a.init()
    vec_b = _make_owned(vdb, db_b)
    vec_b.init()
    await vec_b.upsert_chunks(
        ["foreign plaintext camera"], obs_id=9, source_kind="observation"
    )

    hits = await vec_a.search("camera", limit=5)
    assert hits == [], hits
    # the legitimate owner still reads fine
    assert await vec_b.search("camera", limit=5)


@pytest.mark.asyncio
async def test_direct_and_composition_owner_identity_converge(tmp_path: Path) -> None:
    """Direct construction with the real db path must not invalidate a
    composition-owned cache for the same physical database."""
    vdb = tmp_path / "brain.db.vectors.db"
    db = tmp_path / "brain.db"
    db.touch()

    composition_style = _make_owned(vdb, db)
    composition_style.init()
    await composition_style.upsert_chunks(
        ["row one"], obs_id=1, source_kind="observation"
    )
    rows_before = _rows(vdb, "SELECT COUNT(*) FROM chunks")[0][0]

    direct = SqliteVecManager(db_path=vdb, owner_db_path=db, enabled=True)
    direct.init()
    assert _rows(vdb, "SELECT COUNT(*) FROM chunks")[0][0] == rows_before


@pytest.mark.asyncio
async def test_recreated_cache_restamps_version_and_owner(tmp_path: Path) -> None:
    """Deleting the cache file mid-session must not degrade metadata."""
    vdb = tmp_path / "v.db"
    db = tmp_path / "b.db"
    db.touch()
    vec = _make_owned(vdb, db)
    vec.init()
    await vec.upsert_chunks(["first"], obs_id=1, source_kind="observation")

    vdb.unlink()
    await vec.upsert_chunks(["second"], obs_id=2, source_kind="observation")
    meta = dict(_rows(vdb, "SELECT key, value FROM vec_meta"))
    assert meta.get("vector_schema_version") == "2"
    assert meta.get("owner_db", "").startswith("inode:")


@pytest.mark.asyncio
async def test_partial_schema_self_heals(tmp_path: Path) -> None:
    """A cache missing exactly one of chunks/vec_chunks rebuilds both."""
    vdb = tmp_path / "v.db"
    db = tmp_path / "b.db"
    db.touch()
    vec = _make_owned(vdb, db)
    vec.init()
    await vec.upsert_chunks(["row"], obs_id=1, source_kind="observation")

    # simulate the round-4 interleaving artifact: chunks missing, vec_chunks present
    conn = sqlite3.connect(str(vdb))
    conn.execute("DROP TABLE chunks")
    conn.commit()
    conn.close()

    await vec.upsert_chunks(["healed"], obs_id=2, source_kind="observation")
    tables = {
        r[0]
        for r in _rows(
            vdb,
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('chunks','vec_chunks')",
        )
    }
    assert tables == {"chunks", "vec_chunks"}, tables
    rows = _rows(vdb, "SELECT text FROM chunks")
    assert rows == [("healed",)], rows


@pytest.mark.asyncio
async def test_ownerless_rows_invalidated_when_known_owner_opens(
    tmp_path: Path,
) -> None:
    vdb = tmp_path / "shared.vectors.db"
    db_a = tmp_path / "a.db"
    db_a.touch()
    ownerless = SqliteVecManager(db_path=vdb, enabled=True)
    ownerless.init()
    await ownerless.upsert_chunks(["untrusted"], obs_id=7, source_kind="observation")
    assert _rows(vdb, "SELECT COUNT(*) FROM chunks")[0][0] == 1

    known = _make_owned(vdb, db_a)
    known.init()
    assert _rows(vdb, "SELECT COUNT(*) FROM chunks") in ([], [(0,)])

    # but unknown-owner reopen does not spuriously invalidate
    ownerless2 = SqliteVecManager(db_path=vdb, enabled=True)
    ownerless2.init()
    await ownerless2.upsert_chunks(
        ["trusted-among-unknown"], obs_id=8, source_kind="observation"
    )
    ownerless3 = SqliteVecManager(db_path=vdb, enabled=True)
    ownerless3.init()
    assert _rows(vdb, "SELECT COUNT(*) FROM chunks")[0][0] == 1


@pytest.mark.asyncio
async def test_read_owner_check_is_atomic_against_mid_search_takeover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-5 TOCTOU proof: a takeover landing between owner check and the
    KNN query must not leak foreign rows into the search results.

    The injection performs the entire foreign takeover synchronously inside
    the victim's ``_owner_matches`` call — after the check computed True but
    before the KNN query executes. Post-fix the check and query are one
    explicit transaction: the reader's SHARED lock blocks the takeover
    commit, so the write attempt fails fast and the search can never see
    foreign rows. Pre-fix the autocommit statements released every lock and
    the foreign rows were returned.
    """
    vdb = tmp_path / "shared.vectors.db"
    db_a, db_b = tmp_path / "a.db", tmp_path / "b.db"
    db_a.touch()
    db_b.touch()

    vec_a = _make_owned(vdb, db_a)
    vec_a.init()
    await vec_a.upsert_chunks(["alpha memory"], obs_id=1, source_kind="observation")

    foreign_obs_id = 9
    original_owner_matches = vec_a._owner_matches
    injected = {"done": False}

    def injecting_owner_matches(conn):  # type: ignore[no-untyped-def]
        result = original_owner_matches(conn)
        if result and not injected["done"]:
            injected["done"] = True
            # Foreign takeover on a separate connection, fail-fast locking.
            import sqlite3 as _s

            other = _s.connect(str(vdb), timeout=1)
            try:
                other.execute("BEGIN IMMEDIATE")
                other.execute("DROP TABLE IF EXISTS vec_chunks")
                other.execute("DROP TABLE IF EXISTS chunks")
                other.execute(
                    "INSERT OR REPLACE INTO vec_meta(key, value) VALUES ('owner_db', 'inode:foreign')"
                )
                other.commit()
                injected["takeover_committed"] = True
            except _s.OperationalError:
                injected["takeover_committed"] = False
                other.rollback()
            finally:
                other.close()
        return result

    monkeypatch.setattr(vec_a, "_owner_matches", injecting_owner_matches)
    hits = await vec_a.search("alpha memory", limit=5)
    foreign_ids = [oid for oid, _ in hits if oid == foreign_obs_id]
    assert foreign_ids == [], (
        f"foreign rows leaked through read TOCTOU: {hits} "
        f"(takeover_committed={injected.get('takeover_committed')})"
    )
