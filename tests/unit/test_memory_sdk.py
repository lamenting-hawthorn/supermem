"""Unit tests for the public supermem.Memory SDK facade."""

from __future__ import annotations

from pathlib import Path

import pytest

from supermem import Memory


@pytest.mark.asyncio
async def test_open_remember_recall_close(tmp_path: Path) -> None:
    mem = await Memory.open(tmp_path / "brain.db", vector=False)
    receipt = await mem.remember("I use the Sony A7III as my camera")
    assert receipt["obs_id"] > 0
    hits = await mem.recall("what camera", limit=5)
    assert len(hits) == 1
    assert hits[0]["content"].startswith("I use the Sony")
    assert hits[0]["rank"] == 1
    await mem.close()


@pytest.mark.asyncio
async def test_vector_store_derives_beside_main_db(tmp_path: Path) -> None:
    """Vector state must be per-database, never the shared global vectors.db."""
    mem = await Memory.open(tmp_path / "brain.db", vector=False)
    vector = mem._stores.vector
    assert vector is not None
    assert vector._path == tmp_path / "brain.db.vectors.db"
    await mem.close()


@pytest.mark.asyncio
async def test_vector_enabled_plumbed_by_default(tmp_path: Path) -> None:
    mem = await Memory.open(tmp_path / "brain.db")
    assert mem._stores.vector is not None
    assert mem._stores.vector._enabled is True
    await mem.close()


@pytest.mark.asyncio
async def test_vector_disabled_explicitly(tmp_path: Path) -> None:
    mem = await Memory.open(tmp_path / "brain.db", vector=False)
    assert mem._stores.vector is not None
    assert mem._stores.vector._enabled is False
    await mem.close()


@pytest.mark.asyncio
async def test_slot_key_supersession_is_the_update_path(tmp_path: Path) -> None:
    mem = await Memory.open(tmp_path / "brain.db", vector=False)
    first = await mem.remember("my camera is the Canon EOS R5", slot_key="camera")
    second = await mem.remember("my camera is the Sony A7III", slot_key="camera")
    assert second["obs_id"] != first["obs_id"]
    assert second["superseded_ids"] == [first["obs_id"]]
    hits = await mem.recall("camera", limit=5)
    contents = [h["content"] for h in hits]
    assert any("Sony A7III" in c for c in contents)
    assert not any("Canon EOS R5" in c for c in contents)  # superseded never surfaces
    await mem.close()


@pytest.mark.asyncio
async def test_exact_duplicate_dedups(tmp_path: Path) -> None:
    mem = await Memory.open(tmp_path / "brain.db", vector=False)
    a = await mem.remember("alice works at acme corporation")
    b = await mem.remember("alice works at acme corporation")
    assert a["obs_id"] == b["obs_id"] or b.get("exact_duplicate")
    await mem.close()


@pytest.mark.asyncio
async def test_forget_retracts(tmp_path: Path) -> None:
    mem = await Memory.open(tmp_path / "brain.db", vector=False)
    receipt = await mem.remember("temporary fact to retract")
    assert await mem.forget(receipt["obs_id"]) is True
    assert await mem.forget(receipt["obs_id"]) is False  # already retracted
    hits = await mem.recall("temporary fact", limit=5)
    assert hits == []
    await mem.close()


@pytest.mark.asyncio
async def test_forget_missing_returns_false(tmp_path: Path) -> None:
    mem = await Memory.open(tmp_path / "brain.db", vector=False)
    assert await mem.forget(999999) is False
    await mem.close()


@pytest.mark.asyncio
async def test_recall_with_confidence_metadata(tmp_path: Path) -> None:
    mem = await Memory.open(tmp_path / "brain.db", vector=False)
    await mem.remember("the wifi password is hunter2")
    bundle = await mem.recall_with_confidence("wifi password", limit=3)
    assert bundle["hits"]
    assert "confidence" in bundle["metadata"]
    await mem.close()


@pytest.mark.asyncio
async def test_context_manager(tmp_path: Path) -> None:
    async with await Memory.open(tmp_path / "brain.db", vector=False) as mem:
        await mem.remember("context manager write")
        hits = await mem.recall("context manager", limit=1)
        assert len(hits) == 1
    await mem.close()  # close is idempotent


@pytest.mark.asyncio
async def test_closed_memory_raises(tmp_path: Path) -> None:
    mem = await Memory.open(tmp_path / "brain.db", vector=False)
    await mem.close()
    with pytest.raises(RuntimeError):
        await mem.remember("after close")
    with pytest.raises(RuntimeError):
        await mem.recall("after close")


@pytest.mark.asyncio
async def test_recall_empty_vault(tmp_path: Path) -> None:
    mem = await Memory.open(tmp_path / "brain.db", vector=False)
    assert await mem.recall("nothing here", limit=5) == []
    await mem.close()


@pytest.mark.asyncio
async def test_persistence_across_opens(tmp_path: Path) -> None:
    db = tmp_path / "brain.db"
    mem = await Memory.open(db, vector=False)
    await mem.remember("durable fact persists across sessions")
    await mem.close()
    mem2 = await Memory.open(db, vector=False)
    hits = await mem2.recall("durable fact", limit=5)
    assert len(hits) == 1
    await mem2.close()


def test_lazy_memory_export_does_not_eagerly_import_composition() -> None:
    """import supermem must not pull the storage/retrieval stack eagerly."""
    import subprocess
    import sys

    probe = (
        "import sys; import supermem; "
        "sys.exit(0 if 'supermem.composition' not in sys.modules else 1)"
    )
    result = subprocess.run([sys.executable, "-c", probe], check=False)
    assert result.returncode == 0


def test_from_supermem_import_memory_works() -> None:
    from supermem import Memory as ImportedMemory

    assert ImportedMemory is Memory


@pytest.mark.asyncio
async def test_same_stem_different_extension_databases_isolated(tmp_path: Path) -> None:
    """brain.db / brain.sqlite / brain in one directory must not share vectors."""
    mem_db = await Memory.open(tmp_path / "brain.db", vector=False)
    mem_sqlite = await Memory.open(tmp_path / "brain.sqlite", vector=False)
    mem_extless = await Memory.open(tmp_path / "brain", vector=False)
    paths = {
        mem_db._stores.vector._path,
        mem_sqlite._stores.vector._path,
        mem_extless._stores.vector._path,
    }
    assert len(paths) == 3
    await mem_db.close()
    await mem_sqlite.close()
    await mem_extless.close()


@pytest.mark.asyncio
async def test_memory_colon_memory_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=":memory:"):
        await Memory.open(":memory:")
    assert not (tmp_path / ":memory:.vectors.db").exists()


@pytest.mark.asyncio
async def test_relative_and_symlink_spellings_converge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative and symlink spellings of one database share one vector sidecar."""
    real = tmp_path / "real.db"
    link = tmp_path / "link.db"
    monkeypatch.chdir(tmp_path)
    mem_rel = await Memory.open(Path("real.db"), vector=False)
    rel_vector = mem_rel._stores.vector._path
    assert rel_vector.is_absolute()
    await mem_rel.close()

    mem_real = await Memory.open(real, vector=False)
    real_vector = mem_real._stores.vector._path
    await mem_real.close()
    assert rel_vector == real_vector

    link.symlink_to(real.name)
    mem_link = await Memory.open(link, vector=False)
    link_vector = mem_link._stores.vector._path
    await mem_link.close()
    assert link_vector == real_vector


class _FakeEmbedder:
    """Deterministic token-bag embedder — no network, no model download."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim

    def __call__(self, input):  # noqa: A002
        vocab = {
            "camera": [1.0, 0.0, 0.0, 0.0],
            "sony": [0.0, 1.0, 0.0, 0.0],
            "lens": [0.0, 0.0, 1.0, 0.0],
        }
        out = []
        for doc in input:
            acc = [0.0] * self.dim
            for tok in str(doc).lower().split():
                vec = vocab.get(tok)
                if vec:
                    for j in range(min(self.dim, len(vec))):
                        acc[j] += vec[j]
            out.append(acc)
        return out


@pytest.mark.asyncio
async def test_remember_writes_searchable_vector_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: upsert used source_uri=NULL against a NOT NULL schema, so
    SDK-written observations silently never produced vector rows."""
    import supermem.storage.vector_sqlite as vector_sqlite_mod

    monkeypatch.setattr(
        vector_sqlite_mod,
        "get_embedder",
        lambda *a, **k: ({"provider": "fake", "model": "fake"}, _FakeEmbedder()),
    )
    mem = await Memory.open(tmp_path / "brain.db", vector=True)
    vector = mem._stores.vector
    assert vector is not None and vector.available

    receipt = await mem.remember("I use the Sony camera body")
    assert await vector.has_any_vectors()

    hits = await vector.search("sony camera", limit=5)
    hit_ids = [obs_id for obs_id, _score in hits]
    assert receipt["obs_id"] in hit_ids
    await mem.close()


@pytest.mark.asyncio
async def test_cross_database_vector_contamination_impossible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Content remembered in one database never surfaces in another's vectors."""
    import supermem.storage.vector_sqlite as vector_sqlite_mod

    monkeypatch.setattr(
        vector_sqlite_mod,
        "get_embedder",
        lambda *a, **k: ({"provider": "fake", "model": "fake"}, _FakeEmbedder()),
    )
    mem_a = await Memory.open(tmp_path / "a" / "brain.db", vector=True)
    mem_b = await Memory.open(tmp_path / "b" / "brain.db", vector=True)

    await mem_a.remember("alpha facts about the sony camera")
    assert await mem_a._stores.vector.has_any_vectors()
    assert not await mem_b._stores.vector.has_any_vectors()

    hits_b = await mem_b._stores.vector.search("sony camera", limit=5)
    assert hits_b == []
    await mem_a.close()
    await mem_b.close()


# ── SyncMemory facade ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_sync_memory_roundtrip_supersession_and_forget(tmp_path: Path) -> None:
    """SyncMemory drives the same engine with blocking calls — supersession,
    dedup, recall, and idempotent forget behave exactly as the async surface."""
    import asyncio

    from supermem import SyncMemory

    def scenario() -> None:
        with SyncMemory.open(tmp_path / "brain.db") as mem:
            r1 = mem.remember("I use the Canon EOS R5", slot_key="camera")
            r2 = mem.remember("I switched to the Sony A7III", slot_key="camera")
            assert r2["superseded_ids"], "slot_key write must supersede"
            hits = mem.recall("current camera", limit=5)
            assert isinstance(hits, list)
            assert mem.forget(r2["obs_id"]) is True
            assert mem.forget(r2["obs_id"]) is False  # idempotent

    # Run in a plain thread to prove the facade works outside any async context.
    await asyncio.to_thread(scenario)


@pytest.mark.asyncio
async def test_sync_memory_works_when_loop_already_running(tmp_path: Path) -> None:
    """Jupyter-style environment: a loop is already running in the calling
    thread — the hosted-loop design must not hit 'asyncio.run() cannot be
    called from a running event loop'."""
    from supermem import SyncMemory

    with SyncMemory.open(tmp_path / "brain.db") as mem:
        mem.remember("notebook memory")
        hits = mem.recall("notebook", limit=3)
        assert isinstance(hits, list)
