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
    assert vector._path == tmp_path / "brain.vectors.db"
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
