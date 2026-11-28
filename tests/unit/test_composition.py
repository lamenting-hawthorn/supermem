"""Unit tests for the canonical memory-store composition root."""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from supermem.composition import MemoryStores, open_memory_stores


@pytest_asyncio.fixture
async def stores(tmp_path: Path) -> MemoryStores:
    s = await open_memory_stores(
        db_path=tmp_path / "comp.db",
        graph_path=tmp_path / "graph" / "g.kz",
    )
    yield s
    await s.close()


@pytest.mark.asyncio
async def test_open_memory_stores_wires_all_components(stores: MemoryStores) -> None:
    assert stores.db is not None
    assert await stores.db.health() is True
    assert stores.graph is not None
    assert stores.vector is not None  # unavailable sentinel counts as wired
    assert stores.retriever is not None


@pytest.mark.asyncio
async def test_retract_observation_coordinates_vector_cleanup(
    stores: MemoryStores,
) -> None:
    class RecordingVector:
        def __init__(self) -> None:
            self.deleted: list[int] = []

        async def delete_obs(self, obs_id: int) -> None:
            self.deleted.append(obs_id)

    recording = RecordingVector()
    assert stores.vector is not None
    stores.vector = recording  # type: ignore[assignment]

    oid = await stores.db.write_observation("fact to retract everywhere")
    retracted = await stores.retract_observation(oid, reason="test")

    assert retracted is True
    assert recording.deleted == [oid]


@pytest.mark.asyncio
async def test_retract_vector_failure_does_not_undo_retraction(
    stores: MemoryStores,
) -> None:
    class FailingVector:
        async def delete_obs(self, obs_id: int) -> None:
            raise RuntimeError("vector backend exploded")

    stores.vector = FailingVector()  # type: ignore[assignment]

    oid = await stores.db.write_observation("fact surviving vector failure")
    retracted = await stores.retract_observation(oid)

    assert retracted is True
    assert await stores.db.active_obs_ids([oid]) == []


@pytest.mark.asyncio
async def test_retract_missing_observation_skips_vector(
    stores: MemoryStores,
) -> None:
    class RecordingVector:
        def __init__(self) -> None:
            self.deleted: list[int] = []

        async def delete_obs(self, obs_id: int) -> None:
            self.deleted.append(obs_id)

    recording = RecordingVector()
    stores.vector = recording  # type: ignore[assignment]

    retracted = await stores.retract_observation(999999)

    assert retracted is False
    assert recording.deleted == []


def test_hybrid_retriever_has_no_dead_memory_path_parameter() -> None:
    import inspect

    from supermem.retrieval.hybrid import HybridRetriever

    assert "memory_path" not in inspect.signature(HybridRetriever).parameters
