"""Concurrency regression tests for DatabaseManager write serialization."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import pytest_asyncio

from supermem.storage.database import DatabaseManager


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> DatabaseManager:
    database = DatabaseManager(tmp_path / "concurrency.db")
    await database.init()
    yield database
    await database.close()


async def _edge_dests(db: DatabaseManager, src: str) -> set[str]:
    conn = await db._ensure_init()
    async with conn.execute(
        "SELECT dst FROM entity_edges WHERE src = ?", (src,)
    ) as cur:
        rows = await cur.fetchall()
    return {str(row[0]) for row in rows}


@pytest.mark.asyncio
async def test_concurrent_edge_replacement_and_writes_are_serialized(
    db: DatabaseManager,
) -> None:
    """Unguarded writers used to commit/rollback inside edge replacement.

    The interleaving is timing-dependent, so this hammers enough iterations
    that the pre-serialization implementation virtually always produced either
    transaction errors or a partial final edge set.
    """

    iterations = 50
    edge_count = 8
    errors: list[tuple[str, str]] = []

    async def replace_edges() -> None:
        for iteration in range(iterations):
            try:
                await db.replace_entity_edges(
                    "entity",
                    [
                        (f"iter-{iteration}-edge-{edge}", None)
                        for edge in range(edge_count)
                    ],
                )
            except Exception as exc:  # collected: the final assertion reports all
                errors.append(("replace_entity_edges", str(exc)))
            await asyncio.sleep(0)

    async def hammer_upserts() -> None:
        for iteration in range(iterations * 2):
            try:
                await db.upsert_entity(
                    f"hammer-{iteration % 10}", f"/vault/hammer-{iteration % 10}.md"
                )
            except Exception as exc:
                errors.append(("upsert_entity", str(exc)))
            await asyncio.sleep(0)

    async def hammer_supersede() -> None:
        for iteration in range(iterations * 2):
            try:
                await db.supersede_by_source(f"missing-source-{iteration % 4}")
            except Exception as exc:
                errors.append(("supersede_by_source", str(exc)))
            await asyncio.sleep(0)

    async def hammer_observations() -> None:
        for iteration in range(iterations):
            try:
                await db.write_observation(f"concurrent observation {iteration}")
            except Exception as exc:
                errors.append(("write_observation", str(exc)))
            await asyncio.sleep(0)

    await asyncio.gather(
        replace_edges(),
        hammer_upserts(),
        hammer_supersede(),
        hammer_observations(),
    )

    assert errors == []
    assert await _edge_dests(db, "entity") == {
        f"iter-{iterations - 1}-edge-{edge}" for edge in range(edge_count)
    }


@pytest.mark.asyncio
async def test_concurrent_belief_updates_and_observation_writes_remain_consistent(
    db: DatabaseManager,
) -> None:
    iterations = 50
    slot_count = 5
    errors: list[tuple[str, str]] = []

    async def write_beliefs() -> None:
        for iteration in range(iterations):
            try:
                await db.write_belief_update(
                    f"belief revision {iteration} carries zzqbelieve token",
                    slot_key=f"belief-slot-{iteration % slot_count}",
                )
            except Exception as exc:
                errors.append(("write_belief_update", str(exc)))
            await asyncio.sleep(0)

    async def write_observations() -> None:
        for iteration in range(iterations):
            try:
                await db.write_observation(
                    f"ordinary concurrent note {iteration} zzqordinary"
                )
            except Exception as exc:
                errors.append(("write_observation", str(exc)))
            await asyncio.sleep(0)

    await asyncio.gather(write_beliefs(), write_observations())

    assert errors == []
    conn = await db._ensure_init()
    async with conn.execute(
        """SELECT COUNT(*) FROM observations
           WHERE content LIKE 'ordinary concurrent note %' AND status = 'active'"""
    ) as cur:
        ordinary_count = (await cur.fetchone())[0]
    assert ordinary_count == iterations

    async with conn.execute("""SELECT slot_key, COUNT(*) FROM observations
           WHERE slot_key LIKE 'belief-slot-%' AND status = 'active'
           GROUP BY slot_key""") as cur:
        active_slots = {row[0]: row[1] for row in await cur.fetchall()}
    assert active_slots == {f"belief-slot-{i}": 1 for i in range(slot_count)}

    async with conn.execute("""SELECT COUNT(*) FROM observations
           WHERE slot_key LIKE 'belief-slot-%' AND status = 'superseded'""") as cur:
        superseded_count = (await cur.fetchone())[0]
    assert superseded_count == iterations - slot_count

    async with conn.execute("""SELECT COUNT(*) FROM observations o
           JOIN content_fts f ON f.obs_id = o.id
           WHERE o.slot_key LIKE 'belief-slot-%' AND o.status = 'active'""") as cur:
        active_indexed_count = (await cur.fetchone())[0]
    assert active_indexed_count == slot_count
