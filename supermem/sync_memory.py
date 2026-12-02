"""Synchronous facade over :class:`supermem.memory.Memory`.

Most researchers and integrators write plain scripts and notebooks, not
async applications — for them ``await`` boilerplate is friction, and in
Jupyter ``asyncio.run()`` actively fails because a loop is already running.
``SyncMemory`` hosts a private event loop on a dedicated daemon thread and
drives the async engine through it, so the same five-method surface works
everywhere with ordinary blocking calls:

    from supermem import SyncMemory

    mem = SyncMemory.open("./brain.db")
    mem.remember("Switched to the Sony A7III", slot_key="camera")
    hits = mem.recall("suggest lenses for my camera", limit=5)
    mem.close()

Semantics are identical to the async surface — this is a thin driver over
the same composition, never a parallel implementation.

Apache 2.0 — original implementation.
"""

from __future__ import annotations

import asyncio
import atexit
import threading
import weakref
from pathlib import Path
from typing import Any

from supermem.memory import Memory

# Live instances tracked weakly so interpreter shutdown can stop their loops
# deterministically instead of relying on daemon-thread teardown order.
_instances: weakref.WeakSet["SyncMemory"] = weakref.WeakSet()
_instances_lock = threading.Lock()


def _shutdown_all() -> None:
    with _instances_lock:
        instances = list(_instances)
    for inst in instances:
        try:
            inst.close()
        except Exception:
            pass


atexit.register(_shutdown_all)


class SyncMemory:
    """Blocking wrapper over the async memory engine — same five methods."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever,
            name="supermem-sync-loop",
            daemon=True,
        )
        self._thread.start()
        self._mem: Memory | None = None
        self._closed = False
        with _instances_lock:
            _instances.add(self)

    @classmethod
    def open(cls, db_path: str | Path, *, vector: bool = True) -> "SyncMemory":
        """Open (or create) a memory database. See :meth:`Memory.open`."""
        inst = cls()
        try:
            inst._mem = inst._submit(Memory.open(db_path, vector=vector))
        except Exception:
            inst._stop_loop()
            raise
        return inst

    def _submit(self, coro: Any) -> Any:
        """Run a coroutine on the hosted loop and block for its result."""
        if self._closed:
            raise RuntimeError("SyncMemory is closed")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def _stop_loop(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        self._loop.close()

    def remember(
        self,
        content: str,
        *,
        slot_key: str | None = None,
        observed_at: float | None = None,
        obs_type: str = "observation",
        confidence: float = 1.0,
        sensitivity: str = "normal",
    ) -> dict[str, Any]:
        """Store a memory; ``slot_key`` routes updates through supersession.

        Signature mirrors :meth:`Memory.remember` exactly — this facade is a
        thin driver over the async surface, never a parallel API.
        """
        return self._submit(
            self._mem.remember(  # type: ignore[union-attr]
                content,
                slot_key=slot_key,
                observed_at=observed_at,
                obs_type=obs_type,
                confidence=confidence,
                sensitivity=sensitivity,
            )
        )

    def recall(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """Hybrid-recall memories for ``query`` — see :meth:`Memory.recall`."""
        return self._submit(self._mem.recall(query, limit=limit))  # type: ignore[union-attr]

    def recall_with_confidence(self, query: str, *, limit: int = 5) -> dict[str, Any]:
        """Recall plus calibrated confidence metadata."""
        return self._submit(
            self._mem.recall_with_confidence(query, limit=limit)  # type: ignore[union-attr]
        )

    def forget(self, obs_id: int, *, reason: str | None = None) -> bool:
        """Retract an observation. Idempotent: second call returns False."""
        return self._submit(self._mem.forget(obs_id, reason=reason))  # type: ignore[union-attr]

    def close(self) -> None:
        """Close the engine and stop the hosted loop. Idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._mem is not None:
                asyncio.run_coroutine_threadsafe(self._mem.close(), self._loop).result(
                    timeout=10
                )
        finally:
            self._stop_loop()

    def __enter__(self) -> "SyncMemory":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
