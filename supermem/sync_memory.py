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


def _stop_dropped_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Finalizer body: stop a dropped instance's loop without holding self."""
    if not loop.is_closed():
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            pass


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
        # Dropping an instance without close() must not leak the hosted loop
        # thread in long-lived applications. The finalizer captures only the
        # loop — never self — so GC is unimpeded. Explicit close() remains the
        # correct lifecycle: it closes the database cleanly, whose ordering
        # the finalizer cannot guarantee.
        #
        # atexit=False is load-bearing: instances still live at interpreter
        # exit are owned by the _shutdown_all atexit handler, which closes
        # them properly on their running loops. Finalizers run BEFORE that
        # handler (reverse registration order), so an exit-time finalizer
        # would stop the loop first and leave Memory.close stranded against
        # its 10s timeout — observed as slow noisy interpreter shutdown.
        # NOTE: the atexit behavior is controlled by the writable property,
        # not a constructor kwarg — on Python 3.11 finalize passes unknown
        # kwargs through to the callback, which raises TypeError and the
        # loop is never stopped (verified empirically).
        fin = weakref.finalize(self, _stop_dropped_loop, self._loop)
        setattr(fin, "atexit", False)  # typeshed lacks the writable property

    @classmethod
    def open(cls, db_path: str | Path, *, vector: bool = True) -> "SyncMemory":
        """Open (or create) a memory database. See :meth:`Memory.open`."""
        inst = cls()
        try:
            inst._mem = inst._submit(lambda: Memory.open(db_path, vector=vector))
        except Exception:
            inst._stop_loop()
            raise
        return inst

    def _submit(self, coro_or_factory: Any) -> Any:
        """Run a coroutine on the hosted loop and block for its result.

        Accepts a zero-argument factory as well as a coroutine: methods pass
        factories so the closed check happens BEFORE the coroutine is
        constructed — constructing one that is then never awaited leaks
        ``RuntimeWarning`` noise on close-then-use.
        """
        if self._closed:
            raise RuntimeError("SyncMemory is closed")
        coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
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
            lambda: self._mem.remember(  # type: ignore[union-attr]
                content,
                slot_key=slot_key,
                observed_at=observed_at,
                obs_type=obs_type,
                confidence=confidence,
                sensitivity=sensitivity,
            )
        )

    def recall(
        self,
        query: str,
        *,
        limit: int = 5,
        search_mode: str = "hybrid",
        min_confidence: float | None = None,
        max_sensitivity: str | None = None,
        enable_activation: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid-recall memories for ``query``.

        Signature mirrors :meth:`Memory.recall` exactly — lifecycle/retrieval
        controls (``search_mode``, ``min_confidence``, ``max_sensitivity``,
        ``enable_activation``) are part of the same surface, not async-only
        features.
        """
        return self._submit(
            lambda: self._mem.recall(  # type: ignore[union-attr]
                query,
                limit=limit,
                search_mode=search_mode,
                min_confidence=min_confidence,
                max_sensitivity=max_sensitivity,
                enable_activation=enable_activation,
            )
        )

    def recall_with_confidence(
        self, query: str, *, limit: int = 5, **kwargs: Any
    ) -> dict[str, Any]:
        """Recall plus calibrated confidence metadata.

        Accepts the same retrieval kwargs as the async surface (including
        ``as_of``/``valid_at`` time-travel frames).
        """
        return self._submit(
            lambda: self._mem.recall_with_confidence(query, limit=limit, **kwargs)  # type: ignore[union-attr]
        )

    def forget(self, obs_id: int, *, reason: str | None = None) -> bool:
        """Retract an observation. Idempotent: second call returns False."""
        return self._submit(
            lambda: self._mem.forget(obs_id, reason=reason)  # type: ignore[union-attr]
        )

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
