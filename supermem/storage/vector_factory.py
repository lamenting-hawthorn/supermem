"""Vector-backend selection.

This module is the composition seam for vector storage. It may depend on
concrete backends; backends must never import this factory. Shared embedding
provider logic lives in ``supermem.storage.embedding``.

Backend semantics:
- ``""`` (auto): prefer sqlite-vec when importable, then legacy Chroma when
  importable, else an always-unavailable manager.
- explicit ``"sqlite"`` / ``"chroma"``: construct that backend when its
  dependency is importable, otherwise return the unavailable manager.
- ``"none"``: force the unavailable manager.
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping

from supermem.config import vector_backend_from_env
from supermem.logging import get_logger
from supermem.storage.embedding import identity_matches

log = get_logger(__name__)


# ── Backend importability flags (monkeypatch targets for tests) ──────────────


def _import_sqlite_vec() -> Any:
    try:
        import sqlite_vec

        return sqlite_vec
    except ImportError:
        return None


def _import_chromadb() -> Any:
    try:
        import chromadb

        return chromadb
    except ImportError:
        return None


# ── Always-unavailable placeholder ───────────────────────────────────────────


class UnavailableVectorManager:
    """Drop-in manager that reports unavailable and degrades to no-ops.

    Returned by :func:`create_vector_manager` when neither backend is
    importable or the user explicitly selects "none".
    """

    def __init__(self, reason: str = "") -> None:
        self._reason = reason
        if reason:
            log.info("vector_backend_unavailable", reason=reason)

    def init(self) -> None:  # noqa: D102 — mirrors manager surface
        pass

    @property
    def available(self) -> bool:
        return False

    @property
    def active_identity(self) -> dict[str, Any]:
        return {}

    def embedding_identity(self) -> dict[str, Any]:
        return {}

    @staticmethod
    def embedding_matches(
        identity_a: Mapping[str, Any] | None,
        identity_b: Mapping[str, Any] | None,
    ) -> bool:
        return identity_matches(identity_a, identity_b)

    async def upsert_chunks(
        self,
        chunks: list[str],
        *,
        obs_id: int | None = None,
        source_uri: str | None = None,
    ) -> None:
        pass

    async def upsert_many(
        self, items: list[tuple[list[str], int | None, str | None]]
    ) -> None:
        pass

    async def search(self, query: str, limit: int = 10) -> list[tuple[int, float]]:
        return []

    async def has_any_vectors(self) -> bool:
        return False

    async def has_any_source_vectors(self) -> bool:
        return False

    async def indexed_observation_ids(self) -> set[int]:
        return set()

    async def delete_by_source(self, source_uri: str) -> None:
        pass

    async def delete_obs(self, obs_id: int) -> None:
        pass


# ── Factory ──────────────────────────────────────────────────────────────────


def create_vector_manager(
    backend: str | None = None,
    *,
    db_path: Any = None,
    enabled: bool | None = None,
    owner_db_path: Any = None,
) -> Any:
    """Construct the configured/selected vector manager.

    backend "" or None reads SUPERMEM_VECTOR_BACKEND: auto-selection prefers
    the sqlite backend (sqlite-vec importable), falls back to legacy chroma,
    and finally returns an always-unavailable manager. Explicit "sqlite" /
    "chroma" construct that backend directly (each degrades gracefully on its
    own); "none" forces the unavailable placeholder. Composition roots pass a
    per-database vectors path in ``db_path`` so isolated databases never share
    vector state; when sqlite-vec is unavailable the auto fallback refuses to
    silently substitute the deprecated shared-global chroma store for such
    callers. ``enabled`` is constructor-plumbed into either backend so an
    explicit disable never triggers provider I/O or embedder downloads.
    """
    selected = vector_backend_from_env() if backend is None else backend.strip().lower()
    if selected == "none":
        return UnavailableVectorManager(reason="vector backend disabled")

    if selected in ("", "sqlite"):
        if _import_sqlite_vec() is not None:
            from supermem.storage.vector_sqlite import SqliteVecManager

            return SqliteVecManager(
                db_path=db_path, enabled=enabled, owner_db_path=owner_db_path
            )
        if selected == "sqlite":
            return UnavailableVectorManager(reason="sqlite-vec not installed")
        log.info("vector_backend_fallback", from_="sqlite", to="chroma")

    if _import_chromadb() is not None:
        if db_path is not None and selected != "chroma":
            # Auto-selection falling back to the deprecated shared-global chroma
            # store would silently violate the per-database isolation the caller
            # requested by passing db_path. Degrade honestly instead.
            return UnavailableVectorManager(
                reason="sqlite-vec not installed; per-database vector isolation "
                "requested, which the deprecated chroma fallback cannot honor"
            )
        warnings.warn(
            "The Chroma vector backend is deprecated; use sqlite-vec (default) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        log.warning("vector_backend_deprecated", backend="chroma", replacement="sqlite")
        from supermem.storage.vector import ChromaManager

        return ChromaManager(db_path=db_path, enabled=enabled)
    if selected == "chroma":
        return UnavailableVectorManager(reason="chromadb not installed")
    return UnavailableVectorManager(reason="no vector backend installed")
