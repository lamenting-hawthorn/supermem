"""DatabaseManager — SQLite + FTS5 source-of-truth storage for supermem."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import aiosqlite

from supermem.capture.relative_dates import (
    resolution_reference_timestamp,
    resolve_relative_dates,
)
from supermem.config import (
    SUPERMEM_DB_PATH,
    canonicalize_storage_path,
    SUPERMEM_OBS_TTL_DAYS,
    resolve_relative_dates_enabled_from_env,
)
from supermem.errors import ConflictError, StorageError
from supermem.logging import get_logger
from supermem.privacy import PrivacyFilter

log = get_logger(__name__)

SENSITIVITY_LEVELS: tuple[str, ...] = (
    "public",
    "normal",
    "sensitive",
    "restricted",
    "private",
)

EntityEdgeSpec = tuple[str, str | None] | tuple[str, str | None, str]


def normalize_content_for_dedup(content: str) -> str:
    """Canonicalize text for exact dedup: casefold and collapse whitespace."""
    return " ".join(content.casefold().split())


def normalized_content_hash(content: str) -> str:
    """SHA256 of canonicalized content, distinct from the raw citation digest."""
    return hashlib.sha256(normalize_content_for_dedup(content).encode()).hexdigest()


def allowed_sensitivities(max_sensitivity: str) -> tuple[str, ...]:
    """Return sensitivity levels visible at or below ``max_sensitivity``."""
    try:
        return SENSITIVITY_LEVELS[: SENSITIVITY_LEVELS.index(max_sensitivity) + 1]
    except ValueError as exc:
        raise ValueError(f"Unknown sensitivity level: {max_sensitivity!r}") from exc


_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at      REAL    NOT NULL,
    ended_at        REAL,
    summary         TEXT,
    correlation_id  TEXT    UNIQUE
);

CREATE TABLE IF NOT EXISTS observations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER REFERENCES sessions(id) ON DELETE SET NULL,
    created_at      REAL    NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    content         TEXT    NOT NULL,
    content_hash    TEXT    NOT NULL,
    normalized_content_hash TEXT,
    tier_used       INTEGER,
    latency_ms      REAL,
    tool_name       TEXT,
    type            TEXT    NOT NULL DEFAULT 'observation',
    source_id       TEXT,
    source_span     TEXT,
    observed_at     REAL,
    valid_from      REAL,
    valid_until     REAL,
    confidence      REAL    NOT NULL DEFAULT 1.0,
    trust_level     TEXT    NOT NULL DEFAULT 'unknown',
    sensitivity     TEXT    NOT NULL DEFAULT 'normal',
    status          TEXT    NOT NULL DEFAULT 'active',
    expires_at      REAL,
    slot_key        TEXT,
    replaces_obs_id INTEGER REFERENCES observations(id) ON DELETE SET NULL,
    superseded_by   INTEGER REFERENCES observations(id) ON DELETE SET NULL,
    access_count    INTEGER NOT NULL DEFAULT 0,
    last_accessed_at REAL
);

CREATE TABLE IF NOT EXISTS summaries (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          INTEGER REFERENCES sessions(id) ON DELETE SET NULL,
    created_at          REAL    NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    content             TEXT    NOT NULL,
    obs_ids_compressed  TEXT    NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS retraction_audit (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    obs_id          INTEGER NOT NULL,
    created_at      REAL    NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    reason          TEXT,
    FOREIGN KEY(obs_id) REFERENCES observations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS entity_metadata (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT    UNIQUE NOT NULL,
    file_path       TEXT    NOT NULL,
    last_indexed    REAL    NOT NULL,
    wikilink_count  INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS entity_edges (
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    anchor TEXT,
    edge_type TEXT NOT NULL DEFAULT 'wikilink',
    PRIMARY KEY (src, dst, edge_type)
);
CREATE INDEX IF NOT EXISTS idx_entity_edges_src ON entity_edges(src);

CREATE TABLE IF NOT EXISTS obs_edges (
    src_obs INTEGER NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
    dst_obs INTEGER NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
    edge_type TEXT NOT NULL,
    similarity REAL,
    created_at REAL NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    PRIMARY KEY (src_obs, dst_obs, edge_type)
);
CREATE INDEX IF NOT EXISTS idx_obs_edges_src ON obs_edges(src_obs);
CREATE INDEX IF NOT EXISTS idx_obs_edges_dst ON obs_edges(dst_obs);
CREATE INDEX IF NOT EXISTS idx_obs_edges_type ON obs_edges(edge_type);

CREATE VIRTUAL TABLE IF NOT EXISTS content_fts USING fts5(
    content,
    obs_id UNINDEXED,
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE INDEX IF NOT EXISTS idx_observations_session ON observations(session_id);
CREATE INDEX IF NOT EXISTS idx_observations_created ON observations(created_at);
CREATE INDEX IF NOT EXISTS idx_observations_hash ON observations(content_hash);
"""


class DatabaseManager:
    """
    SQLite-backed storage with FTS5 full-text search.

    All methods are async. Call await db.init() before first use,
    or use as an async context manager:

        async with DatabaseManager() as db:
            session_id = await db.create_session()
    """

    def __init__(self, db_path: Path | None = None):
        # Canonicalize at capture time: documented literal-tilde spellings
        # (SUPERMEM_DB_PATH=~/.supermem/supermem.db) and relative paths freeze
        # into one absolute target here, so the authoritative database can
        # never split into cwd-dependent physical files.
        raw_path = db_path if db_path is not None else SUPERMEM_DB_PATH
        self._path = canonicalize_storage_path(raw_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: aiosqlite.Connection | None = None
        self._last_purge: float = 0.0
        self._init_lock = asyncio.Lock()
        # aiosqlite keeps sqlite3's legacy isolation_level="": DML auto-begins
        # a transaction unless one is already active, while explicit BEGIN users
        # require no active transaction. Every logical write therefore holds this
        # lock across all statements plus commit/rollback so either transaction
        # style remains isolated on the shared connection.
        self._write_lock = asyncio.Lock()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def init(self) -> None:
        """Open connection and create schema if needed."""
        if self._conn is not None:
            return
        async with self._init_lock:
            if self._conn is not None:
                return
            async with self._write_lock:
                conn: aiosqlite.Connection | None = None
                try:
                    conn = await aiosqlite.connect(self._path)
                    self._conn = conn
                    conn.row_factory = aiosqlite.Row
                    async with conn.execute(
                        "SELECT 1 FROM sqlite_master "
                        "WHERE type = 'table' AND name = 'entity_edges'"
                    ) as cur:
                        entity_edges_existed = (await cur.fetchone()) is not None
                    await conn.executescript(_SCHEMA)
                    migration_ddls = {
                        "expires_at": "ALTER TABLE observations ADD COLUMN expires_at REAL",
                        "source_id": "ALTER TABLE observations ADD COLUMN source_id TEXT",
                        "source_span": "ALTER TABLE observations ADD COLUMN source_span TEXT",
                        "observed_at": "ALTER TABLE observations ADD COLUMN observed_at REAL",
                        "valid_from": "ALTER TABLE observations ADD COLUMN valid_from REAL",
                        "valid_until": "ALTER TABLE observations ADD COLUMN valid_until REAL",
                        "confidence": "ALTER TABLE observations ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0",
                        "trust_level": "ALTER TABLE observations ADD COLUMN trust_level TEXT NOT NULL DEFAULT 'unknown'",
                        "sensitivity": "ALTER TABLE observations ADD COLUMN sensitivity TEXT NOT NULL DEFAULT 'normal'",
                        "status": "ALTER TABLE observations ADD COLUMN status TEXT NOT NULL DEFAULT 'active'",
                        "slot_key": "ALTER TABLE observations ADD COLUMN slot_key TEXT",
                        "replaces_obs_id": "ALTER TABLE observations ADD COLUMN replaces_obs_id INTEGER REFERENCES observations(id) ON DELETE SET NULL",
                        "superseded_by": "ALTER TABLE observations ADD COLUMN superseded_by INTEGER REFERENCES observations(id) ON DELETE SET NULL",
                        "normalized_content_hash": "ALTER TABLE observations ADD COLUMN normalized_content_hash TEXT",
                        "access_count": "ALTER TABLE observations ADD COLUMN access_count INTEGER NOT NULL DEFAULT 0",
                        "last_accessed_at": "ALTER TABLE observations ADD COLUMN last_accessed_at REAL",
                    }
                    async with conn.execute("PRAGMA table_info(observations)") as cur:
                        existing_columns = {row[1] for row in await cur.fetchall()}
                    for column, ddl in migration_ddls.items():
                        if column not in existing_columns:
                            await conn.execute(ddl)
                    await self._backfill_normalized_content_hashes(conn)
                    await conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_observations_normalized_hash "
                        "ON observations(normalized_content_hash)"
                    )
                    await conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_observations_slot_key "
                        "ON observations(slot_key)"
                    )
                    await self._migrate_entity_edges_schema(conn)
                    if not entity_edges_existed:
                        async with conn.execute(
                            "SELECT COUNT(*) FROM entity_metadata"
                        ) as cur:
                            row = await cur.fetchone()
                        if row and row[0]:
                            # entity_edges is derived state. On upgrade, force the next vault
                            # walk to re-extract wikilinks instead of dirty-skipping files.
                            await conn.execute(
                                "UPDATE entity_metadata SET last_indexed = -1.0"
                            )
                            log.info("entity_edges_schema_added", reindex_required=True)
                    await conn.commit()
                    # Purge expired observations on startup (lazy cleanup)
                    await self._purge_expired_locked(time.time())
                    log.info("db_init", path=str(self._path))
                except StorageError:
                    if conn is not None:
                        if self._conn is conn:
                            self._conn = None
                        with contextlib.suppress(Exception):
                            await conn.close()
                    raise
                except Exception as exc:
                    if conn is not None:
                        if self._conn is conn:
                            self._conn = None
                        with contextlib.suppress(Exception):
                            await conn.close()
                    raise StorageError(f"Failed to initialise database: {exc}") from exc

    async def _backfill_normalized_content_hashes(
        self, conn: aiosqlite.Connection
    ) -> None:
        """Populate the dedup digest for rows written before the migration."""
        async with conn.execute(
            "SELECT id, content FROM observations WHERE normalized_content_hash IS NULL"
        ) as cur:
            rows = await cur.fetchall()
        if not rows:
            return
        await conn.executemany(
            "UPDATE observations SET normalized_content_hash = ? WHERE id = ?",
            [(normalized_content_hash(str(row[1])), int(row[0])) for row in rows],
        )
        log.info("normalized_content_hash_backfilled", count=len(rows))

    async def _migrate_entity_edges_schema(self, conn: aiosqlite.Connection) -> None:
        """Idempotently upgrade entity_edges to typed composite-key edges.

        SQLite cannot ALTER a table's primary key, so legacy tables are rebuilt
        inside the initialization transaction. Every pre-existing row is copied
        with ``edge_type='wikilink'`` (or its existing non-null type), then the
        derived edge table continues to be owned by the same database file.
        """
        async with conn.execute("PRAGMA table_info(entity_edges)") as cur:
            info = await cur.fetchall()
        if not info:
            return
        columns = {str(row[1]) for row in info}
        pk_columns = [
            str(row[1])
            for row in sorted(
                (row for row in info if int(row[5]) > 0), key=lambda r: int(r[5])
            )
        ]
        desired_pk = ["src", "dst", "edge_type"]
        needs_rebuild = "edge_type" not in columns or pk_columns != desired_pk
        if not needs_rebuild:
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_entity_edges_src ON entity_edges(src)"
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_entity_edges_type ON entity_edges(edge_type)"
            )
            return

        # The rebuild must be atomic: under legacy isolation DDL autocommits
        # when no transaction is open, so a crash between RENAME and COPY
        # could orphan rows in the legacy table while a fresh empty
        # entity_edges makes needs_rebuild False on the next init — silent
        # edge loss. An explicit transaction covers the whole sequence.
        own_txn = not conn.in_transaction
        if own_txn:
            await conn.execute("BEGIN IMMEDIATE")
        try:
            await conn.execute("DROP TABLE IF EXISTS entity_edges_legacy_migration")
            await conn.execute(
                "ALTER TABLE entity_edges RENAME TO entity_edges_legacy_migration"
            )
            await conn.execute("""CREATE TABLE entity_edges (
                    src TEXT NOT NULL,
                    dst TEXT NOT NULL,
                    anchor TEXT,
                    edge_type TEXT NOT NULL DEFAULT 'wikilink',
                    PRIMARY KEY (src, dst, edge_type)
                )""")
            type_expr = (
                "COALESCE(edge_type, 'wikilink')"
                if "edge_type" in columns
                else "'wikilink'"
            )
            await conn.execute(
                f"""INSERT OR REPLACE INTO entity_edges (src, dst, anchor, edge_type)
                    SELECT src, dst, anchor, {type_expr}
                    FROM entity_edges_legacy_migration"""
            )
            await conn.execute("DROP TABLE entity_edges_legacy_migration")
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_entity_edges_src ON entity_edges(src)"
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_entity_edges_type ON entity_edges(edge_type)"
            )
            if own_txn:
                await conn.commit()
        except Exception:
            if own_txn:
                with contextlib.suppress(Exception):
                    await conn.rollback()
            raise
        log.info("entity_edges_typed_schema_migrated", preserved_rows=True)

    @property
    def initialized(self) -> bool:
        """Whether the database connection has been opened."""
        return self._conn is not None

    @staticmethod
    def _active_clause(alias: str = "observations") -> str:
        """WHERE fragment for rows active, unexpired, and effective at one time.

        Binds three timestamp parameters in order: TTL expiry, validity start,
        and validity end. ``_lifecycle_filter_sql`` supplies the same
        ``check_time`` for each parameter; existing callers pass current time.
        """
        return (
            f"{alias}.status = 'active'"
            f" AND ({alias}.expires_at IS NULL OR {alias}.expires_at > ?)"
            f" AND ({alias}.valid_from IS NULL OR {alias}.valid_from <= ?)"
            f" AND ({alias}.valid_until IS NULL OR {alias}.valid_until > ?)"
        )

    @staticmethod
    def _lifecycle_filter_sql(
        alias: str,
        *,
        as_of: float | None,
        valid_at: float | None,
        min_confidence: float | None,
        max_sensitivity: str | None,
    ) -> tuple[str, list[Any]]:
        """Build lifecycle SQL and parameters for temporal/security filtering."""
        check_time = valid_at if valid_at is not None else time.time()
        sql = DatabaseManager._active_clause(alias)
        params: list[Any] = [check_time, check_time, check_time]
        if as_of is not None:
            sql += f" AND COALESCE({alias}.observed_at, {alias}.created_at) <= ?"
            params.append(as_of)
        if min_confidence is not None:
            sql += f" AND {alias}.confidence >= ?"
            params.append(min_confidence)
        if max_sensitivity is not None:
            allowed = allowed_sensitivities(max_sensitivity)
            placeholders = ",".join("?" for _ in allowed)
            sql += f" AND {alias}.sensitivity IN ({placeholders})"
            params.extend(allowed)
        return sql, params

    async def get_session_started_at(self, session_id: int | None) -> float | None:
        """Return a session's start timestamp, or None when absent/unknown."""
        if session_id is None:
            return None
        conn = await self._ensure_init()
        async with conn.execute(
            "SELECT started_at FROM sessions WHERE id = ?", (session_id,)
        ) as cur:
            row = await cur.fetchone()
        return float(row[0]) if row is not None else None

    async def reference_timestamp_for_write(
        self,
        *,
        session_id: int | None = None,
        observed_at: float | None = None,
    ) -> float:
        """Choose the temporal reference for a write.

        Observation-time metadata wins because imported historical content knows
        when the episode occurred. Otherwise the session timestamp is the best
        write-time conversation anchor; standalone writes use the current time.
        """
        session_started_at = await self.get_session_started_at(session_id)
        return resolution_reference_timestamp(observed_at, session_started_at)

    async def _content_for_write(
        self,
        content: str,
        *,
        session_id: int | None,
        observed_at: float | None,
    ) -> str:
        """Apply deterministic write-time content grounding behind its flag."""
        if not resolve_relative_dates_enabled_from_env():
            return content
        reference_ts = await self.reference_timestamp_for_write(
            session_id=session_id,
            observed_at=observed_at,
        )
        return resolve_relative_dates(content, reference_ts)

    async def set_validity_window(
        self,
        obs_id: int,
        valid_from: float | None = None,
        valid_until: float | None = None,
    ) -> bool:
        """Set the effective-time validity window for an observation.

        Both bounds are optional; pass ``None`` to clear a bound. Rows whose
        window does not cover 'now' are excluded from all retrieval paths.
        Returns False if no observation with that id exists.
        """
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                async with conn.execute(
                    "UPDATE observations SET valid_from = ?, valid_until = ? WHERE id = ?",
                    (valid_from, valid_until, obs_id),
                ) as cur:
                    updated = cur.rowcount > 0
                await conn.commit()
                return updated
            except Exception as exc:
                raise StorageError(f"set_validity_window failed: {exc}") from exc

    async def expire_observation(self, obs_id: int, expires_at: float) -> bool:
        """Force an observation's expiry timestamp.

        Completes the lifecycle-administration family alongside retraction,
        archiving, and validity windows: retrieval visibility treats the row
        as expired once ``expires_at`` is in the past. Returns False if no
        observation with that id exists.
        """
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                async with conn.execute(
                    "UPDATE observations SET expires_at = ? WHERE id = ?",
                    (expires_at, obs_id),
                ) as cur:
                    updated = cur.rowcount > 0
                await conn.commit()
                return updated
            except Exception as exc:
                raise StorageError(f"expire_observation failed: {exc}") from exc

    async def set_observed_at_for_source(
        self, source_id: str, observed_at: float
    ) -> int:
        """Backdate the observed-at timestamp for every observation of a source.

        Used when imported historical content carries its own observation time
        that is only known after ingestion. Returns the number of rows updated.
        """
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                async with conn.execute(
                    "UPDATE observations SET observed_at = ? WHERE source_id = ?",
                    (observed_at, source_id),
                ) as cur:
                    updated = cur.rowcount
                await conn.commit()
                return updated
            except Exception as exc:
                raise StorageError(f"set_observed_at_for_source failed: {exc}") from exc

    async def maybe_purge_expired(self, throttle_seconds: int = 300) -> int:
        """Delete expired observations, at most once per throttle window.

        Unlike the startup-only purge, this is safe to call from any write or
        retrieval path so a long-running server never returns expired memories.
        """
        now = time.time()
        if now - self._last_purge < throttle_seconds:
            return 0
        self._last_purge = now
        await self._ensure_init()
        async with self._write_lock:
            return await self._purge_expired_locked(now)

    async def _purge_expired(self) -> int:
        """Delete expired observations with the write lock acquired here."""
        now = time.time()
        await self._ensure_init()
        async with self._write_lock:
            return await self._purge_expired_locked(now)

    async def _purge_expired_locked(self, now: float) -> int:
        """Delete observations whose TTL has elapsed and clean up FTS index.

        Assumes ``_write_lock`` is already held by the caller. Because
        ``close()`` is serialized through the same write lock, ``self._conn``
        cannot be torn down while the lock is held.
        """
        conn = self._conn
        if conn is None:
            return 0
        try:
            async with conn.execute(
                "SELECT id FROM observations WHERE expires_at IS NOT NULL AND expires_at < ?",
                (now,),
            ) as cur:
                expired_ids = [row[0] for row in await cur.fetchall()]
            if not expired_ids:
                return 0
            placeholders = ",".join("?" * len(expired_ids))
            await conn.execute(
                f"DELETE FROM observations WHERE id IN ({placeholders})",
                expired_ids,
            )
            await conn.execute(
                f"DELETE FROM content_fts WHERE obs_id IN ({placeholders})",
                expired_ids,
            )
            await conn.commit()
            log.info("db_purge_expired", count=len(expired_ids))
            return len(expired_ids)
        except Exception as exc:
            with contextlib.suppress(Exception):
                await conn.rollback()
            log.warning("db_purge_failed", error=str(exc))
            return 0

    async def supersede_by_source(
        self, source_uri: str, *, exclude_id: int | None = None
    ) -> int:
        """Mark prior active entity_content observations for a source as superseded.

        A file that changes multiple times should only have ONE current revision
        in the active set; older revisions are superseded and dropped from FTS so
        they can never surface as current memory (stale-revision bug, SF-4).
        Returns the number of rows superseded.
        """
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                await conn.execute("BEGIN")
                if exclude_id is not None:
                    async with conn.execute(
                        """SELECT id, session_id FROM observations
                           WHERE source_id = ? AND type = 'entity_content'
                             AND status = 'active' AND id != ?""",
                        (source_uri, exclude_id),
                    ) as cur:
                        rows = await cur.fetchall()
                else:
                    async with conn.execute(
                        """SELECT id, session_id FROM observations
                           WHERE source_id = ? AND type = 'entity_content'
                             AND status = 'active'""",
                        (source_uri,),
                    ) as cur:
                        rows = await cur.fetchall()
                ids = [r[0] for r in rows]
                if not ids:
                    await conn.rollback()
                    return 0
                placeholders = ",".join("?" * len(ids))
                await conn.execute(
                    f"UPDATE observations SET status = 'superseded' WHERE id IN ({placeholders})",
                    ids,
                )
                await conn.execute(
                    f"DELETE FROM content_fts WHERE obs_id IN ({placeholders})", ids
                )
                for r in rows:
                    if r[1] is not None:
                        await conn.execute(
                            "DELETE FROM summaries WHERE session_id = ?", (r[1],)
                        )
                await conn.commit()
                log.info("db_superseded", source_uri=source_uri, count=len(ids))
                return len(ids)
            except Exception as exc:
                await conn.rollback()
                raise StorageError(f"supersede_by_source failed: {exc}") from exc

    async def archive_observations(self, obs_ids: list[int]) -> int:
        """Archive observations without destroying their text.

        Archived rows are excluded from retrieval (status != 'active') but the
        content is preserved for audit/recovery — unlike hard deletion. This lets
        the memory compressor summarise without permanently losing source facts.
        """
        if not obs_ids:
            return 0
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                await conn.execute("BEGIN")
                placeholders = ",".join("?" * len(obs_ids))
                await conn.execute(
                    f"UPDATE observations SET status = 'archived' WHERE id IN ({placeholders})",
                    obs_ids,
                )
                await conn.execute(
                    f"DELETE FROM content_fts WHERE obs_id IN ({placeholders})", obs_ids
                )
                await conn.commit()
                return len(obs_ids)
            except Exception as exc:
                await conn.rollback()
                raise StorageError(f"archive_observations failed: {exc}") from exc

    async def close(self) -> None:
        """Close the shared connection without racing initialization or writes."""
        async with self._init_lock:
            async with self._write_lock:
                if self._conn:
                    await self._conn.close()
                    self._conn = None

    async def __aenter__(self) -> "DatabaseManager":
        await self.init()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    # ── Hard delete and liveness ────────────────────────────────────────────

    async def delete(self, id: int) -> bool:
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                async with conn.execute(
                    "DELETE FROM observations WHERE id = ?", (id,)
                ) as cur:
                    deleted = cur.rowcount > 0
                if deleted:
                    await conn.execute(
                        "DELETE FROM content_fts WHERE obs_id = ?", (id,)
                    )
                await conn.commit()
                return deleted
            except Exception as exc:
                with contextlib.suppress(Exception):
                    await conn.rollback()
                raise StorageError(f"Delete failed: {exc}") from exc

    async def health(self) -> bool:
        try:
            conn = await self._ensure_init()
            async with conn.execute("SELECT 1") as cur:
                await cur.fetchone()
            return True
        except Exception:
            return False

    # ── Sessions ──────────────────────────────────────────────────────────────

    async def create_session(self, correlation_id: str | None = None) -> int:
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                async with conn.execute(
                    "INSERT INTO sessions (started_at, correlation_id) VALUES (?, ?)",
                    (time.time(), correlation_id),
                ) as cur:
                    session_id = cur.lastrowid
                await conn.commit()
                log.info("session_created", session_id=session_id)
                return session_id
            except Exception as exc:
                raise StorageError(f"create_session failed: {exc}") from exc

    async def close_session(self, session_id: int, summary: str) -> None:
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                await conn.execute(
                    "UPDATE sessions SET ended_at = ?, summary = ? WHERE id = ?",
                    (time.time(), summary, session_id),
                )
                await conn.commit()
                log.info("session_closed", session_id=session_id)
            except Exception as exc:
                raise StorageError(f"close_session failed: {exc}") from exc

    async def list_recent_sessions(self, limit: int = 20) -> list[dict]:
        """Return recent sessions with counts of observations whose status is active.

        This is the management/dashboard view: ``active`` here is the stored
        lifecycle status, not a retrieval-visibility predicate. Retrieval
        visibility additionally applies expiry and effective-time windows.
        """
        conn = await self._ensure_init()
        try:
            async with conn.execute(
                """WITH recent_sessions AS (
                       SELECT id, started_at, ended_at, summary
                       FROM sessions
                       ORDER BY started_at DESC, id DESC
                       LIMIT ?
                   )
                   SELECT s.id, s.started_at, s.ended_at, s.summary,
                          COUNT(o.id) AS obs_count
                   FROM recent_sessions s
                   LEFT JOIN observations o
                     ON o.session_id = s.id AND o.status = 'active'
                   GROUP BY s.id
                   ORDER BY s.started_at DESC, s.id DESC""",
                (limit,),
            ) as cur:
                rows = await cur.fetchall()
            return [dict(row) for row in rows]
        except Exception as exc:
            raise StorageError(f"list_recent_sessions failed: {exc}") from exc

    # ── Observations ──────────────────────────────────────────────────────────

    async def write_observation(
        self,
        content: str,
        session_id: int | None = None,
        tier_used: int | None = None,
        latency_ms: float | None = None,
        tool_name: str | None = None,
        obs_type: str = "observation",
        source_id: str | None = None,
        source_span: str | None = None,
        observed_at: float | None = None,
        valid_from: float | None = None,
        valid_until: float | None = None,
        confidence: float = 1.0,
        trust_level: str = "unknown",
        sensitivity: str = "normal",
        status: str = "active",
        slot_key: str | None = None,
    ) -> int:
        content = PrivacyFilter.strip(content)
        if not content:
            raise StorageError(
                "Refusing to persist empty or entirely private observation"
            )
        conn = await self._ensure_init()
        content = await self._content_for_write(
            content,
            session_id=session_id,
            observed_at=observed_at,
        )
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        normalized_hash = normalized_content_hash(content)
        confidence = max(0.0, min(confidence, 1.0))
        async with self._write_lock:
            try:
                # BEGIN IMMEDIATE takes the write lock up front so the dedup check
                # and the insert are atomic — two concurrent writers can no longer
                # both miss the dedup and create duplicate rows (SF-8).
                await conn.execute("BEGIN IMMEDIATE")
                async with conn.execute(
                    """SELECT id FROM observations
                       WHERE content_hash = ? AND session_id IS ? AND type = ?
                         AND source_id IS ? AND source_span IS ? AND observed_at IS ?
                         AND valid_from IS ? AND valid_until IS ? AND confidence = ?
                         AND trust_level = ? AND sensitivity = ? AND status = ?
                         AND slot_key IS ?""",
                    (
                        content_hash,
                        session_id,
                        obs_type,
                        source_id,
                        source_span,
                        observed_at,
                        valid_from,
                        valid_until,
                        confidence,
                        trust_level,
                        sensitivity,
                        status,
                        slot_key,
                    ),
                ) as cur:
                    existing = await cur.fetchone()
                if existing:
                    log.debug("obs_dedup", content_hash=content_hash[:8])
                    await conn.commit()
                    return existing[0]
                # Set TTL only for regular observations (not entity_content or session_note)
                expires_at: float | None = None
                if obs_type == "observation" and SUPERMEM_OBS_TTL_DAYS > 0:
                    expires_at = time.time() + SUPERMEM_OBS_TTL_DAYS * 86400
                async with conn.execute(
                    """INSERT INTO observations
                       (session_id, content, content_hash, normalized_content_hash,
                        tier_used, latency_ms, tool_name,
                        type, source_id, source_span, observed_at, valid_from, valid_until,
                        confidence, trust_level, sensitivity, status, expires_at, slot_key)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        session_id,
                        content,
                        content_hash,
                        normalized_hash,
                        tier_used,
                        latency_ms,
                        tool_name,
                        obs_type,
                        source_id,
                        source_span,
                        observed_at,
                        valid_from,
                        valid_until,
                        confidence,
                        trust_level,
                        sensitivity,
                        status,
                        expires_at,
                        slot_key,
                    ),
                ) as cur:
                    obs_id = cur.lastrowid
                if status == "active":
                    await conn.execute(
                        "INSERT INTO content_fts (obs_id, content) VALUES (?, ?)",
                        (obs_id, content),
                    )
                await conn.commit()
                return obs_id
            except Exception as exc:
                await conn.rollback()
                raise StorageError(f"write_observation failed: {exc}") from exc

    async def write_belief_update(
        self,
        content: str,
        *,
        session_id: int | None = None,
        tier_used: int = 0,
        latency_ms: float = 0.0,
        tool_name: str = "unknown",
        obs_type: str = "observation",
        source_id: str | None = None,
        source_span: str | None = None,
        observed_at: float | None = None,
        valid_from: float | None = None,
        valid_until: float | None = None,
        confidence: float = 1.0,
        trust_level: str = "unknown",
        sensitivity: str = "normal",
        slot_key: str | None = None,
        replaces_obs_id: int | None = None,
        expected_obs_id: int | None = None,
        related_observations: list[tuple[int, float]] | None = None,
        exact_dedup_normalized_hash: str | None = None,
    ) -> tuple[int, list[int]]:
        """Atomically write a revised belief and supersede its prior revision.

        The CAS check, insertion, lifecycle supersession, FTS removal, typed
        edge insertion, and audit records share one IMMEDIATE transaction. A
        stale expectation rolls the whole transaction back without mutating
        the store. ``related_observations`` contains prevalidated
        ``(active_obs_id, cosine_similarity)`` pairs discovered during the one
        vector scan already performed by the composition write path.
        """
        content = PrivacyFilter.strip(content)
        if not content:
            raise StorageError(
                "Refusing to persist empty or entirely private observation"
            )
        if expected_obs_id is not None and slot_key is None and replaces_obs_id is None:
            raise ValueError("expected_obs_id requires slot_key or replaces_obs_id")
        conn = await self._ensure_init()
        content = await self._content_for_write(
            content,
            session_id=session_id,
            observed_at=observed_at,
        )
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        normalized_hash = normalized_content_hash(content)
        confidence = max(0.0, min(confidence, 1.0))
        async with self._write_lock:
            try:
                await conn.execute("BEGIN IMMEDIATE")
                # Exact dedup is only for plain captures: explicit revision
                # writes (replaces/expected/slot_key) must execute their CAS
                # and supersession semantics even when the new content
                # duplicates another active row — otherwise a stale CAS would
                # silently "succeed" or a slot rewrite could leave the slot's
                # stale row active. Mirrors the semantic-dedup gating.
                if (
                    exact_dedup_normalized_hash is not None
                    and replaces_obs_id is None
                    and expected_obs_id is None
                    and slot_key is None
                ):
                    now = time.time()
                    async with conn.execute(
                        "SELECT id FROM observations "
                        "WHERE normalized_content_hash = ? AND type = ? AND "
                        + self._active_clause()
                        + " ORDER BY id LIMIT 1",
                        (exact_dedup_normalized_hash, obs_type, now, now, now),
                    ) as cur:
                        duplicate = await cur.fetchone()
                    if duplicate is not None:
                        await conn.commit()
                        log.debug("exact_write_dedup_atomic", obs_id=int(duplicate[0]))
                        return int(duplicate[0]), []

                active_for_slot: list[int] = []
                if slot_key is not None:
                    async with conn.execute(
                        """SELECT id FROM observations
                           WHERE slot_key = ? AND status = 'active'
                           ORDER BY id""",
                        (slot_key,),
                    ) as cur:
                        active_for_slot = [int(row[0]) for row in await cur.fetchall()]

                if expected_obs_id is not None:
                    if slot_key is not None:
                        current_id = active_for_slot[-1] if active_for_slot else None
                        if current_id != expected_obs_id:
                            await conn.rollback()
                            raise ConflictError(
                                "Stale belief revision: "
                                f"expected {expected_obs_id}, current {current_id}"
                            )
                    elif replaces_obs_id is not None:
                        async with conn.execute(
                            "SELECT status FROM observations WHERE id = ?",
                            (replaces_obs_id,),
                        ) as cur:
                            target = await cur.fetchone()
                        if (
                            target is None
                            or target[0] != "active"
                            or replaces_obs_id != expected_obs_id
                        ):
                            await conn.rollback()
                            raise ConflictError(
                                "Stale belief revision: replacement target is no longer active"
                            )

                expires_at: float | None = None
                if obs_type == "observation" and SUPERMEM_OBS_TTL_DAYS > 0:
                    expires_at = time.time() + SUPERMEM_OBS_TTL_DAYS * 86400
                async with conn.execute(
                    """INSERT INTO observations
                       (session_id, content, content_hash, normalized_content_hash,
                        tier_used, latency_ms,
                        tool_name, type, source_id, source_span, observed_at,
                        valid_from, valid_until, confidence, trust_level, sensitivity,
                        status, expires_at, slot_key, replaces_obs_id)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        session_id,
                        content,
                        content_hash,
                        normalized_hash,
                        tier_used,
                        latency_ms,
                        tool_name,
                        obs_type,
                        source_id,
                        source_span,
                        observed_at,
                        valid_from,
                        valid_until,
                        confidence,
                        trust_level,
                        sensitivity,
                        "active",
                        expires_at,
                        slot_key,
                        replaces_obs_id,
                    ),
                ) as cur:
                    new_id = int(cur.lastrowid)
                await conn.execute(
                    "INSERT INTO content_fts (obs_id, content) VALUES (?, ?)",
                    (new_id, content),
                )
                prior_ids = [oid for oid in active_for_slot if oid != new_id]
                if replaces_obs_id is not None and replaces_obs_id != new_id:
                    async with conn.execute(
                        "SELECT status FROM observations WHERE id = ?",
                        (replaces_obs_id,),
                    ) as cur:
                        target = await cur.fetchone()
                    if (
                        target is not None
                        and target[0] == "active"
                        and replaces_obs_id not in prior_ids
                    ):
                        prior_ids.append(replaces_obs_id)

                revision_ts = (
                    valid_from
                    if valid_from is not None
                    else (observed_at if observed_at is not None else time.time())
                )
                for prior_id in prior_ids:
                    reason = f"superseded_by:{new_id}"
                    if slot_key is not None:
                        reason += f":slot:{slot_key}"
                    await conn.execute(
                        """UPDATE observations
                           SET status = 'superseded',
                               valid_until = COALESCE(valid_until, ?),
                               superseded_by = ?
                           WHERE id = ?""",
                        (revision_ts, new_id, prior_id),
                    )
                    await conn.execute(
                        "DELETE FROM content_fts WHERE obs_id = ?", (prior_id,)
                    )
                    await self._insert_obs_edge_locked(
                        conn,
                        prior_id,
                        new_id,
                        "supersedes",
                        None,
                    )
                    await conn.execute(
                        "INSERT INTO retraction_audit (obs_id, reason) VALUES (?, ?)",
                        (prior_id, reason),
                    )

                # Validate related targets after supersession so a write never
                # creates a fresh semantic edge to a row it just made inactive.
                related_input = related_observations or []
                if related_input:
                    unique_related_ids = list(
                        dict.fromkeys(int(item[0]) for item in related_input)
                    )
                    placeholders = ",".join("?" for _ in unique_related_ids)
                    now = time.time()
                    async with conn.execute(
                        f"SELECT id FROM observations WHERE id IN ({placeholders}) AND "
                        + self._active_clause(),
                        (*unique_related_ids, now, now, now),
                    ) as cur:
                        existing_related_ids = {
                            int(row[0]) for row in await cur.fetchall()
                        }
                else:
                    existing_related_ids = set()
                for related_id, similarity in related_input:
                    if related_id == new_id or related_id not in existing_related_ids:
                        continue
                    await self._insert_obs_edge_locked(
                        conn,
                        new_id,
                        int(related_id),
                        "related",
                        float(similarity),
                    )
                await conn.commit()
                log.info(
                    "belief_update_written",
                    obs_id=new_id,
                    superseded=len(prior_ids),
                    slot_key=slot_key,
                )
                return new_id, prior_ids
            except ConflictError:
                raise
            except Exception as exc:
                await conn.rollback()
                raise StorageError(f"write_belief_update failed: {exc}") from exc

    async def get_revision_history(self, obs_id: int) -> list[dict[str, Any]]:
        """Return the full chronological revision chain containing ``obs_id``."""
        conn = await self._ensure_init()

        async def fetch(row_id: int) -> dict[str, Any] | None:
            async with conn.execute(
                """SELECT id, content, status, slot_key, replaces_obs_id,
                          superseded_by, created_at, observed_at, valid_from,
                          valid_until
                   FROM observations WHERE id = ?""",
                (row_id,),
            ) as cur:
                row = await cur.fetchone()
            return dict(row) if row is not None else None

        current = await fetch(obs_id)
        if current is None:
            return []

        oldest = current
        seen = {obs_id}
        while True:
            async with conn.execute(
                """SELECT id FROM observations
                   WHERE superseded_by = ? ORDER BY id DESC LIMIT 1""",
                (int(oldest["id"]),),
            ) as cur:
                parent = await cur.fetchone()
            if parent is None or int(parent[0]) in seen:
                break
            parent_row = await fetch(int(parent[0]))
            if parent_row is None:
                break
            seen.add(int(parent_row["id"]))
            oldest = parent_row

        history: list[dict[str, Any]] = []
        current_id = int(oldest["id"])
        seen.clear()
        while current_id not in seen:
            seen.add(current_id)
            row = await fetch(current_id)
            if row is None:
                break
            history.append(row)
            next_id = row.get("superseded_by")
            if next_id is None:
                break
            current_id = int(next_id)
        return history

    async def obs_ids_in_time_window(
        self,
        start_ts: float,
        end_ts: float,
        limit: int = 50,
        *,
        as_of: float | None = None,
        valid_at: float | None = None,
        min_confidence: float | None = None,
        max_sensitivity: str | None = None,
        candidate_ids: list[int] | None = None,
    ) -> list[int]:
        """Return lifecycle-visible observations whose observed time is in a window."""
        if candidate_ids is not None and not candidate_ids:
            return []
        conn = await self._ensure_init()
        lifecycle_sql, params = self._lifecycle_filter_sql(
            "observations",
            as_of=as_of,
            valid_at=valid_at,
            min_confidence=min_confidence,
            max_sensitivity=max_sensitivity,
        )
        sql = (
            "SELECT observations.id FROM observations WHERE "
            + lifecycle_sql
            + """ AND COALESCE(observations.observed_at, observations.created_at) >= ?
               AND COALESCE(observations.observed_at, observations.created_at) <= ?"""
        )
        query_params: list[object] = [*params, start_ts, end_ts]
        if candidate_ids is not None:
            candidates = list(dict.fromkeys(candidate_ids))
            placeholders = ",".join("?" for _ in candidates)
            sql += f" AND observations.id IN ({placeholders})"
            query_params.extend(candidates)
        sql += """ ORDER BY COALESCE(observations.observed_at, observations.created_at) DESC,
                        observations.id DESC"""
        if candidate_ids is None:
            sql += " LIMIT ?"
            query_params.append(limit)
        async with conn.execute(sql, tuple(query_params)) as cur:
            rows = await cur.fetchall()
        return [int(row[0]) for row in rows]

    @staticmethod
    def _sanitize_match_query(query: str) -> tuple[str, list[str]]:
        """Make arbitrary user text safe for FTS5 MATCH.

        Raw queries containing apostrophes, hyphens, or punctuation are treated
        as FTS5 syntax and raise. Quoting each whitespace-separated term (with
        embedded quotes doubled) turns them into phrase terms, joined with OR
        so noisy real-world queries still surface their best document instead
        of requiring every term to hit. Returns the MATCH expression plus the
        original terms for downstream coverage scoring.
        """
        terms = query.replace('"', '""').split()
        if not terms:
            return "", []
        return " OR ".join(f'"{term}"' for term in terms), terms

    @staticmethod
    def _fold(text: str) -> str:
        """Case- and accent-fold text so Python-side matching agrees with the
        FTS tokenizer's remove_diacritics behavior."""
        import unicodedata

        return "".join(
            ch
            for ch in unicodedata.normalize("NFD", text.lower())
            if unicodedata.category(ch) != "Mn"
        )

    _STOPWORDS = frozenset(
        """a an the is are was were do does did to of in on for with and or that
        this it its as at by be been my your our their his her we you i me he she
        they them what which who whom when where why how about into over after
        before between out up down from can could should would will shall may
        might must have has had am s t don doesn""".split()
    )

    _STEM_SUFFIXES = (
        "ational",
        "ization",
        "fulness",
        "ousness",
        "iveness",
        "tional",
        "ation",
        "ments",
        "ment",
        "ness",
        "ingly",
        "edly",
        "able",
        "ible",
        "ing",
        "ers",
        "ier",
        "est",
        "ed",
        "ly",
        "es",
        "er",
        "e",
        "s",
    )

    @classmethod
    def _stem(cls, token: str) -> str:
        """Deterministic lite stem for coverage matching.

        The FTS5 index applies porter stemming; this approximates it for the
        Python-side coverage check so "graduate" matches "graduated" instead
        of being silently filtered. Both query keys and document tokens are
        normalized identically, so an occasional wrong stem is harmless —
        determinism is what matters here.
        """
        t = token
        if len(t) >= 5 and (t.endswith("ies") or t.endswith("ied")):
            return t[:-3] + "y"
        for suffix in cls._STEM_SUFFIXES:
            if t.endswith(suffix) and len(t) - len(suffix) >= 4:
                t = t[: -len(suffix)]
                break
        if len(t) >= 4 and t[-1] == t[-2] and t[-1].isalpha() and t[-1] not in "aeiou":
            t = t[:-1]
        return t

    @classmethod
    def _content_terms(cls, terms: list[str]) -> list[str]:
        """First token of each query term that isn't a stopword.

        The FTS index and this matching key are built from the same first-token
        convention, so a term 'matches' a document when its leading
        content-bearing token appears among the document's tokens.
        """
        import re

        keys: list[str] = []
        for term in terms:
            tokens = re.findall(r"\w+", cls._fold(term))
            if tokens and tokens[0] not in cls._STOPWORDS:
                keys.append(tokens[0])
        return list(dict.fromkeys(keys))

    @classmethod
    def _term_coverage(cls, content: str, terms: list[str]) -> int:
        """How many of the query's content-bearing keys appear in content.

        Stopwords are ignored so a natural-language question isn't penalized
        for missing 'what'/'the'/'to' in a document. Both sides are lite-stemmed
        so the check agrees with the porter-stemmed FTS index — without it a
        question's "graduate" can never match a document's "graduated".
        """
        import re

        doc_stems = {cls._stem(t) for t in re.findall(r"\w+", cls._fold(content))}
        return sum(
            1 for key in cls._content_terms(terms) if cls._stem(key) in doc_stems
        )

    @classmethod
    def _min_coverage_for(cls, terms: list[str]) -> int:
        """Require at least half the content-bearing keys (min 1) to hit."""
        n = len(cls._content_terms(terms)) or 1
        return max(1, -(-n // 2))

    async def fts_search_scored(
        self,
        query: str,
        limit: int = 20,
        *,
        as_of: float | None = None,
        valid_at: float | None = None,
        min_confidence: float | None = None,
        max_sensitivity: str | None = None,
    ) -> list[tuple[int, float]]:
        """FTS5 keyword search returning positive BM25 magnitude scores.

        Rows are filtered by lifecycle before ranking is exposed. SQLite's
        bm25() is negative (lower is better), so the returned score is the
        positive relevance magnitude ``max(0.0, -bm25)``. Multi-term queries
        require at least half the content-bearing terms to be present.
        """
        lifecycle_sql, lifecycle_params = self._lifecycle_filter_sql(
            "o",
            as_of=as_of,
            valid_at=valid_at,
            min_confidence=min_confidence,
            max_sensitivity=max_sensitivity,
        )
        conn = await self._ensure_init()
        match_query, raw_terms = self._sanitize_match_query(query)
        if not match_query:
            return []
        try:
            async with conn.execute(
                """SELECT f.obs_id, o.content, bm25(content_fts)
                   FROM content_fts f
                   JOIN observations o ON o.id = f.obs_id
                   WHERE content_fts MATCH ? AND """
                + lifecycle_sql
                + """
                   ORDER BY rank
                   LIMIT ?""",
                (match_query, *lifecycle_params, limit * 3),
            ) as cur:
                rows = await cur.fetchall()
            min_coverage = self._min_coverage_for(raw_terms)
            selected: list[tuple[int, float]] = []
            for row in rows:
                if self._term_coverage(row[1], raw_terms) >= min_coverage:
                    selected.append((row[0], max(0.0, -float(row[2]))))
                    if len(selected) >= limit:
                        break
            return selected
        except Exception as exc:
            # FTS5 can raise on malformed queries — degrade gracefully
            log.warning("fts_search_failed", error=str(exc), query=query)
            return []

    async def fts_search(
        self,
        query: str,
        limit: int = 20,
        *,
        as_of: float | None = None,
        valid_at: float | None = None,
        min_confidence: float | None = None,
        max_sensitivity: str | None = None,
    ) -> list[int]:
        """FTS5 keyword search. Returns observation IDs ranked by relevance."""
        scored = await self.fts_search_scored(
            query,
            limit,
            as_of=as_of,
            valid_at=valid_at,
            min_confidence=min_confidence,
            max_sensitivity=max_sensitivity,
        )
        return [obs_id for obs_id, _score in scored]

    async def active_obs_ids(
        self,
        ids: list[int],
        *,
        as_of: float | None = None,
        valid_at: float | None = None,
        min_confidence: float | None = None,
        max_sensitivity: str | None = None,
    ) -> list[int]:
        """Return the lifecycle-visible subset of ids, preserving input order."""
        lifecycle_sql, lifecycle_params = self._lifecycle_filter_sql(
            "observations",
            as_of=as_of,
            valid_at=valid_at,
            min_confidence=min_confidence,
            max_sensitivity=max_sensitivity,
        )
        if not ids:
            return []
        conn = await self._ensure_init()
        placeholders = ",".join("?" * len(ids))
        async with conn.execute(
            f"SELECT id FROM observations WHERE id IN ({placeholders}) AND "
            + lifecycle_sql,
            (*ids, *lifecycle_params),
        ) as cur:
            rows = await cur.fetchall()
        active = {row[0] for row in rows}
        return [obs_id for obs_id in ids if obs_id in active]

    async def list_vectorizable_observation_ids(self) -> list[int]:
        """Ids of status-active observations owned by the observation vector path.

        ``entity_content`` rows are excluded: their vectors are embeddings of
        full file content owned by the vault ingestion pipeline (source-kind
        rows keyed by entity name), and re-embedding their truncated/prefixed
        observation content would clobber that representation.
        """
        assert self._conn is not None
        async with self._conn.execute(
            "SELECT id FROM observations "
            "WHERE status = 'active' AND type <> 'entity_content' "
            "ORDER BY id"
        ) as cur:
            return [r[0] for r in await cur.fetchall()]

    async def get_vectorizable_observations(self, ids: list[int]) -> list[dict]:
        """Return ``{id, content}`` rows for vector reconciliation batches."""
        if not ids:
            return []
        assert self._conn is not None
        placeholders = ",".join("?" for _ in ids)
        async with self._conn.execute(
            "SELECT id, content FROM observations "
            f"WHERE id IN ({placeholders}) "
            "AND status = 'active' AND type <> 'entity_content' "
            "ORDER BY id",
            ids,
        ) as cur:
            rows = await cur.fetchall()
        return [{"id": r[0], "content": r[1]} for r in rows]

    async def list_active_observations(
        self,
        *,
        session_id: int | None = None,
        obs_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict]:
        """Return a paginated management view of status-active observations.

        Like :meth:`list_recent_sessions`, this preserves the dashboard's
        status-based meaning of active rather than applying the stricter
        retrieval-visibility windows.
        """
        conn = await self._ensure_init()
        where_clauses = ["status = 'active'"]
        params: list[Any] = []
        if session_id is not None:
            where_clauses.append("session_id = ?")
            params.append(session_id)
        if obs_type is not None:
            where_clauses.append("type = ?")
            params.append(obs_type)
        where = "WHERE " + " AND ".join(where_clauses)
        params.extend((limit, offset))
        try:
            async with conn.execute(
                "SELECT id, session_id, created_at, content, tier_used, latency_ms, type "
                f"FROM observations {where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                params,
            ) as cur:
                rows = await cur.fetchall()
            return [dict(row) for row in rows]
        except Exception as exc:
            raise StorageError(f"list_active_observations failed: {exc}") from exc

    async def find_active_observation_by_normalized_hash(
        self, normalized_hash: str, *, obs_type: str | None = None
    ) -> dict | None:
        """Oldest lifecycle-visible observation with a canonical content hash.

        This powers exact write-time dedup. Unlike the legacy raw content_hash
        lookup, whitespace and case differences canonicalize to the same digest;
        unlike the storage-internal idempotence check, lifecycle status rather
        than metadata equality decides whether a duplicate blocks a new write.
        """
        conn = await self._ensure_init()
        now = time.time()
        type_sql = " AND type = ?" if obs_type is not None else ""
        type_params: list[Any] = [obs_type] if obs_type is not None else []
        try:
            async with conn.execute(
                "SELECT id, content, slot_key FROM observations "
                "WHERE normalized_content_hash = ?"
                + type_sql
                + " AND "
                + self._active_clause()
                + " ORDER BY id LIMIT 1",
                (normalized_hash, *type_params, now, now, now),
            ) as cur:
                row = await cur.fetchone()
            return dict(row) if row is not None else None
        except Exception as exc:
            raise StorageError(
                f"find_active_observation_by_normalized_hash failed: {exc}"
            ) from exc

    async def find_active_observation_by_content(self, substring: str) -> dict | None:
        """Oldest status-active observation whose content contains substring.

        Management-style semantics: ``status = 'active'`` only — expiry and
        validity windows are not applied, matching ``list_active_observations``.
        Returns ``{"id": ..., "source_id": ...}`` or None when nothing matches.
        """
        conn = await self._ensure_init()
        try:
            async with conn.execute(
                "SELECT id, source_id FROM observations "
                "WHERE status = 'active' AND instr(content, ?) > 0 ORDER BY id LIMIT 1",
                (substring,),
            ) as cur:
                row = await cur.fetchone()
            if row is None:
                return None
            return {"id": row[0], "source_id": row[1]}
        except Exception as exc:
            raise StorageError(
                f"find_active_observation_by_content failed: {exc}"
            ) from exc

    async def get_observations(self, ids: list[int]) -> list[dict]:
        """Batch fetch full observation records by IDs."""
        if not ids:
            return []
        conn = await self._ensure_init()
        placeholders = ",".join("?" * len(ids))
        try:
            now = time.time()
            async with conn.execute(
                f"SELECT * FROM observations WHERE id IN ({placeholders}) AND "
                + self._active_clause()
                + " ORDER BY created_at",
                (*ids, now, now, now),
            ) as cur:
                rows = await cur.fetchall()
            return [dict(row) for row in rows]
        except Exception as exc:
            raise StorageError(f"get_observations failed: {exc}") from exc

    async def record_access(self, ids: list[int]) -> None:
        """Batch-increment access_count and stamp last_accessed_at for surfaced rows.

        One serialized UPDATE for the whole result set; used only when the
        opt-in activation-heat feature is enabled so frequency-of-use signal
        accrues without touching the default read path.
        """
        if not ids:
            return
        conn = await self._ensure_init()
        placeholders = ",".join("?" * len(ids))
        async with self._write_lock:
            try:
                await conn.execute(
                    "UPDATE observations SET access_count = access_count + 1, "
                    f"last_accessed_at = ? WHERE id IN ({placeholders})",
                    (time.time(), *ids),
                )
                await conn.commit()
            except Exception as exc:
                raise StorageError(f"record_access failed: {exc}") from exc

    async def get_timeline(self, obs_id: int, window: int = 5) -> list[dict]:
        """Return the N observations before and after obs_id, chronologically."""
        conn = await self._ensure_init()
        try:
            now = time.time()
            async with conn.execute(
                "SELECT created_at, session_id FROM observations WHERE id = ? AND "
                + self._active_clause()
                + "",
                (obs_id, now, now, now),
            ) as cur:
                anchor = await cur.fetchone()
            if not anchor:
                return []
            ts, sid = anchor[0], anchor[1]
            before_query = (
                """
                SELECT * FROM observations
                WHERE created_at < ? AND """
                + self._active_clause()
                + """ AND (session_id IS ? OR ? IS NULL)
                ORDER BY created_at DESC LIMIT ?
            """
            )
            after_query = (
                """
                SELECT * FROM observations
                WHERE created_at >= ? AND """
                + self._active_clause()
                + """ AND (session_id IS ? OR ? IS NULL)
                ORDER BY created_at ASC LIMIT ?
            """
            )
            async with conn.execute(
                before_query, (ts, now, now, now, sid, sid, window)
            ) as cur:
                before = [dict(r) for r in await cur.fetchall()]
            async with conn.execute(
                after_query, (ts, now, now, now, sid, sid, window + 1)
            ) as cur:
                after = [dict(r) for r in await cur.fetchall()]
            return list(reversed(before)) + after
        except Exception as exc:
            raise StorageError(f"get_timeline failed: {exc}") from exc

    # ── Entity metadata ───────────────────────────────────────────────────────

    async def get_entity_last_indexed(self, name: str) -> float | None:
        """Return last_indexed timestamp for an entity, or None if not indexed yet."""
        conn = await self._ensure_init()
        async with conn.execute(
            "SELECT last_indexed FROM entity_metadata WHERE name = ?", (name,)
        ) as cur:
            row = await cur.fetchone()
        return row[0] if row else None

    async def upsert_entity(
        self, name: str, file_path: str, wikilink_count: int = 0
    ) -> None:
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                await conn.execute(
                    """INSERT INTO entity_metadata (name, file_path, last_indexed, wikilink_count)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(name) DO UPDATE SET
                           file_path = excluded.file_path,
                           last_indexed = excluded.last_indexed,
                           wikilink_count = excluded.wikilink_count""",
                    (name, file_path, time.time(), wikilink_count),
                )
                await conn.commit()
            except Exception as exc:
                raise StorageError(f"upsert_entity failed: {exc}") from exc

    async def upsert_entity_edge(
        self,
        src: str,
        dst: str,
        anchor: str | None = None,
        edge_type: str = "wikilink",
    ) -> None:
        """Insert or update a directed typed edge between two entity names."""
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                await conn.execute(
                    """INSERT INTO entity_edges (src, dst, anchor, edge_type)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT (src, dst, edge_type) DO UPDATE SET
                           anchor = excluded.anchor""",
                    (src, dst, anchor, edge_type),
                )
                await conn.commit()
            except Exception as exc:
                raise StorageError(f"upsert_entity_edge failed: {exc}") from exc

    async def replace_entity_edges(
        self,
        src: str,
        edges: list[EntityEdgeSpec],
        edge_type: str = "wikilink",
    ) -> None:
        """Atomically replace outgoing edges of one type for an entity.

        ``edges`` contains ``(dst, anchor)`` tuples, or ``(dst, anchor,
        edge_type)`` when one replacement batch mixes types. The delete and
        inserts share one IMMEDIATE transaction so a failed write cannot leave
        partial edges. Replacement is type-scoped: reindexing wikilinks must not
        destroy semantic edges that did not come from that markdown file.
        """
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                await conn.execute("BEGIN IMMEDIATE")
                replaced_types = {
                    edge[2] if len(edge) == 3 else edge_type for edge in edges
                } or {edge_type}
                for type_to_replace in replaced_types:
                    await conn.execute(
                        "DELETE FROM entity_edges WHERE src = ? AND edge_type = ?",
                        (src, type_to_replace),
                    )
                for edge in edges:
                    dst, anchor = edge[0], edge[1]
                    row_type = edge[2] if len(edge) == 3 else edge_type
                    await conn.execute(
                        """INSERT INTO entity_edges (src, dst, anchor, edge_type)
                           VALUES (?, ?, ?, ?)
                           ON CONFLICT (src, dst, edge_type) DO UPDATE SET
                               anchor = excluded.anchor""",
                        (src, dst, anchor, row_type),
                    )
                await conn.commit()
            except Exception as exc:
                await conn.rollback()
                raise StorageError(f"replace_entity_edges failed: {exc}") from exc

    async def remove_edges_from(self, src: str, edge_type: str | None = None) -> None:
        """Remove outgoing edges from an entity, optionally restricted by type."""
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                if edge_type is None:
                    await conn.execute("DELETE FROM entity_edges WHERE src = ?", (src,))
                else:
                    await conn.execute(
                        "DELETE FROM entity_edges WHERE src = ? AND edge_type = ?",
                        (src, edge_type),
                    )
                await conn.commit()
            except Exception as exc:
                raise StorageError(f"remove_edges_from failed: {exc}") from exc

    async def remove_entity_edges(
        self, name: str, edge_type: str | None = None
    ) -> None:
        """Remove incoming/outgoing edges for an entity, optionally by type."""
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                if edge_type is None:
                    await conn.execute(
                        "DELETE FROM entity_edges WHERE src = ? OR dst = ?",
                        (name, name),
                    )
                else:
                    await conn.execute(
                        "DELETE FROM entity_edges "
                        "WHERE (src = ? OR dst = ?) AND edge_type = ?",
                        (name, name, edge_type),
                    )
                await conn.commit()
            except Exception as exc:
                raise StorageError(f"remove_entity_edges failed: {exc}") from exc

    @staticmethod
    def _coerce_edge_types(
        edge_types: Iterable[str] | str | None,
        edge_type: str | None = None,
    ) -> list[str] | None:
        """Normalize optional edge-type filters; None means every type."""
        if edge_types is None:
            edge_types = edge_type
        if edge_types is None:
            return None
        raw_values = [edge_types] if isinstance(edge_types, str) else list(edge_types)
        values = list(dict.fromkeys(str(value) for value in raw_values if str(value)))
        return values

    @staticmethod
    def _edge_type_filter_sql(
        column: str, edge_types: list[str] | None
    ) -> tuple[str, list[str]]:
        """Return an AND fragment plus parameters for an edge-type filter."""
        if edge_types is None:
            return "", []
        if not edge_types:
            return " AND 1 = 0", []
        placeholders = ",".join("?" for _ in edge_types)
        return f" AND {column} IN ({placeholders})", list(edge_types)

    async def expand_entity_names(
        self,
        seeds: list[str],
        hops: int = 2,
        edge_types: Iterable[str] | str | None = None,
        *,
        edge_type: str | None = None,
    ) -> list[str]:
        """Return distinct entity names reachable from seeds within ``hops`` hops.

        Seed names themselves are excluded. Edges are directed and may dangle:
        a destination need not have an ``entity_metadata`` row. ``edge_types``
        (or singular alias ``edge_type``) optionally restricts traversal; the
        default traverses every type and preserves the original behavior.
        """
        if not seeds or hops < 1:
            return []
        types = self._coerce_edge_types(edge_types, edge_type)
        if types == []:
            return []
        conn = await self._ensure_init()
        seed_set = set(seeds)
        names: list[str] = []
        seen: set[str] = set()
        try:
            for offset in range(0, len(seeds), 500):
                chunk = seeds[offset : offset + 500]
                placeholders = ",".join("?" * len(chunk))
                filter_sql, filter_params = self._edge_type_filter_sql(
                    "edge_type", types
                )
                recursive_filter_sql, recursive_filter_params = (
                    self._edge_type_filter_sql("e.edge_type", types)
                )
                async with conn.execute(
                    f"""WITH RECURSIVE reach(name, depth) AS (
                            SELECT dst, 1 FROM entity_edges
                            WHERE src IN ({placeholders}){filter_sql}
                            UNION
                            SELECT e.dst, r.depth + 1
                            FROM entity_edges e JOIN reach r ON e.src = r.name
                            WHERE r.depth < ?{recursive_filter_sql}
                        )
                        SELECT DISTINCT name FROM reach""",
                    (
                        *chunk,
                        *filter_params,
                        hops,
                        *recursive_filter_params,
                    ),
                ) as cur:
                    rows = await cur.fetchall()
                for row in rows:
                    name = row[0]
                    if name not in seed_set and name not in seen:
                        seen.add(name)
                        names.append(name)
            return names
        except Exception as exc:
            raise StorageError(f"expand_entity_names failed: {exc}") from exc

    async def list_entity_metadata(self) -> list[dict]:
        """Return all entity-metadata rows as dicts, ordered by name."""
        conn = await self._ensure_init()
        try:
            async with conn.execute(
                "SELECT * FROM entity_metadata ORDER BY name"
            ) as cur:
                rows = await cur.fetchall()
            return [dict(row) for row in rows]
        except Exception as exc:
            raise StorageError(f"list_entity_metadata failed: {exc}") from exc

    async def delete_entity_cascade(self, name: str) -> bool:
        """Atomically delete entity metadata and all incoming/outgoing edges.

        Returns False when no metadata row existed. Edge rows are removed even
        when the metadata row is already absent so reconciliation can clean up
        partially deleted state.
        """
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                await conn.execute("BEGIN IMMEDIATE")
                await conn.execute(
                    "DELETE FROM entity_edges WHERE src = ? OR dst = ?", (name, name)
                )
                async with conn.execute(
                    "DELETE FROM entity_metadata WHERE name = ?", (name,)
                ) as cur:
                    deleted = cur.rowcount > 0
                await conn.commit()
                return deleted
            except Exception as exc:
                await conn.rollback()
                raise StorageError(f"delete_entity_cascade failed: {exc}") from exc

    async def delete_entity(self, name: str) -> bool:
        """Delete an entity-metadata row by name. Returns False when absent."""
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                async with conn.execute(
                    "DELETE FROM entity_metadata WHERE name = ?", (name,)
                ) as cur:
                    deleted = cur.rowcount > 0
                await conn.commit()
                return deleted
            except Exception as exc:
                raise StorageError(f"delete_entity failed: {exc}") from exc

    async def entities_for_obs_ids(self, obs_ids: list[int]) -> list[str]:
        """Look up entity names that appear in observations — for graph expansion seed."""
        if not obs_ids:
            return []
        conn = await self._ensure_init()
        placeholders = ",".join("?" * len(obs_ids))
        # Use FTS5 EXISTS subquery — index-accelerated vs instr() full scan
        async with conn.execute(
            f"""SELECT DISTINCT em.name FROM entity_metadata em
                WHERE EXISTS (
                    SELECT 1 FROM content_fts
                    WHERE content_fts MATCH ('"' || em.name || '"')
                    AND obs_id IN ({placeholders})
                )""",
            obs_ids,
        ) as cur:
            rows = await cur.fetchall()
        return [row[0] for row in rows]

    async def obs_ids_for_entities(self, entity_names: list[str]) -> list[int]:
        """Find observations that mention any of the given entity names."""
        if not entity_names:
            return []
        conn = await self._ensure_init()
        results: list[int] = []
        for name in entity_names:
            # FTS5 phrase match — index-accelerated vs instr() full scan
            async with conn.execute(
                "SELECT obs_id FROM content_fts WHERE content_fts MATCH ? LIMIT 20",
                (f'"{name}"',),
            ) as cur:
                rows = await cur.fetchall()
            results.extend(row[0] for row in rows)
        return list(dict.fromkeys(results))  # deduplicate, preserve order

    # ── Typed observation edges ───────────────────────────────────────────────
    # entity_edges cannot represent observation provenance: its keys are vault
    # entity names resolved through FTS mentions, while auto-related/supersedes
    # relationships are between concrete observation rows. obs_edges therefore
    # stores row-level adjacency; GraphRetriever consumes both adjacency spaces.

    @staticmethod
    async def _insert_obs_edge_locked(
        conn: aiosqlite.Connection,
        src_obs: int,
        dst_obs: int,
        edge_type: str,
        similarity: float | None = None,
    ) -> None:
        """Insert one typed observation edge inside an existing write transaction."""
        if src_obs == dst_obs:
            raise ValueError("observation self-edges are not allowed")
        if not edge_type.strip():
            raise ValueError("edge_type must be non-empty")
        await conn.execute(
            """INSERT INTO obs_edges (src_obs, dst_obs, edge_type, similarity)
               VALUES (?, ?, ?, ?)
               ON CONFLICT (src_obs, dst_obs, edge_type) DO UPDATE SET
                   similarity = excluded.similarity""",
            (src_obs, dst_obs, edge_type, similarity),
        )

    async def write_obs_edge(
        self,
        src_obs: int,
        dst_obs: int,
        edge_type: str,
        similarity: float | None = None,
    ) -> None:
        """Insert or update a typed edge between two observation rows."""
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                await self._insert_obs_edge_locked(
                    conn, src_obs, dst_obs, edge_type, similarity
                )
                await conn.commit()
            except Exception as exc:
                with contextlib.suppress(Exception):
                    await conn.rollback()
                raise StorageError(f"write_obs_edge failed: {exc}") from exc

    async def list_obs_edges(
        self,
        obs_id: int | None = None,
        *,
        edge_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """List typed observation edges for tests, diagnostics, and provenance."""
        conn = await self._ensure_init()
        clauses: list[str] = []
        params: list[Any] = []
        if obs_id is not None:
            clauses.append("(src_obs = ? OR dst_obs = ?)")
            params.extend((obs_id, obs_id))
        if edge_type is not None:
            clauses.append("edge_type = ?")
            params.append(edge_type)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        async with conn.execute(
            "SELECT src_obs, dst_obs, edge_type, similarity, created_at "
            f"FROM obs_edges{where} ORDER BY src_obs, dst_obs, edge_type",
            params,
        ) as cur:
            rows = await cur.fetchall()
        return [dict(row) for row in rows]

    async def expand_obs_ids(
        self,
        seed_obs_ids: list[int],
        hops: int = 1,
        edge_types: Iterable[str] | str | None = None,
        *,
        edge_type: str | None = None,
    ) -> list[int]:
        """Return observation IDs reachable through typed observation edges.

        Traversal follows directed edges. ``related`` is similarity-valued and
        therefore treated as bidirectional in the expansion view; lifecycle
        filtering happens later in retrieval, so this method is deliberately a
        pure adjacency operation. Seed IDs are excluded from the result.
        """
        if not seed_obs_ids or hops < 1:
            return []
        types = self._coerce_edge_types(edge_types, edge_type)
        if types == []:
            return []
        conn = await self._ensure_init()
        seed_set = set(seed_obs_ids)
        expanded: list[int] = []
        seen: set[int] = set()
        try:
            for offset in range(0, len(seed_obs_ids), 500):
                chunk = seed_obs_ids[offset : offset + 500]
                placeholders = ",".join("?" * len(chunk))
                filter_sql, filter_params = self._edge_type_filter_sql(
                    "edge_type", types
                )
                recursive_filter_sql, recursive_filter_params = (
                    self._edge_type_filter_sql("o.edge_type", types)
                )
                async with conn.execute(
                    f"""WITH RECURSIVE
                        oriented(src, dst, edge_type) AS (
                            SELECT src_obs, dst_obs, edge_type FROM obs_edges
                            UNION ALL
                            SELECT dst_obs, src_obs, edge_type FROM obs_edges
                            WHERE edge_type = 'related'
                        ),
                        reach(obs_id, depth) AS (
                            SELECT dst, 1 FROM oriented
                            WHERE src IN ({placeholders}){filter_sql}
                            UNION
                            SELECT o.dst, r.depth + 1
                            FROM oriented o JOIN reach r ON o.src = r.obs_id
                            WHERE r.depth < ?{recursive_filter_sql}
                        )
                        SELECT DISTINCT obs_id FROM reach""",
                    (
                        *chunk,
                        *filter_params,
                        hops,
                        *recursive_filter_params,
                    ),
                ) as cur:
                    rows = await cur.fetchall()
                for row in rows:
                    obs_id = int(row[0])
                    if obs_id not in seed_set and obs_id not in seen:
                        seen.add(obs_id)
                        expanded.append(obs_id)
            return expanded
        except Exception as exc:
            raise StorageError(f"expand_obs_ids failed: {exc}") from exc

    # ── Stats ─────────────────────────────────────────────────────────────────

    async def get_stats(self) -> dict:
        conn = await self._ensure_init()
        async with conn.execute("SELECT COUNT(*) FROM observations") as cur:
            obs_count = (await cur.fetchone())[0]
        async with conn.execute("SELECT COUNT(*) FROM entity_metadata") as cur:
            entity_count = (await cur.fetchone())[0]
        async with conn.execute("SELECT COUNT(*) FROM sessions") as cur:
            session_count = (await cur.fetchone())[0]
        db_size = self._path.stat().st_size if self._path.exists() else 0
        return {
            "obs_count": obs_count,
            "entity_count": entity_count,
            "session_count": session_count,
            "db_size_mb": round(db_size / (1024 * 1024), 2),
        }

    # ── Summaries ─────────────────────────────────────────────────────────────

    async def write_summary(
        self,
        session_id: int,
        content: str,
        obs_ids_compressed: list[int],
    ) -> int:
        content = PrivacyFilter.strip(content)
        if not content:
            raise StorageError("Refusing to persist empty or entirely private summary")
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                async with conn.execute(
                    """INSERT INTO summaries (session_id, content, obs_ids_compressed)
                       VALUES (?, ?, ?)""",
                    (session_id, content, json.dumps(obs_ids_compressed)),
                ) as cur:
                    row_id = cur.lastrowid
                await conn.commit()
                return row_id
            except Exception as exc:
                raise StorageError(f"write_summary failed: {exc}") from exc

    async def get_recent_observations(
        self, session_id: int, limit: int = 50
    ) -> list[dict]:
        conn = await self._ensure_init()
        now = time.time()
        async with conn.execute(
            """SELECT * FROM observations WHERE session_id = ? AND """
            + self._active_clause()
            + """
               ORDER BY created_at DESC LIMIT ?""",
            (session_id, now, now, now, limit),
        ) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in reversed(rows)]

    async def retract_observation(self, obs_id: int, reason: str | None = None) -> bool:
        """Mark an observation retracted and store a non-retrievable audit reason."""
        conn = await self._ensure_init()
        async with self._write_lock:
            try:
                await conn.execute("BEGIN")
                async with conn.execute(
                    "SELECT session_id, status FROM observations WHERE id = ?",
                    (obs_id,),
                ) as cur:
                    row = await cur.fetchone()
                if not row:
                    await conn.rollback()
                    return False
                session_id, status = row[0], row[1]
                if status == "retracted":
                    # Idempotency signal: nothing changed, and crucially no
                    # duplicate retraction_audit row is written.
                    await conn.rollback()
                    return False
                await conn.execute(
                    "UPDATE observations SET status = 'retracted' WHERE id = ?",
                    (obs_id,),
                )
                await conn.execute(
                    "DELETE FROM content_fts WHERE obs_id = ?", (obs_id,)
                )
                if session_id is not None:
                    await conn.execute(
                        "UPDATE sessions SET summary = NULL WHERE id = ?", (session_id,)
                    )
                    await conn.execute(
                        "DELETE FROM summaries WHERE session_id = ?", (session_id,)
                    )
                if reason:
                    await conn.execute(
                        "INSERT INTO retraction_audit (obs_id, reason) VALUES (?, ?)",
                        (obs_id, reason),
                    )
                await conn.commit()
                return True
            except Exception as exc:
                await conn.rollback()
                raise StorageError(f"retract_observation failed: {exc}") from exc

    async def get_recent_observations_by_age(
        self, days: int = 7, limit: int = 500
    ) -> list[dict]:
        """Return recent observations newest first for local insight tools."""
        conn = await self._ensure_init()
        since = time.time() - max(days, 1) * 86400
        now = time.time()
        async with conn.execute(
            """SELECT * FROM observations
               WHERE created_at >= ? AND """
            + self._active_clause()
            + """
               ORDER BY created_at DESC LIMIT ?""",
            (since, now, now, now, limit),
        ) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _ensure_init(self) -> aiosqlite.Connection:
        if self._conn is None:
            await self.init()
        assert self._conn is not None
        return self._conn


async def backup_database_file(source_path: Path, target_path: Path) -> Path:
    """Write a consistent online-backup snapshot of a SQLite database file.

    This uses dedicated short-lived connections, so it is suitable for the CLI
    when no long-lived :class:`DatabaseManager` exists. SQLite's backup API
    produces a transactionally consistent copy that includes committed data
    still resident in the source database's WAL.
    """
    source_path = Path(source_path)
    target_path = Path(target_path)
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    if target_path.resolve() == source_path.resolve():
        raise ValueError("backup target must differ from the source database path")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    source = await aiosqlite.connect(source_path)
    try:
        target = await aiosqlite.connect(target_path)
        try:
            await source.backup(target)
        finally:
            await target.close()
    finally:
        await source.close()
    return target_path
