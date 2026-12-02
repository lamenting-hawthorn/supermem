"""SqliteVecManager — default vector store backed by the sqlite-vec extension.

Stores embeddings in a ``vec0`` virtual table inside a dedicated
``vectors.db`` beside the main supermem.db (a separate file keeps the
authoritative lifecycle DB lean). This file is a rebuildable derived cache, not
part of the authoritative backup contract. Chunk texts live in a plain
``chunks`` table and are joined back by rowid, so vectors and texts never
duplicate storage in the vec table.

Concurrency / extension loading: sqlite-vec is loaded per connection via
``enable_load_extension`` + ``load_extension(sqlite_vec.loadable_path())``.
aiosqlite can proxy those calls, but to keep semantics explicit and avoid
cross-thread connection reuse every operation opens a short-lived sync
sqlite3 connection inside ``asyncio.to_thread``. This trades negligible
connect overhead for simple, correct threading (each connection is created,
used, and closed on the same worker thread) while keeping the public API
fully async — matching ChromaManager's surface.

Distances are cosine distance (1 − cosine similarity, lower = closer),
computed with ``vec_distance_cosine`` so semantics match the legacy Chroma
backend's ``hnsw:space=cosine``.
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from supermem.config import (
    SUPERMEM_VECTOR,
    SUPERMEM_VECTOR_MAX_DISTANCE,
    canonicalize_storage_path,
)
from supermem.core.vector_store import (
    VECTOR_SOURCE_KIND_OBSERVATION,
    validate_vector_write,
)
from supermem.logging import get_logger
from supermem.storage.embedding import (
    format_identity,
    get_embedder,
    identity_matches,
    parse_stored_identity,
)

log = get_logger(__name__)

_IDENTITY_KEY = "embedding_identity"
_DIM_KEY = "embedding_dim"
_SCHEMA_VERSION_KEY = "vector_schema_version"
# v2 adds the source_kind discriminator: observation rows replace/delete by
# obs_id, source rows by (kind, source_uri), and the vault namespace can never
# masquerade as memory-owned rows. v1/unversioned caches are invalidated on
# open — rows carry no database identity and may be cross-contaminated, so no
# in-place migration can partition them safely; the cache is rebuildable.
_SCHEMA_VERSION = "2"
# Canonical path of the authoritative database this cache serves, or "unknown"
# for pre-ownership rows. A mismatch means the rows belong to another database
# and the cache must be invalidated rather than trusted.
_OWNER_KEY = "owner_db"

_INODE_TOKEN_PREFIX = "inode:"


def _resolve_owner_identity(owner_db_path: Path | str | None) -> str:
    """Uniform ownership identity across all construction surfaces.

    Every surface — composition or direct construction — resolves the same
    way, so opening one logical database through different APIs converges:

    - an existing database file resolves to its physical ``inode:<dev>:<ino>``
      token, which converges case-variant spellings on case-insensitive
      filesystems and any hardlink spelling of one file;
    - a not-yet-created path falls back to its canonical string form;
    - strings already in token form pass through (tests, re-stamping);
    - no owner at all is the explicit ``"unknown"`` sentinel, which opts out
      of enforcement entirely (direct test/benchmark constructions).
    """
    if owner_db_path is None:
        return "unknown"
    raw = str(owner_db_path)
    if re.fullmatch(r"inode:\d+:\d+", raw):
        return raw
    try:
        st = Path(raw).stat()
        return f"{_INODE_TOKEN_PREFIX}{st.st_dev}:{st.st_ino}"
    except OSError:
        return str(canonicalize_storage_path(owner_db_path))


def _default_vectors_db_path() -> Path:
    """vectors.db lives beside the main supermem.db (single backup dir)."""
    from supermem.config import SUPERMEM_VECTORS_PATH

    return Path(SUPERMEM_VECTORS_PATH)


def _extension_loadable_path() -> str:
    """Path sqlite-vec's loadable extension actually lives at.

    ``sqlite_vec.loadable_path()`` returns ``<pkg>/vec0``; on macOS the file
    is shipped as ``vec0.dylib`` (SQLite's loader appends the platform
    suffix itself). Pick the existing artifact so the pre-flight check in
    :meth:`SqliteVecManager.init` does not reject a perfectly loadable path.
    """
    import sqlite_vec

    base = sqlite_vec.loadable_path()
    for candidate in (base, f"{base}.dylib", f"{base}.so", f"{base}.dll"):
        if Path(candidate).exists():
            return str(candidate)
    return str(base)


class VectorDimMismatchError(ValueError):
    """Raised when a write carries vectors of a dimension different from
    the one the existing store was created with."""


class SqliteVecManager:
    """Optional sqlite-vec vector store; same public surface as ChromaManager.

    Disabled by default (SUPERMEM_VECTOR=false); while disabled the embedder
    is never resolved, so construction performs no provider I/O or model
    load/download. Additionally requires an embedding provider: unlike Chroma
    there is no built-in embedder, so with no fastembed install and no
    local-endpoint configured the manager reports available=False.
    """

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        embedder: tuple[dict[str, Any], Any] | None = None,
        enabled: bool | None = None,
        owner_db_path: Path | None = None,
    ):
        raw_path = db_path if db_path is not None else _default_vectors_db_path()
        # Canonicalize at capture time: literal-tilde/relative spellings freeze
        # into one absolute target here, so per-operation connections can never
        # diverge across later chdir() calls.
        self._path = canonicalize_storage_path(raw_path)
        self._owner_identity = _resolve_owner_identity(owner_db_path)
        # Construction-time resolution: explicit param wins, otherwise the
        # module-global flag (which tests patch per-module before construction).
        self._enabled = enabled if enabled is not None else SUPERMEM_VECTOR
        if embedder is not None:
            identity, fn = embedder
            self._active_identity: dict[str, Any] | None = dict(identity)
            self._embed_fn: Callable[[Any], list[list[float]]] | None = fn
        elif self._enabled:
            self._active_identity, self._embed_fn = get_embedder() or (None, None)
        else:
            # Tier disabled: skip embedder resolution entirely so construction
            # never triggers provider I/O or a local model download.
            self._active_identity, self._embed_fn = None, None
        # Contextual and standard embedders produce incompatible vectors even
        # at identical provider/model/dim, so the encoding mode is part of the
        # embedding identity: swapping kinds on an existing store triggers the
        # same mismatch warning as swapping models. The key is only present
        # for contextual embedders — absence is the standard encoding, so
        # pre-upgrade stores (written without the key) do not false-mismatch.
        if (
            self._active_identity is not None
            and self._embed_fn is not None
            and getattr(self._embed_fn, "embed_documents", None)
        ):
            self._active_identity["contextual"] = True
        self._ext_path: str | None = None
        self._initialized = False
        self._stored_identity: dict[str, Any] | None = None
        self._stored_dim: int | None = None
        self._lock = threading.Lock()

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def init(self) -> None:
        """Import/verify the extension, create the meta schema, read any
        persisted embedding identity. Never raises.

        Disabled managers are pure no-ops: opening a database with the vector
        tier off must not even create the sidecar file.
        """
        if not self._enabled:
            return
        try:
            self._ext_path = _extension_loadable_path()
        except Exception as exc:
            log.warning(
                "sqlite_vec_unavailable",
                error=str(exc),
                hint="Install with: uv add sqlite-vec",
            )
            return

        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._connection() as conn:
                # BEGIN IMMEDIATE takes the write lock up front and serializes
                # the whole inspect/invalidate/restamp sequence against any
                # concurrent opener (MCP+Worker first-start race). Without it
                # the DROPs autocommit independently and an interleaved peer
                # can recreate/write between them, leaving a permanently
                # partial schema. Explicit BEGIN works with the sqlite3
                # module because autocommit is off for the tx duration, so
                # the library's implicit DML begins become no-ops.
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS vec_meta("
                        "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                    )
                    self._invalidate_legacy_cache(conn)
                    row = conn.execute(
                        "SELECT value FROM vec_meta WHERE key=?", (_IDENTITY_KEY,)
                    ).fetchone()
                    dim_row = conn.execute(
                        "SELECT value FROM vec_meta WHERE key=?", (_DIM_KEY,)
                    ).fetchone()
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
            self._stored_identity = (
                parse_stored_identity(row[0]) if row is not None else None
            )
            try:
                self._stored_dim = int(dim_row[0]) if dim_row is not None else None
            except (TypeError, ValueError):
                self._stored_dim = None
            self._initialized = True
            log.info(
                "sqlite_vec_init",
                path=str(self._path),
                stored_identity=(
                    format_identity(self._stored_identity)
                    if self._stored_identity
                    else None
                ),
            )
            if (
                self._enabled
                and self._stored_identity is not None
                and not identity_matches(self._stored_identity, self.active_identity)
            ):
                log.warning(
                    "embedding_identity_mismatch",
                    stored=format_identity(self._stored_identity),
                    active=format_identity(self.active_identity or {}),
                )
        except Exception as exc:
            log.warning("sqlite_vec_init_failed", path=str(self._path), error=str(exc))
            self._initialized = False

    @property
    def available(self) -> bool:
        return bool(self._enabled and self._initialized and self._embed_fn is not None)

    @property
    def active_identity(self) -> dict[str, Any]:
        """Identity of the embedder this manager would embed with."""
        return dict(self._active_identity) if self._active_identity else {}

    def embedding_identity(self) -> dict[str, Any]:
        """Identity of the embedder that produced the stored vectors.

        Reads the persisted vec_meta record (which includes ``dim`` once the
        first write happened); before that, reports the resolved active
        identity.
        """
        if self._stored_identity is not None:
            return dict(self._stored_identity)
        return self.active_identity

    @staticmethod
    def embedding_matches(
        identity_a: dict[str, Any] | None,
        identity_b: dict[str, Any] | None,
    ) -> bool:
        return identity_matches(identity_a, identity_b)

    # ── Connection handling ──────────────────────────────────────────────────

    def _invalidate_legacy_cache(self, conn: sqlite3.Connection) -> None:
        """Drop v1/unversioned or foreign-owned vector tables; stamp v2 + owner.

        Two independent invalidation triggers:
        - schema version missing/not v2: v1 rows are untrusted derived state —
          they carry no database identity (cross-database sharing was possible
          pre-canonicalization) and their ``obs://`` keys are ambiguous with
          adversarial vault entity names, so no in-place migration can
          partition them safely;
        - owner mismatch: this cache file belongs to a different authoritative
          database (shared/reused vector paths), so its rows can never serve
          this database correctly.

        Runs only when the vector tier is enabled — a disabled inspection open
        must never destroy a cache it cannot rebuild. Callers must invoke this
        inside a ``BEGIN IMMEDIATE`` transaction (``init()`` does): the write
        lock is held for the entire inspect/drop/restamp sequence, so
        concurrent first-opens (the MCP+Worker pair shares the default
        stores) serialize into redundant no-op invalidations rather than
        interleaving into a partial schema. Rebuild happens through the vault
        reindex plus observation-vector reconciliation.
        """
        if not self._enabled:
            return
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name IN ('chunks', 'vec_chunks')"
            )
        }
        meta_rows = dict(conn.execute("SELECT key, value FROM vec_meta").fetchall())
        version = meta_rows.get(_SCHEMA_VERSION_KEY)
        owner = meta_rows.get(_OWNER_KEY)
        owner_mismatch = (
            tables
            and self._owner_identity != "unknown"
            and owner != self._owner_identity
        )
        if tables and (version != _SCHEMA_VERSION or owner_mismatch):
            reason = (
                "v1_source_namespace_ambiguous"
                if version != _SCHEMA_VERSION
                else "owner_database_mismatch"
            )
            conn.execute("DROP TABLE IF EXISTS vec_chunks")
            conn.execute("DROP TABLE IF EXISTS chunks")
            conn.execute("DELETE FROM vec_meta")
            log.warning(
                "sqlite_vec_cache_invalidated",
                path=str(self._path),
                reason=reason,
            )
        conn.execute(
            "INSERT OR REPLACE INTO vec_meta(key, value) VALUES (?, ?)",
            (_SCHEMA_VERSION_KEY, _SCHEMA_VERSION),
        )
        if self._owner_identity != "unknown":
            conn.execute(
                "INSERT OR REPLACE INTO vec_meta(key, value) VALUES (?, ?)",
                (_OWNER_KEY, self._owner_identity),
            )

    def _new_connection(self) -> sqlite3.Connection:
        """Open a fresh connection with the sqlite-vec extension loaded.

        Short-lived by design: created, used, and closed on the same
        ``asyncio.to_thread`` worker thread (see module docstring).
        """
        if self._ext_path is None:
            raise RuntimeError("init() must succeed before touching vectors.db")
        # 30s busy timeout: first-open invalidation or a large
        # reconciliation write in a peer process holds the write lock
        # briefly; the 5s default degraded concurrent MCP/Worker starts
        # to no-vector operation for the process lifetime.
        conn = sqlite3.connect(str(self._path), timeout=30)
        try:
            conn.enable_load_extension(True)
            conn.load_extension(self._ext_path)
            conn.enable_load_extension(False)
        except Exception:
            conn.close()
            raise
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._new_connection()
        try:
            yield conn
        finally:
            conn.close()

    def _restamp_identity(self, conn: sqlite3.Connection) -> None:
        """Re-stamp schema version + owner — idempotent, safe inside any write tx."""
        conn.execute(
            "CREATE TABLE IF NOT EXISTS vec_meta(key TEXT PRIMARY KEY, value TEXT)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO vec_meta(key, value) VALUES (?, ?)",
            (_SCHEMA_VERSION_KEY, _SCHEMA_VERSION),
        )
        if self._owner_identity != "unknown":
            conn.execute(
                "INSERT OR REPLACE INTO vec_meta(key, value) VALUES (?, ?)",
                (_OWNER_KEY, self._owner_identity),
            )

    def _owner_matches(self, conn: sqlite3.Connection) -> bool:
        """Fail-closed per-write ownership re-check (fix: init-only enforcement).

        An already-initialized manager whose cache was taken over by another
        database must stop writing — losing rebuildable vector rows is correct,
        contaminating a foreign cache is not. Unknown-owner managers (direct
        test/benchmark constructions) skip enforcement entirely.
        """
        if self._owner_identity == "unknown":
            return True
        try:
            row = conn.execute(
                "SELECT value FROM vec_meta WHERE key=?", (_OWNER_KEY,)
            ).fetchone()
        except sqlite3.OperationalError:
            return True  # meta table absent pre-schema — nothing to defend yet
        if row is None:
            return True  # unstamped cache: init-time invalidation handles adoption
        return row[0] == self._owner_identity

    def _ensure_schema(self, conn: sqlite3.Connection, dim: int) -> None:
        """Create vec_chunks/chunks on first write; enforce stored dim."""
        # vectors.db is a rebuildable cache and may be deleted while this
        # manager remains initialized. Recreate even the metadata schema on
        # the next write instead of depending on init-time state in that file.
        conn.execute(
            "CREATE TABLE IF NOT EXISTS vec_meta("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        table_rows = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name IN ('chunks', 'vec_chunks')"
            )
        }
        # Self-healing invariant: the pair exists atomically or not at all.
        # A partial pair (a crash or pre-fix concurrent-invalidation race
        # dropped one table) can never serve correctly — chunks rows reference
        # vec_chunks rowids — so drop the remainder and rebuild below. The
        # cache is derived; reconciliation repopulates it.
        if len(table_rows) == 1:
            log.warning(
                "sqlite_vec_partial_schema_rebuilt",
                path=str(self._path),
                surviving=next(iter(table_rows)),
            )
            conn.execute("DROP TABLE IF EXISTS vec_chunks")
            conn.execute("DROP TABLE IF EXISTS chunks")
            table_rows = set()
        if table_rows:
            # Shape validation: table names alone prove nothing — a corrupted
            # or downgrade-left cache can carry pre-v2 chunks columns (no
            # source_kind) while meta falsely claims v2. The cache is derived
            # and meant to self-heal, so wrong-shape pairs rebuild.
            chunk_cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}
            required = {"source_uri", "source_kind", "obs_id", "vec_rowid", "text"}
            if not required.issubset(chunk_cols):
                log.warning(
                    "sqlite_vec_wrong_shape_rebuilt",
                    path=str(self._path),
                    missing=sorted(required - chunk_cols),
                )
                conn.execute("DROP TABLE IF EXISTS vec_chunks")
                conn.execute("DROP TABLE IF EXISTS chunks")
                table_rows = set()
        if table_rows:
            if self._stored_dim is not None and self._stored_dim != dim:
                raise VectorDimMismatchError(
                    f"vector store at {self._path} has dim={self._stored_dim}, "
                    f"got {dim}"
                )
            return
        conn.execute(
            f"CREATE VIRTUAL TABLE vec_chunks USING vec0("
            f"embedding float[{dim}], "
            f"+source_uri TEXT, +source_kind TEXT, +obs_id INT, +chunk_index INT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks("
            "id INTEGER PRIMARY KEY, "
            "source_uri TEXT NOT NULL, "
            "source_kind TEXT NOT NULL CHECK ("
            "source_kind IN ('source', 'observation')), "
            "obs_id INT, "
            "chunk_index INT NOT NULL, "
            "text TEXT NOT NULL, "
            "vec_rowid INTEGER NOT NULL)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_source_kind_uri "
            "ON chunks(source_kind, source_uri)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_obs_id ON chunks(obs_id)")
        identity_with_dim = dict(self._active_identity or {})
        identity_with_dim["dim"] = dim
        conn.executemany(
            "INSERT OR REPLACE INTO vec_meta(key, value) VALUES (?, ?)",
            [
                (_IDENTITY_KEY, format_identity(identity_with_dim)),
                (_DIM_KEY, str(dim)),
            ],
        )
        self._stored_identity = identity_with_dim
        self._stored_dim = dim
        log.info("sqlite_vec_store_created", path=str(self._path), dim=dim)

    @staticmethod
    def _replace_source_rows(
        conn: sqlite3.Connection,
        chunks: list[str],
        vectors: list[list[float]],
        obs_id: int | None,
        source_uri: str,
        source_kind: str,
    ) -> None:
        import sqlite_vec

        # Observation rows replace structurally by obs_id — globally unique,
        # database-owned, and never attacker-influenceable; this also retires
        # any stale duplicate representations of the same observation. Source
        # rows replace by (kind, source_uri): vault files need the stable
        # entity key because each revision writes a fresh entity_content id.
        if source_kind == VECTOR_SOURCE_KIND_OBSERVATION and obs_id is not None:
            # Scoped to observation kind: vault entity_content rows share the
            # global obs_id space as source-kind rows, and re-upserting a
            # memory observation must never clobber a vault file's vectors.
            # (delete_obs stays unscoped — lifecycle retraction must remove
            # every representation of the retracted id.)
            old_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT vec_rowid FROM chunks "
                    "WHERE obs_id=? AND source_kind='observation'",
                    (obs_id,),
                )
            ]
            conn.executemany(
                "DELETE FROM vec_chunks WHERE rowid=?",
                [(vid,) for vid in old_ids],
            )
            conn.execute(
                "DELETE FROM chunks WHERE obs_id=? AND source_kind='observation'",
                (obs_id,),
            )
        else:
            old_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT vec_rowid FROM chunks "
                    "WHERE source_kind=? AND source_uri=?",
                    (source_kind, source_uri),
                )
            ]
            conn.executemany(
                "DELETE FROM vec_chunks WHERE rowid=?",
                [(vid,) for vid in old_ids],
            )
            conn.execute(
                "DELETE FROM chunks WHERE source_kind=? AND source_uri=?",
                (source_kind, source_uri),
            )
        for i, (text, vec) in enumerate(zip(chunks, vectors)):
            cur = conn.execute(
                "INSERT INTO vec_chunks(source_uri, source_kind, obs_id,"
                " chunk_index, embedding) VALUES (?, ?, ?, ?, ?)",
                (
                    source_uri,
                    source_kind,
                    obs_id,
                    i,
                    sqlite_vec.serialize_float32(vec),
                ),
            )
            conn.execute(
                "INSERT INTO chunks(source_uri, source_kind, obs_id,"
                " chunk_index, text, vec_rowid) VALUES (?, ?, ?, ?, ?, ?)",
                (source_uri, source_kind, obs_id, i, text, cur.lastrowid),
            )

    def _write_batch_sync(
        self,
        batch: list[tuple[list[str], list[list[float]], int | None, str, str]],
    ) -> None:
        first_dim = len(batch[0][1][0])
        for _chunks, vectors, _obs_id, _source_uri, _kind in batch:
            if any(len(vector) != first_dim for vector in vectors):
                raise VectorDimMismatchError("inconsistent vector dims within batch")
        with self._lock, self._connection() as conn:
            try:
                # BEGIN IMMEDIATE serializes this write against invalidation
                # (also BEGIN IMMEDIATE): the owner re-check and the writes it
                # guards are one atomic unit — a takeover either completed
                # before this transaction began (visible to the check) or
                # waits for it to commit.
                conn.execute("BEGIN IMMEDIATE")
                if not self._owner_matches(conn):
                    log.warning(
                        "sqlite_vec_write_refused_foreign_cache",
                        path=str(self._path),
                    )
                    conn.rollback()
                    return
                self._ensure_schema(conn, first_dim)
                self._restamp_identity(conn)
                for chunks, vectors, obs_id, source_uri, source_kind in batch:
                    self._replace_source_rows(
                        conn, chunks, vectors, obs_id, source_uri, source_kind
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def _write_sync(
        self,
        chunks: list[str],
        vectors: list[list[float]],
        obs_id: int | None,
        source_uri: str,
        source_kind: str,
    ) -> None:
        self._write_batch_sync([(chunks, vectors, obs_id, source_uri, source_kind)])

    # ── Public API (mirrors ChromaManager) ───────────────────────────────────

    async def upsert_chunks(
        self,
        chunks: list[str],
        *,
        obs_id: int,
        source_uri: str | None = None,
        source_kind: str,
    ) -> None:
        """Embed and store text chunks for one observation or source document.

        ``source_kind`` is caller-declared, never inferred. Re-upserting an
        observation replaces its observation-kind rows by obs_id; re-upserting
        a source replaces its rows by ``(source_kind, source_uri)`` — both
        atomically. Contract validation errors are programmer errors and
        propagate; raises :class:`VectorDimMismatchError` (a ValueError) when
        the store was created with a different embedding dimension; other
        failures are logged and swallowed for graceful degradation.
        """
        if not self.available or not chunks:
            return
        assert self._embed_fn is not None
        # Contract validation happens before the degradation guard: a missing
        # or namespace-violating write key is a programmer error, not a
        # transient backend failure, and must propagate loudly.
        canonical_uri = validate_vector_write(obs_id, source_uri, source_kind)
        try:
            embed_documents = getattr(self._embed_fn, "embed_documents", None)
            if callable(embed_documents):
                # Single-file ingestion is one document: route through the
                # contextual path so watcher/connector writes are encoded with
                # the same per-document context as bulk upsert_many ingestion
                # instead of mixing non-contextual vectors into the store.
                grouped = await asyncio.to_thread(embed_documents, [list(chunks)])
                if len(grouped) != 1 or len(grouped[0]) != len(chunks):
                    raise ValueError(
                        "embed_documents returned a shape misaligned with its input"
                    )
                vectors = list(grouped[0])
            else:
                vectors = await asyncio.to_thread(self._embed_fn, list(chunks))
            await asyncio.to_thread(
                self._write_sync,
                list(chunks),
                vectors,
                obs_id,
                canonical_uri,
                source_kind,
            )
        except VectorDimMismatchError:
            raise
        except Exception as exc:
            log.warning(
                "sqlite_vec_upsert_failed",
                obs_id=obs_id,
                source_uri=canonical_uri,
                error=str(exc),
            )

    async def _embed_flat_batches(self, flat: list[str]) -> list[list[float] | None]:
        """Standard flattened embedding path: consecutive 64-chunk windows over
        the flattened input. Per-sub-batch failure isolation: a transient embed
        error (rate limit, connection reset) drops only that batch's chunks —
        a single failure must not discard the entire ingest."""
        assert self._embed_fn is not None
        vectors: list[list[float] | None] = [None] * len(flat)
        for i in range(0, len(flat), 64):
            try:
                batch = await asyncio.to_thread(self._embed_fn, flat[i : i + 64])
                vectors[i : i + 64] = batch
            except VectorDimMismatchError:
                raise
            except Exception as exc:
                log.warning(
                    "sqlite_vec_embed_batch_failed", batch=i // 64, error=str(exc)
                )
        return vectors

    async def _embed_contextual_batches(
        self,
        embed_documents: Callable[[list[list[str]]], list[list[list[float]]]],
        spans: list[tuple[int, int, int | None, str, str]],
        flat: list[str],
    ) -> list[list[float] | None]:
        """Contextual embedding path: chunks grouped per document.

        Each ``upsert_many`` item is one source document's chunk list, so the
        span boundaries are the document grouping. Consecutive documents are
        batched under the same 64-chunk budget as the flat path, but a
        document is never split across batches — splitting would encode the
        pieces as unrelated documents and destroy the cross-chunk context
        these embedders exist to capture. Failure isolation mirrors the flat
        path: a failed batch drops only its own documents' chunks.
        """
        vectors: list[list[float] | None] = [None] * len(flat)
        groups: list[list[int]] = []
        cur: list[int] = []
        cur_chunks = 0
        for idx, (start, end, _obs_id, _source_uri, _kind) in enumerate(spans):
            n = end - start
            if cur and cur_chunks + n > 64:
                groups.append(cur)
                cur, cur_chunks = [], 0
            cur.append(idx)
            cur_chunks += n
        if cur:
            groups.append(cur)

        for batch_no, group in enumerate(groups):
            docs = [flat[spans[i][0] : spans[i][1]] for i in group]
            try:
                doc_vectors = await asyncio.to_thread(embed_documents, docs)
                if len(doc_vectors) != len(docs) or any(
                    len(dv) != len(doc) for dv, doc in zip(doc_vectors, docs)
                ):
                    raise ValueError(
                        "embed_documents returned a shape misaligned with its input"
                    )
            except VectorDimMismatchError:
                raise
            except Exception as exc:
                log.warning(
                    "sqlite_vec_embed_batch_failed", batch=batch_no, error=str(exc)
                )
                continue
            for i, dv in zip(group, doc_vectors):
                start, end = spans[i][0], spans[i][1]
                vectors[start:end] = list(dv)
        return vectors

    async def upsert_many(
        self, items: list[tuple[list[str], int | None, str | None, str]]
    ) -> None:
        """Bulk variant of ``upsert_chunks`` for vault-scale ingestion.

        ``items`` are ``(chunks, obs_id, source_uri, source_kind)`` tuples,
        one per source document; kind is caller-declared, never inferred. Standard embedders receive the flattened chunk list in
        batches so bulk indexing amortizes model forward-pass setup instead of
        paying per-file call overhead; embedders exposing the optional
        ``embed_documents`` capability instead receive chunks grouped per
        document. Per-source replacement then runs inside one SQLite
        transaction.
        """
        if not self.available:
            return
        assert self._embed_fn is not None
        flat: list[str] = []
        spans: list[tuple[int, int, int | None, str, str]] = []
        for chunks, obs_id, source_uri, source_kind in items:
            if not chunks:
                continue
            # Same contract as upsert_chunks: invalid write keys are
            # programmer errors and propagate rather than silently dropping
            # the document.
            canonical_uri = validate_vector_write(obs_id, source_uri, source_kind)
            start = len(flat)
            flat.extend(chunks)
            spans.append((start, len(flat), obs_id, canonical_uri, source_kind))
        if not flat:
            return
        embed_documents = getattr(self._embed_fn, "embed_documents", None)
        if callable(embed_documents):
            vectors = await self._embed_contextual_batches(embed_documents, spans, flat)
        else:
            vectors = await self._embed_flat_batches(flat)
        n_failed = sum(1 for v in vectors if v is None)
        if n_failed:
            log.warning("sqlite_vec_embed_partial", dropped=n_failed, total=len(flat))
        ready_batch: list[tuple[list[str], list[list[float]], int | None, str, str]] = (
            []
        )
        for start, end, obs_id, source_uri, source_kind in spans:
            sub = vectors[start:end]
            if not sub or any(v is None for v in sub):
                continue  # span touched a failed batch — skip, don't write
            ready_batch.append(
                (
                    flat[start:end],
                    [v for v in sub if v is not None],
                    obs_id,
                    source_uri,
                    source_kind,
                )
            )
        if not ready_batch:
            return
        try:
            await asyncio.to_thread(self._write_batch_sync, ready_batch)
        except VectorDimMismatchError:
            raise
        except Exception as exc:
            log.warning("sqlite_vec_upsert_many_failed", error=str(exc))

    async def search(
        self,
        query: str,
        limit: int = 10,
        *,
        max_distance: float | None = None,
    ) -> list[tuple[int, float]]:
        """KNN search → ``(obs_id, cosine_distance)`` ranked best-first.

        One result per observation (best chunk wins). Cosine distance is
        computed via ``vec_distance_cosine`` (lower = closer), matching the
        legacy Chroma backend's cosine space. Hits worse than
        ``max_distance`` are dropped — KNN otherwise always returns top-k
        nearest rows, even for out-of-scope queries. ``None`` reads the
        SUPERMEM_VECTOR_MAX_DISTANCE config (0.55 default for the default
        embedder); pass ``float("inf")`` to bypass the floor for a single call.
        """
        if not self.available:
            return []
        assert self._embed_fn is not None
        cutoff = SUPERMEM_VECTOR_MAX_DISTANCE if max_distance is None else max_distance
        # Asymmetric retrieval: providers that distinguish query vs passage
        # embeddings (fastembed's query_embed applies the model's retrieval
        # prefix, e.g. BGE) must embed queries on the query path.
        embed_query = getattr(self._embed_fn, "query_embed", self._embed_fn)
        try:
            qvecs = await asyncio.to_thread(embed_query, [query])
            return await asyncio.to_thread(self._search_sync, qvecs[0], limit, cutoff)
        except Exception as exc:
            log.warning("sqlite_vec_search_failed", error=str(exc))
            return []

    def _search_sync(
        self, qvec: list[float], limit: int, max_distance: float | None
    ) -> list[tuple[int, float]]:
        import sqlite_vec

        fetch_k = max(int(limit), 1)
        if max_distance is not None:
            # Over-fetch: obs-level dedup + the distance floor can still
            # yield up to `limit` rows.
            fetch_k = max(fetch_k * 3, 10)
        with self._lock, self._connection() as conn:
            # Reads enforce the same ownership boundary as writes, atomically:
            # the owner check and the KNN query run inside one explicit
            # transaction. In rollback-journal mode (this database's mode) the
            # first SELECT acquires a SHARED lock that blocks any writer's
            # commit until commit/rollback, so a takeover either committed
            # before the transaction began (visible to the check) or cannot
            # land between check and query. Without this the check is a
            # point-in-time TOCTOU probe and a stale manager can resolve
            # foreign vector rows into its own numeric observation ids — the
            # cross-database contamination class ownership exists to prevent.
            # Fail closed as degraded (FTS-only) recall.
            conn.execute("BEGIN")
            try:
                exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
                ).fetchone()
                if not exists:
                    conn.commit()
                    return []
                if not self._owner_matches(conn):
                    log.warning(
                        "sqlite_vec_search_refused_foreign_cache",
                        path=str(self._path),
                    )
                    conn.commit()
                    return []
                rows = conn.execute(
                    "SELECT c.obs_id, vec_distance_cosine(v.embedding, ?) AS dist "
                    "FROM vec_chunks v JOIN chunks c ON c.vec_rowid = v.rowid "
                    "WHERE v.embedding MATCH ? AND k = ? ORDER BY dist",
                    (
                        sqlite_vec.serialize_float32(qvec),
                        sqlite_vec.serialize_float32(qvec),
                        fetch_k,
                    ),
                ).fetchall()
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        out: list[tuple[int, float]] = []
        seen: set[int] = set()
        for oid, dist in rows:
            if max_distance is not None and float(dist) > max_distance:
                # Rows are distance-ordered — everything after is worse.
                break
            if oid is None or int(oid) in seen:
                continue
            seen.add(int(oid))
            out.append((int(oid), float(dist)))
            if len(out) >= int(limit):
                break
        return out

    async def has_any_vectors(self) -> bool:
        """Whether any chunks remain in the derived vector cache."""
        if not self.available:
            return False
        try:
            return await asyncio.to_thread(self._has_any_vectors_sync)
        except Exception as exc:
            # A deleted/corrupt cache is empty for indexing purposes. The next
            # write recreates the schema; search already degrades to no hits.
            log.warning("sqlite_vec_probe_failed", error=str(exc))
            return False

    def _has_any_vectors_sync(self) -> bool:
        with self._lock, self._connection() as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
            ).fetchone()
            if not exists:
                return False
            # Ownership covers introspection too: a foreign cache's contents
            # are not this database's business — fail closed to empty, which
            # fails toward rebuild attempts the write path then refuses.
            if not self._owner_matches(conn):
                return False
            return conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is not None

    async def has_any_source_vectors(self) -> bool:
        """Whether any source-document (non-observation) chunks exist."""
        if not self.available:
            return False
        try:
            return await asyncio.to_thread(self._has_any_source_vectors_sync)
        except Exception as exc:
            log.warning("sqlite_vec_probe_failed", error=str(exc))
            return False

    def _has_any_source_vectors_sync(self) -> bool:
        with self._lock, self._connection() as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
            ).fetchone()
            if not exists:
                return False
            # Ownership covers introspection too: a foreign cache's contents
            # are not this database's business — fail closed to empty, which
            # fails toward rebuild attempts the write path then refuses.
            if not self._owner_matches(conn):
                return False
            return (
                conn.execute(
                    "SELECT 1 FROM chunks WHERE source_kind='source' LIMIT 1"
                ).fetchone()
                is not None
            )

    async def indexed_observation_ids(self) -> set[int]:
        """Observation ids currently present as observation-kind vector rows.

        Fails toward rebuild: probe failure reports an empty set so
        reconciliation rewrites rather than skips repair.
        """
        if not self.available:
            return set()
        try:
            return await asyncio.to_thread(self._indexed_observation_ids_sync)
        except Exception as exc:
            log.warning("sqlite_vec_probe_failed", error=str(exc))
            return set()

    def _indexed_observation_ids_sync(self) -> set[int]:
        with self._lock, self._connection() as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
            ).fetchone()
            if not exists:
                return set()
            # Ownership covers introspection too: a foreign cache's contents
            # are not this database's business — fail closed to empty, which
            # fails toward rebuild attempts the write path then refuses.
            if not self._owner_matches(conn):
                return set()
            return {
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT obs_id FROM chunks "
                    "WHERE source_kind='observation' AND obs_id IS NOT NULL"
                )
            }

    async def delete_by_source(self, source_uri: str) -> None:
        """Remove source-document vectors + chunk rows whose source_uri matches.

        Scoped to ``source_kind='source'``: vault-controlled entity names can
        never delete memory-owned observation rows, even if a legacy or
        adversarial entity name resembles the internal observation namespace.
        """
        await self._delete_sync("source", source_uri)

    async def delete_obs(self, obs_id: int) -> None:
        """Remove all vectors + chunk rows whose obs_id matches.

        Deliberately unqualified by kind: obs ids are globally unique in the
        authoritative database, and lifecycle retraction must cover both the
        observation and any vault/entity representation of the same id.
        """
        await self._delete_sync("obs", obs_id)

    async def _delete_sync(self, scope: str, value: Any) -> None:
        if not self.available:
            return
        try:
            await asyncio.to_thread(self._delete_impl, scope, value)
        except Exception as exc:
            log.warning("sqlite_vec_delete_failed", scope=scope, error=str(exc))

    def _delete_impl(self, scope: str, value: Any) -> None:
        if scope == "obs":
            where = "obs_id=?"
            params: tuple[Any, ...] = (value,)
        else:
            where = "source_kind='source' AND source_uri=?"
            params = (value,)
        with self._lock, self._connection() as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                # Deletes are writes to the derived cache: a stale pre-takeover
                # manager must not destroy the foreign owner's rebuildable
                # recall state. Fail closed, same as writes.
                if not self._owner_matches(conn):
                    log.warning(
                        "sqlite_vec_delete_refused_foreign_cache",
                        path=str(self._path),
                        scope=scope,
                    )
                    conn.rollback()
                    return
                ids = [
                    r[0]
                    for r in conn.execute(
                        f"SELECT vec_rowid FROM chunks WHERE {where}", params
                    )
                ]
                conn.executemany(
                    "DELETE FROM vec_chunks WHERE rowid=?", [(vid,) for vid in ids]
                )
                conn.execute(f"DELETE FROM chunks WHERE {where}", params)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
