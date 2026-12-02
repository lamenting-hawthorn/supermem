"""VaultIndexer — walks the markdown vault, populates SQLite graph/FTS/vectors.

Also starts a watchdog file-watcher that re-indexes changed files live
without restarting the MCP server.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import re
from pathlib import Path
from typing import TYPE_CHECKING

from supermem.config import SUPERMEM_MAX_OBS_CHARS, SUPERMEM_VAULT_PATH
from supermem.errors import VaultIndexError
from supermem.logging import get_logger
from supermem.privacy import PrivacyFilter
from supermem.core.vector_store import VECTOR_SOURCE_KIND_SOURCE

if TYPE_CHECKING:
    from supermem.core.graph_store import GraphStore
    from supermem.core.vector_store import VectorStore
    from supermem.storage.database import DatabaseManager

log = get_logger(__name__)

_WIKILINK_RE = re.compile(r"\[\[([^\[\]|#]+?)(?:[|#][^\[\]]*)?\]\]")

# Reserved internal vector namespaces: leading-slash (canonical observation
# keys) or URI-scheme-shaped names. After the as_posix root fix these are
# structurally impossible from real vault paths, so this validation is an
# assertion-level guard against direct API misuse, not user-facing rejection.
_RESERVED_ENTITY_NAME_RE = re.compile(r"^(?:/|[A-Za-z][A-Za-z0-9+.-]*://)")


def is_reserved_entity_name(name: str) -> bool:
    return _RESERVED_ENTITY_NAME_RE.match(name) is not None


class VaultIndexer:
    """
    Indexes markdown files from the vault into SQLite (entity_metadata, entity
    graph edges, and FTS5) and, when available, the configured vector backend
    (semantic chunks).

    Call walk() for a full re-index at startup.
    Call start_watcher() to begin live file-change monitoring.
    """

    def __init__(
        self,
        db: "DatabaseManager",
        graph: "GraphStore",
        vector: VectorStore | None = None,
        vault_path: Path | None = None,
    ):
        self._db = db
        self._graph = graph
        self._vector = vector
        self._vault = vault_path or SUPERMEM_VAULT_PATH

    # ── Public API ────────────────────────────────────────────────────────────

    async def walk(self, *, force: bool = False) -> int:
        """Full re-index of the vault. Returns count of files indexed.

        Vector ingestion is deferred and batched across the whole walk:
        per-file ``to_thread`` embed calls dominate bulk indexing time, so
        chunk jobs are collected per file and flushed through
        ``upsert_many`` in one batched pass. Single-file ``index_file``
        (file-watcher path) keeps inline ingestion.

        ``force=True`` bypasses mtime dirty-skipping for an explicit rebuild.
        Normal walks also bypass it when the available vector cache is empty:
        ``vectors.db`` is derived state, so deleting it must be repairable even
        though authoritative entity metadata still says the files are clean.
        """
        force = force or await self._vector_cache_empty()
        md_files = list(self._vault.rglob("*.md"))
        count = 0
        vec_jobs: list[tuple[str, str, int]] = []
        for path in md_files:
            try:
                job = await self._index_file_core(path, force=force)
                count += 1
                if job is not None:
                    vec_jobs.append(job)
            except Exception as exc:
                log.warning("vault_index_file_failed", path=str(path), error=str(exc))
        await self._ingest_vectors_batch(vec_jobs)
        await self._reconcile_deleted()
        log.info("vault_walk_complete", files=count, vault=str(self._vault))
        return count

    async def index_file(self, path: Path) -> None:
        """Index one markdown file: entity metadata, graph edges, FTS, vectors."""
        job = await self._index_file_core(path)
        if job is not None:
            entity_name, clean_content, obs_id = job
            await self._ingest_vectors(entity_name, clean_content, obs_id)

    async def _vector_cache_empty(self) -> bool:
        """Best-effort emptiness probe for the optional derived vector cache."""
        if self._vector is None or not self._vector.available:
            return False
        try:
            return not await self._vector.has_any_source_vectors()
        except Exception as exc:
            # An unreadable cache cannot vouch for completeness; fail toward
            # rebuilding. Vector ingestion itself remains best-effort below.
            log.warning("vault_vector_probe_failed", error=str(exc))
            return True

    async def _index_file_core(
        self, path: Path, *, force: bool = False
    ) -> tuple[str, str, int] | None:
        """Index a file into metadata/graph/FTS and return the pending vector
        job ``(entity_name, clean_content, obs_id)`` — or None when skipped."""
        # Skip if file hasn't changed since last index (compare mtime vs last_indexed)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        entity_name = self._path_to_entity_name(path)
        if is_reserved_entity_name(entity_name):
            log.warning(
                "vault_reserved_entity_skipped",
                entity=entity_name,
                path=str(path),
            )
            raise VaultIndexError(
                f"entity name {entity_name!r} collides with the reserved "
                "internal vector namespace; rename the file"
            )
        last_indexed = await self._db.get_entity_last_indexed(entity_name)
        if not force and last_indexed is not None and mtime <= last_indexed:
            return None

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise VaultIndexError(f"Cannot read {path}: {exc}") from exc

        clean_content = self._strip_private(content)
        links = self._extract_wikilinks(clean_content)

        if self._graph is not None and self._graph.available:
            await self._graph.incremental_update(
                entity_name=entity_name,
                new_targets=links,
            )

        # Index file content as an observation for FTS search. source_id is the
        # entity's URI so supersede_by_source can mark stale revisions inactive.
        # Vector chunks below intentionally use the full clean content; this cap
        # bounds only the FTS/observation representation.
        observation_content = clean_content
        if len(clean_content) > SUPERMEM_MAX_OBS_CHARS:
            log.warning(
                "vault_observation_truncated",
                entity=entity_name,
                original_chars=len(clean_content),
                max_obs_chars=SUPERMEM_MAX_OBS_CHARS,
            )
            observation_content = clean_content[:SUPERMEM_MAX_OBS_CHARS]
        obs_id = await self._db.write_observation(
            content=f"[entity:{entity_name}]\n{observation_content}",
            obs_type="entity_content",
            source_id=entity_name,
            observed_at=mtime or None,
        )
        # Only the newest revision stays active (stale-revision bug, SF-4).
        await self._db.supersede_by_source(entity_name, exclude_id=obs_id)

        await self._db.upsert_entity(
            name=entity_name,
            file_path=str(path),
            wikilink_count=len(links),
        )

        return entity_name, clean_content, obs_id

    async def on_deleted(self, path: Path, entity_name: str | None = None) -> None:
        """Handle deletion of a vault file across all stores. Idempotent.

        Supersedes any active ``entity_content`` observations for the source,
        removes its ``entity_metadata`` row, removes entity-graph edges, and
        deletes the source vectors. Each step degrades gracefully.
        """
        name = entity_name or self._path_to_entity_name(path)
        log.info("vault_file_deleted", path=str(path), entity=name)

        try:
            await self._db.supersede_by_source(name)
        except Exception as exc:
            log.warning("vault_delete_supersede_failed", entity=name, error=str(exc))

        await self._remove_entity_metadata(name)

        if self._vector is not None and self._vector.available:
            if is_reserved_entity_name(name):
                # Fail closed: a reserved name cannot be a legitimately indexed
                # vault entity post-validation, so its vector rows are either
                # memory-owned observation rows or pre-fix ambiguous rows —
                # never delete them through the vault path.
                log.warning("vault_reserved_entity_vector_delete_skipped", entity=name)
            else:
                try:
                    await self._vector.delete_by_source(name)
                except Exception as exc:
                    log.warning(
                        "vault_delete_vector_failed", entity=name, error=str(exc)
                    )

    async def index_file_list(self, paths: list[Path]) -> None:
        """Batch index a list of paths (instance async method for connectors)."""
        for path in paths:
            if path.suffix == ".md" and path.exists():
                try:
                    await self.index_file(path)
                except Exception as exc:
                    log.warning("index_path_failed", path=str(path), error=str(exc))

    # ── Deletion / reconciliation ────────────────────────────────────────────

    async def _reconcile_deleted(self) -> None:
        """Remove stale store state for entity_metadata rows whose file is gone."""
        try:
            rows = await self._db.list_entity_metadata()
        except Exception as exc:
            log.warning("vault_reconcile_query_failed", error=str(exc))
            return
        for row in rows:
            if not Path(row["file_path"]).exists():
                await self.on_deleted(Path(row["file_path"]), entity_name=row["name"])

    async def _remove_entity_metadata(self, entity_name: str) -> None:
        """Delete entity metadata and graph edges through the storage owner."""
        try:
            await self._db.delete_entity_cascade(entity_name)
        except Exception as exc:
            log.warning(
                "vault_entity_metadata_delete_failed",
                entity=entity_name,
                error=str(exc),
            )

    # ── Vector ingestion (best-effort, never raises) ─────────────────────────

    async def _ingest_vectors_batch(self, jobs: list[tuple[str, str, int]]) -> None:
        """Batched vector ingest for a full walk: chunk every file, then one
        ``upsert_many`` call. Backends with native batching (sqlite-vec) embed
        in large batches instead of paying per-file call overhead; simpler
        backends loop internally. Either way one failing item must not discard
        the rest of the batch — that isolation is owned by the backend."""
        if self._vector is None or not self._vector.available or not jobs:
            return
        items: list[tuple[list[str], int | None, str | None, str]] = []
        for entity_name, clean_content, obs_id in jobs:
            try:
                chunks = self._chunk_text(clean_content)
            except Exception as exc:
                log.warning(
                    "vault_vector_chunk_failed", entity=entity_name, error=str(exc)
                )
                continue
            if chunks:
                items.append(
                    (
                        [c["text"] for c in chunks],
                        obs_id,
                        entity_name,
                        VECTOR_SOURCE_KIND_SOURCE,
                    )
                )
            else:
                # A note edited down to zero indexable chunks must not keep
                # its previous revision's vectors in the cache.
                try:
                    await self._vector.delete_by_source(entity_name)
                except Exception as exc:
                    log.warning(
                        "vault_vector_empty_cleanup_failed",
                        entity=entity_name,
                        error=str(exc),
                    )
        if items:
            await self._vector.upsert_many(items)

    async def _ingest_vectors(
        self, entity_name: str, clean_content: str, obs_id: int
    ) -> None:
        """Embed and store the file content as chunks in the vector store."""
        if self._vector is None or not self._vector.available:
            return
        try:
            chunks = self._chunk_text(clean_content)
            if not chunks:
                try:
                    await self._vector.delete_by_source(entity_name)
                except Exception as exc:
                    log.warning(
                        "vault_vector_empty_cleanup_failed",
                        entity=entity_name,
                        error=str(exc),
                    )
                return
            if chunks:
                await self._vector.upsert_chunks(
                    chunks=[c["text"] for c in chunks],
                    source_uri=entity_name,
                    obs_id=obs_id,
                    source_kind=VECTOR_SOURCE_KIND_SOURCE,
                )
        except Exception as exc:
            log.warning(
                "vault_vector_ingest_failed", entity=entity_name, error=str(exc)
            )

    # Sentence-boundary chunking targets (~300 tokens ≈ 1200 chars) with a
    # small tail overlap between consecutive chunks.
    CHUNK_TARGET_CHARS = 1200
    CHUNK_MAX_SENTENCE_CHARS = 2000
    CHUNK_OVERLAP_CHARS = 120

    @classmethod
    def _split_sentences(cls, text: str) -> list[tuple[int, int]]:
        """Split into (start, end) sentence spans on terminators, newlines and
        markdown headings. Deterministic; offsets are absolute into text."""
        spans: list[tuple[int, int]] = []
        start = 0
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            at_heading = ch == "#" and (i == 0 or text[i - 1] == "\n")
            if at_heading:
                if i > start:
                    spans.append((start, i))
                start = i
                j = text.find("\n", i)
                i = n if j == -1 else j + 1
                spans.append((start, min(i, n)))
                start = i
                continue
            if ch in ".!?" and (i + 1 >= n or text[i + 1] in " \n\t"):
                j = i + 1
                while j < n and text[j] in "\"')]}":
                    j += 1
                spans.append((start, j))
                i = j
                while i < n and text[i] in " \t":
                    i += 1
                start = i
                continue
            if ch == "\n" and i + 1 < n and text[i + 1] == "\n":
                if i > start:
                    spans.append((start, i))
                start = i + 2
                i = start
                continue
            if ch == "\n":
                spans.append((start, i))
                start = i + 1
                i = start
                continue
            i += 1
        if start < n:
            spans.append((start, n))
        return [(s, e) for s, e in spans if text[s:e].strip()]

    @classmethod
    def _chunk_text(
        cls,
        text: str,
        target_chars: int | None = None,
    ) -> list[dict]:
        """Sentence-boundary chunks with absolute offsets for span citations.

        Returns [{"text": str, "start": int, "end": int}]. Consecutive chunks
        re-include trailing sentences of the previous chunk (~10% overlap) so a
        sentence near a cut stays retrievable from both sides. Deterministic.
        """
        target = target_chars or cls.CHUNK_TARGET_CHARS
        text = text.strip()
        if not text:
            return []
        spans = cls._split_sentences(text)

        chunks: list[dict] = []
        cur: list[tuple[int, int]] = []
        prev_spans: list[tuple[int, int]] = []

        def flush() -> None:
            nonlocal cur, prev_spans
            if not cur:
                return
            start, end = cur[0][0], cur[-1][1]
            chunks.append({"text": text[start:end], "start": start, "end": end})
            prev_spans = cur
            cur = []

        for s, e in spans:
            sent_len = e - s
            if sent_len > cls.CHUNK_MAX_SENTENCE_CHARS:
                # Hard-split an oversized single sentence; no overlap here.
                flush()
                pos = s
                while pos < e:
                    piece_end = min(pos + cls.CHUNK_MAX_SENTENCE_CHARS, e)
                    chunks.append(
                        {"text": text[pos:piece_end], "start": pos, "end": piece_end}
                    )
                    pos = piece_end
                continue

            if cur and (cur[-1][1] - cur[0][0]) + sent_len > target:
                flush()
                # Re-include trailing sentences of the previous chunk.
                total = 0
                for ps, pe in reversed(prev_spans):
                    if total + (pe - ps) > cls.CHUNK_OVERLAP_CHARS:
                        break
                    cur.insert(0, (ps, pe))
                    total += pe - ps

            cur.append((s, e))

        flush()
        return chunks

    def start_watcher(self) -> None:
        """
        Start a watchdog observer for live vault file changes.
        Runs in a daemon thread — stops automatically when main process exits.
        """
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer
        except ImportError:
            log.warning(
                "watchdog_unavailable",
                hint="Install with: uv add 'supermem-core[storage]'",
            )
            return

        indexer = self
        # Capture the running loop here (before spawning the daemon thread) so
        # the handler can use it safely — asyncio.get_event_loop() is deprecated
        # in Python 3.10+ when called from a non-async context in another thread.
        loop = asyncio.get_running_loop()

        def _log_failure(fut: "concurrent.futures.Future") -> None:
            """Surface exceptions from fire-and-forget watcher tasks."""
            try:
                fut.result()
            except Exception as exc:
                log.warning("watcher_task_failed", error=str(exc))

        class _Handler(FileSystemEventHandler):  # type: ignore[misc]
            def on_modified(self, event) -> None:  # type: ignore[override]
                self._handle(event)

            def on_created(self, event) -> None:  # type: ignore[override]
                self._handle(event)

            def on_deleted(self, event) -> None:  # type: ignore[override]
                self._handle_deleted(event)

            def _handle(self, event) -> None:
                if event.is_directory:
                    return
                p = Path(str(event.src_path))
                if p.suffix != ".md":
                    return
                log.info("vault_file_changed", path=str(p))
                try:
                    fut = asyncio.run_coroutine_threadsafe(indexer.index_file(p), loop)
                    fut.add_done_callback(_log_failure)
                except Exception as exc:
                    log.warning("watcher_index_failed", path=str(p), error=str(exc))

            def _handle_deleted(self, event) -> None:
                if event.is_directory:
                    return
                p = Path(str(event.src_path))
                if p.suffix != ".md":
                    return
                log.info("vault_file_deleted", path=str(p))
                try:
                    fut = asyncio.run_coroutine_threadsafe(indexer.on_deleted(p), loop)
                    fut.add_done_callback(_log_failure)
                except Exception as exc:
                    log.warning("watcher_delete_failed", path=str(p), error=str(exc))

        observer = Observer()
        observer.schedule(_Handler(), str(self._vault), recursive=True)
        observer.daemon = True
        observer.start()
        log.info("vault_watcher_started", vault=str(self._vault))

    # ── Static / class helpers ────────────────────────────────────────────────

    @staticmethod
    def _extract_wikilinks(content: str) -> list[str]:
        return _WIKILINK_RE.findall(content)

    @staticmethod
    def _strip_private(content: str) -> str:
        return PrivacyFilter.strip(content)

    def _path_to_entity_name(self, path: Path) -> str:
        try:
            rel = path.relative_to(self._vault)
            # as_posix() is the correct cross-platform normalization: on
            # Windows it converts real path separators to '/'; on POSIX a
            # backslash is an ordinary filename character and is preserved.
            # A relative vault path therefore cannot produce a leading '/'
            # or '//' — the reserved internal namespaces are unrepresentable
            # without rejecting any user files.
            return rel.with_suffix("").as_posix()
        except ValueError:
            return path.stem

    @classmethod
    def index_paths(cls, paths: list[Path]) -> None:  # type: ignore[misc]
        """
        Sync class-level entry point used by the memory connectors.
        Creates temporary storage instances for the index run.
        """
        from supermem.storage.database import DatabaseManager
        from supermem.storage.graph import SqliteGraphStore

        async def _run() -> None:
            async with DatabaseManager() as db:
                graph = SqliteGraphStore(db)
                graph.init()
                indexer = cls(db=db, graph=graph)
                await indexer.index_file_list(paths)

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(_run(), loop).result(timeout=30)
            else:
                asyncio.run(_run())
        except Exception as exc:
            log.warning("vault_index_paths_failed", error=str(exc))
