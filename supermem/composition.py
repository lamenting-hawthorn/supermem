"""Canonical composition of the memory stores and retrieval stack.

Single owner of construction order, degradation policy, and cross-store
operations for the storage substrate shared by the MCP server and the
Worker HTTP API:

- database initialisation is critical — failure propagates;
- graph state shares the database lifecycle; vector initialisation degrades gracefully;
- the hybrid retriever is wired from the same instances;
- retraction is a cross-store operation: lifecycle status in SQLite first,
  vector cleanup after, and vector failure never undoes a retraction.

Composition roots (MCP server, Worker) destructure the result; they must
not re-implement the wiring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from supermem.capture.fact_extractor import FactExtractor, invoke_fact_extractor
from supermem.capture.preference_extractor import (
    PreferenceExtractor,
    extract_preferences,
)
from supermem.capture.relative_dates import resolve_relative_dates
from supermem.config import (
    SUPERMEM_DB_PATH,
    auto_related_edges_enabled_from_env,
    canonicalize_storage_path,
    exact_dedup_enabled_from_env,
    fact_extraction_enabled_from_env,
    preference_extraction_enabled_from_env,
    resolve_relative_dates_enabled_from_env,
    semantic_dedup_enabled_from_env,
)
from supermem.core.graph_store import GraphStore
from supermem.core.vector_store import (
    VECTOR_SOURCE_KIND_OBSERVATION,
    VectorStore,
    observation_source_uri,
)
from supermem.logging import get_logger
from supermem.privacy import PrivacyFilter
from supermem.retrieval.hybrid import HybridRetriever
from supermem.storage.database import DatabaseManager, normalized_content_hash
from supermem.storage.graph import SqliteGraphStore
from supermem.storage.vector_factory import create_vector_manager

log = get_logger(__name__)


@dataclass
class MemoryStores:
    """The wired storage substrate: stores plus their fused retriever."""

    db: DatabaseManager
    graph: GraphStore
    vector: VectorStore | None
    retriever: HybridRetriever
    fact_extractor: FactExtractor | None = None

    async def retract_observation(self, obs_id: int, reason: str | None = None) -> bool:
        """Retract an observation across every store.

        Lifecycle status is authoritative in SQLite; vector cleanup is
        best-effort and its failure never undoes the retraction. Returns
        False when no such observation exists — vector cleanup is skipped
        in that case.
        """
        retracted = await self.db.retract_observation(obs_id, reason=reason)
        if retracted and self.vector is not None:
            try:
                await self.vector.delete_obs(obs_id)
            except Exception as exc:
                log.warning(
                    "retract_vector_delete_failed", obs_id=obs_id, error=str(exc)
                )
        return retracted

    async def write_observation_with_revision(
        self,
        content: str,
        *,
        slot_key: str | None = None,
        replaces_obs_id: int | None = None,
        expected_obs_id: int | None = None,
        conflict_threshold: float = 0.82,
        session_id: int | None = None,
        tool_name: str = "supermem_remember",
        obs_type: str = "observation",
        source_id: str | None = None,
        observed_at: float | None = None,
        confidence: float = 1.0,
        trust_level: str = "agent",
        sensitivity: str = "normal",
    ) -> dict[str, Any]:
        """Write an atomic belief revision and best-effort vector synchronization.

        SQLite is authoritative. Near-duplicate surfacing and vector cleanup are
        advisory/best-effort: a vector backend failure never rolls back a
        committed supersession.
        """
        content = PrivacyFilter.strip(content)
        # The session-timestamp lookup costs one SELECT; skip it entirely when
        # neither consumer (date resolution, fact extraction) is enabled so
        # OFF truly means OFF on the hot write path.
        reference_ts: float | None = None
        if (
            resolve_relative_dates_enabled_from_env()
            or fact_extraction_enabled_from_env()
            or preference_extraction_enabled_from_env()
        ):
            reference_ts = await self.db.reference_timestamp_for_write(
                session_id=session_id,
                observed_at=observed_at,
            )
        if resolve_relative_dates_enabled_from_env():
            # Resolve before vector search/upsert so all representations carry
            # the same grounded text. Database writes repeat the transform as a
            # safety net for direct capture/watcher callers; it is idempotent.
            content = resolve_relative_dates(content, reference_ts)

        exact_hash = normalized_content_hash(content)
        # Exact dedup applies only to plain captures: revision writes carrying
        # replaces_obs_id/expected_obs_id/slot_key must always execute their
        # CAS/supersession semantics, even if the content duplicates an active
        # row elsewhere. The in-transaction recheck in write_belief_update is
        # gated identically.
        exact_dedup = (
            exact_dedup_enabled_from_env()
            and replaces_obs_id is None
            and expected_obs_id is None
            and slot_key is None
        )
        if exact_dedup:
            duplicate = await self.db.find_active_observation_by_normalized_hash(
                exact_hash, obs_type=obs_type
            )
            if duplicate is not None:
                log.debug("exact_write_dedup", obs_id=duplicate["id"])
                return {
                    "obs_id": int(duplicate["id"]),
                    "superseded_ids": [],
                    "conflict_candidates": [],
                    "exact_duplicate": True,
                    "semantic_duplicate_of": None,
                    "fact_ids": [],
                }

        conflict_candidates: list[dict[str, Any]] = []
        related_candidates: list[tuple[int, float]] = []
        auto_related = auto_related_edges_enabled_from_env()
        semantic_dedup = (
            semantic_dedup_enabled_from_env()
            and replaces_obs_id is None
            and expected_obs_id is None
        )
        semantic_target: dict[str, Any] | None = None
        if self.vector is not None and self.vector.available:
            try:
                # This existing conflict scan is also the one and only vector
                # search used for auto-related linking; no extra retrieval is
                # introduced on the write path.
                vector_hits = await self.vector.search(content, limit=5)
                candidate_ids = [oid for oid, _dist in vector_hits]
                active_ids = set(await self.db.active_obs_ids(candidate_ids))
                rows_by_id = {
                    int(row["id"]): row
                    for row in await self.db.get_observations(list(active_ids))
                }
                seen_candidates: set[int] = set()
                seen_related: set[int] = set()
                for hit_index, (oid, dist) in enumerate(vector_hits):
                    similarity = 1.0 - float(dist)
                    row = rows_by_id.get(oid)
                    candidate_active = oid in active_ids and row is not None
                    same_slot = bool(
                        slot_key is not None
                        and row is not None
                        and row.get("slot_key") == slot_key
                    )
                    row_slot = row.get("slot_key") if row is not None else None
                    # Conservative slot discipline: an explicit caller slot may
                    # only dedup into that same slot; unslotted writes may
                    # adopt whichever slot the near-duplicate already owns.
                    slot_compatible = slot_key is None or row_slot == slot_key
                    if (
                        semantic_dedup
                        and semantic_target is None
                        and candidate_active
                        and row is not None
                        and row.get("type") == obs_type
                        and not same_slot
                        and slot_compatible
                        and similarity >= 0.85
                    ):
                        semantic_target = row
                    if (
                        auto_related
                        and hit_index < 3
                        and candidate_active
                        and oid not in seen_related
                        and len(related_candidates) < 3
                        and float(dist) <= 0.55
                        and oid != replaces_obs_id
                        and not same_slot
                    ):
                        seen_related.add(oid)
                        related_candidates.append((oid, similarity))
                    if (
                        oid in seen_candidates
                        or not candidate_active
                        or row is None
                        or similarity < conflict_threshold
                        or oid == replaces_obs_id
                        or same_slot
                    ):
                        continue
                    seen_candidates.add(oid)
                    conflict_candidates.append(
                        {
                            "id": oid,
                            "content": row.get("content", ""),
                            "similarity": round(similarity, 4),
                            "slot_key": row.get("slot_key"),
                        }
                    )
            except Exception as exc:
                log.warning("belief_conflict_scan_failed", error=str(exc))

        semantic_duplicate_of: int | None = None
        if semantic_target is not None:
            semantic_duplicate_of = int(semantic_target["id"])
            target_slot = semantic_target.get("slot_key")
            if slot_key is None and target_slot:
                slot_key = str(target_slot)
            replaces_obs_id = semantic_duplicate_of
            conflict_candidates = [
                candidate
                for candidate in conflict_candidates
                if int(candidate["id"]) != semantic_duplicate_of
            ]
            related_candidates = [
                (oid, similarity)
                for oid, similarity in related_candidates
                if oid != semantic_duplicate_of
            ]

        new_id, superseded_ids = await self.db.write_belief_update(
            content,
            session_id=session_id,
            tool_name=tool_name,
            obs_type=obs_type,
            source_id=source_id,
            observed_at=observed_at,
            confidence=confidence,
            trust_level=trust_level,
            sensitivity=sensitivity,
            slot_key=slot_key,
            replaces_obs_id=replaces_obs_id,
            expected_obs_id=expected_obs_id,
            related_observations=related_candidates if auto_related else None,
            exact_dedup_normalized_hash=exact_hash if exact_dedup else None,
        )

        if self.vector is not None and self.vector.available:
            try:
                await self.vector.upsert_chunks(
                    [content],
                    obs_id=new_id,
                    source_kind=VECTOR_SOURCE_KIND_OBSERVATION,
                )
            except Exception as exc:
                log.warning(
                    "belief_vector_upsert_failed", obs_id=new_id, error=str(exc)
                )
            for superseded_id in superseded_ids:
                try:
                    await self.vector.delete_obs(superseded_id)
                except Exception as exc:
                    log.warning(
                        "belief_vector_delete_failed",
                        obs_id=superseded_id,
                        error=str(exc),
                    )

        fact_ids: list[int] = []
        if (
            fact_extraction_enabled_from_env()
            and self.fact_extractor is not None
            and obs_type == "observation"
        ):
            try:
                # reference_ts is guaranteed non-None here: the lazy lookup
                # above runs whenever fact extraction is enabled.
                assert reference_ts is not None
                facts = await invoke_fact_extractor(
                    self.fact_extractor, content, reference_ts
                )
            except Exception as exc:
                log.warning("fact_extraction_failed", obs_id=new_id, error=str(exc))
            else:
                for fact in facts:
                    try:
                        fact_result = await self.write_observation_with_revision(
                            fact.text,
                            slot_key=fact.slot_key,
                            session_id=session_id,
                            tool_name=tool_name,
                            obs_type=fact.obs_type,
                            source_id=str(new_id),
                            observed_at=(
                                fact.observed_at
                                if fact.observed_at is not None
                                else reference_ts
                            ),
                            confidence=confidence,
                            trust_level=trust_level,
                            sensitivity=sensitivity,
                        )
                        fact_ids.append(int(fact_result["obs_id"]))
                    except Exception as exc:
                        log.warning("fact_write_failed", obs_id=new_id, error=str(exc))

        if (
            preference_extraction_enabled_from_env()
            and obs_type == "observation"
            and not (
                fact_extraction_enabled_from_env()
                and isinstance(self.fact_extractor, PreferenceExtractor)
            )
        ):
            try:
                assert reference_ts is not None
                prefs = extract_preferences(content, reference_ts)
            except Exception as exc:
                log.warning(
                    "preference_extraction_failed", obs_id=new_id, error=str(exc)
                )
            else:
                for pref in prefs:
                    try:
                        pref_result = await self.write_observation_with_revision(
                            pref.text,
                            slot_key=pref.slot_key,
                            session_id=session_id,
                            tool_name=tool_name,
                            obs_type=pref.obs_type,
                            source_id=str(new_id),
                            observed_at=(
                                pref.observed_at
                                if pref.observed_at is not None
                                else reference_ts
                            ),
                            confidence=confidence,
                            trust_level=trust_level,
                            sensitivity=sensitivity,
                        )
                        fact_ids.append(int(pref_result["obs_id"]))
                    except Exception as exc:
                        log.warning(
                            "preference_write_failed", obs_id=new_id, error=str(exc)
                        )

        return {
            "obs_id": new_id,
            "superseded_ids": superseded_ids,
            "conflict_candidates": conflict_candidates,
            "exact_duplicate": False,
            "semantic_duplicate_of": semantic_duplicate_of,
            "fact_ids": fact_ids,
        }

    async def close(self) -> None:
        await self.db.close()


def _default_db_path() -> Path:
    """Canonicalized configured default database path for alias detection."""
    return canonicalize_storage_path(SUPERMEM_DB_PATH)


def _same_physical_file(a: Path, b: Path) -> bool:
    """Inode-level equality — catches case-only macOS aliases and hardlinks.

    Reliable here because ``db.init()`` has already created the file before
    the comparison runs.
    """
    try:
        return a.samefile(b)
    except OSError:
        return False


async def _reconcile_observation_vectors(
    db: DatabaseManager,
    vector: VectorStore | None,
) -> None:
    """Repair observation-kind vector rows against authoritative SQLite state.

    Set-difference reconciliation without watermarks: missing rows are
    (re)embedded, stale rows removed. Rows missing after a transient embedding
    failure stay missing, so repair retries on a later open. Never raises —
    derived-cache maintenance must not prevent opening the authoritative
    database. ``entity_content`` rows are excluded: their vectors are
    full-file-content embeddings owned by the vault ingestion pipeline
    (source-kind keyed by entity name), and obs-keyed replacement would
    clobber that representation.

    Snapshot order matters for cross-process safety: vector ids are read
    BEFORE active database ids. Composition commits the authoritative row
    before its vector upsert, so any vector id visible in the earlier
    snapshot already has a committed row visible in the later snapshot —
    a concurrent writer can cause redundant repair work but never deletion
    of a fresh row.
    """
    if vector is None or not vector.available:
        return
    indexed_ids_fn = getattr(vector, "indexed_observation_ids", None)
    if indexed_ids_fn is None:
        return
    try:
        indexed_ids = await indexed_ids_fn()
        active_ids = set(await db.list_vectorizable_observation_ids())

        stale = sorted(indexed_ids - active_ids)
        for obs_id in stale:
            try:
                await vector.delete_obs(obs_id)
            except Exception as exc:
                log.warning(
                    "observation_vector_stale_delete_failed",
                    obs_id=obs_id,
                    error=str(exc),
                )

        missing = sorted(active_ids - indexed_ids)
        batch_size = 128
        for offset in range(0, len(missing), batch_size):
            batch_ids = missing[offset : offset + batch_size]
            rows = await db.get_vectorizable_observations(batch_ids)
            items: list[tuple[list[str], int | None, str | None, str]] = [
                (
                    [row["content"]],
                    int(row["id"]),
                    observation_source_uri(int(row["id"])),
                    VECTOR_SOURCE_KIND_OBSERVATION,
                )
                for row in rows
            ]
            if items:
                try:
                    await vector.upsert_many(items)
                except Exception as exc:
                    log.warning(
                        "observation_vector_backfill_failed",
                        batch_size=len(items),
                        error=str(exc),
                    )
        if missing:
            # Compensating recheck: a retraction landing after the active-id
            # snapshot but before repair writes would otherwise resurrect the
            # retracted plaintext in the derived cache. Re-read authoritative
            # state and delete rows written for ids no longer active. The
            # residual window (retraction after this recheck) is eventual-
            # consistency by design and closes on the next open; composition's
            # own retraction path deletes vectors synchronously.
            try:
                still_active = set(await db.list_vectorizable_observation_ids())
                resurrected = sorted(set(missing) - still_active)
                for obs_id in resurrected:
                    try:
                        await vector.delete_obs(obs_id)
                    except Exception as exc:
                        log.warning(
                            "observation_vector_compensate_failed",
                            obs_id=obs_id,
                            error=str(exc),
                        )
                if resurrected:
                    log.info(
                        "observation_vector_compensated_retraction_race",
                        count=len(resurrected),
                    )
            except Exception as exc:
                log.warning("observation_vector_recheck_failed", error=str(exc))
        if stale or missing:
            log.info(
                "observation_vector_reconciled",
                missing=len(missing),
                stale=len(stale),
            )
    except Exception as exc:
        log.warning("observation_vector_reconcile_failed", error=str(exc))


async def open_memory_stores(
    db_path: Path | None = None,
    *,
    fact_extractor: FactExtractor | None = None,
    vector_enabled: bool | None = None,
) -> MemoryStores:
    """Open the canonical store stack with consistent degradation policy.

    Database failure is critical and propagates. The entity graph shares the
    database lifecycle; vector failure is logged and degrades to None so a
    partial backend never prevents the memory system from serving. When
    ``db_path`` is explicit, the vector store derives beside it
    (``<full-name>.vectors.db``) so isolated databases never share vector state;
    the default path (``db_path=None``) keeps the configured global vectors
    location used by the MCP/Worker servers.
    """
    if db_path is not None and str(db_path) == ":memory:":
        raise ValueError(
            "open_memory_stores does not support ':memory:': the sqlite-vec "
            "backend opens per-operation connections, so an in-memory vector "
            "store cannot persist across operations. Use a temporary file path."
        )
    # Canonicalize once so relative paths survive later chdir() and symlink
    # aliases of one logical database converge on a single vector sidecar.
    if db_path is not None and str(db_path).lower().endswith(".vectors.db"):
        raise ValueError(
            "database names ending in '.vectors.db' are reserved for vector "
            "sidecar files; choose another name"
        )
    resolved_db = canonicalize_storage_path(db_path) if db_path is not None else None
    db = DatabaseManager(resolved_db)
    await db.init()

    try:
        graph = SqliteGraphStore(db)
        graph.init()

        # Injective sidecar derivation for distinct canonical non-default
        # databases: the full file name is embedded (``brain.db`` ->
        # ``brain.db.vectors.db``), mirroring SQLite's own ``-wal``/``-shm``
        # sidecar convention, so same-stem databases with different extensions
        # in one directory never share vector state. Opening the configured
        # default database explicitly (including through a case-only or
        # hardlink alias — detected physically after init created the file)
        # uses the configured global vectors path so SDK and MCP/Worker writes
        # to the same authoritative database share one rebuildable cache.
        default_db = _default_db_path()
        is_default_alias = resolved_db is None or resolved_db == default_db
        if not is_default_alias and resolved_db is not None:
            is_default_alias = _same_physical_file(resolved_db, default_db)
        if is_default_alias:
            vectors_path = None
            owner_db = default_db
        else:
            assert resolved_db is not None  # non-default path requires explicit db
            vectors_path = resolved_db.parent / f"{resolved_db.name}.vectors.db"
            owner_db = resolved_db
        # Owner identity is physical (device+inode) once the db file exists:
        # case-variant spellings on case-insensitive filesystems and hardlink
        # aliases of one database converge instead of invalidating each
        # other's cache. sqlite itself cannot serve one WAL database through
        # concurrent hardlink names safely, so hardlink convergence here is
        # best-effort identity, not a supported multi-name workload.
        try:
            st = owner_db.stat()
            owner_db = f"{st.st_dev}:{st.st_ino}"  # type: ignore[assignment]
        except OSError:
            pass
        vector = create_vector_manager(
            db_path=vectors_path, enabled=vector_enabled, owner_db_path=owner_db
        )
        try:
            vector.init()
        except Exception as exc:
            log.warning("vector_init_failed", error=str(exc))
            vector = None

        await _reconcile_observation_vectors(db, vector)

        retriever = HybridRetriever(db=db, graph=graph, vector=vector)
    except Exception:
        await db.close()
        raise
    return MemoryStores(
        db=db,
        graph=graph,
        vector=vector,
        retriever=retriever,
        fact_extractor=fact_extractor,
    )
