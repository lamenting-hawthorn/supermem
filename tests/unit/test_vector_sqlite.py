"""Unit tests for the sqlite-vec vector backend (SqliteVecManager).

All tests use a deterministic FAKE embedder injected via the constructor —
no real embeddings, no network, no model downloads.
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

import pytest

import supermem.storage.vector_sqlite as vector_sqlite_mod
from supermem.storage.vector_sqlite import SqliteVecManager, VectorDimMismatchError

pytest.importorskip("sqlite_vec", reason="sqlite-vec not installed")

try:
    import fastembed  # noqa: F401

    HAS_FASTEMBED = True
except ImportError:
    HAS_FASTEMBED = False


DIM = 4
# Unit-ish basis vectors → cosine distances are exactly 0 or 1.
_VOCAB: dict[str, list[float]] = {
    "camera": [1.0, 0.0, 0.0, 0.0],
    "sony": [0.0, 1.0, 0.0, 0.0],
    "trip": [0.0, 0.0, 1.0, 0.0],
    "tokyo": [0.0, 0.0, 0.0, 1.0],
}


class FakeEmbedder:
    """Deterministic token-bag embedder over a fixed vocabulary."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim

    def __call__(self, input: Any) -> list[list[float]]:  # noqa: A002
        out: list[list[float]] = []
        for doc in input:
            acc = [0.0] * self.dim
            for tok in str(doc).lower().split():
                vec = _VOCAB.get(tok)
                if vec:
                    for j in range(min(self.dim, len(vec))):
                        acc[j] += vec[j]
            out.append(acc)
        return out


IDENTITY = {"provider": "fake", "model": "fake-model"}


def make_manager(path: Path, dim: int = DIM) -> SqliteVecManager:
    return SqliteVecManager(
        db_path=path,
        embedder=(dict(IDENTITY), FakeEmbedder(dim=dim)),
    )


def test_vector_max_distance_default_is_generous_bge_recall_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from supermem.config import vector_max_distance_from_env

    monkeypatch.delenv("SUPERMEM_VECTOR_MAX_DISTANCE", raising=False)
    assert vector_max_distance_from_env() == 0.55
    monkeypatch.setenv("SUPERMEM_VECTOR_MAX_DISTANCE", "not-a-float")
    assert vector_max_distance_from_env() == 0.55
    monkeypatch.setenv("SUPERMEM_VECTOR_MAX_DISTANCE", "off")
    assert vector_max_distance_from_env() is None


def test_benchmark_max_distance_override_patches_config_and_vector_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import supermem.config as config_mod
    from benchmarks.adapters.supermem_hybrid import (
        _apply_bench_max_distance_override,
    )

    # Register restoration of both module-bound copies before the helper mutates
    # them; the override is process-local benchmark state by design.
    monkeypatch.setattr(config_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", 0.55)
    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", 0.55)
    monkeypatch.setenv("SUPERMEM_BENCH_MAX_DISTANCE", "0.35")

    assert _apply_bench_max_distance_override() == pytest.approx(0.35)
    assert config_mod.SUPERMEM_VECTOR_MAX_DISTANCE == pytest.approx(0.35)
    assert vector_sqlite_mod.SUPERMEM_VECTOR_MAX_DISTANCE == pytest.approx(0.35)


@pytest.mark.asyncio
async def test_generous_floor_admits_weak_but_real_hit_dropped_by_035(
    enabled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A distance-0.48 hit survives the recall floor but not the old 0.35 floor."""

    class WeakHitEmbedder:
        dim = 2

        def __call__(self, input: Any) -> list[list[float]]:  # noqa: A002
            out: list[list[float]] = []
            for text in input:
                if text == "recall probe":
                    out.append([1.0, 0.0])
                elif text == "weakly related camera memory":
                    # Unit vector with cosine similarity 0.52 to the query:
                    # cosine distance 0.48, inside the generous recall band.
                    out.append([0.52, math.sqrt(1.0 - 0.52**2)])
                else:
                    out.append([0.0, 1.0])
            return out

    mgr = SqliteVecManager(
        db_path=tmp_path / "vectors.db",
        embedder=(dict(IDENTITY), WeakHitEmbedder()),
    )
    mgr.init()
    await mgr.upsert_chunks(
        ["weakly related camera memory"],
        obs_id=1,
        source_uri="weak.md",
        source_kind="source",
    )
    await mgr.upsert_chunks(
        ["orthogonal noise"], obs_id=2, source_uri="noise.md", source_kind="source"
    )

    hits = await mgr.search("recall probe", limit=5, max_distance=0.35)
    assert hits == []

    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", 0.55)
    hits = await mgr.search("recall probe", limit=5)
    assert [oid for oid, _dist in hits] == [1]
    assert hits[0][1] == pytest.approx(0.48, abs=1e-5)


def test_default_path_reads_mutable_config_at_construction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import supermem.config as config

    configured = tmp_path / "configured-vectors.db"
    monkeypatch.setattr(config, "SUPERMEM_VECTORS_PATH", configured)
    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR", False)

    assert SqliteVecManager()._path == configured


@pytest.fixture
def enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR", True)


def raw_rows(path: Path, sql: str, params: tuple = ()) -> list[tuple]:
    """Read the plain chunks table WITHOUT loading the extension."""
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


# ── Rebuildability of the derived cache ──────────────────────────────────────


@pytest.mark.asyncio
async def test_deleted_vectors_db_is_rebuilt_despite_clean_entity_metadata(
    enabled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting vectors.db must force regeneration even when file mtimes are clean."""
    from supermem.indexer.vault import VaultIndexer
    from supermem.storage.database import DatabaseManager
    from supermem.storage.graph import SqliteGraphStore

    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", None)
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Camera.md").write_text("# Camera\n\nA camera note for rebuild.")
    database = DatabaseManager(tmp_path / "supermem.db")
    await database.init()
    graph = SqliteGraphStore(database)
    graph.init()
    vector_path = tmp_path / "vectors.db"
    vector = make_manager(vector_path)
    vector.init()
    indexer = VaultIndexer(db=database, graph=graph, vector=vector, vault_path=vault)

    try:
        assert await indexer.walk() == 1
        assert await vector.has_any_vectors()
        first_hits = await vector.search("camera", limit=3)
        assert first_hits

        vector_path.unlink()
        assert await vector.has_any_vectors() is False

        # The file is unchanged and entity metadata still marks it clean; the
        # empty derived cache must nevertheless bypass that dirty-skip.
        assert await indexer.walk() == 1
        assert await vector.has_any_vectors()
        rebuilt_hits = await vector.search("camera", limit=3)
        assert rebuilt_hits
    finally:
        await database.close()


# ── Availability semantics ───────────────────────────────────────────────────


def test_unavailable_without_flag(tmp_path: Path) -> None:
    mgr = make_manager(tmp_path / "vectors.db")
    mgr.init()
    assert mgr.available is False
    assert mgr.active_identity["provider"] == "fake"


def test_disabled_flag_never_resolves_embedder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Flag off → construction skips get_embedder entirely.

    Resolving an embedder can trigger a local model download; that must not
    happen on the server startup path when the tier is disabled.
    """

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("get_embedder called while vector tier disabled")

    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR", False)
    monkeypatch.setattr(vector_sqlite_mod, "get_embedder", _boom)
    mgr = SqliteVecManager(db_path=tmp_path / "vectors.db")
    mgr.init()
    assert mgr.available is False
    assert mgr.active_identity == {}


@pytest.mark.skipif(
    HAS_FASTEMBED, reason="fastembed installed; default-provider path differs"
)
def test_no_provider_reports_unavailable(tmp_path: Path) -> None:
    """No injected embedder + no fastembed + no endpoint → honest unavailability."""
    import supermem.storage.embedding as embedding

    assert embedding.get_embedder("", "") is None
    mgr = SqliteVecManager(db_path=tmp_path / "vectors.db")
    mgr.init()
    assert mgr.available is False


# ── Upsert → search roundtrip ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_upsert_search_roundtrip_and_ordering(
    enabled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", None)
    db = tmp_path / "vectors.db"
    mgr = make_manager(db)
    mgr.init()
    assert mgr.available

    await mgr.upsert_chunks(
        ["camera"], obs_id=7, source_uri="a.md", source_kind="source"
    )
    await mgr.upsert_chunks(
        ["tokyo trip"], obs_id=8, source_uri="b.md", source_kind="source"
    )

    results = await mgr.search("camera", limit=5)
    assert [oid for oid, _ in results][0] == 7
    # Known vectors: query == chunk of obs 7 (distance 0), orthogonal to obs 8.
    dists = {oid: d for oid, d in results}
    assert dists[7] == pytest.approx(0.0, abs=1e-5)
    assert dists[8] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.asyncio
async def test_search_dedupes_obs_ids_best_chunk_wins(
    enabled: None, tmp_path: Path
) -> None:
    mgr = make_manager(tmp_path / "vectors.db")
    mgr.init()
    await mgr.upsert_chunks(
        ["camera", "tokyo trip"], obs_id=42, source_uri="mixed.md", source_kind="source"
    )
    results = await mgr.search("camera", limit=10)
    assert [oid for oid, _ in results].count(42) == 1
    assert results[0] == (42, pytest.approx(0.0, abs=1e-5))


@pytest.mark.asyncio
async def test_search_respects_distance_floor(
    enabled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SUPERMEM_VECTOR_MAX_DISTANCE drops worse-than-threshold hits.

    FakeEmbedder produces cosine distances of exactly 0 (matching token) or
    1 (orthogonal), so the floor cleanly partitions the results.
    """
    mgr = make_manager(tmp_path / "vectors.db")
    mgr.init()
    await mgr.upsert_chunks(
        ["camera"], obs_id=1, source_uri="a.md", source_kind="source"
    )
    await mgr.upsert_chunks(
        ["tokyo trip"], obs_id=2, source_uri="b.md", source_kind="source"
    )

    # Per-call override: floor at 0.5 drops the orthogonal doc.
    hits = await mgr.search("camera", limit=5, max_distance=0.5)
    assert [oid for oid, _ in hits] == [1]

    # Per-call bypass: floor above 1 keeps everything.
    hits = await mgr.search("camera", limit=5, max_distance=1.5)
    assert [oid for oid, _ in hits] == [1, 2]

    # Default comes from the module config; a 0.35 override drops distance-1.
    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", 0.35)
    hits = await mgr.search("camera", limit=5)
    assert [oid for oid, _ in hits] == [1]

    # Floor disabled via config → all hits returned.
    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", None)
    hits = await mgr.search("camera", limit=5)
    assert [oid for oid, _ in hits] == [1, 2]


@pytest.mark.asyncio
async def test_distance_ordering_across_sources(
    enabled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", None)
    mgr = make_manager(tmp_path / "vectors.db")
    mgr.init()
    await mgr.upsert_chunks(
        ["tokyo"], obs_id=1, source_uri="j.md", source_kind="source"
    )
    await mgr.upsert_chunks(
        ["sony camera"], obs_id=2, source_uri="c.md", source_kind="source"
    )
    results = await mgr.search("camera", limit=2)
    # Exact-match source first; orthogonal second with distance ~1.
    assert [oid for oid, _ in results] == [2, 1]
    assert results[1][1] == pytest.approx(1.0, abs=1e-5)


# ── Replace-on-reupsert semantics ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_reupsert_replaces_previous_source_rows(
    enabled: None, tmp_path: Path
) -> None:
    db = tmp_path / "vectors.db"
    mgr = make_manager(db)
    mgr.init()
    await mgr.upsert_chunks(
        ["one two", "three four"], obs_id=5, source_uri="a.md", source_kind="source"
    )
    assert len(raw_rows(db, "SELECT id FROM chunks WHERE source_uri='a.md'")) == 2

    await mgr.upsert_chunks(["five"], obs_id=5, source_uri="a.md", source_kind="source")
    rows = raw_rows(db, "SELECT text FROM chunks WHERE source_uri='a.md'")
    assert rows == [("five",)]
    # Vec side replaced too: only one live vector remains for the source.
    results = await mgr.search("four", limit=10)
    assert all(oid == 5 for oid, _ in results)
    texts_after = {t for (t,) in raw_rows(db, "SELECT text FROM chunks")}
    assert "three four" not in texts_after and "one two" not in texts_after


@pytest.mark.asyncio
async def test_delete_by_source_clears_both_tables(
    enabled: None, tmp_path: Path
) -> None:
    db = tmp_path / "vectors.db"
    mgr = make_manager(db)
    mgr.init()
    await mgr.upsert_chunks(
        ["camera"], obs_id=7, source_uri="a.md", source_kind="source"
    )
    await mgr.upsert_chunks(
        ["tokyo"], obs_id=8, source_uri="b.md", source_kind="source"
    )

    await mgr.delete_by_source("a.md")
    assert raw_rows(db, "SELECT id FROM chunks WHERE source_uri='a.md'") == []
    results = await mgr.search("camera", limit=10)
    assert 7 not in [oid for oid, _ in results]
    # Other source untouched.
    assert raw_rows(db, "SELECT source_uri FROM chunks") == [("b.md",)]


@pytest.mark.asyncio
async def test_delete_obs(enabled: None, tmp_path: Path) -> None:
    mgr = make_manager(tmp_path / "vectors.db")
    mgr.init()
    await mgr.upsert_chunks(
        ["camera"], obs_id=7, source_uri="a.md", source_kind="source"
    )
    await mgr.delete_obs(7)
    assert await mgr.search("camera", limit=5) == []


# ── Identity persistence & mismatch handling ─────────────────────────────────


@pytest.mark.asyncio
async def test_identity_persists_across_reopen(enabled: None, tmp_path: Path) -> None:
    db = tmp_path / "vectors.db"
    first = make_manager(db)
    first.init()
    # Active identity carries no dim until first write persists it.
    assert "dim" not in first.embedding_identity()
    await first.upsert_chunks(
        ["camera"], obs_id=1, source_uri="a.md", source_kind="source"
    )
    stored = first.embedding_identity()
    assert stored == {**IDENTITY, "dim": DIM}

    second = make_manager(db)
    second.init()
    assert second.embedding_identity() == stored
    assert SqliteVecManager.embedding_matches(stored, second.embedding_identity())


@pytest.mark.asyncio
async def test_mismatched_dim_rejected(enabled: None, tmp_path: Path) -> None:
    db = tmp_path / "vectors.db"
    mgr = make_manager(db)
    mgr.init()
    await mgr.upsert_chunks(
        ["camera"], obs_id=1, source_uri="a.md", source_kind="source"
    )

    other = make_manager(db, dim=8)
    other.init()
    with pytest.raises(VectorDimMismatchError):
        await other.upsert_chunks(
            ["camera"], obs_id=9, source_uri="c.md", source_kind="source"
        )


def test_init_reads_stored_identity_before_writes(
    enabled: None, tmp_path: Path
) -> None:
    db = tmp_path / "vectors.db"
    first = make_manager(db)
    first.init()
    first._write_sync(["camera"], [FakeEmbedder()(["x"])[0]], 1, "a.md", "source")

    second = make_manager(db)
    second.init()
    assert second.embedding_identity() == {**IDENTITY, "dim": DIM}


def test_probe_embedding_dim_accepts_one_dimensional_embed_output() -> None:
    from supermem.storage.embedding import probe_embedding_dim

    class OneDimensionalEmbedModel:
        def embed(self, input: Any) -> list[list[float]]:  # noqa: A002
            return [[0.1, 0.2, 0.3, 0.4]]

    assert probe_embedding_dim(OneDimensionalEmbedModel()) == 4


@pytest.mark.asyncio
async def test_upsert_many_uses_one_write_connection_and_replaces_sources(
    enabled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "vectors.db"
    mgr = make_manager(db)
    mgr.init()
    await mgr.upsert_chunks(
        ["camera old"], obs_id=1, source_uri="replace.md", source_kind="source"
    )

    connections = 0
    original_new_connection = mgr._new_connection

    def counted_new_connection() -> sqlite3.Connection:
        nonlocal connections
        connections += 1
        return original_new_connection()

    monkeypatch.setattr(mgr, "_new_connection", counted_new_connection)
    await mgr.upsert_many(
        [
            (["camera replacement"], 1, "replace.md", "source"),
            (["sony"], 2, "sony.md", "source"),
            (["trip"], 3, "trip.md", "source"),
            (["tokyo"], 4, "tokyo.md", "source"),
            (["camera sony"], 5, "camera-sony.md", "source"),
        ]
    )

    assert connections == 1
    rows = raw_rows(
        db, "SELECT source_uri, obs_id, text FROM chunks ORDER BY source_uri"
    )
    assert rows == [
        ("camera-sony.md", 5, "camera sony"),
        ("replace.md", 1, "camera replacement"),
        ("sony.md", 2, "sony"),
        ("tokyo.md", 4, "tokyo"),
        ("trip.md", 3, "trip"),
    ]


@pytest.mark.asyncio
async def test_upsert_many_raises_on_inconsistent_vector_dimensions(
    enabled: None, tmp_path: Path
) -> None:
    class InconsistentEmbedder:
        def __call__(self, input: Any) -> list[list[float]]:  # noqa: A002
            return [
                [1.0, 0.0] if "bad" in doc else [1.0, 0.0, 0.0, 0.0] for doc in input
            ]

    mgr = make_manager(tmp_path / "vectors.db")
    mgr.init()
    mgr._embed_fn = InconsistentEmbedder()
    with pytest.raises(VectorDimMismatchError):
        await mgr.upsert_many(
            [
                (["camera"], 1, "good.md", "source"),
                (["bad vector"], 2, "bad.md", "source"),
            ]
        )


# ── Document-grouped contextual embedding seam ───────────────────────────────


class RecordingFlatEmbedder(FakeEmbedder):
    """Standard (non-contextual) embedder recording exact call inputs."""

    def __init__(self, dim: int = DIM) -> None:
        super().__init__(dim)
        self.flat_calls: list[list[str]] = []

    def __call__(self, input: Any) -> list[list[float]]:  # noqa: A002
        self.flat_calls.append(list(input))
        return super().__call__(input)


class RecordingContextualEmbedder(RecordingFlatEmbedder):
    """Contextual embedder exposing embed_documents and recording groups."""

    def __init__(self, dim: int = DIM) -> None:
        super().__init__(dim)
        self.doc_calls: list[list[list[str]]] = []

    def embed_documents(self, docs: list[list[str]]) -> list[list[list[float]]]:
        self.doc_calls.append([list(doc) for doc in docs])
        # Token-bag vectors per chunk, computed without tripping flat recording.
        return [FakeEmbedder.__call__(self, list(doc)) for doc in docs]


def make_recording_manager(path: Path, embedder: FakeEmbedder) -> SqliteVecManager:
    return SqliteVecManager(db_path=path, embedder=(dict(IDENTITY), embedder))


@pytest.mark.asyncio
async def test_contextual_embedder_receives_document_grouped_chunks(
    enabled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", None)
    emb = RecordingContextualEmbedder()
    mgr = make_recording_manager(tmp_path / "vectors.db", emb)
    mgr.init()
    await mgr.upsert_many(
        [
            (["camera one", "sony two"], 1, "a.md", "source"),
            (["tokyo trip"], 2, "b.md", "source"),
        ]
    )
    # One batch (3 chunks ≤ 64); chunks grouped per document in item order,
    # chunk order within each document preserved; flat path never invoked.
    assert emb.flat_calls == []
    assert emb.doc_calls == [[["camera one", "sony two"], ["tokyo trip"]]]
    # Vectors land keyed to the right sources and remain searchable.
    hits = await mgr.search("camera", limit=5)
    assert hits and hits[0][0] == 1
    rows = raw_rows(
        tmp_path / "vectors.db", "SELECT source_uri, text FROM chunks ORDER BY id"
    )
    assert rows == [
        ("a.md", "camera one"),
        ("a.md", "sony two"),
        ("b.md", "tokyo trip"),
    ]


@pytest.mark.asyncio
async def test_standard_embedder_flattened_calls_byte_identical(
    enabled: None, tmp_path: Path
) -> None:
    """Zero-overhead proof: a standard embedder (no embed_documents) gets the
    exact same flattened inputs and call count as the pre-seam implementation —
    ceil(n/64) calls over consecutive 64-chunk windows of the item-order flat
    concatenation."""
    emb = RecordingFlatEmbedder()
    mgr = make_recording_manager(tmp_path / "vectors.db", emb)
    mgr.init()

    # Small batch: one flat call with the exact concatenation in item order.
    await mgr.upsert_many(
        [
            (["camera one", "sony two"], 1, "a.md", "source"),
            (["tokyo trip"], 2, "b.md", "source"),
        ]
    )
    assert emb.flat_calls == [["camera one", "sony two", "tokyo trip"]]

    # Large batch: 3 files × 50 chunks = 130 flat chunks → exactly 3 calls of
    # 64 + 64 + 2 with window-exact contents; chunk boundaries ignore items.
    emb.flat_calls.clear()
    big_items = [
        ([f"camera c{i}" for i in range(50)], 10, "f1.md", "source"),
        ([f"sony c{i}" for i in range(50)], 11, "f2.md", "source"),
        ([f"trip c{i}" for i in range(30)], 12, "f3.md", "source"),
    ]
    await mgr.upsert_many(big_items)
    expected_flat = [c for chunks, _o, _s, _k in big_items for c in chunks]
    assert len(emb.flat_calls) == 3
    assert emb.flat_calls[0] == expected_flat[:64]
    assert emb.flat_calls[1] == expected_flat[64:128]
    assert emb.flat_calls[2] == expected_flat[128:]
    assert [len(c) for c in emb.flat_calls] == [64, 64, 2]

    # upsert_chunks likewise unchanged: a single flat call with list(chunks).
    emb.flat_calls.clear()
    await mgr.upsert_chunks(
        ["x1", "x2"], obs_id=99, source_uri="x.md", source_kind="source"
    )
    assert emb.flat_calls == [["x1", "x2"]]


@pytest.mark.asyncio
async def test_contextual_batching_never_splits_documents(
    enabled: None, tmp_path: Path
) -> None:
    emb = RecordingContextualEmbedder()
    mgr = make_recording_manager(tmp_path / "vectors.db", emb)
    mgr.init()
    doc_full = [f"camera f{i}" for i in range(64)]  # exactly fills one batch
    doc_over = [f"sony o{i}" for i in range(70)]  # over-large single document
    await mgr.upsert_many(
        [
            (doc_full, 1, "full.md", "source"),
            (["tokyo tail"], 2, "tail.md", "source"),
            (doc_over, 3, "over.md", "source"),
        ]
    )
    # doc_full exactly fills the 64-chunk budget, so "tokyo tail" cannot share
    # its batch; tail+over (1+70) also exceeds the budget; the 70-chunk
    # document is never split — it forms its own batch.
    assert emb.flat_calls == []
    assert emb.doc_calls == [[doc_full], [["tokyo tail"]], [doc_over]]


@pytest.mark.asyncio
async def test_contextual_edge_cases_empty_single_and_skipped_items(
    enabled: None, tmp_path: Path
) -> None:
    emb = RecordingContextualEmbedder()
    mgr = make_recording_manager(tmp_path / "vectors.db", emb)
    mgr.init()

    # Empty items list: no embedding work at all.
    await mgr.upsert_many([])
    assert emb.doc_calls == [] and emb.flat_calls == []

    # Items with empty chunk lists never reach the embedder as empty docs.
    await mgr.upsert_many(
        [([], 1, "empty.md", "source"), (["camera only"], 2, "x.md", "source")]
    )
    assert emb.doc_calls == [[["camera only"]]]

    # Single document, single chunk.
    emb.doc_calls.clear()
    await mgr.upsert_many([(["solo chunk"], 3, "solo.md", "source")])
    assert emb.doc_calls == [[["solo chunk"]]]
    rows = raw_rows(
        tmp_path / "vectors.db", "SELECT source_uri, text FROM chunks ORDER BY id"
    )
    assert ("x.md", "camera only") in rows
    assert ("solo.md", "solo chunk") in rows
    assert all(src != "empty.md" for src, _t in rows)


@pytest.mark.asyncio
async def test_contextual_misaligned_shape_drops_batch_without_raising(
    enabled: None, tmp_path: Path
) -> None:
    class MisalignedEmbedder(RecordingContextualEmbedder):
        def embed_documents(self, docs: list[list[str]]) -> list[list[list[float]]]:
            # Drops one document's vectors: shape no longer matches input.
            return super().embed_documents(docs)[:-1]

    emb = MisalignedEmbedder()
    mgr = make_recording_manager(tmp_path / "vectors.db", emb)
    mgr.init()
    await mgr.upsert_many([(["camera data"], 1, "a.md", "source")])  # must not raise
    # The whole batch is dropped, so the first write never happens at all.
    assert not await mgr.has_any_vectors()


@pytest.mark.asyncio
async def test_contextual_failed_batch_isolates_other_documents(
    enabled: None, tmp_path: Path
) -> None:
    class FlakyContextualEmbedder(RecordingContextualEmbedder):
        def embed_documents(self, docs: list[list[str]]) -> list[list[list[float]]]:
            if any(any("doomed" in chunk for chunk in doc) for doc in docs):
                raise ConnectionError("simulated transient embed failure")
            return super().embed_documents(docs)

    emb = FlakyContextualEmbedder()
    mgr = make_recording_manager(tmp_path / "vectors.db", emb)
    mgr.init()
    # Force separate batches: first doc fills the 64-chunk budget alone.
    await mgr.upsert_many(
        [
            ([f"camera c{i}" for i in range(64)], 1, "ok.md", "source"),
            (["doomed chunk"], 2, "bad.md", "source"),
        ]
    )
    rows = raw_rows(tmp_path / "vectors.db", "SELECT source_uri FROM chunks")
    assert {r[0] for r in rows} == {"ok.md"}


@pytest.mark.asyncio
async def test_upsert_chunks_routes_single_document_through_embed_documents(
    enabled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", None)
    emb = RecordingContextualEmbedder()
    mgr = make_recording_manager(tmp_path / "vectors.db", emb)
    mgr.init()
    await mgr.upsert_chunks(
        ["camera alpha", "sony beta"], obs_id=7, source_uri="w.md", source_kind="source"
    )
    # The file-watcher/connector path encodes with the same document context
    # as bulk ingestion: one embed_documents call, flat path never invoked.
    assert emb.flat_calls == []
    assert emb.doc_calls == [[["camera alpha", "sony beta"]]]
    hits = await mgr.search("camera", limit=3)
    assert hits and hits[0][0] == 7


# ── Graceful degradation ─────────────────────────────────────────────────────


def test_operations_noop_when_unavailable(tmp_path: Path) -> None:
    import asyncio

    mgr = make_manager(tmp_path / "vectors.db")  # flag off → unavailable
    mgr.init()

    async def run() -> None:
        await mgr.upsert_chunks(
            ["camera"], obs_id=1, source_uri="a.md", source_kind="source"
        )
        assert await mgr.search("camera", limit=5) == []
        await mgr.delete_by_source("a.md")

    asyncio.run(run())
