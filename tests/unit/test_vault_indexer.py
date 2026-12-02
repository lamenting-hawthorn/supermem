"""Unit tests for VaultIndexer — mtime dirty-check and indexing behaviour."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import pytest_asyncio

import supermem.indexer.vault as vault_module
from supermem.indexer.vault import VaultIndexer
from supermem.storage.database import DatabaseManager
from supermem.storage.graph import SqliteGraphStore


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> DatabaseManager:
    d = DatabaseManager(tmp_path / "vault_test.db")
    await d.init()
    yield d
    await d.close()


@pytest_asyncio.fixture
async def graph(db: DatabaseManager) -> SqliteGraphStore:
    store = SqliteGraphStore(db)
    store.init()
    return store


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    v = tmp_path / "vault"
    v.mkdir()
    return v


@pytest_asyncio.fixture
async def indexer(
    db: DatabaseManager, graph: SqliteGraphStore, vault: Path
) -> VaultIndexer:
    return VaultIndexer(db=db, graph=graph, vault_path=vault)


@pytest.mark.asyncio
async def test_index_file_creates_entity(
    indexer: VaultIndexer, db: DatabaseManager, vault: Path
) -> None:
    note = vault / "Alice.md"
    note.write_text("# Alice\n\nAlice works at Acme.")

    await indexer.index_file(note)

    ts = await db.get_entity_last_indexed("Alice")
    assert ts is not None


@pytest.mark.asyncio
async def test_index_file_stray_private_closer_fails_closed(
    indexer: VaultIndexer, db: DatabaseManager, vault: Path
) -> None:
    note = vault / "Private.md"
    note.write_text("public-slate </private> private-canary")
    await indexer.index_file(note)
    assert await db.fts_search("canary") == []
    assert await db.fts_search("public")


@pytest.mark.asyncio
async def test_index_file_skips_unchanged(
    indexer: VaultIndexer, db: DatabaseManager, vault: Path
) -> None:
    note = vault / "Bob.md"
    note.write_text("# Bob")
    await indexer.index_file(note)

    # Record initial obs count
    stats = await db.get_stats()
    obs_before = stats["obs_count"]

    # Re-index without touching the file — mtime hasn't changed, should skip
    await indexer.index_file(note)

    stats = await db.get_stats()
    assert stats["obs_count"] == obs_before


@pytest.mark.asyncio
async def test_index_file_reindexes_when_content_changes(
    indexer: VaultIndexer, db: DatabaseManager, vault: Path
) -> None:
    note = vault / "Carol.md"
    note.write_text("# Carol v1")
    await indexer.index_file(note)

    stats = await db.get_stats()
    obs_before = stats["obs_count"]

    # Touch the file to advance mtime, then update content
    time.sleep(0.01)
    note.write_text("# Carol v2 — updated content")
    # Force mtime to be strictly after last_indexed by setting it explicitly
    new_mtime = time.time() + 1
    import os

    os.utime(note, (new_mtime, new_mtime))

    await indexer.index_file(note)

    stats = await db.get_stats()
    assert stats["obs_count"] > obs_before


@pytest.mark.asyncio
async def test_walk_indexes_all_files(
    indexer: VaultIndexer, db: DatabaseManager, vault: Path
) -> None:
    (vault / "A.md").write_text("Note A")
    (vault / "B.md").write_text("Note B")
    (vault / "sub").mkdir()
    (vault / "sub" / "C.md").write_text("Note C in sub")

    count = await indexer.walk()
    assert count == 3


# ── Stale-revision supersession (SF-4) ───────────────────────────────────────


@pytest.mark.asyncio
async def test_reindex_supersedes_old_entity_content(
    indexer: VaultIndexer, db: DatabaseManager, vault: Path
) -> None:
    note = vault / "Dave.md"
    note.write_text("# Dave v1 works at Acme")
    await indexer.index_file(note)

    old_ids = await db.fts_search("Acme")
    assert len(old_ids) == 1
    old_id = old_ids[0]

    # Change content + advance mtime strictly past last_indexed.
    time.sleep(0.01)
    note.write_text("# Dave v2 now at Globex")
    new_mtime = time.time() + 1
    os.utime(note, (new_mtime, new_mtime))

    await indexer.index_file(note)

    new_ids = await db.fts_search("Globex")
    assert len(new_ids) == 1
    new_id = new_ids[0]
    assert new_id != old_id

    # Only the newest revision is active and searchable.
    assert await db.fts_search("Acme") == []
    assert await db.active_obs_ids([old_id]) == []
    assert await db.active_obs_ids([new_id]) == [new_id]


# ── Deletion handling (walk reconciliation) ──────────────────────────────────


@pytest.mark.asyncio
async def test_failed_edge_write_does_not_mark_file_clean(
    indexer: VaultIndexer,
    db: DatabaseManager,
    graph: SqliteGraphStore,
    vault: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note = vault / "Retry.md"
    note.write_text("# Retry v1 links [[Bob]]")
    await indexer.index_file(note)
    last_indexed = await db.get_entity_last_indexed("Retry")
    assert last_indexed is not None

    note.write_text("# Retry v2 links [[Carol]]")
    new_mtime = time.time() + 1
    os.utime(note, (new_mtime, new_mtime))

    original_incremental_update = graph.incremental_update

    async def fail_incremental_update(entity_name: str, new_targets: list[str]) -> None:
        raise RuntimeError("simulated edge-write failure")

    monkeypatch.setattr(graph, "incremental_update", fail_incremental_update)
    count = await indexer.walk()

    assert count == 0
    assert await db.get_entity_last_indexed("Retry") == last_indexed

    monkeypatch.setattr(graph, "incremental_update", original_incremental_update)
    count = await indexer.walk()

    assert count == 1
    assert await graph.get_neighbors("Retry") == ["Carol"]
    assert await db.get_entity_last_indexed("Retry") != last_indexed


@pytest.mark.asyncio
async def test_walk_force_bypasses_mtime_dirty_skip(
    indexer: VaultIndexer,
    db: DatabaseManager,
    vault: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note = vault / "Forced.md"
    note.write_text("# Forced rebuild")
    old_mtime = time.time() - 10
    os.utime(note, (old_mtime, old_mtime))
    await indexer.index_file(note)

    write_calls = 0
    original_write = db.write_observation

    async def counting_write(*args, **kwargs):
        nonlocal write_calls
        write_calls += 1
        return await original_write(*args, **kwargs)

    monkeypatch.setattr(db, "write_observation", counting_write)
    assert await indexer.walk() == 1
    assert write_calls == 0

    assert await indexer.walk(force=True) == 1
    assert write_calls == 1


@pytest.mark.asyncio
async def test_walk_reconciles_deleted_file(
    indexer: VaultIndexer, db: DatabaseManager, vault: Path
) -> None:
    note = vault / "Eve.md"
    note.write_text("# Eve at Acme Corp")
    await indexer.index_file(note)
    assert await db.get_entity_last_indexed("Eve") is not None

    note.unlink()
    await indexer.walk()

    assert await db.get_entity_last_indexed("Eve") is None
    assert await db.fts_search("Acme") == []


@pytest.mark.asyncio
async def test_on_deleted_supersedes_and_removes_metadata(
    indexer: VaultIndexer, db: DatabaseManager, vault: Path
) -> None:
    note = vault / "Mallory.md"
    note.write_text("# Mallory secret data")
    await indexer.index_file(note)

    await indexer.on_deleted(note)

    assert await db.get_entity_last_indexed("Mallory") is None
    assert await db.fts_search("secret") == []


@pytest.mark.asyncio
async def test_on_deleted_cascades_incoming_and_outgoing_edges(
    indexer: VaultIndexer,
    db: DatabaseManager,
    graph: SqliteGraphStore,
    vault: Path,
) -> None:
    target = vault / "Target.md"
    target.write_text("# Target links [[Outbound]]")
    source = vault / "Source.md"
    source.write_text("# Source links [[Target]]")
    outbound = vault / "Outbound.md"
    outbound.write_text("# Outbound")
    await indexer.walk()
    assert await graph.get_neighbors("Source") == ["Target"]
    assert await graph.get_neighbors("Target") == ["Outbound"]

    await indexer.on_deleted(target)

    assert await db.get_entity_last_indexed("Target") is None
    assert await graph.get_neighbors("Source") == []
    assert await graph.get_neighbors("Target") == []
    assert await graph.get_neighbors("Outbound") == []


# ── Long-content observation indexing ────────────────────────────────────────


@pytest.mark.asyncio
async def test_long_vault_content_beyond_old_cap_is_searchable_and_complete(
    indexer: VaultIndexer, db: DatabaseManager, vault: Path
) -> None:
    token = "zzqeightkilotoken"
    body = ("a" * 8000) + f" {token} " + ("b" * 1000)
    note = vault / "Long.md"
    note.write_text(body)

    await indexer.index_file(note)

    ids = await db.fts_search(token)
    assert len(ids) == 1
    rows = await db.get_observations(ids)
    assert token in rows[0]["content"]
    assert body in rows[0]["content"]


@pytest.mark.asyncio
async def test_vault_observation_over_cap_warns_and_truncates_exactly(
    indexer: VaultIndexer,
    db: DatabaseManager,
    vault: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = 128
    monkeypatch.setattr(vault_module, "SUPERMEM_MAX_OBS_CHARS", cap)
    warnings: list[tuple[str, dict]] = []

    class CaptureLog:
        def warning(self, event: str, **fields) -> None:
            warnings.append((event, fields))

        def info(self, *_args, **_fields) -> None:
            pass

        def debug(self, *_args, **_fields) -> None:
            pass

    monkeypatch.setattr(vault_module, "log", CaptureLog())
    body = "zzqinsidecap " + ("x" * 220) + " zzqoutsidecap"
    note = vault / "Capped.md"
    note.write_text(body)

    await indexer.index_file(note)

    assert (
        "vault_observation_truncated",
        {"entity": "Capped", "original_chars": len(body), "max_obs_chars": cap},
    ) in warnings
    ids = await db.fts_search("zzqinsidecap")
    assert len(ids) == 1
    row = (await db.get_observations(ids))[0]
    indexed_body = row["content"].removeprefix("[entity:Capped]\n")
    assert len(indexed_body) == cap
    assert indexed_body == body[:cap]
    assert await db.fts_search("zzqoutsidecap") == []


# ── Vector ingestion ─────────────────────────────────────────────────────────


class _FakeVector:
    """In-memory stand-in for ChromaManager in indexer tests."""

    def __init__(self) -> None:
        self.available = True
        self.upsert_calls: list[dict] = []
        self.deleted_sources: list[str] = []

    async def upsert_chunks(
        self,
        chunks: list[str],
        *,
        obs_id: int | None = None,
        source_uri: str | None = None,
        source_kind=None,
    ) -> None:
        self.upsert_calls.append(
            {"chunks": chunks, "obs_id": obs_id, "source_uri": source_uri}
        )

    async def delete_by_source(self, source_uri: str) -> None:
        self.deleted_sources.append(source_uri)


@pytest.mark.asyncio
async def test_index_file_ingests_vectors_when_available(
    db: DatabaseManager, graph: SqliteGraphStore, vault: Path
) -> None:
    fake = _FakeVector()
    indexer = VaultIndexer(db=db, graph=graph, vector=fake, vault_path=vault)

    note = vault / "Frank.md"
    note.write_text("# Frank\n\n" + ("chunkable content " * 500))
    await indexer.index_file(note)

    assert len(fake.upsert_calls) == 1
    call = fake.upsert_calls[0]
    assert call["source_uri"] == "Frank"
    assert call["obs_id"] is not None
    assert len(call["chunks"]) > 1  # long file → multiple chunks


@pytest.mark.asyncio
async def test_index_file_no_vector_does_not_raise(
    db: DatabaseManager, graph: SqliteGraphStore, vault: Path
) -> None:
    indexer = VaultIndexer(db=db, graph=graph, vector=None, vault_path=vault)
    note = vault / "Grace.md"
    note.write_text("# Grace")
    await indexer.index_file(note)  # must not raise


@pytest.mark.asyncio
async def test_on_deleted_cleans_vectors(
    db: DatabaseManager, graph: SqliteGraphStore, vault: Path
) -> None:
    fake = _FakeVector()
    indexer = VaultIndexer(db=db, graph=graph, vector=fake, vault_path=vault)

    note = vault / "Heidi.md"
    note.write_text("# Heidi content")
    await indexer.index_file(note)
    await indexer.on_deleted(note)

    assert "Heidi" in fake.deleted_sources


# ── Sentence-aware chunking (Milestone 1) ─────────────────────────────────────


class TestSentenceAwareChunking:
    def test_chunks_break_at_sentence_boundaries(self):
        text = "One sentence here. Two sentence there. Three sentence everywhere. Four."
        chunks = VaultIndexer._chunk_text(text, target_chars=40)
        assert len(chunks) > 1
        for c in chunks:
            body = c["text"].rstrip()
            # Every chunk (except possibly a final fragment) ends at a boundary.
            assert body[-1] in ".!? " or len(body) <= 40

    def test_offsets_are_absolute_and_accurate(self):
        text = (
            "# Heading\n\nFirst paragraph with several words. Second sentence.\n\n"
            "Second paragraph follows here. It has two sentences. Done now."
        )
        chunks = VaultIndexer._chunk_text(text)
        for c in chunks:
            assert text[c["start"] : c["end"]] == c["text"]
        assert all(c["start"] >= 0 for c in chunks)

    def test_deterministic(self):
        text = "Alpha sentence. Beta sentence. Gamma sentence. Delta sentence." * 10
        assert VaultIndexer._chunk_text(text) == VaultIndexer._chunk_text(text)

    def test_long_single_sentence_hard_split(self):
        text = "word " * 1000  # one giant sentence, no terminators
        chunks = VaultIndexer._chunk_text(text)
        assert len(chunks) >= 2
        assert (
            max(len(c["text"]) for c in chunks)
            <= VaultIndexer.CHUNK_MAX_SENTENCE_CHARS + 5
        )
        joined = "".join(c["text"] for c in chunks)
        assert joined == text.strip()  # no content lost (offsets into stripped text)

    def test_overlap_between_consecutive_chunks(self):
        sentences = " ".join(
            f"Sentence number {i} talks about topic {i}." for i in range(60)
        )
        chunks = VaultIndexer._chunk_text(sentences, target_chars=300)
        if len(chunks) > 1:
            # Some tail of chunk N appears inside chunk N+1.
            overlaps = [
                c2["start"] < c1["end"]
                for c1, c2 in zip(chunks, chunks[1:])
                if c1["end"] - c1["start"] > VaultIndexer.CHUNK_OVERLAP_CHARS
            ]
            assert any(overlaps)

    def test_empty_input(self):
        assert VaultIndexer._chunk_text("") == []
        assert VaultIndexer._chunk_text("   \n  ") == []

    def test_ingest_vectors_passes_chunk_texts(self):
        import asyncio

        class FakeVector:
            available = True

            def __init__(self):
                self.calls = []

            async def upsert_chunks(
                self, chunks, source_uri=None, obs_id=None, source_kind=None
            ):
                self.calls.append((chunks, source_uri, obs_id))

        text = (
            ("Paragraph one about widgets. " * 80)
            + "\n\n"
            + ("Paragraph two about gadgets. " * 80)
        )
        fake = FakeVector()
        idx = VaultIndexer.__new__(VaultIndexer)
        idx._vector = fake
        asyncio.run(idx._ingest_vectors("entities/x", text, obs_id=42))
        assert len(fake.calls) == 1
        sent_chunks, uri, oid = fake.calls[0]
        assert uri == "entities/x"
        assert oid == 42
        assert isinstance(sent_chunks[0], str)
        assert all(
            len(c) <= VaultIndexer.CHUNK_MAX_SENTENCE_CHARS + 5 for c in sent_chunks
        )


# ── Batch vector ingestion through the canonical contract ────────────────────


class _RecordingVectorStore:
    """Minimal VectorStore-conformant fake capturing batch ingestion."""

    def __init__(self) -> None:
        self.batch_calls: list[list[tuple[list[str], int | None, str | None]]] = []
        self.single_calls: list[tuple[list[str], int | None, str | None]] = []

    def init(self) -> None:
        pass

    @property
    def available(self) -> bool:
        return True

    @property
    def active_identity(self) -> dict:
        return {"provider": "fake"}

    def embedding_identity(self) -> dict:
        return {"provider": "fake"}

    async def upsert_chunks(
        self,
        chunks: list[str],
        *,
        obs_id: int | None = None,
        source_uri: str | None = None,
        source_kind=None,
    ) -> None:
        self.single_calls.append((chunks, obs_id, source_uri))

    async def upsert_many(
        self, items: list[tuple[list[str], int | None, str | None]]
    ) -> None:
        self.batch_calls.append(items)

    async def search(self, query: str, limit: int = 10) -> list[tuple[int, float]]:
        return []

    async def has_any_vectors(self) -> bool:
        return bool(self.batch_calls or self.single_calls)

    async def has_any_source_vectors(self) -> bool:
        return await self.has_any_vectors()

    async def indexed_observation_ids(self) -> set[int]:
        return set()

    async def delete_by_source(self, source_uri: str) -> None:
        pass

    async def delete_obs(self, obs_id: int) -> None:
        pass


@pytest.mark.asyncio
async def test_walk_routes_vector_ingestion_through_upsert_many(
    db: DatabaseManager, graph: SqliteGraphStore, vault: Path
) -> None:
    vector = _RecordingVectorStore()
    indexer = VaultIndexer(db=db, graph=graph, vector=vector, vault_path=vault)
    (vault / "Alpha.md").write_text("# Alpha\n\nAlpha content here.")
    (vault / "Beta.md").write_text("# Beta\n\nBeta content here.")

    count = await indexer.walk()

    assert count == 2
    assert vector.single_calls == []
    assert len(vector.batch_calls) == 1
    items = vector.batch_calls[0]
    assert len(items) == 2
    sources = {source for _chunks, _obs, source, _kind in items}
    assert sources == {"Alpha", "Beta"}
    assert all(chunks for chunks, _obs, _src, _k in items)
    assert all(isinstance(obs, int) for _chunks, obs, _src, _k2 in items)


@pytest.mark.asyncio
async def test_index_file_uses_per_file_upsert_not_batch(
    db: DatabaseManager, graph: SqliteGraphStore, vault: Path
) -> None:
    vector = _RecordingVectorStore()
    indexer = VaultIndexer(db=db, graph=graph, vector=vector, vault_path=vault)
    note = vault / "Gamma.md"
    note.write_text("# Gamma\n\nGamma content.")

    await indexer.index_file(note)

    assert vector.batch_calls == []
    assert len(vector.single_calls) == 1
    _chunks, _obs, source = vector.single_calls[0]
    assert source == "Gamma"


# ── Document-grouped contextual embedding through a real vector backend ──────


def _multi_sentence(text: str, sentences: int) -> str:
    return "\n\n".join(f"{text} sentence number {i}." for i in range(sentences))


@pytest.fixture
def sqlite_vec_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sqlite_vec", reason="sqlite-vec not installed")
    import supermem.storage.vector_sqlite as vector_sqlite_mod

    monkeypatch.setattr(vector_sqlite_mod, "SUPERMEM_VECTOR", True)


class _VaultRecordingContextualEmbedder:
    """Contextual embedder recording grouped inputs; constant unit vectors."""

    def __init__(self) -> None:
        self.flat_calls: list[list[str]] = []
        self.doc_calls: list[list[list[str]]] = []

    def __call__(self, input):  # noqa: A002
        self.flat_calls.append(list(input))
        return [[1.0, 0.0, 0.0, 0.0] for _ in input]

    def embed_documents(self, docs):
        self.doc_calls.append([list(doc) for doc in docs])
        return [[[1.0, 0.0, 0.0, 0.0] for _ in doc] for doc in docs]


class _VaultRecordingFlatEmbedder:
    """Standard embedder recording exact flat call inputs."""

    def __init__(self) -> None:
        self.flat_calls: list[list[str]] = []

    def __call__(self, input):  # noqa: A002
        self.flat_calls.append(list(input))
        return [[1.0, 0.0, 0.0, 0.0] for _ in input]


def _make_sqlite_vector(tmp_path: Path, embedder) -> object:
    from supermem.storage.vector_sqlite import SqliteVecManager

    mgr = SqliteVecManager(
        db_path=tmp_path / "vectors.db",
        embedder=({"provider": "fake", "model": "fake"}, embedder),
    )
    mgr.init()
    return mgr


@pytest.mark.asyncio
async def test_walk_groups_chunks_per_document_for_contextual_embedder(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    vault: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sqlite_vec_enabled: None,
) -> None:
    """Mixed batch across 2+ vault files: a contextual embedder receives
    chunks grouped by parent document (one inner list per file), with chunk
    ordering inside each document preserved."""
    monkeypatch.setattr(VaultIndexer, "CHUNK_TARGET_CHARS", 60)
    alpha_text = _multi_sentence("Alpha", 12)
    beta_text = _multi_sentence("Beta", 12)
    (vault / "Alpha.md").write_text(f"# Alpha\n\n{alpha_text}")
    (vault / "Beta.md").write_text(f"# Beta\n\n{beta_text}")
    emb = _VaultRecordingContextualEmbedder()
    vector = _make_sqlite_vector(tmp_path, emb)
    indexer = VaultIndexer(db=db, graph=graph, vector=vector, vault_path=vault)

    count = await indexer.walk()

    assert count == 2
    # Both files embed in one contextual pass; the flat path is never used.
    assert emb.flat_calls == []
    assert len(emb.doc_calls) == 1
    grouped = emb.doc_calls[0]
    assert len(grouped) == 2  # one inner chunk list per vault file

    expected_alpha = [
        c["text"] for c in VaultIndexer._chunk_text(f"# Alpha\n\n{alpha_text}".strip())
    ]
    expected_beta = [
        c["text"] for c in VaultIndexer._chunk_text(f"# Beta\n\n{beta_text}".strip())
    ]
    assert len(expected_alpha) > 1 and len(expected_beta) > 1  # multi-chunk files
    # rglob ordering is unspecified: match documents to files by content.
    by_first_chunk = {doc[0]: doc for doc in grouped}
    assert expected_alpha[0] in by_first_chunk
    assert expected_beta[0] in by_first_chunk
    assert by_first_chunk[expected_alpha[0]] == expected_alpha
    assert by_first_chunk[expected_beta[0]] == expected_beta
    # Every chunk vector actually landed in the store.
    assert await vector.has_any_vectors()


@pytest.mark.asyncio
async def test_walk_standard_embedder_still_flattens_across_files(
    db: DatabaseManager,
    graph: SqliteGraphStore,
    vault: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sqlite_vec_enabled: None,
) -> None:
    """Standard embedders see zero behavioral change end-to-end: one flattened
    embed pass over all vault files' chunks concatenated in item order."""
    monkeypatch.setattr(VaultIndexer, "CHUNK_TARGET_CHARS", 60)
    (vault / "Alpha.md").write_text(f"# Alpha\n\n{_multi_sentence('Alpha', 8)}")
    (vault / "Beta.md").write_text(f"# Beta\n\n{_multi_sentence('Beta', 8)}")
    emb = _VaultRecordingFlatEmbedder()
    vector = _make_sqlite_vector(tmp_path, emb)
    indexer = VaultIndexer(db=db, graph=graph, vector=vector, vault_path=vault)

    count = await indexer.walk()

    assert count == 2
    # Exactly one embed call for the whole walk (total chunks ≪ 64), input is
    # the flat per-file concatenation — byte-identical to pre-seam behavior.
    assert len(emb.flat_calls) == 1
    flat = emb.flat_calls[0]
    expected_alpha = [
        c["text"]
        for c in VaultIndexer._chunk_text(
            f"# Alpha\n\n{_multi_sentence('Alpha', 8)}".strip()
        )
    ]
    expected_beta = [
        c["text"]
        for c in VaultIndexer._chunk_text(
            f"# Beta\n\n{_multi_sentence('Beta', 8)}".strip()
        )
    ]
    assert (
        flat == expected_alpha + expected_beta or flat == expected_beta + expected_alpha
    )
