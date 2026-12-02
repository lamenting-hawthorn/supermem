"""Unit tests for ChromaManager embedding-identity tracking and config parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import supermem.config as config
import supermem.storage.vector as vector_mod
import supermem.storage.vector_factory as factory
import supermem.storage.vector_sqlite as vector_sqlite
from supermem.config import DEFAULT_FASTEMBED_MODEL
from supermem.storage.embedding import format_identity, parse_stored_identity
from supermem.storage.vector import ChromaManager, resolve_embedder

try:
    import chromadb  # noqa: F401

    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False

try:
    import fastembed  # noqa: F401

    HAS_FASTEMBED = True
except ImportError:
    HAS_FASTEMBED = False


# ── Pure logic: identity formatting / parsing ────────────────────────────────


def test_format_identity_canonical_and_stable() -> None:
    a = format_identity({"model": "BAAI/bge-small-en-v1.5", "provider": "fastembed"})
    b = format_identity({"provider": "fastembed", "model": "BAAI/bge-small-en-v1.5"})
    assert a == b
    assert '"provider":"fastembed"' in a


def test_parse_stored_identity_roundtrip() -> None:
    identity = {"provider": "fastembed", "model": DEFAULT_FASTEMBED_MODEL, "dim": 384}
    assert parse_stored_identity(format_identity(identity)) == identity


def test_parse_stored_identity_missing_reports_legacy() -> None:
    assert parse_stored_identity(None) == {"provider": "unknown-legacy"}
    assert parse_stored_identity("") == {"provider": "unknown-legacy"}


def test_parse_stored_identity_garbage_reports_legacy() -> None:
    assert parse_stored_identity("not json {") == {"provider": "unknown-legacy"}
    assert parse_stored_identity('{"no_provider_key": true}') == {
        "provider": "unknown-legacy"
    }


def test_embedding_matches() -> None:
    a = {"provider": "chroma-default-onnx-minilm"}
    b = dict(a)
    c = {"provider": "fastembed", "model": "BAAI/bge-small-en-v1.5", "dim": 384}
    assert ChromaManager.embedding_matches(a, b) is True
    assert ChromaManager.embedding_matches(a, c) is False
    # Missing identities can never be confirmed as matching.
    assert ChromaManager.embedding_matches(a, None) is False
    assert ChromaManager.embedding_matches(None, None) is False


def test_default_identity_shape() -> None:
    identity, embed_fn = resolve_embedder("", "")
    if HAS_FASTEMBED:
        # "" (auto) resolves to fastembed when the package is installed.
        assert identity["provider"] == "fastembed"
        assert identity["model"] == DEFAULT_FASTEMBED_MODEL
        assert isinstance(identity.get("dim"), int)
        assert embed_fn is not None
    else:
        assert identity == {"provider": "chroma-default-onnx-minilm"}
        assert embed_fn is None


# ── Fastembed fallback (skipped when fastembed IS installed) ─────────────────


@pytest.mark.skipif(HAS_FASTEMBED, reason="fastembed installed; no fallback to test")
def test_fastembed_absent_falls_back_to_default() -> None:
    identity, embed_fn = resolve_embedder("fastembed", "")
    assert identity == {"provider": "chroma-default-onnx-minilm"}
    assert embed_fn is None


@pytest.mark.skipif(not HAS_FASTEMBED, reason="fastembed not installed")
def test_fastembed_present_builds_identity() -> None:
    identity, embed_fn = resolve_embedder("fastembed", "")
    assert identity["provider"] == "fastembed"
    assert identity["model"] == DEFAULT_FASTEMBED_MODEL
    assert isinstance(identity.get("dim"), int)
    assert embed_fn is not None


# ── Config parsing ────────────────────────────────────────────────────────────


def test_parse_embedding_provider_normalization() -> None:
    assert config._parse_embedding_provider("") == ""
    assert config._parse_embedding_provider(None) == ""
    assert config._parse_embedding_provider("FastEmbed") == "fastembed"
    assert config._parse_embedding_provider("  fastembed  ") == "fastembed"
    assert config._parse_embedding_provider("LOCAL-ENDPOINT") == "local-endpoint"
    # Unknown providers normalize to the default (empty string).
    assert config._parse_embedding_provider("onnx") == ""
    assert config._parse_embedding_provider("openai") == ""


def test_parse_embedding_model_strips() -> None:
    assert config._parse_embedding_model(None) == ""
    assert config._parse_embedding_model("  BAAI/bge-small-en-v1.5 ") == (
        "BAAI/bge-small-en-v1.5"
    )


def test_parse_embedding_base_url() -> None:
    assert config._parse_embedding_base_url(None) == ""
    assert config.embedding_base_url_from_env() in {
        "",
        config.DEFAULT_LOCAL_ENDPOINT_BASE_URL,
    }
    assert config.SUPERMEM_EMBEDDING_BASE_URL  # module constant always usable


def test_env_base_url_accessor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPERMEM_EMBEDDING_BASE_URL", " http://localhost:8080/v1 ")
    assert config.embedding_base_url_from_env() == "http://localhost:8080/v1"
    monkeypatch.delenv("SUPERMEM_EMBEDDING_BASE_URL")
    assert config.embedding_base_url_from_env() == ""


def test_get_embedder_uses_live_endpoint_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import supermem.storage.embedding as embedding

    monkeypatch.setenv("SUPERMEM_EMBEDDING_PROVIDER", "local-endpoint")
    monkeypatch.setenv("SUPERMEM_EMBEDDING_BASE_URL", "http://embedding.test/v1")
    monkeypatch.setenv("SUPERMEM_EMBEDDING_MODEL", "test-embedding-model")

    resolved = embedding.get_embedder()

    assert resolved is not None
    identity, embed_fn = resolved
    assert identity == {"provider": "local-endpoint", "model": "test-embedding-model"}
    assert embed_fn._base_url == "http://embedding.test/v1"


# ── Vector backend parsing ───────────────────────────────────────────────────


def test_parse_vector_backend_normalization() -> None:
    assert config._parse_vector_backend(None) == ""
    assert config._parse_vector_backend("") == ""
    assert config._parse_vector_backend(" SQLite ") == "sqlite"
    assert config._parse_vector_backend("CHROMA") == "chroma"
    assert config._parse_vector_backend("none") == "none"
    assert config._parse_vector_backend("qdrant") == ""


def test_vector_backend_env_accessor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPERMEM_VECTOR_BACKEND", "sqlite")
    assert config.vector_backend_from_env() == "sqlite"
    monkeypatch.setenv("SUPERMEM_VECTOR_BACKEND", "bogus")
    assert config.vector_backend_from_env() == ""
    monkeypatch.delenv("SUPERMEM_VECTOR_BACKEND")
    assert config.vector_backend_from_env() == ""


# ── Factory auto-selection ───────────────────────────────────────────────────


def _set_backends(
    monkeypatch: pytest.MonkeyPatch,
    sqlite_vec: object | None,
    chromadb: object | None,
) -> None:
    monkeypatch.setattr(factory, "_import_sqlite_vec", lambda: sqlite_vec)
    monkeypatch.setattr(factory, "_import_chromadb", lambda: chromadb)


def test_factory_auto_prefers_sqlite(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_backends(monkeypatch, object(), None)
    mgr = factory.create_vector_manager()
    assert isinstance(mgr, vector_sqlite.SqliteVecManager)


def test_factory_auto_falls_back_to_chroma(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_backends(monkeypatch, None, object())
    mgr = factory.create_vector_manager()
    assert isinstance(mgr, vector_mod.ChromaManager)


def test_factory_auto_none_installed_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_backends(monkeypatch, None, None)
    mgr = factory.create_vector_manager()
    assert isinstance(mgr, factory.UnavailableVectorManager)
    assert not mgr.available


def test_factory_explicit_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_backends(monkeypatch, object(), object())
    none_mgr = factory.create_vector_manager("none")
    assert isinstance(none_mgr, factory.UnavailableVectorManager)
    assert isinstance(
        factory.create_vector_manager("sqlite"), vector_sqlite.SqliteVecManager
    )
    assert isinstance(factory.create_vector_manager("chroma"), vector_mod.ChromaManager)
    assert factory.create_vector_manager("NONE").available is False


def test_factory_selecting_chroma_emits_deprecation_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_backends(monkeypatch, None, object())

    with pytest.warns(DeprecationWarning, match="Chroma vector backend is deprecated"):
        mgr = factory.create_vector_manager("chroma")

    assert isinstance(mgr, vector_mod.ChromaManager)


def test_factory_explicit_backend_missing_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_backends(monkeypatch, None, None)
    assert isinstance(
        factory.create_vector_manager("chroma"), factory.UnavailableVectorManager
    )
    assert isinstance(
        factory.create_vector_manager("sqlite"), factory.UnavailableVectorManager
    )


def test_factory_reads_env_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_backends(monkeypatch, object(), object())
    monkeypatch.setattr(factory, "vector_backend_from_env", lambda: "chroma")
    assert isinstance(factory.create_vector_manager(), vector_mod.ChromaManager)


def test_env_accessors_read_live_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPERMEM_EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setenv("SUPERMEM_EMBEDDING_MODEL", DEFAULT_FASTEMBED_MODEL)
    assert config.embedding_provider_from_env() == "fastembed"
    assert config.embedding_model_from_env() == DEFAULT_FASTEMBED_MODEL

    monkeypatch.setenv("SUPERMEM_EMBEDDING_PROVIDER", "bogus")
    monkeypatch.delenv("SUPERMEM_EMBEDDING_MODEL")
    assert config.embedding_provider_from_env() == ""
    assert config.embedding_model_from_env() == ""

    monkeypatch.delenv("SUPERMEM_EMBEDDING_PROVIDER")
    assert config.embedding_provider_from_env() == ""


def test_manager_resolves_identity_at_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vector_mod, "SUPERMEM_VECTOR", True)
    monkeypatch.setenv("SUPERMEM_EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setenv("SUPERMEM_EMBEDDING_MODEL", DEFAULT_FASTEMBED_MODEL)
    mgr = ChromaManager()
    if HAS_FASTEMBED:
        assert mgr.active_identity["provider"] == "fastembed"
        assert mgr.active_identity["model"] == DEFAULT_FASTEMBED_MODEL
    else:
        assert mgr.active_identity == {"provider": "chroma-default-onnx-minilm"}
    # No collection open → embedding_identity reports resolved active identity.
    assert mgr.embedding_identity() == mgr.active_identity


def test_disabled_flag_never_resolves_embedder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Flag off → construction skips embedder resolution entirely.

    Resolving an embedder can trigger a local model download; that must not
    happen on the server startup path when the tier is disabled.
    """

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("resolve_embedder called while vector tier disabled")

    monkeypatch.setattr(vector_mod, "SUPERMEM_VECTOR", False)
    monkeypatch.setattr(vector_mod, "resolve_embedder", _boom)
    mgr = ChromaManager(db_path=tmp_path / "chroma")
    mgr.init()
    assert mgr.active_identity == {}


# ── Chroma-backed tests (skip when chromadb unavailable) ─────────────────────


@pytest.fixture
def enabled_chroma(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("chromadb", reason="chromadb not installed")
    monkeypatch.setattr(vector_mod, "SUPERMEM_VECTOR", True)


def test_chroma_identity_persists_across_reopen(
    enabled_chroma: None, tmp_path: Path
) -> None:
    db_path = tmp_path / "chroma"
    first = ChromaManager(db_path=db_path)
    first.init()
    assert first.available
    identity = first.embedding_identity()
    assert identity.get("provider") in {"chroma-default-onnx-minilm", "fastembed"}

    second = ChromaManager(db_path=db_path)
    second.init()
    assert second.available
    assert second.embedding_identity() == identity
    assert ChromaManager.embedding_matches(identity, second.embedding_identity())


@pytest.mark.asyncio
async def test_chroma_search_shape_unaffected(
    enabled_chroma: None, tmp_path: Path
) -> None:
    mgr = ChromaManager(db_path=tmp_path / "chroma")
    await mgr.search("anything")  # unavailable before init → []
    mgr.init()
    await mgr.upsert_chunks(
        ["hello world"], obs_id=7, source_uri="note.md", source_kind="source"
    )
    results = await mgr.search("hello", limit=5)
    assert isinstance(results, list)
    for oid, dist in results:
        assert isinstance(oid, int)
        assert isinstance(dist, float)
    await mgr.delete_by_source("note.md")
    assert await mgr.search("hello", limit=5) == []


def test_vector_store_protocol_is_implemented_by_all_backends() -> None:
    from supermem.core.vector_store import VectorStore
    from supermem.storage.vector_factory import UnavailableVectorManager

    assert isinstance(ChromaManager(), VectorStore)
    assert isinstance(vector_sqlite.SqliteVecManager(), VectorStore)
    assert isinstance(UnavailableVectorManager(), VectorStore)


def test_hybrid_vector_constructor_uses_backend_neutral_name() -> None:
    import inspect

    from supermem.retrieval.hybrid import HybridRetriever
    from supermem.retrieval.vector import VectorRetriever

    hybrid_params = inspect.signature(HybridRetriever).parameters
    vector_params = inspect.signature(VectorRetriever).parameters
    assert "vector" in hybrid_params
    assert "chroma" not in hybrid_params
    assert "vector" in vector_params
    assert "chroma" not in vector_params


def test_vector_store_protocol_includes_bulk_upsert() -> None:
    import inspect

    from supermem.core.vector_store import VectorStore

    assert callable(getattr(VectorStore, "upsert_many", None))
    sig = inspect.signature(VectorStore.upsert_many)
    assert "items" in sig.parameters


@pytest.mark.asyncio
async def test_chroma_upsert_many_stores_chunks_with_per_item_isolation(
    enabled_chroma: None, tmp_path: Path
) -> None:
    mgr = ChromaManager(db_path=tmp_path / "chroma")
    mgr.init()
    assert mgr.available
    await mgr.upsert_many(
        [
            (["alpha one", "alpha two"], 1, "a.md"),
            (["beta three"], 2, "b.md"),
        ]
    )
    results_a = await mgr.search("alpha", limit=5)
    results_b = await mgr.search("beta", limit=5)
    assert any(oid == 1 for oid, _ in results_a)
    assert any(oid == 2 for oid, _ in results_b)


def test_unavailable_manager_upsert_many_is_noop() -> None:
    import asyncio

    from supermem.storage.vector_factory import UnavailableVectorManager

    mgr = UnavailableVectorManager()
    asyncio.run(mgr.upsert_many([(["x"], 1, "s.md")]))


def test_vault_indexer_does_not_use_dynamic_attribute_lookup() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    source = (repo_root / "supermem/indexer/vault.py").read_text()
    assert "getattr(" not in source


def test_embedding_api_key_from_env_is_canonical_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from supermem.config import embedding_api_key_from_env

    monkeypatch.delenv("SUPERMEM_EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert embedding_api_key_from_env() == "local-not-required"

    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    assert embedding_api_key_from_env() == "openai-key"

    monkeypatch.setenv("SUPERMEM_EMBEDDING_API_KEY", "supermem-key")
    assert embedding_api_key_from_env() == "supermem-key"
