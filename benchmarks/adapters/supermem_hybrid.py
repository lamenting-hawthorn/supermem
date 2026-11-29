"""supermem_hybrid adapter — lifecycle-aware hybrid retrieval.

Exercises the real product path: ``create_vector_manager()`` (auto-select:
sqlite-vec → chroma → unavailable) feeding ``HybridRetriever``'s configured
fusion with post-fusion lifecycle filtering. Skips cleanly when no vector
backend or embedding provider is available.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import supermem.config as _config
import supermem.storage.vector as _vector_mod
from supermem.indexer.vault import VaultIndexer
from supermem.logging import get_logger
from supermem.retrieval.hybrid import HybridRetriever
from supermem.storage.database import DatabaseManager
from supermem.storage.vector_factory import create_vector_manager

from benchmarks.adapters.supermem_fts import SupermemFtsAdapter
from benchmarks.harness_types import CitedResult

log = get_logger(__name__)


class AdapterUnavailable(RuntimeError):
    """Raised when an adapter cannot run in this environment."""


def _apply_bench_max_distance_override() -> float | None:
    """Apply the benchmark-specific vector-floor override to bound module state.

    Both ``supermem.config`` and ``supermem.storage.vector_sqlite`` must be
    patched because the latter binds the config constant at import time. The
    override is intentionally benchmark-local: production behavior still comes
    from SUPERMEM_VECTOR_MAX_DISTANCE.
    """
    floor = os.getenv("SUPERMEM_BENCH_MAX_DISTANCE")
    if not floor:
        return None
    value = float(floor)
    setattr(_config, "SUPERMEM_VECTOR_MAX_DISTANCE", value)
    try:
        import supermem.storage.vector_sqlite as _vs_mod
    except ImportError:
        return value
    setattr(_vs_mod, "SUPERMEM_VECTOR_MAX_DISTANCE", value)
    return value


class SupermemHybridAdapter(SupermemFtsAdapter):
    """FTS + vector hybrid pipeline via the production configured-fusion path."""

    name = "supermem_hybrid"

    def __init__(self) -> None:
        super().__init__()
        self._vector: Any | None = None
        self._hybrid: HybridRetriever | None = None

    async def setup(self, workspace: Path, dataset_dir: Path) -> None:
        # Enable the vector tier inside this benchmark process. SUPERMEM_VECTOR
        # is a per-module global bound at import, so patch each manager module
        # (same convention the unit tests use).
        os.environ["SUPERMEM_VECTOR"] = "true"
        setattr(_config, "SUPERMEM_VECTOR", True)
        setattr(_vector_mod, "SUPERMEM_VECTOR", True)
        try:
            import supermem.storage.vector_sqlite as _vector_sqlite_mod

            setattr(_vector_sqlite_mod, "SUPERMEM_VECTOR", True)
        except ImportError:
            pass
        # Exercise the full product stack: enable the cross-encoder reranker so
        # the benchmark measures fused-then-reranked retrieval, not only the
        # first-stage fusion ordering. Same module-flag convention as
        # SUPERMEM_VECTOR (bound at import).
        os.environ["SUPERMEM_RERANKER"] = "true"
        try:
            import supermem.retrieval.rerank as _rerank_mod

            setattr(_rerank_mod, "RERANKER_ENABLED", True)
        except ImportError:
            pass
        # Optional remote reranker: inject an OpenRouter /rerank scorer into
        # the product Reranker's scorer slot (built for tests). Enabled with
        # SUPERMEM_BENCH_REMOTE_RERANK=1; local fastembed otherwise.
        if os.getenv("SUPERMEM_BENCH_REMOTE_RERANK") in ("1", "true"):
            from benchmarks.adapters.openrouter_rerank import (
                openrouter_rerank_scorer,
            )

            scorer = openrouter_rerank_scorer()
            if scorer is not None:
                import supermem.retrieval.rerank as _rr2
                from supermem.retrieval.rerank import Reranker

                _rr2._reranker_singleton = Reranker(scorer=scorer)
        # Optional remote embeddings: SUPERMEM_BENCH_REMOTE_EMBED=1 routes the
        # embedder through an OpenAI-compatible endpoint (OpenRouter by
        # default). Provider env is read live at get_embedder() call time.
        if os.getenv("SUPERMEM_BENCH_REMOTE_EMBED") in ("1", "true"):
            os.environ.setdefault("SUPERMEM_EMBEDDING_PROVIDER", "local-endpoint")
            os.environ.setdefault(
                "SUPERMEM_EMBEDDING_BASE_URL", "https://openrouter.ai/api/v1"
            )
            # Paid route by default: nemotron-3-embed-1b is only served on the
            # :free variant, which is throttled at the upstream provider
            # regardless of OpenRouter tier (connection resets mid-ingest).
            # qwen3-embedding-8b is a paid route — stable and ~$0.25/corpus.
            os.environ.setdefault("SUPERMEM_EMBEDDING_MODEL", "qwen/qwen3-embedding-8b")
            if os.getenv("OPENROUTER_API_KEY"):
                os.environ.setdefault(
                    "SUPERMEM_EMBEDDING_API_KEY", os.environ["OPENROUTER_API_KEY"]
                )
            # input_type is a module-level config attr read at call time.
            if os.getenv("SUPERMEM_BENCH_EMBED_INPUT_TYPE") in ("1", "true"):
                setattr(_config, "SUPERMEM_EMBEDDING_INPUT_TYPE", True)
            # Remote embedders can use a different cosine scale, so benchmark
            # runs recalibrate the floor through SUPERMEM_BENCH_MAX_DISTANCE.
        # Apply after provider selection and before vector-manager construction.
        # The explicit benchmark knob is provider-independent and patches both
        # import-bound module copies of the floor.
        _apply_bench_max_distance_override()
        _config.SUPERMEM_VECTORS_PATH = workspace / "vectors.db"
        try:
            self._vector = create_vector_manager()
        except Exception as exc:
            raise AdapterUnavailable(f"vector backend unavailable: {exc}") from exc
        self._vector.init()
        if not getattr(self._vector, "available", False):
            raise AdapterUnavailable("vector backend reports unavailable")
        # Copy sources + init stores WITHOUT indexing, then walk exactly once
        # with the vector-enabled indexer. A second walk dead-ends on
        # index_file's mtime/last_indexed guard and never ingests vectors.
        await self._prepare(workspace, dataset_dir)
        assert isinstance(self._db, DatabaseManager)
        assert self._graph is not None
        self._indexer = VaultIndexer(
            self._db, self._graph, vector=self._vector, vault_path=workspace
        )
        await self._indexer.walk()
        await self._stamp_observed_at(dataset_dir)
        self._hybrid = HybridRetriever(
            db=self._db,
            graph=self._graph,
            vector=self._vector,
        )

    async def retrieve(self, query: str, k: int = 10) -> list[CitedResult]:
        assert (
            self._db is not None
            and self._workspace is not None
            and self._hybrid is not None
        )
        started = time.perf_counter()
        result = await self._hybrid.search(query, tier_limit=3, limit=k)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return await self._cited_results(result.obs_ids[:k], latency_ms)

    async def retrieve_with_bound(
        self, query: str, k: int, as_of: float
    ) -> list[CitedResult]:
        """Temporal-bound hybrid retrieval enforced before top-k truncation."""
        assert (
            self._db is not None
            and self._workspace is not None
            and self._hybrid is not None
        )
        started = time.perf_counter()
        result = await self._hybrid.search(query, tier_limit=3, limit=k, as_of=as_of)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return await self._cited_results(result.obs_ids[:k], latency_ms)

    async def teardown(self) -> None:
        await super().teardown()
        self._vector = None
        self._hybrid = None
