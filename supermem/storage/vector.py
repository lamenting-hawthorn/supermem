"""ChromaManager — legacy ChromaDB vector store (optional tier 3).

Only active when SUPERMEM_VECTOR=true. Degrades gracefully when chromadb
is not installed or the flag is off. Embedding-provider selection lives in
supermem.storage.embedding; backend selection lives in
supermem.storage.vector_factory. Construction
sites should use ``create_vector_manager()`` so SUPERMEM_VECTOR_BACKEND is
honored.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Mapping

from supermem.config import (
    SUPERMEM_CHROMA_PATH,
    SUPERMEM_VECTOR,
    embedding_model_from_env,
    embedding_provider_from_env,
)
from supermem.core.vector_store import (
    VECTOR_SOURCE_KIND_OBSERVATION,
    VECTOR_SOURCE_KIND_SOURCE,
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

__all__ = ["ChromaManager", "resolve_embedder"]

# Collection metadata key under which the producing embedder's identity is
# persisted (canonical JSON string). Collections predating this key report
# provider="unknown-legacy".
_IDENTITY_KEY = "embedding_identity"
_DEFAULT_IDENTITY: dict[str, Any] = {"provider": "chroma-default-onnx-minilm"}


def resolve_embedder(provider: str, model: str) -> tuple[dict[str, Any], Any]:
    """Resolve the active embedder → ``(identity, embedding_function)``.

    Chroma-specific wrapper around :func:`get_embedder`: when no explicit
    provider resolves (fastembed absent), falls back to Chroma's built-in
    ONNX MiniLM with ``embed_fn=None``.
    """
    resolved = get_embedder(provider, model)
    if resolved is None:
        return dict(_DEFAULT_IDENTITY), None
    return resolved


def _import_chroma() -> Any:
    try:
        import chromadb

        return chromadb
    except ImportError:
        log.warning(
            "chromadb_unavailable",
            hint="Install with: uv add 'supermem-core[vector]'",
        )
        return None


class ChromaManager:
    """
    Optional ChromaDB vector store for semantic fuzzy search.

    Disabled by default (SUPERMEM_VECTOR=false) so personal users have
    zero extra dependencies. Enable with SUPERMEM_VECTOR=true.
    """

    _COLLECTION = "supermem_memory"

    def __init__(self, db_path: Path | None = None, *, enabled: bool | None = None):
        warnings.warn(
            "The Chroma vector backend is deprecated; use sqlite-vec (default) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._path = db_path or SUPERMEM_CHROMA_PATH
        # Construction-time resolution: explicit param wins, otherwise the
        # module-global flag (which tests patch per-module before construction).
        self._enabled = enabled if enabled is not None else SUPERMEM_VECTOR
        self._chroma = _import_chroma() if self._enabled else None
        self._client: Any = None
        self._collection: Any = None
        if self._enabled:
            self._active_identity, self._embed_fn = resolve_embedder(
                embedding_provider_from_env(), embedding_model_from_env()
            )
        else:
            # Tier disabled: skip embedder resolution so construction never
            # triggers provider I/O or a local model download.
            self._active_identity, self._embed_fn = {}, None

    def init(self) -> None:
        if not self._chroma:
            return
        try:
            self._path.mkdir(parents=True, exist_ok=True)
            self._client = self._chroma.PersistentClient(path=str(self._path))
            metadata: dict[str, Any] = {
                "hnsw:space": "cosine",
                _IDENTITY_KEY: format_identity(self._active_identity),
            }
            if self._embed_fn is not None:
                self._collection = self._client.get_or_create_collection(
                    name=self._COLLECTION,
                    metadata=metadata,
                    embedding_function=self._embed_fn,
                )
            else:
                self._collection = self._client.get_or_create_collection(
                    name=self._COLLECTION,
                    metadata=metadata,
                )
            stored = parse_stored_identity(
                (getattr(self._collection, "metadata", None) or {}).get(_IDENTITY_KEY)
            )
            if stored.get("provider") == "unknown-legacy":
                log.warning(
                    "chroma_legacy_collection_no_identity",
                    path=str(self._path),
                )
            elif stored != self._active_identity:
                log.warning(
                    "embedding_identity_mismatch",
                    stored=format_identity(stored),
                    active=format_identity(self._active_identity),
                )
            log.info("chroma_init", path=str(self._path))
        except Exception as exc:
            log.warning("chroma_init_failed", error=str(exc))
            self._client = None
            self._collection = None

    @property
    def available(self) -> bool:
        return self._chroma is not None and self._collection is not None

    @property
    def active_identity(self) -> dict[str, Any]:
        """Identity of the embedder this manager would embed with."""
        return dict(self._active_identity)

    def embedding_identity(self) -> dict[str, Any]:
        """Identity of the embedder that produced the collection's vectors.

        Reads persisted collection metadata; collections without the key
        (or with an unparseable value) report ``unknown-legacy``. When no
        collection is open, reports the resolved active identity.
        """
        if self._collection is not None:
            meta = getattr(self._collection, "metadata", None) or {}
            return parse_stored_identity(meta.get(_IDENTITY_KEY))
        return dict(self._active_identity)

    @classmethod
    def embedding_matches(
        cls,
        identity_a: Mapping[str, Any] | None,
        identity_b: Mapping[str, Any] | None,
    ) -> bool:
        """True when both identities are present and canonically equal.

        Seam for callers that must detect mismatched collections before
        mixing vectors from different embedding models.
        """
        return identity_matches(identity_a, identity_b)

    async def upsert_chunks(
        self,
        chunks: list[str],
        *,
        obs_id: int,
        source_uri: str | None = None,
        source_kind: str,
    ) -> None:
        """Store text chunks with caller-declared kind namespacing.

        IDs embed the canonical write key, so vault-controlled source names
        can never overwrite memory-owned observation rows at the ID level.
        NOTE: this deprecated compatibility backend does not migrate existing
        collections; pre-v2 Chroma caches should be deleted and reindexed.
        """
        if not self.available or not chunks:
            return
        canonical_uri = validate_vector_write(obs_id, source_uri, source_kind)
        try:
            ids: list[str] = []
            metadatas: list[dict[str, Any]] = []
            for i, chunk in enumerate(chunks):
                meta: dict[str, Any] = {
                    "chunk_index": i,
                    "source_uri": canonical_uri,
                    "source_kind": source_kind,
                    "obs_id": obs_id,
                }
                key = f"{source_kind}:{canonical_uri}_{i}"
                ids.append(key)
                metadatas.append(meta)
            self._collection.upsert(documents=chunks, ids=ids, metadatas=metadatas)
        except Exception as exc:
            log.warning(
                "chroma_upsert_failed",
                obs_id=obs_id,
                source_uri=canonical_uri,
                error=str(exc),
            )

    async def upsert_many(
        self, items: list[tuple[list[str], int, str | None, str]]
    ) -> None:
        """Bulk ingest as per-item ``upsert_chunks`` calls.

        Chroma has no batching advantage here — embedding happens inside its
        own collection pipeline — so the loop simply forwards each item.
        ``upsert_chunks`` isolates and logs its own errors, so one failing
        item never discards the rest of the batch.
        """
        for chunks, obs_id, source_uri, source_kind in items:
            await self.upsert_chunks(
                chunks,
                obs_id=obs_id,
                source_uri=source_uri,
                source_kind=source_kind,
            )

    async def search(self, query: str, limit: int = 10) -> list[tuple[int, float]]:
        """Semantic search. Returns ``(obs_id, distance)`` ranked by relevance.

        Distance is the cosine distance returned by Chroma (lower = closer).
        """
        if not self.available:
            return []
        try:
            n = min(limit, self._collection.count() or 1)
            results = self._collection.query(
                query_texts=[query],
                n_results=n,
                include=["metadatas", "distances"],
            )
            meta_lists = results.get("metadatas", []) or []
            dist_lists = results.get("distances", []) or []
            out: list[tuple[int, float]] = []
            seen: set[int] = set()
            for i, meta_list in enumerate(meta_lists):
                dist_list = (
                    dist_lists[i] if i < len(dist_lists) else [0.0] * len(meta_list)
                )
                for meta, dist in zip(meta_list, dist_list):
                    oid = meta.get("obs_id")
                    if oid is None:
                        continue
                    oid = int(oid)
                    if oid in seen:
                        continue
                    seen.add(oid)
                    out.append((oid, float(dist)))
            return out
        except Exception as exc:
            log.warning("chroma_search_failed", error=str(exc))
            return []

    async def has_any_vectors(self) -> bool:
        """Whether the collection currently contains any vector chunks."""
        if not self.available:
            return False
        try:
            return bool(self._collection.count())
        except Exception as exc:
            log.warning("chroma_vector_probe_failed", error=str(exc))
            return False

    async def has_any_source_vectors(self) -> bool:
        """Whether any source-document chunks exist (kind-aware post-v2).

        Legacy pre-v2 rows carry no kind metadata; count them as source rows
        so the vault force-reindex probe still fires for unmigrated caches.
        """
        if not self.available:
            return False
        try:
            got = self._collection.get(include=["metadatas"], limit=1)
            return bool(got and got.get("ids"))
        except Exception as exc:
            log.warning("chroma_vector_probe_failed", error=str(exc))
            return False

    async def indexed_observation_ids(self) -> set[int]:
        """Observation ids present as observation-kind rows (best effort)."""
        if not self.available:
            return set()
        try:
            got = self._collection.get(
                where={"source_kind": VECTOR_SOURCE_KIND_OBSERVATION},
                include=["metadatas"],
            )
            out: set[int] = set()
            for meta in got.get("metadatas", []) or []:
                oid = meta.get("obs_id")
                if oid is not None:
                    out.add(int(oid))
            return out
        except Exception as exc:
            log.warning("chroma_vector_probe_failed", error=str(exc))
            return set()

    async def delete_by_source(self, source_uri: str) -> None:
        """Remove source-kind vectors whose metadata ``source_uri`` matches.

        Scoped to ``source_kind='source'`` so vault-controlled entity names
        can never delete memory-owned observation rows.
        """
        if not self.available:
            return
        try:
            self._collection.delete(
                where={
                    "$and": [
                        {"source_uri": source_uri},
                        {"source_kind": VECTOR_SOURCE_KIND_SOURCE},
                    ]
                }
            )
        except Exception as exc:
            log.warning(
                "chroma_delete_by_source_failed", source_uri=source_uri, error=str(exc)
            )

    async def delete_obs(self, obs_id: int) -> None:
        if not self.available:
            return
        try:
            self._collection.delete(where={"obs_id": obs_id})
        except Exception as exc:
            log.warning("chroma_delete_failed", obs_id=obs_id, error=str(exc))
