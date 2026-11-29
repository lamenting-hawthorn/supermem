"""Canonical contract for vector storage backends used by retrieval tier 3."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class VectorStore(Protocol):
    """Minimal backend-neutral vector-store surface.

    Implementations encapsulate backend-specific embedding, persistence, and
    failure behavior. Retrieval and indexing depend only on this contract.
    """

    def init(self) -> None:
        """Initialize backend resources; implementations should degrade safely."""
        ...

    @property
    def available(self) -> bool:
        """Whether the backend can currently serve vector operations."""
        ...

    @property
    def active_identity(self) -> dict[str, Any]:
        """Identity of the embedder that new writes would use."""
        ...

    def embedding_identity(self) -> dict[str, Any]:
        """Identity of the embedder that produced the stored vectors."""
        ...

    async def upsert_chunks(
        self,
        chunks: list[str],
        *,
        obs_id: int | None = None,
        source_uri: str | None = None,
    ) -> None:
        """Store vector chunks associated with an observation or source."""
        ...

    async def upsert_many(
        self, items: list[tuple[list[str], int | None, str | None]]
    ) -> None:
        """Bulk-ingest ``(chunks, obs_id, source_uri)`` triples.

        Backends with native batching override the per-item behaviour for
        efficiency; simpler backends loop over :meth:`upsert_chunks`. Errors
        for one item must not discard the remaining items.

        Each item's chunk list is exactly one source document: embedders
        exposing the optional ``embed_documents`` capability receive chunks
        grouped by this item boundary, so one item must never mix chunks
        from multiple documents.
        """
        ...

    async def search(self, query: str, limit: int = 10) -> list[tuple[int, float]]:
        """Return ``(observation_id, distance)`` pairs ordered by relevance."""
        ...

    async def has_any_vectors(self) -> bool:
        """Whether the derived vector cache currently contains any chunks."""
        ...

    async def delete_by_source(self, source_uri: str) -> None:
        """Delete all vector chunks for a source."""
        ...

    async def delete_obs(self, obs_id: int) -> None:
        """Delete all vector chunks for an observation."""
        ...
