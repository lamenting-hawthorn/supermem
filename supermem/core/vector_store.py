"""Canonical contract for vector storage backends used by retrieval tier 3."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

# Canonical internal source key namespace for observation vectors. The leading
# slash makes the key unrepresentable as a vault entity name: vault entities
# are relative path-like strings, and names starting with "/" or a URI-scheme
# shape are rejected by the vault indexer's reserved-namespace validation.
# The structural protection is the ``source_kind`` discriminator in the v2
# schema; the key shape is a second namespace-separation layer. There is no
# legacy ``obs://`` synonym: v1 caches are invalidated wholesale on open, so
# no legitimate pre-v2 rows survive to require compatibility.
OBSERVATION_SOURCE_URI_PREFIX = "/supermem/observations/"

VECTOR_SOURCE_KIND_OBSERVATION = "observation"
VECTOR_SOURCE_KIND_SOURCE = "source"


def observation_source_uri(obs_id: int) -> str:
    """Canonical internal vector source key for an observation."""
    return f"{OBSERVATION_SOURCE_URI_PREFIX}{int(obs_id)}"


def validate_vector_write(
    obs_id: int | None,
    source_uri: str | None,
    source_kind: str,
) -> str:
    """Validate one explicit vector write; return the canonical source_uri.

    Kind is caller-declared, never inferred: vault rows legitimately carry
    both an obs_id and an entity source_uri, so the two kinds are
    indistinguishable from parameter shape — inference was the original
    namespace-confusion hole.

    Rules:
    - ``obs_id`` is required: retrieval is obs-id-keyed, so rows without one
      can never surface and are dead weight.
    - ``source_kind='observation'``: the source_uri must be exactly the
      canonical internal key for this obs_id (or None, which derives it) —
      memory-owned rows live in a namespace vault entities cannot represent.
    - ``source_kind='source'``: the source_uri is required, non-empty, and
      must not enter the reserved observation namespace.
    - Anything else raises ValueError. Validation errors are programmer
      errors: they must propagate, never be swallowed by backend
      graceful-degradation handlers.
    """
    if obs_id is None:
        raise ValueError("vector writes require an obs_id — retrieval is obs-id-keyed")
    if source_uri is not None and source_uri == "":
        raise ValueError("vector source_uri must not be empty")
    if source_kind == VECTOR_SOURCE_KIND_OBSERVATION:
        canonical = observation_source_uri(obs_id)
        if source_uri is not None and source_uri != canonical:
            raise ValueError(
                f"observation-kind writes must use the canonical key "
                f"{canonical!r}, got {source_uri!r}"
            )
        return canonical
    if source_kind == VECTOR_SOURCE_KIND_SOURCE:
        if source_uri is None:
            raise ValueError("source-kind vector writes require a source_uri")
        if source_uri.startswith(OBSERVATION_SOURCE_URI_PREFIX):
            raise ValueError(
                f"source-kind source_uri {source_uri!r} must not enter the "
                "reserved observation namespace"
            )
        return source_uri
    raise ValueError(f"unknown vector source_kind {source_kind!r}")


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
        obs_id: int,
        source_uri: str | None = None,
        source_kind: str,
    ) -> None:
        """Store vector chunks associated with an observation or source.

        ``source_kind`` is caller-declared (``'observation'`` or ``'source'``),
        never inferred — see :func:`validate_vector_write`.
        """
        ...

    async def upsert_many(
        self, items: list[tuple[list[str], int | None, str | None, str]]
    ) -> None:
        """Bulk-ingest ``(chunks, obs_id, source_uri, source_kind)`` tuples.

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

    async def has_any_source_vectors(self) -> bool:
        """Whether any source-document (non-observation) chunks exist.

        Vault force-reindex probes must ignore observation-only caches:
        observation reconciliation backfills memory rows on open, and that
        must never trick the vault walk into skipping source reindexing.
        """
        ...

    async def delete_by_source(self, source_uri: str) -> None:
        """Delete all vector chunks for a source."""
        ...

    async def delete_obs(self, obs_id: int) -> None:
        """Delete all vector chunks for an observation."""
        ...
