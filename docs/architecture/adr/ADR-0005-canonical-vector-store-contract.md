# ADR-0005: Canonical backend-neutral vector-store contract

Date: 2026-11-28
Status: accepted

## Context

After round 2 the storage layer had one selection factory and two concrete
backends with a shared embedding owner, but consumers still depended on the
Chroma implementation by name:

- `HybridRetriever` and `VectorRetriever` constructors took a `chroma` keyword
  typed as `ChromaManager | None`, even though the factory could return a
  sqlite-vec manager or the unavailable sentinel.
- `mcp_server` and `worker` carried `_chroma`/`chroma` state regardless of the
  configured backend.
- `VaultIndexer` reached through the static type with dynamic
  `getattr(self._vector, "upsert_many", None)` capability detection and carried
  a duplicated per-file fallback loop for backends lacking native batching.

Naming a backend in the consumer contract couples every consumer to one
implementation, and dynamic attribute probing is exactly the kind of implicit
interface this governance effort exists to remove.

## Decision

Add `supermem/core/vector_store.py` defining a `runtime_checkable`
`VectorStore` protocol: initialisation, availability, embedding identity,
`upsert_chunks`, `upsert_many`, `search`, `delete_by_source`, `delete_obs`.
The protocol lives in `core` beside the retriever/storage/model contracts and
must not import storage implementations.

Make `upsert_many` a first-class contract member rather than an optional
capability. The sqlite-vec backend keeps its native batched implementation;
`ChromaManager` implements it as a per-item loop over `upsert_chunks` (which
already isolates and logs its own errors, so item-level failure isolation is
preserved exactly); `UnavailableVectorManager` no-ops. The contract documents
that one failing item must not discard the rest of the batch — isolation is
owned by the backend, not the caller.

Rename consumer state and constructor parameters from `chroma` to `vector`
across `HybridRetriever`, `VectorRetriever`, `VaultIndexer`, `mcp_server`,
`worker`, and the benchmark adapter. `VaultIndexer` now calls
`upsert_many` directly and the duplicated fallback loop is deleted. The MCP
startup log event becomes `vector_init_failed` (previously
`chroma_init_failed`); no structured log schema is documented externally.

`SUPERMEM_CHROMA_PATH` and Chroma-specific internals stay unchanged: they are
backend-specific configuration, correctly named after their backend.

## Consequences

- Consumers depend on one canonical contract; swapping or adding a backend no
  longer requires renaming consumer state or constructor keywords.
- The `chroma=` constructor keyword on `HybridRetriever` is removed. It was
  never documented outside internal docstrings and all in-repository callers
  are migrated; downstream consumers using it would need the new spelling.
- Dynamic attribute probing is gone from the indexer; an architecture test
  rejects `getattr(` in `supermem/indexer/vault.py` and protocol conformance
  is pinned for all three backends.
- The per-item Chroma fallback previously duplicated in the indexer is
  deleted; complexity moved into the backend that owns it.
- Bulk ingestion now has durable behavioral tests (fake-store integration
  through `walk()`, Chroma batch behaviour where chromadb is installed,
  unavailable-backend no-op).
