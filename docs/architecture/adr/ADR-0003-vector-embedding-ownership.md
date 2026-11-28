# ADR-0003: Separate embedding ownership from vector backend selection

Date: 2026-11-28
Status: accepted

## Context

`supermem.storage.vector_factory` originally contained both embedding-provider
resolution/identity logic and vector-backend selection. The concrete backends
imported those helpers from the factory, while the factory imported the
backends to construct them. This formed a logical dependency cycle and made
the factory both a shared low-level utility module and a high-level composition
seam.

## Decision

Move embedding-provider resolution, embedding identity serialization/parsing,
and embedding-function implementations into `supermem/storage/embedding.py`.
Keep backend selection and the unavailable-backend implementation in
`supermem/storage/vector_factory.py`. Concrete backends depend on the embedding
module; only the factory depends on concrete backends. Factory backend imports
remain function-local to preserve the previous late-binding and monkeypatching
semantics.

Migrate in-repository construction callers to import `create_vector_manager()`
directly from `supermem.storage.vector_factory`. Do not preserve indirect
re-exports through `supermem.storage.vector`; those re-exports were internal
implementation details and keeping them would recreate ambiguous ownership.

Add architecture tests that reject backend-to-factory imports and any dependency
of the embedding module on backends or the factory. Add behavior tests pinning
live endpoint-base-url resolution and mutable default vector-path resolution.

## Consequences

- The vector storage package no longer has an exact or logical module cycle.
- Embedding behavior is unchanged; code moved without provider logic edits.
- sqlite-vec remains the default backend and Chroma remains the legacy optional
  compatibility backend.
- `supermem.storage.vector` now exposes the Chroma backend rather than acting
  as an additional factory facade.
- A downstream consumer importing embedding helpers from their old internal
  module paths would need to import them from `supermem.storage.embedding`.
  That potential undocumented compatibility risk is tracked as a pending
  decision rather than preserved as a duplicate facade.
