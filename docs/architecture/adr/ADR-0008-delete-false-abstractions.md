# ADR-0008: Delete the false connector and storage abstractions

Date: 2026-11-28
Status: accepted

## Context

Two files in `supermem/core/` were speculative abstractions that never
converged with reality:

- `core/connector.py` (`BaseConnector`) declared itself the successor of
  `memory_connectors/base.py` (`BaseMemoryConnector`) — "supersedes
  memory_connectors/base.py for v2 connectors" — yet gained zero
  implementations in the entire codebase. All five real connectors subclass
  `BaseMemoryConnector` and invoke `VaultIndexer.index_paths()` directly.
  Two parallel connector contracts existed, one of them pure noise.
- `core/storage.py` (`BaseStorage`) documented itself as "implemented by
  DatabaseManager, KuzuGraphManager, ChromaManager"; only DatabaseManager
  inherited it, and no consumer ever used it polymorphically. Its contract
  forced two shallow, leaky forwarding methods onto DatabaseManager:
  `write(record)` (a `_table`-key router with zero callers) and `read(id)`
  (a one-liner over `get_observations` that silently cannot read
  lifecycle-inactive rows — a leaked implementation detail masquerading as
  a generic contract).

Applying the deletion test: removing both abstractions makes complexity
disappear; nothing spreads to callers because no caller depends on the
polymorphic surface.

## Decision

Delete `supermem/core/connector.py` and `supermem/core/storage.py` outright,
along with the dead `write`/`read` forwarding methods on DatabaseManager.

Keep as concrete DatabaseManager methods, because they have real direct
consumers independent of the ABC:

- `delete(id)` — hard deletion used by retrieval-exclusion regression tests;
- `health()` — used by the Worker `/health` endpoint.

`memory_connectors/base.py` (`BaseMemoryConnector`) is the single canonical
connector contract; an architecture test now pins that every
`memory_connectors/*/connector.py` class subclasses it and that neither
parallel abstraction can reappear in core. CONTRIBUTING.md is updated to
describe the real core contract surface.

## Consequences

- One canonical connector contract; one less parallel inheritance surface.
- DatabaseManager's public interface is now entirely real: every method has
  consumers and semantics honest about lifecycle behaviour.
- Downstream consumers hypothetically subclassing the deleted ABCs would
  break; both were undocumented, had zero in-repository implementations,
  and the connector one was self-described as unfinished migration
  scaffolding. Recorded as a note alongside decisions D6/D7.
- `VectorStore` (round 4) demonstrates the bar a core contract must meet:
  multiple real implementations consumed polymorphically through the
  abstraction. Anything weaker does not belong in `core/`.
