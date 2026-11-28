# ADR-0009: Canonical memory-store composition

Date: 2026-11-28
Status: accepted

## Context

The MCP server and the Worker HTTP API each wired the same storage substrate
by hand — database, graph, vector backend, hybrid retriever — and each
re-implemented retraction as a two-store coordination (SQLite lifecycle
status, then vector cleanup). The copies had already drifted:

- MCP degraded gracefully when graph/vector initialisation failed; the Worker
  let the same exceptions crash startup — despite its own `/health` endpoint
  defending against a missing vector backend, evidence the crash was never
  intended behaviour.
- Retraction ordering and failure semantics were duplicated line-for-line in
  two transports, so any change (a third store, new cleanup ordering) would
  have to be made twice in lockstep.

`HybridRetriever` also carried a vestigial `memory_path` constructor
parameter that was explicitly discarded (`del memory_path`) — dead weight
from the removed tier-4 design.

## Decision

Add `supermem/composition.py` owning construction order, degradation policy,
and cross-store operations:

- `open_memory_stores()` — database failure is critical and propagates;
  graph/vector failures are logged and degrade to unavailable/None;
  the retriever is wired from the same instances.
- `MemoryStores.retract_observation()` — lifecycle status in SQLite first,
  vector cleanup best-effort after, vector failure never undoes a retraction,
  cleanup skipped when the observation does not exist.
- `MemoryStores.close()` — canonical shutdown.

Both composition roots (MCP server, Worker) migrate: they call
`open_memory_stores()` and destructure the result, delegate retraction and
shutdown, and no longer construct `DatabaseManager`/`create_vector_manager`/
`HybridRetriever` directly — pinned by an architecture test.

The dead `memory_path` parameter is removed from `HybridRetriever` (internal,
undocumented, every caller migrated).

Intentional behaviour change in a failure edge case: the Worker now degrades
on graph/vector initialisation failure instead of crashing at startup,
matching the MCP policy and the Worker's own health-check shape.

CI lint coverage is extended to `worker/` and `benchmarks/` (both already
clean) after this round surfaced a dead import the lint gap had let through;
`memory_connectors/` has 73 pre-existing violations and is tracked as A10.

## Consequences

- Store wiring policy has exactly one implementation; a future backend or
  degradation-policy change touches one file.
- Retraction semantics are pinned once in `tests/unit/test_composition.py`;
  transport tests verify delegation rather than re-testing coordination.
- The destructured flat fields in each server remain for their many tool/
  route handlers — they are consistent references to the same objects, not
  parallel state.
