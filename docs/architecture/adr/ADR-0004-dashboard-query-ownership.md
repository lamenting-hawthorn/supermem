# ADR-0004: Keep dashboard SQL inside the storage owner

Date: 2026-11-28
Status: accepted

## Context

The Worker dashboard implemented `/sessions` and `/observations` by executing
SQL through `DatabaseManager._conn`. That bypassed the storage owner's
encapsulation, made schema evolution require coordinated transport edits, and
forced the transport to understand row/tuple layouts.

## Decision

Add two narrow public storage methods:

- `list_recent_sessions(limit)` for the dashboard session list and active-status counts;
- `list_active_observations(...)` for the paginated dashboard observation list.

Migrate the Worker endpoints to those methods. Preserve the existing management
meaning of active: `status = 'active'` only. Do not silently apply retrieval
visibility windows because future/expired-but-active rows may legitimately be
managed in the dashboard even though retrieval must not surface them.

The session list uses a limited inner query before joining/counting observations
so a small dashboard page does not aggregate the full history. Deterministic
`id DESC` tie-breakers are added only for equal timestamps, which were previously
ordered arbitrarily by SQLite.

Add an AST regression test rejecting external attribute access to private
`_conn` objects in production code.

## Consequences

- Worker no longer depends on SQLite connection internals for these endpoints.
- Endpoint response fields and status-active semantics are pinned by tests.
- Database schema/query changes for these dashboard concepts now have one owner.
- External `_ensure_init()` users in the indexer and benchmark adapters remain
  known violations and are tracked separately.
