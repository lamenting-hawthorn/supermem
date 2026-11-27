# ADR-0006: Complete database ownership of entity metadata and lifecycle administration

Date: 2026-11-28
Status: accepted

## Context

`DatabaseManager` already owned lifecycle mutations (retract, archive,
validity windows) and entity writes (`upsert_entity`), but six external
callers reached past the public interface through the private
`_ensure_init()` connection factory:

- `VaultIndexer` read and deleted `entity_metadata` rows with hand-written SQL
  because the owner exposed no read/list/delete complements.
- The benchmark adapter stamped `observed_at`, forced expiry, looked up active
  observations by content substring, and re-queried temporal fields with raw
  per-id SQL.

Schema knowledge was therefore split between the owner and its consumers: a
column rename or constraint change would break the indexer and the benchmark
harness in ways no type check or ownership test could catch.

## Decision

Complete the owner's public surface with five narrow methods that follow the
existing `set_validity_window` conventions:

- `list_entity_metadata()` / `delete_entity(name)` — the missing read/delete
  complements of the entity-metadata CRUD family.
- `expire_observation(obs_id, expires_at)` — completes the lifecycle
  administration family alongside retraction, archiving, and validity windows.
- `set_observed_at_for_source(source_id, observed_at)` — backdating for
  imported historical content whose observation time is known only after
  ingestion.
- `find_active_observation_by_content(substring)` — oldest status-active
  substring match, explicitly management-style semantics (status only, no
  expiry/validity windows), consistent with `list_active_observations`.

Migrate all six external callers. The benchmark's temporal re-query in
`retrieve_with_bound` needs no new API: every id it handles has already passed
the retrieval active clause inside `retrieve()`, so the public batch
`get_observations` returns exactly the rows the raw re-query used to see.

Extend the architecture scan to reject external `_ensure_init` access across
all production roots including `benchmarks/`.

## Consequences

- No code outside `DatabaseManager` touches `_conn` or `_ensure_init`;
  both constraints are machine-enforced.
- The indexer's `_remove_entity_metadata` docstring no longer apologises for
  bypassing encapsulation.
- Benchmark fixture manipulation (expiry, backdating, substring targeting) is
  pinned by the owner's unit tests instead of depending on schema internals.
- Discovered but out of scope: `benchmarks/compare_runner.py` cannot load
  `bm0-local` because the frozen dataset uses `id` where the loader expects
  `query_id`; this predates the round and is tracked in the task pool.
