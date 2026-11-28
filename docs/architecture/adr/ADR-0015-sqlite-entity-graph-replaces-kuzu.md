# ADR-0015: SQLite entity graph replaces Kuzu

Date: 2026-11-28
Status: accepted

## Context

The embedded Kuzu dependency is archived and unmaintained upstream since October
2025. Keeping it as a required dependency leaves the project exposed to an
unsupported native/database binding for a small derived-index responsibility:
directed adjacency between markdown entities extracted from `[[wikilinks]]`.

The graph tier also did not contribute a measurable benchmark advantage in the
current harness. It remains useful as cheap post-fusion enrichment for wikilinked
vaults, but it does not justify a separate embedded graph database.

Kuzu introduced operational and correctness costs disproportionate to that role:
entity metadata lived in SQLite while nodes and edges lived in a second store,
so the two could drift; backup and restore had an additional graph-directory
surface; graph initialization could fail independently of the authoritative
database; and edge writes were outside the SQLite lifecycle database's ACID
boundary.

SQLite lifecycle state is already authoritative. Wikilink edges are derived,
rebuildable state rather than independent user data.

## Decision

Store entity adjacency in the authoritative SQLite database:

- Add `entity_edges(src, dst, anchor)` with `PRIMARY KEY (src, dst)` and an
  index on `src`.
- Keep `entity_metadata` unchanged as the entity registry. `entity_edges` has no
  foreign key to it because a wikilink may point at a note that does not exist
  yet; dangling edges are meaningful and preserve the previous `MERGE`-like
  semantics.
- Implement directed bounded traversal with a recursive SQLite CTE in
  `DatabaseManager.expand_entity_names`. Expansion excludes seed entities and
  naturally terminates because depth is bounded.
- Keep all SQL for the main database inside `DatabaseManager`. No other
  production module executes SQL against that database or touches its private
  connection.
- Replace the concrete graph manager with a thin `SqliteGraphStore` that
  delegates to `DatabaseManager` through the narrow, backend-neutral
  `GraphStore` protocol. That protocol is the single swap-point seam for a
  future LadybugDB backend; LadybugDB is not adopted now.
- Make graph operations async at the protocol boundary. Vault indexing awaits
  edge replacement and removal, while retrieval awaits recursive expansion.

No data migration reads or imports Kuzu state. Edges are derived from
`[[wikilinks]]` in vault markdown and are repopulated by reindexing.
`DatabaseManager.init` creates the new table idempotently for new and existing
SQLite databases. When it first adds `entity_edges` to an existing database, it
marks existing entity rows dirty so the next vault walk re-extracts wikilinks
instead of skipping unchanged files; this updates indexing bookkeeping only and
does not read Kuzu data.

## Consequences

- The archived Kuzu dependency, `SUPERMEM_KUZU_PATH`, separate graph paths, and
  independent graph initialization failure mode are removed.
- Entity edges now share the main SQLite database file, so the existing
  vault-plus-SQLite backup surface covers graph state without a separate graph
  directory.
- Edge writes and lifecycle state live in the same authoritative store. SQLite
  remains the sole owner of main-database SQL and transactional boundaries.
- Recursive CTE traversal is sufficient for the current post-fusion enrichment
  use case and keeps small personal-memory graphs simple and inspectable.
- Cross-store drift between entity metadata and graph edges is reduced because
  both representations live in one database, even though edges intentionally
  allow dangling destinations.
- Reindexing remains the supported repair path: because edges are derived state,
  no Kuzu-reading migration code is needed or provided.
- If a future product or benchmark need outgrows SQLite recursive traversal,
  a LadybugDB implementation can be introduced behind `GraphStore` without
  changing indexer or retrieval callers.
