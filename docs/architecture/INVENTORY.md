# Architecture inventory

Date: 2026-11-28
Baseline: `chore/architecture-governance` at `bec25c0`, created in the isolated
worktree `/Users/raghav/Supermem/supermem-architecture`.

## Product and business constraints

supermem is a local-first personal memory system. The supported product surface is:

- markdown vault indexing into lifecycle-aware SQLite FTS5, SQLite entity-graph expansion, and optional vector search;
- retrieval through the primary FastMCP server over trusted local stdio or authenticated loopback HTTP;
- an optional authenticated loopback Worker HTTP API/dashboard;
- import connectors that convert external data into editable markdown in the vault;
- benchmark harnesses that prove retrieval, lifecycle, citation, and regression behavior.

Important constraints:

- all supported retrieval is capped at Tier 3;
- retracted, superseded, archived, expired, and not-yet-valid memories must not surface;
- raw-vault Tier 4 Agent navigation is disabled until a source-aware lifecycle broker exists;
- the retained executor is not hostile-code isolation and is not a supported memory path;
- HTTP is local/static-bearer only, not multi-tenant production authentication;
- vault markdown remains human-editable and connectors should not write directly to retrieval stores.

## Current module map

| Area | Modules | Current responsibility |
| --- | --- | --- |
| CLI / composition | `supermem/__main__.py`, `chat_cli.py` | process entry points, backup/restore/connect commands |
| MCP transport | `mcp_server/server.py` | FastMCP tools, auth/rate limiting, startup composition, citation formatting |
| Legacy transport compatibility | `mcp_server/http_server.py`, `mcp_http_server.py`, `mcp_sse_server.py` | disabled fail-closed compatibility surfaces |
| Worker transport | `worker/app.py` | FastAPI dashboard/API, startup composition, auth, backup, insights, retraction |
| Retrieval | `supermem/retrieval/` | FTS, graph expansion, vector search, RRF hybrid fusion, optional rerank, disabled Tier 4 adapter |
| Storage authority | `supermem/storage/database.py` | SQLite schema, lifecycle rules, FTS projection, sessions, observations, slot revisions, exact-dedup digests, summaries, entity metadata, entity/observation edge tables |
| Derived graph | `supermem/storage/graph.py` | Typed SQLite entity adjacency/wikilink expansion; observation-ID edges are queried through `DatabaseManager` and graph retrieval |
| Derived vectors | `supermem/storage/vector*.py` | embedding identity/providers, sqlite-vec default backend, legacy Chroma backend, backend selection |
| Vault indexing | `supermem/indexer/vault.py` | markdown scan, private stripping, wikilink extraction, SQLite/graph/vector projection updates, watcher |
| Capture | `supermem/capture/` | observation writes, write-time relative-date grounding, optional provider fact extraction, compression, sessions, timelines, deterministic local insights |
| Models | `supermem/core/model_client.py`, `supermem/model/base.py` | model-client contract and provider implementations |
| Privacy | `supermem/privacy/filter.py` | `<private>` stripping and private-content detection |
| Legacy agent | `agent/` | disabled raw-vault compatibility shell and restricted local executor |
| Connectors | `memory_connectors/` | import pipelines for ChatGPT, Notion, Nuclino, GitHub, Google Docs |
| Benchmarks | `benchmarks/`, `supermem/local_cited_memory.py` | BM-0 and competitive benchmark harnesses, datasets, scoring, adapters |
| Hooks | `supermem/hooks/` | standalone Claude Code prompt-injection and session-stop scripts |

## State ownership map

| State | Authoritative owner | Derived / duplicate state |
| --- | --- | --- |
| Observation content and lifecycle | `observations` table in SQLite | `content_fts` projection, vector chunks, graph entity links, canonical exact-dedup digest |
| Observation relationships | `obs_edges` table in SQLite | graph expansion results; separate from name-keyed `entity_edges` because similarity/supersession joins observation IDs |
| Observation retraction audit | `retraction_audit` table | none |
| Session state and summaries | `sessions`, `summaries` tables | worker/MCP in-memory session id during process lifetime |
| Vault source content | markdown files in configured vault | indexed `entity_content` observations, `entity_edges` adjacency, vector chunks |
| Entity indexing metadata | `entity_metadata` table | `entity_edges` adjacency |
| Vector embedding identity | sqlite-vec metadata or Chroma collection metadata | active provider resolution in `vector_factory.py` |
| Runtime service objects | MCP `ServerContext`; worker module globals | duplicated composition logic across MCP and worker |
| Configuration | intended owner `supermem/config.py` | direct `os.getenv` use in hooks, rerank, MCP transport, logging, agent settings, benchmark adapters |
| BM-0 benchmark truth ledger | `bm0_*` tables in `supermem/local_cited_memory.py` | disposable BM-0 FTS projection |

### Authoritative database versus rebuildable vector cache

`supermem.db` is the authoritative SQLite database for observations, lifecycle
state, sessions, summaries, retraction audit records, and entity-indexing
metadata. It also physically contains projections such as `content_fts` and
`entity_edges`; those tables are logically derived from observations/vault
wikilinks even though they live in the authoritative file. Because the database
runs in WAL mode, file-level copies of only `supermem.db` can omit committed
pages still present in `supermem.db-wal`. CLI and Worker backups therefore use
SQLite's online backup API to archive a transactionally consistent snapshot,
and restore removes stale `-wal`/`-shm`/`-journal` sidecars before installing
that single-file snapshot.

`vectors.db` is not authoritative. It is a sqlite-vec-derived cache of embeddings
for indexed content and may be deleted or omitted from archives. An empty or
missing vector cache is detected by vault walks and bypasses mtime dirty-skipping
so the cache is regenerated from the vault/authoritative database; the Worker
`/index/rebuild` endpoint also forces a full reindex. Do not merge vectors into
`supermem.db`: keeping the large rebuildable embedding cache separate preserves
the lifecycle database as the small authoritative store.

## Dependency direction observed

Intended direction:

`transports/connectors/benchmarks -> application services -> retrieval/indexer/capture -> storage/model/privacy -> core contracts/config`

Observed deviations:

- `supermem.core.model_client` imports `supermem.model.base`, while `supermem.model.base` implements the core contract (exact module cycle).
- `supermem.storage.vector`, `vector_factory`, and `vector_sqlite` form an exact module dependency cycle, partly hidden by lazy imports.
- `supermem.retrieval.agent` imports the legacy `agent` package while `agent.engine` and `agent.tools` import `supermem.privacy`, creating a cross-package `supermem <-> agent` cycle.
- `memory_connectors.memory_wizard` imports `mcp_server.scripts.memory_setup`, coupling an import connector UI to MCP setup scripts.
- `worker/app.py` and `supermem/indexer/vault.py` access `DatabaseManager` private state/methods; benchmark adapters do the same.

## Duplicate or parallel implementations

| Semantic responsibility | Implementations | Assessment |
| --- | --- | --- |
| Connector abstraction | `supermem/core/connector.py` and `memory_connectors/base.py` | `BaseConnector` claims to supersede `BaseMemoryConnector` but has no connector implementations or callers. |
| Connector CLI | `supermem connect` in `supermem/__main__.py` and `memory_connectors.memory_connect` / Makefile `connect-memory` | parallel registries, validation, auth handling, and connector options. |
| Generic storage contract | `supermem/core/storage.py` and concrete domain-specific `DatabaseManager` API | only SQLite implements it; generic `write/read/delete` are mostly test-only. Contract falsely claims graph/vector implement it. |
| Startup composition | `mcp_server/server.py` and `worker/app.py` | duplicated database/graph/vector/retriever construction with different failure behavior. |
| Retrieval insight endpoints | MCP tool functions and Worker endpoints | same extraction logic duplicated at transport level rather than shared application service. |
| Retraction side effects | MCP `retract_observation` and Worker `/observations/{id}/retract` | both independently delete vectors after database retraction. |
| FTS query/lifecycle access | `DatabaseManager.fts_search` and raw SQL in `supermem/hooks/inject.py` | hook bypasses lifecycle filtering and uses different query semantics. |
| Observation writes | `DatabaseManager.write_observation` and raw SQL in `supermem/hooks/learn.py` | hook duplicates schema/FTS write logic and can drift. |
| SQLite/FTS retrieval truth | production `DatabaseManager` and BM-0 `LocalCitedMemory` | intentionally separate benchmark truth slice, but packaged as a production-sounding top-level module. |
| Vector manager surface | `ChromaManager`, `SqliteVecManager`, `UnavailableVectorManager` | explicit `VectorStore` protocol, but some caller/test naming still reflects the legacy Chroma backend. |
| LLM clients | `supermem/model/base.py` and legacy `agent/model.py` | legacy client remains because disabled Agent shell/tests reference it; not a supported memory path. |
| Version truth | `pyproject.toml` `0.4.0`, `supermem/__init__.py` `0.3.1`, worker FastAPI version `2.0.0` | three conflicting version sources. |

## Technology choices currently coexisting

- SQLite/FTS5: canonical production storage and keyword retrieval.
- sqlite-vec: default vector store.
- ChromaDB: optional legacy vector backend retained as an explicit compatibility backend.
- SQLite recursive CTEs: entity-graph adjacency and traversal in the authoritative database.
- fastembed: default local embedding and rerank provider.
- OpenAI-compatible endpoints: remote/local embedding and LLM providers.
- FastMCP stdio/loopback HTTP: primary MCP transport.
- FastAPI/uvicorn: optional Worker dashboard/API.
- Legacy HTTP/SSE wrappers: intentionally disabled compatibility surfaces.
- Restricted local executor: retained legacy/internal utility, not supported memory retrieval.

## Key deviations from standards

1. Exact module cycles in model and vector packages.
2. Cross-package `supermem <-> agent` dependency cycle through disabled Tier 4 compatibility code.
3. Configuration is not a single source of truth in practice; direct environment access bypasses `config.py`.
4. Version identifiers conflict.
5. Generic naming/types still assume Chroma even though sqlite-vec is the canonical backend.
6. Private database internals are used outside the storage module.
7. Standalone hooks bypass the lifecycle authority.
8. Transport layers duplicate composition/application behavior.
9. Dead or false abstractions (`BaseConnector`, much of `BaseStorage`) add architecture noise.
10. Connector subsystem has duplicated CLIs and legacy pipelines; ChatGPT `.zip` support appears inconsistent with the parser's directory expectations.
11. Documentation still contains stale short-circuit wording even though retrieval now fuses concurrently.
12. `supermem/local_cited_memory.py` is a benchmark-owned implementation packaged as if it were a production memory service.

## Baseline verification

Executed in the isolated worktree with Python 3.11.15:

- `uv sync --frozen --python /Users/raghav/.local/bin/python3.11` — passed
- `uv run pytest tests/ -q --cov=supermem --cov=agent --cov-report=term-missing --cov-fail-under=60` — 493 passed, 6 skipped, coverage 69.69%
- `uv run black --check .` — passed
- `uvx --from ruff==0.15.12 ruff check supermem/ agent/ mcp_server/` — passed
- `uvx --from mypy==1.20.2 mypy supermem/ --ignore-missing-imports --follow-imports=skip --no-error-summary` — passed

Full log: `artifacts/architecture-governance-baseline.log` (local, gitignored).
