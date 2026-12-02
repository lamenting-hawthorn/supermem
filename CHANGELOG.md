# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2026-12-03

### Added
- **Public Python SDK** (`supermem.Memory` / `supermem.SyncMemory`): the supported embedding surface for papers, VLMs, and agent frameworks. Five methods deep — `open`/`remember`/`recall`/`forget`/`close` (plus `recall_with_confidence`) — wrapping the canonical composition root so integrators never wire storage internals. `slot_key` writes route through atomic belief supersession, exact duplicates dedup, and retraction is idempotent. `SyncMemory` hosts a private event loop so the same surface works in plain scripts and Jupyter notebooks without `await` boilerplate.
- **Vector storage isolation architecture** (sqlite-vec schema v2), hardened through six rounds of independent adversarial verification: explicit `source_kind` discrimination makes vault-owned source rows and SDK observation rows collision-proof (including adversarial POSIX backslash filenames); physical inode ownership stamping converges case-variant/hardlink/symlink spellings of one database while foreign or legacy caches invalidate and rebuild; BEGIN IMMEDIATE serializes concurrent first-opens (MCP+Worker pair); ownership is enforced atomically on reads, writes, deletes, and introspection; partial schemas self-heal; observation reconciliation repairs missing rows and removes stale ones on open with a compensating retraction recheck; emptying a vault note deletes its stale vectors. Verification evidence: 17k concurrent same-owner searches with zero errors or leaks; foreign-owner takeover storms with zero cross-database contamination.
- Opt-in intent-gated ACT-R-style activation heat (`SUPERMEM_ACTIVATION_HEAT`, default off): frequency and evidence-freshness ordering boost bounded to ordering scores only (topical confidence untouched), anchored to the search `as_of` clock, force-closed under `valid_at`, gated to fire only on genuinely current-state queries (0/133 firing on temporal-reasoning benchmark questions; zero ordering changes across 90 control questions).

### Changed
- **Dependency split**: `pip install supermem` no longer forces the MCP server framework or the black formatter. The MCP server adapter moved to `pip install supermem[mcp]`; `supermem serve` prints an actionable error when the extra is missing. `supermem[all]` includes the mcp extra. **Migration note**: existing pip-installed MCP users must reinstall with `supermem[mcp]` when upgrading.

### Fixed
- SDK database paths canonicalize at construction (tilde/relative/case/symlink spellings converge on one vector cache); `*.vectors.db` is rejected as an authoritative database name; opening a database with the vector tier disabled never creates or mutates the sidecar cache.
- Corrupt vector caches degrade to FTS-only retrieval without breaking writes; composition closes the database on partial construction failure.

## [Unreleased]

### Added
- Write-time temporal grounding (`SUPERMEM_RESOLVE_RELATIVE_DATES`, default true): a deterministic pure-Python resolver annotates relative expressions inline with ISO dates against observation/session time while preserving the original words, remaining idempotent, and deliberately leaving vague terms such as "recently" unresolved.
- Typed memory graph edges: `entity_edges` now carries `edge_type` (legacy rows migrate as `wikilink`), recursive expansion can filter edge types, and a sibling `obs_edges` table stores observation-ID relationships. `obs_edges` is separate because entity edges are keyed by entity names and cannot faithfully represent memory-to-memory similarity/supersession. Revision writes record typed old-to-new `supersedes` edges.
- Optional write-time auto-related linking (`SUPERMEM_AUTO_RELATED_EDGES`, default true): the one existing vector conflict scan also links at most the top three active neighbors with cosine distance at most 0.55, without an additional vector search.
- Exact write deduplication (`SUPERMEM_EXACT_DEDUP`, default true) using an indexed SHA-256 digest of case/whitespace-canonicalized content; only active lifecycle-visible observations of the same type block duplicates, so superseded or expired copies can be rewritten and typed fact rows are not collapsed into their source episodes.
- Conservative opt-in semantic near-deduplication (`SUPERMEM_SEMANTIC_DEDUP`, default false): active same-type vector matches at cosine similarity 0.85 or higher are revised/superseded instead of duplicated.
- Provider-injected atomic fact extraction (`SUPERMEM_FACT_EXTRACTION`, default false) in `supermem.capture.fact_extractor`. No built-in LLM client ships; sync or async application providers return `(text, slot_key, observed_at)` facts, episodes write normally, facts use `obs_type="fact"`, provenance points at the episode observation, slot supersession retires stale facts, and provider/write failures only log warnings.
- Document-grouped contextual embedding seam in the sqlite-vec backend: embedders may expose an optional `embed_documents(docs: list[list[str]])` capability, in which case bulk and single-file ingestion pass chunks grouped by parent document (one inner list per source document, batching never splits a document) so document-aware embedding models can encode each chunk with its document context. Standard embedders without the capability are unaffected — same flattened batches, same call count, no extra embedding passes. No contextual embedder implementation ships yet; this is the plug-in seam only.
- Advisory retrieval confidence metadata on hybrid search, MCP `supermem_hybrid`, and Worker `/search`: `top_score`, `score_margin`, `lexical_overlap`, and `low_confidence`. The signals are computed once in the hybrid retriever, never filter or re-rank results, and give callers independent evidence for abstention decisions.

### Changed
- Replaced the archived KuzuDB graph backend with an `entity_edges` adjacency table in the authoritative SQLite database, recursive-CTE traversal, and a narrow backend-neutral `GraphStore` seam. Entity edges remain derived state re-extracted from `[[wikilinks]]` when the vault is reindexed, so no Kuzu data migration is required. The first schema upgrade marks existing entity rows dirty so the next vault walk repopulates edges even when file mtimes are unchanged.
- `SUPERMEM_VECTOR_MAX_DISTANCE` now defaults to a generous 0.55 recall floor for the default bge-small embedder rather than 0.35. The floor is explicitly model-specific recall control, not an abstention/confidence gate; other embedders still require their own calibration and `off` remains supported.
- Backup and restore now need only the vault plus the main SQLite database for lifecycle and graph state; there is no separate graph database directory.
- Vault FTS observations now use the configurable `SUPERMEM_MAX_OBS_CHARS` cap (default 65536) instead of a silent hardcoded 4096-character cutoff. Oversized files log entity name and original length; vector chunking continues to use the full privacy-filtered content.
- Worker `/index/rebuild` now forces a full vault reindex rather than depending on file-mtime dirty checks.

### Fixed
- Serialized every logical SQLite write through `DatabaseManager`'s write lock, including multi-statement transactions and initialization-time purge, so concurrent MCP/watchdog writers cannot interleave statements or commit/rollback another writer's transaction on the shared connection.
- CLI and Worker backups now use SQLite's online backup API instead of copying a live database file, preserving committed WAL-resident pages in a transactionally consistent snapshot; restore removes stale SQLite sidecar files before installing the snapshot.
- Deleting the derived `vectors.db` cache no longer leaves clean entity metadata preventing vector regeneration. Vault walks detect an empty vector cache and bypass dirty-skipping so vector search is rebuildable; documentation now distinguishes authoritative `supermem.db` state from the rebuildable vector cache.

### Removed
- Removed the `kuzu` dependency, `SUPERMEM_KUZU_PATH`, and separate graph-path configuration.

## [0.4.0] - 2026-09-24

### Added
- sqlite-vec vector backend as the default Tier-3 store (pluggable embedding providers: fastembed default, local OpenAI-compatible endpoints; chromadb demoted to optional `vector` extra).
- Flag-gated local cross-encoder reranker (`SUPERMEM_RERANKER`) over the top-50 fused candidates, backed by fastembed TextCrossEncoder.
- `SUPERMEM_VECTOR_MAX_DISTANCE` cosine-distance floor (default 0.35) so out-of-scope queries don't return nearest-neighbour noise.
- Digest-verifiable citations on `supermem_hybrid` via MCP `structuredContent`, plus a `verify_citation` tool that recomputes content/source digests.
- `MemoryCompressor.compress_to_budget`: bounded summaries that may archive sources only after a salient-term coverage gate and a pre-archive retrievability proof.
- Benchmark receipts now record injected-context accounting (chars + ~4-chars/token estimates, tokens per recall) and a context-rot probe (recall by context-size tercile).
- Observation provenance/lifecycle metadata, retraction audit storage, and active/retracted filtering across retrieval, timelines, and recent-session context.
- Local insight tools for open-task extraction, follow-up suggestions, and day summaries, exposed through MCP and the worker HTTP API.
- Worker endpoints for protected-resource metadata, local insights, and observation retraction.
- Security posture documentation covering current safeguards, limitations, and production hardening roadmap.
- Bounded ZIP validation and streamed extraction for Notion and Nuclino imports, including pre-open central-directory limits.
- Regression coverage for fail-closed MCP/Worker HTTP access, retired legacy transports, private vault reads, and ZIP import controls.
- Local subprocess coverage for the shipped primary MCP entrypoint: stdio
  initialize/tool listing/EOF cleanup and authenticated loopback HTTP startup,
  stateless repeated initialization, and SIGTERM lifecycle cleanup.

### Changed
- Hybrid retrieval fuses FTS and vector rankings concurrently via RRF (k=60) with graph expansion appended; lifecycle filtering runs after fusion.
- `supermem_hybrid` bench adapter exercises the production path (create_vector_manager + HybridRetriever) instead of hard-coded chroma.
- Hybrid retrieval now filters candidate IDs through lifecycle status before returning results.
- MCP rate limiting is keyed by client identity across tools rather than per tool.
- CI release jobs validate Docker/package builds on pull requests while pushing/publishing only on version tags.
- The agent executor is documented and hardened as a restricted local executor rather than a hostile-code sandbox.
- Primary MCP access now distinguishes trusted local stdio from authenticated loopback HTTP; HTTP is capped at retrieval Tier 3 and legacy HTTP/SSE adapters are disabled.
- Ordinary restricted-executor reads redact private blocks, and `update_file` rejects private-bearing files without mutation.
- Primary FastMCP transports now use the supported async lifespan and
  `run_async()` entrypoint rather than nesting a synchronous server runner in
  an event loop.
- Primary MCP HTTP now uses a stateless local profile, so authenticated
  initialize requests do not retain resumable protocol sessions. Worker
  observation listing returns active rows only.
- Retired HTTP/SSE adapters reject without parsing request bodies, and the
  restricted executor denies direct platform raw-I/O module imports.
- All supported retrieval paths are capped at Tier 3. Tier 4/raw-vault Agent
  navigation now fails closed pending a source-aware lifecycle broker; no Agent
  model reply or `agent_reply` observation is produced by this compatibility
  path.

### Fixed
- Archive restore rejects absolute and traversal paths before writing into the vault.
- Retraction invalidates derived session summaries and stores reasons outside FTS to avoid re-indexing sensitive values.
- Restricted executor wrappers cover common lower-level filesystem APIs reachable through import-hook globals.

## [0.3.1] - 2026-06-10

### Fixed
- Dependency cleanup: removed heavy vLLM/CUDA requirements from core dependencies; moved to `[local]` extra for local model users
- Docker image: explicit tag `ghcr.io/lamenting-hawthorn/supermem:0.3` for clarity
- CI: lightweight test pipeline, no GPU dependencies

## [0.3.0] - 2026-06-10

### Added
- Published to PyPI: `pip install supermem` now works
- Docker: `ghcr.io/lamenting-hawthorn/supermem:0.3` with multi-stage build, sub-200MB base image
- CI health checks: `pytest` coverage gate at 60%, ruff + black + mypy on every PR
- New MCP tool `supermem_hybrid`: token-efficient, returns observation IDs first, latency metadata second
- Progressive disclosure pattern documented for MCP tool usage

### Changed
- README: restructured Quick Start with pip as primary, Docker as production alternative
- Download badge: 140+ pulls from GHCR now displayed in README
- Four-tier retrieval short-circuit rule clarified in all docs

## [0.2.0] - 2026-04-07

### Added
- **Ambient memory injection** via Claude Code hook system — automatically surfaces relevant observations during user prompts without requiring explicit memory queries
- **TTL-based observation expiry** — configure retention via `SUPERMEM_OBS_TTL_DAYS` (default: 90 days); automatic cleanup on startup and via worker API
- **Parallel retrieval tiers** — hybrid retrieval (FTS5 → graph → vector → agent) now runs in parallel for sub-100ms queries
- **New hooks system** (`supermem/hooks/`) — `inject.py` reads user prompts from stdin, searches local SQLite, injects observations as system context
- **ServerContext extraction** — refactored MCP server to isolate initialization and startup failure handling
- **Comprehensive test coverage** — 522 new lines of MCP server tests, database tests, vault indexer tests; all observation expiry paths covered

### Changed
- **Rate limiter** — split per-user and per-endpoint limits for better control and clearer semantics
- **Vault indexer** — mtime-skip optimization to reduce redundant indexing; `get_entity_last_indexed` now cached
- **Startup robustness** — clear separation of startup failures (auth, db, config) vs. runtime errors

### Fixed
- Black formatting alignment across all Python files

## [0.1.0] - 2025-02-25

### Added
- Initial release: supermem v2 — four-tier retrieval architecture (FTS5 → graph → vector → agent)
- MCP server (stdio + HTTP transports) exposing agent as memory tool
- Hybrid storage: SQLite (FTS5), Kuzu (graph), Chroma (vector)
- Session tracking and observation recording
- Memory import connectors (ChatGPT, Notion, Nuclino, GitHub, Google Docs)
- `supermem` CLI with serve, chat, backup, restore, connect commands
- Worker HTTP API (`:37777`) for search, indexing, health checks
