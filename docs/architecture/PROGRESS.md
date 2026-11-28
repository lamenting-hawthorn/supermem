# Architecture governance progress

## 2026-11-28 — Round 0: baseline and inventory

- Created isolated worktree `/Users/raghav/Supermem/supermem-architecture` on branch `chore/architecture-governance` from `fix/longmemeval-harness` (`bec25c0`).
- Established that the two existing checkouts are worktrees of one repository; `supermem-p0` is the active benchmark/harness branch and `supermem` is the main checkout.
- Baseline verification is green: 493 passed, 6 skipped, coverage 69.69%; black, ruff, and mypy passed under Python 3.11.15.
- Built the initial architecture inventory, state ownership map, duplicate implementation list, dependency deviation list, and task pool.
- No production code changed in this round.

### Evidence boundary

Local static inspection plus local unit/integration tests. No external service, production deployment, or real provider credentials were exercised.

## Refactoring rounds

### Round 1 — invert model provider selection

- Added a failing architecture-boundary test showing that `supermem/core/model_client.py` imported provider implementations.
- Added a failing behavior test for environment-selected client construction.
- Removed the factory from the core `BaseModelClient` contract and added `create_model_client_from_env()` in the implementation layer.
- Migrated the only in-repository caller (`mcp_server/server.py`).
- Added `llm_provider_from_env()` to the centralized configuration module.
- Independent review found two test-hardening issues and one potential downstream compatibility risk. The architecture AST test was strengthened for relative/alias imports and repository anchoring; the live-provider test now explicitly separates frozen module state from live environment state. The compatibility risk is recorded as pending decision D6 because `from_env()` was undocumented and had no in-repository callers.
- Targeted verification passed before the full suite: 94 passed, 2 skipped; black, ruff, and mypy passed for the touched surfaces. Final full-suite verification: 495 passed, 6 skipped, coverage 69.73%; the only warnings are the pre-existing Pydantic/FastAPI deprecations.
### Round 2 — separate vector embedding ownership from backend selection

- Added a failing architecture test showing that both vector backends imported their selection factory.
- Moved embedding-provider resolution and identity persistence into canonical owner `supermem/storage/embedding.py` without changing provider behavior.
- Reduced `supermem/storage/vector_factory.py` to backend selection plus the unavailable backend; concrete backends no longer import it.
- Migrated all in-repository `create_vector_manager()` callers to the factory module and removed the ambiguous re-export surface from `supermem/storage/vector.py`.
- Independent review identified late-binding risk from eager backend imports, missing architecture coverage for the new embedding module, and missing behavior tests for live endpoint/path resolution. All three were addressed; undocumented downstream helper-import compatibility is recorded as pending decision D7.
- Targeted verification: 134 passed, 4 skipped across architecture/vector/hybrid/rerank/MCP tests; black, ruff, and mypy passed for touched surfaces. Final full-suite verification: 499 passed, 6 skipped, coverage 69.40%; the only warnings are the pre-existing Pydantic/FastAPI deprecations.
### Round 3 — encapsulate Worker dashboard queries

- Added failing tests for missing database-owned dashboard methods and external private-connection access.
- Added `DatabaseManager.list_recent_sessions()` and `DatabaseManager.list_active_observations()`; migrated `/sessions` and `/observations` off `_db._conn`.
- Preserved the dashboard's status-based active semantics and response fields; added tests proving retrieval-invisible but status-active rows remain manageable.
- Independent review found a full-history aggregate regression in the first consolidated SQL shape. The final query limits recent sessions before joining/counting and keeps response shapes pinned. The architecture scan was extended to root production entry points.
- Targeted verification: 122 passed initially, then 54 passed after review hardening for database/security/architecture surfaces; black, ruff, and mypy passed. Final full-suite verification: 503 passed, 6 skipped, coverage 70.13%; the only warnings are the pre-existing Pydantic/FastAPI deprecations.
### Round 4 — canonical vector-store contract and backend-neutral naming

- Added failing tests for a missing `VectorStore` core contract, backend-specific constructor naming, and dynamic capability probing in the indexer.
- Added `supermem/core/vector_store.py`: a `runtime_checkable` protocol covering initialisation, availability, identity, single and bulk upsert, search, and deletion. The core contract must not import storage implementations; this is pinned by an architecture test.
- Renamed `chroma` constructor/state to `vector` across `HybridRetriever`, `VectorRetriever`, `VaultIndexer`, `mcp_server`, `worker`, and the benchmark adapter. The keyword was internal and undocumented; all in-repository callers are migrated.
- Promoted `upsert_many` from a dynamically probed optional capability to a first-class contract member. Chroma implements it as a per-item loop preserving exact failure-isolation behaviour; sqlite-vec keeps native batching; the unavailable backend no-ops. Deleted the duplicated fallback loop and `getattr` probing from `VaultIndexer`.
- Fixed one stale doc reference to Chroma vectors in the indexer; retrieval and indexer layers are now backend-neutral. Backend-specific Chroma configuration and internals intentionally keep their names.
- Independent review caught a mypy list-invariance error in the indexer batch payload (fixed by typing it against the contract) and confirmed chromadb-dependent behavioural tests skip locally but follow the same conditional pattern as pre-existing chroma tests.
- Targeted verification: 48 passed, 4 skipped across vault-indexer/vector-store surfaces; black, ruff, and mypy passed. Final full-suite verification: 511 passed, 7 skipped, coverage 71%; the only warnings are the pre-existing Pydantic/FastAPI deprecations.
### Round 5 — complete database ownership of entity metadata and lifecycle administration

- Added a failing architecture test rejecting external `_ensure_init` access (six offenders: two in `VaultIndexer`, four in the benchmark FTS adapter) and failing unit tests for five missing storage-owned methods.
- Added `list_entity_metadata`/`delete_entity` (entity CRUD complements), `expire_observation` and `set_observed_at_for_source` (lifecycle/temporal administration alongside the existing validity-window method), and `find_active_observation_by_content` (management-style status-active substring lookup) to `DatabaseManager`.
- Migrated all six callers. The benchmark's temporal re-query needed no new API: ids are pre-filtered through the retrieval active clause, so public `get_observations` is behavior-identical — verified by direct smoke exercise of every mutated adapter path (stamping, bounded retrieval, expire/retract/archive mutations) against the real bm0-local sources.
- Independent review found the benchmark compare-runner could not load bm0-local — initially recorded as dataset drift, but corrected in round 11: bm0-local belongs to the frozen-oracle harness `benchmarks/runner.py` (`id`/`scenario`/`query` + expected-results.json) and was never a compare-runner input. The failure was an operator error (wrong harness/dataset pairing), not a repo bug. Verified the adapter paths directly instead.
- Targeted verification: 82 passed across database/vault/architecture surfaces; black, ruff, and mypy passed. Final full-suite verification: 516 passed, 7 skipped; the only warnings are the pre-existing Pydantic/FastAPI deprecations.
### Round 6 — centralize environment ownership in supermem.config

- Added a failing architecture scan rejecting direct `os.getenv`/`os.environ` access outside `supermem/config.py` (seven production offenders) and a failing behavior test for the documented embedding credential chain.
- Added import-time constants (`SUPERMEM_LOG_LEVEL`, `SUPERMEM_LOG_FORMAT`, `SUPERMEM_RERANKER`, `SUPERMEM_RERANK_MODEL`) and live helpers (`embedding_api_key_from_env`, `mcp_transport/host/path/port_from_env`) to config, preserving exact resolution timing site by site.
- Migrated hooks (deleting their duplicated `SUPERMEM_DB_PATH` parse), logging, rerank, embedding client construction, and both MCP transport read sites. `rerank.py` keeps mutable module attributes initialized from config because harnesses patch them.
- Documented five explicit scan exceptions: the config owner, legacy agent boundary settings and process plumbing (D2), build tooling, and one connector plugin-local default.
- Independent review verified no circular import (config imports nothing from supermem), exact timing preservation, and that the untested hook modules still import cleanly.
- Targeted verification: 184 passed, 4 skipped across MCP/rerank/vector/architecture/security surfaces; black, ruff, and mypy passed. Final full-suite verification: 518 passed, 7 skipped; the only warnings are the pre-existing Pydantic/FastAPI deprecations.
### Round 7 — delete false connector and storage abstractions

- Caller analysis proved `BaseConnector` had zero implementations (all five real connectors subclass `BaseMemoryConnector` and call `VaultIndexer.index_paths` directly) and `BaseStorage` had one implementer with no polymorphic consumer; its forced `write`/`read` forwarders had zero callers anywhere.
- Deleted both files plus the dead forwarding methods. Kept concrete `delete`/`health` on DatabaseManager — real direct consumers in tests and the Worker health endpoint.
- Anti-regression: architecture tests pin the single canonical connector contract (every connector subclasses `BaseMemoryConnector`, parallel core abstractions cannot reappear).
- Updated CONTRIBUTING.md's stale core/ABC and vector-tier descriptions.
- Targeted verification: architecture/database/full-query suites pass; black, ruff, and mypy passed. Final full-suite verification: 520 passed, 7 skipped; the only warnings are the pre-existing Pydantic/FastAPI deprecations.
### Round 8 — canonical memory-store composition

- Caller analysis showed MCP and Worker each wired db+graph+vector+retriever by hand with drifted degradation policy (Worker crashed on vector init failure despite its health check defending against None) and duplicated retraction coordination.
- Added `supermem/composition.py`: `open_memory_stores()` owns construction order and degradation; `MemoryStores` owns cross-store retraction and close. Both servers migrated to destructure the composition; retraction and shutdown delegate.
- Removed the vestigial `memory_path` parameter from `HybridRetriever` (explicitly discarded since the tier-4 removal; internal and undocumented).
- Intentional edge-case behaviour change: Worker now degrades on graph/vector init failure instead of crashing at startup, matching its own health-check shape.
- Anti-regression: architecture test forbids direct `DatabaseManager`/`create_vector_manager`/`HybridRetriever` construction in both servers. CI lint extended to `worker/` and `benchmarks/` after the round surfaced a dead import through the lint gap; connector lint debt recorded as A10.
- Migration hazard caught and fixed: the worker startup migration initially half-applied because the retraction pattern differed; verified no partial state remained before proceeding. Two tests mocking the old internal structure were migrated to the delegation contract.
- Targeted verification: composition/architecture/MCP/security/primary-process suites pass; black, ruff, and mypy passed. Final full-suite verification: 526 passed, 7 skipped; the only warnings are the pre-existing Pydantic/FastAPI deprecations.
### Round 9 — single-source packaging and version truth

- Analysis proved the documented "uv workspace with four packages" never existed: `uv.lock` contains exactly one project package, the root pyproject builds one wheel bundling all modules, and nothing referenced the three nested pyprojects (one depended on a nonexistent workspace).
- `supermem/__init__.py` now derives `__version__` from installed package metadata (0.4.0, correcting the stale 0.3.1); the Worker FastAPI app tracks the package version, replacing the fossil 2.0.0/Recall surface. No consumers of `__version__` exist beyond metadata.
- Deleted the vestigial nested pyprojects and verified `uv lock --check`/`uv sync --frozen --dry-run` unaffected. Corrected CLAUDE.md's false workspace documentation.
- Architecture tests pin version single-sourcing, nested-file deletion, and worker/package version agreement.
- Targeted verification: architecture suite passes; black, ruff, and mypy passed. Final full-suite verification: 529 passed, 7 skipped; the only warnings are the pre-existing Pydantic/FastAPI deprecations.
### Round 10 — enforce acyclic, inward-layered core imports

- Probed the full tree first: zero module-level import cycles inside `supermem/` and zero module-level outward imports into agent/mcp_server/worker/benchmarks/memory_connectors/chat_cli — both rules enforceable without migration. The only outward imports are the deliberate function-level lazy imports of the tier-4 sentinel (pending D2).
- Codified two permanent architecture tests: Tarjan SCC cycle detection over the in-package module-level import graph, and an outward-layer import ban. Detector validated against synthetic cyclic/acyclic graphs.
- Pure enforcement round: no production code changed; the red phase is the scan's failure mode for future violations rather than a current breakage. Cycle detection validated against a synthetic cyclic graph.
- Final full-suite verification: 531 passed, 7 skipped; the only warnings are the pre-existing Pydantic/FastAPI deprecations; black, ruff, and mypy passed.
### Round 11 — correct the benchmark-harness record; fail-fast schema validation

- Re-investigated the round-5 "dataset drift": **the diagnosis was wrong**. The repository carries two parallel benchmark harnesses, each self-consistent:
  - `benchmarks/runner.py` — frozen BM-0 acceptance oracle; dataset bm0-local uses `id`/`scenario`/`query` rows plus a separate expected-results.json oracle.
  - `benchmarks/compare_runner.py` — comparative harness; datasets competitive-local/paraphrase-local use `query_id` rows with inline `expected` blocks.
  The round-5 failure came from invoking compare_runner against a runner.py-schema dataset — an operator error, not a repository bug. The round-5 record and task-pool entry A9 are corrected accordingly.
- The genuine architectural entropy is the parallel-harness duplication itself (two case schemas, two loaders, two runner entry points); consolidation is a product decision recorded under D4-adjacent pending items, not something to force unilaterally.
- Added fail-fast schema validation to `BenchmarkCase.from_json`: rows missing `query_id`/`query` now raise a ValueError naming the schema mismatch and the correct harness, instead of a bare KeyError that misdiagnoses operator error as a harness bug.
- Targeted verification: 14 passed (new schema tests + scoring + bm0-runner); end-to-end invocation against bm0-local now surfaces the actionable error.
- Final full-suite verification: 534 passed, 7 skipped; only pre-existing Pydantic/FastAPI deprecation warnings; black, ruff (CI scope), and mypy (CI flags) pass.

### Round 12 — close phase-1 deletions and deprecations

- Executed the approved D1/D2/D3/D5 decisions and retired the legacy MCP wrappers. Deleted unsupported lifecycle-bypassing `supermem/hooks/`, removed the inert tier-4 `AgentRetriever` and its persistence knob, and deleted the three 410-Gone compatibility transport modules rather than preserving permanent refusal stubs.
- Excluded `agent/` from the shipped wheel while keeping it in the source tree for retained executor/security tests. Strengthened architecture enforcement from module-level layering to an all-AST-node zero-`agent` import scan inside `supermem/`, plus a wheel-package assertion.
- Canonicalized connector access on `supermem connect`: one lazy shared registry in `memory_connectors.registry`, new `--list`/`--output` support, unchanged positional/`--max-items`/`--token` behavior, deprecated `memory_connect` compatibility output, and Make targets delegating to the canonical CLI.
- Deprecated Chroma as migration/compatibility-only: both factory selection and direct construction emit `DeprecationWarning`, selection emits structured `vector_backend_deprecated` logs, packaging metadata names sqlite-vec as canonical, and tests pin the warning.
- Replaced retired-wrapper behavior tests with deletion anti-regression tests; added connector registry/CLI tests and cleared the pre-existing Pydantic v1-style `Config` warning in `agent/schemas.py`.
- Final full-suite verification: 505 passed, 7 skipped; black, ruff (CI scope), and mypy (CI flags) pass. Warnings are the pre-existing FastAPI deprecation plus intentional Chroma deprecation warnings.

### Round 13 — first-class bi-temporal retrieval, truthful graph attribution, benchmark boundaries

- Added first-class `as_of`, `valid_at`, `min_confidence`, and `max_sensitivity` lifecycle inputs to database FTS/active-id queries, forwarded them through `FTSRetriever`, and exposed them through `HybridRetriever.search` plus the authenticated MCP hybrid tool. FTS now applies lifecycle predicates in SQL before candidate truncation; vector candidates remain authority-filtered in the retriever because the vector backend API only accepts query/limit.
- Added positive-score `fts_search_scored`, the canonical sensitivity ordering, effective-time `valid_at` semantics using one consistent check timestamp, and observation-time `as_of` visibility through `COALESCE(observed_at, created_at)`.
- Added explicit `search_mode` channel selection (`hybrid`, `fts_only`, `vector_only`, `fts_vector`) and removed the dead `min_results` parameter/config constant from the hybrid path.
- Fixed Tier-2 graph expansion so it runs only when fused results leave capacity in the requested page, expands with `limit=remaining`, lifecycle-filters/deduplicates/caps neighbours, and receives attribution only when accepted neighbours survive into the final page. Tier attribution is now computed from final IDs rather than broad tier participation.
- Wired `SupermemHybridAdapter.retrieve_with_bound` directly through the real hybrid retriever and changed the FTS benchmark adapter to pass `as_of` into database FTS before top-k truncation, eliminating future-row starvation of bounded retrieval.
- Documented the benchmark surfaces as intentionally distinct: `runner.py` + `bm0-local` + `LocalCitedMemory` are the frozen BM-0 acceptance/reproducibility contract, while `compare_runner.py` + competitive/paraphrase/LongMemEval datasets are comparative quality/ablation evidence. This resolves A9 without merging incompatible schemas and clarifies D4: `LocalCitedMemory` is not a second production retrieval path.
- Added regression coverage for graph skip/attribution, inactive graph neighbours, search-mode isolation, bi-temporal filtering, confidence/sensitivity filtering, scored FTS ordering, and active-ID ordering/filtering.
- Final full-suite verification: 513 passed, 7 skipped; black, ruff (CI scope), and mypy (CI flags) pass. Warnings are the pre-existing FastAPI deprecation plus intentional Chroma deprecation warnings.

### Round 14 — calibrated fusion, explicit temporal channel, and atomic belief revision

- Added score-preserving FTS/vector retrieval contracts and `score_interp` fusion with the BM25 small-store confidence guard. Tiny lexical magnitudes no longer overpower strong vector evidence, while score margins remain visible instead of being rank-flattened. `SUPERMEM_FUSION_MODE` selects the default (`rrf` unless configured), and invalid explicit/environment fusion modes fail validation.
- Added a standard-library temporal parser and lifecycle-aware observed-time database channel. Named windows (today, yesterday, week/month/year forms, `N days ago`, month names, and years) boost relevant evidence inside the requested interval; duration questions are guarded out before parsing. This is explicit window evidence rather than recency decay.
- Integrated the temporal channel into hybrid and FTS+vector retrieval with truthful `time` attribution and `time_window` metadata, while preserving lifecycle filtering before final truncation, existing search modes, RRF behavior, graph capacity limits, and final-ID-based tier attribution.
- Added `slot_key`, `replaces_obs_id`, and `superseded_by` schema/migration support plus atomic `write_belief_update`: one `BEGIN IMMEDIATE` transaction performs CAS validation, insertion, supersession, FTS removal, and audit writes. Stale `expected_obs_id` raises `ConflictError` without mutating the store, and multi-hop `get_revision_history` reconstructs complete chains.
- Added `MemoryStores.write_observation_with_revision`: active near-duplicates at cosine similarity at least 0.82 are surfaced as conflict candidates, while vector upsert/delete synchronization remains best-effort and can never undo authoritative SQLite supersession.
- Added authenticated `supermem_remember` and `supermem_history` MCP tools and an optional `fusion` override on `supermem_hybrid`.
- Added regression coverage for temporal parsing, duration guards, calibrated interpolation, real-database score interpolation and time windows, slot-key supersession, explicit replacement chains, optimistic CAS, vector conflict surfacing/deletion resilience, MCP auth/conflict behavior, and an H5-style changing-facts regression showing 100% new-value R@1 with 0% stale recall on the revision path while append-only retrieval still surfaces stale facts as the contrast.
- Amendment (LongMemEval-S GPU ablation): following the 105-case / 5,062-session LongMemEval-S GPU ablation — where calibrated `score_interp` (0.20 FTS / 0.80 vector / 0.08 time) strictly outperformed `rrf` at every distance cutoff (`0.35`, `0.50`, and `inf`) while preserving `competitive-local` (1.000) and `paraphrase-local` (0.750) — promoted `score_interp` to the default `SUPERMEM_FUSION_MODE` (`rrf` remains supported as an opt-in fallback) and updated `obs_ids_in_time_window` to use candidate-constrained windowing.
