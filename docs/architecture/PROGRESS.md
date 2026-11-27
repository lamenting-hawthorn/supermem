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
