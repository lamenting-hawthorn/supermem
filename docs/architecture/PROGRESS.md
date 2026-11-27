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
