# Architecture optimization task pool

Statuses: `ready`, `in-progress`, `done`, `pending-decision`, `blocked`.

Priority uses value/risk: high value and safe first. Every implementation round must
end with migrated callers, deleted superseded code where safe, verification, and a commit.

## Ready / high value

| ID | Task | Why | Status |
| --- | --- | --- | --- |
| A1 | Break model contract/implementation cycle by moving provider selection out of `core.model_client` or otherwise inverting the dependency. | Exact module cycle; core contract should not know implementations. | done |
| A2 | Introduce a canonical vector-store protocol, rename generic `chroma` constructor/state to `vector`, and split embedding-provider resolution from backend selection enough to remove the vector module cycle. | Exact module cycle removed in round 2; protocol/naming migration completed in round 4 (ADR-0005). | done |
| A3 | Make versions single-sourced: package metadata/import version/worker API version agree or are generated from one owner. | Completed in round 9 (ADR-0010): pyproject is the sole truth; vestigial nested packaging deleted. | done |
| A4 | Add database-owned query methods for worker sessions/observations and migrate Worker off `_db._conn`. | Restores storage encapsulation without behavior change. | done |
| A5 | Add narrow database-owned methods needed by vault indexing/benchmarks and migrate `_ensure_init` external callers. | Removes private interface leakage. | done |
| A6 | Route hook retrieval/writes through database-owned lifecycle-aware operations or delete the hooks if they are unsupported. | Hooks bypassed lifecycle filtering, were confirmed unsupported, and are deleted under D1. | done |
| A7 | Centralize MCP transport and reranker environment access in `supermem.config`. | Completed in round 6 (ADR-0007) for the whole supermem package plus MCP transport; scan enforced with documented exceptions. | done |
| A8 | Add enforceable architecture checks for import cycles, forbidden private database access outside storage, and direct environment access outside approved modules. | Completed across rounds 3–10: private `_conn`/`_ensure_init` scans (rounds 3/5), env centralization scan (round 6), cycle + layering scans (round 10, ADR-0011). | done |
| A9 | Decide the canonical benchmark harness: `runner.py` (frozen BM-0 acceptance oracle) vs `compare_runner.py` (comparative harness), or document both as intentional. | Resolved in round 13/ADR-0013: the harnesses are intentionally distinct. `runner.py` is the frozen BM-0 acceptance gate; `compare_runner.py` is the comparative quality/ablation surface. They are documented rather than merged. | done |
| A10 | Resolve 73 pre-existing ruff violations in `memory_connectors/` and add the package to CI lint coverage. | Lint enforcement gap lets dead imports and drift accumulate; worker/benchmarks added to CI in round 8, connectors still excluded. | ready |

## Next high-value rounds

| ID | Task | Why | Status |
| --- | --- | --- | --- |
| B1 | Extract shared application composition/service for database+graph+vector+retriever startup and retraction side effects; migrate MCP and Worker. | Completed in round 8 (ADR-0009): `supermem/composition.py` owns wiring, degradation, retraction, close. | done |
| B2 | Remove dead/false abstractions (`BaseConnector`, possibly reduce `BaseStorage`) after caller analysis, or migrate real connectors to one canonical contract. | Completed in round 7 (ADR-0008): both deleted; canonical `BaseMemoryConnector` pinned by architecture test. | done |
| B3 | Normalize connector entry points around one registry/validation path; decide whether `supermem connect` or `memory_connect` is the canonical CLI. | `supermem connect` is canonical; both CLIs now share `memory_connectors.registry`. | done |
| B4 | Separate benchmark-owned BM-0 memory implementation from production package naming/location or explicitly document it as a benchmark component. | Avoids two production-looking memory implementations. | pending-decision |
| B5 | Introduce explicit settings objects passed through composition roots instead of import-time module constants, starting with vector/embedding configuration. | Removes frozen environment bugs and hidden global coupling. This is a larger migration. | ready |
| B6 | Split `mcp_server/server.py` into transport/auth/citation/tool modules while preserving exact tool contracts. | Improves deep module boundaries and parallel-agent editability. | ready |
| B7 | Split database lifecycle/query responsibilities internally only where cohesion improves; avoid cosmetic fragmentation. | `DatabaseManager` is large but currently authoritative; refactor only after public API is stable. | ready |
| B8 | Review connector duplication (Notion/Nuclino/ChatGPT generation patterns) and extract only proven shared semantics. | Large duplication, but abstraction must not merge different formats superficially. | ready |

## Pending product/architecture decisions

| ID | Decision needed | Context | Status |
| --- | --- | --- | --- |
| D1 | Are `supermem/hooks/inject.py` and `learn.py` supported product features? They are undocumented outside the changelog and have no setup references/tests. | Unsupported; deleted with an anti-regression architecture test. | done |
| D2 | Should the legacy `agent/` package remain in the runtime distribution, or become an explicitly separate compatibility extra/test fixture? | `agent/` remains only in the source tree for retained security/executor tests and is excluded from the wheel; `AgentRetriever` is deleted. | done |
| D3 | Which connector CLI is canonical: installed `supermem connect`, Make/legacy `memory_connect`, or a unified command preserving both spellings during migration? | `supermem connect` is canonical; `memory_connect` remains a deprecated compatibility CLI on the shared registry. | done |
| D4 | Is `LocalCitedMemory` an internal benchmark oracle or a public reproducibility contract? | Clarified in round 13/ADR-0013: it is the benchmark-owned frozen BM-0 reproducibility/acceptance contract, distinct from the production HybridRetriever retrieval path; moving/renaming remains governed by receipt comparability. | done |
| D5 | Should Chroma remain a supported optional backend, a migration-only compatibility layer, or be deleted after a deprecation window? | Deprecated as migration/compatibility only; sqlite-vec is the canonical default. | done |
| D6 | Is `BaseModelClient.from_env()` used by any downstream library consumer despite being undocumented? | Round 1 removed this cycle-forming convenience factory after migrating the only in-repository caller. If downstream use is discovered, restore source compatibility through a dependency-inversion design that does not reintroduce core-to-implementation coupling. | pending-decision |
| D7 | Did any downstream consumer import embedding helpers through `supermem.storage.vector` or `supermem.storage.vector_factory`? | Round 2 canonicalized them in `supermem.storage.embedding` after migrating all in-repository callers. If downstream use is discovered, temporary additive re-exports can be introduced without reversing the new dependency direction, then removed after migration. | pending-decision |

## Explicit non-goals for current governance

- Do not re-enable Tier 4/raw-vault Agent navigation.
- Do not weaken authentication, lifecycle filtering, private stripping, archive safety, or executor restrictions.
- Do not merge semantically different connector formats merely to reduce line count.
- Do not relocate directories without a caller/ownership benefit.
