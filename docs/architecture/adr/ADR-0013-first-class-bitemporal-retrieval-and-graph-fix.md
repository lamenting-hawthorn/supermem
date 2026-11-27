# ADR-0013: First-class bi-temporal retrieval and graph attribution fix

Date: 2026-11-28
Status: accepted

## Context

Hybrid retrieval had two correctness gaps. First, Tier-2 graph expansion ran
whenever a graph backend was available, even when fused FTS/vector results
already filled the requested page. It also received the full page size rather
than only the remaining capacity, and tier attribution was computed from broad
tier participation instead of rows that survived into the final result. Graph
could therefore be over-fetched or credited when no graph neighbour actually
contributed.

Second, bi-temporal and lifecycle constraints were not first-class retrieval
inputs. `as_of`, effective-time evaluation, confidence, and sensitivity had to
be approximated by post-filtering. Post-filtering after top-k truncation is not
semantically equivalent: ineligible rows can consume page slots before they are
removed. Vector backends still expose only query/limit search, so they require
candidate-level authority filtering in the retriever, but FTS can and should
apply the predicates in SQL before ranking/truncation.

Benchmark governance also remained ambiguous: `benchmarks/runner.py` and
`benchmarks/compare_runner.py` use incompatible case schemas because they serve
different purposes. Treating that distinction as accidental duplication led to
wrong-harness operator errors and an unclear decision record for A9/D4.

## Decision

- Add a canonical sensitivity ordering (`public`, `normal`, `sensitive`,
  `restricted`, `private`) and validate unknown levels with `ValueError`.
- Add first-class `as_of`, `valid_at`, `min_confidence`, and `max_sensitivity`
  inputs to `DatabaseManager.fts_search`, `fts_search_scored`, and
  `active_obs_ids`; forward them through `FTSRetriever` and
  `HybridRetriever.search`.
- Use one `check_time` for expiry and validity-window comparisons. `valid_at`
  supplies that time when present; otherwise current time is used. `as_of`
  independently bounds `COALESCE(observed_at, created_at)`.
- Add explicit `search_mode` values: `hybrid`, `fts_only`, `vector_only`, and
  `fts_vector`. `fts_vector` fuses content tiers without graph expansion.
- Run graph expansion only in `hybrid` mode when fused results leave spare
  capacity inside the requested limit. Expand with `limit=remaining`, lifecycle
  filter neighbours, deduplicate, and cap accepted neighbours to `remaining`.
- Compute tier attribution from the final page: a tier is listed only if one of
  its candidate IDs survives into `final_ids`; rerank is listed only when it
  actually ran and the final page is non-empty.
- Remove the dead `min_results` parameter and its configuration constant.
- Expose the lifecycle/search-mode inputs on the authenticated MCP hybrid tool
  and return the established `{"error": ..., "obs_ids": []}` shape for invalid
  values.
- Make both benchmark adapters enforce temporal bounds before top-k
  truncation. `SupermemHybridAdapter.retrieve_with_bound` calls the real hybrid
  retriever directly with `as_of`; the FTS adapter delegates to lifecycle-aware
  `DatabaseManager.fts_search`.
- Keep the benchmark harnesses distinct: `runner.py` + `bm0-local` +
  `LocalCitedMemory` are the frozen BM-0 acceptance/reproducibility contract;
  `compare_runner.py` + competitive/paraphrase/LongMemEval datasets are the
  comparative quality and ablation surface. `LocalCitedMemory` is not a second
  production retrieval path.

## Consequences

- Lifecycle and sensitivity constraints are enforced before page truncation on
  the SQL/FTS path and consistently across fused candidates.
- Historical effective-time queries can evaluate validity windows at a caller
  supplied timestamp while observation-time bounds remain independent.
- Graph no longer over-fetches or receives credit when it cannot affect the
  returned page.
- Benchmark results are less susceptible to future-row starvation of bounded
  top-k retrieval.
- A9 is resolved by documentation rather than harness consolidation, and D4 is
  clarified: `LocalCitedMemory` is the benchmark-owned frozen reproducibility
  contract, distinct from the production hybrid retrieval stack.
