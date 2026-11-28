# ADR-0014: Calibrated fusion, explicit temporal channel, and atomic belief revision

Date: 2026-11-28
Status: accepted

## Context

Round 13 made lifecycle and bi-temporal constraints first-class retrieval inputs,
but three memory-quality problems remained.

First, Reciprocal Rank Fusion is robust but intentionally rank-flat. It discards
the magnitude difference between a weak lexical match and a strong semantic match.
Naively interpolating raw BM25 with cosine similarity is also unsafe on small
personal-memory stores: BM25 magnitudes are dominated by inverse-document-frequency
noise and can spuriously overpower a high-confidence vector hit.

Second, temporal questions were handled only as ordinary keyword retrieval. A
query such as "what did I decide last week" needs evidence constrained or boosted
inside an explicit observed-time window. Generic recency decay is not a substitute:
it biases retrieval toward newer memories even when the user names an older window,
and duration questions such as "how many weeks ago did I...?" are arithmetic
questions rather than retrieval windows.

Third, mutable beliefs were append-only. Updating "my editor is X" to "my editor
is Y" left both facts active and retrievable. Correcting stale facts by deleting
history would destroy auditability; doing the update as separate application-level
reads and writes would race under concurrent writers and would not provide an
inspectable revision chain.

## Decision

### Calibrated score-interpolated fusion

- FTS and vector retrievers preserve per-observation scores in
  `RetrievalResult.metadata["scores"]`. Vector distances are converted to
  non-negative cosine similarities with `max(0.0, 1.0 - distance)`, keeping the
  maximum similarity when several chunks map to one observation.
- `HybridRetriever.search` accepts `fusion`, defaulting to the normalized
  `SUPERMEM_FUSION_MODE` environment value. Supported modes are `rrf` and
  `score_interp`; unknown modes raise `ValueError`.
- `score_interp` normalizes FTS relative to the best BM25 score and multiplies
  the lexical leg by `min(best_bm25, 1.0)`. This small-store confidence guard
  prevents tiny absolute BM25 magnitudes from dominating a strong vector hit.
- Vector and temporal scores are clamped to `[0, 1]`; fused candidates preserve
  deterministic first-seen tie ordering. Older test doubles that expose no score
  metadata use reciprocal-rank proxies so the channel contract remains compatible.
- `rrf` remains the default fusion mode. `score_interp` is explicit/opt-in through
  the parameter or environment.

### Explicit temporal-window channel

- Add a standard-library-only temporal parser for expressions including today,
  yesterday, this/last week, this/last month, last year, `N days ago`,
  `past/last N days/weeks`, named months, and years.
- The duration guard runs first. Queries asking "how many/long ago..." return no
  window rather than being misinterpreted as named windows.
- `DatabaseManager.obs_ids_in_time_window` applies the same lifecycle,
  bi-temporal, confidence, and sensitivity predicates as other retrieval paths
  and orders candidates by observed time.
- Hybrid retrieval uses the time channel only for explicit windows in `hybrid`
  and `fts_vector` modes. It boosts content-relevant candidates inside the
  window; unrelated window-only rows surface only when both content channels are
  empty. This is evidence narrowing/boosting, not recency decay.
- Metadata reports the parsed `time_window` and truthfully includes `time` in
  the contributing channels only when a time candidate survives into the final
  page.

### Atomic write-time belief revision

- Observations gain `slot_key`, `replaces_obs_id`, and `superseded_by` fields,
  with migrations for existing databases and an index on `slot_key`.
- `DatabaseManager.write_belief_update` performs insertion, optimistic CAS
  validation, supersession, FTS removal, and audit writes in one SQLite
  `BEGIN IMMEDIATE` transaction.
- `expected_obs_id` implements optimistic concurrency control. A stale
  expectation raises `ConflictError` after rollback without mutating the store.
- Successful revision marks prior active rows `superseded`, stamps
  `valid_until`, points `superseded_by` at the new row, removes prior rows from
  FTS, records retraction-audit entries, and preserves `replaces_obs_id`.
- `get_revision_history` reconstructs the complete chronological chain with a
  cycle guard, including multi-hop chains such as v1 → v2 → v3.
- `MemoryStores.write_observation_with_revision` surfaces active near-duplicate
  conflict candidates at cosine similarity at least 0.82, excluding the explicit
  replacement target and rows already governed by the same slot. Vector upsert
  and superseded-vector deletion are best-effort after the authoritative SQLite
  commit; vector failures never undo supersession.
- The authenticated MCP surface exposes `supermem_remember` and
  `supermem_history`; `supermem_hybrid` accepts the optional fusion override.

## Consequences

- Score-interpolated fusion preserves meaningful relevance margins without
  letting small-store BM25 IDF noise dominate semantic evidence.
- Temporal retrieval is explicit and inspectable. It does not create a
  recency-decay trap and does not activate for duration-arithmetic questions.
- Mutable facts can be corrected while preserving auditability and historical
  revision provenance. Stale values disappear from retrieval without hard-deleting
  evidence.
- Optimistic CAS makes stale concurrent writes fail cleanly instead of silently
  branching belief state.
- SQLite remains authoritative. Vector synchronization is a derived-index
  concern and cannot weaken transactional lifecycle correctness.
- The default remains RRF, preserving prior behavior unless `score_interp` is
  explicitly selected. Tier 4 remains disabled and unsupported.

## Amendment (LongMemEval-S GPU ablation)

Following the 105-case / 5,062-session LongMemEval-S GPU ablation — where
calibrated `score_interp` (0.20 FTS / 0.80 vector / 0.08 time) strictly
outperformed `rrf` at every distance cutoff (`0.35`, `0.50`, and `inf`) while
preserving `competitive-local` (1.000) and `paraphrase-local` (0.750) —
`score_interp` is promoted to the default `SUPERMEM_FUSION_MODE` (`rrf` remains
supported as an explicit opt-in fallback), and `obs_ids_in_time_window` uses
candidate-constrained windowing.
