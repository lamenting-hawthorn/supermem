# LongMemEval probe — deep findings (2026-09-24)

Why the LongMemEval-S run scored ~0, what we fixed, and what the external
research says the stack still needs. Receipts: `20260924T065328Z-b2a39106`
(pre-fix), paraphrase `20260924T021524Z`, competitive `20260924T021537Z`.

## Root-cause chain (in order of severity)

### 1. The corpus was empty — converter format mismatch (THE bug)

`longmemeval_convert.render_session_md` read `turn["field"]`/`turn["value"]`;
real LongMemEval turns are `{"role": ..., "content": ...}` — every file
contained only `- user: ` bullets. All 24,032 sources were empty.
**The ~0 result measured nothing.** Fixed: reads `role`/`content` with
`field`/`value` fallback.

### 2. The oracle measured the wrong thing

`must_include` required *verbatim* answer needles in returned content.
LongMemEval answers are abstractive ("Business Administration"), rarely
verbatim in transcripts. **Community convention (MemPalace, Zep, the paper's
retrieval protocol): session-level `recall_any@k` on `answer_session_ids`** —
a hit is a result citing an evidence session. Implemented as
`expected.source_uris` (primary oracle); `must_include` remains a diagnostic.
`has_answer` turns now drive needle extraction; `_abs` question_id suffix →
`expect_empty` (was missed entirely); numeric answers coerced via `str()`.

### 3. FTS coverage gate was stem-blind — NL questions returned literally []

`database.py::_term_coverage` compared *raw* tokens while the FTS5 index is
porter-stemmed: "graduate" never matched "graduated". Combined with
`ceil(n/2)` coverage on questions whose content terms are mostly stopwords,
FTS returned `[]` on nearly every question. Fixed: lite-stemmer (`_stem`)
normalizes both sides — deterministic, matches index semantics.

### 4. Missing BGE query asymmetry

`SqliteVecManager.search` embedded queries via `embed()` — same path as
documents. BGE models are trained asymmetric ("Represent this sentence for
searching relevant passages: " prefix). NOTE: fastembed's ONNX
`query_embed()` is a pass-through for bge-small — the prefix must be added
by the caller. `FastembedEmbeddingFunction.query_embed` added; on measured
data the prefix is a marginal improvement (recall@3 7→8/15) — correct to
keep, not transformative.

### 5. Fusion starved by per-leg k

Both legs fetched `limit=10` — evidence at rank 11–30 never reached RRF.
Fixed: legs fetch `max(3*limit, 30)`.

### 6. Distance floor cannot carry abstention on this domain

Measured: real evidence at 0.15–0.43; out-of-scope noise at 0.24–0.44 —
**completely overlapping**. No absolute threshold separates them. The old 0.35
default was a clean-corpus calibration; the current 0.55 default is a generous
recall floor for the default embedder, not an abstention gate. Abstention
evidence is carried separately in advisory confidence metadata. Neither ms-marco
nor bge-reranker-base separate cleanly either (hits scored −10, noise +2).
**Abstention on conversational corpora is a known-hard open item** —
confidence metadata informs the decision, but downstream enforcement remains
callers' responsibility.

### 7. Bulk indexing throughput

Per-file `to_thread` embed calls → ~40min for 4.3k files, ~4h for 24k.
Fixed: `walk()` defers vector ingest; `upsert_many` embeds flattened chunks
in 64-batches then writes per-source. Still CPU-bound (~13k chunks ≈ 15–25
min) — the residual lever is chunk-count reduction or a stronger runtime.

## What external systems actually do (research summary)

- **Mem0** (94.4–94.8% LME-S QA): LLM extraction at ingest → declarative
  ~10-token facts (assistant turns included, +53.6pts that category);
  ADD-only + temporal metadata (+42.1 temporal); retrieval =
  semantic+BM25+entity-boost additive fusion, semantic threshold gate.
- **Supermemory**: documents vs *memories* (atomic facts, "dreaming"
  deferred extraction); `updates`/`extends`/`derives` edges + `isLatest`
  version chains; `forgetAfter` TTL + `forgetReason`; threshold 0.5–0.6;
  query rewriting + rerank. 95% Recall@15 claimed.
- **LongMemEval reality**: MemPalace reaches **96.6% R@5 / 98.2% R@10 with
  plain ChromaDB + MiniLM, zero LLM** — retrieval recall does NOT require
  an LLM. QA accuracy does. Session granularity is the eval unit; rounds
  (turn pairs) index better. Random R@10 ≈ 20% on ~50-session corpora.

## Issues log — remaining work

| # | Issue | Status | Next step |
|---|---|---|---|
| I1 | Empty corpus (converter format) | **fixed** | regenerated |
| I2 | Needle oracle ≠ session recall | **fixed** | `source_uris` primary |
| I3 | FTS stem-blind coverage | **fixed** | lite-stemmer |
| I4 | BGE query prefix | **fixed** | `query_embed` path |
| I5 | Per-leg k starves fusion | **fixed** | 3× over-fetch |
| I6 | Slow bulk embed | **fixed (partial)** | batched; CPU-bound remains |
| I7 | Distance floor ↔ abstention | **architecture separated; enforcement open** | carry confidence metadata; callers/evaluators decide how to act |
| I8 | Reranker off by default in bench | **fixed** | adapter enables it |
| I9 | **No extraction layer** (raw transcript indexed; every winner extracts facts) | **open — biggest architectural gap** | ingest-time LLM fact extraction (optional, off by default) |
| I10 | No temporal query handling (`question_date` ↔ `haystack_dates`; +7–11% on 133 temporal cases) | **open** | resolve relative-time phrases / date-filter boost |
| I11 | Session granularity vs round granularity (rounds index better) | open | evaluate turn-pair files |
| I12 | `_abs` abstention leaks noise under any floor on this corpus | open | honest residual — report, don't tune away |

## Honest expected outcome after fixes

With the real corpus + session oracle: vector leg alone measured 10/15
recall@10 unfiltered on a 15-record slice (67%); hybrid (FTS fix + over-fetch
+ reranker) should land well above zero — the community range for this
protocol is ~70–97% R@5 on comparable stacks. `_abs` abstention cases will
partially fail (I7/I12) — that is the honest residual, not a bug to hide.

---

## Official 500-Case LongMemEval-S Results (Batches 1–5, commit `c5c5164`)

Evaluated on the full official `xiaowu0162/longmemeval-cleaned` (`longmemeval_s_cleaned.json`)
dataset — **500 questions** (470 answerable + 30 `_abs` abstention) — running the
upgraded single-SQLite Supermem stack (`DatabaseManager` + `SqliteGraphStore` +
`SqliteVecManager` + `HybridRetriever`, `SUPERMEM_VECTOR_MAX_DISTANCE=0.55`,
`SUPERMEM_RESOLVE_RELATIVE_DATES=true`, `SUPERMEM_MAX_OBS_CHARS=65536`) with
`BAAI/bge-small-en-v1.5` (33M, 384d, asymmetric BGE query prefix, no LLM in the loop).

### Overall Retrieval Metrics (470 Answerable Questions)

| Mode | R@1 | R@3 | R@5 | R@10 | All@5 | All@10 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`score_interp` (default)** | 0.872 | 0.957 | **0.983** | **0.994** | **0.891** | **0.970** | **0.924** | **0.919** |
| `rrf` | 0.864 | 0.947 | 0.977 | 0.989 | 0.872 | 0.943 | 0.910 | 0.911 |
| `vector_only` | 0.879 | 0.960 | 0.970 | 0.989 | 0.872 | 0.951 | 0.916 | 0.919 |
| `fts_only` | 0.838 | 0.898 | 0.904 | 0.909 | 0.726 | 0.747 | 0.822 | 0.868 |

### Breakdown by Question Type (`score_interp`)

| Question Type | N | R@1 | R@3 | R@5 | R@10 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `knowledge-update` | 72 | 0.972 | **1.000** | **1.000** | **1.000** | 0.984 | 0.986 |
| `single-session-assistant` | 56 | 0.946 | **1.000** | **1.000** | **1.000** | 0.978 | 0.970 |
| `single-session-user` | 64 | 0.922 | 0.969 | **1.000** | **1.000** | 0.962 | 0.950 |
| `multi-session` | 121 | 0.901 | 0.975 | **1.000** | **1.000** | 0.931 | 0.941 |
| `temporal-reasoning` | 127 | 0.803 | 0.921 | 0.961 | 0.992 | 0.877 | 0.872 |
| `single-session-preference` | 30 | 0.567 | 0.833 | 0.900 | 0.933 | 0.766 | 0.710 |

### Abstention / Confidence Gate Audit (`score_interp`)

- **Answerable (470)**: `low_confidence=2 (0.4%)` | median `top_score=0.737` | median `lexical_overlap=0.667`
- **Abstention `_abs` (30)**: `low_confidence=0 (0.0%)` | median `top_score=0.682` | median `lexical_overlap=0.586`

**Interpretation**: Retrieval-side confidence gating cleanly flags *out-of-domain*
unanswerable queries (e.g. `paraphrase-local` 2/2 caught with 0% false positives),
but LongMemEval's `_abs` questions are specifically *in-domain adversarial near-misses*
that reuse the same entities and vocabulary as real user sessions (median overlap
`0.586`). Distinguishing "same topic, missing detail" requires the reader LLM
evaluating the retrieved passages — confirming why end-to-end systems rely on
the reader model for in-domain abstention.

### Apples-to-Apples Comparison Notes

Pure retrieval recall (`R@K`) and end-to-end LLM QA accuracy measure different
stages of the pipeline and must not be conflated:

- **Pure Retrieval (LongMemEval-S, no LLM)**:
  - **Supermem (`score_interp`, BGE-small 33M, SQLite)**: **95.7% R@3 / 98.3% R@5 / 99.4% R@10** (97.0% All-Gold@10, 0.924 NDCG@10)
  - **MemPalace (ChromaDB + MiniLM, no LLM)**: 96.6% R@5 / 98.2% R@10
  - **SelRoute (SQLite FTS5 + BGE-small / BGE-base)**: 91.4% / 92.0% R@5
  - **qenlo-memory (SQLite + 22M–33M embedder)**: 82.8% R@3 (published LongMemEval-S retrieval)
  - **Supermemory**: ~95% R@15 claimed (with LLM extraction + query rewriting + rerank)
- **End-to-End QA (Retrieval + Reader LLM + LLM Judge — NOT directly comparable to R@K)**:
  - **OMEGA (SQLite + FTS5 + sqlite-vec + BGE-small + GPT-4.1 reader)**: 95.4% (466/500)
  - **Mem0 (LLM fact extraction + GPT-4o reader, top-200)**: 94.4–94.8% (note: Mem0's own benchmark reports 88.0% multi-session, 93.6% knowledge-update at top-200)
  - **Supermem (`top_k=10`, `deepseek-v4.1-flash` reader, `glm-5.3-flash` judge)**: **85.60% (428/500)** (`top_k=5`: **82.80% (414/500)**) (see below)

---

## Official 500-Case LongMemEval-S End-to-End QA Results (commit `b9243a5`)

Evaluated on the full official `xiaowu0162/longmemeval-cleaned` (`longmemeval_s_cleaned.json`)
dataset — **500 questions** (470 answerable + 30 `_abs` abstention) — via
`benchmarks/longmemeval_e2e.py` on Colab T4 GPU (39.4 min):

- **Retriever**: 1 SQLite (FTS5 + `sqlite-vec` + recursive CTE), `BAAI/bge-small-en-v1.5` (33M), `score_interp`, `SUPERMEM_VECTOR_MAX_DISTANCE=0.55`, `SUPERMEM_RESOLVE_RELATIVE_DATES=true`, `SUPERMEM_PREFERENCE_BOOST=true`, `top_k=5`, **$0 LLM ingest cost**
- **Reader / Answerer**: `deepseek-v4.1-flash` (OpenCode Go)
- **Judge**: `glm-5.3-flash` (OpenCode Go)

### Breakdown by Question Type

| Question Type | N | E2E QA Acc | Ret R@5 | Ret R@10 |
|---|---:|---:|---:|---:|
| `single-session-assistant` | 56 | **98.21%** | 100.00% | 100.00% |
| `knowledge-update` | 72 | **94.44%** | 100.00% | 100.00% |
| `abstention` (`_abs`) | 30 | **93.33%** (28/30) | 88.89% | 93.06% |
| `single-session-user` | 64 | **90.62%** | 96.88% | 98.44% |
| `single-session-preference` | 30 | **83.33%** (25/30) | 86.67% | 93.33% |
| `temporal-reasoning` | 127 | **78.74%** | 90.09% | 95.80% |
| `multi-session` | 121 | **66.12%** | 93.00% | 99.38% |
| **OVERALL** | **500** | **82.80% (414/500)** | **93.92%** | **97.77%** |

- **Answerable QA Acc (n=470)**: **82.13%**
- **Abstention QA Acc (n=30)**: **93.33%** *(up from 0% before `AnswerabilityVerifier`)*
- **Context Tokens / Question**: mean **15,081** API prompt tokens (median **15,350**) at `top_k=5`

### Diagnosis

Single-session recall, knowledge updates, preferences, and abstention are already strong with a fast Flash reader (`83.33%–98.21%`). Nearly the entire gap to 94–95% frontier E2E QA lies in two categories:
1. **`multi-session` (66.12% QA vs 99.38% R@10)** — a 33.3pp reader/top-k gap caused by `top_k=5` truncating multi-session evidence (`All-Gold@5=89.1%` vs `All-Gold@10=97.0%`) and Flash-tier multi-hop synthesis.
2. **`temporal-reasoning` (78.74% QA vs 95.80% R@10)** — a 17.1pp reader/top-k gap.

Next experiment: `top_k=10` (with Flash first to isolate `top_k`, then a frontier reader such as `deepseek-v4-pro`) over the same 500-case benchmark.

---

## Official 500-Case LongMemEval-S End-to-End QA Results — `top_k=10` (commit `4fb438e`)

Evaluated on the full 500-question `longmemeval_s_cleaned.json` with the exact same stack and models (`deepseek-v4.1-flash` reader + `glm-5.3-flash` judge, `$0` LLM ingest cost), changing only `top_k=5 → 10` (Colab T4 GPU):

| Question Type | N | `top_k=5` E2E QA | `top_k=10` E2E QA | Δ | Ret R@10 |
|---|---:|---:|---:|---:|---:|
| `single-session-assistant` | 56 | 98.21% | **100.00%** (56/56) | +1.79pp | 100.00% |
| `abstention` (`_abs`) | 30 | 93.33% | **96.67%** (29/30) | +3.34pp | 93.06% |
| `single-session-preference` | 30 | 83.33% | **93.33%** (28/30) | **+10.00pp** | 93.33% |
| `single-session-user` | 64 | 90.62% | **92.19%** (59/64) | +1.57pp | 98.44% |
| `knowledge-update` | 72 | **94.44%** | 91.67% (66/72) | −2.77pp | 100.00% |
| `temporal-reasoning` | 127 | 78.74% | **79.53%** (101/127) | +0.79pp | 95.80% |
| `multi-session` | 121 | 66.12% | **73.55%** (89/121) | **+7.43pp** | 99.38% |
| **OVERALL** | **500** | **82.80% (414/500)** | **85.60% (428/500)** | **+2.80pp** | **97.77%** |

- **Answerable QA Acc (n=470)**: **84.89%** (`top_k=5`: 82.13%)
- **Abstention QA Acc (n=30)**: **96.67%** (`top_k=5`: 93.33%)
- **Context Tokens / Question**: mean **27,878** API prompt tokens (median **28,515**) at `top_k=10`

### Root-Cause Failure Audit (All 72 Errors at `top_k=10`)

- **63 / 72 (87.5%)** already had **100% of gold evidence sessions** inside the `top_k=10` prompt (`r10=1.00`); **6 / 72 (8.3%)** had partial evidence; only **3 / 72 (4.2%)** were true retrieval misses.
- **50 / 58 (86.2%)** of `multi-session` + `temporal-reasoning` errors were **false abstentions** (`"I don't have enough information in memory to answer that."`), triggered by the verifier prompt forbidding derived counts/dates/ordering and flagging superordinate nouns (e.g. `"plants"`, `"clothing"`, `"museums"`) via `missing_focal_terms`.
- Verifier prompt + `max_tokens=4096` fix applied in `supermem/retrieval/verifier.py` (pending re-run once OpenCode Go balance is topped up).
