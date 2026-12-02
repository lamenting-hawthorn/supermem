"""A/B harness for intent-gated ACT-R activation heat (retrieval-only, no LLM).

Indexes each question's haystack FTS-only (fast, zero embeddings — the heat
mechanism operates on fused ordering identically regardless of channel, so
ordering deltas are the measurement), then searches each question twice:
enable_activation False vs True. Reports session-recall deltas per group.

Usage:
    uv run python benchmarks/ab_activation.py --input /tmp/longmemeval_s_cleaned.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from supermem.capture.relative_dates import resolve_relative_dates
from supermem.indexer.vault import VaultIndexer
from supermem.retrieval.activation import activation_gate_open
from supermem.retrieval.hybrid import HybridRetriever
from supermem.storage.database import DatabaseManager
from supermem.storage.graph import SqliteGraphStore

from benchmarks.longmemeval_e2e import (
    _load_raw_longmemeval,
    session_recall_at_k,
    silence_benchmark_logging,
)


async def index_and_search(q, *, enable_activation: bool):
    """Index one question's haystack FTS-only and search with the given heat flag."""
    tmpdir = tempfile.TemporaryDirectory(prefix="supermem_ab_")
    workspace = Path(tmpdir.name)
    entities = workspace / "entities"
    entities.mkdir(parents=True, exist_ok=True)

    source_to_sid: dict[str, str] = {}
    sess_epochs: list[float] = []
    epochs_by_entity: list[tuple[str, float]] = []
    for idx, (sid, md_text, obs_epoch) in enumerate(q.sessions):
        fname = f"sess-{idx}.md"
        fpath = entities / fname
        grounded = (
            resolve_relative_dates(md_text, obs_epoch)
            if obs_epoch is not None
            else md_text
        )
        fpath.write_text(grounded, encoding="utf-8")
        if obs_epoch is not None:
            os.utime(fpath, (obs_epoch, obs_epoch))
            sess_epochs.append(obs_epoch)
        entity_key = f"entities/sess-{idx}"
        source_to_sid[entity_key] = sid
        if obs_epoch is not None:
            epochs_by_entity.append((entity_key, obs_epoch))

    db = DatabaseManager(workspace / "bench.db")
    await db.init()
    graph = SqliteGraphStore(db)
    graph.init()
    indexer = VaultIndexer(db, graph, vector=None, vault_path=workspace)
    await indexer.walk()
    for entity_key, obs_epoch in epochs_by_entity:
        await db.set_observed_at_for_source(entity_key, obs_epoch)

    retriever = HybridRetriever(db=db, graph=graph, vector=None)
    search_kwargs: dict = {
        "tier_limit": 3,
        "limit": 10,
        "enable_activation": enable_activation,
    }
    all_ts = [ts for ts in [q.as_of, *sess_epochs] if ts is not None]
    if all_ts:
        search_kwargs["as_of"] = max(all_ts)
    result = await retriever.search(q.question, **search_kwargs)

    rows = await retriever.get_observations(result.obs_ids)
    by_id = {row["id"]: row for row in rows if "id" in row}
    retrieved_sids = [
        source_to_sid.get(str(by_id[oid].get("source_id") or ""), "")
        for oid in result.obs_ids
        if oid in by_id
    ]
    out = {
        "obs_ids": list(result.obs_ids),
        "retrieved_sids": retrieved_sids,
        "heated": bool(result.metadata.get("activation_heat")),
    }
    await db.close()
    tmpdir.cleanup()
    return out


async def run_ab(questions, label: str) -> dict:
    rows = []
    for q in questions:
        cold = await index_and_search(q, enable_activation=False)
        hot = await index_and_search(q, enable_activation=True)
        rec = {
            "qid": q.question_id,
            "type": q.question_type,
            "gate_open": activation_gate_open(q.question),
            "heated": hot["heated"],
            "same_order": cold["obs_ids"] == hot["obs_ids"],
        }
        for k in (1, 3, 5):
            rec[f"cold_r{k}"] = session_recall_at_k(
                cold["retrieved_sids"], q.answer_session_ids, k
            )
            rec[f"hot_r{k}"] = session_recall_at_k(
                hot["retrieved_sids"], q.answer_session_ids, k
            )
        rows.append(rec)
    n = len(rows)
    agg = {"label": label, "n": n, "heated_count": sum(r["heated"] for r in rows)}
    for k in (1, 3, 5):
        agg[f"cold_r{k}"] = sum(r[f"cold_r{k}"] for r in rows) / n
        agg[f"hot_r{k}"] = sum(r[f"hot_r{k}"] for r in rows) / n
    agg["order_changed"] = sum(1 for r in rows if not r["same_order"])
    agg["rows"] = rows
    return agg


async def main_async(args) -> None:
    silence_benchmark_logging()
    questions = _load_raw_longmemeval(Path(args.input))
    print(f"loaded {len(questions)} questions", flush=True)

    groups: dict[str, list] = {
        "ku_open": [],
        "ku_shut": [],
        "ms_all": [],
        "temporal_all": [],
        "pref_open": [],
    }
    for q in questions:
        qt = q.question_type
        gate = activation_gate_open(q.question)
        if qt == "knowledge-update":
            groups["ku_open" if gate else "ku_shut"].append(q)
        elif qt == "multi-session":
            groups["ms_all"].append(q)
        elif qt == "temporal-reasoning":
            groups["temporal_all"].append(q)
        elif qt == "single-session-preference" and gate:
            groups["pref_open"].append(q)

    # cap control groups for runtime; keep ALL gate-open cases (lift measurement)
    import random

    rng = random.Random(42)
    rng.shuffle(groups["ku_shut"])
    rng.shuffle(groups["ms_all"])
    rng.shuffle(groups["temporal_all"])
    slice_spec = {
        "ku_open": groups["ku_open"],
        "ku_shut": groups["ku_shut"][: args.control],
        "ms_all": groups["ms_all"][: args.control],
        "temporal_all": groups["temporal_all"][: args.control],
        "pref_open": groups["pref_open"],
    }
    results = []
    for label, qs in slice_spec.items():
        if not qs:
            continue
        t0 = time.time()
        agg = await run_ab(qs, label)
        agg.pop("rows")
        elapsed = time.time() - t0
        results.append(agg)
        print(
            f"[{label}] n={agg['n']} heated={agg['heated_count']} order_changed={agg['order_changed']} "
            f"R@1 {agg['cold_r1']:.3f}->{agg['hot_r1']:.3f} "
            f"R@3 {agg['cold_r3']:.3f}->{agg['hot_r3']:.3f} "
            f"R@5 {agg['cold_r5']:.3f}->{agg['hot_r5']:.3f} ({elapsed:.0f}s)",
            flush=True,
        )
    out = {"results": results, "args": vars(args)}
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"written {args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--control", type=int, default=30)
    parser.add_argument("--output", default="/tmp/ab_activation_results.json")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
