"""Schema validation for the comparative benchmark harness.

The repository carries two benchmark harnesses with distinct dataset
schemas:

- ``benchmarks/runner.py`` — the frozen BM-0 acceptance oracle. Its dataset
  (bm0-local) uses ``id``/``scenario``/``query`` rows plus a separate
  expected-results.json oracle.
- ``benchmarks/compare_runner.py`` — the comparative harness. Its datasets
  (competitive-local, paraphrase-local) use ``query_id`` rows with inline
  ``expected`` blocks, loaded through harness_types.load_cases.

Pointing the comparative harness at a BM-0 dataset must fail fast with a
schema error naming the mismatch — a bare KeyError misdiagnoses an
operator error as a harness bug.
"""

import json

import pytest

from benchmarks.harness_types import load_cases


def _write_rows(tmp_path, rows):
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "dataset.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return ds


def test_load_cases_rejects_bm0_schema_with_actionable_error(tmp_path):
    ds = _write_rows(
        tmp_path, [{"id": "BM0-01", "scenario": "exact_positive", "query": "q"}]
    )
    with pytest.raises(ValueError, match="query_id"):
        load_cases(ds)


def test_load_cases_rejects_rows_missing_query(tmp_path):
    ds = _write_rows(tmp_path, [{"query_id": "x-01"}])
    with pytest.raises(ValueError, match="query"):
        load_cases(ds)


def test_load_cases_accepts_comparative_schema(tmp_path):
    ds = _write_rows(
        tmp_path,
        [
            {
                "query_id": "x-01",
                "query": "q",
                "expected": {"case_type": "exact_positive"},
            }
        ],
    )
    cases = load_cases(ds)
    assert len(cases) == 1
    assert cases[0].query_id == "x-01"
