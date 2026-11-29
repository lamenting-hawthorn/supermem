"""Offline deterministic tests for benchmarks.longmemeval_e2e."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.adapters.longmemeval_convert import convert
from benchmarks.longmemeval_e2e import (
    JudgeOutput,
    format_summary_table,
    load_questions,
    parse_judge_verdict,
    run_e2e,
)
from supermem.retrieval.verifier import DEFAULT_ABSTENTION_ANSWER, VerificationResult


def _make_three_case_fixture(path: Path) -> Path:
    records = [
        {
            "question_id": "q_user_1",
            "question_type": "single-session-user",
            "question": "What programming language did the user pick for the new CLI?",
            "question_date": "2024/05/10 (Fri) 10:00",
            "answer": "Rust",
            "haystack_session_ids": ["s_a", "s_b"],
            "haystack_dates": ["2024/05/01 (Wed) 09:00", "2024/05/03 (Fri) 11:00"],
            "answer_session_ids": ["s_a"],
            "haystack_sessions": [
                [
                    {
                        "role": "user",
                        "content": "I picked Rust as the programming language for the new CLI tool.",
                        "has_answer": True,
                    },
                    {
                        "role": "assistant",
                        "content": "Rust is a great choice for CLIs.",
                    },
                ],
                [
                    {
                        "role": "user",
                        "content": "I bought tomatoes and basil at the market.",
                    },
                    {"role": "assistant", "content": "Sounds like pasta night!"},
                ],
            ],
        },
        {
            "question_id": "q_pref_2",
            "question_type": "single-session-preference",
            "question": "Can you recommend a coffee brewing method for me?",
            "question_date": "2024/05/12 (Sun) 08:30",
            "answer": "The user prefers pour-over coffee with light roast beans.",
            "haystack_session_ids": ["s_p1", "s_p2"],
            "haystack_dates": ["2024/05/02 (Thu) 08:00", "2024/05/04 (Sat) 14:00"],
            "answer_session_ids": ["s_p2"],
            "haystack_sessions": [
                [
                    {
                        "role": "user",
                        "content": "I walked five miles along the river today.",
                    },
                ],
                [
                    {
                        "role": "user",
                        "content": "I always prefer the pour-over coffee brewing method with light roast beans.",
                        "has_answer": True,
                    },
                ],
            ],
        },
        {
            "question_id": "q_missing_3_abs",
            "question_type": "single-session-user",
            "question": "What is the name of the user's sailboat?",
            "question_date": "2024/05/15 (Wed) 15:00",
            "answer": "",
            "haystack_session_ids": ["s_x1"],
            "haystack_dates": ["2024/05/05 (Sun) 12:00"],
            "answer_session_ids": [],
            "haystack_sessions": [
                [
                    {
                        "role": "user",
                        "content": "I went hiking in the mountains last weekend.",
                    },
                ],
            ],
        },
    ]
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return path


class _FakeReader:
    def __init__(self) -> None:
        self.called_queries: list[str] = []

    async def verify(
        self,
        query: str,
        observations: list[dict[str, Any]],
        *,
        question_date: str | None = None,
        confidence: dict[str, Any] | None = None,
    ) -> VerificationResult:
        self.called_queries.append(query)
        joined = "\n".join(str(o.get("content") or "") for o in observations).lower()
        if "rust" in joined and "language" in query.lower():
            return VerificationResult(
                answerable=True,
                answer="Rust",
                reason="Matched Rust CLI note",
                evidence_ids=(int(observations[0]["id"]),),
                prompt_tokens=110,
                completion_tokens=12,
            )
        if "pour-over" in joined and "coffee" in query.lower():
            return VerificationResult(
                answerable=True,
                answer="Try pour-over coffee with light roast beans.",
                reason="Matched user preference",
                evidence_ids=(int(observations[0]["id"]),),
                prompt_tokens=130,
                completion_tokens=18,
            )
        return VerificationResult(
            answerable=False,
            answer=DEFAULT_ABSTENTION_ANSWER,
            reason="Not in memory",
            evidence_ids=(),
            prompt_tokens=90,
            completion_tokens=14,
        )


class _FakeJudge:
    def __init__(self) -> None:
        self.called_ids: list[str] = []

    async def __call__(self, pred: dict[str, Any]) -> JudgeOutput:
        self.called_ids.append(str(pred["question_id"]))
        hyp = str(pred.get("hypothesis") or "").lower()
        if pred.get("is_abstention"):
            ok = "don't have enough information" in hyp
            return JudgeOutput(
                correct=ok,
                raw_response="yes" if ok else "no",
                prompt_tokens=40,
                completion_tokens=2,
            )
        if pred["question_id"] == "q_user_1":
            ok = "rust" in hyp
        elif pred["question_id"] == "q_pref_2":
            ok = "pour-over" in hyp
        else:
            ok = False
        return JudgeOutput(
            correct=ok,
            raw_response="yes" if ok else "no",
            prompt_tokens=45,
            completion_tokens=2,
        )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("yes", True),
        ("Yes.", True),
        ("YES, the answer matches.", True),
        ("no", False),
        ("No, it hallucinated.", False),
        ('```json\n{"verdict": "yes"}\n```', True),
        ('{"correct": false}', False),
        ('{"correct": true}', True),
        ("Verdict: yes", True),
        ("Answer: no", False),
        ("Yes and no both appear here", True),  # starts with "yes"
        ("Could be yes or no", False),  # ambiguous -> fail-closed
        ("", False),
    ],
)
def test_parse_judge_verdict_edge_cases(raw: str, expected: bool) -> None:
    assert parse_judge_verdict(raw) is expected


@pytest.mark.asyncio
async def test_e2e_predict_only_evaluate_only_and_resume(tmp_path: Path) -> None:
    fixture = _make_three_case_fixture(tmp_path / "longmemeval_mini.json")
    out_dir = tmp_path / "artifacts"

    reader = _FakeReader()
    judge = _FakeJudge()

    # Step 1: --predict-only runs all 3 questions, skips judge
    summary_pred = await run_e2e(
        input_path=fixture,
        out_dir=out_dir,
        top_k=5,
        predict_only=True,
        resume=True,
        concurrency=2,
        enable_vector=False,
        verifier=reader,
        judge=judge,
    )
    assert len(reader.called_queries) == 3
    assert len(judge.called_ids) == 0
    assert (out_dir / "predictions.jsonl").is_file()
    assert not (out_dir / "judgments.jsonl").exists()
    assert summary_pred["total_questions"] == 3
    assert summary_pred["e2e_accuracy"] is None
    assert summary_pred["retrieval"]["r_at_5"] == 1.0
    assert summary_pred["retrieval"]["r_at_10"] == 1.0

    # Step 2: Re-running --predict-only with --resume must NOT re-run any completed IDs
    reader_resume = _FakeReader()
    await run_e2e(
        input_path=fixture,
        out_dir=out_dir,
        top_k=5,
        predict_only=True,
        resume=True,
        concurrency=2,
        enable_vector=False,
        verifier=reader_resume,
    )
    assert reader_resume.called_queries == []

    # Step 3: --evaluate-only scores existing predictions.jsonl without re-running reader
    summary_eval = await run_e2e(
        input_path=None,
        out_dir=out_dir,
        evaluate_only=True,
        resume=True,
        concurrency=2,
        judge=judge,
        answer_model="fake-reader",
        judge_model="fake-judge",
    )
    assert sorted(judge.called_ids) == ["q_missing_3_abs", "q_pref_2", "q_user_1"]
    assert (out_dir / "judgments.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()

    # Step 4: Re-running --evaluate-only with --resume must NOT re-run completed judgments
    judge_resume = _FakeJudge()
    await run_e2e(
        input_path=None,
        out_dir=out_dir,
        evaluate_only=True,
        resume=True,
        judge=judge_resume,
        answer_model="fake-reader",
        judge_model="fake-judge",
    )
    assert judge_resume.called_ids == []

    # Verify summary.json schema and separated Retrieval vs QA metrics
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved == summary_eval
    assert saved["total_questions"] == 3
    assert saved["judged_questions"] == 3
    assert saved["correct"] == 3
    assert saved["e2e_accuracy"] == 1.0
    assert saved["answerable_total"] == 2
    assert saved["answerable_accuracy"] == 1.0
    assert saved["abstention_total"] == 1
    assert saved["abstention_accuracy"] == 1.0
    assert saved["retrieval"]["evaluated_questions"] == 2
    assert saved["retrieval"]["r_at_5"] == 1.0
    assert saved["retrieval"]["r_at_10"] == 1.0
    assert saved["context_tokens"]["mean_approx_tokens"] > 0
    assert saved["context_tokens"]["mean_prompt_tokens"] == pytest.approx(110.0)
    assert set(saved["by_question_type"].keys()) == {
        "single-session-user",
        "single-session-preference",
        "abstention",
    }

    table = format_summary_table(saved)
    assert "E2E QA Acc" in table
    assert "Ret R@5" in table
    assert "Ret R@10" in table
    assert "abstention" in table


@pytest.mark.asyncio
async def test_converted_dataset_dir_input_supported(tmp_path: Path) -> None:
    raw_json = _make_three_case_fixture(tmp_path / "raw.json")
    raw_jsonl = tmp_path / "raw.jsonl"
    records = json.loads(raw_json.read_text(encoding="utf-8"))
    raw_jsonl.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    converted_dir = tmp_path / "converted"
    convert(raw_jsonl, converted_dir)

    qs = load_questions(
        converted_dir, question_types={"_abs", "single-session-preference"}
    )
    assert len(qs) == 2
    assert {q.question_id for q in qs} == {"q_pref_2", "q_missing_3_abs"}

    reader = _FakeReader()
    judge = _FakeJudge()
    out_dir = tmp_path / "dir_out"
    summary = await run_e2e(
        input_path=converted_dir,
        out_dir=out_dir,
        question_types={"_abs", "single-session-preference"},
        enable_vector=False,
        verifier=reader,
        judge=judge,
    )
    assert summary["total_questions"] == 2
    assert summary["judged_questions"] == 2
    assert summary["abstention_total"] == 1
    assert summary["abstention_accuracy"] == 1.0
