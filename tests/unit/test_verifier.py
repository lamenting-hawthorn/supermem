"""Offline unit tests for supermem.retrieval.verifier."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from supermem.config import (
    SUPERMEM_ANSWER_VERIFIER,
    answer_verifier_enabled_from_env,
)
from supermem.core.retriever import RetrievalResult
from supermem.retrieval.verifier import (
    DEFAULT_ABSTENTION_ANSWER,
    AnswerabilityVerifier,
    OpenAICompatibleVerifier,
    VerificationResult,
    build_verification_messages,
    parse_verification_response,
    verify_retrieval,
)


class _FakeVerifier:
    """Deterministic offline verifier for protocol and verify_retrieval tests."""

    def __init__(self, result: VerificationResult) -> None:
        self._result = result
        self.calls: list[dict[str, Any]] = []

    async def verify(
        self,
        query: str,
        observations: list[dict[str, Any]],
        *,
        question_date: str | None = None,
        confidence: dict[str, Any] | None = None,
    ) -> VerificationResult:
        self.calls.append(
            {
                "query": query,
                "observations": observations,
                "question_date": question_date,
                "confidence": confidence,
            }
        )
        return self._result


class _StubRetriever:
    """Minimal retriever stub exposing get_observations()."""

    def __init__(self, rows_by_id: dict[int, dict[str, Any]]) -> None:
        self._rows = rows_by_id

    async def get_observations(self, ids: list[int]) -> list[dict[str, Any]]:
        # Deliberately return out of order to test rank preservation.
        return [self._rows[i] for i in reversed(ids) if i in self._rows]


def test_answer_verifier_config_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    assert SUPERMEM_ANSWER_VERIFIER is False
    monkeypatch.delenv("SUPERMEM_ANSWER_VERIFIER", raising=False)
    assert answer_verifier_enabled_from_env() is False
    monkeypatch.setenv("SUPERMEM_ANSWER_VERIFIER", "true")
    assert answer_verifier_enabled_from_env() is True
    monkeypatch.setenv("SUPERMEM_ANSWER_VERIFIER", "0")
    assert answer_verifier_enabled_from_env() is False


def test_protocol_and_dataclass_contract() -> None:
    res = VerificationResult(
        answerable=True,
        answer="Blue",
        reason="Stated in obs 1",
        evidence_ids=(1,),
        prompt_tokens=100,
        completion_tokens=20,
    )
    assert res.answerable is True
    assert res.evidence_ids == (1,)
    with pytest.raises(AttributeError):
        res.answerable = False  # type: ignore[misc]

    fake = _FakeVerifier(res)
    assert isinstance(fake, AnswerabilityVerifier)
    assert isinstance(OpenAICompatibleVerifier(api_key="test"), AnswerabilityVerifier)


def test_parse_verification_response_variants() -> None:
    # 1. Clean JSON
    clean = json.dumps(
        {
            "answerable": True,
            "answer": "Seattle",
            "reason": "User moved to Seattle in obs 42.",
            "evidence_ids": [42, "7"],
        }
    )
    r1 = parse_verification_response(clean, prompt_tokens=50, completion_tokens=15)
    assert r1 == VerificationResult(
        answerable=True,
        answer="Seattle",
        reason="User moved to Seattle in obs 42.",
        evidence_ids=(42, 7),
        prompt_tokens=50,
        completion_tokens=15,
    )

    # 2. Markdown ```json``` fenced response
    fenced = '```json\n{"answerable": false, "answer": null, "reason": "Not mentioned", "evidence_ids": []}\n```'
    r2 = parse_verification_response(fenced)
    assert r2.answerable is False
    assert r2.answer is None
    assert r2.reason == "Not mentioned"
    assert r2.evidence_ids == ()

    # 3. Missing fields + bad evidence_ids entries
    partial = (
        '{"answerable": true, "answer": "42", "evidence_ids": [1, "bad", true, 3]}'
    )
    r3 = parse_verification_response(partial)
    assert r3.answerable is True
    assert r3.answer == "42"
    assert r3.reason == ""
    assert r3.evidence_ids == (1, 3)

    # 4. Malformed JSON graceful fallback (never raises)
    r4 = parse_verification_response("Sorry, I cannot format JSON right now.")
    assert r4.answerable is False
    assert r4.answer is None
    assert "Failed to parse" in r4.reason
    assert r4.evidence_ids == ()


def test_build_verification_messages_includes_metadata() -> None:
    obs = [
        {
            "id": 11,
            "observed_at": 1700000000.0,  # 2023-11-14 22:13 UTC
            "source_id": "entities/session-1",
            "content": "User said they prefer pour-over coffee over espresso.",
        }
    ]
    conf = {
        "low_confidence": True,
        "missing_focal_terms": ["matcha", "latte"],
        "focal_coverage": 0.25,
        "lexical_overlap": 0.1,
    }
    msgs = build_verification_messages(
        "What matcha latte brand does the user prefer?",
        obs,
        question_date="2024-01-10",
        confidence=conf,
    )
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    user_msg = msgs[1]["content"]
    assert "Question Date: 2024-01-10" in user_msg
    assert "2023-11-14 22:13 UTC" in user_msg
    assert "obs_id=11" in user_msg
    assert "missing_focal_terms=matcha, latte" in user_msg
    assert "low_confidence=True" in user_msg


@pytest.mark.asyncio
async def test_verify_retrieval_answerable_and_abstention_flows() -> None:
    stub = _StubRetriever(
        {
            10: {
                "id": 10,
                "content": "User lives in Portland.",
                "observed_at": 1700000000.0,
            },
            20: {
                "id": 20,
                "content": "User moved to Austin.",
                "observed_at": 1710000000.0,
            },
        }
    )

    # Answerable flow: ranked order [20, 10] preserved & confidence forwarded
    ans_fake = _FakeVerifier(
        VerificationResult(
            answerable=True,
            answer="Austin",
            reason="Obs 20 is newer",
            evidence_ids=(20,),
        )
    )
    ret_res = RetrievalResult(
        obs_ids=[20, 10],
        source_tier=3,
        metadata={"confidence": {"low_confidence": False, "missing_focal_terms": []}},
    )
    out = await verify_retrieval(
        stub,  # type: ignore[arg-type]
        "Where does the user live?",
        ret_res,
        ans_fake,
        question_date="2024-05-01",
    )
    assert out.answerable is True
    assert out.answer == "Austin"
    assert [o["id"] for o in ans_fake.calls[0]["observations"]] == [20, 10]
    assert ans_fake.calls[0]["question_date"] == "2024-05-01"
    assert ans_fake.calls[0]["confidence"]["low_confidence"] is False

    # Abstention (_abs) flow with limit=1
    abs_fake = _FakeVerifier(
        VerificationResult(
            answerable=False,
            answer=DEFAULT_ABSTENTION_ANSWER,
            reason="Pet name not present in retrieved memories.",
            evidence_ids=(),
        )
    )
    abs_out = await verify_retrieval(
        stub,  # type: ignore[arg-type]
        "What is the user's dog's name?",
        ret_res,
        abs_fake,
        limit=1,
    )
    assert abs_out.answerable is False
    assert abs_out.answer == DEFAULT_ABSTENTION_ANSWER
    assert len(abs_fake.calls[0]["observations"]) == 1


@pytest.mark.asyncio
async def test_openai_compatible_verifier_offline_transport() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "answerable": True,
                                    "answer": "Green tea",
                                    "reason": "Found in obs 5",
                                    "evidence_ids": [5],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        verifier = OpenAICompatibleVerifier(
            base_url="https://example.test/v1",
            api_key="sk-offline",
            model="test-model",
            client=client,
        )
        # Empty observations short-circuit without HTTP call
        empty_res = await verifier.verify("Anything?", [])
        assert empty_res.answerable is False
        assert empty_res.answer == DEFAULT_ABSTENTION_ANSWER
        assert "url" not in captured

        res = await verifier.verify(
            "What tea does the user drink?",
            [{"id": 5, "content": "User drinks green tea every morning."}],
            question_date="2024-06-01",
            confidence={"low_confidence": False, "missing_focal_terms": []},
        )

    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-offline"
    assert captured["body"]["model"] == "test-model"
    assert res.answerable is True
    assert res.answer == "Green tea"
    assert res.evidence_ids == (5,)
    assert res.prompt_tokens == 120
    assert res.completion_tokens == 25


def test_parse_verification_response_edge_cases_and_evidence_allowlist() -> None:
    from supermem.retrieval.verifier import parse_verification_response

    # String "false" must NOT coerce to True
    r_false = parse_verification_response(
        '{"answerable": "false", "answer": null, "reason": "unstated", "evidence_ids": ["--1", "999", 2]}',
        allowed_evidence_ids={1, 2},
    )
    assert r_false.answerable is False
    assert r_false.evidence_ids == (2,)

    # Non-dict JSON fails closed
    r_list = parse_verification_response("[1, 2, 3]")
    assert r_list.answerable is False
    assert r_list.evidence_ids == ()


def test_synthesis_prompt_and_default_max_tokens() -> None:
    msgs = build_verification_messages(
        "How many plants did I acquire?",
        [{"id": 1, "content": "Bought a peace lily."}],
        confidence={"low_confidence": False, "missing_focal_terms": ["plants"]},
    )
    system_prompt = msgs[0]["content"]
    user_prompt = msgs[1]["content"]
    assert "synthesize across multiple excerpts" in system_prompt
    assert "NOT guaranteed to be sorted chronologically" in system_prompt
    assert (
        "computing the days/weeks/months between them is required synthesis"
        in system_prompt
    )
    assert "superordinate categories or synonyms" in user_prompt

    verifier = OpenAICompatibleVerifier(api_key="test")
    assert verifier._max_tokens == 4096
