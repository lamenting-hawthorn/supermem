"""Unit tests for zero-LLM preference extraction, query sharpening, and boosting."""

from __future__ import annotations

from pathlib import Path

import pytest

from supermem.capture.fact_extractor import FactExtractor, invoke_fact_extractor
from supermem.capture.preference_extractor import (
    PreferenceExtractor,
    extract_preferences,
    extract_user_authored_text,
)
from supermem.composition import MemoryStores
from supermem.core.retriever import RetrievalResult
from supermem.retrieval.hybrid import HybridRetriever
from supermem.retrieval.preference import (
    is_preference_query,
    preference_cue_score,
    sharpen_preference_query,
)
from supermem.storage.database import DatabaseManager


class _FakeGraph:
    available = False


class _FakeRanked:
    def __init__(
        self,
        tier: int,
        ids: list[int],
        *,
        scores: dict[int, float] | None = None,
    ) -> None:
        self._tier = tier
        self._ids = ids
        self._scores = scores
        self.available = True
        self.queries: list[str] = []

    async def search(self, query: str, limit: int = 20, **_kwargs) -> RetrievalResult:
        self.queries.append(query)
        meta = {"scores": dict(self._scores)} if self._scores is not None else {}
        return RetrievalResult(
            obs_ids=list(self._ids[:limit]),
            source_tier=self._tier,
            metadata=meta,
        )


# ── Part 1: PreferenceExtractor ──────────────────────────────────────────────


def test_preference_extractor_filters_assistant_lines_and_extracts_user_cues() -> None:
    transcript = """
- user: I currently use DaVinci Resolve for my YouTube video editing.
- assistant: I love DaVinci Resolve! I prefer using it for color grading too, and I recommend trying Fusion.
- user: I also shoot on a Sony A7III and I prefer lightweight travel lenses.
- assistant: My favorite travel lens is the 24-70mm. I enjoy helping with camera gear!
- user: What tripod should I pack?
"""
    extractor = PreferenceExtractor()
    assert isinstance(extractor, FactExtractor)

    facts = extractor(transcript, 1_700_000_000.0)
    texts = [f.text for f in facts]

    assert any("DaVinci Resolve" in t for t in texts)
    assert any("Sony A7III" in t for t in texts)
    # Assistant lines must never leak into extracted user preferences.
    assert not any("color grading" in t for t in texts)
    assert not any("24-70mm" in t for t in texts)
    assert not any("helping with camera gear" in t for t in texts)
    assert all(f.obs_type == "preference" for f in facts)
    assert all(f.observed_at == 1_700_000_000.0 for f in facts)


def test_preference_extractor_plain_note_dedup_and_bounds() -> None:
    long_tail = " ".join(["equipment"] * 60)
    note = (
        "I like it. "  # < 15 chars -> skipped
        "Do I like spicy food? "  # pure question -> skipped
        "I prefer spicy Thai food with extra basil. "
        "I prefer spicy Thai food with extra basil! "  # duplicate -> deduped
        "I'm allergic to peanuts and shellfish. "
        f"I really enjoy testing photography {long_tail}."
    )
    facts = extract_preferences(note, 1_700_000_000.0, max_preferences=2)
    assert len(facts) == 2
    assert facts[0].text == "I prefer spicy Thai food with extra basil."
    assert facts[1].text == "I'm allergic to peanuts and shellfish."

    all_facts = extract_preferences(note, 1_700_000_000.0, max_preferences=10)
    assert len(all_facts) == 3
    assert len(all_facts[2].text) <= 300


def test_extract_user_authored_text_handles_human_ai_roles() -> None:
    transcript = (
        "Human: I'm based in Seattle.\nAnd I love rainy hikes.\nAI: I love Seattle too!"
    )
    user_only = extract_user_authored_text(transcript)
    assert "Seattle" in user_only
    assert "rainy hikes" in user_only
    assert "Seattle too" not in user_only


@pytest.mark.asyncio
async def test_preference_extractor_works_with_invoke_fact_extractor() -> None:
    extractor = PreferenceExtractor()
    facts = await invoke_fact_extractor(
        extractor,
        "user: My favorite coffee roast is light Ethiopian pour-over.",
        1_700_000_123.0,
    )
    assert len(facts) == 1
    assert facts[0].obs_type == "preference"
    assert "Ethiopian" in facts[0].text


@pytest.mark.asyncio
async def test_composition_preference_extraction_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = DatabaseManager(tmp_path / "pref.db")
    await db.init()
    try:
        stores = MemoryStores(
            db=db,
            graph=_FakeGraph(),
            vector=None,
            retriever=HybridRetriever(db=db, graph=_FakeGraph(), vector=None),
        )
        # Default OFF: no preference rows written.
        monkeypatch.delenv("SUPERMEM_PREFERENCE_EXTRACTION", raising=False)
        res_off = await stores.write_observation_with_revision(
            "user: I prefer dark roast espresso in the morning."
        )
        assert res_off["fact_ids"] == []

        # Enabled ON: extracts and writes obs_type="preference".
        monkeypatch.setenv("SUPERMEM_PREFERENCE_EXTRACTION", "true")
        res_on = await stores.write_observation_with_revision(
            "user: I currently use Neovim for all my Python coding."
        )
        assert len(res_on["fact_ids"]) == 1
        rows = await db.get_observations(res_on["fact_ids"])
        assert rows[0]["type"] == "preference"
        assert "Neovim" in rows[0]["content"]
    finally:
        await db.close()


# ── Part 2: Preference-Intent Query Sharpening & Cue Scoring ─────────────────


@pytest.mark.parametrize(
    "query",
    [
        "Can you recommend some resources where I can learn more about video editing?",
        "Can you suggest accessories for my photography setup?",
        "Any recommendations for spicy Thai restaurants?",
        "What should I watch tonight?",
        "Do you have any tips for my marathon training?",
        "Suggest a good book for me to read on the flight.",
        "What lens would complement my Sony A7III?",
        "Can you suggest something I might find interesting?",
    ],
)
def test_is_preference_query_positive(query: str) -> None:
    assert is_preference_query(query) is True


@pytest.mark.parametrize(
    "query",
    [
        "What degree did I graduate with?",
        "When did I visit Paris?",
        "Where did I buy my Sony camera?",
        "What did I bake for my uncle's birthday party?",
        "How many books did I read last month?",
        "What is my sister's phone number?",
        "",
    ],
)
def test_is_preference_query_negative(query: str) -> None:
    assert is_preference_query(query) is False


def test_sharpen_preference_query_extracts_topic_or_falls_back() -> None:
    assert (
        sharpen_preference_query(
            "Can you recommend some resources where I can learn more about video editing?"
        )
        == "video editing"
    )
    assert (
        sharpen_preference_query(
            "Can you suggest accessories for my photography setup?"
        )
        == "accessories photography setup"
    )
    assert (
        sharpen_preference_query(
            "Can you suggest a hotel for my upcoming trip to Miami?"
        )
        == "hotel trip Miami"
    )
    # Short query with < 2 content tokens falls back to original query.
    short = "Can you recommend a book?"
    assert sharpen_preference_query(short) == short


def test_preference_cue_score_respects_obs_type_and_roles() -> None:
    assert preference_cue_score("anything", obs_type="preference") == 1.0
    assert (
        preference_cue_score("assistant: I love Thai food and I prefer spicy dishes!")
        == 0.0
    )
    assert (
        preference_cue_score(
            "user: I prefer spicy Thai food. I also love ramen. I'm vegetarian."
        )
        == 1.0
    )
    assert preference_cue_score("The meeting was rescheduled to Tuesday.") == 0.0


# ── End-to-End HybridRetriever Preference Boost ──────────────────────────────


@pytest.mark.asyncio
async def test_hybrid_preference_boost_promotes_preference_session(
    tmp_path: Path,
) -> None:
    db = DatabaseManager(tmp_path / "hybrid_pref.db")
    await db.init()
    try:
        retriever = HybridRetriever(db=db, graph=_FakeGraph(), vector=None)
        generic_id = await db.write_observation(
            "user: Video editing tutorials exist on many websites.\n"
            "assistant: I love video editing and I recommend several courses."
        )
        pref_id = await db.write_observation(
            "user: I currently use DaVinci Resolve for video editing and I prefer "
            "short hands-on tutorials.\n"
            "assistant: Great choice!"
        )

        # Generic session starts slightly ahead on raw vector similarity.
        retriever._fts = _FakeRanked(1, [])
        retriever._vector = _FakeRanked(
            3,
            [generic_id, pref_id],
            scores={generic_id: 0.72, pref_id: 0.70},
        )

        result = await retriever.search(
            "Can you recommend some resources where I can learn more about video editing?",
            tier_limit=3,
            fusion="score_interp",
        )
        assert result.obs_ids[0] == pref_id
        assert result.metadata.get("preference_query") is True
        # Sharpened topic query was also dispatched.
        assert "video editing" in retriever._vector.queries
        # Topical score stays unpolluted (0.8 * 0.70 = 0.56) while fusion_score carries the boost.
        conf = result.metadata["confidence"]
        assert conf["top_score"] == pytest.approx(0.56)
        assert conf["fusion_score"] > conf["top_score"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_hybrid_non_preference_query_is_untouched(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "hybrid_factual.db")
    await db.init()
    try:
        retriever = HybridRetriever(db=db, graph=_FakeGraph(), vector=None)
        factual_id = await db.write_observation(
            "I graduated with a computer science degree in 2019."
        )
        pref_id = await db.write_observation(
            "I love computer science and I prefer systems courses."
        )
        retriever._fts = _FakeRanked(1, [])
        retriever._vector = _FakeRanked(
            3,
            [factual_id, pref_id],
            scores={factual_id: 0.72, pref_id: 0.70},
        )

        result = await retriever.search(
            "What degree did I graduate with?",
            tier_limit=3,
            fusion="score_interp",
        )
        assert result.obs_ids[0] == factual_id
        assert "preference_query" not in result.metadata
        assert len(retriever._vector.queries) == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_hybrid_preference_boost_can_be_disabled_via_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SUPERMEM_PREFERENCE_BOOST", "false")
    db = DatabaseManager(tmp_path / "hybrid_pref_off.db")
    await db.init()
    try:
        retriever = HybridRetriever(db=db, graph=_FakeGraph(), vector=None)
        generic_id = await db.write_observation("General video editing overview.")
        pref_id = await db.write_observation(
            "I currently use DaVinci Resolve for video editing."
        )
        retriever._fts = _FakeRanked(1, [])
        retriever._vector = _FakeRanked(
            3,
            [generic_id, pref_id],
            scores={generic_id: 0.72, pref_id: 0.70},
        )

        result = await retriever.search(
            "Can you recommend some resources for video editing?",
            tier_limit=3,
            fusion="score_interp",
        )
        assert result.obs_ids[0] == generic_id
        assert "preference_query" not in result.metadata
        assert len(retriever._vector.queries) == 1
    finally:
        await db.close()


def test_is_preference_query_guards_past_tense_factual_recall() -> None:
    assert is_preference_query("What book did Sarah recommend a month ago?") is False
    assert is_preference_query("Did my doctor suggest a new medication?") is False
