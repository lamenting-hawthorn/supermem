"""Provider seam for optional atomic-fact extraction.

supermem intentionally ships no built-in LLM extractor. Applications provide a
small callable implementing :class:`FactExtractor`; the write path invokes it
only when SUPERMEM_FACT_EXTRACTION is enabled and degrades to the ordinary
episode write on provider failure.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass
from typing import Protocol, TypeAlias, runtime_checkable

FactTuple: TypeAlias = tuple[str, str | None, float | None]
FactLike: TypeAlias = "ExtractedFact | FactTuple"
FactResult: TypeAlias = Iterable[FactLike]


@dataclass(frozen=True, slots=True)
class ExtractedFact:
    """One atomic fact extracted from an episode."""

    text: str
    slot_key: str | None = None
    observed_at: float | None = None
    obs_type: str = "fact"


@runtime_checkable
class FactExtractor(Protocol):
    """Callable provider protocol for atomic fact extraction.

    Providers receive privacy-filtered episode text and the episode's reference
    timestamp. They may be synchronous or asynchronous and may return either
    ExtractedFact objects or `(text, slot_key, observed_at)` tuples.
    """

    def __call__(
        self, episode_text: str, reference_timestamp: float
    ) -> FactResult | Awaitable[FactResult]:
        """Extract atomic facts without mutating the source episode."""
        ...


def coerce_extracted_facts(items: FactResult) -> list[ExtractedFact]:
    """Normalize provider output and discard malformed or empty facts."""
    facts: list[ExtractedFact] = []
    for item in items:
        if isinstance(item, ExtractedFact):
            fact = item
        else:
            try:
                text, slot_key, observed_at = item
                coerced_observed_at = (
                    float(observed_at) if observed_at is not None else None
                )
            except (TypeError, ValueError, OverflowError):
                continue
            fact = ExtractedFact(
                text=str(text),
                slot_key=str(slot_key) if slot_key else None,
                observed_at=coerced_observed_at,
            )
        if fact.text is None:
            continue
        text = str(fact.text).strip()
        if not text:
            continue
        slot_key_text = fact.slot_key.strip() if fact.slot_key else ""
        obs_type_text = fact.obs_type.strip() if fact.obs_type else ""
        facts.append(
            ExtractedFact(
                text=text,
                slot_key=slot_key_text or None,
                observed_at=fact.observed_at,
                obs_type=obs_type_text or "fact",
            )
        )
    return facts


async def invoke_fact_extractor(
    provider: FactExtractor,
    episode_text: str,
    reference_timestamp: float,
) -> list[ExtractedFact]:
    """Invoke a sync or async provider and normalize its fact tuples."""
    # The canonical seam is callable. Accepting extract/extract_facts as a
    # structural provider method costs nothing and keeps the seam convenient
    # for applications that already organize providers as small classes.
    method = getattr(provider, "extract", None) or getattr(
        provider, "extract_facts", None
    )
    result = (
        method(episode_text, reference_timestamp)
        if method is not None
        else provider(episode_text, reference_timestamp)
    )
    if inspect.isawaitable(result):
        result = await result
    return coerce_extracted_facts(result)


__all__ = [
    "ExtractedFact",
    "FactExtractor",
    "FactResult",
    "FactTuple",
    "coerce_extracted_facts",
    "invoke_fact_extractor",
]
