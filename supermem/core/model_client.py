"""BaseModelClient ABC — abstracts LLM providers behind a uniform chat interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseModelClient(ABC):
    """
    Uniform async chat-completion interface.

    Contract rules:
    - chat_completion() MUST be async.
    - chat_completion() MUST raise LLMProviderError (from supermem.errors) on failure.
    - Subclasses MUST NOT import from storage, retrieval, or capture layers.

    Provider selection belongs to the implementation/composition layer
    (`supermem.model`), not to this dependency-neutral contract.
    """

    @abstractmethod
    async def chat_completion(
        self,
        messages: list[dict],
        model: str,
        **kwargs,
    ) -> str:
        """
        Call the LLM and return the assistant reply as a plain string.

        Args:
            messages: OpenAI-format message list [{"role": ..., "content": ...}, ...]
            model: Model identifier string (provider-specific).
            **kwargs: Extra params forwarded to the provider (temperature, max_tokens, etc.)

        Returns:
            The assistant reply as a string.

        Raises:
            LLMProviderError: On any provider-side failure.
        """
