"""Shared lazy registry for memory connectors."""

from __future__ import annotations

import importlib

from memory_connectors.base import BaseMemoryConnector

CONNECTOR_SPECS: dict[str, str] = {
    "chatgpt": "memory_connectors.chatgpt_history.connector.ChatGPTHistoryConnector",
    "chatgpt-ai": "memory_connectors.chatgpt_history.embedding_connector.ChatGPTEmbeddingConnector",
    "notion": "memory_connectors.notion.connector.NotionConnector",
    "nuclino": "memory_connectors.nuclino.connector.NuclinoConnector",
    "github": "memory_connectors.github_live.connector.GitHubLiveConnector",
    "google-docs": "memory_connectors.google_docs_live.connector.GoogleDocsLiveConnector",
}


def available_connectors() -> list[str]:
    """Return the registered connector names."""
    return list(CONNECTOR_SPECS)


def load_connector_class(name: str) -> type[BaseMemoryConnector]:
    """Load one connector class lazily by registry name."""
    try:
        fqcn = CONNECTOR_SPECS[name]
    except KeyError:
        raise KeyError(f"unknown connector: {name}") from None

    module_path, class_name = fqcn.rsplit(".", 1)
    module = importlib.import_module(module_path)
    connector_class = getattr(module, class_name)
    if not issubclass(connector_class, BaseMemoryConnector):
        raise TypeError(f"{fqcn} is not a BaseMemoryConnector")
    return connector_class
