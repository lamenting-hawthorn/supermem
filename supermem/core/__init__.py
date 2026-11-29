"""Core ABCs — the only contracts that cross layer boundaries."""

from supermem.core.retriever import BaseRetriever, RetrievalResult
from supermem.core.model_client import BaseModelClient
from supermem.core.graph_store import GraphStore
from supermem.core.vector_store import VectorStore

__all__ = [
    "BaseRetriever",
    "RetrievalResult",
    "BaseModelClient",
    "GraphStore",
    "VectorStore",
]
