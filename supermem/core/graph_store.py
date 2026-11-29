"""Canonical contract for entity-graph storage backends used by retrieval tier 2."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable


@runtime_checkable
class GraphStore(Protocol):
    """Minimal backend-neutral entity-graph surface.

    Implementations encapsulate backend-specific edge persistence and traversal.
    Lifecycle entity metadata remains owned by the main database; this contract
    covers derived directed adjacency only.
    """

    def init(self) -> None:
        """Initialize backend resources; schema-owning backends may treat this as a no-op."""
        ...

    @property
    def available(self) -> bool:
        """Whether the backend can currently serve graph operations."""
        ...

    async def add_edge(
        self,
        src: str,
        dst: str,
        anchor: str | None = None,
        edge_type: str = "wikilink",
    ) -> None:
        """Create or update a directed typed edge from ``src`` to ``dst``."""
        ...

    async def remove_edges_from(self, src: str, edge_type: str | None = None) -> None:
        """Remove outgoing edges from an entity, optionally restricted by type."""
        ...

    async def remove_entity(self, name: str, edge_type: str | None = None) -> None:
        """Remove incoming/outgoing edges for an entity, optionally by type."""
        ...

    async def incremental_update(
        self,
        entity_name: str,
        new_targets: list[str],
        edge_type: str = "wikilink",
    ) -> None:
        """Replace one type of outgoing entity edges with ``new_targets``."""
        ...

    async def expand(
        self,
        entity_names: list[str],
        hops: int = 2,
        edge_types: Iterable[str] | str | None = None,
        *,
        edge_type: str | None = None,
    ) -> list[str]:
        """Return distinct entities reachable within ``hops`` hops, excluding seeds."""
        ...

    async def get_neighbors(
        self,
        entity_name: str,
        edge_types: Iterable[str] | str | None = None,
        *,
        edge_type: str | None = None,
    ) -> list[str]:
        """Return direct one-hop neighbors of an entity."""
        ...
