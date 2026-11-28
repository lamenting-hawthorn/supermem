"""Single swap-point seam for a future LadybugDB backend."""

from __future__ import annotations

from collections.abc import Iterable

from supermem.logging import get_logger
from supermem.storage.database import DatabaseManager

log = get_logger(__name__)


class SqliteGraphStore:
    """Thin entity-adjacency store backed by the authoritative SQLite database."""

    def __init__(self, db: DatabaseManager):
        self._db = db

    def init(self) -> None:
        """No-op lifecycle hook: DatabaseManager owns schema creation."""
        log.debug("sqlite_graph_init")

    @property
    def available(self) -> bool:
        return self._db.initialized

    async def add_edge(
        self,
        src: str,
        dst: str,
        anchor: str | None = None,
        edge_type: str = "wikilink",
    ) -> None:
        """Create or update a directed typed edge."""
        if not self.available:
            return
        await self._db.upsert_entity_edge(src, dst, anchor=anchor, edge_type=edge_type)

    async def remove_edges_from(self, src: str, edge_type: str | None = None) -> None:
        """Remove outgoing edges from an entity, optionally restricted by type."""
        if not self.available:
            return
        await self._db.remove_edges_from(src, edge_type=edge_type)

    async def remove_entity(self, name: str, edge_type: str | None = None) -> None:
        """Remove incoming/outgoing edges for an entity, optionally by type."""
        if not self.available:
            return
        await self._db.remove_entity_edges(name, edge_type=edge_type)

    async def incremental_update(
        self,
        entity_name: str,
        new_targets: list[str],
        edge_type: str = "wikilink",
    ) -> None:
        """Replace one type of outgoing edges after its source file changes."""
        if not self.available:
            return
        await self._db.replace_entity_edges(
            entity_name,
            [(target, target) for target in new_targets],
            edge_type=edge_type,
        )

    async def expand(
        self,
        entity_names: list[str],
        hops: int = 2,
        edge_types: Iterable[str] | str | None = None,
        *,
        edge_type: str | None = None,
    ) -> list[str]:
        """BFS-expand entity names through directed typed edges, excluding seeds."""
        if not self.available:
            return []
        return await self._db.expand_entity_names(
            entity_names,
            hops=hops,
            edge_types=edge_types,
            edge_type=edge_type,
        )

    async def get_neighbors(
        self,
        entity_name: str,
        edge_types: Iterable[str] | str | None = None,
        *,
        edge_type: str | None = None,
    ) -> list[str]:
        """Direct one-hop neighbors of an entity."""
        return await self.expand(
            [entity_name], hops=1, edge_types=edge_types, edge_type=edge_type
        )
