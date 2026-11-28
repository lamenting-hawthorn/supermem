"""Single swap-point seam for a future LadybugDB backend."""

from __future__ import annotations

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

    async def add_edge(self, src: str, dst: str, anchor: str | None = None) -> None:
        """Create or update a directed edge."""
        if not self.available:
            return
        await self._db.upsert_entity_edge(src, dst, anchor=anchor)

    async def remove_edges_from(self, src: str) -> None:
        """Remove all outgoing edges from an entity."""
        if not self.available:
            return
        await self._db.remove_edges_from(src)

    async def remove_entity(self, name: str) -> None:
        """Remove all incoming and outgoing edges for an entity."""
        if not self.available:
            return
        await self._db.remove_entity_edges(name)

    async def incremental_update(
        self, entity_name: str, new_targets: list[str]
    ) -> None:
        """Replace outgoing edges for an entity after its source file changes."""
        if not self.available:
            return
        await self._db.replace_entity_edges(
            entity_name, [(target, target) for target in new_targets]
        )

    async def expand(self, entity_names: list[str], hops: int = 2) -> list[str]:
        """BFS-expand entity names through directed edges, excluding seeds."""
        if not self.available:
            return []
        return await self._db.expand_entity_names(entity_names, hops=hops)

    async def get_neighbors(self, entity_name: str) -> list[str]:
        """Direct one-hop neighbors of an entity."""
        return await self.expand([entity_name], hops=1)
