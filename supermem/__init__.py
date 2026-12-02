"""supermem — persistent AI memory with four-tier hybrid retrieval."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from typing import TYPE_CHECKING

try:
    # Single source of truth: root pyproject.toml, read through the installed
    # package metadata. The sentinel marks uninstalled raw-source execution;
    # it is intentionally not a plausible release version.
    __version__ = _package_version("supermem")
except PackageNotFoundError:
    __version__ = "0.0+uninstalled"

if TYPE_CHECKING:
    from supermem.memory import Memory
    from supermem.sync_memory import SyncMemory

__all__ = ["Memory", "SyncMemory"]


def __getattr__(name: str):
    # Lazy facade export: importing supermem (or any submodule) must not
    # eagerly pull the whole storage/retrieval stack — import-time env flags
    # would freeze before callers can configure them.
    if name == "Memory":
        from supermem.memory import Memory

        return Memory
    if name == "SyncMemory":
        from supermem.sync_memory import SyncMemory

        return SyncMemory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
