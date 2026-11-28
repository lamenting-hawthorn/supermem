"""supermem — persistent AI memory with four-tier hybrid retrieval."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version

try:
    # Single source of truth: root pyproject.toml, read through the installed
    # package metadata. The sentinel marks uninstalled raw-source execution;
    # it is intentionally not a plausible release version.
    __version__ = _package_version("supermem")
except PackageNotFoundError:
    __version__ = "0.0+uninstalled"
