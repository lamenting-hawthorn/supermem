# ADR-0010: Single-source packaging and version truth

Date: 2026-11-28
Status: accepted

## Context

Version truth conflicted across the repository:

- root `pyproject.toml` (the only packaging file uv actually uses — `uv.lock`
  contains exactly one project package) declared `supermem` at `0.4.0`;
- `supermem/__init__.py` independently claimed `0.3.1`;
- the Worker FastAPI app independently claimed `2.0.0` and a legacy
  "Recall Worker" title;
- `CLAUDE.md` documented a "uv workspace monorepo with four packages" that
  does not exist — vestigial nested `pyproject.toml` files in `supermem/`,
  `agent/`, and `mcp_server/` implied per-package versioning, one even
  declaring `agent = { workspace = true }` against a workspace that was never
  configured. Their setuptools `py-modules` lists were stale, nothing in the
  repository, CI, Makefile, or lock file referenced them, and `uv sync`
  ignores them entirely.

Every one of these was a second source of truth that had already drifted.

## Decision

- `supermem/__init__.py` derives `__version__` from the installed package
  metadata via `importlib.metadata.version("supermem")`, which is built from
  the root `pyproject.toml` — the single truth. Uninstalled raw-source
  execution yields the deliberately implausible sentinel `"0.0+uninstalled"`
  rather than a second hardcoded version.
- The Worker FastAPI app uses the package version. No independent API
  contract versioning policy exists; if one is ever introduced it should be
  a deliberate decision, not a fossil. The stale "Recall" title is corrected
  to supermem.
- The three vestigial nested `pyproject.toml` files are deleted. Residual
  risk: an undocumented downstream workflow installing a subpackage
  independently (e.g. `pip install -e ./agent`) would break — but that
  workflow was already broken in practice, since `mcp_server`'s file depends
  on a workspace that does not exist. Recorded alongside decisions D6/D7.
- `CLAUDE.md` is corrected to describe the real single-package layout so
  future agents are not misled.
- Architecture tests pin all three: `__version__` equals the pyproject
  version, nested pyprojects cannot reappear, and the Worker app version
  tracks the package version.

## Consequences

- Releasing means editing exactly one version field.
- The packaging layout documented for agents matches reality.
- The legacy disabled HTTP wrappers (`http_server.py` etc.) intentionally
  keep their `1.0.0` versions — they are compatibility surfaces for the
  retired legacy transport, correctly versioned as what they are.
