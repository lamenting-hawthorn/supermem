# ADR-0012: Close phase-1 deletions and deprecations

Date: 2026-11-28
Status: accepted

## Context

Phase 1 governance identified several unsupported or parallel product surfaces
that could not be cleaned up unilaterally because they were product-visible:

- `supermem/hooks/` bypassed lifecycle-aware storage and had no supported setup
  path, documentation, or tests (D1/A6).
- Tier-4 raw-vault Agent navigation was already disabled, but the inert
  `AgentRetriever` sentinel still coupled the core package to the legacy
  `agent/` boundary, and `agent/` was bundled into the wheel despite being only
  a compatibility/test fixture (D2).
- Three legacy MCP transport wrappers remained as 410-Gone stubs after the
  canonical authenticated loopback HTTP profile replaced them.
- `memory_connect` and `supermem connect` were parallel connector entry points
  with duplicated connector maps (D3/B3).
- Chroma remained an explicitly documented optional vector backend even though
  sqlite-vec is the canonical default (D5).

The product/architecture decisions are now approved: delete the unsupported
surfaces, keep compatibility only where a migration path is intentional, and
canonicalize connector access on `supermem connect`.

## Decision

- Delete `supermem/hooks/` permanently and pin its absence with an architecture
  test.
- Delete `supermem/retrieval/agent.py` and its tests, remove the tier-4
  persistence knob, and exclude `agent/` from the wheel. `agent/` stays in the
  source tree only because retained executor/security tests exercise it.
- Delete `mcp_server/http_server.py`, `mcp_server/mcp_http_server.py`, and
  `mcp_server/mcp_sse_server.py`; replace behavioral stub tests with deletion
  anti-regression tests.
- Emit `DeprecationWarning` plus structured deprecation logs whenever the
  Chroma backend is selected or constructed. The optional dependency metadata
  now marks it migration/compatibility-only.
- Add `memory_connectors.registry` as the single connector registry. The
  canonical `supermem connect` CLI lazily loads connectors through it, supports
  `--list` and `--output`, and preserves the existing connector/source,
  `--max-items`, and `--token` behavior. `memory_connect` remains as a
  deprecated compatibility CLI using the same registry, while Make targets
  delegate to `supermem connect`.

## Consequences

- Unsupported lifecycle-bypassing hooks cannot silently return.
- The core package has zero imports of `agent` at any AST level, and the
  shipped runtime no longer carries the disabled Agent compatibility shell.
- Retired MCP transports fail by absence (`ModuleNotFoundError`) rather than
  maintaining parse-free refusal machinery.
- Chroma remains importable during the migration window but is visibly and
  observably deprecated at both selection and construction.
- Connector implementations have one registry of truth. Optional connector
  dependencies are loaded only when that connector is selected by the canonical
  CLI.
