# ADR-0011: Enforce an acyclic, inward-layered core

Date: 2026-11-28
Status: accepted

## Context

Rounds 1–2 removed the two concrete module cycles (model contract ↔ provider
implementations; vector backends ↔ selection factory), but nothing prevented
new cycles or outward layer dependencies from being reintroduced. The
acceptance criterion "no unapproved circular dependencies between core
modules" requires machine enforcement, not vigilance.

A probe of the current tree confirmed zero module-level import cycles inside
`supermem/` and zero module-level outward imports into `agent`, `mcp_server`,
`worker`, `benchmarks`, `memory_connectors`, or `chat_cli` — so both rules
are enforceable today without any migration.

The only outward imports in the package are the deliberate function-level
lazy imports in `supermem/retrieval/agent.py` — the disabled tier-4 sentinel,
whose laziness is the mechanism that keeps the legacy agent boundary out of
the import graph (its future is pending decision D2). The scan therefore
covers module-level imports only; function-level lazy imports are a
legitimate cycle/layering management technique, not import-time coupling.

## Decision

Two permanent architecture tests:

- `test_supermem_has_no_module_level_import_cycles` — builds the in-package
  import graph from AST module-level imports (resolving relative imports)
  and rejects any strongly connected component (Tarjan). Detector validated
  against synthetic cyclic/acyclic graphs.
- `test_supermem_does_not_depend_outward_at_module_level` — rejects
  module-level imports of the transports, legacy agent boundary, benchmark
  harness, connector plugins, or CLI from inside the core package.

## Consequences

- The dependency direction established in rounds 1–8 is now machine-enforced:
  core contracts never import implementations, the core package never
  imports its consumers, and cycles cannot silently return.
- Deliberate lazy boundaries (the tier-4 sentinel) remain possible through
  function-level imports, which the scan intentionally does not forbid —
  they carry no import-time coupling.
