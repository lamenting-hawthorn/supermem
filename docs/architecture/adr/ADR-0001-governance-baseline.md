# ADR-0001: Governance baseline and ideal dependency direction

Date: 2026-11-28
Status: accepted

## Context

The repository contains two checkouts of the same Git repository. The active product
knowledge is on `fix/longmemeval-harness`; it contains benchmark and retrieval fixes
not all present in local `main`. Architecture governance must therefore run in an
isolated worktree rather than either user checkout.

The product has already made an important boundary decision: supported memory retrieval
is lifecycle-aware tiers 1-3 only, while raw-vault Tier 4 Agent navigation is disabled.
The architecture should make that boundary easier to maintain, not blur it.

## Decision

Use `chore/architecture-governance` in `/Users/raghav/Supermem/supermem-architecture`
as the governance worktree, initially based on `fix/longmemeval-harness` (`bec25c0`).

Adopt this dependency direction as the target architecture:

`transports/connectors/benchmarks -> application services -> retrieval/indexer/capture -> storage/model/privacy -> core contracts/config`

Core contracts must not import implementations. Implementations may depend on contracts.
Transports must use application/storage public interfaces rather than private internals.
Derived stores (FTS, graph, vectors) must not become alternative lifecycle authorities.

## Consequences

- Exact module cycles are treated as defects even when lazy imports make them runtime-safe.
- Disabled legacy compatibility surfaces may remain only when they are explicit, fail closed,
  and do not leak back into supported retrieval paths.
- Each refactoring round must migrate callers and remove superseded implementations where safe.
- Decisions that affect public product shape are recorded in `TASK_POOL.md` rather than made silently.
