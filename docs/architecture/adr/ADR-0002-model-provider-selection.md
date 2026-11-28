# ADR-0002: Keep model provider selection out of the core contract

Date: 2026-11-28
Status: accepted

## Context

`supermem.core.model_client` defined the provider-neutral `BaseModelClient`
contract but also contained a factory that imported concrete providers from
`supermem.model.base`. Those concrete providers necessarily import the core
contract, producing an exact module dependency cycle and making the core layer
aware of implementation details.

## Decision

Keep `supermem.core.model_client` limited to the abstract contract. Put
environment-selected provider construction in `supermem.model.base` as
`create_model_client_from_env()`, and call that implementation-layer factory
from the MCP composition root. Add `llm_provider_from_env()` to
`supermem.config` so live provider selection has one configuration owner.

Add an AST regression test that rejects imports of `supermem.model.*` from the
core model contract.

## Consequences

- The core-to-implementation import cycle is removed.
- Existing provider classes and their network behavior are unchanged.
- `BaseModelClient.from_env()` is removed because it was an internal factory
  with one in-repository caller; compatibility is not preserved at the cost of
  reintroducing the cycle.
- Runtime provider selection still reads the current environment when the
  composition root constructs the client, rather than freezing it at import time.
