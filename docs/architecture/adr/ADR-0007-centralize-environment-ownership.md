# ADR-0007: Centralize application environment ownership in supermem.config

Date: 2026-11-28
Status: accepted

## Context

`supermem/config.py` declares itself the authoritative owner of environment
configuration — "Other modules import from this file; they do NOT call
os.getenv() directly" — but seven production sites bypassed it:

- `supermem/hooks/learn.py` and `inject.py` re-parsed `SUPERMEM_DB_PATH`,
  duplicating the exact default already owned by config.
- `supermem/logging.py` parsed `SUPERMEM_LOG_LEVEL`/`SUPERMEM_LOG_FORMAT`.
- `supermem/retrieval/rerank.py` parsed `SUPERMEM_RERANKER`/
  `SUPERMEM_RERANK_MODEL`.
- `supermem/storage/embedding.py` re-implemented the embedding credential
  chain inline at client construction, while config's own
  `SUPERMEM_EMBEDDING_API_KEY` constant documented — but did not implement —
  the same fallback.
- `mcp_server/server.py` parsed `MCP_TRANSPORT`/`MCP_HOST`/`MCP_PATH`/
  `MCP_PORT` in two places.

Every bypass is a second source of truth for parsing, defaults, and
precedence, and none of them were machine-detectable.

## Decision

Config now owns every application environment read in the supermem package
and the MCP server, using the two established patterns from rounds 1–2:

- Import-time constants for import-time consumers, preserving exact timing:
  `SUPERMEM_LOG_LEVEL`, `SUPERMEM_LOG_FORMAT`, `SUPERMEM_RERANKER`,
  `SUPERMEM_RERANK_MODEL`. `rerank.py` keeps its own mutable module
  attributes initialised from config because tests and benchmark harnesses
  feature-flag the reranker by patching those attributes.
- Live helper functions for runtime resolution:
  `embedding_api_key_from_env()` implements the documented credential chain
  (`SUPERMEM_EMBEDDING_API_KEY` → `OPENAI_API_KEY` → `"local-not-required"`)
  and is called at client construction, exactly where the inline chain ran;
  `mcp_transport/host/path/port_from_env()` resolve when `main()` runs.

Hooks import `SUPERMEM_DB_PATH` directly — the duplicated parse is deleted.

An architecture test scans `agent/`, `mcp_server/`, `memory_connectors/`,
`supermem/`, `worker/`, and `chat_cli.py` for direct `os.getenv`/`os.environ`
access outside an explicit documented allowlist:

- `supermem/config.py` — the owner;
- `agent/settings.py` — the legacy agent boundary's own canonical settings
  module (its future is pending decision D2);
- `agent/engine.py` — process plumbing (`PATH`/`PYTHONPATH` passthrough,
  `SANDBOX_PARAMS` IPC), not application configuration;
- `mcp_server/scripts/setup_scripts_and_json.py` — build-tooling detection;
- `memory_connectors/chatgpt_history/embedding_connector.py` — plugin-local
  constructor default pending a connector configuration design.

The import-time `SUPERMEM_EMBEDDING_API_KEY` constant remains as the raw
snapshot input to the chain; the live helper is the canonical resolution.

## Consequences

- Adding or changing a configuration knob now has exactly one implementation
  site, and the scan prevents regression.
- No behavioural change: timing (import-time vs live) is preserved site by
  site, verified by the existing suite plus a new fallback-chain test.
- `benchmarks/` is deliberately outside the scan: harnesses legitimately
  manipulate the environment to isolate the system under test.
