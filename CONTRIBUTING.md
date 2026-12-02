# Contributing to supermem

---

## Architecture Overview

supermem is a uv workspace monorepo. Three packages share a virtual environment:

```
supermem/
├── supermem/          ← Core library (supermem-core)
│   ├── core/        Contracts: BaseRetriever, RetrievalResult, BaseModelClient, VectorStore, GraphStore
│   ├── storage/     DatabaseManager (SQLite FTS5/entity graph), SqliteGraphStore, ChromaManager
│   ├── retrieval/   FTSRetriever, GraphRetriever, VectorRetriever, HybridRetriever
│   ├── capture/     ObservationCapture, SessionManager, MemoryCompressor
| `model/`       | OpenRouter, Ollama, Claude, LMStudio clients |
│   ├── indexer/     VaultIndexer (watchdog live re-indexing)
│   ├── privacy/     PrivacyFilter (<private> tag stripping)
│   ├── errors.py    Error hierarchy
│   ├── config.py    All env-var config (single source of truth)
│   └── logging.py   structlog JSON + correlation ID binding
├── agent/           Disabled raw-vault Agent compatibility shell + restricted local executor (not a hostile-code sandbox)
├── mcp_server/      FastMCP server, 4 MCP tools, lifespan hooks
├── worker/          Optional FastAPI HTTP dashboard on :37777
├── memory_connectors/  5 import connectors (ChatGPT, Notion, Nuclino, GitHub, Google Docs)
└── tests/
    ├── unit/        Fast, no network, mocked LLM clients
    └── integration/ Real temp vault → index → search
```

### Boundary-Aware Retrieval

```
HybridRetriever.search(query, tier_limit=3, min_results=3)
    │
    ├── FTSRetriever      tier=1  always available  wraps db.fts_search()
    ├── GraphRetriever    tier=2  SQLite entity edges  BFS from seed obs_ids → entity names → more obs_ids
    ├── VectorRetriever   tier=3  SUPERMEM_VECTOR=true  semantic search via the configured vector backend
    └── Tier 4 Agent navigation is unavailable pending a source-aware
        lifecycle broker; requests above tier 3 are capped everywhere.
```

**Short-circuit**: stops when `len(obs_ids) >= min_results`. The primary MCP
HTTP transport is authenticated and loopback-only; protected Worker HTTP also
fails closed. Primary MCP HTTP is deliberately stateless and does not issue MCP
session IDs; Worker observation listing returns active rows only. All supported
retrieval is capped at tier 3. `Agent.chat` fails closed and no supported memory
path invokes the restricted executor.

### Cross-Layer Contract

**Rule: no direct imports between storage/retrieval/capture — only through ABCs in `supermem/core/`.**

- `retrieval/` imports from `storage/` only via type hints (`TYPE_CHECKING`) or through constructor injection
- `capture/` does not import `retrieval/`; it writes directly to `storage/`
- `model/` is imported only by `capture/`; raw-vault Agent navigation must not
  bypass the lifecycle-aware retrieval boundary
- `mcp_server/` is the only layer that wires everything together

Violating this creates circular import chains that are hard to debug.

---

## Development Setup

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install all workspace packages + dev deps
uv sync --extra mcp  # installs the MCP adapter used by the test surface

# Run tests
uv run pytest tests/ -v
uv run pytest tests/ --cov=supermem --cov-fail-under=60

# Lint / format
uv run ruff check .
uv run black --check .
```

---

## Adding a New Connector

Connectors import external data (ChatGPT, Notion, etc.) into the vault as markdown, then index it.

1. **Create the connector directory**: `memory_connectors/myservice/`

2. **Implement `BaseMemoryConnector`**:

```python
# memory_connectors/myservice/connector.py
from ..base import BaseMemoryConnector

class MyServiceConnector(BaseMemoryConnector):
    @property
    def connector_name(self) -> str:
        return "MyService"

    @property
    def supported_formats(self) -> list:
        return [".zip", ".json"]  # accepted source file types

    def extract_data(self, source_path: str) -> dict:
        from pathlib import Path
        p = Path(source_path)
        if not p.exists():
            raise FileNotFoundError(
                f"Not found: {source_path}\nHint: Export from MyService → Settings → Export"
            )
        if p.suffix not in (".zip", ".json"):
            raise ValueError(
                f"Unrecognised format '{p.suffix}'.\n"
                "Supported: .zip (full export), .json (raw data).\n"
                "Hint: Download from MyService → Settings → Export data."
            )
        # ... parse and return data dict

    def organize_data(self, extracted_data: dict) -> dict:
        # ... group/structure data
        return organized

    def generate_memory_files(self, organized_data: dict) -> None:
        entities_dir = self.output_path / "entities" / "myservice"
        entities_dir.mkdir(parents=True, exist_ok=True)
        # ... write files ...

        # REQUIRED: index all generated files into supermem storage
        try:
            from supermem.indexer.vault import VaultIndexer
            md_paths = list(entities_dir.rglob("*.md"))
            if md_paths:
                VaultIndexer.index_paths(md_paths)
        except Exception as e:
            print(f"⚠️ Could not index files: {e}")
```

3. **Register in `memory_connectors/memory_connect.py`**:

```python
CONNECTORS = {
    ...
    "myservice": ("myservice.connector", "MyServiceConnector"),
}
```

4. **Add tests** in `tests/integration/test_connectors.py`.

### Connector Guidelines

- Always validate the source format early with a helpful error message that tells the user where to download the correct file
- Strip `<private>` content before writing to markdown (use `supermem.privacy.filter.PrivacyFilter.strip()`)
- Call `VaultIndexer.index_paths()` at the end of `generate_memory_files()` — this is what populates SQLite for FTS search
- For HTTP connectors: add retry with exponential backoff (use `tenacity`), respect `Retry-After` headers, add 1 req/s rate limiting for unauthenticated APIs
- For large imports: use `rich.progress.Progress` for progress bars

---

## Adding a New LLM Provider

1. Add a new class in `supermem/model/base.py` extending `BaseModelClient`:

```python
class MyProviderClient(BaseModelClient):
    def __init__(self) -> None:
        from supermem.config import MY_PROVIDER_API_KEY
        if not MY_PROVIDER_API_KEY:
            raise ProviderNotConfiguredError("MY_PROVIDER_API_KEY is not set.")
        self._api_key = MY_PROVIDER_API_KEY

    async def chat_completion(self, messages: list[dict], model: str = "", **kw) -> str:
        # ... call the API, return string
```

2. Register in `get_client_for_provider()` mapping dict.

3. Add `MY_PROVIDER_API_KEY` and any host/port vars to `supermem/config.py`.

4. Add a mocked test in `tests/unit/test_model_clients.py`.

---

## Test Instructions

```bash
# Unit tests — fast, no network, no LLM
uv run pytest tests/unit/ -v

# Integration tests — real SQLite + VaultIndexer, no network
uv run pytest tests/integration/ -v

# Full suite with coverage
uv run pytest tests/ --cov=supermem --cov-fail-under=60

# Run a single test file
uv run pytest tests/unit/test_database.py -v
```

**Test conventions:**
- Unit tests mock the LLM client with `unittest.mock.AsyncMock`
- Integration tests spin up a real `DatabaseManager` in `tmp_path` — no mocking storage
- Graph tests use real temporary SQLite databases — no optional graph package
- Anthropic/Claude tests are auto-skipped when `anthropic` is not installed (`pytest.importorskip`)
- Use `pytest_asyncio.fixture` for async fixtures, `pytest.mark.asyncio` for async tests

---

## CI Pipeline

`.github/workflows/ci.yml` runs on every pull request:

1. `ruff check .` — linting
2. `black --check .` — formatting
3. `mypy supermem/ agent/ mcp_server/` — type checking (continue-on-error)
4. `pytest --cov=supermem --cov-fail-under=60` — tests + coverage gate

On tag push (`v*`): builds and pushes Docker image to GHCR.

---

## Reporting Issues

Open an issue at [lamenting-hawthorn/supermem](https://github.com/lamenting-hawthorn/supermem/issues).

Please include:
- supermem version (`supermem --version`)
- `SUPERMEM_LLM_PROVIDER` value
- Full error traceback
- Whether you're using MCP stdio or HTTP transport
