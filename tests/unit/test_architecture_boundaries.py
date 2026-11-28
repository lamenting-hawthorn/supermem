"""Machine-enforceable dependency-direction checks for core architecture."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_relative_module(path: Path, level: int, module: str | None) -> str:
    module_parts = list(path.relative_to(REPO_ROOT).with_suffix("").parts)
    package_parts = module_parts[:-1]
    keep = len(package_parts) - (level - 1)
    base_parts = package_parts[:keep]
    if module:
        base_parts.extend(module.split("."))
    return ".".join(base_parts)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_module = _resolve_relative_module(path, node.level, node.module)
            else:
                base_module = node.module or ""
            if base_module:
                modules.add(base_module)
                for alias in node.names:
                    modules.add(f"{base_module}.{alias.name}")
    return modules


def test_core_model_contract_does_not_import_provider_implementations() -> None:
    core_contract = REPO_ROOT / "supermem/core/model_client.py"

    assert not any(
        module == "supermem.model" or module.startswith("supermem.model.")
        for module in _imported_modules(core_contract)
    )


def test_vector_backends_do_not_import_their_selection_factory() -> None:
    backend_modules = [
        REPO_ROOT / "supermem/storage/vector.py",
        REPO_ROOT / "supermem/storage/vector_sqlite.py",
    ]

    for backend_module in backend_modules:
        assert not any(
            module == "supermem.storage.vector_factory"
            or module.startswith("supermem.storage.vector_factory.")
            for module in _imported_modules(backend_module)
        ), backend_module


def test_embedding_ownership_does_not_depend_on_backends_or_factory() -> None:
    embedding_module = REPO_ROOT / "supermem/storage/embedding.py"
    forbidden = {
        "supermem.storage.vector",
        "supermem.storage.vector_sqlite",
        "supermem.storage.vector_factory",
    }

    assert not any(
        module in forbidden or any(module.startswith(f"{name}.") for name in forbidden)
        for module in _imported_modules(embedding_module)
    )


def _external_private_connection_accesses(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(), filename=str(path))
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "_conn":
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                continue
            lines.append(node.lineno)
    return lines


def test_database_connection_is_not_accessed_outside_storage_owner() -> None:
    production_roots = [
        "agent",
        "benchmarks",
        "mcp_server",
        "memory_connectors",
        "supermem",
        "worker",
    ]
    offenders: list[str] = []
    production_files = [
        path for root in production_roots for path in (REPO_ROOT / root).rglob("*.py")
    ]
    production_files.extend(
        path for name in ("chat_cli.py",) if (path := REPO_ROOT / name).exists()
    )
    for path in production_files:
        for line in _external_private_connection_accesses(path):
            offenders.append(f"{path.relative_to(REPO_ROOT)}:{line}")

    assert offenders == []


def test_core_vector_contract_does_not_import_storage_implementations() -> None:
    core_contract = REPO_ROOT / "supermem/core/vector_store.py"
    assert core_contract.exists()

    assert not any(
        module == "supermem.storage" or module.startswith("supermem.storage.")
        for module in _imported_modules(core_contract)
    )


def _external_private_method_accesses(path: Path, method: str) -> list[int]:
    tree = ast.parse(path.read_text(), filename=str(path))
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == method:
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                continue
            lines.append(node.lineno)
    return lines


def test_database_ensure_init_is_not_accessed_outside_storage_owner() -> None:
    production_roots = [
        "agent",
        "benchmarks",
        "mcp_server",
        "memory_connectors",
        "supermem",
        "worker",
    ]
    offenders: list[str] = []
    production_files = [
        path for root in production_roots for path in (REPO_ROOT / root).rglob("*.py")
    ]
    for path in production_files:
        if path == REPO_ROOT / "supermem/storage/database.py":
            continue
        for line in _external_private_method_accesses(path, "_ensure_init"):
            offenders.append(f"{path.relative_to(REPO_ROOT)}:{line}")

    assert offenders == []


def _direct_environment_accesses(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(), filename=str(path))
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "getenv"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "os"
            ):
                lines.append(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr == "environ":
            if isinstance(node.value, ast.Name) and node.value.id == "os":
                lines.append(node.lineno)
    return lines


def test_environment_access_is_centralized_in_config() -> None:
    """Application configuration is owned by supermem/config.py.

    Documented exceptions: build-tooling env detection, the legacy agent
    boundary including its process plumbing, and the connector
    plugin-local default pending connector config design.
    """
    allowed = {
        "supermem/config.py",
        "mcp_server/scripts/setup_scripts_and_json.py",
        "agent/settings.py",
        "agent/engine.py",
        "memory_connectors/chatgpt_history/embedding_connector.py",
    }
    offenders: list[str] = []
    roots = ["agent", "mcp_server", "memory_connectors", "supermem", "worker"]
    production_files = [
        path for root in roots for path in (REPO_ROOT / root).rglob("*.py")
    ]
    production_files.extend(
        path for name in ("chat_cli.py",) if (path := REPO_ROOT / name).exists()
    )
    for path in production_files:
        relative = str(path.relative_to(REPO_ROOT))
        if relative in allowed:
            continue
        for line in _direct_environment_accesses(path):
            offenders.append(f"{relative}:{line}")

    assert offenders == []


def test_single_canonical_connector_contract() -> None:
    """All connectors implement memory_connectors' BaseMemoryConnector.

    supermem/core/connector.py was a speculative parallel contract with zero
    implementations; it must not be reintroduced — one canonical connector
    abstraction owns the semantics.
    """
    assert not (REPO_ROOT / "supermem/core/connector.py").exists()

    from memory_connectors.base import BaseMemoryConnector

    connector_dir = REPO_ROOT / "memory_connectors"
    subclass_count = 0
    for path in sorted(connector_dir.glob("*/connector.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = [b.id for b in node.bases if isinstance(b, ast.Name)] + [
                    b.attr for b in node.bases if isinstance(b, ast.Attribute)
                ]
                if "BaseMemoryConnector" in bases:
                    subclass_count += 1
                elif node.name.endswith("Connector"):
                    raise AssertionError(
                        f"{path.relative_to(REPO_ROOT)}: {node.name} does not "
                        "subclass BaseMemoryConnector"
                    )
    assert subclass_count >= 5


def test_core_has_no_parallel_storage_abstraction() -> None:
    """DatabaseManager is the canonical storage implementation.

    BaseStorage was a false abstraction: one implementer, no polymorphic
    consumer, shallow forwarding methods. It must not be reintroduced.
    """
    assert not (REPO_ROOT / "supermem/core/storage.py").exists()

    import supermem.core as core

    assert "BaseConnector" not in core.__all__
    assert "BaseStorage" not in core.__all__


def test_servers_use_canonical_memory_composition() -> None:
    """MCP server and Worker must not re-implement store wiring.

    open_memory_stores owns construction order, degradation policy, and the
    HybridRetriever wiring; composition roots destructure the result.
    """
    for relative in ("mcp_server/server.py", "worker/app.py"):
        source = (REPO_ROOT / relative).read_text()
        assert "open_memory_stores" in source, relative
        tree = ast.parse(source, filename=relative)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = (
                    func.id
                    if isinstance(func, ast.Name)
                    else func.attr if isinstance(func, ast.Attribute) else ""
                )
                assert name not in {
                    "DatabaseManager",
                    "create_vector_manager",
                    "HybridRetriever",
                }, f"{relative}:{node.lineno} constructs {name} directly"


def test_package_version_is_single_sourced() -> None:
    """pyproject.toml is the only version truth; __version__ derives from it."""
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    package_version = pyproject["project"]["version"]

    import supermem

    assert supermem.__version__ == package_version
    assert supermem.__version__ != "0.0+uninstalled"


def test_no_vestigial_nested_package_metadata() -> None:
    """One package is built from the root pyproject; nested pyproject files
    describe a uv workspace that never existed and must not return."""
    for nested in ("supermem", "agent", "mcp_server", "memory_connectors"):
        assert not (REPO_ROOT / nested / "pyproject.toml").exists(), nested


def test_worker_api_version_tracks_package_version() -> None:
    import worker.app as worker_app
    import supermem

    assert worker_app.app.version == supermem.__version__


# ── Import-cycle and layering enforcement ────────────────────────────────────


def _supermem_modules() -> dict[str, Path]:
    root = REPO_ROOT / "supermem"
    modules: dict[str, Path] = {}
    for path in root.rglob("*.py"):
        rel = path.relative_to(REPO_ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts.pop()
        modules[".".join(parts)] = path
    return modules


def _module_level_imports(path: Path, module: str) -> set[str]:
    """Module-level imports only — function-level lazy imports are a
    deliberate boundary/cycle management, not import-time coupling."""
    tree = ast.parse(path.read_text(), filename=str(path))
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                pkg = module.split(".")[:-1]
                keep = len(pkg) - (node.level - 1)
                base = ".".join(pkg[:keep])
                out.add(f"{base}.{node.module}" if node.module else base)
            elif node.module:
                out.add(node.module)
    return out


def test_supermem_has_no_module_level_import_cycles() -> None:
    modules = _supermem_modules()
    graph: dict[str, set[str]] = {}
    for name, path in modules.items():
        deps: set[str] = set()
        for imp in _module_level_imports(path, name):
            for candidate in (imp, imp.rsplit(".", 1)[0] if "." in imp else imp):
                if candidate in modules and candidate != name:
                    deps.add(candidate)
                    break
        graph[name] = deps

    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: dict[str, bool] = {}
    stack: list[str] = []
    counter = [0]
    cycles: list[list[str]] = []

    def strongconnect(v: str) -> None:
        index[v] = lowlink[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on_stack[v] = True
        for w in graph.get(v, ()):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif on_stack.get(w):
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:
                cycles.append(sorted(scc))

    for v in list(graph):
        if v not in index:
            strongconnect(v)

    assert cycles == []


def test_supermem_does_not_depend_outward_at_module_level() -> None:
    """supermem/ is the core layer: it must not import the transports,
    the legacy agent boundary, the benchmark harness, or the connector
    plugins at module level."""
    forbidden = (
        "agent",
        "mcp_server",
        "worker",
        "benchmarks",
        "memory_connectors",
        "chat_cli",
    )
    offenders: list[str] = []
    for name, path in _supermem_modules().items():
        for imp in _module_level_imports(path, name):
            if any(imp == fb or imp.startswith(f"{fb}.") for fb in forbidden):
                offenders.append(f"{name} imports {imp}")
    assert offenders == []


def test_unsupported_hooks_package_is_deleted() -> None:
    """Unsupported hooks bypassed lifecycle-aware storage and were deleted in D1."""
    assert not (REPO_ROOT / "supermem/hooks").exists()


def test_supermem_has_zero_agent_imports_anywhere() -> None:
    """D2: the core package must have no static or lazy agent dependency.

    The shipped wheel likewise excludes the legacy compatibility shell; agent/
    remains in the source tree only so its retained security/executor tests can
    exercise it.
    """
    offenders: list[str] = []
    for path in (REPO_ROOT / "supermem").rglob("*.py"):
        for module in _imported_modules(path):
            if module == "agent" or module.startswith("agent."):
                offenders.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert offenders == []

    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    packages = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert "agent" not in packages
