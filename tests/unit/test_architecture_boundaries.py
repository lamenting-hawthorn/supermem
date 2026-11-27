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
