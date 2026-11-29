"""Unit tests for supermem CLI (__main__.py) — argument parsing and command dispatch."""

from __future__ import annotations

import sqlite3
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest

# ── Helpers ───────────────────────────────────────────────────────────────────


def _parse(args: list[str]):
    """Parse CLI args without executing any command."""
    from supermem.__main__ import main

    # Capture the parsed namespace by patching dispatch
    captured = {}

    def fake_dispatch(ns):
        captured["ns"] = ns

    with (
        patch("supermem.__main__.cmd_serve", fake_dispatch),
        patch("supermem.__main__.cmd_chat", fake_dispatch),
        patch("supermem.__main__.cmd_backup", fake_dispatch),
        patch("supermem.__main__.cmd_restore", fake_dispatch),
        patch("supermem.__main__.cmd_connect", fake_dispatch),
        patch("sys.argv", ["supermem"] + args),
    ):
        main()

    return captured.get("ns")


# ── Argument parsing ──────────────────────────────────────────────────────────


def test_serve_no_worker():
    ns = _parse(["serve"])
    assert ns.command == "serve"
    assert ns.worker is False


def test_serve_with_worker():
    ns = _parse(["serve", "--worker"])
    assert ns.worker is True


def test_backup_default_output():
    ns = _parse(["backup"])
    assert ns.command == "backup"
    assert ns.output is None


def test_backup_custom_output():
    ns = _parse(["backup", "--output", "/tmp/my.tar.gz"])
    assert ns.output == "/tmp/my.tar.gz"


def test_restore_archive_arg():
    ns = _parse(["restore", "/tmp/backup.tar.gz"])
    assert ns.archive == "/tmp/backup.tar.gz"


def test_connect_chatgpt():
    ns = _parse(["connect", "chatgpt", "/tmp/export.zip"])
    assert ns.connector == "chatgpt"
    assert ns.source == "/tmp/export.zip"
    assert ns.token is None
    assert ns.max_items is None


def test_connect_github_with_token():
    ns = _parse(["connect", "github", "owner/repo", "--token", "ghp_abc123"])
    assert ns.connector == "github"
    assert ns.token == "ghp_abc123"


def test_connect_max_items():
    ns = _parse(["connect", "chatgpt", "/tmp/x.zip", "--max-items", "50"])
    assert ns.max_items == 50


def test_no_subcommand_exits():
    with patch("sys.argv", ["supermem"]):
        with pytest.raises(SystemExit):
            from supermem.__main__ import main

            main()


# ── cmd_backup ────────────────────────────────────────────────────────────────


def _sqlite_db_with_wal_resident_row(path: Path, token: str) -> sqlite3.Connection:
    """Create a WAL database whose latest committed row is not checkpointed."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE payload(value TEXT NOT NULL)")
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("INSERT INTO payload(value) VALUES (?)", (token,))
    conn.commit()
    return conn


def test_cmd_backup_creates_archive(tmp_path: Path):
    import argparse
    import supermem.config as cfg
    from supermem.__main__ import cmd_backup

    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("# Test note")
    db_file = tmp_path / "supermem.db"
    token = "wal-only-backup-token"
    source_conn = _sqlite_db_with_wal_resident_row(db_file, token)
    output = tmp_path / "backup.tar.gz"

    try:
        assert (tmp_path / "supermem.db-wal").stat().st_size > 0
        # The regression setup really is WAL-resident: copying only the base
        # file, as the old implementation did, cannot see this committed row.
        assert token.encode() not in db_file.read_bytes()

        ns = argparse.Namespace(output=str(output))
        with (
            patch.object(cfg, "SUPERMEM_VAULT_PATH", vault),
            patch.object(cfg, "SUPERMEM_DB_PATH", db_file),
        ):
            cmd_backup(ns)
    finally:
        source_conn.close()

    assert output.exists()
    with tarfile.open(output, "r:gz") as tar:
        names = tar.getnames()
        assert "vault/note.md" in names
        assert "supermem.db" in names
        snapshot = tmp_path / "snapshot.db"
        extracted = tar.extractfile("supermem.db")
        assert extracted is not None
        snapshot.write_bytes(extracted.read())
    restored = sqlite3.connect(snapshot)
    try:
        assert restored.execute("SELECT value FROM payload").fetchall() == [(token,)]
    finally:
        restored.close()


# ── cmd_restore ───────────────────────────────────────────────────────────────


def test_cmd_restore_missing_archive_exits(tmp_path: Path):
    import argparse
    from supermem.__main__ import cmd_restore

    ns = argparse.Namespace(archive=str(tmp_path / "nonexistent.tar.gz"))
    with pytest.raises(SystemExit):
        cmd_restore(ns)


def test_cmd_restore_extracts_files(tmp_path: Path):
    import argparse
    from supermem.__main__ import cmd_restore

    # Create a backup archive
    archive = tmp_path / "backup.tar.gz"
    vault_restore = tmp_path / "vault_restored"
    db_restore = tmp_path / "restored.db"

    with tarfile.open(archive, "w:gz") as tar:
        note = tmp_path / "note.md"
        note.write_text("# Restored note")
        tar.add(str(note), arcname="vault/note.md")
        db_src = tmp_path / "src.db"
        db_src.write_bytes(b"fake db")
        tar.add(str(db_src), arcname="supermem.db")

    # A single-file SQLite snapshot must not be paired with stale sidecars
    # left over from the live database being replaced.
    db_restore.write_bytes(b"old live db")
    for suffix in ("-wal", "-shm", "-journal"):
        Path(f"{db_restore}{suffix}").write_bytes(b"stale")

    ns = argparse.Namespace(archive=str(archive))
    with (
        patch("supermem.config.SUPERMEM_VAULT_PATH", vault_restore),
        patch("supermem.config.SUPERMEM_DB_PATH", db_restore),
    ):
        cmd_restore(ns)

    assert (vault_restore / "note.md").exists()
    assert db_restore.exists()
    for suffix in ("-wal", "-shm", "-journal"):
        assert not Path(f"{db_restore}{suffix}").exists()


# ── _worker_port ──────────────────────────────────────────────────────────────


def test_worker_port_default():
    from supermem.__main__ import _worker_port

    port = _worker_port()
    assert isinstance(port, int)
    assert port > 0


# ── Unknown connector ─────────────────────────────────────────────────────────


def test_live_connector_modules_are_importable():
    import importlib

    github = importlib.import_module("memory_connectors.github_live.connector")
    google_docs = importlib.import_module(
        "memory_connectors.google_docs_live.connector"
    )

    assert hasattr(github, "GitHubLiveConnector")
    assert hasattr(google_docs, "GoogleDocsLiveConnector")


def test_cmd_connect_uses_connector_workflow():
    import argparse
    from unittest.mock import patch

    from supermem.__main__ import cmd_connect

    ns = argparse.Namespace(
        connector="github",
        source="owner/repo",
        max_items=7,
        token="ghp_test",
    )

    with patch(
        "memory_connectors.github_live.connector.GitHubLiveConnector.connect"
    ) as connect:
        cmd_connect(ns)

    connect.assert_called_once_with(source_path="owner/repo", max_items=7)


def test_connect_unknown_connector_exits():
    import argparse
    from supermem.__main__ import cmd_connect

    ns = argparse.Namespace(
        connector="nonexistent_xyz",
        source="source",
        max_items=None,
        token=None,
    )
    with pytest.raises(SystemExit):
        cmd_connect(ns)


def test_cmd_restore_rejects_path_traversal(tmp_path: Path):
    import argparse
    from supermem.__main__ import cmd_restore

    archive = tmp_path / "evil.tar.gz"
    outside = tmp_path / "evil.md"
    payload = tmp_path / "payload.md"
    payload.write_text("owned")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(str(payload), arcname="vault/../evil.md")

    ns = argparse.Namespace(archive=str(archive))
    with patch("supermem.config.SUPERMEM_VAULT_PATH", tmp_path / "vault"):
        with pytest.raises(SystemExit):
            cmd_restore(ns)

    assert not outside.exists()


def test_connect_list_parse():
    ns = _parse(["connect", "--list"])
    assert ns.command == "connect"
    assert ns.list is True
    assert ns.connector is None
    assert ns.source is None


def test_connect_output_parse():
    ns = _parse(["connect", "chatgpt", "/tmp/x.zip", "--output", "/tmp/vault"])
    assert ns.output == "/tmp/vault"


def test_cmd_connect_list_outputs_shared_registry(capsys):
    import argparse
    from supermem.__main__ import cmd_connect
    from memory_connectors.registry import available_connectors

    cmd_connect(
        argparse.Namespace(
            connector=None,
            source=None,
            max_items=None,
            token=None,
            output=None,
            list=True,
        )
    )

    out = capsys.readouterr().out
    for name in available_connectors():
        assert name in out


def test_cmd_connect_honors_output(tmp_path: Path):
    import argparse
    from supermem.__main__ import cmd_connect

    instances = []

    class FakeConnector:
        def __init__(self, output_path: str, **kwargs):
            self.output_path = output_path
            self.kwargs = kwargs
            instances.append(self)

        def connect(self, source_path: str, max_items=None):
            self.source_path = source_path
            self.max_items = max_items

    ns = argparse.Namespace(
        connector="github",
        source="owner/repo",
        max_items=3,
        token=None,
        output=str(tmp_path / "vault"),
        list=False,
    )
    with patch(
        "memory_connectors.registry.load_connector_class", return_value=FakeConnector
    ):
        cmd_connect(ns)

    assert instances[0].output_path == str(tmp_path / "vault")
    assert instances[0].source_path == "owner/repo"
    assert instances[0].max_items == 3


def test_connector_registry_is_shared_with_legacy_cli():
    from memory_connectors.registry import CONNECTOR_SPECS
    import memory_connectors.memory_connect as legacy_cli

    assert set(legacy_cli.CONNECTORS) == set(CONNECTOR_SPECS)
    for name, connector_class in legacy_cli.CONNECTORS.items():
        assert (
            connector_class.__module__ + "." + connector_class.__name__
            == CONNECTOR_SPECS[name]
        )
