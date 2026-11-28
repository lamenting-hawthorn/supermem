"""Regression tests for Worker backup snapshots."""

from __future__ import annotations

import io
import sqlite3
import tarfile
from pathlib import Path

import pytest

import worker.app as worker_app


def _sqlite_db_with_wal_resident_row(path: Path, token: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE payload(value TEXT NOT NULL)")
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("INSERT INTO payload(value) VALUES (?)", (token,))
    conn.commit()
    return conn


@pytest.mark.asyncio
async def test_worker_backup_includes_wal_resident_committed_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("# Worker backup")
    db_path = tmp_path / "supermem.db"
    token = "worker-wal-only-backup-token"
    source_conn = _sqlite_db_with_wal_resident_row(db_path, token)
    monkeypatch.setattr(worker_app, "SUPERMEM_VAULT_PATH", vault)
    monkeypatch.setattr(worker_app, "SUPERMEM_DB_PATH", db_path)

    try:
        assert (tmp_path / "supermem.db-wal").stat().st_size > 0
        assert token.encode() not in db_path.read_bytes()
        response = await worker_app.backup()
    finally:
        source_conn.close()

    payload = b""
    async for chunk in response.body_iterator:
        payload += chunk

    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        assert "vault/note.md" in tar.getnames()
        extracted = tar.extractfile("supermem.db")
        assert extracted is not None
        snapshot = tmp_path / "worker-snapshot.db"
        snapshot.write_bytes(extracted.read())

    restored = sqlite3.connect(snapshot)
    try:
        assert restored.execute("SELECT value FROM payload").fetchall() == [(token,)]
    finally:
        restored.close()
