"""supermem CLI entry point.

Commands:
  supermem serve            Start the MCP server (stdio transport)
  supermem serve --worker   Start MCP server + Worker HTTP API on :37777
  supermem chat             Interactive terminal REPL
  supermem backup           Archive vault + SQLite to timestamped .tar.gz
  supermem restore <file>   Restore vault + SQLite from archive
  supermem connect <type> <source>  Run a memory connector

Usage examples:
  supermem serve
  supermem serve --worker
  supermem chat
  supermem backup
  supermem backup --output /tmp/my_backup.tar.gz
  supermem restore /tmp/supermem_backup_20260101_120000.tar.gz
  supermem connect chatgpt ~/Downloads/chatgpt-export.zip
  supermem connect github owner/repo --token ghp_xxx
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

# Ensure project root is on path when running as `python -m supermem`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def cmd_serve(args: argparse.Namespace) -> None:
    """Start the MCP server. Optionally also start the Worker HTTP service."""
    try:
        import fastmcp  # noqa: F401
    except ImportError:
        print(
            "The MCP server requires the mcp extra.\n"
            "Install it with: pip install supermem[mcp]",
            flush=True,
        )
        sys.exit(2)
    if args.worker:
        print("Starting supermem MCP server + Worker HTTP API…", flush=True)
        # Start worker in a subprocess alongside the MCP server
        worker_proc = subprocess.Popen(
            [sys.executable, "-m", "worker.app"],
            cwd=str(_ROOT),
        )
        print(
            f"Worker started (pid {worker_proc.pid}), listening on :{_worker_port()}",
            flush=True,
        )
        try:
            # Run MCP server in foreground
            os.execv(
                sys.executable,
                [sys.executable, str(_ROOT / "mcp_server" / "server.py")],
            )
        except KeyboardInterrupt:
            worker_proc.terminate()
    else:
        os.execv(
            sys.executable, [sys.executable, str(_ROOT / "mcp_server" / "server.py")]
        )


def _worker_port() -> int:
    try:
        from supermem.config import SUPERMEM_WORKER_PORT

        return SUPERMEM_WORKER_PORT
    except Exception:
        return 37777


def cmd_chat(_args: argparse.Namespace) -> None:
    """Start the interactive terminal REPL."""
    os.execv(sys.executable, [sys.executable, str(_ROOT / "chat_cli.py")])


def cmd_backup(args: argparse.Namespace) -> None:
    """Archive the markdown vault + SQLite database to a timestamped tar.gz."""
    from supermem.config import SUPERMEM_DB_PATH, SUPERMEM_VAULT_PATH

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output = (
        Path(args.output)
        if args.output
        else Path.cwd() / f"supermem_backup_{timestamp}.tar.gz"
    )

    print(f"Creating backup: {output}", flush=True)
    with tarfile.open(output, "w:gz") as tar:
        if SUPERMEM_VAULT_PATH.exists():
            for md in SUPERMEM_VAULT_PATH.rglob("*.md"):
                tar.add(str(md), arcname=f"vault/{md.relative_to(SUPERMEM_VAULT_PATH)}")
                print(f"  + {md.relative_to(SUPERMEM_VAULT_PATH)}", flush=True)
        if SUPERMEM_DB_PATH.exists():
            from supermem.storage.database import backup_database_file

            with tempfile.TemporaryDirectory(prefix="supermem-backup-") as tmpdir:
                snapshot = Path(tmpdir) / "supermem.db"
                asyncio.run(backup_database_file(SUPERMEM_DB_PATH, snapshot))
                tar.add(str(snapshot), arcname="supermem.db")
                print(
                    f"  + supermem.db ({snapshot.stat().st_size // 1024} KB)",
                    flush=True,
                )

    print(f"Backup complete: {output} ({output.stat().st_size // 1024} KB)", flush=True)


def _safe_restore_destination(root: Path, relative_name: str) -> Path:
    """Resolve a restore target and ensure it remains inside root."""
    if not relative_name or relative_name.startswith(("/", "\\")):
        raise ValueError(f"Unsafe archive member path: {relative_name!r}")
    root_resolved = root.resolve()
    dest = (root_resolved / relative_name).resolve()
    if not dest.is_relative_to(root_resolved):
        raise ValueError(f"Unsafe archive member path: {relative_name!r}")
    return dest


def _remove_sqlite_sidecars(db_path: Path) -> None:
    """Remove stale journal/WAL sidecars before a single-file restore."""
    for suffix in ("-wal", "-shm", "-journal"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)


def cmd_restore(args: argparse.Namespace) -> None:
    """Restore vault + SQLite from a backup archive."""
    from supermem.config import SUPERMEM_DB_PATH, SUPERMEM_VAULT_PATH

    archive = Path(args.archive)
    if not archive.exists():
        print(f"Error: archive not found: {archive}", file=sys.stderr)
        sys.exit(1)

    print(f"Restoring from {archive}…", flush=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if member.name.startswith("vault/"):
                rel = member.name[len("vault/") :]
                if member.isdir():
                    continue
                try:
                    dest = _safe_restore_destination(SUPERMEM_VAULT_PATH, rel)
                except ValueError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    sys.exit(1)
                dest.parent.mkdir(parents=True, exist_ok=True)
                f = tar.extractfile(member)
                if f:
                    dest.write_bytes(f.read())
                    print(f"  restored: {rel}", flush=True)
            elif member.name == "supermem.db":
                SUPERMEM_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
                f = tar.extractfile(member)
                if f:
                    snapshot = f.read()
                    _remove_sqlite_sidecars(SUPERMEM_DB_PATH)
                    SUPERMEM_DB_PATH.write_bytes(snapshot)
                    _remove_sqlite_sidecars(SUPERMEM_DB_PATH)
                    print("  restored: supermem.db", flush=True)

    print("Restore complete.", flush=True)


def cmd_connect(args: argparse.Namespace) -> None:
    """Run a memory connector to import data into the vault."""
    from memory_connectors.registry import available_connectors, load_connector_class

    if getattr(args, "list", False):
        print("Available connectors:", flush=True)
        for name in available_connectors():
            print(f"  {name}", flush=True)
        return

    connector_type = args.connector
    source = args.source
    max_items = args.max_items
    token = args.token

    if not connector_type or not source:
        print(
            "Error: connector and source are required unless --list is passed.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        cls = load_connector_class(connector_type)
    except KeyError:
        print(f"Error: unknown connector '{connector_type}'.", file=sys.stderr)
        print(f"Available: {', '.join(available_connectors())}", file=sys.stderr)
        sys.exit(1)
    except (ImportError, AttributeError) as exc:
        print(f"Error loading connector '{connector_type}': {exc}", file=sys.stderr)
        sys.exit(1)

    from supermem.config import SUPERMEM_VAULT_PATH

    kwargs: dict = {}
    if token:
        kwargs["token"] = token

    output_path = Path(getattr(args, "output", None) or SUPERMEM_VAULT_PATH)
    connector = cls(output_path=str(output_path), **kwargs)
    print(f"Running {connector_type} connector → {output_path}", flush=True)
    connector.connect(source_path=source, max_items=max_items)
    print("Import complete.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="supermem",
        description="supermem — persistent AI memory without RAG",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Start the MCP server")
    p_serve.add_argument(
        "--worker", action="store_true", help="Also start Worker HTTP API on :37777"
    )

    # chat
    sub.add_parser("chat", help="Interactive terminal REPL")

    # backup
    p_backup = sub.add_parser("backup", help="Archive vault + database")
    p_backup.add_argument(
        "--output", "-o", help="Output path (default: cwd/supermem_backup_<ts>.tar.gz)"
    )

    # restore
    p_restore = sub.add_parser("restore", help="Restore from backup archive")
    p_restore.add_argument("archive", help="Path to backup .tar.gz file")

    # connect
    p_connect = sub.add_parser("connect", help="Import data via a memory connector")
    p_connect.add_argument(
        "connector",
        nargs="?",
        help="Connector type: chatgpt|chatgpt-ai|notion|nuclino|github|google-docs",
    )
    p_connect.add_argument(
        "source", nargs="?", help="Source path, repo name, or folder ID"
    )
    p_connect.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output vault path (default: SUPERMEM_VAULT_PATH)",
    )
    p_connect.add_argument(
        "--list", "-l", action="store_true", help="List available connectors"
    )
    p_connect.add_argument(
        "--max-items", "-n", type=int, default=None, help="Limit items to import"
    )
    p_connect.add_argument(
        "--token", "-t", default=None, help="API token (GitHub, Google Docs)"
    )

    args = parser.parse_args()
    dispatch = {
        "serve": cmd_serve,
        "chat": cmd_chat,
        "backup": cmd_backup,
        "restore": cmd_restore,
        "connect": cmd_connect,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
