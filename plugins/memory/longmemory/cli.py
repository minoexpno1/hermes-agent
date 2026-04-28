"""CLI commands for the longmemory memory provider."""

from __future__ import annotations

import json
import uuid

from hermes_constants import get_hermes_home
from plugins.memory import load_memory_provider


def _active_provider(*, hermes_home: str | None = None):
    provider = load_memory_provider("longmemory")
    if provider is None:
        raise RuntimeError("longmemory provider not available")
    if getattr(provider, "_db_path", None) is None:
        provider.initialize(
            session_id=f"longmemory-cli-{uuid.uuid4().hex[:8]}",
            hermes_home=hermes_home or str(get_hermes_home()),
            platform="cli",
            agent_context="primary",
            user_id="cli-inspect",
            agent_workspace="hermes",
        )
    return provider


def cmd_inspect(args) -> None:
    """Print a JSON debug snapshot for the longmemory store."""
    limit = max(1, int(getattr(args, "limit", 10) or 10))
    provider = _active_provider()
    snapshot = provider.debug_snapshot(limit=limit)
    print(json.dumps(snapshot, ensure_ascii=False, indent=2))


def longmemory_command(args) -> None:
    """Route longmemory subcommands."""
    sub = getattr(args, "longmemory_command", None)
    if sub in (None, "inspect"):
        cmd_inspect(args)
    else:
        raise SystemExit(f"Unknown longmemory command: {sub}")


def register_cli(subparser) -> None:
    """Build the ``hermes longmemory`` argparse subcommand tree."""
    subs = subparser.add_subparsers(dest="longmemory_command")
    inspect_parser = subs.add_parser(
        "inspect",
        help="Show recent longmemory events, stats, and active hygiene policy",
    )
    inspect_parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max recent events to include in the debug snapshot",
    )
    subparser.set_defaults(func=longmemory_command)
