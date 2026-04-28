from pathlib import Path
from unittest.mock import patch


def test_longmemory_cli_inspect_initializes_provider_from_active_config(tmp_path, capsys):
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir(parents=True, exist_ok=True)

    from plugins.memory.longmemory import cli as longmemory_cli
    provider = longmemory_cli._active_provider(hermes_home=str(hermes_home))
    provider.on_memory_write(
        action="add",
        target="memory",
        content="长期约定：默认先看 longmemory inspect 输出。",
        metadata={"write_origin": "memory_tool"},
    )

    args = type("Args", (), {"limit": 3})()
    with patch("plugins.memory.longmemory.cli.get_hermes_home", return_value=hermes_home):
        longmemory_cli.cmd_inspect(args)

    out = capsys.readouterr().out
    assert '"provider": "longmemory"' in out
    assert '"recent_events"' in out
    assert '"memory_items": 1' in out


def test_memory_status_source_mentions_longmemory_debug_commands():
    memory_setup = Path("/home/hermes/.hermes/hermes-agent/hermes_cli/memory_setup.py").read_text(encoding="utf-8")
    assert "longmemory inspect" in memory_setup


def test_web_schema_source_still_lists_longmemory():
    web_server = Path("/home/hermes/.hermes/hermes-agent/hermes_cli/web_server.py").read_text(encoding="utf-8")
    assert '"memory.provider": {' in web_server
    assert '"longmemory"' in web_server
