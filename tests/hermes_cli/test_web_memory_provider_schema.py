from pathlib import Path


def test_memory_provider_web_schema_lists_longmemory():
    web_server = Path("/home/hermes/.hermes/hermes-agent/hermes_cli/web_server.py")
    text = web_server.read_text(encoding="utf-8")
    assert '"memory.provider": {' in text
    assert '"longmemory"' in text
