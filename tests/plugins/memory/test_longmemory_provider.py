from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from plugins.memory import discover_memory_providers, load_memory_provider


def _init_provider(tmp_path, session_id: str, user_id: str, workspace: str, agent_context: str = "primary"):
    provider = load_memory_provider("longmemory")
    hermes_home = tmp_path / f"hermes-home-{session_id}"
    hermes_home.mkdir(parents=True, exist_ok=True)
    provider.initialize(
        session_id=session_id,
        hermes_home=str(hermes_home),
        platform="cli",
        agent_context=agent_context,
        user_id=user_id,
        agent_workspace=workspace,
    )
    return provider


def test_longmemory_is_discoverable():
    providers = discover_memory_providers()
    by_name = {name: (desc, available) for name, desc, available in providers}

    assert "longmemory" in by_name
    desc, available = by_name["longmemory"]
    assert "SQLite" in desc or "sqlite" in desc.lower()
    assert available is True


def test_longmemory_provider_loads_and_initializes_db(tmp_path):
    provider = _init_provider(tmp_path, "sess-1", "user-1", "workspace-a")

    assert provider is not None
    assert provider.name == "longmemory"
    assert provider.is_available() is True

    db_path = provider._db_path
    assert db_path.exists()

    import sqlite3

    conn = sqlite3.connect(db_path)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "memory_items" in tables
        assert "memory_events" in tables

        fts_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'memory_items_fts%'"
            ).fetchall()
        }
        assert "memory_items_fts" in fts_tables
    finally:
        conn.close()


def test_longmemory_mirrors_memory_write_and_recall(tmp_path):
    provider = _init_provider(tmp_path, "sess-2", "user-2", "workspace-b")

    provider.on_memory_write(
        action="add",
        target="user",
        content="用户偏好：中文交流，回答尽量直接。",
        metadata={"write_origin": "memory_tool"},
    )

    recalled = provider.prefetch("中文交流", session_id="sess-2")

    assert "中文交流" in recalled
    assert "user:user-2" in recalled
    assert "memory_write" in recalled


def test_longmemory_sync_turn_skips_non_salient_turns(tmp_path):
    provider = _init_provider(tmp_path, "sess-3", "user-3", "workspace-c")

    provider.sync_turn("今天天气不错", "好的", session_id="sess-3")

    stats = provider.debug_stats()
    assert stats["memory_items"] == 0
    assert stats["events"]["skip"] >= 1


def test_longmemory_non_primary_context_is_read_only(tmp_path):
    provider = _init_provider(
        tmp_path,
        "sess-cron",
        "user-cron",
        "workspace-cron",
        agent_context="cron",
    )

    provider.on_memory_write(
        action="add",
        target="memory",
        content="这条不应在 cron 上下文写入",
        metadata={"write_origin": "memory_tool"},
    )
    provider.sync_turn("用户要求以后都这样做", "收到", session_id="sess-cron")

    stats = provider.debug_stats()
    assert stats["memory_items"] == 0
    assert stats["events"]["skip"] >= 2


def test_longmemory_recall_is_scoped_to_current_user(tmp_path):
    provider_a = _init_provider(tmp_path, "sess-a", "user-a", "workspace-shared")
    provider_b = _init_provider(tmp_path, "sess-b", "user-b", "workspace-shared")

    provider_a.on_memory_write(
        action="add",
        target="user",
        content="只有 user-a 应该看到这条 longmemory 偏好",
        metadata={"write_origin": "memory_tool"},
    )

    recall_a = provider_a.prefetch("longmemory", session_id="sess-a")
    recall_b = provider_b.prefetch("longmemory", session_id="sess-b")

    assert "user:user-a" in recall_a
    assert recall_b == ""


def test_longmemory_search_handles_invalid_fts_query(tmp_path):
    provider = _init_provider(tmp_path, "sess-fts", "user-fts", "workspace-fts")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="SQLite FTS fallback should not crash on malformed queries",
        metadata={"write_origin": "memory_tool"},
    )

    recalled = provider.prefetch('"unterminated', session_id="sess-fts")
    assert recalled == ""

    tool_result = provider.handle_tool_call("longmemory_search", {"query": 'foo:bar'})
    assert "results" in tool_result


def test_longmemory_setup_schema_is_empty_local_only():
    provider = load_memory_provider("longmemory")
    assert provider.get_config_schema() == []


def test_longmemory_remove_archives_matching_item_and_hides_it_from_recall(tmp_path):
    provider = _init_provider(tmp_path, "sess-remove", "user-remove", "workspace-remove")
    content = "用户偏好：以后默认给出最终命令。"

    provider.on_memory_write(
        action="add",
        target="user",
        content=content,
        metadata={"write_origin": "memory_tool"},
    )
    provider.on_memory_write(
        action="remove",
        target="user",
        content="",
        metadata={"old_text": "最终命令", "write_origin": "memory_tool"},
    )

    assert provider.prefetch("最终命令", session_id="sess-remove") == ""
    stats = provider.debug_stats()
    assert stats["memory_items"] == 0
    assert stats["archived_items"] == 1
    assert stats["events"]["archive"] >= 1


def test_longmemory_remove_without_match_records_skip(tmp_path):
    provider = _init_provider(tmp_path, "sess-remove-miss", "user-remove-miss", "workspace-remove-miss")
    provider.on_memory_write(
        action="remove",
        target="memory",
        content="",
        metadata={"old_text": "does-not-exist", "write_origin": "memory_tool"},
    )

    stats = provider.debug_stats()
    assert stats["memory_items"] == 0
    assert stats["events"]["skip"] >= 1


def test_longmemory_replace_archives_matching_item_and_keeps_only_new_value(tmp_path):
    provider = _init_provider(tmp_path, "sess-replace", "user-replace", "workspace-replace")
    old_content = "用户偏好：以后默认给出最终命令。"
    new_content = "用户偏好：以后默认给出最终命令和验证步骤。"

    provider.on_memory_write(
        action="add",
        target="user",
        content=old_content,
        metadata={"write_origin": "memory_tool"},
    )
    provider.on_memory_write(
        action="replace",
        target="user",
        content=new_content,
        metadata={"old_text": "默认给出最终命令。", "write_origin": "memory_tool"},
    )

    recalled_old = provider.prefetch("默认给出最终命令", session_id="sess-replace")
    recalled_new = provider.prefetch("验证步骤", session_id="sess-replace")
    stats = provider.debug_stats()

    assert new_content in recalled_old
    assert old_content not in recalled_old
    assert new_content in recalled_new
    assert stats["memory_items"] == 1
    assert stats["archived_items"] == 1
    assert stats["events"]["archive"] >= 1


def test_longmemory_replace_without_match_records_skip_but_keeps_new_value(tmp_path):
    provider = _init_provider(tmp_path, "sess-replace-miss", "user-replace-miss", "workspace-replace-miss")
    new_content = "用户偏好：以后默认直接给出最终命令。"

    provider.on_memory_write(
        action="replace",
        target="user",
        content=new_content,
        metadata={"old_text": "old-does-not-exist", "write_origin": "memory_tool"},
    )

    recalled = provider.prefetch("最终命令", session_id="sess-replace-miss")
    stats = provider.debug_stats()

    assert new_content in recalled
    assert stats["memory_items"] == 1
    assert stats["events"]["skip"] >= 1


def test_longmemory_ingests_delegation_outcomes_with_lower_priority_than_direct_memory(tmp_path):
    provider = _init_provider(tmp_path, "sess-delegation", "user-delegation", "workspace-delegation")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="统一结论：优先使用 portal_data 正本。",
        metadata={"write_origin": "memory_tool"},
    )
    provider.on_delegation(
        task="检查 portal_data 与发布副本差异",
        result="已确认后续默认优先使用 portal_data 正本，Portal 仅作发布副本。",
        child_session_id="child-1",
    )

    recalled = provider.prefetch("portal_data 正本", session_id="sess-delegation")
    lines = [line for line in recalled.splitlines() if line.strip()]

    assert len(lines) >= 2
    assert "memory_write" in lines[1]
    assert any("delegation" in line for line in lines[2:])


def test_longmemory_delegation_ignores_empty_or_non_salient_results(tmp_path):
    provider = _init_provider(tmp_path, "sess-delegation-skip", "user-delegation-skip", "workspace-delegation-skip")
    provider.on_delegation(task="随便看看", result="", child_session_id="child-empty")
    provider.on_delegation(task="闲聊", result="今天天气不错", child_session_id="child-nonsalient")

    stats = provider.debug_stats()
    assert stats["memory_items"] == 0
    assert stats["events"]["skip"] >= 2


def test_longmemory_prefers_more_recent_items_when_salience_matches(tmp_path):
    provider = _init_provider(tmp_path, "sess-recency", "user-recency", "workspace-recency")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="默认图源优先使用方案 A。",
        metadata={"write_origin": "memory_tool"},
    )
    provider.on_memory_write(
        action="add",
        target="memory",
        content="默认图源优先使用方案 B。",
        metadata={"write_origin": "memory_tool"},
    )

    recalled = provider.prefetch("默认图源优先使用方案", session_id="sess-recency")
    lines = [line for line in recalled.splitlines() if line.strip()]

    assert len(lines) >= 3
    assert "方案 B" in lines[1]


def test_longmemory_prefers_recalled_items_over_never_recalled_items_when_scores_are_close(tmp_path):
    provider = _init_provider(tmp_path, "sess-recall-count", "user-recall-count", "workspace-recall-count")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="默认报告展示名称优先使用 interpretation.report_display_name。",
        metadata={"write_origin": "memory_tool"},
    )
    provider.on_memory_write(
        action="add",
        target="memory",
        content="默认报告展示名称优先使用 title 回退。",
        metadata={"write_origin": "memory_tool"},
    )

    provider.prefetch("interpretation.report_display_name", session_id="sess-recall-count")
    recalled = provider.prefetch("默认报告展示名称优先使用", session_id="sess-recall-count")
    lines = [line for line in recalled.splitlines() if line.strip()]

    assert len(lines) >= 3
    assert "interpretation.report_display_name" in lines[1]


def test_longmemory_hygiene_archives_duplicate_memory_writes(tmp_path):
    provider = _init_provider(tmp_path, "sess-hygiene", "user-hygiene", "workspace-hygiene")
    content = "用户要求：健康报告默认写入 hospital 字段。"

    provider.on_memory_write(
        action="add",
        target="memory",
        content=content,
        metadata={"write_origin": "memory_tool"},
    )
    provider.on_memory_write(
        action="add",
        target="memory",
        content=content,
        metadata={"write_origin": "memory_tool"},
    )

    stats = provider.debug_stats()
    recalled = provider.prefetch("默认写入 hospital 字段", session_id="sess-hygiene")
    lines = [line for line in recalled.splitlines() if line.strip()]

    assert stats["memory_items"] == 1
    assert stats["archived_items"] == 1
    assert stats["events"]["archive"] >= 1
    assert len(lines) == 2


def test_longmemory_hygiene_archives_low_salience_stale_turns(tmp_path):
    provider = _init_provider(tmp_path, "sess-stale", "user-stale", "workspace-stale")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="用户要求：以后默认给出最终链接。",
        metadata={"write_origin": "memory_tool"},
    )
    provider.sync_turn("以后先这样处理", "收到，后续默认这样做。", session_id="sess-stale")

    provider.run_hygiene(max_active_items=1)

    stats = provider.debug_stats()
    recalled = provider.prefetch("默认这样做", session_id="sess-stale")

    assert stats["memory_items"] == 1
    assert stats["archived_items"] >= 1
    assert "source=turn" not in recalled


def test_longmemory_search_tool_can_return_score_explanations(tmp_path):
    provider = _init_provider(tmp_path, "sess-explain", "user-explain", "workspace-explain")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="长期约定：报告展示名称优先 interpretation.report_display_name。",
        metadata={"write_origin": "memory_tool"},
    )
    provider.prefetch("interpretation.report_display_name", session_id="sess-explain")

    tool_result = provider.handle_tool_call(
        "longmemory_search",
        {"query": "长期约定", "include_score_explanation": True},
    )

    assert '"results"' in tool_result
    assert '"score"' in tool_result
    assert '"score_explanation"' in tool_result
    assert '"recall_count"' in tool_result


def test_longmemory_prefetch_renders_score_explanation_when_enabled(tmp_path):
    provider = _init_provider(tmp_path, "sess-prefetch-explain", "user-prefetch-explain", "workspace-prefetch-explain")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="长期约定：页面验收要做真实可访问性验证。",
        metadata={"write_origin": "memory_tool"},
    )

    recalled = provider.prefetch(
        "真实可访问性验证",
        session_id="sess-prefetch-explain",
        include_score_explanation=True,
    )

    assert "score=" in recalled
    assert "salience=" in recalled
    assert "recall_count=" in recalled


def test_longmemory_hygiene_policy_can_protect_delegation_items_from_stale_archiving(tmp_path):
    provider = _init_provider(tmp_path, "sess-policy-protect", "user-policy-protect", "workspace-policy-protect")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="长期约定：优先使用 portal_data 正本。",
        metadata={"write_origin": "memory_tool"},
    )
    provider.on_delegation(
        task="检查发布副本差异",
        result="已确认 Portal 仅作发布副本，且默认优先使用 portal_data 正本。",
        child_session_id="child-policy",
    )

    result = provider.run_hygiene(
        max_active_items=1,
        policy={"stale_source_types": ["turn", "delegation"], "protected_source_types": ["delegation"]},
    )
    tool_result = provider.handle_tool_call(
        "longmemory_search",
        {"query": "Portal 仅作发布副本", "include_score_explanation": True},
    )

    assert result["archived_stale"] == 0
    assert '"source_type": "delegation"' in tool_result


def test_longmemory_hygiene_policy_can_archive_delegation_items_when_unprotected(tmp_path):
    provider = _init_provider(tmp_path, "sess-policy-archive", "user-policy-archive", "workspace-policy-archive")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="长期约定：优先使用 portal_data 正本。",
        metadata={"write_origin": "memory_tool"},
    )
    provider.on_delegation(
        task="检查发布副本差异",
        result="已确认 Portal 仅作发布副本，且默认优先使用 portal_data 正本。",
        child_session_id="child-policy-archive",
    )

    result = provider.run_hygiene(
        max_active_items=1,
        policy={
            "stale_source_types": ["turn", "delegation"],
            "protected_source_types": [],
            "max_stale_salience": 0.7,
            "require_zero_recalls": False,
        },
    )
    tool_result = provider.handle_tool_call(
        "longmemory_search",
        {"query": "Portal 仅作发布副本", "include_score_explanation": True},
    )

    assert result["archived_stale"] >= 1
    assert '"results": []' in tool_result


def test_longmemory_prefetch_formats_structured_memory_brief(tmp_path):
    provider = _init_provider(tmp_path, "sess-brief", "user-brief", "workspace-brief")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="长期约定：portal_data 优先于发布副本。",
        metadata={"write_origin": "memory_tool"},
    )

    recalled = provider.prefetch("portal_data", session_id="sess-brief")

    assert recalled.startswith("Relevant long-term memory:")
    assert "1." in recalled
    assert "summary=" in recalled
    assert "when=" in recalled
    assert "use_when=" in recalled


def test_longmemory_debug_snapshot_includes_recent_events_and_policy_echo(tmp_path):
    provider = _init_provider(tmp_path, "sess-debug", "user-debug", "workspace-debug")
    provider.on_memory_write(
        action="add",
        target="memory",
        content="长期约定：报告展示名优先 interpretation.report_display_name。",
        metadata={"write_origin": "memory_tool"},
    )
    provider.prefetch("interpretation.report_display_name", session_id="sess-debug")
    policy = {"stale_source_types": ["turn", "delegation"], "protected_source_types": ["memory_write"]}
    provider.run_hygiene(
        max_active_items=5,
        policy=policy,
    )

    snapshot = provider.debug_snapshot(limit=5, policy=policy)

    assert snapshot["provider"] == "longmemory"
    assert snapshot["active_policy"]["protected_source_types"] == ["memory_write"]
    assert snapshot["stats"]["memory_items"] >= 1
    assert snapshot["recent_events"]
    assert any(event["event_type"] in {"write", "recall", "skip", "archive"} for event in snapshot["recent_events"])


def test_longmemory_plugin_metadata_declares_delegation_hook():
    plugin_yaml = Path("/home/hermes/.hermes/hermes-agent/plugins/memory/longmemory/plugin.yaml")
    text = plugin_yaml.read_text(encoding="utf-8")

    assert "on_delegation" in text


def test_concurrent_memory_bridge_source_includes_remove_action():
    run_agent = __import__("run_agent")
    source = Path(run_agent.__file__).read_text(encoding="utf-8")

    assert 'function_args.get("action") in ("add", "replace", "remove")' in source


def test_delegate_task_runtime_source_ingests_child_summary_into_memory_manager():
    delegate_tool = __import__("tools.delegate_tool", fromlist=["delegate_task"])
    source = Path(delegate_tool.__file__).read_text(encoding="utf-8")

    assert "parent_agent._memory_manager.on_delegation(" in source
    assert 'result=entry.get("summary", "") or ""' in source


def test_longmemory_cli_is_discoverable_by_source():
    plugin_dir = Path("/home/hermes/.hermes/hermes-agent/plugins/memory/longmemory")
    assert (plugin_dir / "cli.py").exists()


def test_memory_status_source_mentions_longmemory_debug_commands():
    memory_setup = Path("/home/hermes/.hermes/hermes-agent/hermes_cli/memory_setup.py").read_text(encoding="utf-8")
    assert "longmemory inspect" in memory_setup


def test_web_schema_source_still_lists_longmemory():
    web_server = Path("/home/hermes/.hermes/hermes-agent/hermes_cli/web_server.py").read_text(encoding="utf-8")
    assert '"memory.provider": {' in web_server
    assert '"longmemory"' in web_server
