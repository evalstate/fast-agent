from __future__ import annotations

import json

from fast_agent.commands.command_catalog import (
    command_action_names,
    get_command_spec,
    suggest_command_name,
)
from fast_agent.commands.command_discovery import (
    parse_commands_discovery_arguments,
    render_command_detail_markdown,
    render_commands_index_markdown,
    render_commands_json,
)
from fast_agent.commands.handlers.events import EVENTS_USAGE


def test_parse_commands_discovery_arguments_supports_json_and_name() -> None:
    request = parse_commands_discovery_arguments("skills --json")

    assert request.command_name == "skills"
    assert request.action_name is None
    assert request.as_json is True


def test_parse_commands_discovery_arguments_supports_action_name() -> None:
    request = parse_commands_discovery_arguments("skills add --json")

    assert request.command_name == "skills"
    assert request.action_name == "add"
    assert request.as_json is True


def test_render_command_detail_markdown_contains_registry_action() -> None:
    rendered = render_command_detail_markdown("skills")

    assert rendered is not None
    assert "`registry`" in rendered
    assert "/skills registry [<number|url|path|mcp-server>]" in rendered
    assert "`target` (`number|url|path|mcp-server`)" in rendered


def test_render_commands_json_detail_has_schema_version() -> None:
    rendered = render_commands_json(command_name="packs")

    assert '"schema_version": "1"' in rendered
    assert '"kind": "command_detail"' in rendered


def test_render_command_action_detail_markdown_contains_options() -> None:
    rendered = render_command_detail_markdown("packs", "publish")

    assert rendered is not None
    assert "# commands packs publish" in rendered
    assert "`--no-push`" in rendered
    assert "`--message text`, `-m`" in rendered


def test_render_commands_json_action_detail_has_schema_version() -> None:
    rendered = render_commands_json(command_name="skills", action_name="add")

    assert '"schema_version": "1"' in rendered
    assert '"kind": "command_action_detail"' in rendered
    assert (
        '"/skills add <number|name|github-url|path> '
        '[--registry url|path|mcp-server] [--skills-dir path]"' in rendered
    )
    assert '"name": "--skills-dir"' in rendered


def test_render_command_detail_markdown_session_includes_export_options() -> None:
    rendered = render_command_detail_markdown("session")

    assert rendered is not None
    assert "`--output path`" in rendered
    assert "file path, not a directory path" in rendered
    assert "`--help`, `-h`" in rendered


def test_render_commands_json_session_includes_export_behavior() -> None:
    rendered = render_commands_json(command_name="session")

    assert '"name": "export"' in rendered
    assert '"name": "--output"' in rendered
    assert '"Default format: codex."' in rendered


def test_render_commands_index_markdown_has_tree_actions() -> None:
    rendered = render_commands_index_markdown()

    assert "Command map:" in rendered
    assert "- `/skills`" in rendered
    assert "- `/packs`" in rendered
    assert "- `/cards`" not in rendered
    assert "- `/models`" not in rendered
    assert "  - list, available, search, discover, add, remove, update, registry, help" in rendered


def test_render_mcp_action_detail_contains_executable_contract() -> None:
    rendered = render_command_detail_markdown("mcp", "attach")

    assert rendered is not None
    assert "Usage: `/mcp attach <server-name>`" in rendered
    assert "`server_name` (`server-name`)" in rendered
    assert "Run /mcp list" in rendered


def test_render_mcp_cache_detail_explains_local_view_and_controls() -> None:
    rendered = render_command_detail_markdown("mcp", "cache", model_facing=True)

    assert rendered is not None
    assert "Usage: `/mcp cache [" in rendered
    assert "/mcp cache refresh docs" in rendered
    assert "/mcp cache clear docs" in rendered
    assert "/mcp cache mode ttl docs" in rendered
    assert "does not contact servers" in rendered
    assert "/tools cache" in rendered


def test_render_mcp_connect_detail_contains_model_restrictions() -> None:
    rendered = render_command_detail_markdown("mcp", "connect", model_facing=True)

    assert rendered is not None
    assert "`--no-oauth`" in rendered
    assert "--oauth" not in rendered
    assert "`--protocol auto|modern|legacy`" in rendered
    assert "Interactive OAuth" in rendered
    assert "stdio targets require shell access" in rendered


def test_render_mcp_connect_detail_keeps_interactive_oauth_for_shared_surfaces() -> None:
    rendered = render_command_detail_markdown("mcp", "connect")

    assert rendered is not None
    assert "`--oauth`" in rendered
    assert "model-facing commands" not in rendered


def test_filtered_discovery_includes_status_and_scopes_unknown_suggestions() -> None:
    command_names = {"commands", "mcp", "status"}

    index = render_commands_index_markdown(command_names=command_names)
    unknown = render_commands_json(command_name="missing", command_names=command_names)

    assert "- `/status`" in index
    assert '"suggestions": [' in unknown
    assert '"commands"' in unknown
    assert '"mcp"' in unknown
    assert '"status"' in unknown
    assert '"packs"' not in unknown


def test_model_skills_discovery_exposes_registry_browse_without_ambiguous_add() -> None:
    available = render_command_detail_markdown(
        "skills",
        "available",
        model_facing=True,
    )
    add = render_commands_json(
        command_name="skills",
        action_name="add",
        model_facing=True,
    )

    assert available is not None
    assert "`--registry url|path|mcp-server`, `-r`" in available
    assert "`--compact`" in available
    assert "`--json`" in available
    assert "--full" not in available
    assert "default to compact output" in available
    assert '"/skills add <number|name|github-url|path>' in add
    assert '"required": true' in add
    assert "A selector is required for model-facing installation." in add


def test_catalog_backed_commands_drive_discovery_and_events_usage() -> None:
    expected_actions = {
        "compact": ("preview", "prompt"),
        "warm": ("off", "status", "ping"),
        "process": ("list", "history", "attach", "terminate"),
        "events": ("select", "list", "subscribe", "poll", "unsubscribe"),
        "tools": ("list", "view", "select", "cache", "ptc"),
        "prompt": ("list", "load"),
    }

    index = render_commands_index_markdown()
    for command_name, actions in expected_actions.items():
        spec = get_command_spec(command_name)
        assert spec is not None
        assert command_action_names(command_name) == actions
        assert f"- `/{command_name}`" in index
        assert f"  - {', '.join(actions)}" in index

        detail = render_command_detail_markdown(command_name)
        assert detail is not None
        assert f"Usage: `{spec.usage}`" in detail

    events_spec = get_command_spec("events")
    assert events_spec is not None
    assert EVENTS_USAGE == f"Usage: {events_spec.usage}"
    assert "--no-wake" in EVENTS_USAGE

    process_history = render_command_detail_markdown("process", "--history")
    assert process_history is not None
    assert "# commands process history" in process_history

    tools_select = render_command_detail_markdown("tools", "select")
    assert tools_select is not None
    assert "# commands tools select" in tools_select

    for query in ("tools", "model", "event"):
        suggestions = suggest_command_name(query)
        assert len(suggestions) == len(set(suggestions))


def test_commands_json_index_preserves_structured_actions_for_migrated_commands() -> None:
    index_payload = json.loads(render_commands_json())
    by_name = {entry["name"]: entry for entry in index_payload["commands"]}

    # Existing catalog families keep compact index action entries.
    assert by_name["skills"]["actions"][0] == {"name": "list", "summary": ""}

    # Migrated commands preserve structured action metadata in /commands --json.
    process_actions = {action["name"]: action for action in by_name["process"]["actions"]}
    assert process_actions["history"] == {
        "name": "history",
        "summary": "show retained finished processes",
        "aliases": ["--history"],
        "usage": "/process history",
    }
    events_actions = {action["name"]: action for action in by_name["events"]["actions"]}
    assert events_actions["subscribe"] == {
        "name": "subscribe",
        "summary": "subscribe to an event type, by push when the server offers it",
        "usage": (
            "/events subscribe <server> <event> [key=value ...] "
            "[--no-wake] [--once] [--every <duration>] [--poll|--push]"
        ),
    }
    tools_actions = {action["name"]: action for action in by_name["tools"]["actions"]}
    assert tools_actions["select"] == {
        "name": "select",
        "summary": "pick or specify PTC functions to attach ^tool: definitions to your message",
        "aliases": ["browse", "explore", "add"],
        "usage": "/tools select [<function>...]",
    }
    for name in ("compact", "warm", "prompt"):
        assert all(action["summary"] for action in by_name[name]["actions"])

    # Model-facing index preserves structured actions while still filtering /tools select.
    model_payload = json.loads(render_commands_json(model_facing=True))
    model_by_name = {entry["name"]: entry for entry in model_payload["commands"]}
    assert model_by_name["process"]["actions"][0] == by_name["process"]["actions"][0]
    assert model_by_name["events"]["actions"] == by_name["events"]["actions"]
    assert [action["name"] for action in model_by_name["tools"]["actions"]] == [
        "list",
        "view",
        "cache",
        "ptc",
    ]
    assert (
        model_by_name["tools"]["usage"]
        == "/tools [list [--all]|view <tool-name>|cache [status|refresh|clear|mode]|ptc]"
    )


def test_command_discovery_includes_rename_alias() -> None:
    index = render_commands_index_markdown()
    detail = render_command_detail_markdown("rename")

    assert "- `/rename`" in index
    assert detail is not None
    assert "Shortcut for /session title" in detail
    assert "`/rename <text>`" in detail


def test_command_discovery_includes_resume_alias() -> None:
    index = render_commands_index_markdown()
    detail = render_command_detail_markdown("resume")

    assert "- `/resume`" in index
    assert detail is not None
    assert "Shortcut for /session resume" in detail
    assert "`/resume [session-id|number]`" in detail
    assert "`/resume 1`" in detail
