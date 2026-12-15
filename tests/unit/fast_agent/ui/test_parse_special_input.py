import shlex

import pytest

from fast_agent.commands.mcp_command_intents import ToolsCacheQuery
from fast_agent.ui.command_payloads import (
    A2ACommand,
    CommandError,
    HistoryReviewCommand,
    HistoryRewindCommand,
    HistoryViewCommand,
    HistoryWebClearCommand,
    LoadHistoryCommand,
    McpAttachCommand,
    McpCacheCommand,
    McpConnectCommand,
    McpDisconnectCommand,
    McpListCommand,
    McpReconnectCommand,
    ModelFastCommand,
    ModelManagerCommand,
    ModelReasoningCommand,
    ModelStatusCommand,
    ModelSwitchCommand,
    ModelTaskBudgetCommand,
    ModelVerbosityCommand,
    ModelWebFetchCommand,
    ModelWebSearchCommand,
    ModelXSearchCommand,
    PacksCommand,
    PluginsCommand,
    SaveHistoryCommand,
    ShowMcpStatusCommand,
    SubagentsCommand,
    TasksCommand,
    UnknownCommand,
    WarmCommand,
)
from fast_agent.ui.enhanced_prompt import parse_special_input


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("/a2a", A2ACommand(action="status", argument=None), id="default-status"),
        pytest.param(
            "/a2a status remote", A2ACommand(action="status", argument="remote"), id="status-target"
        ),
        pytest.param(
            "/tasks status task-1", TasksCommand(argument="status task-1"), id="tasks-command"
        ),
        pytest.param(
            "/a2a tasks remote", A2ACommand(action="tasks", argument="remote"), id="tasks-target"
        ),
        pytest.param(
            "/a2a connect http://127.0.0.1:41241 --transport JSONRPC",
            A2ACommand(action="connect", argument="http://127.0.0.1:41241 --transport JSONRPC"),
            id="connect-transport",
        ),
        pytest.param(
            "/a2a connect http://127.0.0.1:41241 --oauth",
            A2ACommand(action="connect", argument="http://127.0.0.1:41241 --oauth"),
            id="connect-oauth",
        ),
        pytest.param(
            "/a2a transport remote",
            A2ACommand(action="transport", argument="remote"),
            id="transport-target",
        ),
        pytest.param(
            "/a2a wat remote",
            A2ACommand(action="wat", argument="remote", error="Unknown /a2a action: wat"),
            id="unknown-action",
        ),
    ],
)
def test_parse_a2a_commands(text: str, expected: A2ACommand) -> None:
    assert parse_special_input(text) == expected


@pytest.mark.parametrize(
    "text",
    ["/a2a help", "/a2a ?", "/a2a -h", "/a2a --help", "/a2a commands"],
)
def test_parse_a2a_help_variants(text: str) -> None:
    result = parse_special_input(text)
    assert isinstance(result, A2ACommand)
    assert result.error is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("/packs", PacksCommand(action="list", argument=None), id="packs-default"),
        pytest.param(
            "/packs update all --force",
            PacksCommand(action="update", argument="all --force"),
            id="packs-update",
        ),
        pytest.param(
            "/packs readme alpha",
            PacksCommand(action="readme", argument="alpha"),
            id="packs-readme",
        ),
        pytest.param("/cards", UnknownCommand(command="/cards"), id="cards-removed"),
        pytest.param(
            "/plugins", PluginsCommand(action="list", argument=None), id="plugins-default"
        ),
        pytest.param(
            "/plugins update all --force",
            PluginsCommand(action="update", argument="all --force"),
            id="plugins-update",
        ),
    ],
)
def test_parse_packs_and_plugins_commands(text: str, expected: object) -> None:
    assert parse_special_input(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("/history webclear", HistoryWebClearCommand(agent=None), id="webclear"),
        pytest.param(
            "/history webclear analyst",
            HistoryWebClearCommand(agent="analyst"),
            id="webclear-agent",
        ),
        pytest.param(
            "/history detail 3", HistoryReviewCommand(turn_index=3, error=None), id="detail-turn"
        ),
        pytest.param("/history 3", HistoryReviewCommand(turn_index=3, error=None), id="bare-turn"),
        pytest.param(
            "/history detail",
            HistoryReviewCommand(turn_index=None, error="Turn number required for /history detail"),
            id="detail-missing-turn",
        ),
        pytest.param(
            "/history review",
            HistoryReviewCommand(turn_index=None, error=None, action="review"),
            id="review-default",
        ),
        pytest.param(
            "/history review 3",
            HistoryReviewCommand(turn_index=3, error=None, action="review"),
            id="review-turn",
        ),
        pytest.param(
            "/history rewind",
            HistoryRewindCommand(turn_index=None, error="Turn number required for /history rewind"),
            id="rewind-missing-turn",
        ),
        pytest.param(
            '/history "detail"',
            HistoryViewCommand(agent="detail", view="overview"),
            id="quoted-reserved-agent-name",
        ),
        pytest.param(
            '/history load "my history.json"',
            LoadHistoryCommand(filename="my history.json", error=None),
            id="quoted-load",
        ),
        pytest.param(
            '/history show "agent name"',
            HistoryViewCommand(agent="agent name", view="table"),
            id="quoted-show",
        ),
        pytest.param(
            '/history detail "5"',
            HistoryReviewCommand(turn_index=5, error=None),
            id="quoted-detail",
        ),
        pytest.param(
            '/load "my history.json"',
            LoadHistoryCommand(filename="my history.json", error=None),
            id="load-alias-quoted",
        ),
        pytest.param(
            '/save "my history.json"',
            SaveHistoryCommand(filename="my history.json"),
            id="save-alias-quoted",
        ),
    ],
)
def test_parse_history_commands(text: str, expected: object) -> None:
    assert parse_special_input(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("/model", ModelStatusCommand(), id="default-status"),
        pytest.param(
            "/model status typo",
            CommandError(message="Invalid /model arguments: Usage: /model status"),
            id="status-rejects-args",
        ),
        pytest.param("/model reasoning high", ModelReasoningCommand(value="high"), id="reasoning"),
        pytest.param("/model verbosity low", ModelVerbosityCommand(value="low"), id="verbosity"),
        pytest.param(
            "/model task_budget 128k", ModelTaskBudgetCommand(value="128k"), id="task-budget"
        ),
        pytest.param("/model fast on", ModelFastCommand(value="on"), id="fast-on"),
        pytest.param("/model fast flex", ModelFastCommand(value="flex"), id="fast-flex"),
        pytest.param("/fast status", ModelFastCommand(value="status"), id="fast-alias"),
        pytest.param("/model web_search on", ModelWebSearchCommand(value="on"), id="web-search"),
        pytest.param("/model x_search on", ModelXSearchCommand(value="on"), id="x-search"),
        pytest.param(
            "/model web_fetch default", ModelWebFetchCommand(value="default"), id="web-fetch"
        ),
        pytest.param(
            "/model switch gpt-5-mini", ModelSwitchCommand(value="gpt-5-mini"), id="switch"
        ),
        pytest.param(
            "/model doctor", ModelManagerCommand(action="doctor", argument=None), id="doctor"
        ),
        pytest.param(
            "/model catalog anthropic --all",
            ModelManagerCommand(action="catalog", argument="anthropic --all"),
            id="catalog",
        ),
        pytest.param(
            "/model references set $system.fast claude-haiku-4-5 --target env --dry-run",
            ModelManagerCommand(
                action="references",
                argument="set $system.fast claude-haiku-4-5 --target env --dry-run",
            ),
            id="references-set",
        ),
        pytest.param(
            "/models doctor", UnknownCommand(command="/models doctor"), id="models-removed"
        ),
    ],
)
def test_parse_model_commands(text: str, expected: object) -> None:
    assert parse_special_input(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("/subagents", SubagentsCommand(action="list"), id="default-list"),
        *[
            pytest.param(
                f"/subagents {action}", SubagentsCommand(action=action), id=f"action-{action}"
            )
            for action in ("list", "status", "on", "off", "toggle", "help")
        ],
        pytest.param(
            "/subagents wat",
            SubagentsCommand(action="unknown", error="Unknown /subagents action: wat"),
            id="unknown-action",
        ),
        pytest.param(
            "/subagents status extra",
            SubagentsCommand(
                action="unknown",
                error="Usage: /subagents [list|status|on|off|toggle|help]",
            ),
            id="extra-arg",
        ),
    ],
)
def test_parse_subagents_commands(text: str, expected: SubagentsCommand) -> None:
    assert parse_special_input(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/warm", WarmCommand()),
        ("/warm 45", WarmCommand(minutes=45)),
        ("/warm off", WarmCommand(action="off")),
        ("/warm STATUS", WarmCommand(action="status")),
        ("/warm ping", WarmCommand(action="ping")),
        ("/warm PING", WarmCommand(action="ping")),
    ],
)
def test_parse_warm_commands(text: str, expected: WarmCommand) -> None:
    assert parse_special_input(text) == expected


@pytest.mark.parametrize("text", ["/warm 0", "/warm 2000", "/warm soon", "/warm 5 off"])
def test_parse_warm_rejects_unusable_arguments(text: str) -> None:
    result = parse_special_input(text)
    assert isinstance(result, WarmCommand)
    assert result.error is not None


@pytest.mark.parametrize("arguments", ["unknown", "mode invalid", "clear a b", 'clear ""'])
def test_mcp_cache_rejects_invalid_controls(arguments: str) -> None:
    result = parse_special_input(f"/mcp cache {arguments}")
    assert isinstance(result, CommandError)
    assert result.message.startswith("Usage: /mcp cache")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("/mcp", ShowMcpStatusCommand(), id="default-status"),
        pytest.param("/mcpstatus", UnknownCommand(command="/mcpstatus"), id="mcpstatus-unknown"),
        pytest.param("/mcp list", McpListCommand(), id="list"),
        pytest.param("/mcp CACHE", McpCacheCommand(), id="cache"),
        pytest.param(
            "/mcp cache refresh", McpCacheCommand(ToolsCacheQuery("refresh")), id="cache-refresh"
        ),
        pytest.param(
            '/mcp cache clear "Docs"',
            McpCacheCommand(ToolsCacheQuery("clear", server_name="Docs")),
            id="cache-clear",
        ),
        pytest.param(
            "/mcp cache mode ttl docs",
            McpCacheCommand(ToolsCacheQuery("mode", mode="ttl", server_name="docs")),
            id="cache-mode",
        ),
        pytest.param("/MCP LIST", McpListCommand(), id="list-case-insensitive"),
        pytest.param("/mcp status", ShowMcpStatusCommand(), id="status"),
        pytest.param(
            "/mcp attach docs", McpAttachCommand(server_name="docs", error=None), id="attach"
        ),
        pytest.param(
            "/mcp list demo", CommandError(message="Usage: /mcp list"), id="list-extra-args"
        ),
        pytest.param(
            "/mcp disconnect local",
            McpDisconnectCommand(server_name="local", error=None),
            id="disconnect",
        ),
        pytest.param(
            "/MCP DISCONNECT local",
            McpDisconnectCommand(server_name="local", error=None),
            id="disconnect-case-insensitive",
        ),
        pytest.param(
            "/mcp disconnect local extra",
            McpDisconnectCommand(server_name=None, error="Usage: /mcp disconnect <server_name>"),
            id="disconnect-extra-args",
        ),
        pytest.param(
            '/mcp disconnect ""',
            McpDisconnectCommand(server_name=None, error="Usage: /mcp disconnect <server_name>"),
            id="disconnect-empty-name",
        ),
        pytest.param(
            "/mcp reconnect local",
            McpReconnectCommand(server_name="local", error=None),
            id="reconnect",
        ),
        pytest.param(
            "/mcp reconnect local extra",
            McpReconnectCommand(server_name=None, error="Usage: /mcp reconnect <server_name>"),
            id="reconnect-extra-args",
        ),
        pytest.param(
            '/mcp reconnect ""',
            McpReconnectCommand(server_name=None, error="Usage: /mcp reconnect <server_name>"),
            id="reconnect-empty-name",
        ),
        pytest.param(
            "/mcp frob target",
            UnknownCommand(command="/mcp frob target"),
            id="unknown-subcommand",
        ),
    ],
)
def test_parse_mcp_commands(text: str, expected: object) -> None:
    assert parse_special_input(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        pytest.param('/mcp list "unterminated', id="list-invalid-quoting"),
        pytest.param('/mcp frob "unterminated', id="unknown-subcommand-invalid-quoting"),
    ],
)
def test_parse_mcp_invalid_quoting_returns_command_error(text: str) -> None:
    result = parse_special_input(text)
    assert isinstance(result, CommandError)
    assert "Invalid arguments:" in result.message


def test_parse_mcp_connect_extracts_flags() -> None:
    result = parse_special_input(
        "/mcp connect --name docs --auth secret-token --timeout 7 --no-oauth --no-reconnect npx my-server"
    )
    assert isinstance(result, McpConnectCommand)
    assert result.server_name == "docs"
    assert result.auth_token == "secret-token"
    assert result.timeout_seconds == 7.0
    assert result.trigger_oauth is False
    assert result.reconnect_on_disconnect is False
    assert result.parsed_mode == "npx"
    assert result.error is None


def test_parse_mcp_connect_preserves_unresolved_auth_reference() -> None:
    result = parse_special_input("/mcp connect https://example.com/mcp --auth $DOCS_TOKEN")
    assert isinstance(result, McpConnectCommand)
    assert result.auth_token == "$DOCS_TOKEN"
    assert result.error is None


def test_parse_mcp_connect_preserves_quoted_target_arguments() -> None:
    result = parse_special_input('/mcp connect --name docs demo-server --root "My Folder"')
    assert isinstance(result, McpConnectCommand)
    assert shlex.split(result.target_text) == ["demo-server", "--root", "My Folder"]
    assert result.server_name == "docs"


def test_parse_mcp_connect_accepts_documented_trailing_npx_flags() -> None:
    result = parse_special_input("/mcp connect npx demo-server --name docs --timeout 7")
    assert isinstance(result, McpConnectCommand)
    assert result.server_name == "docs"
    assert result.timeout_seconds == 7.0
    assert result.request is not None
    assert result.request.target.args == ("demo-server",)


def test_parse_mcp_connect_preserves_quoted_windows_path() -> None:
    result = parse_special_input('/mcp connect "C:\\Program Files\\Tool\\tool.exe" --flag')
    assert isinstance(result, McpConnectCommand)
    assert result.request is not None
    assert result.request.target.command == "C:\\Program Files\\Tool\\tool.exe"
    assert result.request.target.args == ("--flag",)


def test_connect_alias_matches_mcp_connect() -> None:
    alias = parse_special_input('/connect --name docs demo-server --root "My Folder"')
    explicit = parse_special_input('/mcp connect --name docs demo-server --root "My Folder"')
    assert isinstance(alias, McpConnectCommand)
    assert isinstance(explicit, McpConnectCommand)
    assert alias.request is not None
    assert explicit.request is not None
    assert alias.request.target == explicit.request.target
    assert alias.request.options == explicit.request.options
    assert alias.resolve_configured_name is True
    assert explicit.resolve_configured_name is False


def test_connect_name_remains_unresolved_at_parse_time() -> None:
    result = parse_special_input("/connect docs")
    assert isinstance(result, McpConnectCommand)
    assert result.request is not None
    assert result.request.target.command == "docs"
    assert result.request.target.args == ()
    assert result.request.configured_name_candidate == "docs"


def test_connect_reserved_target_name_is_deferred_for_configured_resolution() -> None:
    result = parse_special_input("/connect npx")
    assert isinstance(result, McpConnectCommand)
    assert result.error is None
    assert result.request is not None
    assert result.request.configured_name_candidate == "npx"
    assert result.request.configured_name_parse_error == "Connection target is required"
