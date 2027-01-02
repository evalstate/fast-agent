from __future__ import annotations

import pytest

from fast_agent.ui.command_payloads import (
    AgentCommand,
    AttachCommand,
    CardCommand,
    CheckCommand,
    ClearSessionsCommand,
    CommandError,
    CommandPayload,
    CreateSessionCommand,
    ForkSessionCommand,
    HashAgentCommand,
    HistoryViewCommand,
    ListPromptsCommand,
    ListToolsCommand,
    LoadHistoryCommand,
    LoadPromptCommand,
    McpConnectCommand,
    PacksCommand,
    PinSessionCommand,
    ResumeSessionCommand,
    SaveHistoryCommand,
    ShellCommand,
    TitleSessionCommand,
    UnknownCommand,
)
from fast_agent.ui.prompt import parse_special_input
from fast_agent.ui.prompt import parser as prompt_parser

type ExpectedParseResult = str | CommandPayload | dict[str, object]


@pytest.mark.parametrize(
    ("raw_input", "expected"),
    [
        pytest.param(
            "/attach",
            AttachCommand(paths=(), clear=False, error=None),
            id="attach-open-prompt",
        ),
        pytest.param(
            '/attach "./report one.pdf" ../two.png',
            AttachCommand(paths=("./report one.pdf", "../two.png"), clear=False, error=None),
            id="attach-paths",
        ),
        pytest.param(
            "/attach CLEAR",
            AttachCommand(paths=(), clear=True, error=None),
            id="attach-clear",
        ),
        pytest.param(
            "/history analyst",
            HistoryViewCommand(agent="analyst"),
            id="history-bare-target",
        ),
        pytest.param(
            '/history "show"',
            HistoryViewCommand(agent="show"),
            id="history-quoted-subcommand-collision",
        ),
        pytest.param(
            "/history show analyst",
            HistoryViewCommand(agent="analyst", view="table"),
            id="history-show-target",
        ),
        pytest.param(
            "/history load",
            LoadHistoryCommand(
                filename=None,
                error="Filename required for /history load",
            ),
            id="history-load-missing-filename",
        ),
        pytest.param(
            '/prompt load "my prompt.md"',
            LoadPromptCommand(filename="my prompt.md", error=None),
            id="prompt-load-quoted-path",
        ),
        pytest.param(
            "/prompt Example.JSON",
            LoadPromptCommand(filename="Example.JSON", error=None),
            id="prompt-bare-uppercase-json-path",
        ),
        pytest.param(
            '/prompt load "unterminated',
            CommandError(message="Invalid /prompt arguments: No closing quotation"),
            id="prompt-load-unterminated-quote",
        ),
        pytest.param(
            '/card load "card.yml" --as-tool',
            CardCommand(
                action="load",
                source="card.yml",
                agent_name=None,
                as_tool=True,
                error=None,
            ),
            id="card-load-as-tool",
        ),
        pytest.param(
            "/agent tool remove alpha",
            AgentCommand(
                action="tool_remove",
                agent_name="alpha",
                error=None,
            ),
            id="agent-tool-remove",
        ),
        pytest.param(
            "/session new review",
            CreateSessionCommand(session_name="review"),
            id="session-new",
        ),
        pytest.param(
            "/session resume sess-123",
            ResumeSessionCommand(session_id="sess-123"),
            id="session-resume",
        ),
        pytest.param(
            '/session "resume" sess-123',
            ResumeSessionCommand(session_id="sess-123"),
            id="session-quoted-resume",
        ),
        pytest.param(
            '/resume "sess 123"',
            ResumeSessionCommand(session_id="sess 123"),
            id="resume-alias-quoted-id",
        ),
        pytest.param(
            "/resume sess 123",
            ResumeSessionCommand(session_id="sess 123"),
            id="resume-alias-unquoted-multi-token-id",
        ),
        pytest.param(
            "/session title Sprint Notes",
            TitleSessionCommand(title="Sprint Notes"),
            id="session-title",
        ),
        pytest.param(
            "/session title User's dashboard",
            TitleSessionCommand(title="User's dashboard"),
            id="session-title-apostrophe",
        ),
        pytest.param(
            "/session new User's dashboard",
            CreateSessionCommand(session_name="User's dashboard"),
            id="session-new-apostrophe",
        ),
        pytest.param(
            "/session pin User's dashboard",
            PinSessionCommand(title="User's dashboard"),
            id="session-pin-apostrophe",
        ),
        pytest.param(
            "/session fork User's dashboard",
            ForkSessionCommand(title="User's dashboard"),
            id="session-fork-apostrophe",
        ),
        pytest.param(
            "/rename Sprint Notes",
            TitleSessionCommand(title="Sprint Notes"),
            id="rename-alias",
        ),
        pytest.param(
            '/rename "Sprint Notes"',
            TitleSessionCommand(title="Sprint Notes"),
            id="rename-alias-quoted",
        ),
        pytest.param(
            "/rename User's dashboard",
            TitleSessionCommand(title="User's dashboard"),
            id="rename-alias-apostrophe",
        ),
        pytest.param(
            "/RENAME Sprint Notes",
            TitleSessionCommand(title="Sprint Notes"),
            id="rename-alias-uppercase",
        ),
        pytest.param(
            "/rename",
            TitleSessionCommand(title=""),
            id="rename-alias-empty",
        ),
        pytest.param(
            '/session title "unterminated',
            CommandError(message="Invalid /session arguments: No closing quotation"),
            id="session-title-unterminated",
        ),
        pytest.param(
            "/session fork forked run",
            ForkSessionCommand(title="forked run"),
            id="session-fork",
        ),
        pytest.param(
            "/session delete all",
            ClearSessionsCommand(target="all"),
            id="session-delete",
        ),
        pytest.param(
            "/save notes.md",
            SaveHistoryCommand(filename="notes.md"),
            id="save-alias",
        ),
        pytest.param(
            "/load",
            LoadHistoryCommand(filename=None, error="Filename required for /history load"),
            id="load-alias-missing-filename",
        ),
        pytest.param(
            "/packs registry",
            PacksCommand(action="registry", argument=None),
            id="packs-action",
        ),
        pytest.param(
            "/prompts",
            ListPromptsCommand(),
            id="prompts-list-alias",
        ),
        pytest.param(
            "/tools extra",
            ListToolsCommand(argument="extra"),
            id="tools-selects-named-schema",
        ),
        pytest.param(
            "/tools -- extra",
            ListToolsCommand(argument="-- extra"),
            id="tools-double-dash-selects-named-schema",
        ),
        pytest.param(
            "/tools summary",
            ListToolsCommand(argument="summary"),
            id="tools-explicit-summary",
        ),
        pytest.param(
            "/check models --for-model gpt-5",
            CheckCommand(argument="models --for-model gpt-5"),
            id="check-command",
        ),
        pytest.param(
            "/connect https://example.com/mcp",
            {
                "kind": "mcp_connect",
                "target_text": "https://example.com/mcp",
                "parsed_mode": "url",
                "server_name": None,
                "error": None,
            },
            id="connect-alias-url",
        ),
        pytest.param(
            "/connect @modelcontextprotocol/server-everything",
            {
                "kind": "mcp_connect",
                "target_text": "@modelcontextprotocol/server-everything",
                "parsed_mode": "npx",
                "server_name": None,
                "error": None,
            },
            id="connect-alias-npx-scoped-package",
        ),
        pytest.param(
            "/connect uvx demo-server",
            {
                "kind": "mcp_connect",
                "target_text": "uvx demo-server",
                "parsed_mode": "uvx",
                "server_name": None,
                "error": None,
            },
            id="connect-alias-uvx",
        ),
        pytest.param(
            "/connect python demo_server.py",
            {
                "kind": "mcp_connect",
                "target_text": "python demo_server.py",
                "parsed_mode": "stdio",
                "server_name": None,
                "error": None,
            },
            id="connect-alias-stdio",
        ),
        pytest.param(
            "#review hello world",
            HashAgentCommand(agent_name="review", message="hello world", quiet=False),
            id="hash-agent-with-message",
        ),
        pytest.param(
            "#review",
            HashAgentCommand(agent_name="review", message="", quiet=False),
            id="hash-agent-without-message",
        ),
        pytest.param(
            "##review hello world",
            HashAgentCommand(agent_name="review", message="hello world", quiet=True),
            id="hash-agent-quiet",
        ),
        pytest.param(
            "/does-not-exist",
            UnknownCommand(command="/does-not-exist"),
            id="unknown-command-fallback",
        ),
        pytest.param(
            "/   ",
            "",
            id="whitespace-only-slash",
        ),
        pytest.param(
            "   /   ",
            "",
            id="leading-whitespace-slash",
        ),
        pytest.param(
            "! pwd",
            ShellCommand(command="pwd", local=False, interactive=False),
            id="environment-shell-command",
        ),
        pytest.param(
            "!",
            ShellCommand(
                command=prompt_parser.default_shell_command(), local=False, interactive=True
            ),
            id="environment-interactive-shell",
        ),
        pytest.param(
            "!!",
            ShellCommand(
                command=prompt_parser.default_shell_command(), local=True, interactive=True
            ),
            id="local-interactive-shell",
        ),
        pytest.param(
            "!! pwd",
            ShellCommand(command="pwd", local=True, interactive=False),
            id="local-shell-command",
        ),
        pytest.param(
            "!!! pwd",
            ShellCommand(command="pwd", output_to_prompt=True),
            id="shell-output-to-prompt",
        ),
    ],
)
def test_parse_special_input_intent_contract(
    raw_input: str,
    expected: ExpectedParseResult,
) -> None:
    actual = parse_special_input(raw_input)
    if isinstance(expected, dict):
        assert isinstance(actual, McpConnectCommand)
        assert actual.kind == expected["kind"]
        assert actual.target_text == expected["target_text"]
        assert actual.parsed_mode == expected["parsed_mode"]
        assert actual.server_name == expected["server_name"]
        assert actual.error == expected["error"]
        return
    assert actual == expected


def test_parse_special_input_environment_command() -> None:
    from fast_agent.ui.command_payloads import EnvironmentCommand

    actual = parse_special_input("/environment")

    assert isinstance(actual, EnvironmentCommand)


@pytest.mark.parametrize("command", ["/process", "/processes"])
def test_parse_special_input_process_command(command: str) -> None:
    from fast_agent.ui.command_payloads import ProcessCommand

    actual = parse_special_input(command)

    assert isinstance(actual, ProcessCommand)
    assert actual.show_history is False
    assert actual.attach_process_id is None


@pytest.mark.parametrize(
    "command",
    ["/process --history", "/process history", "/processes --history"],
)
def test_parse_special_input_process_history_command(command: str) -> None:
    from fast_agent.ui.command_payloads import ProcessCommand

    actual = parse_special_input(command)

    assert isinstance(actual, ProcessCommand)
    assert actual.show_history is True
    assert actual.attach_process_id is None


def test_parse_special_input_process_attach_command() -> None:
    from fast_agent.ui.command_payloads import ProcessCommand

    actual = parse_special_input("/process attach process-0123456789abcdef0123456789abcdef")

    assert isinstance(actual, ProcessCommand)
    assert actual.attach_process_id == "process-0123456789abcdef0123456789abcdef"


@pytest.mark.parametrize("root", ["/process", "/processes"])
def test_parse_special_input_process_terminate_command(root: str) -> None:
    from fast_agent.ui.command_payloads import ProcessCommand

    actual = parse_special_input(f"{root} terminate process-0123456789abcdef0123456789abcdef")

    assert isinstance(actual, ProcessCommand)
    assert actual.terminate_process_id == "process-0123456789abcdef0123456789abcdef"


def test_parse_special_input_process_rejects_unknown_option() -> None:
    from fast_agent.ui.command_payloads import CommandError

    actual = parse_special_input("/process --all")

    assert isinstance(actual, CommandError)
    assert actual.message == (
        "Usage: /process [list|history|attach <process-id>|terminate <process-id>]"
    )


def test_parse_attach_uses_windows_aware_tokenization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fast_agent.utils.commandline.os.name", "nt")

    actual = parse_special_input(r'/attach C:\tmp\foo.txt "C:\Program Files\bar.txt"')

    assert actual == AttachCommand(
        paths=(r"C:\tmp\foo.txt", r"C:\Program Files\bar.txt"),
        clear=False,
        error=None,
    )


def test_parse_hash_agent_command_ignores_leading_whitespace() -> None:
    actual = parse_special_input("  ##review please check this")

    assert actual == HashAgentCommand(
        agent_name="review",
        message="please check this",
        quiet=True,
    )


@pytest.mark.parametrize(
    ("shortcut_input", "canonical_input"),
    [
        pytest.param("/rename Sprint Notes", "/session title Sprint Notes", id="rename-multi-word"),
        pytest.param('/rename "Sprint Notes"', '/session title "Sprint Notes"', id="rename-quoted"),
        pytest.param("/rename", "/session title", id="rename-empty"),
        pytest.param("/rename   ", "/session title   ", id="rename-whitespace"),
        pytest.param("/resume", "/session resume", id="resume-empty"),
        pytest.param("/resume   ", "/session resume   ", id="resume-whitespace"),
        pytest.param("/resume 1", "/session resume 1", id="resume-index"),
        pytest.param("/resume sess-123", "/session resume sess-123", id="resume-session-id"),
        pytest.param('/resume "sess 123"', '/session resume "sess 123"', id="resume-quoted-id"),
        pytest.param("/resume sess 123", "/session resume sess 123", id="resume-multi-token-id"),
    ],
)
def test_session_shortcut_matches_canonical_session_command(
    shortcut_input: str,
    canonical_input: str,
) -> None:
    assert parse_special_input(shortcut_input) == parse_special_input(canonical_input)
