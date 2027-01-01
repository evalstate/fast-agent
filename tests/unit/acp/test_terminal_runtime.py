"""Unit tests for ACPTerminalRuntime."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from mcp_types import TextContent

from fast_agent.acp.terminal_runtime import ACPTerminalRuntime
from fast_agent.constants import DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT
from fast_agent.mcp.tool_execution_handler import NoOpToolExecutionHandler
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mcp_types import CallToolResult


class RecordingConnection:
    """Simple async connection that records requests and returns preset responses."""

    def __init__(self, responses: Sequence[dict | Exception]):
        self._responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    async def send_request(self, method: str, params: dict | None = None) -> dict:
        self.calls.append((method, params or {}))
        if not self._responses:
            return {}
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class RecordingToolHandler(NoOpToolExecutionHandler):
    def __init__(self) -> None:
        self.starts: list[tuple[str, str, dict | None, str | None]] = []
        self.completes: list[tuple[str, bool, list[Any] | None, str | None]] = []
        self.ensured: list[tuple[str, str, str, dict | None]] = []
        self.denials: list[tuple[str, str, str | None, str]] = []

    async def ensure_tool_call_exists(
        self,
        tool_use_id: str,
        tool_name: str,
        server_name: str,
        arguments: dict | None = None,
    ) -> str:
        self.ensured.append((tool_use_id, tool_name, server_name, arguments))
        return "tool-call-1"

    async def on_tool_start(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict | None,
        tool_use_id: str | None = None,
    ) -> str:
        self.starts.append((tool_name, server_name, arguments, tool_use_id))
        return "tool-call-1"

    async def on_tool_complete(
        self,
        tool_call_id: str,
        success: bool,
        content: list[Any] | None,
        error: str | None,
    ) -> None:
        self.completes.append((tool_call_id, success, content, error))

    async def on_tool_permission_denied(
        self,
        tool_name: str,
        server_name: str,
        tool_use_id: str | None,
        error: str | None = None,
    ) -> None:
        self.denials.append((tool_name, server_name, tool_use_id, error or ""))


class DenyingPermissionHandler:
    async def check_permission(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
    ) -> ToolPermissionResult:
        del tool_name, server_name, arguments, tool_use_id
        return ToolPermissionResult(allowed=False, error_message="terminal denied")


def build_runtime(
    responses: Sequence[dict | Exception],
    session_id: str = "test-session",
    default_limit: int | None = None,
    tool_handler: RecordingToolHandler | None = None,
    permission_handler: Any | None = None,
    session_cwd: str | None = None,
):
    """Create a runtime wired to a recording connection."""
    conn = RecordingConnection(responses)
    runtime = ACPTerminalRuntime(
        connection=SimpleNamespace(_conn=conn),
        session_id=session_id,
        activation_reason="test",
        timeout_seconds=90,
        tool_handler=tool_handler,
        default_output_byte_limit=default_limit
        if default_limit is not None
        else DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT,
        permission_handler=permission_handler,
        session_cwd=session_cwd,
    )
    return runtime, conn


def assert_shell_wrapped(create_params: dict[str, Any], command: str) -> None:
    if os.name == "nt":
        expected_shell = os.environ.get("COMSPEC", "cmd.exe").strip() or "cmd.exe"
        assert create_params["command"] == expected_shell
        assert create_params["args"] == ["/d", "/s", "/c", command]
    else:
        assert create_params["command"] == "/bin/sh"
        assert create_params["args"] == ["-lc", command]


def success_responses(output: str = "ok", terminal_id: str = "terminal-1") -> list[dict]:
    """Responses for terminal/create, wait_for_exit, output and release."""
    return [
        {"terminalId": terminal_id},
        {"exitCode": 0, "signal": None},
        {"output": output, "truncated": False, "exitCode": 0},
        {},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["default", "relative", "absolute"])
async def test_session_cwd_is_identical_in_permission_and_terminal_create(
    tmp_path: Path, kind: str
) -> None:
    session = tmp_path / "session"
    arguments = {"command": 'echo "$PWD"'}
    expected = session
    if kind == "relative":
        arguments["cwd"] = "./link/../nested"
        expected = session / "link" / ".." / "nested"
    elif kind == "absolute":
        expected = tmp_path / "outside"
        arguments["cwd"] = str(expected)
    permission = AsyncMock()
    permission.check_permission.return_value = ToolPermissionResult.allow()
    runtime, conn = build_runtime(
        success_responses(), session_cwd=str(session), permission_handler=permission
    )

    result = await runtime.execute(arguments)

    assert result.is_error is False
    payload = permission.check_permission.await_args.kwargs["arguments"]
    assert payload == {**arguments, "cwd": str(expected)}
    method, params = conn.calls[0]
    assert method == "terminal/create"
    assert params["cwd"] == str(expected)
    assert_shell_wrapped(params, arguments["command"])


async def create_params_for(arguments: dict[str, Any], **build_kwargs: Any) -> dict[str, Any]:
    """Execute ``arguments`` and return the terminal/create request params."""
    runtime, conn = build_runtime(responses=success_responses(), **build_kwargs)

    await runtime.execute(arguments)

    method, create_params = conn.calls[0]
    assert method == "terminal/create"
    return create_params


@pytest.mark.asyncio
async def test_env_parameter_transformation_from_object():
    """Test that env parameter is transformed from object to array format."""
    create_params = await create_params_for(
        {
            "command": "env",
            "env": {
                "PATH": "/usr/local/bin",
                "HOME": "/home/testuser",
                "CUSTOM_VAR": "test123",
            },
        }
    )

    assert create_params["env"] == [
        {"name": "PATH", "value": "/usr/local/bin"},
        {"name": "HOME", "value": "/home/testuser"},
        {"name": "CUSTOM_VAR", "value": "test123"},
    ]


@pytest.mark.asyncio
async def test_env_parameter_array_is_canonicalized():
    """Test that env parameter in array format is normalized before forwarding."""
    create_params = await create_params_for(
        {
            "command": "env",
            "env": [
                {"name": "PATH", "value": "/usr/local/bin", "extra": "ignored"},
                {"name": "HOME", "value": "/home/testuser"},
            ],
        }
    )

    assert create_params["env"] == [
        {"name": "PATH", "value": "/usr/local/bin"},
        {"name": "HOME", "value": "/home/testuser"},
    ]


@pytest.mark.asyncio
async def test_optional_parameters_passed_correctly():
    """Test that all optional parameters are passed to terminal/create."""
    create_params = await create_params_for(
        {
            "command": "ls",
            "args": ["-la", "/tmp"],
            "env": {"DEBUG": "true"},
            "cwd": "/home/testuser",
            "outputByteLimit": 10000,
        }
    )

    assert create_params["command"] == "ls"
    assert create_params["args"] == ["-la", "/tmp"]
    assert create_params["env"] == [{"name": "DEBUG", "value": "true"}]
    assert create_params["cwd"] == "/home/testuser"
    assert create_params["outputByteLimit"] == 10000


@pytest.mark.asyncio
async def test_cwd_parameter_is_trimmed() -> None:
    create_params = await create_params_for({"command": "pwd", "cwd": "  /home/testuser  "})

    assert create_params["cwd"] == "/home/testuser"


_NO_SINGLE_QUOTES = pytest.mark.skipif(os.name == "nt", reason="cmd.exe has no single quotes")
_NO_BACKSLASH_ESCAPES = pytest.mark.skipif(
    os.name == "nt", reason="cmd.exe has no backslash escapes"
)


@pytest.mark.parametrize(
    ("arguments", "expected_command", "expected_args"),
    [
        pytest.param({"command": "git status --short"}, "git", ["status", "--short"], id="split"),
        pytest.param(
            {"command": "git\tstatus  --short"}, "git", ["status", "--short"], id="split_ws"
        ),
        pytest.param(
            {"command": "/tmp/my tool", "args": []}, "/tmp/my tool", None, id="empty_args"
        ),
        pytest.param(
            {"command": 'python -c "print(1)"'}, "python", ["-c", "print(1)"], id="quoted_parens"
        ),
        pytest.param(
            {"command": 'python -c "print(1)\nprint(2)"'},
            "python",
            ["-c", "print(1)\nprint(2)"],
            id="quoted_newline",
        ),
        pytest.param({"command": "echo a#b"}, "echo", ["a#b"], id="hash_in_word"),
        pytest.param(
            {"command": "curl https://example.com/p#frag"},
            "curl",
            ["https://example.com/p#frag"],
            id="hash_in_url",
        ),
        pytest.param({"command": 'echo "#"'}, "echo", ["#"], id="hash_double_quoted"),
        pytest.param(
            {"command": "echo '#'"},
            "echo",
            ["#"],
            id="hash_single_quoted",
            marks=_NO_SINGLE_QUOTES,
        ),
        pytest.param(
            {"command": "echo \\#"},
            "echo",
            ["#"],
            id="hash_backslash_escaped",
            marks=_NO_BACKSLASH_ESCAPES,
        ),
        pytest.param({"command": "echo", "args": ["$HOME"]}, "echo", ["$HOME"], id="args_var"),
        pytest.param(
            {"command": "echo", "args": ["first\nsecond"]},
            "echo",
            ["first\nsecond"],
            id="args_newline",
        ),
    ],
)
@pytest.mark.asyncio
async def test_structured_command_without_shell_wrapper(
    arguments: dict[str, Any], expected_command: str, expected_args: list[str] | None
) -> None:
    """Plain commands (and explicit args) are sent as structured command + args."""
    create_params = await create_params_for(arguments)

    assert create_params["command"] == expected_command
    assert create_params.get("args") == expected_args


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(
            'grep -R "Provider.AZURE\\|max_completion_tokens\\|max_tokens" -n src/fast_agent'
            " | head -n 80",
            id="grep_pipeline",
        ),
        "echo one && echo two",
        "echo $HOME",
        "ls *.py",
        "cd /tmp",
        "export FOO=bar",
        "FOO=bar python script.py",
        "echo `pwd`",
        "echo $(pwd)",
        "ls ~/work",
        "sleep 1 &",
        "echo primary || echo fallback",
        "touch build.log # ci-marker",
        "# just a comment",
        "printf first\nprintf second",
    ],
)
@pytest.mark.asyncio
async def test_common_shell_syntax_uses_shell_wrapper(command: str) -> None:
    create_params = await create_params_for({"command": command})

    assert_shell_wrapped(create_params, command)


@pytest.mark.parametrize(
    ("default_limit", "arguments", "expected_limit"),
    [
        (None, {"command": "echo default"}, DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT),
        (12345, {"command": "echo custom"}, 12345),
        (
            None,
            {"command": "echo default", "outputByteLimit": True},
            DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT,
        ),
    ],
    ids=["default_when_missing", "custom_default_overrides_baseline", "boolean_falls_back"],
)
@pytest.mark.asyncio
async def test_output_byte_limit(
    default_limit: int | None, arguments: dict[str, Any], expected_limit: int
) -> None:
    create_params = await create_params_for(arguments, default_limit=default_limit)

    assert create_params["outputByteLimit"] == expected_limit


_MISSING_COMMAND = "Error: 'command' argument is required and must be a string"


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        pytest.param(None, "Error: arguments must be a dict", id="non_dict"),
        pytest.param({}, _MISSING_COMMAND, id="missing_command"),
        pytest.param({"command": "   "}, _MISSING_COMMAND, id="blank_command"),
        pytest.param(
            {"command": "echo", "args": "abc"},
            "Error: 'args' argument must be a list of strings",
            id="invalid_args",
        ),
        pytest.param(
            {"command": "env", "env": {"RETRIES": 3}},
            "Error: 'env' argument must contain string keys and values",
            id="invalid_env",
        ),
        pytest.param(
            {"command": "env", "env": ""},
            "Error: 'env' argument must be an object with string keys and values",
            id="empty_string_env",
        ),
        pytest.param(
            {"command": "pwd", "cwd": 123},
            "Error: 'cwd' argument must be a string",
            id="invalid_cwd",
        ),
        pytest.param(
            {"command": "pwd", "cwd": "   "},
            "Error: 'cwd' argument must be a non-empty string",
            id="blank_cwd",
        ),
    ],
)
@pytest.mark.asyncio
async def test_execute_rejects_invalid_arguments_before_terminal_create(
    arguments: Any, error: str
) -> None:
    tool_handler = RecordingToolHandler()
    runtime, conn = build_runtime(responses=[], tool_handler=tool_handler)

    result = await runtime.execute(arguments)

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == error
    assert conn.calls == []
    assert tool_handler.starts == []
    assert tool_handler.completes == []


@pytest.mark.asyncio
async def test_permission_denial_notifies_tool_progress() -> None:
    tool_handler = RecordingToolHandler()
    runtime, conn = build_runtime(
        responses=[],
        tool_handler=tool_handler,
        permission_handler=DenyingPermissionHandler(),
    )

    result = await runtime.execute({"command": "echo denied"}, tool_use_id="llm-tool-1")

    assert result.is_error is True
    assert conn.calls == []
    assert tool_handler.starts == []
    assert tool_handler.completes == []
    assert tool_handler.ensured == [
        (
            "llm-tool-1",
            "execute",
            "acp_terminal",
            {"command": "echo denied"},
        )
    ]
    assert tool_handler.denials == [("execute", "acp_terminal", "llm-tool-1", "terminal denied")]


@pytest.mark.asyncio
async def test_truncated_output_includes_limit_context() -> None:
    custom_limit = 12000
    runtime, _ = build_runtime(
        responses=[
            {"terminalId": "terminal-truncated"},
            {"exitCode": 0, "signal": None},
            {"output": "partial output", "truncated": True, "exitCode": 0},
            {},
        ],
        default_limit=custom_limit,
    )

    result = await runtime.execute({"command": "echo test"})

    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    text = result.content[0].text
    assert "[Output truncated by ACP terminal outputByteLimit" in text
    assert "12000 bytes" in text


@pytest.mark.asyncio
async def test_malformed_terminal_output_is_normalized() -> None:
    runtime, _ = build_runtime(
        responses=[
            {"terminalId": "terminal-malformed-output"},
            {"exitCode": 0, "signal": None},
            {"output": None, "truncated": True, "exitCode": 0},
            {},
        ],
        default_limit=8192,
    )

    result = await runtime.execute({"command": "echo test"})

    assert result.is_error is False
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    text = result.content[0].text
    assert "[Output truncated by ACP terminal outputByteLimit" in text
    assert "8192 bytes" in text
    assert text.endswith("[Exit code: 0]")


@pytest.mark.asyncio
async def test_string_truncated_flag_is_not_treated_as_true() -> None:
    runtime, _ = build_runtime(
        responses=[
            {"terminalId": "terminal-string-truncated"},
            {"exitCode": 0, "signal": None},
            {"output": "complete output", "truncated": "false", "exitCode": 0},
            {},
        ]
    )

    result = await runtime.execute({"command": "echo test"})

    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    text = result.content[0].text
    assert "[Output truncated by ACP terminal outputByteLimit" not in text
    assert text == "complete output\n\n[Exit code: 0]"


@pytest.mark.asyncio
async def test_missing_terminal_id_completes_tool_progress() -> None:
    tool_handler = RecordingToolHandler()
    runtime, conn = build_runtime(
        responses=[{}],
        tool_handler=tool_handler,
    )

    result = await runtime.execute({"command": "echo test"}, tool_use_id="llm-tool-1")

    assert result.is_error is True
    assert [method for method, _params in conn.calls] == ["terminal/create"]
    assert tool_handler.starts == [
        ("execute", "acp_terminal", {"command": "echo test"}, "llm-tool-1")
    ]
    assert tool_handler.completes == [
        (
            "tool-call-1",
            False,
            None,
            "Error: Client did not return terminal ID",
        )
    ]


@pytest.mark.asyncio
async def test_session_id_in_all_terminal_requests():
    """Test that sessionId IS included in all terminal method parameters (per ACP spec)."""
    runtime, conn = build_runtime(
        responses=success_responses(),
        session_id="test-session-123",
    )

    await runtime.execute({"command": "echo test"})

    # Verify sessionId IS in all terminal method parameters (per ACP spec)
    # The ACP specification requires sessionId in all terminal methods
    expected_calls = [
        ("terminal/create", True),
        ("terminal/wait_for_exit", True),
        ("terminal/output", True),
        ("terminal/release", True),
    ]

    assert len(conn.calls) == 4

    for (expected_method, should_have_session), (method_name, params) in zip(
        expected_calls, conn.calls, strict=True
    ):
        assert method_name == expected_method
        if should_have_session:
            assert "sessionId" in params
            assert params["sessionId"] == "test-session-123"


class HangingExitConnection(RecordingConnection):
    """Hold wait_for_exit open and optionally stall one cleanup request."""

    def __init__(self, stall: str | None = None) -> None:
        super().__init__([])
        self.stall = stall
        self.waiting = asyncio.Event()
        self.stalled = asyncio.Event()
        self.resume = asyncio.Event()
        self.released = asyncio.Event()

    async def send_request(self, method: str, params: dict | None = None) -> dict:
        await super().send_request(method, params)
        if method == "terminal/create":
            return {"terminalId": "terminal-1"}
        if method == "terminal/wait_for_exit":
            self.waiting.set()
            await asyncio.Event().wait()
        if method == self.stall:
            self.stalled.set()
            await self.resume.wait()
        elif method == "terminal/kill" and self.stall is None:
            raise RuntimeError("kill failed")
        if method == "terminal/release":
            self.released.set()
        return {}


async def cancel_running_terminal(conn: HangingExitConnection) -> asyncio.Task[CallToolResult]:
    runtime = ACPTerminalRuntime(
        connection=SimpleNamespace(_conn=conn),
        session_id="test-session",
        activation_reason="test",
    )
    task = asyncio.create_task(runtime.execute({"command": "sleep 60"}))
    await asyncio.wait_for(conn.waiting.wait(), timeout=2)
    task.cancel()
    return task


@pytest.mark.asyncio
@pytest.mark.parametrize("stall", [None, "terminal/kill", "terminal/release"])
async def test_cancel_kills_and_releases_terminal(
    stall: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("fast_agent.acp.terminal_runtime._CLEANUP_TIMEOUT_SECONDS", 0.05)
    conn = HangingExitConnection(stall)
    task = await cancel_running_terminal(conn)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)

    expected_params = {"sessionId": "test-session", "terminalId": "terminal-1"}
    assert conn.calls[2:] == [
        ("terminal/kill", expected_params),
        ("terminal/release", expected_params),
    ]
    if stall != "terminal/release":
        assert conn.released.is_set()


@pytest.mark.asyncio
async def test_second_cancel_does_not_interrupt_terminal_cleanup() -> None:
    conn = HangingExitConnection("terminal/kill")
    task = await cancel_running_terminal(conn)
    await asyncio.wait_for(conn.stalled.wait(), timeout=2)
    task.cancel()
    conn.resume.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    await asyncio.wait_for(conn.released.wait(), timeout=2)
    assert [method for method, _ in conn.calls[2:]] == ["terminal/kill", "terminal/release"]


@pytest.mark.asyncio
@pytest.mark.parametrize("timed_out", [False, True])
async def test_cancel_during_completion_does_not_touch_released_terminal(
    timed_out: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler = RecordingToolHandler()
    monkeypatch.setattr(handler, "on_tool_complete", AsyncMock(side_effect=asyncio.CancelledError))
    responses: Sequence[dict | Exception] = success_responses()
    if timed_out:
        responses = [{"terminalId": "terminal-1"}, TimeoutError(), {}, {"output": "partial"}, {}]
    runtime, conn = build_runtime(responses, tool_handler=handler)

    with pytest.raises(asyncio.CancelledError):
        await runtime.execute({"command": "echo test"})

    assert [method for method, _ in conn.calls] == [
        "terminal/create",
        "terminal/wait_for_exit",
        *(["terminal/kill"] if timed_out else []),
        "terminal/output",
        "terminal/release",
    ]


@pytest.mark.asyncio
async def test_timeout_preserves_partial_output_when_kill_fails() -> None:
    runtime, conn = build_runtime(
        [
            {"terminalId": "terminal-1"},
            TimeoutError(),
            RuntimeError("kill failed"),
            {"output": "partial"},
            {},
        ]
    )
    result = await runtime.execute({"command": "echo test"})
    assert result.is_error
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "Command timed out after 90s\n\nOutput so far:\npartial"
    assert [method for method, _ in conn.calls[2:]] == [
        "terminal/kill",
        "terminal/output",
        "terminal/release",
    ]


@pytest.mark.asyncio
async def test_execute_clamps_output_byte_limit_to_default_cap() -> None:
    create_params = await create_params_for(
        {
            "command": "echo hi",
            "outputByteLimit": 10_000_000_000,
        }
    )

    assert create_params["outputByteLimit"] == DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT
