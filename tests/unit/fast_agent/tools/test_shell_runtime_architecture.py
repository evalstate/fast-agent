"""Architecture, runtime-annotation, and standalone collaborator tests for shell runtime."""

import ast
import asyncio
import inspect
import logging
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import get_type_hints

import pytest
from mcp_types import CallToolResult, TextContent

from fast_agent.config import LoggerSettings, Settings, ShellSettings, ToolDisplaySettings
from fast_agent.mcp.tool_result_metadata import tool_result_display_metadata
from fast_agent.tools import (
    shell_display,
    shell_durable_bridge,
    shell_polling,
    shell_runtime,
)
from fast_agent.tools.execution_environment import (
    ShellExecution,
    ShellExecutionCallbacks,
    ShellExecutionRequest,
    ShellExecutionResult,
    ShellRuntimeInfo,
)
from fast_agent.tools.local_shell_executor import LocalShellExecutor
from fast_agent.tools.shell_display import ShellDisplayController
from fast_agent.tools.shell_durable_bridge import DurableProcessBridge
from fast_agent.tools.shell_output import ShellOutputBuffer
from fast_agent.tools.shell_polling import (
    compute_poll_wait_step,
    finalize_poll_result,
)
from fast_agent.tools.shell_process import process_result, process_result_metadata
from fast_agent.tools.shell_tool_definitions import MinimalProcessReadOutputArguments
from fast_agent.ui import console
from fast_agent.ui.console_display import ConsoleDisplay
from fast_agent.ui.progress_display import progress_display
from fast_agent.ui.shell_output_truncation import SHELL_OUTPUT_TRUNCATION_MARKER


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return modules


def _foreign_private_attributes(tree: ast.AST) -> list[str]:
    return [
        f"{ast.unparse(node.value)}.{node.attr}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr.startswith("_")
        and not (node.attr.startswith("__") and node.attr.endswith("__"))
        and not (isinstance(node.value, ast.Name) and node.value.id == "self")
    ]


def test_collaborators_enforce_one_way_dependencies_and_zero_foreign_reach_ins() -> None:
    collaborators = {
        "shell_display": shell_display,
        "shell_durable_bridge": shell_durable_bridge,
        "shell_polling": shell_polling,
    }
    parsed: dict[str, ast.AST] = {}
    imports_by_name: dict[str, set[str]] = {}

    for label, module in collaborators.items():
        assert module.__file__ is not None
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        parsed[label] = tree
        imported = _imported_modules(tree)
        imports_by_name[label] = imported

        assert "fast_agent.tools.shell_runtime" not in imported
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        assert "ShellRuntime" not in names
        assert _foreign_private_attributes(tree) == []

    # Leaf modules do not import sibling collaborators (strict DAG).
    assert "fast_agent.tools.shell_durable_bridge" not in imports_by_name["shell_display"]
    assert "fast_agent.tools.shell_polling" not in imports_by_name["shell_display"]
    assert "fast_agent.tools.shell_durable_bridge" not in imports_by_name["shell_polling"]
    assert "fast_agent.tools.shell_display" not in imports_by_name["shell_polling"]
    assert "fast_agent.tools.shell_display" not in imports_by_name["shell_durable_bridge"]


def test_runtime_type_hints_and_cold_imports_resolve_cleanly() -> None:
    for module in (shell_polling, shell_display, shell_durable_bridge, shell_runtime):
        for _, obj in vars(module).items():
            if getattr(obj, "__module__", None) != module.__name__:
                continue
            if inspect.isfunction(obj):
                get_type_hints(obj)
            elif inspect.isclass(obj):
                get_type_hints(obj)
                for _, member in inspect.getmembers(obj):
                    if inspect.isfunction(member):
                        get_type_hints(member)
                    elif isinstance(member, property) and member.fget is not None:
                        get_type_hints(member.fget)

    cold = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import fast_agent.tools.shell_polling; "
                "import fast_agent.tools.shell_display; "
                "import fast_agent.tools.shell_durable_bridge; "
                "import fast_agent.tools.shell_runtime; "
                "assert 'anthropic' not in sys.modules; "
                "assert 'openai' not in sys.modules; "
                "assert 'fast_agent.agents.mcp_agent' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert cold.returncode == 0, cold.stderr


def test_shell_display_controller_renders_head_tail_and_truncation_standalone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    printed: list[tuple[str, str | None]] = []

    def record_print(*args: object, style: str | None = None, **kwargs: object) -> None:
        del kwargs
        printed.append((str(args[0]) if args else "", style))

    monkeypatch.setattr(console.console, "print", record_print)
    config = Settings(
        logger=LoggerSettings(tool_display=ToolDisplaySettings(results="all")),
        shell_execution=ShellSettings(output_display_lines=3, show_bash=True),
    )
    controller = ShellDisplayController(config=config)
    display_state = controller.build_state(
        defer_display_to_tool_result=False,
        display_line_limit=controller.output_display_lines,
    )
    output_state = ShellOutputBuffer(output_byte_limit=20, output_byte_limit_requested=True)

    for index in range(1, 6):
        controller.record_stream_output(
            f"line-{index}\n",
            style=None,
            output_state=output_state,
            display_state=display_state,
            is_stderr=False,
        )

    result = CallToolResult(is_error=False, content=[TextContent(type="text", text="done")])
    finalized = controller.finalize_result(
        result,
        shell_result=ShellExecutionResult(stdout="", stderr="", exit_code=0),
        output_state=output_state,
        display_state=display_state,
        tool_use_id="call-1",
        show_tool_call_id=False,
        defer_display_to_tool_result=False,
    )

    texts = [item[0] for item in printed]
    styles = [item[1] for item in printed]
    assert "line-1" in texts
    assert SHELL_OUTPUT_TRUNCATION_MARKER in texts
    assert "line-5" in texts
    assert "black on blue" in styles

    display_meta = tool_result_display_metadata(finalized)
    assert display_meta is not None
    assert display_meta["suppress_display"] is True
    assert display_meta["exit_code"] == 0
    assert display_meta["output_line_count"] == 5


def test_zero_output_display_lines_suppresses_live_truncation_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    printed: list[str] = []
    monkeypatch.setattr(
        console.console,
        "print",
        lambda *args, **kwargs: printed.append(str(args[0]) if args else ""),
    )
    config = Settings(
        logger=LoggerSettings(tool_display=ToolDisplaySettings(results="all")),
        shell_execution=ShellSettings(output_display_lines=0, show_bash=True),
    )
    controller = ShellDisplayController(config=config)
    display_state = controller.build_state(
        defer_display_to_tool_result=False,
        display_line_limit=controller.output_display_lines,
    )
    output_state = ShellOutputBuffer(output_byte_limit=16, output_byte_limit_requested=True)

    controller.record_stream_output(
        "0123456789abcdef_overflow\n",
        style=None,
        output_state=output_state,
        display_state=display_state,
        is_stderr=False,
    )

    assert output_state.output_truncated is True
    assert output_state.truncation_notice_printed is True
    assert printed == []


class _FailingSpawnEnvironment:
    @property
    def cwd(self) -> str:
        return "/tmp"

    async def open(self) -> None:
        return None

    def runtime_info(self) -> ShellRuntimeInfo:
        return ShellRuntimeInfo(name="bash", kind="docker", provider="test")

    async def execute(
        self,
        request: ShellExecutionRequest,
        *,
        callbacks: ShellExecutionCallbacks | None = None,
    ) -> ShellExecution:
        del request, callbacks
        raise OSError("spawn failed")

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_spawn_failure_skips_running_process_display_finalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    printed: list[str] = []
    running_status_calls: list[dict[str, object]] = []
    monkeypatch.setattr(progress_display, "paused", lambda *a, **k: nullcontext())
    monkeypatch.setattr(
        console.console,
        "print",
        lambda *args, **kwargs: printed.append(" ".join(str(arg) for arg in args)),
    )
    monkeypatch.setattr(
        ConsoleDisplay,
        "show_managed_process_status",
        lambda self, **kwargs: running_status_calls.append(kwargs),
    )
    runtime = shell_runtime.ShellRuntime(
        activation_reason="test",
        logger=logging.getLogger("test.spawn_failure_display"),
        shell_environment=_FailingSpawnEnvironment(),
    )

    live_result = await runtime.execute(
        {"command": "boom"},
        defer_display_to_tool_result=False,
    )
    assert live_result.is_error is True
    assert printed == []
    assert running_status_calls == []
    assert tool_result_display_metadata(live_result) == {"output_line_count": 0}

    deferred_result = await runtime.execute(
        {"command": "boom"},
        defer_display_to_tool_result=True,
    )
    assert deferred_result.is_error is True
    assert tool_result_display_metadata(deferred_result) == {"output_line_count": 0}


def test_shared_poll_primitives_preserve_debounce_and_deadline_overshoot_contracts() -> None:
    # Pending output below debounce threshold waits only for remaining debounce window.
    waiting = compute_poll_wait_step(
        now=10.0,
        deadline=20.0,
        wake_on_output=True,
        pending_output=True,
        seconds_since_last_output=0.1,
        debounce_seconds=0.5,
    )
    assert waiting.woke_on_output is False
    assert waiting.timeout == pytest.approx(0.4)

    # Settled output wakes immediately.
    settled = compute_poll_wait_step(
        now=10.0,
        deadline=20.0,
        wake_on_output=True,
        pending_output=True,
        seconds_since_last_output=0.5,
        debounce_seconds=0.5,
    )
    assert settled.woke_on_output is True
    assert settled.timeout is None

    result = process_result(
        "process_id: process-1",
        is_error=False,
        metadata={"process_id": "process-1", "process_status": "running"},
    )
    reason = finalize_poll_result(
        result,
        is_running=True,
        output_wake=False,
        waited=True,
        wait_sec=2,
        wake_on_output=True,
        poll_elapsed_seconds=2.25,
        output_bytes=12,
        output_lines=1,
        seconds_since_last_output=0.2,
        output_observed=True,
    )
    assert reason == "deadline"
    metadata = process_result_metadata(result)
    assert metadata is not None
    assert metadata["process_yield_reason"] == "deadline"
    assert metadata["poll_deadline_overshoot_seconds"] == pytest.approx(0.25)
    assert isinstance(result.content[0], TextContent)
    assert "output_activity: 1 lines / 12 bytes since last poll;" in result.content[0].text


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="durable local processes require POSIX")
async def test_durable_process_bridge_operates_standalone(tmp_path: Path) -> None:
    logger = logging.getLogger("test.durable_bridge_standalone")
    executor = LocalShellExecutor(logger=logger, working_directory=tmp_path)
    bridge = DurableProcessBridge(
        durable_process_root=tmp_path / "durable",
        local_executor_enabled=True,
        logger=logger,
        output_retention_byte_limit=64 * 1024,
        session_id_provider=lambda: "session-standalone",
    )
    assert bridge.available is True
    lock = asyncio.Lock()

    snapshot = await bridge.start(
        executor=executor,
        lock=lock,
        active_managed_count=lambda: 0,
        command="printf 'alpha\n'; printf 'beta\n' >&2",
        cwd=tmp_path,
        output_byte_limit=4096,
        agent_name="standalone-agent",
    )
    process_id = snapshot.spec.process_id
    assert bridge.is_attached(process_id) is True

    assert bridge.store is not None
    await asyncio.to_thread(bridge.store.wait, process_id, timeout_seconds=5)

    first_poll = await bridge.poll(
        process_id,
        wait_sec=0,
        wake_on_output=True,
        debounce_seconds=0.1,
        running_output_byte_limit=None,
    )
    first_meta = process_result_metadata(first_poll)
    assert first_meta is not None
    assert first_meta["process_status"] == "completed"
    assert first_meta["process_yield_reason"] == "completion"
    assert first_meta["output_bytes_since_last_poll"] > 0

    second_poll = await bridge.poll(
        process_id,
        wait_sec=0,
        wake_on_output=True,
        debounce_seconds=0.1,
        running_output_byte_limit=None,
    )
    second_meta = process_result_metadata(second_poll)
    assert second_meta is not None
    assert second_meta["output_bytes_since_last_poll"] == 0

    streams = await bridge.take_sandbox_output(process_id)
    assert streams.stdout == "alpha\n"
    assert streams.stderr == "beta\n"
    assert streams.truncated is False

    read_back = await bridge.read_output(
        MinimalProcessReadOutputArguments(
            action="read_output",
            process_id=process_id,
            offset=0,
            limit=1024,
            query="alpha",
        ),
        default_output_byte_limit=4096,
    )
    read_meta = process_result_metadata(read_back)
    assert read_meta is not None
    assert read_meta["output_match_count"] == 1
