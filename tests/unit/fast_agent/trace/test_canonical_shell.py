"""Canonical facts from the shell dispatch, not the requested name or printed output."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams

from fast_agent import trace
from fast_agent.tools.invocation_context import programmatic_tool_call
from fast_agent.types import PromptMessageExtended
from tests.unit.fast_agent.tools.test_shell_runtime import _ManagedShellEnvironment, _runtime

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.tools.shell_runtime import ShellRuntime

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


async def _dispatch(
    tmp_path: Path, runtime: ShellRuntime, *calls: tuple[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    output = tmp_path / "shell.atif.jsonl"
    try:
        async with trace.capture_run(output, exclude_tool_errors=True):
            for index, (name, args) in enumerate(calls):
                cid = f"call-{index}"
                params = CallToolRequestParams(name=name, arguments=args)
                trace.model_returned(
                    PromptMessageExtended(
                        role="assistant",
                        content=[],
                        tool_calls={cid: CallToolRequest(params=params)},
                    )
                )
                with trace.action(cid, name, local=True) as receive:
                    receive(await runtime.call_tool(name, args, tool_use_id=cid))
    finally:
        await runtime.close()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    return [a for row in rows if row["type"] == "step" for a in row["step"].get("actions", [])]


async def test_freeform_uses_dispatched_command_and_actual_failure(tmp_path: Path) -> None:
    env = _ManagedShellEnvironment()
    env.stdout = "process exit code was 0\n"
    env.exit_code = 7
    env.release.set()
    runtime = _runtime(
        shell_environment=env, tool_profile="freeform_shell", model_shell_tool_name="terminal"
    )
    raw = '# @shell: {"workdir":"subdir", "timeout":42}\ncat missing.txt'
    [action] = await _dispatch(tmp_path, runtime, ("terminal", {"input": raw}))

    [request] = env.requests
    assert action["arguments"] == {"input": raw}
    assert action["canonical"] == {
        "type": "shell_command",
        "shell_command": {
            "command": "cat missing.txt",
            "cwd": "/workspace/subdir",
            "timeout_sec": 42,
            "exit_code": 7,
        },
    }
    assert request.command == "cat missing.txt"
    assert request.cwd == "/workspace/subdir"


async def test_timeout_cannot_supply_an_exit_code(tmp_path: Path) -> None:
    env = _ManagedShellEnvironment()
    runtime = _runtime(shell_environment=env, tool_profile="luna_exec")
    [action] = await _dispatch(tmp_path, runtime, ("exec", {"command": "job", "timeout": 1}))

    assert env.cancelled
    assert action["canonical"]["shell_command"] == {
        "command": "job",
        "cwd": "/workspace",
        "timeout_sec": 1,
    }


@pytest.mark.skipif(os.name != "posix", reason="durable local processes require POSIX")
async def test_durable_background_exit_has_handle_and_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("fast_agent.tools.shell_runtime.BACKGROUND_LAUNCH_SETTLE_SECONDS", 5)
    root = tmp_path / "processes"
    runtime = _runtime(
        working_directory=tmp_path, durable_process_root=root, tool_profile="minimal_process"
    )
    [action] = await _dispatch(
        tmp_path, runtime, ("bash", {"command": "exit 0", "run_in_background": True})
    )

    command = action["canonical"]["shell_command"]
    assert command["command"] == "exit 0"
    assert command["cwd"] == str(tmp_path)
    assert command["exit_code"] == 0
    assert (root / command["task_id"]).is_dir()


async def test_yield_is_not_a_timeout_and_lifecycle_uses_live_handle(tmp_path: Path) -> None:
    env = _ManagedShellEnvironment()
    runtime = _runtime(
        shell_environment=env,
        tool_profile="luna_exec",
        foreground_yield_seconds=0.001,
        foreground_auto_await_max_seconds=0,
        process_poll_max_wait_seconds=30,
    )
    handle = {"process_id": "process-1"}
    actions = await _dispatch(
        tmp_path,
        runtime,
        ("exec", {"command": "worker"}),
        ("process", {"action": "status", **handle}),
        ("process", {"action": "read_output", **handle}),
        ("process", {"action": "stop", **handle}),
        ("process", {"wait_sec": 400, **handle}),
        ("process", {"action": "list"}),
    )

    command, status, read, stop, wait, listing = [a["canonical"] for a in actions]
    assert command["shell_command"] == {
        "command": "worker",
        "cwd": "/workspace",
        "task_id": "process-1",
    }
    assert status["task_status"]["wait"] is False
    assert read["task_status"] == {"task_id": "process-1", "wait": False}
    assert stop["task_stop"] == {"task_id": "process-1"}
    assert wait["task_status"] == {"task_id": "process-1", "wait": True, "wait_timeout_sec": 30}
    assert listing["task_list"]["include_completed"] is True


async def test_checked_command_collects_exit_from_internal_poll(tmp_path: Path) -> None:
    env = _ManagedShellEnvironment()
    env.release.set()
    runtime = _runtime(
        shell_environment=env,
        tool_profile="native",
        foreground_yield_seconds=0,
        foreground_auto_await_max_seconds=0,
    )
    with programmatic_tool_call("call-0"):
        [action] = await _dispatch(
            tmp_path, runtime, ("execute", {"command": "run", "check": True})
        )

    assert action["canonical"] == {
        "type": "shell_command",
        "shell_command": {"command": "run", "cwd": "/workspace", "exit_code": 0},
    }


async def test_rejected_or_unknown_operations_have_no_canonical_facts(tmp_path: Path) -> None:
    env = _ManagedShellEnvironment()
    runtime = _runtime(shell_environment=env, tool_profile="luna_exec")
    actions = await _dispatch(
        tmp_path,
        runtime,
        ("exec", {"command": "run", "timeout": 1, "background": True}),
        ("shell", {"command": "run"}),
        ("process", {"action": "send_input", "process_id": "process-1"}),
        ("process", {"action": "stop", "process_id": "missing"}),
        ("poll_process", {"wait_sec": 5}),
    )

    assert not env.requests
    assert len(actions) == 5
    assert all("canonical" not in action for action in actions)
