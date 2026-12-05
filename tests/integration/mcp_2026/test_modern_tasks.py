"""End-to-end integration tests for the SEP-2663 MCP Tasks client against the Tasks Playground."""

from __future__ import annotations

import asyncio
import json
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest
from mcp_types import ElicitRequestURLParams, ElicitResult, TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import MCPClientSettings, MCPServerSettings, MCPSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp.tasks_manager import use_interactive_task_detach, use_mcp_task_call_mode
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.session.hydrator import SessionHydrator
from fast_agent.session.snapshot import SessionAgentSnapshot, _capture_mcp_tasks
from fast_agent.tools.tasks_tool import TASKS_TOOL_NAME, execute_tasks_tool

if TYPE_CHECKING:
    from collections.abc import Iterator

PLAYGROUND_DIR = Path(__file__).resolve().parents[3] / "examples" / "mcp" / "tasks" / "playground"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def playground_server() -> Iterator[str]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PLAYGROUND_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    deadline = time.monotonic() + 20.0
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise RuntimeError(
                    f"Playground failed to start (code={proc.returncode}):\n"
                    f"{out.decode(errors='replace')}\n{err.decode(errors='replace')}"
                )
            try:
                resp = httpx.get(f"{base_url}/health", timeout=1.0)
                if resp.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.15)
        else:
            raise TimeoutError("Timed out waiting for playground server")
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _new_room() -> str:
    return f"test-{secrets.token_hex(6)}"


def _build_context(
    mcp_url: str,
    *,
    foreground_timeout_seconds: float = 30.0,
) -> Context:
    settings = Settings(
        mcp=MCPSettings(
            client=MCPClientSettings(
                auto_sampling=True,
                task_foreground_timeout_seconds=foreground_timeout_seconds,
            ),
            servers={
                "playground": MCPServerSettings(
                    name="playground",
                    transport="http",
                    url=mcp_url,
                    protocol_mode="modern",
                )
            },
        )
    )
    registry = ServerRegistry(config=settings)
    return Context(config=settings, server_registry=registry)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fast_task_tool_error_and_rpc_error_no_replay(playground_server: str) -> None:
    room = _new_room()
    ctx = _build_context(f"{playground_server}/r/{room}/mcp", foreground_timeout_seconds=10.0)
    agg = MCPAggregator(
        server_names=["playground"],
        connection_persistence=True,
        context=ctx,
    )
    async with agg:
        assert await agg.supports_tasks("playground") is True
        assert "playground" in agg.tasks_capable_servers()

        # 1. Fast run_job finishes in foreground with validated CallToolResult
        fast_res = await agg.call_tool(
            "playground__run_job",
            {
                "name": "fast-job",
                "steps": 2,
                "step_ms": 100,
                "mode": "task",
                "poll_interval_ms": 100,
            },
        )
        assert fast_res.is_error is not True
        assert isinstance(fast_res.content[0], TextContent)
        assert "fast-job" in fast_res.content[0].text

        # 2. tool_error -> completed task with is_error=True
        tool_err = await agg.call_tool(
            "playground__run_job",
            {
                "name": "bad-tool",
                "steps": 1,
                "step_ms": 100,
                "mode": "task",
                "fail_mode": "tool_error",
                "poll_interval_ms": 100,
            },
        )
        assert tool_err.is_error is True

        # 3. rpc_error -> failed task converted to is_error=True with ZERO tool replay!
        before_count = agg._server_stats["playground"].call_counts["tools/call"]
        rpc_err = await agg.call_tool(
            "playground__run_job",
            {
                "name": "bad-rpc",
                "steps": 1,
                "step_ms": 100,
                "mode": "task",
                "fail_mode": "rpc_error",
                "poll_interval_ms": 100,
            },
        )
        assert rpc_err.is_error is True
        after_count = agg._server_stats["playground"].call_counts["tools/call"]
        assert after_count == before_count + 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_slow_task_detaches_with_opaque_handle_and_wakes_background_wake(
    playground_server: str,
) -> None:
    room = _new_room()
    ctx = _build_context(f"{playground_server}/r/{room}/mcp", foreground_timeout_seconds=0.2)
    agg = MCPAggregator(
        server_names=["playground"],
        connection_persistence=True,
        context=ctx,
    )
    async with agg:
        with use_interactive_task_detach(agg):
            detached = await agg.call_tool(
                "playground__run_job",
                {
                    "name": "slow-job",
                    "steps": 4,
                    "step_ms": 250,
                    "mode": "task",
                    "poll_interval_ms": 150,
                },
            )
        assert detached.is_error is not True
        assert isinstance(detached.content[0], TextContent)
        payload = json.loads(detached.content[0].text)
        assert payload["status"] == "detached"
        handle = payload["task_id"]
        assert handle.startswith("task-")
        # Server's raw bearer tsk_... ID must NEVER leak into model-facing text
        assert "tsk_" not in detached.content[0].text

        # Background wake fires when the slow job finishes!
        await asyncio.wait_for(agg.background_wake.wait_for_wake(), timeout=10.0)
        messages = agg.background_wake.take_wake_messages()
        assert len(messages) == 1
        assert isinstance(messages[0].content[0], TextContent)
        wake_text = messages[0].content[0].text
        assert handle in wake_text
        assert "tsk_" not in wake_text
        assert "slow-job" in wake_text


@pytest.mark.integration
@pytest.mark.asyncio
async def test_foreground_and_detached_input_required_fulfillment(
    playground_server: str,
) -> None:
    room = _new_room()
    ctx = _build_context(f"{playground_server}/r/{room}/mcp", foreground_timeout_seconds=10.0)
    elicit_calls: list[str] = []

    async def _elicit_handler(context: Any, params: Any) -> ElicitResult:
        del context
        if isinstance(params, ElicitRequestURLParams):
            elicit_calls.append("url")
            async with httpx.AsyncClient() as http:
                await http.post(
                    str(params.url),
                    data={"decision": "approve", "note": "approved in test"},
                    timeout=5.0,
                )
            return ElicitResult(action="accept")
        elicit_calls.append("form")
        return ElicitResult(
            action="accept",
            content={"confirm": True, "approved": True, "reason": "go live"},
        )

    agg = MCPAggregator(
        server_names=["playground"],
        connection_persistence=True,
        context=ctx,
        config=AgentConfig(
            name="ops",
            instruction="test",
            servers=["playground"],
            elicitation_handler=_elicit_handler,
        ),
    )
    async with agg:
        # 1. Foreground deploy_release with form approval completes directly
        res = await agg.call_tool(
            "playground__deploy_release",
            {
                "service": "billing",
                "environment": "staging",
                "approval_mode": "form",
                "poll_interval_ms": 150,
            },
        )
        assert res.is_error is not True
        assert isinstance(res.content[0], TextContent)
        assert "billing" in res.content[0].text
        assert "form" in elicit_calls

        # 2. Detached open_manual_task transitioning to input_required in background
        assert ctx.config is not None and ctx.config.mcp is not None
        ctx.config.mcp.client.task_foreground_timeout_seconds = 0.2
        elicit_before = len(elicit_calls)

        with use_interactive_task_detach(agg):
            manual = await agg.call_tool(
                "playground__open_manual_task",
                {"title": "manual-approval", "poll_interval_ms": 150},
            )
        assert manual.is_error is not True
        assert isinstance(manual.content[0], TextContent)
        handle = json.loads(manual.content[0].text)["task_id"]
        entry = agg.tasks.require_entry(handle)
        remote_id = entry.remote_task_id

        # Advance the manual task to input_required (form) via the playground REST API
        async with httpx.AsyncClient() as http:
            step_resp = await http.post(
                f"{playground_server}/r/{room}/api/tasks/{remote_id}/action",
                json={"action": "input_form", "message": "Need manual sign-off"},
                timeout=5.0,
            )
            step_resp.raise_for_status()

        # Background poller wakes WITHOUT calling _elicit_handler!
        await asyncio.wait_for(agg.background_wake.wait_for_wake(), timeout=10.0)
        assert len(elicit_calls) == elicit_before
        wake_msgs = agg.background_wake.take_wake_messages()
        assert len(wake_msgs) == 1
        assert isinstance(wake_msgs[0].content[0], TextContent)
        assert "requires foreground client input" in wake_msgs[0].content[0].text
        assert remote_id not in wake_msgs[0].content[0].text

        # Now fulfill via foreground tasks(action="wait") AND complete it via REST API
        async def _complete_soon() -> None:
            for _ in range(40):
                if len(elicit_calls) > elicit_before:
                    break
                await asyncio.sleep(0.05)
            async with httpx.AsyncClient() as http:
                await http.post(
                    f"{playground_server}/r/{room}/api/tasks/{remote_id}/action",
                    json={"action": "complete", "message": "All signed off"},
                    timeout=5.0,
                )

        completer_task = asyncio.create_task(_complete_soon())
        try:
            waited = await execute_tasks_tool(
                agg, {"action": "wait", "task_id": handle, "wait_sec": 10.0}
            )
        finally:
            await completer_task

        assert waited.is_error is not True
        assert len(elicit_calls) == elicit_before + 1
        assert isinstance(waited.content[0], TextContent)
        waited_payload = json.loads(waited.content[0].text)
        assert waited_payload["status"] == "completed"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_ptc_wait_until_terminal_and_session_hydration_across_restart(
    playground_server: str,
) -> None:
    room = _new_room()
    ctx1 = _build_context(f"{playground_server}/r/{room}/mcp", foreground_timeout_seconds=0.2)
    agent1 = McpAgent(
        config=AgentConfig(name="worker", instruction="test", servers=["playground"]),
        context=ctx1,
    )
    async with agent1:
        # 1. Built-in tasks tool is exposed on McpAgent
        tools_res = await agent1.list_tools()
        assert any(t.name == TASKS_TOOL_NAME for t in tools_res.tools)

        with use_interactive_task_detach(agent1.aggregator):
            # 2. In PTC wait_until_terminal mode, slow task does NOT detach even inside interactive detach!
            with use_mcp_task_call_mode("wait_until_terminal"):
                ptc_res = await agent1.call_tool(
                    "playground__run_job",
                    {
                        "name": "ptc-job",
                        "steps": 3,
                        "step_ms": 150,
                        "mode": "task",
                        "poll_interval_ms": 100,
                    },
                )
            assert ptc_res.is_error is not True
            assert isinstance(ptc_res.content[0], TextContent)
            assert "ptc-job" in ptc_res.content[0].text

            # 3. Detach a slow task, snapshot it, and hydrate it into a brand-new McpAgent!
            detached = await agent1.call_tool(
                "playground__run_job",
                {
                    "name": "resume-job",
                    "steps": 5,
                    "step_ms": 250,
                    "mode": "task",
                    "poll_interval_ms": 150,
                },
            )
        assert isinstance(detached.content[0], TextContent)
        handle = json.loads(detached.content[0].text)["task_id"]
        captured = _capture_mcp_tasks(cast("Any", agent1))
        assert len(captured) == 1
        assert captured[0].handle == handle

    # Simulated restart: hydrate into fresh agent2 and watch it wake on completion!
    ctx2 = _build_context(f"{playground_server}/r/{room}/mcp", foreground_timeout_seconds=0.2)
    agent2 = McpAgent(
        config=AgentConfig(name="worker", instruction="test", servers=["playground"]),
        context=ctx2,
    )
    async with agent2:
        hydrator = SessionHydrator()
        warnings: list[Any] = []
        notices: list[str] = []
        await hydrator._restore_mcp_tasks(
            cast("Any", agent2),
            "worker",
            SessionAgentSnapshot(mcp_tasks=captured),
            warnings,
            notices,
        )
        assert warnings == []
        assert notices == ["Restored 1 MCP task (1 wake-enabled)."]

        await asyncio.wait_for(agent2.background_wake.wait_for_wake(), timeout=10.0)
        wake_msgs = agent2.background_wake.take_wake_messages()
        assert len(wake_msgs) == 1
        assert isinstance(wake_msgs[0].content[0], TextContent)
        assert handle in wake_msgs[0].content[0].text
        assert "resume-job" in wake_msgs[0].content[0].text


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_creation_tasks_get_auth_error_never_replays_tools_call(
    playground_server: str,
) -> None:
    from mcp.shared.exceptions import MCPError

    room = _new_room()
    ctx = _build_context(f"{playground_server}/r/{room}/mcp", foreground_timeout_seconds=5.0)
    agg = MCPAggregator(
        server_names=["playground"],
        connection_persistence=True,
        context=ctx,
    )
    async with agg:
        assert agg._persistent_connection_manager is not None
        server_conn = agg._persistent_connection_manager.running_servers["playground"]
        client = server_conn.client
        assert client is not None
        real_session = client.session
        original_send = real_session.send_request

        wire_tools_call_count = 0
        injected_get_error = False

        async def _counting_send(request: Any, result_type: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal wire_tools_call_count, injected_get_error
            method = getattr(request, "method", None)
            if method == "tools/call":
                wire_tools_call_count += 1
            elif method == "tasks/get" and not injected_get_error:
                injected_get_error = True
                raise MCPError(-32001, "401 Unauthorized on tasks/get")
            return await original_send(request, result_type, *args, **kwargs)

        real_session.send_request = _counting_send  # type: ignore[method-assign]
        try:
            with use_interactive_task_detach(agg):
                detached = await agg.call_tool(
                    "playground__run_job",
                    {
                        "name": "no-replay-job",
                        "steps": 2,
                        "step_ms": 150,
                        "mode": "task",
                        "poll_interval_ms": 100,
                    },
                )
            # Server-side tools/call MUST have been submitted strictly ONCE!
            assert wire_tools_call_count == 1
            assert injected_get_error is True
            assert detached.is_error is not True
            assert isinstance(detached.content[0], TextContent)
            payload = json.loads(detached.content[0].text)
            assert payload["status"] == "detached"
            assert "401 Unauthorized" in payload["last_error"]
            handle = payload["task_id"]

            # Follow-up tasks(action='wait') safely polls tasks/get and completes!
            waited = await execute_tasks_tool(
                agg, {"action": "wait", "task_id": handle, "wait_sec": 10.0}
            )
            assert waited.is_error is not True
            assert wire_tools_call_count == 1
            assert isinstance(waited.content[0], TextContent)
            waited_payload = json.loads(waited.content[0].text)
            assert waited_payload["status"] == "completed"
            assert "no-replay-job" in (waited_payload["result"]["text"] or "")
        finally:
            real_session.send_request = original_send  # type: ignore[method-assign]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_wait_to_terminal_url_approval_shown_during_task_with_default_handler(
    playground_server: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.ui.console_display import ConsoleDisplay

    room = _new_room()
    ctx = _build_context(f"{playground_server}/r/{room}/mcp", foreground_timeout_seconds=10.0)
    shown: list[str] = []
    approvals: list[asyncio.Task[None]] = []

    async def _approve(url: str) -> None:
        async with httpx.AsyncClient() as http:
            await http.post(url, data={"decision": "approve", "note": "ok"}, timeout=5.0)

    def _show(self: ConsoleDisplay, message: str, url: str, **kwargs: Any) -> None:
        del self, message, kwargs
        # The human sees the link while the call is still waiting, then approves in a browser.
        shown.append(url)
        approvals.append(asyncio.get_running_loop().create_task(_approve(url)))

    monkeypatch.setattr(ConsoleDisplay, "show_url_elicitation", _show)
    agg = MCPAggregator(
        server_names=["playground"],
        connection_persistence=True,
        context=ctx,
        config=AgentConfig(name="ops", instruction="test", servers=["playground"]),
    )
    async with agg:
        with use_mcp_task_call_mode("wait_until_terminal"):
            res = await asyncio.wait_for(
                agg.call_tool(
                    "playground__deploy_release",
                    {
                        "service": "billing",
                        "environment": "staging",
                        "approval_mode": "url",
                        "poll_interval_ms": 150,
                    },
                ),
                timeout=15.0,
            )
        await asyncio.gather(*approvals)
    assert len(shown) == 1
    assert res.is_error is not True
    assert isinstance(res.content[0], TextContent)
    assert "billing" in res.content[0].text
