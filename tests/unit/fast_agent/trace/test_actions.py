"""Execution receipts must survive partial batches and presentation failures."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from importlib.metadata import version
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams

from fast_agent import trace
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.config import Settings
from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.context import Context
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.trace.writer import journal_path
from fast_agent.types import PromptMessageExtended
from tests.unit.fast_agent.history.test_atif_reconstruction import _trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from pathlib import Path

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _agent(cls: type[ToolAgent], *tools: Callable[..., Any], ptc: bool = False) -> ToolAgent:
    return cls(
        AgentConfig("tools", model="passthrough", servers=[], skills=[], shell=False),
        tools=tools,
        context=Context(config=Settings(), ptc_enabled=ptc, ptc_search_forced=ptc),
    )


def _request(**calls: str) -> PromptMessageExtended:
    return PromptMessageExtended(
        role="assistant",
        content=[],
        tool_calls={
            cid: CallToolRequest(params=CallToolRequestParams(name=name, arguments={}))
            for cid, name in calls.items()
        },
    )


@asynccontextmanager
async def _turn(
    agent: ToolAgent, request: PromptMessageExtended, output: Path
) -> AsyncGenerator[None]:
    try:
        async with trace.capture_run(output, agent_name=agent.name):
            trace.model_returned(request)
            yield
    finally:
        await agent.shutdown()


def _events(output: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [json.loads(line) for line in journal_path(output).read_bytes().splitlines()]
    actions = [r["event"]["action"] for r in rows if "action" in r.get("event", {})]
    notes = [r["extension"]["data"] for r in rows if r["type"] == "extension"]
    return actions, notes


@pytest.mark.parametrize("cls", [ToolAgent, McpAgent])
async def test_partial_batch_has_live_receipt_before_cancellation(
    cls: type[ToolAgent], tmp_path: Path
) -> None:
    output = tmp_path / "partial.atif.jsonl"
    started = asyncio.Event()

    async def blocked() -> str:
        started.set()
        await asyncio.Future()
        return "never"

    async def quick() -> str:
        await started.wait()
        return "already-complete"

    agent = _agent(cls, blocked, quick)
    request = _request(first="blocked", second="quick")
    async with _turn(agent, request, output):
        batch = asyncio.create_task(agent.run_tools(request))
        try:
            async with asyncio.timeout(5):
                while (
                    not batch.done() and "already-complete" not in journal_path(output).read_text()
                ):
                    await asyncio.sleep(0.01)
            assert not batch.done()
            actions, _ = _events(output)
            first, second, result = actions
            assert "start_time" in first and "start_time" in second
            assert result["action_id"] == second["action_id"] != first["action_id"]
            assert "already-complete" in str(result["output"])
        finally:
            batch.cancel()
            with pytest.raises(asyncio.CancelledError):
                await batch

    final, notes = _events(output)
    assert final == actions  # No synthetic end time or result for the interrupted call.
    (interrupted,) = [n for n in notes if n["kind"] == "action.interrupted"]
    assert interrupted["action_id"] == first["action_id"]
    assert interrupted["status"] == "cancelled"
    assert output.read_text().count("already-complete") == 1


async def test_receipt_precedes_result_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read_value() -> str:
        return "saved-before-render"

    agent = _agent(ToolAgent, read_value)
    request = _request(call="read_value")
    output = tmp_path / "render.atif.jsonl"

    def fail_display(*args: object, **kwargs: object) -> None:
        raise RuntimeError("display detail")

    monkeypatch.setattr(agent.display, "show_tool_result", fail_display)
    async with _turn(agent, request, output):
        with pytest.raises(RuntimeError, match="display detail"):
            await agent.run_tools(request)

    actions, notes = _events(output)
    dispatch, result = actions
    assert result["action_id"] == dispatch["action_id"]
    assert "saved-before-render" in str(result["output"])
    assert not any(n["kind"] == "action.interrupted" for n in notes)
    assert "display detail" not in journal_path(output).read_text()


async def test_raised_dispatch_is_not_the_error_result_synthesized_by_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def local() -> str:
        return "unused"

    agent = _agent(McpAgent, local)
    output = tmp_path / "raised.atif.jsonl"
    request = _request(call="local")

    async def fail(*args: Any, **kwargs: Any) -> None:
        nonlocal now
        now = "2026-12-18T00:00:12+00:00"
        raise RuntimeError("private detail")

    now = "2026-12-18T00:00:00+00:00"
    monkeypatch.setattr("fast_agent.trace.runtime._now", lambda: now)
    monkeypatch.setattr(agent, "call_tool", fail)
    async with _turn(agent, request, output):
        result = await agent.run_tools(request)

    assert result.tool_results and result.tool_results["call"].is_error
    actions, notes = _events(output)
    dispatch, failure = actions
    assert failure["action_id"] == dispatch["action_id"]
    assert failure["end_time"] == now and failure["error"]["code"] == "tool_exception"
    assert "output" not in failure
    assert not any(n["kind"] == "action.interrupted" for n in notes)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    (step,) = [r["step"] for r in rows if r["type"] == "step"]
    assert step["end_time"] == now
    assert step["actions"][0]["errored"] and not step["actions"][0].get("output")
    assert "private detail" not in journal_path(output).read_text()


async def test_lost_remote_connection_does_not_claim_tool_completion(tmp_path: Path) -> None:
    output = tmp_path / "lost.atif.jsonl"
    async with trace.capture_run(output):
        trace.model_returned(_request(call="remote"))
        with pytest.raises(ConnectionError):
            with trace.action("call", "remote"):
                raise ConnectionError("private detail")

    actions, notes = _events(output)
    (dispatch,) = actions
    assert "end_time" not in dispatch
    (interrupted,) = [n for n in notes if n["kind"] == "action.interrupted"]
    assert interrupted["action_id"] == dispatch["action_id"]
    assert interrupted["status"] == "failed"
    assert "private detail" not in journal_path(output).read_text()


async def test_denied_or_unavailable_calls_do_not_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def restricted() -> str:
        pytest.fail("denied tool was executed")

    agent = _agent(ToolAgent, restricted)
    output = tmp_path / "review.atif.jsonl"
    request = _request(unknown="absent", denied="restricted")
    monkeypatch.setattr(
        agent, "_review_tool_calls", AsyncMock(return_value={"denied": "private detail"})
    )
    async with _turn(agent, request, output):
        result = await agent.run_tools(request)

    assert result.tool_results and all(r.is_error for r in result.tool_results.values())
    actions, notes = _events(output)
    assert not actions
    assert [(n["call_id"], n["reason"]) for n in notes if n["kind"] == "action.rejected"] == [
        ("unknown", "unavailable"),
        ("denied", "review"),
    ]
    assert "private detail" not in journal_path(output).read_text()


async def test_ptc_search_and_local_call_are_nested_not_extra_agent_steps(tmp_path: Path) -> None:
    def local(headers: dict[str, str]) -> str:
        assert headers.pop("Authorization") == "CANARY"
        return "nested-success"

    agent = _agent(McpAgent, local, ptc=True)
    output = tmp_path / "nested.atif.jsonl"
    request = _request(outer=PTC_TOOL_NAME)
    assert request.tool_calls
    request.tool_calls["outer"].params.request_state = "PRIVATE_STATE"
    # Construct the credential at runtime so it isn't part of the recorded program text.
    request.tool_calls["outer"].params.arguments = {
        "code": (
            "await search_tools(query='local')\n"
            "await local(headers={'Authorization': 'CAN' + 'ARY', 'Accept': 'text/plain'})"
        )
    }
    async with _turn(agent, request, output):
        result = await agent.run_tools(request)

    assert result.tool_results and not result.tool_results["outer"].is_error
    actions, notes = _events(output)
    dispatch, receipt = actions
    assert receipt["action_id"] == dispatch["action_id"]
    starts = [n for n in notes if n["kind"] == "action.dispatched"]
    ends = [n for n in notes if n["kind"] == "action.received"]
    assert "arguments" not in dispatch
    assert [n["name"] for n in starts] == ["search_tools", "local"]
    ledger = (result.tool_results["outer"].meta or {})[FAST_AGENT_PTC_CALLS]
    assert [n["provider_call_id"] for n in starts] == [c["id"] for c in ledger]
    assert starts[0]["arguments"] == ledger[0]["arguments"] == {"query": "local"}
    assert ledger[1]["arguments"]["headers"]["Authorization"] == "CANARY"
    assert starts[1]["arguments"] == {
        "headers": {"Authorization": "[redacted]", "Accept": "text/plain"}
    }
    for path in (journal_path(output), output):
        text = path.read_text()
        assert "CANARY" not in text and "PRIVATE_STATE" not in text
    assert all(n["parent_action_id"] == dispatch["action_id"] for n in starts)
    assert [n["action_id"] for n in starts] == [n["action_id"] for n in ends]
    assert "nested-success" in str(ends[1]["output"])
    steps = [json.loads(line) for line in output.read_bytes().splitlines()]
    assert sum(r["type"] == "step" for r in steps) == 1


async def test_ptc_failure_reconciles_with_v1_without_replaying_the_tool(tmp_path: Path) -> None:
    def lookup(dataset: str) -> str:
        raise ValueError(f"{dataset} moved; use new-name")

    agent = _agent(McpAgent, lookup, ptc=True)
    output = tmp_path / "diagnostic.atif.jsonl"
    request = _request(outer=PTC_TOOL_NAME)
    assert request.tool_calls
    request.tool_calls["outer"].params.arguments = {"code": "await lookup(dataset='old')"}
    try:
        async with trace.capture_run(output, session_id="test", include_tool_errors=True):
            trace.model_returned(request)
            result = await agent.run_tools(request)
    finally:
        await agent.shutdown()

    v1 = _trajectory([request, result], tmp_path).to_json_dict()
    [legacy] = v1["steps"][0]["observation"]["results"]
    [child] = legacy["extra"]["ptc_calls"]
    records = [json.loads(line) for line in output.read_bytes().splitlines()]
    [native] = [row["step"]["actions"][0] for row in records if row["type"] == "step"]
    assert native["extensions"]["ai.fast-agent"]["provider_call_id"] == legacy["source_call_id"]
    assert native["errored"] is legacy["extra"]["is_error"] is True
    assert native["output"][0]["text"] == legacy["content"]
    start, end = [row["extension"]["data"] for row in records if row["type"] == "extension"]
    assert start["provider_call_id"] == child["id"]
    assert start["arguments"] == child["arguments"] == {"dataset": "old"}
    assert start["parent_action_id"] == native["action_id"]
    assert start["action_id"] == end["action_id"]
    assert end["errored"] is child["is_error"] is True
    assert "old moved; use new-name" in end["output"][0]["text"]


async def test_local_error_result_is_received_without_exception_text(tmp_path: Path) -> None:
    def local() -> str:
        raise ValueError("private detail")

    agent = _agent(ToolAgent, local)
    output = tmp_path / "error.atif.jsonl"
    request = _request(call="local")
    async with _turn(agent, request, output):
        result = await agent.run_tools(request)

    assert result.tool_results and result.tool_results["call"].is_error
    actions, notes = _events(output)
    dispatch, receipt = actions
    assert receipt["action_id"] == dispatch["action_id"]
    assert receipt["errored"] and "end_time" in receipt
    assert not any(n["kind"] == "action.interrupted" for n in notes)
    assert "private detail" not in journal_path(output).read_text()


async def test_agent_tool_clone_links_to_the_one_executed_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = _agent(ToolAgent)
    child = ToolAgent(AgentConfig("child"))
    clone = ToolAgent(AgentConfig("child[tool]"))
    monkeypatch.setattr(child, "spawn_detached_instance", AsyncMock(return_value=clone))
    monkeypatch.setattr(clone, "generate_impl", AsyncMock(return_value=Prompt.assistant("ok")))
    request = _request(call=parent.add_agent_tool(child))
    assert request.tool_calls
    request.tool_calls["call"].params.arguments = {"message": "please check"}
    output = tmp_path / "child.atif.jsonl"
    try:
        async with _turn(parent, request, output):
            result = await parent.run_tools(request)
    finally:
        await child.shutdown()

    assert result.tool_results and not result.tool_results["call"].is_error
    actions, notes = _events(output)
    dispatch, receipt = actions
    assert not any(n["kind"] == "action.dispatched" for n in notes)
    assert receipt["action_id"] == dispatch["action_id"]
    rows = [json.loads(line) for line in output.read_bytes().splitlines()]
    trajectories = [r["trajectory"] for r in rows if r["type"] == "trajectory"]
    assert {t["agent"]["version"] for t in trajectories} == {version("fast-agent-mcp")}
    (child_trajectory,) = [t for t in trajectories if "parent_trajectory_id" in t]
    assert child_trajectory["parent_action_id"] == dispatch["action_id"]
    assert child_trajectory["agent"]["name"] == clone.name
