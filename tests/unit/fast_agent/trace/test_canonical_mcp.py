"""Canonical evidence comes from the resolved MCP or sandbox dispatch, not a name."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from tests.unit.fast_agent.ptc.test_ptc_tool_routes import (
    _discover,
    _python_names,
    _record_server_calls,
)
from tests.unit.fast_agent.trace.test_actions import _agent, _events, _request, _turn

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("remote_allowed", [True, False])
@pytest.mark.parametrize("local_allowed", [True, False])
async def test_mcp_alias_requires_permitted_remote_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote_allowed: bool, local_allowed: bool
) -> None:
    def svc__shell() -> str:
        return "local"

    def search_tools() -> str:
        return "not discovery"

    async def check_permission(*, server_name: str, **_: object) -> ToolPermissionResult:
        permissions = {"svc": remote_allowed, "local": local_allowed}
        return ToolPermissionResult(allowed=permissions[server_name])

    agent = _agent(McpAgent, svc__shell, search_tools)
    assert isinstance(agent, McpAgent)
    _discover(agent._aggregator, "svc", ["exec_sandbox"])
    calls = _record_server_calls(agent._aggregator, monkeypatch)
    monkeypatch.setattr(agent.aggregator.permission_handler, "check_permission", check_permission)
    request = _request(remote="exec_sandbox", local="svc__shell", search="search_tools")
    output = tmp_path / "alias.atif.jsonl"
    async with _turn(agent, request, output):
        result = await agent.run_tools(request)

    assert result.tool_results
    assert result.tool_results["remote"].is_error is not remote_allowed
    for cid in ("local", "search"):
        assert result.tool_results[cid].is_error is not local_allowed
    assert calls == ([("svc", "exec_sandbox")] if remote_allowed else [])
    rows = [json.loads(line) for line in output.read_bytes().splitlines()]
    [actions] = [r["step"]["actions"] for r in rows if r["type"] == "step"]
    labels = {a["name"]: a["canonical"] for a in actions if "canonical" in a}
    if remote_allowed:
        assert labels == {
            "exec_sandbox": {
                "type": "mcp_tool",
                "mcp": {"server_name": "svc", "tool_name": "exec_sandbox"},
            }
        }
    else:
        assert not labels


@pytest.mark.parametrize("field", ["code", "input"])
async def test_code_mode_separates_script_search_and_resolved_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    agent = _agent(McpAgent, ptc=True)
    assert isinstance(agent, McpAgent)
    _discover(agent._aggregator, "svc", ["read_file"])
    calls = _record_server_calls(agent._aggregator, monkeypatch)
    function = (await _python_names(agent))["svc__read_file"]
    code = f"await search_tools(query='read')\nawait {function}()"
    request = _request(script="exec_sandbox")
    assert request.tool_calls
    request.tool_calls["script"].params.arguments = {field: code}
    output = tmp_path / "script.atif.jsonl"
    async with _turn(agent, request, output):
        result = await agent.run_tools(request)

    assert result.tool_results and not result.tool_results["script"].is_error
    assert calls == [("svc", "read_file")]
    actions, notes = _events(output)
    [script] = [a for a in actions if "canonical" in a]
    assert script["canonical"] == {
        "type": "script_exec",
        "script_exec": {"language": "python", "source": code},
    }
    search, remote = [n for n in notes if n["kind"] == "action.dispatched"]
    assert search["parent_action_id"] == remote["parent_action_id"] == script["action_id"]
    nested = {n["action_id"]: n["canonical"] for n in notes if n["kind"] == "action.canonical"}
    assert nested == {
        search["action_id"]: {
            "type": "resource_discovery",
            "resource_discovery": {"query": "read", "types": ["tool"]},
        },
        remote["action_id"]: {
            "type": "mcp_tool",
            "mcp": {"server_name": "svc", "tool_name": "read_file"},
        },
    }


async def test_missing_source_never_reaches_the_sandbox(tmp_path: Path) -> None:
    agent = _agent(McpAgent, ptc=True)
    request = _request(empty="exec_sandbox")
    output = tmp_path / "missing.atif.jsonl"
    async with _turn(agent, request, output):
        result = await agent.run_tools(request)

    assert result.tool_results and result.tool_results["empty"].is_error
    actions, notes = _events(output)
    assert not any("canonical" in item for item in actions + notes)
