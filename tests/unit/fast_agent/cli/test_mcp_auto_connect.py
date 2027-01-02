"""Interactive CLI server selection, without opening MCP transports."""

from __future__ import annotations

from textwrap import dedent
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from fast_agent.cli.commands import go, serve
from fast_agent.cli.runtime import agent_setup
from fast_agent.integrations import hc_children
from fast_agent.mcp.mcp_aggregator import MCPAggregator

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.cli.runtime.run_request import AgentRunRequest


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "user"
    global_home = home / ".fast-agent"
    global_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    (global_home / "fast-agent.yaml").write_text(
        dedent("""
        mcp:
          servers:
            shared: {command: global-shadowed, auto_connect: true}
            global: {command: global, auto_connect: true}
            legacy: {command: legacy, load_on_start: true}
        """),
        encoding="utf-8",
    )
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    (project / "fast-agent.yaml").write_text(
        dedent("""
        default_model: passthrough
        mcp:
          servers:
            shared: {command: local}
            first: {command: first, auto_connect: true}
            second: {target: second, auto_connect: true}
            disabled: {command: disabled, auto_connect: true, load_on_start: false}
            remote: {management: provider, url: https://test.invalid/mcp, auto_connect: true}
            manual: {command: manual}
        """),
        encoding="utf-8",
    )
    return project


def _request(monkeypatch: pytest.MonkeyPatch, command: str, *args: str) -> AgentRunRequest:
    cli = serve if command == "serve" else go
    requests: list[AgentRunRequest] = []
    monkeypatch.setattr(cli, "run_request", requests.append)
    result = CliRunner().invoke(cli.app, list(args))
    assert result.exit_code == 0, (result.output, result.exception)
    (request,) = requests
    return request


async def _startup_selections(
    monkeypatch: pytest.MonkeyPatch, request: AgentRunRequest
) -> tuple[dict[str, list[str]], list[str] | None]:
    selections: dict[str, list[str]] = {}

    async def record(aggregator: MCPAggregator) -> None:
        assert aggregator.agent_name is not None
        selections[aggregator.agent_name] = aggregator.server_names
        aggregator.initialized = True

    flow = AsyncMock()
    monkeypatch.setattr(MCPAggregator, "load_servers", record)
    monkeypatch.setattr(agent_setup, "_run_cli_flow", flow)
    await agent_setup.run_agent_request(request)
    (call,) = flow.await_args_list
    return selections, call.args[1].server_list


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], ["first", "second", "global"]),
        (["--servers", "manual,second,manual"], ["manual", "second", "first", "global"]),
        (["--no-home"], ["first", "second"]),
    ],
)
async def test_default_interactive_selects_only_opted_in_clients(
    project: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], expected: list[str]
) -> None:
    request = _request(monkeypatch, "go", *args)
    explicit = list(request.server_list or ())
    selections, startup_names = await _startup_selections(monkeypatch, request)
    assert selections == {"agent": expected}
    assert startup_names == expected
    assert (request.server_list or []) == explicit


@pytest.mark.asyncio
async def test_interactive_overlay_only_reaches_the_selected_card(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (project / "other.yaml").write_text("name: other\ndefault: true\n", encoding="utf-8")
    (project / "chosen.yaml").write_text("name: chosen\nservers: [second]\n", encoding="utf-8")
    cards = ["--card", "other.yaml", "--card", "chosen.yaml"]
    request = _request(monkeypatch, "go", *cards, "--agent", "chosen", "--servers", "manual")

    selections, startup_names = await _startup_selections(monkeypatch, request)
    assert selections == {
        "chosen": ["second", "manual", "first", "global"],
        "other": [],
    }
    assert startup_names == ["manual", "first", "second", "global"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "info",
    [
        None,
        hc_children.HcSelfInfo("t2", parent="t1"),
        hc_children.HcSelfInfo("t2", parent="t1", delegated_worker=True),
    ],
)
async def test_hc_children_and_unknown_roles_do_not_inherit_servers(
    project: Path, monkeypatch: pytest.MonkeyPatch, info: hc_children.HcSelfInfo | None
) -> None:
    request = _request(monkeypatch, "go", "--no-home", "--model", "passthrough")
    env = hc_children.HcEnvironment("t2", "/fake/socket", "/fake/hc")
    monkeypatch.setattr(hc_children, "hc_environment", lambda: env)
    monkeypatch.setattr(hc_children, "read_hc_self_info", lambda: info)
    assert await _startup_selections(monkeypatch, request) == ({"agent": []}, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "args"),
    [
        ("go", ["--message", "hello"]),
        ("go", ["--prompt-file", "prompt.txt"]),
        ("go", ["--isolated", "--message", "hello"]),
        ("go", ["--herdr-worker-parent", "t1"]),
        ("go", ["--model", "passthrough,silent"]),
        ("serve", []),
    ],
)
async def test_non_primary_launches_keep_only_explicit_servers(
    project: Path, monkeypatch: pytest.MonkeyPatch, command: str, args: list[str]
) -> None:
    request = _request(monkeypatch, command, "--servers", "manual", *args)
    run = AsyncMock()
    monkeypatch.setattr(agent_setup, "_run_initialized_agent_request", run)
    await agent_setup.run_agent_request(request)
    (call,) = run.await_args_list
    assert call.args[1].server_list == ["manual"]
