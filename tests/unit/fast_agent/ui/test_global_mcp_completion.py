"""Behavior coverage for global and project MCP servers in slash commands."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_agent.commands.context import AgentProvider, CommandContext, CommandIO
from fast_agent.commands.handlers.mcp_runtime import McpRuntimeManager, handle_mcp_connect
from fast_agent.mcp.mcp_aggregator import MCPAttachResult
from fast_agent.ui.command_payloads import McpConnectCommand
from fast_agent.ui.prompt import parse_special_input
from fast_agent.ui.prompt.completion_adapter import CompletionAdapter, CompletionQuery


@pytest.fixture
def project_with_global_mcp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    home = tmp_path / "home"
    project = tmp_path / "project"
    global_config = home / ".fast-agent" / "fast-agent.yaml"
    project_config = project / ".fast-agent" / "fast-agent.yaml"
    global_config.parent.mkdir(parents=True)
    project_config.parent.mkdir(parents=True)
    global_config.write_text(
        """\
mcp:
  servers:
    docs-user:
      transport: stdio
      command: echo
      args: [from-user-home]
    docs-shared:
      transport: stdio
      command: echo
      args: [shadowed]
    docs-attached:
      transport: stdio
      command: echo
    research:
      description: Research Library
      target: "https://docs.example.test/mcp?token=private-value#private-fragment"
""",
        encoding="utf-8",
    )
    project_config.write_text(
        """\
mcp:
  servers:
    docs-shared:
      transport: stdio
      command: echo
      args: [project-override]
    docs-local:
      transport: stdio
      command: echo
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.chdir(project)
    return project


@pytest.mark.parametrize("command", ["/connect", "/mcp attach"])
def test_configured_mcp_completion_shows_global_and_project_servers(
    project_with_global_mcp: Path, command: str
) -> None:
    attached: list[str] = []
    aggregator = SimpleNamespace(
        list_attached_servers=lambda: attached.copy(),
        list_configured_detached_servers=lambda: [],
    )
    provider = SimpleNamespace(get_agent=lambda _name: SimpleNamespace(aggregator=aggregator))
    adapter = CompletionAdapter(
        agents=["main"],
        current_agent="main",
        agent_provider=provider,
        cwd=project_with_global_mcp,
    )
    query = CompletionQuery(f"{command} docs-", requested=True)

    candidates, _ = adapter.query(query)
    names = {row.text.rstrip(): row.meta for row in candidates}
    assert names["docs-user"] == "global"  # Do not display potentially sensitive command arguments.
    assert [row.meta for row in candidates if row.text.rstrip() == "docs-shared"] == [
        "echo project-override"
    ]
    assert names["docs-local"] == "echo"
    assert "docs-attached" in names

    attached.append("docs-attached")
    candidates, _ = adapter.query(query)
    assert "docs-attached" not in {row.text.rstrip() for row in candidates}
    assert "docs-user" in {row.text.rstrip() for row in candidates}


@pytest.mark.parametrize("command", ["/connect", "/mcp attach"])
def test_friendly_label_and_safe_url_do_not_change_inserted_name(
    project_with_global_mcp: Path, command: str
) -> None:
    adapter = CompletionAdapter(cwd=project_with_global_mcp)
    text = f"{command} res"
    candidates, _ = adapter.query(CompletionQuery(text, requested=True))
    (match,) = candidates
    assert "global" in match.meta
    assert "Research Library" in match.meta
    assert "https://docs.example.test/mcp" in match.meta
    assert "private-" not in match.meta
    completed, _ = adapter.apply_candidate(text, len(text), candidates, None)
    assert completed == f"{command} research "


def test_tab_inserts_matching_name_instead_of_target_hint(project_with_global_mcp: Path) -> None:
    adapter = CompletionAdapter(cwd=project_with_global_mcp)
    text = "/connect docs-u"
    candidates, _ = adapter.query(CompletionQuery(text, requested=True))
    completed, _ = adapter.apply_candidate(text, len(text), candidates, None)
    assert completed == "/connect docs-user "


def test_no_home_omits_global_servers(project_with_global_mcp: Path) -> None:
    adapter = CompletionAdapter(cwd=project_with_global_mcp, no_home_mode=True)
    candidates, _ = adapter.query(CompletionQuery("/connect ", requested=True))
    assert not candidates


def test_mcp_connect_completion_keeps_ad_hoc_target_hint(project_with_global_mcp: Path) -> None:
    adapter = CompletionAdapter(cwd=project_with_global_mcp)

    candidates, hint = adapter.query(CompletionQuery("/mcp connect docs-", requested=True))

    assert not {"docs-user", "docs-shared", "docs-local", "docs-attached"}.intersection(
        row.text.rstrip() for row in candidates
    )
    assert (hint and "[url|npx|uvx|stdio]" in hint) or any(
        row.display == "[url|npx|uvx|stdio]" for row in candidates
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "server_name", "expected_command", "expected_args"),
    [
        ("/connect", "docs-user", "echo", ["from-user-home"]),
        ("/connect", "docs-shared", "echo", ["project-override"]),
        ("/mcp connect", "docs-user", "docs-user", []),
    ],
)
async def test_mcp_connect_handler_uses_configured_name_only_for_alias(
    project_with_global_mcp: Path,
    command: str,
    server_name: str,
    expected_command: str,
    expected_args: list[str],
) -> None:
    payload = parse_special_input(f"{command} {server_name}")
    assert isinstance(payload, McpConnectCommand)
    assert payload.request is not None

    provider = Mock(spec=AgentProvider)
    provider._agent.return_value = object()
    ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="main",
        io=Mock(spec=CommandIO),
        session_cwd=project_with_global_mcp,
    )
    manager = Mock(spec=McpRuntimeManager)
    manager.attach_mcp_server.return_value = MCPAttachResult(
        server_name=server_name,
        transport="stdio",
        attached=True,
        already_attached=False,
        tools_added=[],
        prompts_added=[],
        warnings=[],
    )

    outcome = await handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=payload.request,
        resolve_configured_name=payload.resolve_configured_name,
    )

    manager.attach_mcp_server.assert_awaited_once()
    call = manager.attach_mcp_server.call_args
    assert call.args == ("main", server_name)
    attached_config = call.kwargs["server_config"]
    if attached_config is None:
        # A name-only call delegates configured server lookup to the runtime registry.
        mcp = ctx.resolve_settings().mcp
        assert mcp is not None
        attached_config = mcp.servers[server_name]
    assert attached_config.command == expected_command
    assert attached_config.args == expected_args
    assert all(message.channel != "error" for message in outcome.messages)
