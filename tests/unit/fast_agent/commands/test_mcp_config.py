"""The MCP config command exposes agent-local metadata, never a connection definition."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from mcp_types import ListToolsResult, ServerCapabilities

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.commands.context import StaticAgentProvider
from fast_agent.commands.harness import execute_harness_command
from fast_agent.config import MCPServerSettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.harness_tools import set_harness_tools
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.mcp.runtime import AgentMcpRuntime
from fast_agent.mcp.server_entry import McpServerDraft, draft_from_card
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.session.snapshot import _capture_agent_snapshot_in_memory
from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
from fast_agent.ui.prompt.completer import CompletionEngine
from tests.support.acp_slash import make_provider_slash_handler


@pytest.mark.asyncio
async def test_harness_and_prompt_share_mcp_description_without_editing_shared_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    docs = MCPServerSettings(
        name="Project docs",
        description="Original",
        transport="http",
        url="https://example.com/secret-path?token=secret-query",
        headers={"Authorization": "secret-header"},
        load_on_start=False,
    )
    docs._from_global_home = True
    registry.register_central("docs", docs)
    registry.register_card(
        "local",
        MCPServerSettings(command="secret-cmd", args=["secret-arg"], env={"X": "secret-env"}),
    )
    ctx = Context(config=settings, server_registry=registry)
    agent = McpAgent(AgentConfig("dev", skills=[]), context=ctx)
    other = McpAgent(AgentConfig("other", skills=[]), context=ctx)
    try:
        set_harness_tools(agent, True)
        reply = await agent.call_tool(
            "slash_command",
            {"command": '/mcp config "Project docs" --description "Project API reference"'},
        )
        assert not reply.is_error
        text = get_text(reply.content[0])
        assert text and "secret" not in text
        view = json.loads(text)
        assert view["description"] == "Project API reference"
        assert view["description_overridden"] and view["source"] == "global"
        assert view["key"] == "docs" and view["state"] == "detached"
        assert "secret" not in await execute_harness_command(agent, "/mcp config local")
        assert other.mcp_config.get("docs").description == "Original"
        assert registry.registry["docs"].description == "Original"

        provider = StaticAgentProvider({"dev": agent})
        monkeypatch.setattr("fast_agent.ui.prompt.completer.get_settings", lambda **_: settings)
        completer = CompletionEngine(["dev"], current_agent="dev", agent_provider=provider)
        for command in ("/mcp config ", "/connect ", "/mcp attach "):
            choices = [c for c in completer.complete(command + "docs") if c.text]
            assert len(choices) == 1
            assert "Project API reference" in choices[0].display_meta_text

        flags = completer.complete('/mcp config "Project docs" --d')
        assert [c.text for c in flags] == ["--description"]

        acp = make_provider_slash_handler({"dev": agent}, "dev")
        report = await acp.execute_command("mcp", 'config docs --description "ACP edit"')
        assert "ACP edit" in report and "secret" not in report
        assert agent.mcp_config.get("docs").description == "ACP edit"

        outcome = await dispatch_live_slash_command(
            "/mcp config docs --reset",
            prompt_provider=provider,
            current_agent="dev",
            available_agents=["dev"],
            io=LiveCommandIO(settings=settings),
        )
        assert outcome.handled
        restored = json.loads(await execute_harness_command(agent, "/mcp config docs"))
        assert restored["description"] == "Original"
        assert not restored["description_overridden"]
        assert not agent.aggregator.initialized
    finally:
        await agent.shutdown()
        await other.shutdown()


@pytest.mark.asyncio
async def test_config_rejects_hidden_or_ambiguous_targets_and_non_description_changes() -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    registry.register_central("a", MCPServerSettings(name="docs", command="unused"))
    registry.register_central("b", MCPServerSettings(name="docs", command="unused"))
    registry.register_runtime("hidden", MCPServerSettings(command="unused"))
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    try:
        for args in ("docs --description bad", "hidden", "a --url bad", "a --reset extra"):
            with pytest.raises(AgentConfigError):
                await execute_harness_command(agent, f"/mcp config {args}")
        assert agent.mcp_config.get("a").description is None
        assert agent.mcp_config.get("b").description is None
        await execute_harness_command(agent, '/mcp config "docs [a]" --description "Local API"')
        assert agent.mcp_config.get("a").description == "Local API"
        with pytest.raises(ValueError, match="512"):
            agent.mcp_config.set_description("a", "x" * 513)
        assert agent.mcp_config.get("a").description == "Local API"
        registry.register_central("a", MCPServerSettings(name="docs", command="replacement"))
        assert agent.mcp_config.get("a").description is None
        assert not agent.aggregator.initialized
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_shared", [False, True])
async def test_connect_uses_local_target_without_sharing_credentials_or_resuming_it(
    monkeypatch: pytest.MonkeyPatch, replace_shared: bool
) -> None:
    settings = Settings()
    settings._fast_agent_no_home = True
    registry = ServerRegistry(settings)
    if replace_shared:
        registry.register_central(
            "docs",
            MCPServerSettings(
                name="Company docs",
                command="private-cmd",
                args=["secret-arg"],
                env={"TOKEN": "secret-env"},
                description="Original",
            ),
        )
    context = Context(config=settings, server_registry=registry)
    agent = McpAgent(AgentConfig("dev", skills=[]), connection_persistence=False, context=context)
    sibling = McpAgent(AgentConfig("other", skills=[]), context=context)
    aggregator = agent.aggregator
    caps = ServerCapabilities.model_validate({"tools": {}})
    monkeypatch.setattr(aggregator, "get_capabilities", AsyncMock(return_value=caps))
    monkeypatch.setattr(
        aggregator, "run_on_server", AsyncMock(return_value=ListToolsResult(tools=[]))
    )
    monkeypatch.setattr("fast_agent.ui.prompt.completer.get_settings", lambda **_: settings)
    provider = StaticAgentProvider({"dev": agent})
    monkeypatch.setattr(provider, "mcp_runtime", AgentMcpRuntime(lambda _: agent), raising=False)
    config = agent.mcp_config
    try:
        original = config.get("docs") if replace_shared else None
        draft = McpServerDraft("docs", "http", "https://example.org/secret-path", "Local docs")
        saved = config.save(draft, replacing=original)
        assert saved.source == "session" and saved.state == "detached"
        assert not aggregator.initialized
        assert "secret" not in await execute_harness_command(agent, "/mcp config docs")
        completer = CompletionEngine(["dev"], current_agent="dev", agent_provider=provider)
        choices = [c for c in completer.complete("/connect doc") if c.text]
        assert len(choices) == 1 and "Local docs" in choices[0].display_meta_text
        assert "secret" not in choices[0].display_meta_text

        await aggregator.load_servers(force_connect=True)
        assert not agent.list_attached_mcp_servers()
        result = await dispatch_live_slash_command(
            "/connect docs",
            prompt_provider=provider,
            current_agent="dev",
            available_agents=["dev"],
            io=LiveCommandIO(settings=settings),
        )
        assert result.handled
        actual = agent.list_attached_mcp_server_configs()[saved.name]
        assert actual.url == draft.target
        assert not (actual.command or actual.args or actual.env or actual.headers or actual.auth)
        assert config.get("docs").state == "attached"
        with pytest.raises(ValueError, match="detached"):
            config.remove(config.get("docs"))
        assert registry.get_server_capabilities("docs") is None
        assert not registry.get_attachment_owners("docs")
        if replace_shared:
            assert sibling.mcp_config.get("docs").description == "Original"
        else:
            assert not sibling.mcp_config.servers()

        snapshot = _capture_agent_snapshot_in_memory(agent=agent, resolved_prompt=None)
        assert not snapshot.attachment_refs and not snapshot.http_mcp_servers
        await agent.detach_mcp_server("docs")
        assert config.get("docs").state == "detached"
        config.remove(config.get("docs"))
        if replace_shared:
            assert config.get("docs").description == "Original"
            assert registry.registry["docs"].env == {"TOKEN": "secret-env"}
        else:
            assert not config.servers()
    finally:
        await agent.shutdown()
        await sibling.shutdown()


@pytest.mark.asyncio
async def test_stale_invalid_or_colliding_edits_leave_the_selected_target_intact() -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    config = agent.mcp_config
    try:
        draft = McpServerDraft("wiki", "http", "https://example.org/first")
        first = config.save(draft)
        with pytest.raises(ValueError, match="already"):
            config.save(draft)
        with pytest.raises(ValueError, match="letters"):
            config.save(replace(draft, key="bad__name"))
        second = config.save(replace(draft, target="https://example.org/second"), replacing=first)
        with pytest.raises(ValueError, match="changed"):
            config.remove(first)
        for bad in (
            "file:///tmp/foo",
            "http://secret@example.com",
            "https://host:99999",
            "https://host/mcp?key=secret",
            "example.org",
            "https://host with spaces",
        ):
            with pytest.raises(ValueError):
                config.save(replace(draft, target=bad), replacing=second)
        assert config.draft(second).target == "https://example.org/second"
        assert not registry.registry
    finally:
        await agent.shutdown()


def test_card_import_is_remote_only_and_preserves_the_guarded_endpoint() -> None:
    card = {
        "$schema": "https://static.modelcontextprotocol.io/schemas/v1/server-card.schema.json",
        "name": "example-org/weather",
        "title": "City Weather",
        "description": "Current weather",
        "remotes": [{"type": "streamable-http", "url": "https://example.com/weather"}],
        "packages": [{"command": "not-run"}],
    }
    draft = draft_from_card(json.dumps(card))
    assert draft.key == "city-weather" and draft.description == "Current weather"
    config = draft.build(name=draft.key, defaults={})
    assert config.url == "https://example.com/weather" and config.disallow_private_networks
    assert not config.command
    for data in (
        {"packages": [{"command": "npx"}]},
        {"type": "application/mcp-server-card+json", "url": "https://example.org/card"},
        {**card, "remotes": [{"type": "streamable-http", "url": "http://localhost:8080/mcp"}]},
        {
            **card,
            "remotes": [
                {
                    "type": "streamable-http",
                    "url": "https://example.org/mcp",
                    "headers": [{"name": "Authorization", "value": "secret"}],
                }
            ],
        },
    ):
        with pytest.raises(ValueError, match="Server Card"):
            draft_from_card(json.dumps(data))
