from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.client.oauth import OAuthError, PreRegistrationRequiredError

from fast_agent.commands.context import CommandContext
from fast_agent.commands.handlers import mcp_runtime
from fast_agent.config import MCPServerSettings, MCPSettings, Settings
from fast_agent.mcp.connect_targets import parse_connect_command_text
from fast_agent.mcp.failures import MCPFailure
from fast_agent.mcp.mcp_aggregator import MCPAttachOptions, MCPAttachResult, MCPDetachResult
from fast_agent.mcp.oauth_client import OAuthEvent
from fast_agent.mcp.runtime import CallbackMcpRuntime, McpRuntime
from fast_agent.mcp.server_lifecycle import (
    ServerInventory,
    ServerLifecycle,
    ServerPhase,
    StartupFailure,
)
from tests.support.command_stubs import StubCommandIO


class _IO(StubCommandIO):
    def __init__(self) -> None:
        super().__init__(return_none_on_default=True)


def _request(text: str):
    return parse_connect_command_text(text)


def test_mcp_resource_change_summary_pluralizes_resources() -> None:
    summary = mcp_runtime._format_removed_summary(
        mcp_runtime._McpResourceCounts(tools=1, prompts=2)
    )

    assert summary.plain == "Removed 1 tool and 2 prompts."


def test_mcp_attach_counts_exposes_added_and_refreshed_resource_counts() -> None:
    counts = mcp_runtime._McpAttachCounts(
        tools_added_count=1,
        prompts_added_count=2,
        tools_refreshed_count=3,
        prompts_refreshed_count=4,
    )

    assert counts.added == mcp_runtime._McpResourceCounts(tools=1, prompts=2)
    assert counts.refreshed == mcp_runtime._McpResourceCounts(tools=3, prompts=4)


def test_mcp_attach_counts_rejects_bool_totals() -> None:
    counts = mcp_runtime._mcp_attach_counts(
        MCPAttachResult(
            server_name="demo",
            transport="stdio",
            attached=True,
            already_attached=False,
            tools_added=["demo.echo", "demo.read"],
            prompts_added=["demo.prompt"],
            warnings=[],
            tools_total=True,
            prompts_total=False,
        )
    )

    assert counts.refreshed == mcp_runtime._McpResourceCounts(tools=2, prompts=1)


class _Provider:
    def _agent(self, name: str):
        del name
        return object()

    def resolve_target_agent_name(self, agent_name: str | None = None):
        return agent_name or "main"

    def visible_agent_names(self, *, force_include: str | None = None):
        del force_include
        return ["main"]

    def registered_agent_names(self):
        return ["main"]

    def registered_agents(self):
        return {"main": object()}

    async def list_prompts(self, namespace: str | None, agent_name: str | None = None):
        del namespace, agent_name
        return {}


class _Runtime:
    def __init__(
        self,
        *,
        already_attached: bool = False,
        skills_total: int | None = None,
        emit_oauth_events: bool = False,
        attach_error: Exception | None = None,
        always_404: bool = False,
    ) -> None:
        self.servers = ServerLifecycle(["docs"])
        self.names: dict[str, str] = {}
        self.seed_attachment("local")
        self.last_config: MCPServerSettings | None = None
        self.last_options: MCPAttachOptions | None = None
        self.url_attempts: list[str] = []
        self._already_attached = already_attached
        self._skills_total = skills_total
        self._emit_oauth_events = emit_oauth_events
        self._attach_error = attach_error
        self._always_404 = always_404

    def seed_attachment(self, key: str) -> None:
        self.servers.begin(key, MCPServerSettings())
        self.servers.attach(key)

    async def attach(
        self,
        agent_name: str,
        server_key: str,
        config: MCPServerSettings | None = None,
        options: MCPAttachOptions | None = None,
    ) -> MCPAttachResult:
        del agent_name
        self.last_config = config
        self.last_options = options
        if self._attach_error is not None:
            raise self._attach_error
        if self._always_404:
            if config is not None and config.url:
                self.url_attempts.append(config.url)
                raise RuntimeError(f"HTTP Error: 404 Not Found for URL: {config.url}")
            raise RuntimeError("expected URL server config")
        if self._emit_oauth_events and options and options.oauth_event_handler is not None:
            await options.oauth_event_handler(
                OAuthEvent(
                    event_type="authorization_url",
                    server_name=server_key,
                    url="https://auth.example.com/authorize?code=demo",
                )
            )
            await options.oauth_event_handler(
                OAuthEvent(event_type="wait_start", server_name=server_key)
            )
            await options.oauth_event_handler(
                OAuthEvent(event_type="wait_end", server_name=server_key)
            )
        if self._already_attached:
            return MCPAttachResult(
                server_name=server_key,
                transport="stdio",
                attached=True,
                already_attached=True,
                tools_added=[],
                prompts_added=[],
                warnings=[],
                tools_total=2,
                prompts_total=4,
            )
        self.seed_attachment(server_key)
        return MCPAttachResult(
            server_name=server_key,
            transport="stdio",
            attached=True,
            already_attached=False,
            tools_added=[f"{server_key}.echo"],
            prompts_added=[f"{server_key}.prompt"],
            warnings=[],
            skills_total=self._skills_total,
        )

    async def detach(self, agent_name: str, server_key: str) -> MCPDetachResult:
        del agent_name
        phase = self.servers.phase(server_key)
        if phase.can_reconnect:
            self.servers.detach(server_key)
        return MCPDetachResult(
            server_name=server_key,
            detached=phase.can_reconnect,
            tools_removed=[f"{server_key}.echo"] if phase is ServerPhase.ATTACHED else [],
            prompts_removed=[f"{server_key}.prompt"] if phase is ServerPhase.ATTACHED else [],
        )

    async def inventory(self, agent_name: str) -> ServerInventory:
        del agent_name
        return self.servers.inventory(lambda key: self.names.get(key, key), available=self.names)


def _ctx(*, settings: Settings | None = None, io: _IO | None = None) -> CommandContext:
    return CommandContext(
        agent_provider=_Provider(),
        current_agent_name="main",
        io=io or _IO(),
        settings=settings or Settings(),
    )


def _outcome_text(outcome) -> str:
    return "\n".join(str(message.text) for message in outcome.messages)


@pytest.mark.parametrize("raw_timeout", ["nan", "inf", "-inf", "0", "-1"])
def test_parse_connect_request_rejects_non_finite_or_non_positive_timeout(
    raw_timeout: str,
) -> None:
    with pytest.raises(ValueError, match="--timeout"):
        parse_connect_command_text(f"--timeout {raw_timeout} npx demo-server")


@pytest.mark.parametrize(
    ("env_setup", "command", "expected"),
    [
        pytest.param(
            {"DEMO_TOKEN": "token-from-env"},
            "https://example.com/api --auth ${DEMO_TOKEN}",
            "token-from-env",
            id="braced-env",
        ),
        pytest.param(
            {"DEMO_TOKEN": "token-from-env"},
            "https://example.com/api --auth $DEMO_TOKEN",
            "token-from-env",
            id="simple-env",
        ),
        pytest.param(
            {"MISSING_TOKEN": None},
            "https://example.com/api --auth ${MISSING_TOKEN:default-token}",
            "default-token",
            id="default-env",
        ),
        pytest.param(
            {},
            "https://example.com/api --auth 'Bearer token-from-cli'",
            "token-from-cli",
            id="bearer-cli",
        ),
        pytest.param(
            {"DEMO_TOKEN": "token-from-env"},
            "https://example.com/api --auth 'Bearer $DEMO_TOKEN'",
            "token-from-env",
            id="bearer-before-env",
        ),
    ],
)
def test_runtime_resolves_auth_token(
    monkeypatch: pytest.MonkeyPatch, env_setup: dict[str, str | None], command: str, expected: str
) -> None:
    for key, val in env_setup.items():
        if val is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, val)
    assert (
        mcp_runtime._resolve_request_auth(parse_connect_command_text(command)).options.auth_token
        == expected
    )


@pytest.mark.parametrize(
    ("raw_token", "expected"),
    [
        (" bEaReR token-from-cli ", "token-from-cli"),
        (" Bearer   token-from-cli ", "token-from-cli"),
    ],
)
def test_resolve_connect_auth_token_normalizes_bearer_prefix(raw_token: str, expected: str) -> None:
    from fast_agent.mcp.connect_targets import resolve_connect_auth_token

    assert resolve_connect_auth_token(raw_token) == expected


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"url": " https://example.test/mcp "}, "https://example.test/mcp"),
        ({"url": "   ", "command": "   "}, None),
        (
            {"url": "   ", "command": " python ", "args": ["server.py", "--root", "My Dir"]},
            "python server.py --root 'My Dir'",
        ),
    ],
)
def test_describe_server_config_source(config: dict[str, object], expected: str | None) -> None:
    assert mcp_runtime._describe_server_config_source(config) == expected


def test_runtime_rejects_missing_auth_env_reference(monkeypatch) -> None:
    monkeypatch.delenv("MISSING_TOKEN", raising=False)

    with pytest.raises(ValueError, match="Environment variable 'MISSING_TOKEN' is not set"):
        mcp_runtime._resolve_request_auth(
            parse_connect_command_text("https://example.com/api --auth ${MISSING_TOKEN}")
        )


@pytest.mark.asyncio
async def test_handle_mcp_attach_reports_transport_and_reconnect_recovery() -> None:
    manager = _Runtime(already_attached=True)
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_attach(
        ctx,
        manager=manager,
        agent_name="main",
        server_name="docs server",
    )

    message_text = _outcome_text(outcome)
    assert "already attached via stdio" in message_text
    assert "/mcp reconnect 'docs server'" in message_text


@pytest.mark.asyncio
async def test_handle_mcp_attach_includes_skills_count_on_single_line() -> None:
    runtime = _Runtime(skills_total=25)
    manager = CallbackMcpRuntime(attach_mcp_server_callback=runtime.attach)
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_attach(
        ctx,
        manager=manager,
        agent_name="main",
        server_name="docs server",
    )

    assert len(outcome.messages) == 1
    assert _outcome_text(outcome) == "docs server attached · 1 tool · 1 prompt · 25 skills"


@pytest.mark.asyncio
async def test_handle_mcp_connect_and_disconnect() -> None:
    manager = _Runtime()
    ctx = _ctx()

    connect_outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("--name demo npx demo-server"),
    )
    connect_text = _outcome_text(connect_outcome)
    assert len(connect_outcome.messages) == 1
    assert connect_text == "demo connected · 1 tool · 1 prompt"
    assert connect_outcome.messages[0].metadata["mcp_connect_status"] == "connected"
    assert (
        connect_outcome.messages[0].metadata["mcp_connect_details"]
        == "demo connected · 1 tool · 1 prompt"
    )
    assert "demo.echo" not in connect_text
    assert "demo.prompt" not in connect_text

    disconnect_outcome = await mcp_runtime.handle_mcp_disconnect(
        ctx,
        manager=manager,
        agent_name="main",
        server_name="demo",
    )
    disconnect_text = _outcome_text(disconnect_outcome)
    assert "Disconnected MCP server" in disconnect_text
    assert "Removed 1 tool and 1 prompt." in disconnect_text
    assert "demo.echo" not in disconnect_text
    assert "demo.prompt" not in disconnect_text


@pytest.mark.asyncio
@pytest.mark.parametrize("has_listing", [False, True])
async def test_only_host_without_listing_can_disconnect_an_unlisted_server(
    has_listing: bool,
) -> None:
    runtime = _Runtime()

    async def list_no_attachments(_agent_name: str) -> list[str]:
        return []

    manager = CallbackMcpRuntime(
        detach_mcp_server_callback=runtime.detach,
        list_attached_mcp_servers_callback=list_no_attachments if has_listing else None,
    )
    outcome = await mcp_runtime.handle_mcp_disconnect(
        None, manager=manager, agent_name="main", server_name="local"
    )

    assert runtime.servers.is_attached("local") is has_listing
    assert ("was not attached" if has_listing else "Disconnected") in _outcome_text(outcome)


@pytest.mark.asyncio
async def test_legacy_detached_listing_failure_does_not_hide_attached_servers() -> None:
    backend = _Runtime(already_attached=True)
    manager = CallbackMcpRuntime(
        attach_mcp_server_callback=backend.attach,
        list_attached_mcp_servers_callback=AsyncMock(return_value=["local"]),
        list_configured_detached_mcp_servers_callback=AsyncMock(side_effect=OSError("offline")),
    )
    listing = await mcp_runtime.handle_mcp_list(manager=manager, agent_name="main")
    assert "Attached MCP servers: local" in _outcome_text(listing)
    outcome = await mcp_runtime.handle_mcp_reconnect(
        _ctx(), manager=manager, agent_name="main", server_name="local"
    )
    assert "reconnected" in _outcome_text(outcome)
    assert backend.last_options is not None and backend.last_options.force_reconnect


@pytest.mark.asyncio
async def test_handle_mcp_reconnect_attached_server() -> None:
    manager = _Runtime(already_attached=True)
    manager.seed_attachment("demo")
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_reconnect(
        ctx,
        manager=manager,
        agent_name="main",
        server_name="demo",
    )

    message_text = _outcome_text(outcome)
    assert len(outcome.messages) == 1
    assert message_text == "demo reconnected · 2 tools · 4 prompts"
    assert outcome.messages[0].metadata["mcp_connect_status"] == "reconnected"
    assert manager.last_options is not None
    assert manager.last_options.force_reconnect is True
    assert manager.last_config is None


@pytest.mark.asyncio
async def test_mcp_commands_share_runtime_identity_not_context_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _ctx()
    context_inventory = ServerInventory.from_names(attached=["context-only"])
    context_agent = SimpleNamespace(mcp_server_inventory=lambda: context_inventory)
    monkeypatch.setattr(ctx.agent_provider, "_agent", lambda _: context_agent)
    manager = _Runtime()
    manager.servers = ServerLifecycle([])
    manager.names = {"card_docs": "docs", "central_docs": "docs"}
    manager.seed_attachment("docs")
    manager.servers.begin("card_docs", MCPServerSettings())
    manager.servers.fail("card_docs", StartupFailure.from_error(ConnectionError("offline")))

    listing = _outcome_text(
        await mcp_runtime.handle_mcp_list(ctx, manager=manager, agent_name="main")
    )
    assert "Attached MCP servers: docs [docs]" in listing
    assert "Failed MCP connections: docs [card_docs]" in listing
    assert "Configured but detached: docs [central_docs]" in listing
    assert "context-only" not in listing

    async def disconnect(target: str) -> str:
        return _outcome_text(
            await mcp_runtime.handle_mcp_disconnect(
                ctx, manager=manager, agent_name="main", server_name=target
            )
        )

    async def reconnect(target: str, *, selected: bool = False) -> str:
        return _outcome_text(
            await mcp_runtime.handle_mcp_reconnect(
                ctx, manager=manager, agent_name="main", server_name=target, selected=selected
            )
        )

    assert "Ambiguous" in await disconnect("docs")
    ambiguous = await reconnect("docs")
    assert "Ambiguous" in ambiguous and '"docs [card_docs]"' in ambiguous
    assert manager.last_options is None
    assert "/mcp attach 'docs [central_docs]'" in await reconnect("docs [central_docs]")
    assert "docs [card_docs] reconnected" in await reconnect("docs [card_docs]")
    assert "docs [docs] reconnected" in await reconnect("docs", selected=True)

    await mcp_runtime.handle_mcp_attach(
        ctx, manager=manager, agent_name="main", server_name="docs [central_docs]"
    )
    assert manager.servers.is_attached("central_docs")
    assert "Disconnected" in await disconnect("docs [docs]")
    assert manager.servers.is_attached("central_docs")
    assert "was not attached" in await disconnect("context-only")
    # A stale inspector row must not resolve to another server's alias.
    assert "not currently attached" in await reconnect("docs", selected=True)

    manager.servers.begin("card_docs", MCPServerSettings())
    manager.servers.fail("card_docs", StartupFailure.from_error(ConnectionError("offline")))
    assert "Dismissed" in await disconnect("docs [card_docs]")
    assert "was not attached" in await disconnect("docs [card_docs]")


@pytest.mark.asyncio
@pytest.mark.parametrize("new_diagnostic", [False, True])
async def test_reconnect_uses_a_new_diagnostic_but_not_a_restored_one(
    new_diagnostic: bool,
) -> None:
    servers = ServerLifecycle(["demo"])
    config = MCPServerSettings()
    servers.begin("demo", config)
    servers.fail("demo", StartupFailure.from_error(ConnectionError("original failure")))
    before = servers.inventory(str)
    if new_diagnostic:
        servers.begin("demo", config)
        servers.fail("demo", StartupFailure.from_error(ConnectionError("retry failed")))
    manager = Mock(spec=McpRuntime)
    manager.inventory.side_effect = [before, servers.inventory(str)]
    manager.attach.side_effect = ConnectionError("reconnect aborted")

    outcome = await mcp_runtime.handle_mcp_reconnect(
        _ctx(), manager=manager, agent_name="main", server_name="demo"
    )

    reason = "retry failed" if new_diagnostic else "reconnect aborted"
    assert reason in _outcome_text(outcome)
    assert outcome.messages[0].channel == "error"


@pytest.mark.asyncio
async def test_handle_mcp_reconnect_requires_attached_server() -> None:
    manager = _Runtime()
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_reconnect(
        ctx,
        manager=manager,
        agent_name="main",
        server_name="missing",
    )

    message_text = _outcome_text(outcome)
    assert "is not currently attached" in message_text
    assert "/mcp connect --name <name> <target>" in message_text


@pytest.mark.asyncio
async def test_handle_mcp_reconnect_guides_configured_detached_server_to_attach() -> None:
    manager = _Runtime()
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_reconnect(
        ctx,
        manager=manager,
        agent_name="main",
        server_name="docs",
    )

    message_text = _outcome_text(outcome)
    assert message_text == (
        "MCP server 'docs' is configured but not attached. Use `/mcp attach docs`."
    )


@pytest.mark.asyncio
async def test_handle_mcp_list_reports_attached_and_detached() -> None:
    manager = _Runtime()

    outcome = await mcp_runtime.handle_mcp_list(
        manager=manager,
        agent_name="main",
    )

    message_text = _outcome_text(outcome)
    assert "Attached MCP servers" in message_text
    assert "Configured but detached" in message_text


@pytest.mark.asyncio
async def test_handle_mcp_connect_scoped_package_uses_npx_command() -> None:
    manager = _Runtime()
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("@modelcontextprotocol/server-everything"),
    )

    assert any(
        "server-everything connected · 1 tool · 1 prompt" in str(msg.text)
        for msg in outcome.messages
    )
    assert manager.last_config is not None
    assert manager.last_config.command == "npx"
    assert manager.last_config.args == ["@modelcontextprotocol/server-everything"]


@pytest.mark.asyncio
async def test_connect_alias_attaches_matching_central_config() -> None:
    manager = _Runtime()
    ctx = CommandContext(
        agent_provider=_Provider(),
        current_agent_name="main",
        io=_IO(),
        settings=Settings(
            mcp=MCPSettings(
                servers={
                    "docs": MCPServerSettings(
                        transport="http",
                        url="https://docs.example.com/mcp",
                    )
                }
            )
        ),
    )

    attach_outcome = await mcp_runtime.handle_mcp_attach(
        ctx,
        manager=manager,
        agent_name="main",
        server_name="docs",
    )

    assert _outcome_text(attach_outcome) == "docs attached · 1 tool · 1 prompt"
    assert manager.last_config is None

    connect_outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("docs"),
        resolve_configured_name=True,
    )

    assert _outcome_text(connect_outcome) == "docs connected · 1 tool · 1 prompt"
    assert manager.last_config is None
    assert manager.last_options is not None
    assert manager.last_options.startup_timeout_seconds == 30.0


@pytest.mark.asyncio
async def test_connect_alias_configured_oauth_failure_uses_server_login_guidance() -> None:
    manager = _Runtime(
        attach_error=OAuthError(
            "OAuth local callback server unavailable and paste fallback is disabled for this connection mode."
        )
    )
    ctx = CommandContext(
        agent_provider=_Provider(),
        current_agent_name="main",
        io=_IO(),
        settings=Settings(
            mcp=MCPSettings(
                servers={
                    "docs": MCPServerSettings(
                        transport="http",
                        url="https://docs.example.com/mcp",
                    )
                }
            )
        ),
    )

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("docs"),
        resolve_configured_name=True,
    )

    message_text = _outcome_text(outcome)
    assert "fast-agent auth mcp login docs" in message_text
    assert "auth mcp login --endpoint" not in message_text


@pytest.mark.asyncio
async def test_mcp_connect_keeps_matching_central_name_ad_hoc() -> None:
    manager = _Runtime()
    ctx = CommandContext(
        agent_provider=_Provider(),
        current_agent_name="main",
        io=_IO(),
        settings=Settings(
            mcp=MCPSettings(
                servers={
                    "docs": MCPServerSettings(
                        transport="http",
                        url="https://docs.example.com/mcp",
                    )
                }
            )
        ),
    )

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("docs"),
    )

    assert _outcome_text(outcome) == "docs connected · 1 tool · 1 prompt"
    assert manager.last_config is not None
    assert manager.last_config.command == "docs"
    assert manager.last_config.args == []


@pytest.mark.asyncio
async def test_connect_alias_explicit_name_keeps_target_ad_hoc() -> None:
    manager = _Runtime()
    ctx = CommandContext(
        agent_provider=_Provider(),
        current_agent_name="main",
        io=_IO(),
        settings=Settings(
            mcp=MCPSettings(
                servers={
                    "docs": MCPServerSettings(
                        transport="http",
                        url="https://docs.example.com/mcp",
                    )
                }
            )
        ),
    )

    await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("--name docs-local docs"),
        resolve_configured_name=True,
    )

    assert manager.last_config is not None
    assert manager.last_config.command == "docs"
    assert manager.last_config.args == []


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["npx", "npx --oauth --timeout 12"])
async def test_connect_alias_attaches_configured_name_that_looks_like_target_syntax(
    command: str,
) -> None:
    manager = _Runtime()
    ctx = CommandContext(
        agent_provider=_Provider(),
        current_agent_name="main",
        io=_IO(),
        settings=Settings(
            mcp=MCPSettings(
                servers={
                    "npx": MCPServerSettings(
                        transport="http",
                        url="https://packages.example.com/mcp",
                    )
                }
            )
        ),
    )
    request = parse_connect_command_text(command, resolve_configured_name=True)

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=request,
        resolve_configured_name=True,
    )

    assert _outcome_text(outcome) == "npx connected · 1 tool · 1 prompt"
    assert manager.last_config is None
    if "--oauth" in command:
        assert manager.last_options is not None and manager.last_options.trigger_oauth
        assert manager.last_options.startup_timeout_seconds == 12


@pytest.mark.asyncio
async def test_handle_mcp_connect_scoped_package_with_args_infers_server_name() -> None:
    manager = _Runtime()
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("@modelcontextprotocol/server-filesystem ."),
    )

    message_text = "\n".join(str(msg.text) for msg in outcome.messages)
    assert "server-filesystem" in message_text
    assert manager.last_config is not None
    assert manager.last_config.command == "npx"
    assert manager.last_config.args == ["@modelcontextprotocol/server-filesystem", "."]


@pytest.mark.asyncio
async def test_handle_mcp_connect_preserves_quoted_target_arguments() -> None:
    manager = _Runtime()
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request('--name demo demo-server --root "My Folder"'),
    )

    assert _outcome_text(outcome) == "demo connected · 1 tool · 1 prompt"
    assert manager.last_config is not None
    assert manager.last_config.command == "demo-server"
    assert manager.last_config.args == ["--root", "My Folder"]


@pytest.mark.asyncio
async def test_handle_mcp_connect_reports_already_attached() -> None:
    manager = _Runtime(already_attached=True)
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("@modelcontextprotocol/server-filesystem ."),
    )

    message_text = "\n".join(str(msg.text) for msg in outcome.messages)
    assert "already attached" in message_text.lower()
    assert outcome.messages[0].metadata["mcp_connect_status"] == "already_attached"


@pytest.mark.asyncio
async def test_handle_mcp_connect_with_reconnect_reports_reconnected() -> None:
    manager = _Runtime(already_attached=True)
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("--reconnect @modelcontextprotocol/server-filesystem ."),
    )

    message_text = _outcome_text(outcome)
    assert len(outcome.messages) == 1
    assert message_text == "server-filesystem reconnected · 2 tools · 4 prompts"
    assert outcome.messages[0].metadata["mcp_connect_status"] == "reconnected"
    assert "already attached" not in message_text.lower()


@pytest.mark.asyncio
async def test_handle_mcp_connect_url_uses_cli_url_parsing_for_auth_headers() -> None:
    manager = _Runtime()
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("https://example.com/api --auth token123"),
    )

    assert any(" connected · 1 tool · 1 prompt" in str(msg.text) for msg in outcome.messages)
    assert manager.last_config is not None
    assert manager.last_config.transport == "http"
    assert manager.last_config.url == "https://example.com/api/mcp"
    assert manager.last_config.headers == {"Authorization": "Bearer token123"}


@pytest.mark.asyncio
async def test_handle_mcp_connect_url_auto_appends_mcp_suffix() -> None:
    manager = _Runtime()
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("https://example.com/api"),
    )

    assert any(" connected · 1 tool · 1 prompt" in str(msg.text) for msg in outcome.messages)
    assert any(
        "Automatic '/mcp' suffixing is deprecated" in str(msg.text) for msg in outcome.messages
    )
    assert manager.last_config is not None
    assert manager.last_config.url == "https://example.com/api/mcp"


@pytest.mark.asyncio
async def test_handle_mcp_connect_url_with_query_preserves_explicit_endpoint() -> None:
    manager = _Runtime(always_404=True)
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("https://example.com/api?version=1"),
    )

    assert any(msg.channel == "error" for msg in outcome.messages)
    assert manager.url_attempts == ["https://example.com/api?version=1"]


@pytest.mark.asyncio
async def test_handle_mcp_connect_hf_url_adds_hf_auth_from_env(monkeypatch) -> None:
    manager = _Runtime()
    ctx = _ctx()

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("https://demo.hf.space"),
    )

    assert any(" connected · 1 tool · 1 prompt" in str(msg.text) for msg in outcome.messages)
    assert manager.last_config is not None
    assert manager.last_config.headers is not None
    assert "Authorization" not in manager.last_config.headers
    assert manager.last_config.headers.get("X-HF-Authorization") == "Bearer hf_test_token"


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/connect", "/mcp connect"])
async def test_live_connect_keeps_oauth_prompt_for_attach_and_step_up(command: str) -> None:
    from unittest.mock import AsyncMock

    from fast_agent.mcp.oauth_prompt import use_live_oauth_callback_prompt
    from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
    from fast_agent.ui.live.model import SessionActivityStore

    class Provider(_Provider):
        mcp_runtime = _Runtime(emit_oauth_events=True)

    provider = Provider()
    store = SessionActivityStore()
    emitted = []
    io = LiveCommandIO(emit_callback=emitted.append, store=store)
    with use_live_oauth_callback_prompt(AsyncMock()):
        result = await dispatch_live_slash_command(
            f"{command} https://example.test/mcp",
            prompt_provider=provider,
            current_agent="main",
            available_agents=["main"],
            io=io,
            store=store,
        )

    assert result.handled
    assert provider.mcp_runtime.last_options is not None
    assert provider.mcp_runtime.last_options.allow_oauth_paste_fallback
    assert provider.mcp_runtime.last_options.oauth_event_handler is None
    assert not any("Open this link to authorize:" in msg.plain_text() for msg in emitted)


@pytest.mark.asyncio
async def test_handle_mcp_connect_emits_oauth_progress_and_final_link() -> None:
    manager = _Runtime(emit_oauth_events=True)
    ctx = _ctx()
    progress: list[str] = []

    async def _capture_progress(message: str) -> None:
        progress.append(message)

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("--name demo npx demo-server"),
        on_progress=_capture_progress,
    )

    assert any("Open this link to authorize:" in item for item in progress)
    assert any("startup timer paused" in item.lower() for item in progress)
    assert any("OAuth authorization link:" in str(msg.text) for msg in outcome.messages)
    assert manager.last_options is not None
    assert manager.last_options.allow_oauth_paste_fallback is False


@pytest.mark.asyncio
async def test_handle_mcp_connect_enables_oauth_paste_fallback_without_progress_hooks() -> None:
    manager = _Runtime()
    ctx = _ctx()

    await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("--name demo npx demo-server"),
    )

    assert manager.last_options is not None
    assert manager.last_options.allow_oauth_paste_fallback is True


@pytest.mark.asyncio
async def test_handle_mcp_connect_oauth_failure_adds_noninteractive_recovery_guidance() -> None:
    manager = _Runtime(
        attach_error=OAuthError(
            "OAuth local callback server unavailable and paste fallback is disabled for this connection mode."
        )
    )
    ctx = _ctx()

    progress_updates: list[str] = []

    async def _capture_progress(message: str) -> None:
        progress_updates.append(message)

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("https://example.com"),
        on_progress=_capture_progress,
    )

    message_text = "\n".join(str(msg.text) for msg in outcome.messages)
    failure = next(
        (
            value
            for message in outcome.messages
            if isinstance((value := message.metadata.get("mcp_failure")), MCPFailure)
        ),
        None,
    )
    assert "Failed to connect MCP server" in message_text
    assert failure is not None
    assert failure.kind == "oauth_failed"
    assert failure.surface == "terminal_connect"
    assert "fast-agent auth mcp login" in message_text
    assert "Stop/Cancel" not in message_text
    assert any("Failed to connect MCP server" in item for item in progress_updates)


@pytest.mark.asyncio
async def test_emit_connect_progress_ignores_callback_failures() -> None:
    async def failing_progress(_message: str) -> None:
        raise RuntimeError("progress sink failed")

    await mcp_runtime._emit_connect_progress(failing_progress, "Connecting MCP server")


@pytest.mark.asyncio
async def test_handle_mcp_connect_oauth_registration_404_adds_guidance() -> None:
    manager = _Runtime(
        attach_error=PreRegistrationRequiredError(
            "Registration failed: HTTP 404 for https://api.githubcopilot.com/mcp/"
        )
    )
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("https://api.githubcopilot.com/mcp/"),
    )

    message_text = "\n".join(str(msg.text) for msg in outcome.messages)
    assert "Failed to connect MCP server" in message_text
    assert "MCP OAuth authorization failed" in message_text
    assert "--client-metadata-url" in message_text
    assert "--auth <token>" in message_text
    assert "GitHub Copilot MCP" in message_text


@pytest.mark.asyncio
async def test_handle_mcp_connect_non_oauth_timeout_does_not_add_oauth_guidance() -> None:
    manager = _Runtime(
        attach_error=RuntimeError(
            "MCP Server: 'desktop-commander': Startup timed out after 10.0s (non-OAuth startup budget)\n\nTry increasing --timeout or verify server/network startup."
        )
    )
    ctx = _ctx()

    async def _capture_progress(_message: str) -> None:
        return None

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("@wonderwhy-er/desktop-commander@latest"),
        on_progress=_capture_progress,
    )

    message_text = "\n".join(str(msg.text) for msg in outcome.messages)
    assert "Failed to connect MCP server" in message_text
    assert "fast-agent auth mcp login" not in message_text
    assert "OAuth could not be completed in this connection mode" not in message_text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("uvx croncierge", 15),
        ("npx demo", 15),
        ("python server.py", 15),
        ("--timeout 10 uvx croncierge", 10),
    ],
)
async def test_stdio_connect_default_and_explicit_timeout(command: str, expected: int) -> None:
    manager = _Runtime()
    await mcp_runtime.handle_mcp_connect(
        _ctx(), manager=manager, agent_name="main", request=_request(command)
    )
    assert manager.last_options is not None
    assert manager.last_options.startup_timeout_seconds == expected


@pytest.mark.asyncio
async def test_handle_mcp_connect_defaults_url_oauth_timeout_to_30_seconds() -> None:
    manager = _Runtime()
    ctx = _ctx()

    await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("https://example.com"),
    )

    assert manager.last_options is not None
    assert manager.last_options.startup_timeout_seconds == 30.0


@pytest.mark.asyncio
async def test_handle_mcp_connect_defaults_url_no_oauth_timeout_to_10_seconds() -> None:
    manager = _Runtime()
    ctx = _ctx()

    await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("https://example.com --no-oauth"),
    )

    assert manager.last_options is not None
    assert manager.last_options.startup_timeout_seconds == 10.0


@pytest.mark.asyncio
async def test_startup_summary_reports_only_requested_attachments_in_cli_order() -> None:
    from mcp_types import ServerCapabilities

    from fast_agent.mcp.aggregator_status import ServerStatus
    from fast_agent.mcp.events_extension import EVENTS_EXTENSION
    from fast_agent.mcp.tasks_extension import TASKS_EXTENSION

    class Catalog:
        def cached_server_status(self) -> dict[str, ServerStatus]:
            return {
                "other": ServerStatus(server_name="other", is_connected=True),
                "local": ServerStatus(server_name="local", tools_count=1, is_connected=True),
                "offline": ServerStatus(server_name="offline", is_connected=False),
                "clocks": ServerStatus(
                    server_key="timer",
                    server_name="clocks",
                    is_connected=True,
                    tools_count=2,
                    skills_count=1,
                ),
            }

        def cached_capabilities(self, key: str) -> ServerCapabilities | None:
            if key == "timer":
                return ServerCapabilities(extensions={EVENTS_EXTENSION: {}, TASKS_EXTENSION: {}})
            return None

    summaries = await mcp_runtime.startup_connect_summaries(
        SimpleNamespace(aggregator=Catalog()), ["timer", "offline", "local", "timer"]
    )
    assert [line.plain for line in summaries] == [
        "clocks connected · 2 tools · 1 skill · events · tasks",
        "local connected · 1 tool",
    ]


@pytest.mark.asyncio
async def test_handle_mcp_connect_emits_events_hint_when_supported() -> None:
    class _EventsRuntime(_Runtime):
        async def attach(
            self,
            agent_name: str,
            server_key: str,
            config: MCPServerSettings | None = None,
            options: MCPAttachOptions | None = None,
        ) -> MCPAttachResult:
            result = await super().attach(agent_name, server_key, config, options)
            return MCPAttachResult(
                server_name=result.server_name,
                transport=result.transport,
                attached=result.attached,
                already_attached=result.already_attached,
                tools_added=result.tools_added,
                prompts_added=result.prompts_added,
                warnings=result.warnings,
                events_supported=True,
                tasks_supported=True,
            )

    manager = _EventsRuntime()
    ctx = _ctx()

    outcome = await mcp_runtime.handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=_request("--name jobs https://example.com --no-oauth"),
    )

    assert str(outcome.messages[0].text) == "jobs connected · 1 tool · 1 prompt · events · tasks"
    assert not any("Events are available:" in str(msg.text) for msg in outcome.messages)
    assert not any("Tasks are available:" in str(msg.text) for msg in outcome.messages)
