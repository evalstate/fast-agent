import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import anyio
import pytest
from mcp.client import CacheMode
from mcp_types import (
    ListPromptsResult,
    ListResourcesResult,
    ListToolsResult,
    Prompt,
    ReadResourceResult,
    Resource,
    ServerCapabilities,
    TextResourceContents,
    Tool,
)

from fast_agent.config import MCPServerSettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ServerInitializationError
from fast_agent.mcp.app_integrations import AppServerConfig
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.definition_tags import ServerToolCacheState
from fast_agent.mcp.mcp_aggregator import (
    MCPAggregator,
    MCPAttachOptions,
    NamespacedTool,
    _AttachmentDiscovery,
)
from fast_agent.mcp.oauth_client import OAuthCallbackTimeoutError
from fast_agent.mcp.server_entry import McpServerDraft
from fast_agent.mcp.server_lifecycle import ServerPhase
from fast_agent.mcp.skills_extension import ListSkillsResult, SkillEntry, SkillResource
from fast_agent.mcp.stdio_startup import observe_stdio_startups
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.ui.console_display import ConsoleDisplay
from tests.support.mcp_lifecycle import seed_attachment

if TYPE_CHECKING:
    from fast_agent.mcp.mcp_connection_manager import MCPConnectionManager


def _build_context(configs: dict[str, MCPServerSettings]) -> Context:
    registry = ServerRegistry()
    for name, config in configs.items():
        registry.register_central(name, config)
    return Context(server_registry=registry)


class _RecordingAggregator(MCPAggregator):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.attach_calls: list[str] = []
        self.errors: dict[str, BaseException] = {}

    async def get_capabilities(self, server_name: str):
        return ServerCapabilities.model_validate({"tools": {}})

    async def run_on_server(self, server_name, call, *, detail_label=None, **kwargs):
        assert detail_label == "list_tools"
        self.attach_calls.append(server_name)
        if server_name in self.errors:
            raise self.errors[server_name]
        return ListToolsResult(tools=[Tool(name="ping", input_schema={})])


@pytest.mark.asyncio
async def test_session_package_edits_survive_failed_attachment_and_disconnect() -> None:
    settings = Settings()
    settings._fast_agent_no_home = True
    registry = ServerRegistry(settings)
    context = Context(config=settings, server_registry=registry)
    async with _RecordingAggregator(
        server_names=[], context=context, connection_persistence=False
    ) as agent:
        config = agent.mcp_config
        first = config.save(McpServerDraft("pkg", "npx", "-y @example/docs --path 'a b'"))
        assert not agent.attach_calls
        agent.errors["pkg"] = ConnectionError("offline")
        with pytest.raises(ConnectionError, match="offline"):
            await agent.attach_server(server_name="pkg")
        assert config.get("pkg") == first
        del agent.errors["pkg"]
        await agent.attach_server(server_name="pkg")
        attached = agent.attached_server_configs()["pkg"]
        assert attached.command == "npx"
        assert attached.args == ["-y", "@example/docs", "--path", "a b"]
        await agent.detach_server("pkg")

        updated = config.save(McpServerDraft("pkg", "uvx", "docs@1.0"), replacing=config.get("pkg"))
        await agent.attach_server(server_name="pkg")
        current = agent.attached_server_configs()["pkg"]
        assert current.command == "uvx" and current.args == ["docs@1.0"]
        await agent.detach_server("pkg")
        config.remove(updated)
        assert agent.list_configured_detached_servers() == []
        assert not registry.registry


@pytest.mark.asyncio
async def test_load_servers_defers_lazy_servers_until_forced() -> None:
    context = _build_context(
        {
            "alpha": MCPServerSettings(name="alpha", transport="stdio", command="echo"),
            "beta": MCPServerSettings(
                name="beta", transport="stdio", command="echo", load_on_start=False
            ),
        }
    )

    aggregator = _RecordingAggregator(
        server_names=["alpha", "beta"],
        connection_persistence=False,
        context=context,
    )

    await aggregator.load_servers()

    assert aggregator.attach_calls == ["alpha"]
    assert aggregator.list_attached_servers() == ["alpha"]

    await aggregator.load_servers(force_connect=True)

    assert aggregator.attach_calls == ["alpha", "alpha", "beta"]
    assert aggregator.list_attached_servers() == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_load_servers_rolls_back_cli_owned_startup_batch() -> None:
    registry = ServerRegistry()
    configs = {
        name: MCPServerSettings(name=name, transport="stdio", command="echo")
        for name in ("alpha", "beta")
    }
    registry.register_runtime_batch(configs, owner="cli-startup")
    aggregator = _RecordingAggregator(
        server_names=["alpha", "beta"],
        connection_persistence=False,
        context=Context(server_registry=registry),
    )

    aggregator.errors["beta"] = RuntimeError("beta failed")
    with pytest.raises(RuntimeError, match="beta failed"):
        await aggregator.load_servers()

    assert not registry.get_attachment_owners("alpha")
    assert aggregator.list_attached_servers() == []
    assert registry.registry == {}


@pytest.mark.asyncio
async def test_interactive_startup_keeps_healthy_tools_and_failed_targets_until_close() -> None:
    registry = ServerRegistry()
    configs = {
        name: MCPServerSettings(name=name, command="echo")
        for name in ("first", "broken", "last", "offline")
    }
    registry.register_runtime_batch(configs, owner="cli-startup")
    settings = Settings()
    settings._mcp_startup_mode = "interactive"
    settings._fast_agent_no_home = True
    attempts: list[str] = []
    errors = {"broken": "missing dependency", "offline": "connection refused"}

    class Servers(MCPAggregator):
        async def get_capabilities(self, server_name: str):
            return ServerCapabilities.model_validate({"tools": {}})

        async def run_on_server(self, server_name, call, *, detail_label=None, **kwargs):
            assert detail_label == "list_tools"
            attempts.append(server_name)
            if server_name in errors:
                raise ServerInitializationError(
                    "Server unavailable",
                    "Authorization: Bearer secret",
                    stdio_stderr=f"Recent stderr from stdio server:\n  {errors[server_name]}",
                )
            return ListToolsResult(tools=[Tool(name="ping", input_schema={})])

    async with Servers(
        server_names=list(configs),
        context=Context(server_registry=registry, config=settings),
        connection_persistence=False,
    ) as agg:
        assert agg.list_attached_servers() == ["first", "last"]
        assert attempts == list(configs)
        assert {t.name for t in (await agg.list_tools()).tools} == {"first__ping", "last__ping"}
        assert not registry.get_attachment_owners("broken")
        assert "cli-startup" not in registry.get_runtime_owners("broken")
        assert agg.cached_server_status()["broken"].is_connected is False
        failed = (await agg.collect_server_status())["broken"]
        assert failed.error_message == "missing dependency"
        assert failed.startup_failure and "secret" not in failed.startup_failure.details
        assert attempts.count("broken") == attempts.count("offline") == 1
        attempts.clear()

        errors["broken"] = "still unavailable"
        with pytest.raises(ServerInitializationError):
            await agg.attach_server(server_name="broken")
        assert agg.cached_server_status()["broken"].error_message == "still unavailable"

        del errors["broken"]
        await agg.attach_server(server_name="broken")
        assert attempts == ["broken", "broken"]
        assert [s.key for s in agg.mcp_server_inventory().servers if s.failure] == ["offline"]
        assert (await agg.collect_server_status())["broken"].startup_failure is None
        assert {t.name for t in (await agg.list_tools()).tools} == {
            "first__ping",
            "last__ping",
            "broken__ping",
        }
        assert "offline" not in attempts

    assert registry.registry == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["central", "cli", "ad-hoc"])
async def test_disconnect_failed_server_frees_only_runtime_names(origin: str) -> None:
    settings = Settings()
    settings._mcp_startup_mode = "interactive"
    registry = ServerRegistry()
    original = MCPServerSettings(name="docs", command="typo")
    if origin == "cli":
        registry.register_runtime("docs", original, owner="cli-startup")
    elif origin == "central":
        registry.register_central("docs", original)
    agg = _RecordingAggregator(
        server_names=[] if origin == "ad-hoc" else ["docs"],
        context=Context(config=settings, server_registry=registry),
        connection_persistence=False,
    )
    agg.errors["docs"] = ConnectionError("missing launcher")
    await agg.load_servers()
    if origin == "ad-hoc":
        agg.errors.clear()
        await agg.attach_server(server_name="docs", server_config=original)
        agg.errors["docs"] = ConnectionError("launcher went away")
        with pytest.raises(ConnectionError):
            await agg.attach_server(
                server_name="docs", options=MCPAttachOptions(force_reconnect=True)
            )

    assert agg.mcp_server_inventory().failure("docs")
    assert (await agg.detach_server("docs")).detached
    assert not (await agg.detach_server("docs")).detached
    assert not agg.mcp_server_inventory().reconnectable
    assert "docs" not in agg.cached_server_status()
    assert not registry.get_attachment_owners("docs")
    assert not registry.get_runtime_owners("docs")
    agg.errors.clear()
    if origin == "central":
        assert registry.get_server_config("docs") == original
        assert agg.list_configured_detached_servers() == ["docs"]
        await agg.attach_server(server_name="docs")
    else:
        assert "docs" not in registry.registry
        assert not agg.list_configured_detached_servers()
        await agg.load_servers(force_connect=True)
        fixed = MCPServerSettings(name="docs", command="corrected")
        await agg.attach_server(server_name="docs", server_config=fixed)
        assert registry.get_server_config("docs") == fixed
    assert agg.list_attached_servers() == ["docs"]
    await agg.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        anyio.EndOfStream(),
        anyio.ClosedResourceError(),
        anyio.BrokenResourceError(),
        OAuthCallbackTimeoutError("authorization timed out"),
    ],
)
async def test_discovery_io_failure_is_retryable_only_in_interactive_startup(
    error: Exception,
) -> None:
    context = _build_context(
        {key: MCPServerSettings(name=key, command="echo") for key in ("ok", "bad")}
    )
    context.config = Settings()
    agg = _RecordingAggregator(
        server_names=["ok", "bad"], context=context, connection_persistence=False
    )
    agg.errors["bad"] = error
    with pytest.raises(type(error)):
        await agg.load_servers()
    assert not agg.mcp_server_inventory().reconnectable
    context.config._mcp_startup_mode = "interactive"
    await agg.load_servers()
    assert agg.list_attached_servers() == ["ok"]
    assert agg.mcp_server_inventory().failure("bad")
    agg.errors.clear()
    await agg.attach_server(server_name="bad")
    assert agg.list_attached_servers() == ["ok", "bad"]
    await agg.close()


@pytest.mark.asyncio
async def test_failure_cannot_be_reopened_by_probes_or_background_operations() -> None:
    context = _build_context({"key": MCPServerSettings(name="alias", command="echo")})
    context.config = Settings()
    context.config._mcp_startup_mode = "interactive"
    attempts: list[str] = []

    class Manager:
        async def get_server(self, name, **kwargs):
            attempts.append(name)
            raise ConnectionError("offline")

        async def disconnect_server(self, name):
            pass

    async def operation(client):
        raise AssertionError("unexpected operation")

    agg = MCPAggregator(server_names=["key"], context=context)
    agg._persistent_connection_manager = cast("MCPConnectionManager", Manager())
    await agg.load_servers()
    assert await agg.get_capabilities("alias") is None
    with pytest.raises(ValueError, match="explicit reconnect"):
        await agg.run_on_server("key", operation, operation_type="tools/list", replay_safe=True)
    assert attempts == ["key"]
    inventory = agg.mcp_server_inventory()
    assert inventory.resolve("alias") in inventory.reconnectable
    await agg.close()


@pytest.mark.asyncio
async def test_interactive_publication_error_is_fatal_and_rolls_back_whole_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ServerRegistry()
    configs = {key: MCPServerSettings(name=key, command="echo") for key in ("first", "last")}
    registry.register_runtime_batch(configs, owner="cli-startup")
    settings = Settings()
    settings._mcp_startup_mode = "interactive"
    agg = _RecordingAggregator(
        server_names=list(configs),
        context=Context(config=settings, server_registry=registry),
        connection_persistence=False,
    )

    def persist(name, fetched):
        if name == "last":
            assert agg.list_attached_servers() == ["first"]
            raise OSError("failed writing local catalog")

    monkeypatch.setattr(agg, "_persist_server_tools_snapshot", persist)
    with pytest.raises(OSError, match="local catalog"):
        await agg.load_servers()
    assert not agg.initialized
    assert not agg.mcp_server_inventory().reconnectable
    assert not agg.get_tool_cache_states()
    assert not registry.registry
    for key in configs:
        assert not registry.get_attachment_owners(key)
        assert registry.get_server_capabilities(key) is None


@pytest.mark.asyncio
async def test_failed_publication_leaves_other_owners_capabilities_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _build_context({"docs": MCPServerSettings(name="docs", command="echo")})
    first = _RecordingAggregator(
        server_names=["docs"], context=context, connection_persistence=False
    )
    await first.load_servers()
    registry = context.server_registry
    assert registry is not None
    original = registry.get_server_capabilities("docs")
    assert original is not None

    second = _RecordingAggregator(server_names=[], context=context, connection_persistence=False)

    async def changed(name):
        return ServerCapabilities.model_validate({"tools": {"listChanged": True}})

    def persist(name, fetched):
        raise OSError("failed writing catalog")

    monkeypatch.setattr(second, "get_capabilities", changed)
    monkeypatch.setattr(second, "_persist_server_tools_snapshot", persist)
    with pytest.raises(OSError, match="writing catalog"):
        await second.attach_server(server_name="docs")
    assert registry.get_server_capabilities("docs") == original
    assert len(registry.get_attachment_owners("docs")) == 1
    await first.close()


@pytest.mark.asyncio
async def test_late_rollback_restores_tools_shadowed_by_a_display_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _build_context({"docs": MCPServerSettings(name="docs", command="echo")})
    agg = _RecordingAggregator(server_names=["docs"], context=context, connection_persistence=False)
    await agg.load_servers()
    before = agg.mcp_server_inventory()

    def persist(name, fetched):
        if name == "shadow":
            raise RuntimeError("commit interrupted")

    monkeypatch.setattr(agg, "_persist_server_tools_snapshot", persist)
    with pytest.raises(RuntimeError, match="commit interrupted"):
        await agg.attach_server(
            server_name="shadow", server_config=MCPServerSettings(name="docs", command="other")
        )

    assert agg.mcp_server_inventory().servers == before.servers
    assert agg._namespaced_tool_map["docs__ping"].server_name == "docs"
    assert [t.name for t in (await agg.list_tools()).tools] == ["docs__ping"]
    assert context.server_registry is not None
    assert context.server_registry.get_server_config("shadow") is None
    assert context.server_registry.get_server_capabilities("shadow") is None
    assert not context.server_registry.get_attachment_owners("shadow")


@pytest.mark.asyncio
async def test_cancelled_retry_keeps_the_selected_alias_and_its_diagnostic() -> None:
    registry = ServerRegistry()
    configs = {key: MCPServerSettings(name="docs", command=key) for key in ("docs", "card_docs")}
    registry.register_runtime_batch(configs, owner="cli-startup")
    settings = Settings()
    settings._mcp_startup_mode = "interactive"
    agg = _RecordingAggregator(
        server_names=list(configs),
        context=Context(config=settings, server_registry=registry),
        connection_persistence=False,
    )
    agg.errors["card_docs"] = ConnectionError("offline")
    async with agg:
        initial = agg.mcp_server_inventory()
        failure = initial.failure("card_docs")
        assert failure is not None
        with pytest.raises(ValueError, match="Ambiguous"):
            initial.resolve("docs")
        assert initial.resolve("docs [card_docs]") == initial.failed[0]
        assert set(agg.cached_server_status()) == {"docs [docs]", "docs [card_docs]"}
        assert not registry.get_attachment_owners("card_docs")
        agg.errors["card_docs"] = asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await agg.attach_server(server_name="card_docs")
        assert agg.mcp_server_inventory().failure("card_docs") is failure
        assert agg.attached_server_keys == ("docs",)
        assert registry.get_server_config("card_docs") is not None
        agg.errors.clear()
        await agg.attach_server(server_name="card_docs")
        assert agg.attached_server_keys == ("docs", "card_docs")
        assert agg.mcp_server_inventory().failure("card_docs") is None
        assert initial.failure("card_docs") is failure
        assert agg.attach_calls == ["docs", "card_docs", "card_docs", "card_docs"]
    assert not registry.registry


@pytest.mark.asyncio
async def test_cancelled_reconnect_does_not_resurrect_a_dead_attachment() -> None:
    context = _build_context({})
    assert context.server_registry is not None
    async with _RecordingAggregator(
        server_names=[], context=context, connection_persistence=False
    ) as agg:
        await agg.attach_server(
            server_name="extra", server_config=MCPServerSettings(name="extra", command="echo")
        )
        agg.errors["extra"] = asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await agg.attach_server(
                server_name="extra", options=MCPAttachOptions(force_reconnect=True)
            )
        assert not agg.list_attached_servers()
        assert not (await agg.list_tools()).tools
        inventory = agg.mcp_server_inventory()
        assert inventory.resolve("extra") in inventory.reconnectable
        assert not context.server_registry.get_attachment_owners("extra")
        agg.errors.clear()
        await agg.attach_server(server_name="extra")
        assert [t.name for t in (await agg.list_tools()).tools] == ["extra__ping"]
    assert not context.server_registry.registry


@pytest.mark.asyncio
async def test_cancelled_reload_keeps_owned_definitions_including_lazy_clients() -> None:
    registry = ServerRegistry()
    configs = {
        key: MCPServerSettings(name=key, command="echo", load_on_start=key != "lazy")
        for key in ("first", "last", "lazy")
    }
    registry.register_runtime_batch(configs, owner="cli-startup")
    async with _RecordingAggregator(
        server_names=list(configs),
        context=Context(config=Settings(), server_registry=registry),
        connection_persistence=False,
    ) as agg:
        assert agg.attached_server_keys == ("first", "last")
        assert "cli-startup" not in registry.get_runtime_owners("lazy")
        agg.errors["last"] = asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await agg.load_servers(force_connect=True)
        assert not agg.initialized
        assert not agg.attached_server_keys
        assert registry.registry.keys() == configs.keys()
        assert not any(registry.get_attachment_owners(key) for key in configs)
        agg.errors.clear()
        await agg.load_servers(force_connect=True)
        assert agg.attached_server_keys == ("first", "last", "lazy")
    assert not registry.registry


@pytest.mark.asyncio
async def test_interactive_startup_still_rejects_unknown_server() -> None:
    settings = Settings()
    settings._mcp_startup_mode = "interactive"
    agg = MCPAggregator(
        server_names=["missing"],
        context=Context(config=settings, server_registry=ServerRegistry()),
        connection_persistence=False,
    )
    with pytest.raises(ValueError, match="not found in registry"):
        await agg.load_servers()
    assert not any(s.failure for s in agg.mcp_server_inventory().servers)


@pytest.mark.asyncio
async def test_detach_server_removes_runtime_indexes() -> None:
    context = _build_context({})

    aggregator = MCPAggregator(
        server_names=["alpha"],
        connection_persistence=False,
        context=context,
    )

    namespaced_tool = NamespacedTool(
        tool=Tool(name="demo", input_schema={"type": "object"}),
        server_name="alpha",
        namespaced_tool_name="alpha.demo",
    )
    seed_attachment(aggregator, "alpha")
    aggregator._namespaced_tool_map = {"alpha.demo": namespaced_tool}
    aggregator._server_to_tool_map = {"alpha": [namespaced_tool]}
    aggregator._prompt_cache = {"alpha": []}
    aggregator._app_integration_configs = {"alpha": AppServerConfig(server_name="alpha")}

    result = await aggregator.detach_server("alpha")

    assert result.detached is True
    assert result.tools_removed == ["alpha.demo"]
    assert result.prompts_removed == []
    assert aggregator.list_attached_servers() == []
    assert aggregator._namespaced_tool_map == {}
    assert aggregator._server_to_tool_map == {}
    assert aggregator._prompt_cache == {}
    assert aggregator._app_integration_configs == {}


def test_list_configured_detached_servers_includes_registry_entries() -> None:
    context = _build_context(
        {
            "alpha": MCPServerSettings(name="alpha", transport="stdio", command="echo"),
            "beta": MCPServerSettings(name="beta", transport="stdio", command="echo"),
        }
    )

    aggregator = MCPAggregator(
        server_names=["alpha"],
        connection_persistence=False,
        context=context,
    )
    seed_attachment(aggregator, "alpha")

    assert aggregator.list_configured_detached_servers() == ["beta"]


def test_inventory_does_not_offer_another_agents_runtime_servers_as_configuration() -> None:
    context = _build_context({"docs": MCPServerSettings(name="docs", command="echo")})
    registry = context.server_registry
    assert registry is not None
    registry.register_runtime("client", MCPServerSettings(name="docs", command="echo"), owner="one")
    first = MCPAggregator(server_names=["client"], context=context)
    second = MCPAggregator(server_names=[], context=context)

    assert first.list_configured_detached_servers() == ["docs [client]", "docs [docs]"]
    assert second.list_configured_detached_servers() == ["docs"]


@pytest.mark.asyncio
async def test_command_runtime_cannot_adopt_a_peer_definition_by_name() -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.mcp.runtime import AgentMcpRuntime

    context = _build_context({})
    registry = context.server_registry
    assert registry is not None
    registry.register_runtime(
        "client", MCPServerSettings(name="client", command="echo"), owner="one"
    )
    agent = McpAgent(AgentConfig("second"), context=context)
    runtime = AgentMcpRuntime(lambda _: agent)

    with pytest.raises(ValueError, match="not found"):
        await runtime.attach("second", "client")
    assert registry.get_runtime_owners("client") == {"one"}


@pytest.mark.asyncio
async def test_shared_startup_definition_can_be_reattached_only_by_its_selected_agents() -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.mcp.runtime import AgentMcpRuntime

    context = _build_context({})
    registry = context.server_registry
    assert registry is not None
    config = MCPServerSettings(name="shared", command="echo")
    registry.register_runtime("shared", config, owner="cli-startup")
    agents = {
        name: McpAgent(AgentConfig(name), context=context) for name in ("one", "two", "other")
    }
    for name in ("one", "two"):
        agent = agents[name]
        agent._aggregator = _RecordingAggregator(
            server_names=["shared"], connection_persistence=False, context=context
        )
        await agent.aggregator.load_servers()
    runtime = AgentMcpRuntime(agents.__getitem__)
    assert (await runtime.detach("one", "shared")).detached
    assert (await runtime.inventory("one")).resolve("shared") is not None
    assert (await runtime.attach("one", "shared")).attached
    assert (await runtime.inventory("other")).resolve("shared") is None
    with pytest.raises(ValueError, match="not found"):
        await runtime.attach("other", "shared")

    await runtime.detach("one", "shared")
    await runtime.detach("two", "shared")
    assert (await runtime.inventory("one")).resolve("shared") is None
    registry.register_runtime("shared", config, owner="unrelated")
    assert (await runtime.inventory("one")).resolve("shared") is None


def test_detached_definition_label_round_trips_without_shadowing_an_active_server() -> None:
    context = _build_context(
        {
            "docs": MCPServerSettings(name="docs", command="one"),
            "card_docs": MCPServerSettings(name="docs", command="two"),
        }
    )
    aggregator = MCPAggregator(
        server_names=["card_docs"], connection_persistence=False, context=context
    )
    seed_attachment(aggregator, "card_docs")
    inventory = aggregator.mcp_server_inventory()
    assert aggregator.list_configured_detached_servers() == ["docs [docs]"]
    assert inventory.resolve("docs [docs]") in inventory.attachable
    assert inventory.resolve("docs [card_docs]") in inventory.reconnectable
    with pytest.raises(ValueError, match="Ambiguous"):
        inventory.resolve("docs")


def test_supplemental_attached_servers_are_not_reported_as_detached() -> None:
    context = _build_context(
        {
            "alpha": MCPServerSettings(name="alpha", transport="stdio", command="echo"),
            "stripe": MCPServerSettings(
                name="stripe",
                management="provider",
                transport="http",
                url="https://mcp.stripe.com",
            ),
        }
    )

    aggregator = MCPAggregator(
        server_names=["alpha"],
        connection_persistence=False,
        context=context,
    )
    seed_attachment(aggregator, "alpha")
    aggregator.set_supplemental_attached_servers(["stripe"])

    assert aggregator.list_attached_servers() == ["alpha", "stripe"]
    assert aggregator.list_configured_detached_servers() == []


@pytest.mark.asyncio
async def test_fetch_server_tools_optimistic_fallback_when_capability_missing() -> None:
    context = _build_context({})

    class _FallbackAggregator(MCPAggregator):
        async def server_supports_feature(self, server_name: str, feature: str) -> bool:
            del server_name, feature
            return False

        async def run_on_server(self, server_name, call, *, detail_label=None, **kwargs):
            return ListToolsResult(tools=[Tool(name="echo", input_schema={"type": "object"})])

    aggregator = _FallbackAggregator(
        server_names=["alpha"],
        connection_persistence=False,
        context=context,
    )

    snapshot = await aggregator._fetch_server_tools_snapshot("alpha")
    assert [tool.name for tool in snapshot.tools] == ["echo"]
    assert snapshot.is_partial is False


@pytest.mark.asyncio
async def test_runtime_server_is_published_only_after_discovery() -> None:
    context = _build_context({})

    class _CapabilityAwareAggregator(MCPAggregator):
        async def get_capabilities(self, server_name: str):
            del server_name
            return ServerCapabilities.model_validate({"tools": {}, "prompts": {}})

        async def run_on_server(self, server_name, call, *, detail_label=None, **kwargs):
            if detail_label == "list_tools":
                assert context.server_registry is not None
                assert context.server_registry.get_server_config("runtime") is None
                return ListToolsResult(tools=[Tool(name="echo", input_schema={"type": "object"})])
            if detail_label == "list_prompts":
                assert context.server_registry is not None
                assert context.server_registry.get_server_config("runtime") is None
                return SimpleNamespace(prompts=[SimpleNamespace(name="demo-prompt")])
            raise AssertionError(f"Unexpected MCP method: {detail_label}")

    aggregator = _CapabilityAwareAggregator(
        server_names=[],
        connection_persistence=False,
        context=context,
    )

    result = await aggregator.attach_server(
        server_name="runtime",
        server_config=MCPServerSettings(name="runtime", transport="stdio", command="echo"),
        options=MCPAttachOptions(),
    )

    assert len(result.tools_added) == 1
    assert result.tools_added[0].endswith("echo")
    assert result.prompts_added == ["demo-prompt"]
    assert result.tools_total == 1
    assert result.prompts_total == 1
    assert aggregator.server_names == ["runtime"]
    assert context.server_registry is not None
    assert context.server_registry.get_server_origin("runtime") == "runtime"
    assert aggregator.cached_server_status()["runtime"].is_connected is None


@pytest.mark.asyncio
@pytest.mark.parametrize("connection_persistence", [False, True])
@pytest.mark.parametrize("failure", ["exception", "cancel"])
async def test_attachment_discovery_failure_rolls_back_transaction(
    connection_persistence: bool,
    failure: str,
) -> None:
    context = _build_context({})
    disconnected: list[str] = []

    class _Manager:
        async def disconnect_server(self, server_name: str) -> None:
            disconnected.append(server_name)

    class _FailingAggregator(MCPAggregator):
        async def _connect_persistent_server(self, server_name, server_config, attach_options):
            del server_name, server_config, attach_options

        async def get_capabilities(self, server_name: str):
            del server_name
            return ServerCapabilities.model_validate({"tools": {}, "prompts": {}})

        async def run_on_server(self, server_name, call, *, detail_label=None, **kwargs):
            if detail_label == "list_tools":
                return ListToolsResult(tools=[Tool(name="staged", input_schema={"type": "object"})])
            if detail_label == "list_prompts":
                if failure == "cancel":
                    raise asyncio.CancelledError
                raise RuntimeError("discovery failed")
            raise AssertionError(detail_label)

    aggregator = _FailingAggregator(
        server_names=[],
        connection_persistence=connection_persistence,
        context=context,
    )
    if connection_persistence:
        aggregator._persistent_connection_manager = cast("MCPConnectionManager", _Manager())
    aggregator._capabilities_cache["runtime"] = ServerCapabilities()
    assert context.server_registry is not None
    context.server_registry.set_server_capabilities("runtime", ServerCapabilities())

    error = asyncio.CancelledError if failure == "cancel" else RuntimeError
    with pytest.raises(error):
        await aggregator.attach_server(
            server_name="runtime",
            server_config=MCPServerSettings(
                name="runtime",
                transport="stdio",
                command="echo",
            ),
        )

    assert context.server_registry.get_server_config("runtime") is None
    assert context.server_registry.get_server_capabilities("runtime") is None
    assert "runtime" not in aggregator._capabilities_cache
    assert aggregator.list_attached_servers() == []
    assert aggregator.server_names == []
    assert aggregator._namespaced_tool_map == {}
    assert aggregator._prompt_cache == {}
    assert disconnected == (["runtime"] if connection_persistence else [])


@pytest.mark.asyncio
async def test_failed_forced_reconnect_clears_stale_attachment_indexes() -> None:
    config = MCPServerSettings(name="central", transport="stdio", command="echo")
    context = _build_context({"central": config})

    class _FailingAggregator(MCPAggregator):
        async def _connect_persistent_server(self, server_name, server_config, attach_options):
            del server_name, server_config, attach_options
            raise RuntimeError("reconnect failed")

    aggregator = _FailingAggregator(
        server_names=["central"],
        connection_persistence=True,
        context=context,
    )
    tool = NamespacedTool(
        tool=Tool(name="stale", input_schema={"type": "object"}),
        server_name="central",
        namespaced_tool_name="central-stale",
    )
    seed_attachment(aggregator, "central")
    aggregator._server_to_tool_map["central"] = [tool]
    aggregator._namespaced_tool_map[tool.namespaced_tool_name] = tool

    with pytest.raises(RuntimeError, match="reconnect failed"):
        await aggregator.attach_server(
            server_name="central",
            options=MCPAttachOptions(force_reconnect=True),
        )

    assert aggregator.list_attached_servers() == []
    assert aggregator.server_names == []
    assert aggregator._server_to_tool_map == {}
    assert aggregator._namespaced_tool_map == {}
    assert context.server_registry is not None
    assert context.server_registry.get_server_origin("central") == "central"


@pytest.mark.asyncio
async def test_attachment_reconnect_override_is_local_and_not_published() -> None:
    context = _build_context({})
    supplied = MCPServerSettings(
        name="runtime",
        transport="stdio",
        command="echo",
        reconnect_on_disconnect=False,
    )

    offline = False

    class _OverrideAggregator(MCPAggregator):
        async def get_capabilities(self, server_name: str):
            config = self._server_config(server_name)
            assert config is not None
            assert config.reconnect_on_disconnect is True
            if offline:
                raise ConnectionError("offline")
            return ServerCapabilities()

        async def run_on_server(self, server_name, call, *, detail_label=None, **kwargs):
            if detail_label == "list_tools":
                return ListToolsResult(tools=[])
            raise AssertionError(detail_label)

    aggregator = _OverrideAggregator(
        server_names=[],
        connection_persistence=False,
        context=context,
    )
    await aggregator.attach_server(
        server_name="runtime",
        server_config=supplied,
        options=MCPAttachOptions(reconnect_on_disconnect=True),
    )

    offline = True
    with pytest.raises(ConnectionError, match="offline"):
        await aggregator.attach_server(
            server_name="runtime", options=MCPAttachOptions(force_reconnect=True)
        )
    offline = False
    await aggregator.attach_server(server_name="runtime")

    assert supplied.reconnect_on_disconnect is False
    assert context.server_registry is not None
    published = context.server_registry.get_server_config("runtime")
    assert published is not None
    assert published.reconnect_on_disconnect is False
    attached = aggregator._server_config("runtime")
    assert attached is not None
    assert attached.reconnect_on_disconnect is True


@pytest.mark.asyncio
async def test_detach_removes_only_runtime_owned_definition() -> None:
    context = _build_context(
        {"central": MCPServerSettings(name="central", transport="stdio", command="echo")}
    )
    assert context.server_registry is not None
    context.server_registry.register_card(
        "card",
        MCPServerSettings(name="card", transport="stdio", command="echo"),
    )
    aggregator = MCPAggregator(
        server_names=["central", "card", "runtime"],
        connection_persistence=False,
        context=context,
    )
    context.server_registry.register_runtime(
        "runtime",
        MCPServerSettings(name="runtime", transport="stdio", command="echo"),
        owner=aggregator._attachment_owner,
    )
    for key in ("central", "card", "runtime"):
        seed_attachment(aggregator, key)

    for name in ["central", "card", "runtime"]:
        result = await aggregator.detach_server(name)
        assert result.detached is True

    assert context.server_registry.get_server_config("central") is not None
    assert context.server_registry.get_server_config("card") is not None
    assert context.server_registry.get_server_config("runtime") is None


@pytest.mark.asyncio
async def test_interactive_startup_definition_transfers_to_attachment_owner() -> None:
    context = _build_context({})
    aggregator = _RecordingAggregator(
        server_names=["runtime"],
        connection_persistence=False,
        context=context,
    )
    assert context.server_registry is not None
    config = MCPServerSettings(name="runtime", transport="stdio", command="echo")
    context.server_registry.register_runtime("runtime", config, owner="cli-startup")
    await aggregator.load_servers()

    assert context.server_registry.get_runtime_owners("runtime") == frozenset(
        {aggregator._attachment_owner}
    )

    await aggregator.detach_server("runtime")

    assert context.server_registry.get_server_config("runtime") is None


@pytest.mark.asyncio
async def test_subscription_refresh_uses_public_refresh_mode_and_commits_canonical_uris() -> None:
    context = _build_context(
        {"alpha": MCPServerSettings(name="alpha", transport="stdio", command="echo")}
    )

    class _RefreshContractAggregator(MCPAggregator):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.fail_resource_list = False

        async def get_capabilities(self, server_name: str) -> ServerCapabilities:
            del server_name
            return ServerCapabilities.model_validate(
                {
                    "tools": {"listChanged": True},
                    "prompts": {"listChanged": True},
                    "resources": {"subscribe": True, "listChanged": True},
                }
            )

        async def _execute_initial_server_operation(self, server_name, try_execute):

            async def list_tools(**kwargs):
                self.calls.append(("list_tools", kwargs))
                tool = Tool.model_validate(
                    {
                        "name": "render",
                        "inputSchema": {"type": "object"},
                        "_meta": {
                            "ui": {
                                "resourceUri": "ui://component/app",
                                "visibility": ["model", "app"],
                            }
                        },
                    }
                )
                return ListToolsResult(tools=[tool])

            async def list_prompts(**kwargs):
                self.calls.append(("list_prompts", kwargs))
                return ListPromptsResult(prompts=[Prompt(name="draft")])

            async def list_resources(**kwargs):
                self.calls.append(("list_resources", kwargs))
                if self.fail_resource_list:
                    raise RuntimeError("transient resource-list failure")
                return ListResourcesResult(
                    resources=[
                        Resource(name="App", uri="ui://component/app"),
                    ]
                )

            async def read_resource(**kwargs):
                self.calls.append(("read_resource", kwargs))
                return ReadResourceResult(
                    contents=[
                        TextResourceContents(
                            uri="ui://component/app",
                            mime_type="text/html;profile=mcp-app",
                            text="<html />",
                        )
                    ]
                )

            return await try_execute(
                SimpleNamespace(
                    connection_token=object(),
                    list_tools=list_tools,
                    list_prompts=list_prompts,
                    list_resources=list_resources,
                    read_resource=read_resource,
                )
            )

    aggregator = _RefreshContractAggregator(
        server_names=["alpha"],
        connection_persistence=False,
        context=context,
    )
    seed_attachment(aggregator, "alpha")
    runtime = MCPClientCallbackRuntime(
        server_name="alpha",
        server_config=context.server_registry.get_server_config("alpha")
        if context.server_registry
        else None,
        aggregator=aggregator,
    )

    uris = await runtime.refresh_subscription_state()

    assert uris == ("ui://component/app",)
    assert aggregator.selected_materialized_resource_uris("alpha") == uris
    assert set(aggregator._namespaced_tool_map) == {"alpha__render"}
    assert [prompt.name for prompt in aggregator._prompt_cache["alpha"]] == ["draft"]
    assert [method for method, _ in aggregator.calls] == [
        "list_tools",
        "list_prompts",
        "list_resources",
        "read_resource",
    ]
    assert all(args["cache_mode"] == "refresh" for _, args in aggregator.calls)

    committed = aggregator._app_integration_configs["alpha"]
    aggregator.fail_resource_list = True
    with pytest.raises(RuntimeError, match="transient resource-list failure"):
        await runtime.refresh_subscription_state()
    assert aggregator._app_integration_configs["alpha"] is committed


@pytest.mark.asyncio
async def test_card_tool_refresh_preserves_visible_namespace() -> None:
    context = _build_context({})
    assert context.server_registry is not None
    internal_name = "card-source-revision-docs"
    context.server_registry.register_card(
        internal_name,
        MCPServerSettings(name="docs", transport="stdio", command="echo"),
    )

    class _RefreshAggregator(MCPAggregator):
        async def server_supports_feature(self, server_name: str, feature: str) -> bool:
            del server_name
            return feature == "tools"

        async def run_on_server(self, *args, **kwargs):
            del args, kwargs
            return ListToolsResult(
                tools=[
                    Tool(
                        name="search",
                        input_schema={},
                        output_schema={
                            "type": "object",
                            "properties": {"matches": {"type": "array"}},
                        },
                    )
                ]
            )

    aggregator = _RefreshAggregator(
        server_names=[internal_name],
        connection_persistence=False,
        context=context,
    )

    class _SilentDisplay(ConsoleDisplay):
        async def show_tool_update(
            self,
            updated_server: str,
            agent_name: str | None = None,
        ) -> None:
            del updated_server, agent_name

    aggregator.display = _SilentDisplay(config=None)

    await aggregator._refresh_server_tools(internal_name)

    assert set(aggregator._namespaced_tool_map) == {"docs__search"}
    assert aggregator._namespaced_tool_map["docs__search"].tool.output_schema == {
        "type": "object",
        "properties": {"matches": {"type": "array"}},
    }


@pytest.mark.asyncio
async def test_card_grouped_apis_accept_and_return_visible_namespace() -> None:
    context = _build_context(
        {
            "docs": MCPServerSettings(
                name="docs",
                transport="stdio",
                command="unrelated-central",
            )
        }
    )
    assert context.server_registry is not None
    internal_name = "card-source-revision-docs"
    context.server_registry.register_card(
        internal_name,
        MCPServerSettings(name="docs", transport="stdio", command="echo"),
    )

    class _CollectionAggregator(MCPAggregator):
        async def server_supports_feature(self, server_name: str, feature: str) -> bool:
            del server_name, feature
            return True

        async def _execute_on_server(self, *args, **kwargs):
            del args, kwargs
            return ListToolsResult(tools=[Tool(name="search", input_schema={})])

    aggregator = _CollectionAggregator(
        server_names=[internal_name],
        connection_persistence=False,
        context=context,
    )
    aggregator.initialized = True
    aggregator._prompt_cache[internal_name] = [Prompt(name="summarize")]

    prompts = await aggregator.list_prompts("docs")
    tools = await aggregator.list_mcp_tools("docs")
    resolved_prompt = aggregator._resolve_prompt_name("summarize", "docs")

    assert list(prompts) == ["docs"]
    assert list(tools) == ["docs"]
    assert resolved_prompt.server_name == internal_name


@pytest.mark.asyncio
async def test_close_releases_runtime_definition_owner() -> None:
    context = _build_context({})
    aggregator = MCPAggregator(
        server_names=[],
        connection_persistence=False,
        context=context,
    )
    assert context.server_registry is not None
    config = MCPServerSettings(name="runtime", transport="stdio", command="echo")
    context.server_registry.register_runtime(
        "runtime",
        config,
        owner=aggregator._attachment_owner,
    )
    seed_attachment(aggregator, "runtime", config)

    await aggregator.close()

    assert context.server_registry.get_server_config("runtime") is None
    assert aggregator._servers.config("runtime") is None


@pytest.mark.asyncio
async def test_detach_closes_local_runtime_but_keeps_shared_definition() -> None:
    context = _build_context({})
    aggregator = MCPAggregator(
        server_names=["runtime"],
        connection_persistence=True,
        context=context,
    )
    assert context.server_registry is not None
    config = MCPServerSettings(name="runtime", transport="stdio", command="echo")
    context.server_registry.register_runtime(
        "runtime",
        config,
        owner=aggregator._attachment_owner,
    )
    context.server_registry.register_runtime("runtime", config, owner="other")
    context.server_registry.register_attachment(
        "runtime",
        owner=aggregator._attachment_owner,
    )
    context.server_registry.register_attachment("runtime", owner="other")
    seed_attachment(aggregator, "runtime")
    disconnected: list[str] = []

    class _Manager:
        async def disconnect_server(self, server_name: str) -> None:
            disconnected.append(server_name)

    aggregator._persistent_connection_manager = cast("MCPConnectionManager", _Manager())

    await aggregator.detach_server("runtime")

    assert disconnected == ["runtime"]
    assert context.server_registry.get_server_config("runtime") is not None
    assert context.server_registry.get_runtime_owners("runtime") == frozenset({"other"})
    assert context.server_registry.get_attachment_owners("runtime") == frozenset({"other"})


@pytest.mark.asyncio
async def test_attached_result_uses_cached_mcp_skill_registry() -> None:
    context = _build_context({})

    class _NoResultRegistryScanAggregator(MCPAggregator):
        async def _scan_mcp_skill_registry(
            self,
            server_name: str,
            *,
            cache_mode: CacheMode = "use",
        ):
            del cache_mode
            raise AssertionError(f"unexpected registry scan from result for {server_name}")

    aggregator = _NoResultRegistryScanAggregator(
        server_names=["runtime"],
        connection_persistence=False,
        context=context,
    )
    seed_attachment(aggregator, "runtime")

    result = aggregator._attached_result(
        server_name="runtime",
        resolved_config=MCPServerSettings(
            name="runtime", transport="http", url="https://example.com/mcp"
        ),
        already_attached=False,
        existing_tool_names=set(),
        existing_prompt_names=set(),
        discovery=_AttachmentDiscovery(
            tools=[],
            prompts=[],
            skill_registry=None,
            capabilities=ServerCapabilities(),
            app_integration_config=AppServerConfig(server_name="runtime"),
        ),
    )

    assert result.skills_total is None


@pytest.mark.asyncio
async def test_refresh_attached_server_cache_discovers_mcp_skill_registry() -> None:
    context = _build_context({})
    skill_uri = "skill://demo/SKILL.md"
    entry = SkillEntry(
        uri=skill_uri,
        frontmatter={"name": "demo", "description": "Demo skill"},
        resources=[
            SkillResource(
                uri=skill_uri,
                digest="sha256:0000000000000000000000000000000000000000000000000000000000000000",
                size=0,
            )
        ],
    )

    class _RegistryCachingAggregator(MCPAggregator):
        async def get_capabilities(self, server_name: str):
            del server_name
            return ServerCapabilities.model_validate(
                {"resources": {}, "extensions": {"io.modelcontextprotocol/skills": {}}}
            )

        async def server_supports_feature(self, server_name: str, feature: str) -> bool:
            del server_name
            return feature in {"resources", "tools", "prompts"}

        async def _execute_initial_server_operation(self, server_name, try_execute):
            async def list_tools(**kwargs):
                return ListToolsResult(tools=[])

            async def list_prompts(**kwargs):
                return SimpleNamespace(prompts=[])

            async def list_skills():
                return ListSkillsResult(skills=[entry])

            return await try_execute(
                SimpleNamespace(
                    connection_token=object(),
                    list_tools=list_tools,
                    list_prompts=list_prompts,
                    list_skills=list_skills,
                )
            )

    aggregator = _RegistryCachingAggregator(
        server_names=["runtime"],
        connection_persistence=False,
        context=context,
    )

    seed_attachment(aggregator, "runtime")
    await aggregator._refresh_attached_server_cache("runtime")
    aggregator.initialized = True

    registries = await aggregator.list_mcp_skill_registries()

    assert len(registries) == 1
    assert registries[0].server_name == "runtime"
    assert [skill.name for skill in registries[0].skills] == ["demo"]


@pytest.mark.asyncio
async def test_cached_server_status_tracks_attached_health_without_discovery() -> None:
    config = MCPServerSettings(name="hf", transport="http", url="https://example.org/mcp")
    aggregator = MCPAggregator(
        server_names=["internal"],
        connection_persistence=True,
        context=_build_context({"internal": config}),
    )
    assert aggregator.cached_server_status() == {}
    ready = asyncio.Event()
    ready.set()
    conn = SimpleNamespace(
        server_config=config,
        _initialized_event=ready,
        _error_message=None,
        is_healthy=lambda: True,
    )
    connections = {"internal": conn}
    aggregator._persistent_connection_manager = cast(
        "MCPConnectionManager", SimpleNamespace(running_servers=connections)
    )
    seed_attachment(aggregator, "internal")
    aggregator._server_to_tool_map["internal"] = [
        NamespacedTool(
            tool=Tool(name="run", input_schema={"type": "object"}),
            server_name="internal",
            namespaced_tool_name="hf__run",
        )
    ]
    await aggregator._record_server_call("internal", "tools/list", True)
    cache = ServerToolCacheState(
        server_name="internal",
        tool_count=1,
        ttl_ms=300_000,
        model_reuses=7,
        tool_tags={"run": "private-tag"},
        model_turn=object(),
    )
    aggregator._server_cache_states["internal"] = cache
    before = aggregator.cached_server_status()["hf"]
    assert before.tool_cache and before.tool_cache.tagged_tools == 1
    assert before.tool_cache.ttl_ms == 300_000
    assert "private-tag" not in before.model_dump_json()
    cache.model_reuses += 1
    assert before.is_connected and before.transport == "http"
    assert before.tools_count == 1 and before.tool_call_count == 0

    await aggregator._record_server_call("internal", "tools/call", False)
    connections.clear()
    after = aggregator.cached_server_status()["hf"]
    assert after.tool_cache and after.tool_cache.model_reuses == 8
    assert before.tool_cache.model_reuses == 7
    assert after.is_connected is False and after.transport == "http"
    assert after.tool_call_count == 1 and after.operation_count == 2
    assert before.operation_count == 1
    assert not aggregator.initialized


@pytest.mark.asyncio
async def test_collect_server_status_does_not_probe_detached_capabilities() -> None:
    context = _build_context(
        {
            "deferred": MCPServerSettings(
                name="deferred",
                transport="http",
                url="https://example.com/mcp",
                load_on_start=False,
            )
        }
    )

    class _NoCapabilityProbeAggregator(MCPAggregator):
        async def get_capabilities(self, server_name: str):
            raise AssertionError(f"unexpected capability probe for {server_name}")

    aggregator = _NoCapabilityProbeAggregator(
        server_names=["deferred"],
        connection_persistence=True,
        context=context,
    )

    status = await aggregator.collect_server_status()

    assert status["deferred"].mcp_skills_enabled is False
    assert aggregator.list_attached_servers() == []


@pytest.mark.asyncio
async def test_list_mcp_skill_registries_scans_only_attached_servers() -> None:
    context = _build_context(
        {
            "attached": MCPServerSettings(
                name="attached",
                transport="http",
                url="https://attached.example/mcp",
            ),
            "detached": MCPServerSettings(
                name="detached",
                transport="http",
                url="https://detached.example/mcp",
            ),
        }
    )

    class _RegistryScanAggregator(MCPAggregator):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            self.capability_probes: list[str] = []

        async def get_capabilities(self, server_name: str):
            self.capability_probes.append(server_name)
            return ServerCapabilities()

    aggregator = _RegistryScanAggregator(
        server_names=["attached", "detached"],
        connection_persistence=False,
        context=context,
    )
    aggregator.initialized = True
    seed_attachment(aggregator, "attached")

    registries = await aggregator.list_mcp_skill_registries()

    assert registries == []
    assert aggregator.capability_probes == ["attached"]


@pytest.mark.asyncio
async def test_rollback_server_attachment_stops_tracked_tasks_and_clears_attachment_config() -> (
    None
):
    from fast_agent.mcp.tasks_extension import ModernCreateTaskResult

    cfg = MCPServerSettings(name="jobs", transport="http", url="https://jobs.example/mcp")
    context = _build_context({"jobs": cfg})
    aggregator = _RecordingAggregator(
        server_names=["jobs"],
        connection_persistence=False,
        context=context,
    )
    await aggregator.load_servers()
    entry = aggregator.tasks.register_created(
        server_name="jobs",
        tool_name="run_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_rollback_1",
            status="working",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=60_000,
        ),
    )
    aggregator.tasks.start_background_watcher(entry.handle)
    assert entry.watcher_task is not None

    aggregator.errors["jobs"] = ConnectionError("offline")
    with pytest.raises(ConnectionError, match="offline"):
        await aggregator.attach_server(
            server_name="jobs", options=MCPAttachOptions(force_reconnect=True)
        )

    assert entry.watcher_task is None
    assert aggregator._servers.config("jobs") is None
    assert "jobs" not in aggregator.attached_server_keys
    assert aggregator.mcp_server_inventory().servers[0].phase is ServerPhase.FAILED


@pytest.mark.asyncio
async def test_force_reconnect_stops_tasks_only_when_server_identity_changes() -> None:
    from fast_agent.mcp.tasks_extension import ModernCreateTaskResult

    cfg_v1 = MCPServerSettings(name="jobs", transport="http", url="https://jobs-a.example/mcp")
    cfg_v2 = MCPServerSettings(name="jobs", transport="http", url="https://jobs-b.example/mcp")
    context = _build_context({"jobs": cfg_v1})

    watcher_running_during_discovery: list[bool] = []
    tracked_entry: list[Any] = []

    class _DiscoveringAggregator(MCPAggregator):
        async def _discover_server_attachment(
            self,
            server_name: str,
            *,
            cache_mode: CacheMode = "use",
            allow_disk_hydration: bool = False,
        ) -> _AttachmentDiscovery:
            del cache_mode
            if tracked_entry:
                watcher = tracked_entry[0].watcher_task
                watcher_running_during_discovery.append(watcher is not None and not watcher.done())
            return _AttachmentDiscovery(
                tools=[],
                prompts=[],
                skill_registry=None,
                app_integration_config=AppServerConfig(server_name=server_name),
                capabilities=ServerCapabilities(),
            )

    aggregator = _DiscoveringAggregator(
        server_names=["jobs"],
        connection_persistence=False,
        context=context,
    )
    try:
        await aggregator.attach_server(server_name="jobs")
        entry = aggregator.tasks.register_created(
            server_name="jobs",
            tool_name="run_job",
            created=ModernCreateTaskResult(
                resultType="task",
                taskId="tsk_reconnect_1",
                status="working",
                createdAt="2026-11-29T00:00:00Z",
                lastUpdatedAt="2026-11-29T00:00:00Z",
                ttlMs=60_000,
                pollIntervalMs=60_000,
            ),
        )
        tracked_entry.append(entry)
        aggregator.tasks.start_background_watcher(entry.handle)
        assert entry.watcher_task is not None and not entry.watcher_task.done()

        # Forced reconnect to the identical URL leaves active task watchers running.
        await aggregator.attach_server(
            server_name="jobs",
            options=MCPAttachOptions(force_reconnect=True),
        )
        assert watcher_running_during_discovery == [True]
        assert entry.watcher_task is not None and not entry.watcher_task.done()
        assert entry.expired is False

        # Forced reconnect after endpoint URL changes stops active task watchers BEFORE discovery I/O.
        assert context.server_registry is not None
        context.server_registry.registry["jobs"] = cfg_v2
        await aggregator.attach_server(
            server_name="jobs",
            options=MCPAttachOptions(force_reconnect=True),
        )
        assert watcher_running_during_discovery == [True, False]
        assert entry.watcher_task is None
        assert entry.expired is True
    finally:
        await aggregator.tasks.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", ["ready", "failure", "cancel", "deferred", "registration", "cancel_cleanup"]
)
@pytest.mark.parametrize("interactive", [False, True])
async def test_stdio_startup_overlaps_handshakes_but_commits_in_order(
    outcome: str, interactive: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = {
        name: MCPServerSettings(
            name=name, transport="stdio", command="echo", load_on_start=name != "lazy"
        )
        for name in ("alpha", "lazy", "beta")
    }
    configs["remote"] = MCPServerSettings(
        name="remote", transport="http", url="https://example.org/mcp"
    )
    second_started = asyncio.Event()
    first_can_finish = asyncio.Event()
    draining = asyncio.Event()
    drained = asyncio.Event()
    connected: list[str] = []
    disconnected: list[str] = []
    discovered: list[str] = []

    class Manager:
        async def disconnect_server(self, server_name: str) -> None:
            disconnected.append(server_name)

        async def get_server(
            self, server_name, *, callback_runtime, startup_timeout_seconds, **kwargs
        ):
            assert startup_timeout_seconds == (10.0 if server_name == "remote" else 15.0)
            connected.append(server_name)
            if server_name == "alpha":
                await first_can_finish.wait()
                if outcome == "failure":
                    raise RuntimeError("startup failed")
            else:
                second_started.set()
                if outcome in ("cancel", "registration", "cancel_cleanup"):
                    try:
                        await asyncio.Event().wait()
                    finally:
                        draining.set()
                        if outcome == "cancel_cleanup":
                            await asyncio.Event().wait()
                        drained.set()
            return SimpleNamespace(negotiation=None, _callback_runtime=callback_runtime)

    class Servers(MCPAggregator):
        async def get_capabilities(self, server_name: str):
            return ServerCapabilities.model_validate({"tools": {}})

        async def run_on_server(self, server_name, call, *, detail_label=None, **kwargs):
            assert detail_label == "list_tools"
            discovered.append(server_name)
            return ListToolsResult(tools=[])

    context = _build_context(configs)
    context.config = Settings()
    context.config._mcp_startup_mode = "interactive" if interactive else "one-shot"
    agg = Servers(server_names=list(configs), context=context)
    agg._persistent_connection_manager = cast("MCPConnectionManager", Manager())
    agg._owns_connection_manager = True
    events = []
    with observe_stdio_startups(events.append):
        task = asyncio.create_task(agg.load_servers())
    try:
        await asyncio.wait_for(second_started.wait(), timeout=2)
        assert sorted(connected) == ["alpha", "beta"]
        inventory = agg.mcp_server_inventory()
        assert [s.key for s in inventory.servers if s.phase is ServerPhase.CONNECTING] == [
            "alpha",
            "beta",
        ]
        assert not inventory.reconnectable
        assert any(s.server_name == "alpha" for s in events if not s.finished)
        assert agg.list_attached_servers() == []
        if outcome == "deferred":
            # A registry change while alpha is attaching must not strand beta's connection.
            assert context.server_registry is not None
            context.server_registry.register_central(
                "beta", configs["beta"].model_copy(update={"load_on_start": False})
            )
        if outcome == "registration":

            def reject(name, *, owner):
                raise RuntimeError("registration failed")

            monkeypatch.setattr(context.server_registry, "register_attachment", reject)
        if outcome in ("cancel", "cancel_cleanup"):
            task.cancel()
            if outcome == "cancel_cleanup":
                await asyncio.wait_for(draining.wait(), timeout=2)
                task.cancel()
        else:
            first_can_finish.set()
        if outcome == "ready":
            await task
            assert discovered == ["alpha", "beta", "remote"]
            assert agg.list_attached_servers() == ["alpha", "beta", "remote"]
        elif outcome == "deferred":
            await task
            assert agg.list_attached_servers() == ["alpha", "remote"]
            assert disconnected == ["beta"]
            assert agg.list_configured_detached_servers() == ["beta", "lazy"]
        else:
            error = asyncio.CancelledError if outcome.startswith("cancel") else RuntimeError
            with pytest.raises(error):
                await task
            if outcome == "registration":
                assert drained.is_set()
            assert sorted(disconnected) == ["alpha", "beta"]
            assert agg.list_attached_servers() == []
        assert {s.attempt_id for s in events if not s.finished} == {
            s.attempt_id for s in events if s.finished
        }
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("patterns", "expected"),
    [
        (None, {"search", "get_doc", "delete"}),
        ([], set()),
        (["search", "get_*"], {"search", "get_doc"}),
    ],
)
async def test_server_tool_filter_on_attach_and_refresh(
    patterns: list[str] | None, expected: set[str]
) -> None:
    names = ["search", "get_doc", "delete"]

    class DocsServer(MCPAggregator):
        async def get_capabilities(self, server_name: str):
            return ServerCapabilities.model_validate({"tools": {}})

        async def run_on_server(self, server_name, call, *, detail_label=None, **kwargs):
            assert detail_label == "list_tools"
            return ListToolsResult(tools=[Tool(name=name, input_schema={}) for name in names])

    config = MCPServerSettings(name="docs", command="echo", tools=patterns)
    async with DocsServer(
        server_names=["docs"],
        connection_persistence=False,
        context=_build_context({"docs": config}),
    ) as agg:
        assert {t.name for t in (await agg.list_tools()).tools} == {f"docs__{n}" for n in expected}
        grouped = await agg.list_mcp_tools("docs")
        assert {tool.name for tool in grouped.get("docs", [])} == expected
        names.extend(["get_index", "publish"])
        refreshed = await agg._refresh_server_tools("docs")
        after = (
            set(names) if patterns is None else expected | ({"get_index"} if patterns else set())
        )
        assert refreshed.ok and refreshed.tool_count == len(after)
        assert {t.name for t in (await agg.list_tools()).tools} == {f"docs__{n}" for n in after}
        if patterns is not None:
            result = await agg.call_tool("docs__delete")
            assert result.is_error
            assert "not found" in str(result.content)


def test_provider_managed_server_rejects_client_tool_filter() -> None:
    with pytest.raises(ValueError, match="client-managed"):
        MCPServerSettings(
            name="docs", management="provider", url="https://example.com/mcp", tools=[]
        )
