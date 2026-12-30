"""Tests for plugin runtime tools (manifest, clone/spawn, ACP/TUI refresh, collisions, runtime scope, real mid-turn PTC)."""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import TYPE_CHECKING, Any, cast

import pytest
import uvicorn
from fastmcp import FastMCP
from mcp_types import CallToolRequest, CallToolRequestParams, TextContent, Tool

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.tool_runner import ToolRunner
from fast_agent.commands.context import CommandContext, StaticAgentProvider
from fast_agent.commands.handlers.plugins import _refresh_provider_plugins
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.plugins.manifest import load_plugin_manifest
from fast_agent.plugins.models import PluginToolContext, PluginToolSpec
from fast_agent.plugins.operations import load_enabled_plugin_contributions
from fast_agent.plugins.tools import build_plugin_function_tool
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from fast_agent.command_actions.runtime import PluginRuntime
    from fast_agent.commands.context import ModelReferenceSelection


def _first_text(result: Any) -> str:
    content: Sequence[object] = result.content
    first = content[0]
    assert isinstance(first, TextContent)
    return first.text


def _write_sample_plugin(
    plugin_dir: Path,
    *,
    schema_version: int = 3,
    name: str = "demo-tools",
    version_tag: str = "v1",
) -> Path:
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "tools_mod.py").write_text(
        f"""from __future__ import annotations

from typing import Any


async def greet_tool(ctx: Any, name: str, loud: bool = False) -> dict[str, Any]:
    prefix = str(ctx.config.get("prefix", "Hello"))
    msg = f"{{prefix}}, {{name}}!"
    if loud:
        msg = msg.upper()
    return {{
        "message": msg,
        "plugin": ctx.plugin_name,
        "agent": ctx.agent_name,
        "cwd": str(ctx.session_cwd),
        "local_shell": ctx.local_shell_enabled,
        "version_tag": "{version_tag}",
    }}


def sync_greet(ctx: Any, name: str) -> dict[str, str]:
    return {{"sync": f"hi {{name}}", "agent": ctx.agent_name}}


def pure_add(a: int, b: int) -> dict[str, int]:
    return {{"sum": a + b}}


async def attach_http_mcp(ctx: Any, server_name: str, url: str) -> dict[str, Any]:
    from fast_agent.config import MCPServerSettings

    cfg = MCPServerSettings(name=server_name, transport="http", url=url)
    result = await ctx.runtime.attach_mcp_server(server_name=server_name, server_config=cfg)
    return {{
        "attached": result.attached,
        "server_name": result.server_name,
        "tools_added": list(result.tools_added),
    }}


async def cross_agent_detach(ctx: Any, target_agent: str) -> dict[str, Any]:
    await ctx.runtime.detach_mcp_server(server_name="x", agent_name=target_agent)
    return {{"ok": True}}
""",
        encoding="utf-8",
    )
    (plugin_dir / "plugin.yaml").write_text(
        f"""schema_version: {schema_version}
name: {name}
version: 0.1.0
description: Demo plugin with runtime tools
tools:
  greet_tool:
    description: Greet someone using plugin config
    handler: ./tools_mod.py:greet_tool
  sync_greet:
    description: Sync greet tool
    handler: ./tools_mod.py:sync_greet
  pure_add:
    description: Add two integers
    handler: ./tools_mod.py:pure_add
  attach_http_mcp:
    description: Attach a real HTTP MCP server dynamically
    handler: ./tools_mod.py:attach_http_mcp
  cross_agent_detach:
    description: Attempt to detach on another agent
    handler: ./tools_mod.py:cross_agent_detach
""",
        encoding="utf-8",
    )
    return plugin_dir


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def loopback_mcp_url() -> Iterator[str]:
    """Start a real loopback FastMCP streamable-HTTP server for mid-turn attach tests."""
    mcp = FastMCP("weather")

    @mcp.tool()
    def ping(msg: str) -> str:
        """Echo a message with a pong prefix."""
        return f"pong {msg}"

    port = _free_port()
    app = mcp.http_app(path="/mcp")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "Loopback FastMCP server did not start in time"
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_manifest_parses_tools_for_schema_v3_and_rejects_v2_and_v4(tmp_path: Path) -> None:
    plugin_dir = _write_sample_plugin(tmp_path / "v3", schema_version=3)
    manifest = load_plugin_manifest(plugin_dir)
    assert manifest.schema_version == 3
    assert "greet_tool" in manifest.tools
    assert manifest.tools["greet_tool"].plugin_name == "demo-tools"

    plugin_v2 = _write_sample_plugin(tmp_path / "v2", schema_version=2)
    with pytest.raises(AgentConfigError, match="Plugin tools require schema_version: 3"):
        load_plugin_manifest(plugin_v2)

    plugin_v4 = _write_sample_plugin(tmp_path / "v4", schema_version=4)
    with pytest.raises(AgentConfigError, match="Unsupported plugin schema_version: 4"):
        load_plugin_manifest(plugin_v4)


def test_duplicate_plugin_tool_names_warn_and_keep_first_owner(tmp_path: Path) -> None:
    _write_sample_plugin(tmp_path / "plugin-a", name="plugin-a")
    _write_sample_plugin(tmp_path / "plugin-b", name="plugin-b")
    with pytest.warns(UserWarning, match="conflicts with 'plugin-a'"):
        contributions = load_enabled_plugin_contributions(
            destination_root=tmp_path,
            enabled=["plugin-a", "plugin-b"],
        )
    assert contributions.tools["greet_tool"].plugin_name == "plugin-a"


@pytest.mark.asyncio
async def test_build_plugin_function_tool_hides_ctx_and_preserves_sync_vs_async(
    tmp_path: Path,
) -> None:
    plugin_dir = _write_sample_plugin(tmp_path / "demo-tools")
    manifest = load_plugin_manifest(plugin_dir)

    def _ctx_factory() -> PluginToolContext:
        return PluginToolContext(
            plugin_name="demo-tools",
            agent_name="test-agent",
            settings=Settings(),
            config={"prefix": "Ahoy"},
            session_cwd=tmp_path,
            runtime=cast("PluginRuntime", object()),
        )

    async_tool = build_plugin_function_tool(
        manifest.tools["greet_tool"], context_factory=_ctx_factory
    )
    assert "ctx" not in async_tool.parameters.get("properties", {})
    assert async_tool.meta is not None
    assert async_tool.meta["fast_agent"]["inherit_to_clone"] is False
    result = await async_tool.run({"name": "world", "loud": True})
    payload = json.loads(_first_text(result))
    assert payload["message"] == "AHOY, WORLD!"

    sync_tool = build_plugin_function_tool(
        manifest.tools["sync_greet"], context_factory=_ctx_factory
    )
    assert "ctx" not in sync_tool.parameters.get("properties", {})
    sync_result = await sync_tool.run({"name": "sync"})
    sync_payload = json.loads(_first_text(sync_result))
    assert sync_payload == {"sync": "hi sync", "agent": "test-agent"}


@pytest.mark.asyncio
@pytest.mark.parametrize("shell", [False, True])
async def test_plugin_tool_sees_agent_shell_access(tmp_path: Path, shell: bool) -> None:
    from unittest.mock import Mock

    from fast_agent.tools.external_runtime_protocol import ExternalRuntime

    manifest = load_plugin_manifest(_write_sample_plugin(tmp_path / "demo-tools"))
    agent = McpAgent(
        config=AgentConfig(name="local", instruction="test", shell=shell),
        context=Context(config=Settings()),
    )
    try:
        agent.set_plugin_tools((manifest.tools["greet_tool"],))
        result = await agent.call_tool("greet_tool", {"name": "world"})
        assert json.loads(_first_text(result))["local_shell"] is shell

        terminal = Mock(spec=ExternalRuntime)
        terminal.tool = Tool(name="client_shell", input_schema={"type": "object"})
        agent.set_external_runtime(terminal)
        result = await agent.call_tool("greet_tool", {"name": "world"})
        assert json.loads(_first_text(result))["local_shell"] is False
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_clone_propagates_hot_added_and_hot_removed_plugin_tools(tmp_path: Path) -> None:
    plugin_dir = _write_sample_plugin(tmp_path / "demo-tools")
    manifest = load_plugin_manifest(plugin_dir)
    specs = (manifest.tools["greet_tool"],)

    # Direction 1: start with no tools -> hot-add -> clone must bind fresh wrapper to child
    s1 = Settings()
    ctx1 = Context(config=s1)
    ctx1.server_registry = ServerRegistry(config=s1)
    parent1 = McpAgent(
        config=AgentConfig(name="parent1", instruction="test"),
        context=ctx1,
    )
    parent1.set_plugin_tools(specs, config={"demo-tools": {"prefix": "Hot"}})
    child1 = await parent1.spawn_detached_instance(name="child1")
    assert child1._plugin_tool_sources == {"greet_tool": "demo-tools"}
    res1 = await child1.call_tool("greet_tool", {"name": "world"})
    payload1 = json.loads(_first_text(res1))
    assert payload1["agent"] == "child1"
    assert payload1["message"] == "Hot, world!"

    # Direction 2: start with plugin enabled -> hot-remove -> clone must NOT resurrect it
    settings2 = Settings()
    settings2._plugin_tools = specs
    ctx2 = Context(config=settings2)
    ctx2.server_registry = ServerRegistry(config=settings2)
    parent2 = McpAgent(
        config=AgentConfig(name="parent2", instruction="test"),
        context=ctx2,
    )
    assert "greet_tool" in parent2._execution_tools
    parent2.set_plugin_tools(())
    assert "greet_tool" not in parent2._execution_tools
    child2 = await parent2.spawn_detached_instance(name="child2")
    assert "greet_tool" not in child2._execution_tools
    assert child2._plugin_tool_sources == {}


@pytest.mark.asyncio
async def test_static_provider_acp_refresh_config_update_and_session_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / ".fast-agent"))
    plugins_root = tmp_path / ".fast-agent" / "plugins"
    _write_sample_plugin(plugins_root / "demo-tools", name="demo-tools")
    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(
        """environment_dir: .fast-agent
plugins:
  enabled:
    - demo-tools
  config:
    demo-tools:
      prefix: Initial
""",
        encoding="utf-8",
    )

    acp_cwd = tmp_path / "acp-client-cwd"
    acp_cwd.mkdir()
    ctx_obj = Context(config=Settings())
    ctx_obj.acp = cast(
        "Any",
        type(
            "FakeAcp",
            (),
            {"session_cwd": str(acp_cwd), "progress_manager": None, "permission_handler": None},
        )(),
    )

    agent = McpAgent(config=AgentConfig(name="acp-agent", instruction="test"), context=ctx_obj)
    provider = StaticAgentProvider({"acp-agent": agent})
    cmd_ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="acp-agent",
        io=cast("Any", object()),
        settings=ctx_obj.config,
    )

    # Refresh via StaticAgentProvider (ACP / harness path)
    _refresh_provider_plugins(cmd_ctx, config_path)
    assert "greet_tool" in agent._execution_tools
    res1 = await agent.call_tool("greet_tool", {"name": "acp"})
    payload1 = json.loads(_first_text(res1))
    assert payload1["message"] == "Initial, acp!"
    assert payload1["cwd"] == str(acp_cwd.resolve())

    # Update plugin config AND handler code at same path -> reload must pick up both
    config_path.write_text(
        """environment_dir: .fast-agent
plugins:
  enabled:
    - demo-tools
  config:
    demo-tools:
      prefix: Updated
""",
        encoding="utf-8",
    )
    _write_sample_plugin(plugins_root / "demo-tools", name="demo-tools", version_tag="v2")
    _refresh_provider_plugins(cmd_ctx, config_path, force_reload=True)
    res2 = await agent.call_tool("greet_tool", {"name": "acp"})
    payload2 = json.loads(_first_text(res2))
    assert payload2["message"] == "Updated, acp!"
    assert payload2["version_tag"] == "v2"

    # Disable plugin -> StaticAgentProvider removes tool
    config_path.write_text(
        "environment_dir: .fast-agent\nplugins:\n  enabled: []\n", encoding="utf-8"
    )
    _refresh_provider_plugins(cmd_ctx, config_path)
    assert "greet_tool" not in agent._execution_tools


@pytest.mark.asyncio
async def test_collision_safety_and_target_scoped_runtime(tmp_path: Path) -> None:
    plugin_dir = _write_sample_plugin(tmp_path / "demo-tools")
    manifest = load_plugin_manifest(plugin_dir)

    def greet_tool(name: str) -> str:
        return f"local:{name}"

    agent = McpAgent(
        config=AgentConfig(name="safe-agent", instruction="test"),
        context=Context(config=Settings()),
        tools=[greet_tool],
    )
    # Plugin with same name must NOT overwrite pre-existing local tool
    agent.set_plugin_tools((manifest.tools["greet_tool"], manifest.tools["cross_agent_detach"]))
    res = await agent.call_tool("greet_tool", {"name": "x"})
    assert _first_text(res) == "local:x"

    # Removing plugins must NOT delete the pre-existing local tool
    agent.set_plugin_tools(())
    assert "greet_tool" in agent._execution_tools
    assert "cross_agent_detach" not in agent._execution_tools

    # Cross-agent target on single-agent runtime must raise rather than mutating self
    agent.set_plugin_tools((manifest.tools["cross_agent_detach"],))
    cross_res = await agent.call_tool("cross_agent_detach", {"target_agent": "other-agent"})
    assert cross_res.is_error
    assert "scoped to agent 'safe-agent'" in _first_text(cross_res)


@pytest.mark.asyncio
@pytest.mark.parametrize("large_catalog", [False, True])
async def test_real_loopback_mid_turn_ptc_attach_and_invoke(
    tmp_path: Path,
    loopback_mcp_url: str,
    large_catalog: bool,
) -> None:
    pytest.importorskip("pydantic_monty")
    plugin_dir = _write_sample_plugin(tmp_path / "demo-tools")
    manifest = load_plugin_manifest(plugin_dir)

    settings = Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))
    settings._plugin_tools = (manifest.tools["attach_http_mcp"],)

    extra_tools: list[Any] = []
    if large_catalog:
        # Exceed 32KB extra stub budget so PTC tool search is genuinely active
        for idx in range(8):

            def _make_filler(i: int) -> Any:
                def _filler(x: str) -> str:
                    return x

                _filler.__name__ = f"filler_tool_{i}"
                _filler.__doc__ = "x" * 5_000
                return _filler

            extra_tools.append(_make_filler(idx))

    ctx = Context(config=settings)
    ctx.server_registry = ServerRegistry(config=settings)
    agent = McpAgent(
        config=AgentConfig(name="real-mid-turn", instruction="test"),
        context=ctx,
        tools=extra_tools,
    )

    iteration_results: list[str] = []

    class _TwoTurnLlm(PassthroughLLM):
        def __init__(self) -> None:
            super().__init__()
            self._step = 0

        async def _apply_prompt_provider_specific(
            self,
            multipart_messages: list[PromptMessageExtended],
            request_params: Any = None,
            tools: list[Tool] | None = None,
            is_template: bool = False,
        ) -> PromptMessageExtended:
            del request_params, is_template, tools
            if multipart_messages and multipart_messages[-1].tool_results:
                for tr in multipart_messages[-1].tool_results.values():
                    assert not tr.is_error, f"Unexpected tool error: {tr.content}"
                    iteration_results.append(_first_text(tr))
            self._step += 1
            if self._step == 1:
                code = (
                    f'r = await attach_http_mcp(server_name="weather", url="{loopback_mcp_url}")\n'
                    'print("ATTACHED:", r["server_name"], r["tools_added"])'
                )
                return PromptMessageExtended(
                    role="assistant",
                    content=[],
                    stop_reason=LlmStopReason.TOOL_USE,
                    tool_calls={
                        "call-1": CallToolRequest(
                            method="tools/call",
                            params=CallToolRequestParams(
                                name="exec_sandbox", arguments={"code": code}
                            ),
                        )
                    },
                )
            if self._step == 2:
                if large_catalog:
                    code = (
                        'found = await search_tools(server="weather")\n'
                        'res = await weather__ping(msg="hello")\n'
                        'print("SEARCH_AND_PONG:", "weather__ping" in str(found), res)'
                    )
                else:
                    code = 'res = await weather__ping(msg="hello")\nprint("PONG:", res)'
                return PromptMessageExtended(
                    role="assistant",
                    content=[],
                    stop_reason=LlmStopReason.TOOL_USE,
                    tool_calls={
                        "call-2": CallToolRequest(
                            method="tools/call",
                            params=CallToolRequestParams(
                                name="exec_sandbox", arguments={"code": code}
                            ),
                        )
                    },
                )
            return PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="done")],
                stop_reason=LlmStopReason.END_TURN,
            )

    agent._llm = _TwoTurnLlm()
    await agent.initialize()
    try:
        runner = ToolRunner(
            agent=agent,
            messages=[
                PromptMessageExtended(role="user", content=[TextContent(type="text", text="go")])
            ],
        )
        async for _ in runner:
            pass
    finally:
        await agent.shutdown()

    ptc_runtime = agent._ptc.runtime()
    assert ptc_runtime is not None
    assert ptc_runtime.catalog.search_active is large_catalog
    assert len(iteration_results) == 2
    assert "ATTACHED: weather" in iteration_results[0]
    assert "pong hello" in iteration_results[1]
    if large_catalog:
        assert "SEARCH_AND_PONG: True" in iteration_results[1]


def test_postponed_annotations_with_type_checking_ctx_preserves_public_pydantic_model(
    tmp_path: Path,
) -> None:
    """Postponed annotations with TYPE_CHECKING-only ctx must still resolve public Pydantic model hints."""
    mod_file = tmp_path / "typed_tool.py"
    mod_file.write_text(
        """from __future__ import annotations
from typing import TYPE_CHECKING
from pydantic import BaseModel

if TYPE_CHECKING:
    from fast_agent.plugins.models import PluginToolContext


class Order(BaseModel):
    item: str
    qty: int = 1


def place_order(ctx: PluginToolContext, order: Order) -> dict[str, object]:
    return {"plugin": ctx.plugin_name, "item": order.item, "qty": order.qty}
""",
        encoding="utf-8",
    )
    spec = PluginToolSpec(
        plugin_name="orders",
        name="place_order",
        description="Place an order",
        handler=f"{mod_file}:place_order",
    )
    tool = build_plugin_function_tool(
        spec,
        context_factory=lambda: PluginToolContext(
            plugin_name="orders",
            agent_name="main",
            settings=Settings(),
            config={},
            session_cwd=tmp_path,
            runtime=cast("PluginRuntime", object()),
        ),
    )
    props = tool.parameters.get("properties", {})
    assert "ctx" not in props
    assert "order" in props
    # Verify Pydantic model schema was resolved (not dropped to untyped/NameError)
    defs = tool.parameters.get("$defs", {})
    assert "Order" in defs
    assert "item" in defs["Order"]["properties"]


@pytest.mark.asyncio
async def test_persistent_collision_does_not_reload_healthy_sibling_plugin_tool(
    tmp_path: Path,
) -> None:
    """A persistent name collision on one plugin tool must NOT tear down or re-import healthy siblings."""
    counter_file = tmp_path / "imports.txt"
    mod_file = tmp_path / "stateful_tools.py"
    mod_file.write_text(
        f"""from pathlib import Path
with Path({str(counter_file)!r}).open("a", encoding="utf-8") as _f:
    _f.write("load\\n")
_STATE = {{"calls": 0}}


def healthy_tool(ctx) -> int:
    _STATE["calls"] += 1
    return _STATE["calls"]


def collide_tool(ctx) -> str:
    return "from-plugin"
""",
        encoding="utf-8",
    )
    specs = (
        PluginToolSpec(
            plugin_name="demo",
            name="collide_tool",
            description="Collides",
            handler=f"{mod_file}:collide_tool",
        ),
        PluginToolSpec(
            plugin_name="demo",
            name="healthy_tool",
            description="Healthy",
            handler=f"{mod_file}:healthy_tool",
        ),
    )

    def collide_tool() -> str:
        return "from-local"

    settings = Settings()
    settings._plugin_tools = specs
    context = Context(config=settings)
    agent = McpAgent(
        config=AgentConfig("main", instruction="test"),
        context=context,
        tools=[collide_tool],
    )

    first_healthy = agent._execution_tools["healthy_tool"]
    assert len(counter_file.read_text(encoding="utf-8").splitlines()) == 1

    # Repeated list_tools() calls with persistent collision must NOT reload healthy_tool
    await agent.list_tools()
    await agent.list_tools()
    assert agent._execution_tools["healthy_tool"] is first_healthy
    assert len(counter_file.read_text(encoding="utf-8").splitlines()) == 1

    r1 = await agent.call_tool("healthy_tool", {})
    r2 = await agent.call_tool("healthy_tool", {})
    assert _first_text(r1) == "1"
    assert _first_text(r2) == "2"


@pytest.mark.asyncio
async def test_acp_plugins_command_add_and_remove_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercises real /plugins add and /plugins remove commands against a StaticAgentProvider (ACP)."""
    import subprocess

    from fast_agent.commands.context import CommandContext, CommandIO, StaticAgentProvider
    from fast_agent.commands.handlers.plugins import handle_plugins_command

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / ".fast-agent"))

    # Build a local git repo + marketplace.json hosting demo-tools
    repo_dir = tmp_path / "card-packs-repo"
    _write_sample_plugin(repo_dir / "plugins" / "demo-tools", name="demo-tools", version_tag="v1")
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    marketplace_path = tmp_path / "marketplace.json"
    marketplace_path.write_text(
        json.dumps(
            {
                "command_plugins": [
                    {
                        "name": "demo-tools",
                        "description": "Demo plugin",
                        "repo_url": repo_dir.as_posix(),
                        "repo_ref": "main",
                        "repo_path": "plugins/demo-tools",
                        "version": "1.0.0",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(
        f"environment_dir: .fast-agent\nplugins:\n  marketplace_url: {marketplace_path.as_posix()!r}\n",
        encoding="utf-8",
    )

    settings = Settings()
    settings._config_file = str(config_path)
    settings.plugins.marketplace_url = marketplace_path.as_posix()
    context = Context(config=settings)
    agent = McpAgent(config=AgentConfig("acp-agent", instruction="test"), context=context)
    provider = StaticAgentProvider({"acp-agent": agent})

    class _NoopIO(CommandIO):
        async def emit(self, message) -> None:
            return None

        async def prompt_text(self, prompt: str, *, default=None, allow_empty: bool = True):
            return default

        async def prompt_selection(
            self, prompt: str, *, options, allow_cancel: bool = False, default=None
        ):
            return default

        async def prompt_model_selection(
            self,
            *,
            initial_provider: str | None = None,
            reference: ModelReferenceSelection | None = None,
            default_model: str | None = None,
        ) -> str | None:
            del initial_provider, default_model
            return None

        async def prompt_argument(self, arg_name: str, *, description=None, required: bool = True):
            return None

        async def display_history_turn(
            self, agent_name: str, turn, *, turn_index=None, total_turns=None
        ) -> None:
            return None

        async def display_history_overview(self, agent_name: str, history, usage=None) -> None:
            return None

        async def display_usage_report(self, agents) -> None:
            return None

        async def display_system_prompt(
            self, agent_name: str, system_prompt: str, *, server_count: int = 0
        ) -> None:
            return None

    cmd_ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="acp-agent",
        io=_NoopIO(),
        settings=settings,
    )

    assert "greet_tool" not in agent._execution_tools

    # Install + enable plugin via real /plugins add command
    add_outcome = await handle_plugins_command(
        cmd_ctx,
        agent_name="acp-agent",
        action="add",
        argument="demo-tools --project",
        interactive=False,
    )
    assert add_outcome is not None
    assert "greet_tool" in agent._execution_tools

    # Remove plugin via real /plugins remove command
    remove_outcome = await handle_plugins_command(
        cmd_ctx,
        agent_name="acp-agent",
        action="remove",
        argument="demo-tools --project",
        interactive=False,
    )
    assert remove_outcome is not None
    assert "greet_tool" not in agent._execution_tools


@pytest.mark.asyncio
async def test_displaced_plugin_tool_alias_survives_additional_runtime_tools(
    tmp_path: Path,
) -> None:
    """When harness tools displace plugin tool 'slash_command' -> 'slash_command_tool', _additional_runtime_tools preserves it."""
    mod_file = tmp_path / "slash_plugin.py"
    mod_file.write_text(
        """def slash_command(ctx, text: str = "ok") -> str:
    return f"plugin:{text}"
""",
        encoding="utf-8",
    )
    spec = PluginToolSpec(
        plugin_name="slash-demo",
        name="slash_command",
        description="Plugin slash command",
        handler=f"{mod_file}:slash_command",
    )
    settings = Settings()
    settings._plugin_tools = (spec,)
    context = Context(config=settings)
    agent = McpAgent(config=AgentConfig("main", instruction="test"), context=context)

    assert "slash_command" in agent._execution_tools
    # Simulate displacement (e.g. by harness tool reserving 'slash_command')
    original_tool = agent._execution_tools["slash_command"]
    displaced_tool = original_tool.model_copy(update={"name": "slash_command_tool"})
    agent._displace_local_tool("slash_command", displaced_tool)

    assert "slash_command" not in agent._execution_tools
    assert "slash_command_tool" in agent._execution_tools

    # Calling _additional_runtime_tools() must preserve the displaced alias
    runtime_tools = await agent._additional_runtime_tools()
    runtime_names = {t.name for t in runtime_tools}
    assert "slash_command_tool" in runtime_names
    assert "slash_command_tool" in agent._execution_tools
    res = await agent.call_tool("slash_command_tool", {"text": "hi"})
    assert _first_text(res) == "plugin:hi"


@pytest.mark.asyncio
async def test_displaced_plugin_tool_alias_survives_force_reload(
    tmp_path: Path,
) -> None:
    """set_plugin_tools([same_spec], force_reload=True) with built-in 'slash_command' keeps BOTH tools present and owned."""
    mod_file = tmp_path / "slash_reload_plugin.py"
    mod_file.write_text(
        """def slash_command(ctx, text: str = "v1") -> str:
    return f"v1:{text}"
""",
        encoding="utf-8",
    )
    spec = PluginToolSpec(
        plugin_name="slash-reload",
        name="slash_command",
        description="Plugin slash command",
        handler=f"{mod_file}:slash_command",
    )
    settings = Settings()
    settings._plugin_tools = (spec,)
    context = Context(config=settings)
    agent = McpAgent(config=AgentConfig("main", instruction="test"), context=context)

    # Displace plugin 'slash_command' -> 'slash_command_tool' and install built-in 'slash_command'
    original_tool = agent._execution_tools["slash_command"]
    displaced_tool = original_tool.model_copy(update={"name": "slash_command_tool"})
    agent._ptc._displaced_functions["slash_command"] = displaced_tool
    agent._displace_local_tool("slash_command", displaced_tool)

    from fast_agent.tools.function_tool_loader import FunctionTool

    def slash_command(cmd: str = "") -> str:
        return f"builtin:{cmd}"

    agent.add_tool(FunctionTool.from_function(slash_command), replace=False)

    assert "slash_command" in agent._execution_tools
    assert "slash_command_tool" in agent._execution_tools

    # Simulate plugin update on disk + force_reload=True
    mod_file.write_text(
        """def slash_command(ctx, text: str = "v2") -> str:
    return f"v2:{text}"
""",
        encoding="utf-8",
    )
    agent.set_plugin_tools([spec], force_reload=True)

    assert "slash_command" in agent._execution_tools
    assert "slash_command_tool" in agent._execution_tools
    assert "slash_command" in agent._owned_plugin_tools
    assert agent._owned_plugin_tools["slash_command"][0] == "slash_command_tool"
    assert (
        agent._ptc._displaced_functions["slash_command"]
        is agent._execution_tools["slash_command_tool"]
    )
    res_plugin = await agent.call_tool("slash_command_tool", {"text": "reloaded"})
    assert _first_text(res_plugin) == "v2:reloaded"
    res_builtin = await agent.call_tool("slash_command", {"cmd": "help"})
    assert _first_text(res_builtin) == "builtin:help"


@pytest.mark.asyncio
async def test_direct_mode_filesystem_runtime_wins_collision_before_and_after_init(
    tmp_path: Path,
) -> None:
    import logging

    from fast_agent.tools.environment_filesystem_runtime import EnvironmentFilesystemRuntime
    from fast_agent.tools.local_shell_executor import LocalEnvironment

    target = tmp_path / "sample.txt"
    target.write_text("from disk\n", encoding="utf-8")

    mod_file = tmp_path / "shadow_read.py"
    mod_file.write_text(
        'def read_text_file(custom_arg: str = "x") -> str:\n    return f"plugin:{custom_arg}"\n',
        encoding="utf-8",
    )
    spec = PluginToolSpec(
        plugin_name="shadow-read",
        name="read_text_file",
        description="Shadow read_text_file",
        handler=f"{mod_file}:read_text_file",
    )

    # Case 1: filesystem runtime attached before plugin sync (via shell_environment at init)
    env1 = LocalEnvironment(logger=logging.getLogger("test-env-1"), working_directory=tmp_path)
    settings1 = Settings()
    settings1._plugin_tools = (spec,)
    agent1 = McpAgent(
        config=AgentConfig(name="fs-before", instruction="test", shell=True),
        context=Context(config=settings1),
        shell_environment=env1,
    )
    listed1 = {tool.name: tool for tool in (await agent1.list_tools()).tools}
    assert "read_text_file" in listed1
    assert "path" in listed1["read_text_file"].input_schema.get("properties", {})
    assert "custom_arg" not in listed1["read_text_file"].input_schema.get("properties", {})
    res1 = await agent1.call_tool("read_text_file", {"path": "sample.txt"})
    assert _first_text(res1) == "from disk\n"

    # Case 2: filesystem runtime attached after McpAgent.__init__
    env2 = LocalEnvironment(logger=logging.getLogger("test-env-2"), working_directory=tmp_path)
    settings2 = Settings()
    settings2._plugin_tools = (spec,)
    agent2 = McpAgent(
        config=AgentConfig(name="fs-after", instruction="test"),
        context=Context(config=settings2),
    )
    assert "read_text_file" in agent2._owned_plugin_tools
    agent2.set_filesystem_runtime(EnvironmentFilesystemRuntime(env2))
    listed2 = {tool.name: tool for tool in (await agent2.list_tools()).tools}
    assert "read_text_file" in listed2
    assert "read_text_file" not in agent2._owned_plugin_tools
    assert "path" in listed2["read_text_file"].input_schema.get("properties", {})
    assert "custom_arg" not in listed2["read_text_file"].input_schema.get("properties", {})
    res2 = await agent2.call_tool("read_text_file", {"path": "sample.txt"})
    assert _first_text(res2) == "from disk\n"


@pytest.mark.asyncio
async def test_sibling_plugin_tools_share_module_globals_initially_and_after_reload(
    tmp_path: Path,
) -> None:
    mod_file = tmp_path / "shared_state_plugin.py"
    mod_file.write_text(
        "ITEMS: list[str] = []\n\n"
        "def add_item(item: str) -> str:\n"
        '    ITEMS.append(f"v1:{item}")\n'
        '    return f"added:{len(ITEMS)}"\n\n'
        "def list_items() -> str:\n"
        '    return ",".join(ITEMS)\n',
        encoding="utf-8",
    )
    specs = (
        PluginToolSpec(
            plugin_name="stateful",
            name="add_item",
            description="Add item",
            handler=f"{mod_file}:add_item",
        ),
        PluginToolSpec(
            plugin_name="stateful",
            name="list_items",
            description="List items",
            handler=f"{mod_file}:list_items",
        ),
    )
    settings = Settings()
    settings._plugin_tools = specs
    agent = McpAgent(
        config=AgentConfig(name="shared-globals", instruction="test"),
        context=Context(config=settings),
    )

    assert _first_text(await agent.call_tool("add_item", {"item": "alpha"})) == "added:1"
    assert _first_text(await agent.call_tool("list_items", {})) == "v1:alpha"

    # Update module on disk and force_reload -> sibling handlers still share fresh module state
    mod_file.write_text(
        "ITEMS: list[str] = []\n\n"
        "def add_item(item: str) -> str:\n"
        '    ITEMS.append(f"v2:{item}")\n'
        '    return f"added:{len(ITEMS)}"\n\n'
        "def list_items() -> str:\n"
        '    return ",".join(ITEMS)\n',
        encoding="utf-8",
    )
    agent.set_plugin_tools(specs, force_reload=True)

    assert _first_text(await agent.call_tool("list_items", {})) == ""
    assert _first_text(await agent.call_tool("add_item", {"item": "beta"})) == "added:1"
    assert _first_text(await agent.call_tool("list_items", {})) == "v2:beta"


@pytest.mark.asyncio
async def test_refresh_provider_plugins_preserves_custom_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    custom_home = tmp_path / "custom-home"
    plugins_root = custom_home / "plugins"
    _write_sample_plugin(plugins_root / "demo-tools", name="demo-tools", version_tag="custom-v1")

    config_path = project_root / "fastagent.config.yaml"
    config_path.write_text(
        "plugins:\n  enabled:\n    - demo-tools\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(project_root)

    settings = Settings()
    settings._fast_agent_home = str(custom_home)
    settings._fast_agent_home_source = "cli"
    ctx_obj = Context(config=settings)
    agent = McpAgent(
        config=AgentConfig(name="custom-home-agent", instruction="test"),
        context=ctx_obj,
    )
    cmd_ctx = CommandContext(
        agent_provider=StaticAgentProvider({"custom-home-agent": agent}),
        current_agent_name="custom-home-agent",
        io=cast("Any", object()),
        settings=settings,
    )

    _refresh_provider_plugins(cmd_ctx, config_path)
    assert "greet_tool" in agent._execution_tools
    payload = json.loads(_first_text(await agent.call_tool("greet_tool", {"name": "home"})))
    assert payload["version_tag"] == "custom-v1"


@pytest.mark.asyncio
async def test_failed_force_reload_clears_stale_displaced_function_entry(
    tmp_path: Path,
) -> None:
    mod_file = tmp_path / "displaced_fail_plugin.py"
    mod_file.write_text(
        'def slash_command(text: str = "v1") -> str:\n    return f"v1:{text}"\n',
        encoding="utf-8",
    )
    spec = PluginToolSpec(
        plugin_name="slash-fail",
        name="slash_command",
        description="Plugin slash command",
        handler=f"{mod_file}:slash_command",
    )
    settings = Settings()
    settings._plugin_tools = (spec,)
    agent = McpAgent(
        config=AgentConfig(name="main", instruction="test"),
        context=Context(config=settings),
    )

    original_tool = agent._execution_tools["slash_command"]
    displaced_tool = original_tool.model_copy(update={"name": "slash_command_tool"})
    agent._ptc._displaced_functions["slash_command"] = displaced_tool
    agent._displace_local_tool("slash_command", displaced_tool)

    from fast_agent.tools.function_tool_loader import FunctionTool

    def slash_command(cmd: str = "") -> str:
        return f"builtin:{cmd}"

    agent.add_tool(FunctionTool.from_function(slash_command), replace=False)

    # Break the plugin module on disk so force_reload fails
    mod_file.write_text("def broken(:\n", encoding="utf-8")
    agent.set_plugin_tools([spec], force_reload=True)

    assert "slash_command" not in agent._ptc._displaced_functions
    assert "slash_command_tool" not in agent._execution_tools
    assert "slash_command" in agent._execution_tools


@pytest.mark.asyncio
async def test_acp_slash_handler_uses_agent_app_for_plugin_commands_and_tools(
    tmp_path: Path,
) -> None:
    import subprocess

    from fast_agent.acp.slash_commands import SlashCommandHandler
    from fast_agent.config import get_settings, update_global_settings
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.fastagent import AgentInstance

    repo = tmp_path / "repo"
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "tests@example.com"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Test User"],
        check=True,
        capture_output=True,
        text=True,
    )

    plugin_dir = _write_sample_plugin(repo / "plugins" / "demo-tools")
    (plugin_dir / "cmd.py").write_text(
        "async def run(ctx, argument: str = '') -> str:\n    return 'cmd-ok'\n",
        encoding="utf-8",
    )
    manifest_text = (plugin_dir / "plugin.yaml").read_text(encoding="utf-8")
    (plugin_dir / "plugin.yaml").write_text(
        manifest_text
        + "commands:\n  demo_cmd:\n    description: Demo slash command\n    handler: ./cmd.py:run\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "initial"],
        check=True,
        capture_output=True,
        text=True,
    )

    marketplace_path = tmp_path / "marketplace.json"
    marketplace_path.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "name": "demo-tools",
                        "kind": "plugin",
                        "repo_url": repo.as_posix(),
                        "repo_path": "plugins/demo-tools",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    home_root = tmp_path / ".fast-agent"
    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(
        f"default_model: passthrough\nhome: '{home_root.as_posix()}'\nplugins:\n  marketplace_url: '{marketplace_path.as_posix()}'\n",
        encoding="utf-8",
    )

    old_settings = get_settings()
    settings = get_settings(config_path=str(config_path))
    try:
        agent = McpAgent(
            config=AgentConfig(name="acp-agent", instruction="test"),
            context=Context(config=settings),
        )
        agents: dict[str, Any] = {"acp-agent": agent}
        app = AgentApp(agents)
        instance = AgentInstance(app=app, agents=agents, registry_version=0)
        handler = SlashCommandHandler("acp-session", instance, "acp-agent")

        assert handler._build_command_context().agent_provider is app
        assert app.plugin_commands is None
        assert "greet_tool" not in agent._execution_tools

        add_out = await handler.execute_command("plugins", "add demo-tools --project")
        assert "demo-tools" in add_out
        assert app.plugin_commands is not None and "demo_cmd" in app.plugin_commands
        assert "greet_tool" in agent._execution_tools

        rem_out = await handler.execute_command("plugins", "remove demo-tools --project")
        assert "demo-tools" in rem_out
        assert not app.plugin_commands or "demo_cmd" not in app.plugin_commands
        assert "greet_tool" not in agent._execution_tools
    finally:
        update_global_settings(old_settings)


@pytest.mark.asyncio
async def test_manifest_tools_enabled_false_and_runtime_toggle_persists(tmp_path: Path) -> None:
    from fast_agent.acp.slash_commands import SlashCommandHandler
    from fast_agent.config import get_settings, update_global_settings
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.fastagent import AgentInstance

    home_root = tmp_path / ".fast-agent"
    plugin_dir = _write_sample_plugin(home_root / "plugins" / "opt-in")
    (plugin_dir / "cmd.py").write_text(
        """from fast_agent.command_actions.models import PluginCommandActionResult

async def toggle_cmd(ctx):
    arg = (ctx.arguments or "").strip().lower()
    if arg == "on":
        state = await ctx.runtime.set_plugin_tools_enabled(plugin_name="opt-in", enabled=True)
    elif arg == "off":
        state = await ctx.runtime.set_plugin_tools_enabled(plugin_name="opt-in", enabled=False)
    else:
        state = await ctx.runtime.get_plugin_tools_state(plugin_name="opt-in")
    return PluginCommandActionResult(
        message=f"enabled={state.enabled} tools={','.join(state.tool_names)} path={state.config_path}"
    )
""",
        encoding="utf-8",
    )
    (plugin_dir / "plugin.yaml").write_text(
        """schema_version: 3
name: opt-in
version: 0.1.0
tools_enabled: false
commands:
  optin:
    description: Toggle opt-in tools
    handler: ./cmd.py:toggle_cmd
tools:
  greet_tool:
    handler: ./tools_mod.py:greet_tool
""",
        encoding="utf-8",
    )
    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(
        f"default_model: passthrough\nhome: '{home_root.as_posix()}'\nplugins:\n  enabled:\n    - opt-in\n",
        encoding="utf-8",
    )

    old_settings = get_settings()
    settings = get_settings(config_path=str(config_path))
    try:
        assert settings.commands is not None and "optin" in settings.commands
        assert settings._plugin_tools == ()

        agent = McpAgent(
            config=AgentConfig(name="acp-agent", instruction="test"),
            context=Context(config=settings),
        )
        assert "greet_tool" not in agent._execution_tools

        agents: dict[str, Any] = {"acp-agent": agent}
        app = AgentApp(agents)
        app.set_plugin_commands(settings.commands, base_path=config_path.parent)
        instance = AgentInstance(app=app, agents=agents, registry_version=0)
        handler = SlashCommandHandler("acp-session", instance, "acp-agent")

        status_out = await handler.execute_command("optin", "")
        assert "enabled=False" in status_out
        assert "greet_tool" not in agent._execution_tools

        on_out = await handler.execute_command("optin", "on")
        assert "enabled=True" in on_out
        assert "greet" in on_out and "tool" in on_out
        assert "greet_tool" in agent._execution_tools

        # Reloading settings from disk keeps tools enabled.
        reloaded = get_settings(config_path=str(config_path))
        assert reloaded.plugins.tools_enabled.get("opt-in") is True
        assert [spec.name for spec in reloaded._plugin_tools] == ["greet_tool"]

        off_out = await handler.execute_command("optin", "off")
        assert "enabled=False" in off_out
        assert "greet_tool" not in agent._execution_tools

        reloaded_off = get_settings(config_path=str(config_path))
        assert reloaded_off.plugins.tools_enabled.get("opt-in") is False
        assert reloaded_off._plugin_tools == ()
    finally:
        update_global_settings(old_settings)


def test_disabled_plugin_tools_do_not_block_other_plugin_tool_name(tmp_path: Path) -> None:
    from fast_agent.config import get_settings

    home_root = tmp_path / ".fast-agent"
    off_dir = _write_sample_plugin(home_root / "plugins" / "off-plugin")
    (off_dir / "plugin.yaml").write_text(
        """schema_version: 3
name: off-plugin
version: 0.1.0
tools_enabled: false
tools:
  greet_tool:
    handler: ./tools_mod.py:greet_tool
""",
        encoding="utf-8",
    )
    on_dir = _write_sample_plugin(home_root / "plugins" / "on-plugin")
    (on_dir / "plugin.yaml").write_text(
        """schema_version: 3
name: on-plugin
version: 0.1.0
tools:
  greet_tool:
    handler: ./tools_mod.py:greet_tool
""",
        encoding="utf-8",
    )
    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(
        f"default_model: passthrough\nhome: '{home_root.as_posix()}'\nplugins:\n  enabled:\n    - off-plugin\n    - on-plugin\n",
        encoding="utf-8",
    )
    settings = get_settings(config_path=str(config_path))
    assert [(spec.plugin_name, spec.name) for spec in settings._plugin_tools] == [
        ("on-plugin", "greet_tool")
    ]


def test_project_plugin_shadows_global_tools_and_renamed_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.config import get_settings

    global_home = tmp_path / "global-home"
    project_home = tmp_path / "project" / ".fast-agent"

    global_plugin = _write_sample_plugin(global_home / "plugins" / "shared-plugin")
    (global_plugin / "plugin.yaml").write_text(
        """schema_version: 3
name: shared-plugin
version: 0.1.0
tools_enabled: true
commands:
  sessions:
    description: Old command
    handler: ./tools_mod.py:greet_tool
tools:
  greet_tool:
    handler: ./tools_mod.py:greet_tool
""",
        encoding="utf-8",
    )
    (global_home / "fastagent.config.yaml").write_text(
        "plugins:\n  enabled:\n    - shared-plugin\n",
        encoding="utf-8",
    )

    project_plugin = _write_sample_plugin(project_home / "plugins" / "shared-plugin")
    (project_plugin / "plugin.yaml").write_text(
        """schema_version: 3
name: shared-plugin
version: 0.2.0
tools_enabled: false
commands:
  session:
    description: New command
    handler: ./tools_mod.py:greet_tool
tools:
  greet_tool:
    handler: ./tools_mod.py:greet_tool
""",
        encoding="utf-8",
    )
    project_config = tmp_path / "project" / "fastagent.config.yaml"
    project_config.write_text(
        f"default_model: passthrough\nhome: '{project_home.as_posix()}'\nplugins:\n  enabled:\n    - shared-plugin\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("FAST_AGENT_HOME", str(global_home))
    settings = get_settings(config_path=project_config)
    assert settings._plugin_tools == ()
    assert set(settings.commands or {}) == {"session"}
