"""Contract, runtime-annotation, decoupling, and lifecycle tests for McpPtcCoordinator."""

import ast
import inspect
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_type_hints

import pytest
from fastmcp.tools import FunctionTool
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent, Tool

from fast_agent.agents import mcp_agent, mcp_ptc_coordinator
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.mcp_ptc_coordinator import (
    McpPtcCoordinator,
    PtcDecision,
    PtcSelection,
)
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.context import Context
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.logging.logger import get_logger
from fast_agent.interfaces import FastAgentLLMProtocol
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.mcp.common import McpDestination
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.ptc import runtime as ptc_runtime
from fast_agent.ptc.catalog import PtcBindings, ToolRoute
from fast_agent.types import PromptMessageExtended, RequestParams


def _ok_result(text: str = "ok") -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=False)


def _make_standalone_coordinator(
    *,
    context: Context,
    config: AgentConfig | None = None,
    execution_tools: dict[str, FunctionTool] | None = None,
    environment_supported: bool = True,
    canonical_events: list[tuple[FastAgentLLMProtocol, bool]] | None = None,
) -> tuple[McpPtcCoordinator, dict[str, FunctionTool], list[tuple[str, ToolRoute | None]]]:
    tools = execution_tools if execution_tools is not None else {}
    calls: list[tuple[str, ToolRoute | None]] = []

    def displace_local_tool(original_name: str, displaced: FunctionTool) -> None:
        tools.pop(original_name, None)
        tools[displaced.name] = displaced

    async def call_tool_route(
        name: str,
        route: ToolRoute,
        arguments: dict[str, Any] | None,
        tool_use_id: str | None,
        request_params: RequestParams | None = None,
    ) -> CallToolResult:
        del arguments, tool_use_id, request_params
        calls.append((name, route))
        return _ok_result(f"routed:{route.origin}:{route.name}")

    async def call_unrouted_tool(
        name: str,
        arguments: dict[str, Any] | None,
        tool_use_id: str | None,
        request_params: RequestParams | None = None,
    ) -> CallToolResult:
        del arguments, tool_use_id, request_params
        calls.append((name, None))
        return _ok_result(f"unrouted:{name}")

    def on_canonical_changed(llm: FastAgentLLMProtocol, canonical: bool) -> None:
        if canonical_events is not None:
            canonical_events.append((llm, canonical))

    coordinator = McpPtcCoordinator(
        name="standalone-ptc",
        config=config or AgentConfig(name="standalone-ptc", servers=[]),
        context=context,
        logger=get_logger("test.standalone_ptc_coordinator"),
        execution_tools=tools,
        displace_local_tool=displace_local_tool,
        call_tool_route=call_tool_route,
        call_unrouted_tool=call_unrouted_tool,
        environment_supported=lambda: environment_supported,
        on_canonical_changed=on_canonical_changed,
    )
    return coordinator, tools, calls


def test_runtime_type_hints_resolve_across_module_and_mcp_agent_ptc_surface() -> None:
    assert "enabled" in get_type_hints(PtcSelection)
    assert "function_names" in get_type_hints(PtcDecision)
    assert get_type_hints(PtcDecision.canonical.fget)["return"] is bool
    assert "execution_tools" in get_type_hints(McpPtcCoordinator.__init__)

    for _, member in inspect.getmembers(McpPtcCoordinator):
        if inspect.isfunction(member):
            get_type_hints(member)
        elif isinstance(member, property):
            if member.fget is not None:
                get_type_hints(member.fget)
            if member.fset is not None:
                get_type_hints(member.fset)

    mcp_agent_ptc_methods = (
        McpAgent.restore_ptc,
        McpAgent.clear_session_ptc,
        McpAgent.restore_ptc_bindings,
        McpAgent._ptc_environment_supported,
        McpAgent.reserve_ptc_builtin_name,
        McpAgent.tool_surface,
    )
    for method in mcp_agent_ptc_methods:
        get_type_hints(method)

    mcp_agent_ptc_properties = (
        McpAgent.ptc_enabled,
        McpAgent.ptc_mention_names,
        McpAgent.ptc_search_enabled,
        McpAgent.ptc_bindings,
        McpAgent.ptc_store,
    )
    for prop in mcp_agent_ptc_properties:
        assert prop.fget is not None
        get_type_hints(prop.fget)
        if prop.fset is not None:
            get_type_hints(prop.fset)


def test_coordinator_has_no_mcp_agent_dependency_or_private_reach_ins() -> None:
    source = Path(mcp_ptc_coordinator.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    imported_modules.update(
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    )
    assert "fast_agent.agents.mcp_agent" not in imported_modules

    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "McpAgent" not in names

    # Coordinator may only access private attributes on `self`, never on another object.
    foreign_private_attrs = [
        f"{ast.unparse(node.value)}.{node.attr}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr.startswith("_")
        and not (node.attr.startswith("__") and node.attr.endswith("__"))
        and not (isinstance(node.value, ast.Name) and node.value.id == "self")
    ]
    assert foreign_private_attrs == []


def test_cold_import_does_not_load_mcp_agent_or_provider_stacks() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import fast_agent.agents.mcp_ptc_coordinator  # noqa: F401

assert "fast_agent.agents.mcp_agent" not in sys.modules
loaded_openai = [
    name for name in sys.modules
    if name == "openai" or name.startswith("openai.")
]
assert not loaded_openai, f"Cold import loaded openai: {loaded_openai}"
""",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.asyncio
async def test_decision_restore_clear_and_environment_gating_lifecycle() -> None:
    canonical_events: list[tuple[FastAgentLLMProtocol, bool]] = []
    supported = True
    context = Context(
        config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=None)),
    )
    tools: dict[str, FunctionTool] = {}
    coordinator = McpPtcCoordinator(
        name="policy-test",
        config=AgentConfig(name="policy-test", servers=[], model="sol"),
        context=context,
        logger=get_logger("test.ptc_policy_lifecycle"),
        execution_tools=tools,
        displace_local_tool=lambda _orig, _moved: None,
        call_tool_route=lambda *_args: _async_ok(),
        call_unrouted_tool=lambda *_args: _async_ok(),
        environment_supported=lambda: supported,
        on_canonical_changed=lambda llm, canonical: canonical_events.append((llm, canonical)),
    )

    try:
        # Model default enables canonical PTC when environment supports it.
        assert coordinator.enabled is True
        assert coordinator.canonical is True
        assert coordinator.runtime() is not None

        # Unsupported environment falls back gracefully for non-explicit model defaults...
        supported = False
        coordinator.environment_bound()
        assert coordinator.enabled is False
        assert coordinator.runtime() is None

        # ...and for restored session settings...
        coordinator.restore(True)
        assert coordinator.enabled is False

        # ...then activates when environment becomes supported, and clears cleanly.
        supported = True
        coordinator.environment_bound()
        assert coordinator.enabled is True

        passthrough = ModelFactory.create_factory("passthrough")(agent=None)
        assert coordinator.clear_session_override() is True
        assert coordinator.clear_session_override() is False
        decision = coordinator.on_llm_attached(passthrough)
        assert decision.enabled is False
        assert canonical_events == [(passthrough, False)]

        # Explicit user selection raises in an unsupported environment.
        supported = False
        explicit_llm = ModelFactory.create_factory("passthrough?ptc=on")(agent=None)
        with pytest.raises(AgentConfigError, match="local POSIX execution only"):
            coordinator.decide(explicit_llm)
    finally:
        await coordinator.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode, expected", [("auto", False), ("session", True), ("off", False)])
async def test_model_can_opt_out_of_automatic_session_helpers(
    monkeypatch: pytest.MonkeyPatch, mode: str, expected: bool
) -> None:
    settings = Settings.model_validate({"ptc": {"enabled": True, "function_persistence": mode}})
    coordinator, _, _ = _make_standalone_coordinator(context=Context(config=settings))
    spec = ModelFactory.resolve_model_spec("sol")
    assert spec.model_params is not None
    opted_out = spec.model_params.model_copy(update={"ptc_function_persistence": False})
    monkeypatch.setattr(
        coordinator, "_resolved_model", lambda llm: replace(spec, model_params=opted_out)
    )
    try:
        runtime = coordinator.runtime()
        assert runtime is not None
        assert ("@persist" in (runtime.model_tools([])[0].description or "")) is expected
    finally:
        await coordinator.close()


async def _async_ok() -> CallToolResult:
    return _ok_result()


@pytest.mark.asyncio
async def test_aliases_displaced_functions_and_reset_lifecycle() -> None:
    def user_subagent(prompt: str) -> str:
        return prompt

    user_fn = FunctionTool.from_function(user_subagent, name="subagent")
    context = Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True)))
    coordinator, tools, calls = _make_standalone_coordinator(
        context=context,
        execution_tools={"subagent": user_fn},
    )

    try:
        assert coordinator.reserve_builtin_name("subagent") is True
        assert "subagent" not in tools
        assert "subagent_tool" in tools
        displaced = coordinator.local_function("subagent")
        assert displaced is not None
        assert displaced.name == "subagent_tool"
        # Looking up by the displaced alias directly does not double-expose as an independent local function.
        assert coordinator.local_function("subagent_tool") is None

        builtin_schema = Tool(
            name="subagent",
            description="Built-in subagent",
            input_schema={"type": "object", "properties": {}},
            meta={"fast_agent": {"builtin": "subagent"}},
        )
        local_schema = Tool(
            name="subagent_tool",
            description="User subagent",
            input_schema={"type": "object", "properties": {}},
        )
        mcp_route = ToolRoute("mcp", "svc__echo", McpDestination("svc", "echo"))
        mcp_collision = Tool(
            name=PTC_TOOL_NAME,
            description="Remote colliding tool",
            input_schema={"type": "object", "properties": {}},
        )

        merged, routes = coordinator.merge_tools(
            [(mcp_collision, mcp_route)],
            [builtin_schema, local_schema],
        )
        merged_names = [tool.name for tool in merged]
        assert "subagent" in merged_names
        assert routes["subagent"] == ToolRoute("builtin", "subagent")
        assert routes["subagent_tool"] == ToolRoute("local", "subagent")

        mcp_alias = f"{mcp_route.name}_tool"
        assert mcp_alias in merged_names
        assert coordinator.has_alias(mcp_alias) is True
        assert coordinator.alias_route(mcp_alias) == mcp_route

        # Executing through the coordinator routes calls cleanly without McpAgent.
        runtime = coordinator.runtime()
        assert runtime is not None
        await coordinator.call_nested_tool(
            mcp_alias,
            {},
            "call-1",
            route=coordinator.alias_route(mcp_alias),
        )
        assert calls == [(mcp_alias, mcp_route)]

        saved = coordinator.bindings
        assert saved.listed[mcp_alias] == mcp_route

        coordinator.reset_conversation()
        assert coordinator.has_alias(mcp_alias) is False
        assert coordinator.bindings == PtcBindings({}, {})
    finally:
        await coordinator.close()


@pytest.mark.asyncio
async def test_mcp_agent_ptc_facade_delegates_to_coordinator(tmp_path: Path) -> None:
    def echo_local(text: str) -> str:
        return text

    agent = McpAgent(
        config=AgentConfig(name="ptc-facade-check", servers=[], shell=False, cwd=tmp_path),
        tools=[echo_local],
        context=Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))),
    )
    try:
        assert agent.ptc_enabled is True
        assert agent._ptc_environment_supported() is True
        assert agent._ptc.current_runtime is None

        runtime = agent._ptc.runtime()
        assert runtime is not None
        assert agent._ptc.current_runtime is runtime
        assert agent.ptc_store is runtime.store
        assert agent.ptc_search_enabled is True

        listed_with_ptc = {tool.name for tool in (await agent.list_tools()).tools}
        assert PTC_TOOL_NAME in listed_with_ptc
        assert agent.ptc_bindings == agent._ptc.bindings

        agent.restore_ptc(False)
        assert agent.ptc_enabled is False
        listed_without_ptc = {tool.name for tool in (await agent.list_tools()).tools}
        assert PTC_TOOL_NAME not in listed_without_ptc
        assert "echo_local" in listed_without_ptc
        assert agent.ptc_search_enabled is False
        assert agent.ptc_store is None
        assert runtime.batching_instruction not in agent.process_rendered_instruction("Base prompt")

        await agent.clear_session_ptc(refresh_instruction=False)
        assert agent.ptc_enabled is True
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_planned_ptc_offsets_include_setup_before_call_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pydantic_monty")
    clock = 10.0
    fake_time = SimpleNamespace(perf_counter=lambda: clock)
    monkeypatch.setattr(mcp_agent, "time", fake_time)
    monkeypatch.setattr(ptc_runtime, "time", fake_time)

    class AgentWithSetup(McpAgent):
        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any] | None = None,
            tool_use_id: str | None = None,
            *,
            request_params: RequestParams | None = None,
        ) -> CallToolResult:
            nonlocal clock
            clock += 0.125
            return await super().call_tool(
                name, arguments, tool_use_id, request_params=request_params
            )

    def echo_local(text: str) -> str:
        return text

    agent = AgentWithSetup(
        config=AgentConfig(name="ptc-timing", servers=[], shell=False, cwd=tmp_path),
        tools=[echo_local],
        context=Context(config=Settings(), ptc_enabled=True, ptc_search_forced=True),
    )
    arguments = {"code": "await search_tools(query='echo_local')"}
    request = PromptMessageExtended(
        role="assistant",
        content=[],
        tool_calls={
            "outer": CallToolRequest(
                params=CallToolRequestParams(name=PTC_TOOL_NAME, arguments=arguments)
            )
        },
    )
    try:
        response = await agent.run_tools(request)
        assert response.tool_results is not None
        planned = response.tool_results["outer"]
        direct = await agent.call_tool(PTC_TOOL_NAME, arguments, "outer")
    finally:
        await agent.shutdown()

    for result, offset in ((planned, 125.0), (direct, 0.0)):
        assert not result.is_error, result.content
        [receipt] = (result.meta or {})[FAST_AGENT_PTC_CALLS]
        assert receipt["tool"] == "search_tools"
        assert receipt["start_offset_ms"] == offset
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text.startswith("Script completed in 0.00s")


@pytest.mark.asyncio
async def test_standalone_restore_bindings_hints_and_sandbox_execution(tmp_path: Path) -> None:
    context = Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True)))
    coordinator, _tools, calls = _make_standalone_coordinator(
        context=context,
        config=AgentConfig(name="standalone-exec", servers=[], cwd=tmp_path),
    )

    try:
        runtime = coordinator.runtime()
        assert runtime is not None

        dest = McpDestination("svc", "add")
        route = ToolRoute("mcp", "svc__add", dest)
        mcp_tool = Tool(
            name="svc__add",
            description="Add numbers",
            input_schema={
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
            },
        )
        retired_route = ToolRoute("mcp", "svc__gone", McpDestination("svc", "gone"))
        prior_bindings = PtcBindings(
            functions={"gone_fn": retired_route, "add_fn": route},
            listed={"svc__gone": retired_route, "svc__add": route},
        )

        async def reconcile() -> None:
            merged, routes = coordinator.merge_tools([(mcp_tool, route)], [])
            runtime.model_tools(merged, routes=routes)

        retired = await coordinator.restore_bindings(prior_bindings, reconcile_tools=reconcile)
        assert retired == frozenset({"gone_fn"})
        assert coordinator.mention_names is not None
        assert "add_fn" in coordinator.mention_names

        # Unprefixed MCP alias lookup still yields the PTC direct-call hint.
        hint = coordinator.unavailable_tool_hint(
            "add",
            handles_locally=False,
            resolve_namespaced_mcp_name=lambda name: "svc__add" if name == "add" else None,
        )
        assert hint is not None
        assert PTC_TOOL_NAME in hint

        exec_result = await coordinator.call_tool(
            runtime,
            {"code": "await add_fn(x=7)"},
            "parent-1",
        )
        assert not exec_result.is_error
        assert calls == [("svc__add", route)]
    finally:
        await coordinator.close()
