"""Late PTC function announcements keep the `exec_sandbox` description byte-identical."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.subagent_tool import set_subagent_tool_enabled
from fast_agent.commands.renderers.tools_markdown import (
    render_tool_query_markdown,
    render_tools_markdown,
)
from fast_agent.commands.tool_summaries import build_tools_listing
from fast_agent.config import ProgrammaticToolCallingSettings, Settings, ShellSettings
from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL
from fast_agent.context import Context
from fast_agent.core.harness_tools import set_harness_tools
from fast_agent.history.turns import is_user_prompt
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.mcp.common import get_resource_name, get_server_name
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.mcp.mcp_aggregator import MCPAggregator, NamespacedTool
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.ptc.catalog import TOOL_SOURCES_FINGERPRINT_META
from fast_agent.ptc.context_blocks import is_generated_ptc_context_block, user_authored_content
from fast_agent.ptc.mentions import (
    LATE_TOOL_DEFINITIONS_META,
    TOOL_DEFINITIONS_META,
    TOOL_DEFINITIONS_TAG,
    expand_tool_mentions,
)
from fast_agent.ptc.runtime import ProgrammaticToolRuntime
from fast_agent.session import SessionHydrator
from fast_agent.session.session_manager import SessionManager
from fast_agent.tools.function_tool_loader import build_default_function_tool
from fast_agent.tools.shell_runtime import ShellRuntime
from fast_agent.tools.tool_surface import ToolExposure
from fast_agent.types import RequestParams
from fast_agent.ui.message_display_helpers import extract_user_attachments

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from fastmcp.tools import FunctionTool

pytest.importorskip("pydantic_monty")


@pytest.fixture(autouse=True)
def _small_search_byte_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fast_agent.ptc.runtime.PTC_SEARCH_EXTRA_BYTE_THRESHOLD", 16_000)


def _mcp_tools(server: str, count: int, *, description_len: int = 5_000) -> list[Tool]:
    return [
        Tool(
            name=f"{server}__op_{index}",
            description="x" * description_len,
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        for index in range(count)
    ]


def _install_mcp_tools(aggregator: MCPAggregator, tools: list[Tool]) -> None:
    discovered = [
        NamespacedTool(
            tool=tool.model_copy(update={"name": get_resource_name(tool.name)}),
            server_name=get_server_name(tool.name),
            namespaced_tool_name=tool.name,
        )
        for tool in tools
    ]
    aggregator._namespaced_tool_map = {tool.namespaced_tool_name: tool for tool in discovered}
    aggregator._server_to_tool_map = {}
    for tool in discovered:
        aggregator._server_to_tool_map.setdefault(tool.server_name, []).append(tool)


def _image_gen_builtin(calls: list[str]) -> FunctionTool:
    def generate_image(prompt: str) -> str:
        """Generate an image from a prompt."""
        calls.append(prompt)
        return f"generated:{prompt}"

    tool = build_default_function_tool(generate_image, name="generate_image")
    tool.meta = {**(tool.meta or {}), "fast_agent": {"builtin": "image_gen"}}
    return tool


class _RecordedCall:
    def __init__(self, messages: list[PromptMessageExtended], tools: list[Tool] | None) -> None:
        self.messages = messages
        self.tools = list(tools or [])

    @property
    def sandbox_description(self) -> str:
        return next(tool.description or "" for tool in self.tools if tool.name == "exec_sandbox")

    @property
    def last_message(self) -> PromptMessageExtended:
        return self.messages[-1]

    def definition_blocks(self) -> list[TextContent]:
        return [
            block
            for block in self.last_message.content
            if isinstance(block, TextContent) and TOOL_DEFINITIONS_META in (block.meta or {})
        ]


def _record_llm(agent: McpAgent, monkeypatch: pytest.MonkeyPatch) -> list[_RecordedCall]:
    llm = agent.llm
    assert isinstance(llm, PassthroughLLM)
    recorded: list[_RecordedCall] = []
    apply_prompt = llm._apply_prompt_provider_specific

    async def recording(
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        recorded.append(_RecordedCall(list(messages), tools))
        return await apply_prompt(messages, request_params, tools, is_template)

    monkeypatch.setattr(llm, "_apply_prompt_provider_specific", recording)
    return recorded


@asynccontextmanager
async def _running(
    *,
    search: bool = False,
    enabled: bool = True,
    name: str = "late-ptc",
    session_helpers: bool = False,
) -> AsyncGenerator[McpAgent]:
    agent = McpAgent(
        AgentConfig(name, instruction="Be concise.", skills=[], servers=[]),
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(
                    enabled=enabled,
                    search=search,
                    function_persistence="session" if session_helpers else "off",
                ),
            ),
            server_registry=ServerRegistry(),
        ),
    )
    await agent.initialize()
    await agent.attach_llm(ModelFactory.create_factory("passthrough"))
    try:
        yield agent
    finally:
        await agent.shutdown()


@pytest.mark.parametrize(
    ("options", "marker"),
    [
        ({"file_read": True}, "slice_file"),
        ({"file_write": True}, "writing only"),
        ({"tool_format": "freeform"}, "FREEFORM"),
        ({"result_byte_limit": 33_000}, "about 33 KB"),
    ],
)
def test_sent_description_tracks_capabilities(options: dict[str, Any], marker: str) -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    original = runtime.model_tools([], **options)[0].description or ""
    assert marker in original
    runtime.mark_description_sent()

    changed = runtime.model_tools([])[0].description or ""
    assert marker not in changed
    runtime.mark_description_sent()
    # Ordinary late additions still leave the new prefix byte-identical.
    assert runtime.model_tools(_mcp_tools("github", 1))[0].description == changed
    assert runtime.model_tools([], **options)[0].description == original


@pytest.mark.parametrize("direct", [False, True])
def test_sent_description_tracks_shell(tmp_path: Path, direct: bool) -> None:
    tools = ShellRuntime(
        activation_reason="test",
        logger=logging.getLogger(__name__),
        model_shell_tool_name="shell",
        config=Settings(shell_execution=ShellSettings(tool_profile="luna_exec", show_bash=False)),
        working_directory=tmp_path,
    ).tools
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(direct_tools=["shell"] if direct else [])
    )
    without_shell = runtime.model_tools([])[0].description
    runtime.mark_description_sent()

    with_shell = runtime.model_tools(tools)[0].description or ""
    assert ("using the `shell` tool" if direct else "await shell(") in with_shell
    runtime.mark_description_sent()
    assert runtime.model_tools([*tools, *_mcp_tools("github", 1)])[0].description == with_shell
    if not direct:
        guided = runtime.model_tools(tools, output_guidance="helpers")[0].description or ""
        assert "show(r)" in guided
        runtime.mark_description_sent()
        assert runtime.model_tools(tools)[0].description == with_shell
        runtime.mark_description_sent()
    assert runtime.model_tools([])[0].description == without_shell
    if not direct:
        # Only continuing history saw the old shell definitions.
        assert runtime.description_versions()
        assert not runtime.description_versions(use_history=False)


@pytest.mark.asyncio
async def test_empty_source_error_names_the_input_field() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.model_tools([], tool_format="freeform")
    for arguments, field in [({}, "input"), ({"input": " "}, "input"), ({"code": ""}, "code")]:
        result = await runtime.execute(arguments, AsyncMock())
        assert result.is_error
        assert f"`{field}` must be a non-empty string" in (get_text(result.content[0]) or "")


@pytest.mark.asyncio
async def test_late_mcp_tools_keep_description_identical_announce_once_and_are_callable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running(search=False) as agent:
        mcp_calls: list[tuple[str, dict[str, object]]] = []

        async def call_mcp(
            name: str, arguments: dict[str, object], *args, **kwargs
        ) -> CallToolResult:
            del args, kwargs
            mcp_calls.append((name, dict(arguments)))
            return CallToolResult(content=[TextContent(type="text", text=f"ok:{name}")])

        monkeypatch.setattr(agent._aggregator, "call_tool", call_mcp)
        initial = _mcp_tools("github", 2, description_len=100)
        _install_mcp_tools(agent._aggregator, initial)
        recorded = _record_llm(agent, monkeypatch)

        await agent.generate("turn 1", RequestParams(max_iterations=1))
        assert len(recorded) == 1
        assert "async def github__op_0(" in recorded[0].sandbox_description
        assert recorded[0].definition_blocks() == []

        late_tool = Tool(
            name="hf__search_models",
            description="Search Hugging Face models.",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        _install_mcp_tools(agent._aggregator, [*initial, late_tool])

        await agent.generate("turn 2", RequestParams(max_iterations=1))
        assert len(recorded) == 2
        assert recorded[1].sandbox_description == recorded[0].sandbox_description
        assert "hf__search_models" not in recorded[1].sandbox_description

        (block,) = recorded[1].definition_blocks()
        assert (block.meta or {}).get(TOOL_DEFINITIONS_META) == ["hf__search_models"]
        assert f"<{TOOL_DEFINITIONS_TAG}>" in block.text
        assert "Now available in `exec_sandbox`:" in block.text
        assert "async def hf__search_models(*, query: str) -> str | Any:" in block.text
        assert is_generated_ptc_context_block(block)

        result = await agent.call_tool(
            "exec_sandbox",
            {"code": 'print(await hf__search_models(query="llama"))'},
        )
        assert not result.is_error
        assert "ok:hf__search_models" in (get_text(result.content[0]) or "")
        assert mcp_calls == [("hf__search_models", {"query": "llama"})]

        await agent.generate("turn 3", RequestParams(max_iterations=1))
        assert len(recorded) == 3
        assert recorded[2].sandbox_description == recorded[0].sandbox_description
        assert recorded[2].definition_blocks() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [False, True])
@pytest.mark.parametrize("builtin_kind", ["subagent", "image_gen"])
async def test_late_builtins_announce_once_without_changing_description_or_double_announcing_search(
    monkeypatch: pytest.MonkeyPatch,
    search: bool,
    builtin_kind: str,
) -> None:
    async with _running(search=search) as agent:
        initial = _mcp_tools("github", 4)
        _install_mcp_tools(agent._aggregator, initial)
        recorded = _record_llm(agent, monkeypatch)

        await agent.generate("turn 1", RequestParams(max_iterations=1))
        assert len(recorded) == 1
        assert ("async def search_tools(" in recorded[0].sandbox_description) is search

        image_calls: list[str] = []
        if builtin_kind == "subagent":
            assert set_subagent_tool_enabled(agent, True)
            expected_name = "subagent"
        else:
            agent.add_tool(_image_gen_builtin(image_calls))
            expected_name = "generate_image"

        if search:
            # Deferred non-builtins arriving alongside a late builtin are covered by the roster only.
            _install_mcp_tools(agent._aggregator, [*initial, *_mcp_tools("hf", 2)])

        await agent.generate("turn 2", RequestParams(max_iterations=1))
        assert len(recorded) == 2
        assert recorded[1].sandbox_description == recorded[0].sandbox_description
        assert expected_name not in recorded[1].sandbox_description

        (block,) = recorded[1].definition_blocks()
        assert (block.meta or {}).get(TOOL_DEFINITIONS_META) == [expected_name]
        assert f"async def {expected_name}(" in block.text
        assert "hf__op_0" not in block.text

        if search:
            roster_blocks = [
                b
                for b in recorded[1].last_message.content
                if isinstance(b, TextContent) and TOOL_SOURCES_FINGERPRINT_META in (b.meta or {})
            ]
            assert len(roster_blocks) == 1
            assert "- hf: 2 functions" in roster_blocks[0].text

        if builtin_kind == "image_gen":
            result = await agent.call_tool(
                "exec_sandbox",
                {"code": 'print(await generate_image(prompt="sunset"))'},
            )
            assert not result.is_error
            assert "generated:sunset" in (get_text(result.content[0]) or "")
            assert image_calls == ["sunset"]

        await agent.generate("turn 3", RequestParams(max_iterations=1))
        assert len(recorded) == 3
        assert recorded[2].sandbox_description == recorded[0].sandbox_description
        assert recorded[2].definition_blocks() == []


@pytest.mark.asyncio
async def test_mid_turn_late_add_announces_on_tool_result_before_next_llm_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running(search=False) as agent:
        image_calls: list[str] = []

        def enable_imaging() -> str:
            """Enable image generation mid-turn."""
            agent.add_tool(_image_gen_builtin(image_calls))
            return "enabled"

        agent.add_tool(build_default_function_tool(enable_imaging))
        recorded = _record_llm(agent, monkeypatch)

        await agent.generate(
            '***CALL_TOOL exec_sandbox {"code": "await enable_imaging()"}',
            RequestParams(max_iterations=2),
        )

        assert len(recorded) == 2
        assert recorded[1].sandbox_description == recorded[0].sandbox_description
        assert "generate_image" not in recorded[1].sandbox_description

        tool_msg = recorded[1].last_message
        assert tool_msg.role == "user" and bool(tool_msg.tool_results)
        assert not is_user_prompt(tool_msg)
        assert user_authored_content(tool_msg.content) == []

        (block,) = recorded[1].definition_blocks()
        assert (block.meta or {}).get(TOOL_DEFINITIONS_META) == ["generate_image"]
        assert "async def generate_image(*, prompt: str)" in block.text

        # Callable immediately and not re-announced on the following user turn.
        result = await agent.call_tool(
            "exec_sandbox",
            {"code": 'print(await generate_image(prompt="aurora"))'},
        )
        assert not result.is_error
        assert image_calls == ["aurora"]

        await agent.generate("follow up", RequestParams(max_iterations=1))
        assert len(recorded) == 3
        assert recorded[2].sandbox_description == recorded[0].sandbox_description
        assert recorded[2].definition_blocks() == []


@pytest.mark.asyncio
async def test_late_function_is_reannounced_after_compaction_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running(search=False) as agent:
        _install_mcp_tools(agent._aggregator, _mcp_tools("github", 1, description_len=80))
        recorded = _record_llm(agent, monkeypatch)

        await agent.generate("turn 1", RequestParams(max_iterations=1))
        image_calls: list[str] = []
        agent.add_tool(_image_gen_builtin(image_calls))

        await agent.generate("turn 2", RequestParams(max_iterations=1))
        assert len(recorded[1].definition_blocks()) == 1

        await agent.generate("turn 3", RequestParams(max_iterations=1))
        assert recorded[2].definition_blocks() == []

        checkpoint = PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="Compacted summary.")],
            channels={FAST_AGENT_COMPACTION_CHANNEL: [TextContent(type="text", text="{}")]},
        )
        agent.load_message_history([*agent.message_history, checkpoint, Prompt.assistant("ack")])

        await agent.generate("after compaction", RequestParams(max_iterations=1))
        assert recorded[3].sandbox_description == recorded[0].sandbox_description
        (reannounced,) = recorded[3].definition_blocks()
        assert (reannounced.meta or {}).get(TOOL_DEFINITIONS_META) == ["generate_image"]

        await agent.generate("after compaction 2", RequestParams(max_iterations=1))
        assert recorded[4].sandbox_description == recorded[0].sandbox_description
        assert recorded[4].definition_blocks() == []


@pytest.mark.asyncio
async def test_removing_late_tool_keeps_retired_unavailable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running(search=False) as agent:
        _install_mcp_tools(agent._aggregator, _mcp_tools("github", 1, description_len=80))
        recorded = _record_llm(agent, monkeypatch)

        await agent.generate("turn 1", RequestParams(max_iterations=1))

        image_calls: list[str] = []
        agent.add_tool(_image_gen_builtin(image_calls))
        await agent.generate("turn 2", RequestParams(max_iterations=1))
        assert len(recorded[1].definition_blocks()) == 1

        agent.remove_tool("generate_image")
        await agent.generate("turn 3", RequestParams(max_iterations=1))
        assert recorded[2].sandbox_description == recorded[0].sandbox_description
        assert recorded[2].definition_blocks() == []

        result = await agent.call_tool(
            "exec_sandbox",
            {"code": 'await generate_image(prompt="gone")'},
        )
        assert result.is_error
        assert "`generate_image` is no longer available" in (get_text(result.content[0]) or "")

        # Removing a late MCP tool behaves the same way.
        late_mcp = Tool(name="hf__ephemeral", input_schema={"type": "object"})
        _install_mcp_tools(
            agent._aggregator,
            [*_mcp_tools("github", 1, description_len=80), late_mcp],
        )
        await agent.generate("turn 4", RequestParams(max_iterations=1))
        assert len(recorded[3].definition_blocks()) == 1
        _install_mcp_tools(agent._aggregator, _mcp_tools("github", 1, description_len=80))
        await agent.generate("turn 5", RequestParams(max_iterations=1))
        assert recorded[4].sandbox_description == recorded[0].sandbox_description
        mcp_err = await agent.call_tool("exec_sandbox", {"code": "await hf__ephemeral()"})
        assert mcp_err.is_error
        assert "`hf__ephemeral` is no longer available" in (get_text(mcp_err.content[0]) or "")


@pytest.mark.asyncio
async def test_baseline_resets_on_clear_model_switch_and_session_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running(search=False, name="resume-target") as agent:
        _install_mcp_tools(agent._aggregator, _mcp_tools("github", 1, description_len=80))
        recorded = _record_llm(agent, monkeypatch)

        await agent.generate("turn 1", RequestParams(max_iterations=1))
        image_calls: list[str] = []
        agent.add_tool(_image_gen_builtin(image_calls))
        await agent.generate("turn 2", RequestParams(max_iterations=1))
        assert "generate_image" not in recorded[1].sandbox_description

        # Conversation clear resets baseline: late tool folds into the fresh description.
        agent.clear()
        await agent.generate("after clear", RequestParams(max_iterations=1))
        assert "async def generate_image(" in recorded[2].sandbox_description
        assert recorded[2].definition_blocks() == []

        # Another late tool, then model switch resets baseline as well.
        assert set_subagent_tool_enabled(agent, True)
        await agent.generate("with late subagent", RequestParams(max_iterations=1))
        assert "async def subagent(" not in recorded[3].sandbox_description
        assert len(recorded[3].definition_blocks()) == 1

        await agent.attach_llm(ModelFactory.create_factory("passthrough"))
        recorded_switched = _record_llm(agent, monkeypatch)
        await agent.generate("after model switch", RequestParams(max_iterations=1))
        assert "async def subagent(" in recorded_switched[0].sandbox_description
        assert recorded_switched[0].definition_blocks() == []

        # Session resume leaves baseline unset so the resumed session captures a fresh description.
        manager = SessionManager(cwd=tmp_path, home_override=tmp_path, respect_env_override=False)
        session = manager.create_session()
        await session.save_history(agent)

    async with _running(search=False, name="resume-target") as resumed:
        _install_mcp_tools(resumed._aggregator, _mcp_tools("github", 1, description_len=80))
        resumed.add_tool(_image_gen_builtin([]))
        assert set_subagent_tool_enabled(resumed, True)
        await SessionHydrator().hydrate_session(
            session=session,
            agents={resumed.name: resumed},
            fallback_agent_name=resumed.name,
        )
        recorded_resumed = _record_llm(resumed, monkeypatch)
        await resumed.generate("after resume", RequestParams(max_iterations=1))
        assert "async def generate_image(" in recorded_resumed[0].sandbox_description
        assert "async def subagent(" in recorded_resumed[0].sandbox_description
        assert recorded_resumed[0].definition_blocks() == []


@pytest.mark.asyncio
async def test_tool_surface_and_stateless_requests_reflect_late_functions() -> None:
    async with _running(search=False) as agent:
        _install_mcp_tools(agent._aggregator, _mcp_tools("github", 1, description_len=80))
        await agent.generate("turn 1", RequestParams(max_iterations=1))

        agent.add_tool(_image_gen_builtin([]))
        surface_before = await agent.tool_surface()
        late_item = surface_before.find("generate_image")
        assert late_item is not None
        assert late_item.exposure is ToolExposure.PROGRAMMATIC
        assert late_item.late and not late_item.deferred
        assert late_item.context_tokens == 0
        assert late_item.stub_tokens > 0
        assert not late_item.seen

        listing = build_tools_listing(agent, surface_before)
        upfront_item = surface_before.find("github__op_0")
        assert upfront_item is not None
        assert listing.programmatic_tokens == upfront_item.context_tokens
        markdown = render_tools_markdown(listing, heading="Tools", show_all=True)
        assert "generate_image" in markdown and "late" in markdown
        detail = render_tool_query_markdown("generate_image", surface_before)
        assert detail is not None and "added after the initial" in detail

        # Stateless request (`use_history=False`) receives its own late-function announcement.
        stateless_resp = await agent.generate(
            [Prompt.user("stateless")],
            RequestParams(max_iterations=1, use_history=False),
        )
        assert "Now available in `exec_sandbox`:" in (stateless_resp.all_text() or "")
        after_stateless = (await agent.tool_surface()).find("generate_image")
        assert after_stateless is not None and not after_stateless.seen

        # Normal turn records the announcement in history, marking `seen=True`,
        # without masquerading as a user-attached `^tool:` mention badge.
        await agent.generate("turn 2", RequestParams(max_iterations=1))
        turn2_user = agent.message_history[-2]
        assert any(
            isinstance(b, TextContent) and LATE_TOOL_DEFINITIONS_META in (b.meta or {})
            for b in turn2_user.content
        )
        assert extract_user_attachments(turn2_user) == []

        surface_after = await agent.tool_surface()
        late_after = surface_after.find("generate_image")
        assert late_after is not None and late_after.seen

        mentioned = Prompt.user("Use ^tool:generate_image")
        expand_tool_mentions(surface_after, mentioned)
        assert extract_user_attachments(mentioned) == ["tool:generate_image"]


@pytest.mark.asyncio
async def test_late_renamed_builtin_does_not_mutate_existing_baseline_stubs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = McpAgent(
        AgentConfig(
            "rename-baseline", instruction="Be concise.", skills=[], servers=[], shell=True
        ),
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(enabled=True, search=False),
                shell_execution=ShellSettings(enable_attach_media="on"),
            ),
            server_registry=ServerRegistry(),
        ),
    )
    await agent.initialize()
    await agent.attach_llm(ModelFactory.create_factory("passthrough"))
    try:
        set_harness_tools(agent, False)

        def get_resource() -> str:
            return "user-local"

        agent.add_tool(build_default_function_tool(get_resource, name="get_resource"))
        recorded = _record_llm(agent, monkeypatch)

        await agent.generate("turn 1", RequestParams(max_iterations=1))
        assert "async def attach_media(" in recorded[0].sandbox_description

        # Enabling harness tools late assigns `get_resource_2` without mutating `attach_media` in baseline.
        set_harness_tools(agent, True)
        await agent.generate("turn 2", RequestParams(max_iterations=1))
        assert recorded[1].sandbox_description == recorded[0].sandbox_description
        (block,) = recorded[1].definition_blocks()
        assert "get_resource_2" in ((block.meta or {}).get(TOOL_DEFINITIONS_META) or [])
        surface = await agent.tool_surface()
        assert surface.find("get_resource") is not None
        res = await agent.call_tool("exec_sandbox", {"code": "print(await get_resource())"})
        assert not res.is_error and "user-local" in (get_text(res.content[0]) or "")
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_direct_tools_mode_remains_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _running(enabled=False) as agent:
        _install_mcp_tools(agent._aggregator, _mcp_tools("github", 1, description_len=80))
        recorded = _record_llm(agent, monkeypatch)

        await agent.generate("turn 1", RequestParams(max_iterations=1))
        assert [t.name for t in recorded[0].tools] == ["github__op_0"]

        agent.add_tool(_image_gen_builtin([]))
        await agent.generate("turn 2", RequestParams(max_iterations=1))
        assert {t.name for t in recorded[1].tools} == {"github__op_0", "generate_image"}
        assert recorded[1].definition_blocks() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("exposure", ["upfront", "late", "mention", "unseen"])
async def test_definition_transitions(monkeypatch: pytest.MonkeyPatch, exposure: str) -> None:
    """Replay the same catalog trace for each way a function can enter the context."""
    search = exposure in {"mention", "unseen"}
    async with _running(search=search) as agent:
        recorded = _record_llm(agent, monkeypatch)
        other = _mcp_tools("other", 4 if search else 1)
        first = Tool(
            name="demo__lookup", description="First edition", input_schema={"type": "object"}
        )
        second = first.model_copy(update={"description": "Second edition"})
        third = second.model_copy(
            update={
                "input_schema": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                    "required": ["id"],
                }
            }
        )

        def install(tool: Tool | None) -> None:
            _install_mcp_tools(agent._aggregator, other + ([tool] if tool else []))

        if exposure == "late":
            install(None)
            await agent.generate("before addition", RequestParams(max_iterations=1))
        install(first)
        prompt = Prompt.user("Use ^tool:demo__lookup" if exposure == "mention" else "hello")
        if exposure == "mention":
            expand_tool_mentions(await agent.tool_surface(), prompt)
        await agent.generate([prompt], RequestParams(max_iterations=1))
        description = recorded[0].sandbox_description
        assert ("demo__lookup" in description) == (exposure == "upfront")
        assert bool(recorded[-1].definition_blocks()) == (exposure in {"mention", "late"})

        # The catalog can change repeatedly before the next model step. Reverting
        # before the first row should be silent; inspection isn't delivery.
        install(second)
        pending = (await agent.tool_surface()).find("demo__lookup")
        assert pending and pending.changed is (exposure != "unseen")

        # One row per model step; intermediate catalog reads must not consume a notice.
        for tool, expected in [
            (first, None),
            (second, "Second edition"),
            (second, None),
            (first, "First edition"),  # A -> B -> A is not a duplicate.
            (third, "id: int"),
            (None, "Removed"),
            (None, None),
            (third, "id: int"),  # restored with the very same version
            (third, None),
        ]:
            install(tool)
            surface = await agent.tool_surface()
            item = surface.find("demo__lookup")
            if exposure == "unseen":
                expected = None
            if item is not None:
                assert item.changed is (expected is not None)
                assert item.seen is (expected is None and exposure in {"late", "mention"})
            await agent.generate("continue", RequestParams(max_iterations=1))
            call = recorded[-1]
            assert call.sandbox_description == description
            assert not call.definition_blocks()
            assert extract_user_attachments(call.last_message) == []
            text = call.last_message.all_text() or ""
            assert text.count("<fastagent:tool-changes>") == int(expected is not None)
            if expected is None:
                assert "demo__lookup" not in text
            else:
                assert expected in text and "demo__lookup" in text
                assert ("async def demo__lookup(" in text) is (tool is not None)
                assert "other__" not in text
                assert len(user_authored_content(call.last_message.content)) == 1


@pytest.mark.asyncio
async def test_mention_supersedes_pending_update_and_checkpoint_forgets_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running(search=True) as agent:
        recorded = _record_llm(agent, monkeypatch)
        tools = _mcp_tools("demo", 5)
        for version in ("v1", "v2"):
            tools[0] = tools[0].model_copy(update={"description": version})
            _install_mcp_tools(agent._aggregator, tools)
            message = Prompt.user("Use ^tool:demo__op_0")
            expand_tool_mentions(await agent.tool_surface(), message)
            await agent.generate([message], RequestParams(max_iterations=1))
            text = recorded[-1].last_message.all_text() or ""
            assert text.count("async def demo__op_0(") == 1
            assert version in text and "tool-changes" not in text

        _install_mcp_tools(agent._aggregator, tools[1:])
        await agent.generate("independent", RequestParams(max_iterations=1, use_history=False))
        assert "tool-changes" not in (recorded[-1].last_message.all_text() or "")
        checkpoint = PromptMessageExtended(
            role="user",
            channels={FAST_AGENT_COMPACTION_CHANNEL: [TextContent(type="text", text="{}")]},
        )
        agent.load_message_history([*agent.message_history, checkpoint, Prompt.assistant("ack")])
        await agent.generate("continue", RequestParams(max_iterations=1))
        assert "tool-changes" not in (recorded[-1].last_message.all_text() or "")


@pytest.mark.asyncio
async def test_upfront_to_search_remembers_only_previous_exposures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _running(search=True) as agent:
        recorded = _record_llm(agent, monkeypatch)
        tools = _mcp_tools("demo", 6)
        _install_mcp_tools(agent._aggregator, tools[:1])
        await agent.generate("hello", RequestParams(max_iterations=1))
        assert "async def demo__op_0(" in recorded[-1].sandbox_description
        _install_mcp_tools(agent._aggregator, tools)
        await agent.generate("activate search", RequestParams(max_iterations=1))
        assert "async def search_tools(" in recorded[-1].sandbox_description
        assert "tool-changes" not in (recorded[-1].last_message.all_text() or "")
        _install_mcp_tools(agent._aggregator, tools[2:])
        await agent.generate("after removal", RequestParams(max_iterations=1))
        text = recorded[-1].last_message.all_text() or ""
        assert "Removed" in text and "demo__op_0" in text and "demo__op_1" not in text


@pytest.mark.asyncio
async def test_session_helper_announcement_on_handoff_and_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reminders(call: _RecordedCall) -> list[str]:
        return [
            block.text
            for block in call.last_message.content
            if isinstance(block, TextContent) and "<fastagent:session-helpers>" in block.text
        ]

    async with _running(session_helpers=True) as agent:
        calls = _record_llm(agent, monkeypatch)
        await agent.generate("start", RequestParams(max_iterations=1))
        baseline = calls[0].sandbox_description
        assert "@persist" in baseline and "functions and imports reset" not in baseline
        assert not reminders(calls[0])
        code = '@persist\nasync def audit(row: str, tag="secret-tag"):\n    return row + tag'
        saved = await agent.call_tool("exec_sandbox", {"code": code})
        assert not saved.is_error
        assert "secret-tag" not in (get_text(saved.content[0]) or "")
        agent.load_message_history(
            [
                *agent.message_history,
                PromptMessageExtended(role="user", content=[], tool_results={"parent": saved}),
                Prompt.assistant("saved"),
            ]
        )
        await agent.generate("ordinary turn", RequestParams(max_iterations=1))
        assert not reminders(calls[-1])
        assert calls[-1].sandbox_description == baseline

        await agent.attach_llm(ModelFactory.create_factory("passthrough"))
        switched = _record_llm(agent, monkeypatch)
        await agent.generate("handoff", RequestParams(max_iterations=1))
        [notice] = reminders(switched[-1])
        assert "async audit(row: str, tag=…)" in notice and "secret-tag" not in notice
        assert "return row" not in notice and "await helpers()" in notice
        assert len(user_authored_content(switched[-1].last_message.content)) == 1
        called = await agent.call_tool("exec_sandbox", {"code": 'await audit("fresh:")'})
        assert "fresh:secret-tag" in (get_text(called.content[0]) or "")
        await agent.generate("follow up", RequestParams(max_iterations=1))
        assert not reminders(switched[-1])

        checkpoint = PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="Summary.")],
            channels={FAST_AGENT_COMPACTION_CHANNEL: [TextContent(type="text", text="{}")]},
        )
        agent.load_message_history([*agent.message_history, checkpoint, Prompt.assistant("ack")])
        await agent.generate("after compaction", RequestParams(max_iterations=1))
        assert reminders(switched[-1]) == [notice]
        assert switched[-1].sandbox_description == baseline
        agent.clear()
        await agent.generate("fresh conversation", RequestParams(max_iterations=1))
        assert not reminders(switched[-1])
        assert (await agent.call_tool("exec_sandbox", {"code": 'await audit("new")'})).is_error
