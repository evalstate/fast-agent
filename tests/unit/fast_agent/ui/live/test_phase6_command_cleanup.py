"""Phase 6 contract and behavior tests: command cleanup, A2A sheet routes, copy picker, and deprecations."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from mcp_types import Tool

from fast_agent.a2a.config import A2AAgentConfig
from fast_agent.a2a.remote_agent import A2ARemoteAgent
from fast_agent.agents.agent_types import AgentConfig, AgentType
from fast_agent.commands.command_discovery import command_discovery_names
from fast_agent.commands.context import CommandContext, StaticAgentProvider
from fast_agent.commands.handlers.shared import SelectionOption, prompt_selection_after_message
from fast_agent.commands.handlers.skills import handle_remove_skill
from fast_agent.commands.results import CommandMessage
from fast_agent.tools.tool_surface import (
    ProgrammaticSurface,
    SurfaceTool,
    ToolExposure,
    ToolSurface,
)
from fast_agent.ui.live.a2a_sheet import A2AAgentSheet
from fast_agent.ui.live.command_io import (
    LIVE_EXTRA_COMMANDS,
    LiveCommandIO,
    _live_help_markdown,
    dispatch_live_slash_command,
)
from fast_agent.ui.live.model import AssistantProseItem, SessionActivityStore
from fast_agent.ui.live.picker_sheets import ToolCapabilitySheet
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.sheet_host import KeyEvent, ListSheet
from fast_agent.ui.live.slash_policy import classify_live_slash_input
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.prompt.completer import AgentCompleter
from fast_agent.ui.prompt.completion_adapter import (
    CompletionAdapter,
    CompletionQuery,
    derive_ghost_hint,
)
from fast_agent.ui.prompt.parser import deprecated_history_alias_notice, parse_special_input


def _sample_tool_surface() -> ToolSurface:
    return ToolSurface(
        tools=(
            SurfaceTool(
                tool=Tool(name="exec_sandbox", description="Run Python", input_schema={}),
                exposure=ToolExposure.MODEL,
                context_tokens=50,
            ),
            SurfaceTool(
                tool=Tool(name="github__create_issue", description="Create issue", input_schema={}),
                exposure=ToolExposure.PROGRAMMATIC,
                context_tokens=0,
                python_name="create_issue",
                stub="async def create_issue() -> dict: ...",
                deferred=True,
                stub_tokens=120,
                source="github",
            ),
        ),
        programmatic=ProgrammaticSurface(
            tool_name="exec_sandbox",
            vocabulary=1,
            tool_format="json",
            instructions="",
            type_check=False,
            max_duration_seconds=30,
            max_memory_mb=256,
            search_active=True,
        ),
    )


def _make_remote_a2a(name: str) -> A2ARemoteAgent:
    return A2ARemoteAgent(
        config=AgentConfig(name=name, agent_type=AgentType.A2A, use_history=True),
        a2a_config=A2AAgentConfig(url=f"https://agents.example.com/{name}", transport="JSONRPC"),
    )


class _FakeProvider:
    def __init__(self, agents: dict[str, Any]) -> None:
        self._agents = agents

    def _agent(self, name: str) -> Any:
        return self._agents[name]

    def visible_agent_names(self) -> list[str]:
        return list(self._agents.keys())


# 1. /tools browse & /tools explore -> ToolCapabilitySheet


@pytest.mark.asyncio
@pytest.mark.parametrize("cmd", ["/tools", "/tools browse", "/tools explore"])
async def test_tools_browse_and_explore_open_tool_capability_sheet(cmd: str) -> None:
    surface = _sample_tool_surface()

    class _ToolAgent:
        name = "dev"

        async def cached_tool_surface(self) -> ToolSurface:
            return surface

    provider = _FakeProvider({"dev": _ToolAgent()})
    opened: list[Any] = []

    async def _run_sheet(sheet: Any) -> Any:
        opened.append(sheet)
        return None

    io = LiveCommandIO(run_sheet_callback=_run_sheet, agent_name="dev")
    outcome = await dispatch_live_slash_command(
        cmd,
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        is_turn_active=True,
    )
    assert outcome.handled is True
    assert len(opened) == 1
    assert isinstance(opened[0], ToolCapabilitySheet)
    assert opened[0]._intent == "explore"
    assert classify_live_slash_input(cmd, is_turn_active=True) == "IMMEDIATE"


# 2. /mcp status|list & /events select hidden in live completion/help, preserved in non-live


def test_live_completion_hides_mcp_status_list_and_events_select() -> None:
    adapter = CompletionAdapter(
        agents=["dev"],
        current_agent="dev",
        live_extra_commands=LIVE_EXTRA_COMMANDS,
    )
    mcp_cands, _ = adapter.query(CompletionQuery(text_before_cursor="/mcp ", inserted=True))
    mcp_texts = {c.text.strip() for c in mcp_cands}
    assert "connect" in mcp_texts
    assert "cache" in mcp_texts
    assert "status" not in mcp_texts
    assert "list" not in mcp_texts

    events_cands, _ = adapter.query(CompletionQuery(text_before_cursor="/events ", inserted=True))
    events_texts = {c.text.strip() for c in events_cands}
    assert "list" in events_texts
    assert "select" not in events_texts

    events_ghost = derive_ghost_hint("/events ")
    assert events_ghost is not None and "select" not in events_ghost

    help_md = _live_help_markdown("scrollback")
    assert "/mcp list" not in help_md
    assert "/mcp status" not in help_md
    assert "/mcp cache" in help_md
    assert "Newline shortcuts: `Shift+Enter` and `Alt+Enter`" in help_md
    assert "Legacy terminal input often merges `Ctrl+M` with `Enter`" in help_md

    # Non-live completer retains legacy subcommands
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    non_live = AgentCompleter(agents=["dev"], current_agent="dev", live_mode=False)
    non_live_mcp = {c.text for c in non_live.get_completions(Document("/mcp "), CompleteEvent())}
    assert {"status", "list", "cache", "connect"}.issubset(non_live_mcp)
    non_live_events = {
        c.text for c in non_live.get_completions(Document("/events "), CompleteEvent())
    }
    assert "select" in non_live_events


# 3. /a2a list|status|tasks|card|transport open A2AAgentSheet on expected mode/tab/agent


@pytest.mark.asyncio
async def test_a2a_detail_and_browse_subcommands_open_sheet_with_initial_state() -> None:
    first = _make_remote_a2a("alpha")
    second = _make_remote_a2a("beta")
    provider = _FakeProvider({"dev": SimpleNamespace(name="dev"), "alpha": first, "beta": second})

    opened: list[A2AAgentSheet] = []

    async def _run_sheet(sheet: Any) -> Any:
        assert isinstance(sheet, A2AAgentSheet)
        opened.append(sheet)
        return None

    io = LiveCommandIO(run_sheet_callback=_run_sheet, agent_name="dev")

    await dispatch_live_slash_command(
        "/a2a list",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev", "alpha", "beta"],
        io=io,
        is_turn_active=True,
    )
    assert opened[-1]._mode == "browse"

    await dispatch_live_slash_command(
        "/a2a tasks beta",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev", "alpha", "beta"],
        io=io,
        is_turn_active=True,
    )
    sheet_tasks = opened[-1]
    assert sheet_tasks._mode == "detail"
    assert sheet_tasks.frame().active_tab == 1  # ("overview", "tasks", "card", "transport")
    summary = sheet_tasks._current_summary()
    assert summary is not None
    assert summary.name == "beta"
    # Esc goes back to browse list
    sheet_tasks.handle(KeyEvent("escape"))
    assert sheet_tasks._mode == "browse"

    await dispatch_live_slash_command(
        "/a2a card",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev", "alpha", "beta"],
        io=io,
        is_turn_active=True,
    )
    sheet_card = opened[-1]
    assert sheet_card._mode == "detail"
    assert sheet_card.frame().active_tab == 2
    assert sheet_card._current_summary() is not None
    assert sheet_card._current_summary().name == "alpha"

    await dispatch_live_slash_command(
        "/a2a transport beta",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev", "alpha", "beta"],
        io=io,
        is_turn_active=True,
    )
    sheet_transport = opened[-1]
    assert sheet_transport._mode == "detail"
    assert sheet_transport.frame().active_tab == 3
    assert sheet_transport._current_summary() is not None
    assert sheet_transport._current_summary().name == "beta"


# 4. /skills paged flags hidden in live completion, retained in non-live


def test_skills_paged_flags_hidden_in_live_completion_only() -> None:
    adapter = CompletionAdapter(
        agents=["dev"],
        current_agent="dev",
        live_extra_commands=LIVE_EXTRA_COMMANDS,
    )
    avail_cands, _ = adapter.query(
        CompletionQuery(text_before_cursor="/skills available --", inserted=True)
    )
    avail_flags = {c.text.strip() for c in avail_cands}
    assert "--registry" in avail_flags
    for hidden in ("--page", "--limit", "--compact", "--full"):
        assert hidden not in avail_flags

    ghost = derive_ghost_hint("/skills available ")
    assert ghost is not None
    for hidden in ("--page", "--limit", "--compact", "--full"):
        assert hidden not in ghost

    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    non_live = AgentCompleter(agents=["dev"], current_agent="dev", live_mode=False)
    non_live_flags = {
        c.text for c in non_live.get_completions(Document("/skills available --"), CompleteEvent())
    }
    assert {"--page", "--limit", "--compact", "--full"}.issubset(non_live_flags)


# 5. Numbered-menu selection sheets use short title + item names + meta in live mode


@pytest.mark.asyncio
async def test_prompt_selection_after_message_opens_rich_list_sheet_in_live_mode(
    tmp_path: Any,
) -> None:
    captured_sheets: list[ListSheet[str]] = []

    async def _run_sheet(sheet: Any) -> Any:
        assert isinstance(sheet, ListSheet)
        captured_sheets.append(sheet)
        return sheet.frame().rows[0].key

    io = LiveCommandIO(run_sheet_callback=_run_sheet, agent_name="dev")
    ctx = CommandContext(
        agent_provider=StaticAgentProvider({"dev": SimpleNamespace(name="dev")}),
        current_agent_name="dev",
        io=io,
    )
    chosen = await prompt_selection_after_message(
        ctx,
        content="1. alpha - first pack\n2. beta - second pack",
        right_info="packs",
        agent_name="dev",
        prompt="Install card pack by number or name (empty to cancel): ",
        options=["alpha", "beta"],
        sheet_title="install card pack",
        sheet_options=[
            SelectionOption(value="alpha", label="alpha", meta="first pack"),
            SelectionOption(value="beta", label="beta", meta="second pack"),
        ],
    )
    assert chosen == "alpha"
    assert not io.emitted_messages
    assert len(captured_sheets) == 1
    frame = captured_sheets[0].frame()
    assert frame.title == "install card pack"
    assert [r.label for r in frame.rows] == ["alpha", "beta"]
    assert [r.meta for r in frame.rows] == ["first pack", "second pack"]

    # Non-sheet-host IO preserves legacy emit + prompt_selection flow
    prompted: list[tuple[str, tuple[str, ...]]] = []

    async def _fallback_prompt(
        prompt: str, options: Any, allow_cancel: bool, default: str | None
    ) -> str | None:
        del allow_cancel, default
        prompted.append((prompt, tuple(options)))
        return "beta"

    plain_io = LiveCommandIO(prompt_selection_callback=_fallback_prompt, agent_name="dev")
    plain_ctx = CommandContext(
        agent_provider=StaticAgentProvider({"dev": SimpleNamespace(name="dev")}),
        current_agent_name="dev",
        io=plain_io,
    )
    chosen_plain = await prompt_selection_after_message(
        plain_ctx,
        content="1. alpha\n2. beta",
        right_info="packs",
        agent_name="dev",
        prompt="Install card pack by number or name (empty to cancel): ",
        options=["alpha", "beta"],
        sheet_title="install card pack",
        sheet_options=[SelectionOption(value="alpha", label="alpha", meta="first")],
    )
    assert chosen_plain == "beta"
    assert len(plain_io.emitted_messages) == 1
    assert prompted == [
        ("Install card pack by number or name (empty to cancel): ", ("alpha", "beta"))
    ]

    # Real handler check: /skills remove with two managed skills opens "remove skill" ListSheet
    skills_dir = tmp_path / "skills"
    for sname, sdesc in (("alpha-skill", "Alpha helper"), ("beta-skill", "Beta helper")):
        d = skills_dir / sname
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {sname}\ndescription: {sdesc}\n---\nBody\n",
            encoding="utf-8",
        )
    captured_sheets.clear()
    from fast_agent.config import Settings, SkillsSettings

    settings = Settings(
        skills=SkillsSettings(directories=[str(skills_dir)], marketplace_url=None),
        environment_dir=str(tmp_path),
    )
    skill_ctx = CommandContext(
        agent_provider=StaticAgentProvider(
            {"dev": SimpleNamespace(name="dev", config=SimpleNamespace(skills=None))}
        ),
        current_agent_name="dev",
        io=io,
        settings=settings,
    )
    await handle_remove_skill(skill_ctx, agent_name="dev", argument=None, interactive=True)
    assert len(captured_sheets) == 1
    sframe = captured_sheets[0].frame()
    assert sframe.title == "remove skill"
    assert [r.label for r in sframe.rows] == ["alpha-skill", "beta-skill"]
    assert [r.meta for r in sframe.rows] == ["Alpha helper", "Beta helper"]


# 6. /copy opens picker when >1 artifact, copies immediately when 1


def test_copy_command_opens_picker_when_multiple_artifacts_else_copies_immediately() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    turn = reducer.begin_turn("hi", agent_name="dev")
    turn.items.append(
        AssistantProseItem(item_id="a1", turn_id=turn.turn_id, markdown_text="first reply")
    )
    assert len(store.copyable_artifacts()) == 1

    stream = StreamSession(store=store, reducer=reducer)
    stream_calls: list[str] = []
    stream._handle_copy_latest = lambda: stream_calls.append("latest")  # type: ignore[method-assign]
    stream._handle_open_copy_picker = lambda: stream_calls.append("picker")  # type: ignore[method-assign]

    app = WorkbenchApp(store=store, reducer=reducer)
    app_calls: list[str] = []
    app.action_copy_latest = lambda: app_calls.append("latest")  # type: ignore[method-assign]
    app.action_open_copy_picker = lambda: app_calls.append("picker")  # type: ignore[method-assign]

    # Single artifact -> immediate copy
    stream.copy_latest_artifact()
    app.copy_latest_artifact()
    assert stream_calls == ["latest"]
    assert app_calls == ["latest"]

    # Multiple artifacts -> copy picker
    turn.items.append(
        AssistantProseItem(
            item_id="a2",
            turn_id=turn.turn_id,
            markdown_text="second reply\n```python\nprint(1)\n```",
        )
    )
    assert len(store.copyable_artifacts()) > 1
    stream.copy_latest_artifact()
    app.copy_latest_artifact()
    assert stream_calls == ["latest", "picker"]
    assert app_calls == ["latest", "picker"]
    assert classify_live_slash_input("/copy", is_turn_active=True) == "IMMEDIATE"


# 7. Deprecated /save, /save_history, /load, /load_history


@pytest.mark.asyncio
async def test_deprecated_history_aliases_hidden_but_working_with_notice(tmp_path: Any) -> None:
    # Hidden from discovery index and completion, while /resume, /rename, /fast stay
    index_names = set(command_discovery_names())
    for removed in ("save", "save_history", "load", "load_history"):
        assert removed not in index_names
    for kept in ("resume", "rename", "fast"):
        assert kept in index_names

    adapter = CompletionAdapter(
        agents=["dev"],
        current_agent="dev",
        live_extra_commands=LIVE_EXTRA_COMMANDS,
    )
    cands, _ = adapter.query(CompletionQuery(text_before_cursor="/", inserted=True))
    comp_cmds = {c.text.strip().lstrip("/") for c in cands}
    for removed in ("save", "save_history", "load", "load_history"):
        assert removed not in comp_cmds
    assert "resume" in comp_cmds
    assert "rename" in comp_cmds

    # Still parse and have exact notice text
    assert (
        deprecated_history_alias_notice("/save")
        == "/save is deprecated and will be removed in 0.11.0 — use /history save or sessions"
    )
    assert (
        deprecated_history_alias_notice("/load_history")
        == "/load_history is deprecated and will be removed in 0.11.0 — use /history load or sessions"
    )
    assert deprecated_history_alias_notice("/resume") is None
    assert parse_special_input("/save out.md") is not None

    # Dispatch in live mode emits deprecation notice and executes save
    out_file = tmp_path / "hist.json"

    class _FakeHistoryAgent:
        def __init__(self) -> None:
            self.name = "dev"
            self.message_history: list[Any] = []

    io = LiveCommandIO(agent_name="dev")
    outcome = await dispatch_live_slash_command(
        f"/save {out_file}",
        prompt_provider=_FakeProvider({"dev": _FakeHistoryAgent()}),
        current_agent="dev",
        available_agents=["dev"],
        io=io,
    )
    assert outcome.handled is True
    emitted_texts = [
        m.plain_text() if isinstance(m, CommandMessage) else str(m) for m in io.emitted_messages
    ]
    assert any(
        "/save is deprecated and will be removed in 0.11.0 — use /history save or sessions" in t
        for t in emitted_texts
    )


# 8. /mcp McpServerSheet prompts & resources wiring, @prefill:, and /prompt followup


@pytest.mark.asyncio
async def test_mcp_sheet_prompts_and_resources_wiring_prefill_and_prompt_followup() -> None:
    from mcp_types import (
        ListResourcesResult,
        ListResourceTemplatesResult,
        Prompt,
        PromptsCapability,
        Resource,
        ResourcesCapability,
        ResourceTemplate,
        ServerCapabilities,
    )

    from fast_agent.mcp.aggregator_status import ServerStatus
    from fast_agent.ui.live.picker_sheets import McpServerSheet
    from fast_agent.ui.prompt.resource_mentions import parse_mentions

    srv_status = ServerStatus(
        server_name="docs",
        is_connected=True,
        server_capabilities=ServerCapabilities(
            prompts=PromptsCapability(),
            resources=ResourcesCapability(),
        ),
    )

    class _FakeAgg:
        def resolve_server_key(self, name: str) -> str:
            return f"canonical-{name}"

        async def server_supports_feature(self, server_name: str, feature: str) -> bool:
            assert server_name == "canonical-docs"
            return feature == "resources"

        async def _execute_on_server(
            self,
            *,
            server_name: str,
            operation_type: str,
            operation_name: str,
            method_name: str,
            method_args: dict[str, Any],
            error_factory: Any = None,
        ) -> Any:
            del operation_type, operation_name, method_args, error_factory
            assert server_name == "canonical-docs"
            if method_name == "list_resources":
                return ListResourcesResult(
                    resources=[Resource(uri="docs://readme", name="readme")]  # type: ignore[arg-type]
                )
            if method_name == "list_resource_templates":
                return ListResourceTemplatesResult(
                    resource_templates=[
                        ResourceTemplate(uri_template="docs://item/{id}", name="item")
                    ]
                )
            raise AssertionError(f"unexpected method {method_name}")

    class _FakeMcpAgent:
        def __init__(self) -> None:
            self.name = "dev"
            self.aggregator = _FakeAgg()

        async def get_server_status(self) -> dict[str, ServerStatus]:
            return {"docs": srv_status}

        async def list_prompts(self, namespace: str | None = None) -> dict[str, list[Prompt]]:
            assert namespace == "docs"
            return {"docs": [Prompt(name="summarize", description="Summarize text")]}

    agent = _FakeMcpAgent()
    provider = _FakeProvider({"dev": agent})

    # A. Resource selection returns @prefill:^docs:docs://readme -> LiveSlashOutcome.buffer_prefill
    async def _pick_resource(sheet: Any) -> Any:
        assert isinstance(sheet, McpServerSheet)
        assert sheet._list_prompts is not None
        assert sheet._list_resources is not None
        # Enter detail -> tab to prompts -> tab to resources (or switch directly)
        sheet.handle(KeyEvent("enter"))
        step = sheet._switch_detail_tab("resources")
        assert step.effect is not None
        await step.effect()
        done = sheet.handle(KeyEvent("enter"))
        assert done.done is True
        return done.result

    io_res = LiveCommandIO(run_sheet_callback=_pick_resource, agent_name="dev")
    outcome_res = await dispatch_live_slash_command(
        "/mcp",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io_res,
        is_turn_active=True,
    )
    assert outcome_res.handled is True
    assert outcome_res.buffer_prefill == "^docs:docs://readme "
    parsed = parse_mentions(f"check {outcome_res.buffer_prefill}now")
    assert len(parsed.mentions) == 1
    assert parsed.mentions[0].server_name == "docs"
    assert parsed.mentions[0].resource_uri == "docs://readme"

    # B. Resource template selection returns @prefill:^docs:docs://item/{id}{
    async def _pick_template(sheet: Any) -> Any:
        assert isinstance(sheet, McpServerSheet)
        sheet.handle(KeyEvent("enter"))
        step = sheet._switch_detail_tab("resources")
        assert step.effect is not None
        await step.effect()
        sheet.handle(KeyEvent("down"))
        done = sheet.handle(KeyEvent("enter"))
        assert done.done is True
        return done.result

    io_tmpl = LiveCommandIO(run_sheet_callback=_pick_template, agent_name="dev")
    outcome_tmpl = await dispatch_live_slash_command(
        "/mcp",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io_tmpl,
        is_turn_active=True,
    )
    assert outcome_tmpl.buffer_prefill == "^docs:docs://item/{id}{"
    parsed_tmpl = parse_mentions(f"{outcome_tmpl.buffer_prefill}id=42}}")
    assert len(parsed_tmpl.mentions) == 1
    assert parsed_tmpl.mentions[0].server_name == "docs"
    assert parsed_tmpl.mentions[0].resource_uri == "docs://item/42"

    # C. Prompt selection returns /prompt docs__summarize and dispatches through followup_command
    seen_prompts: list[str] = []

    async def _pick_prompt(sheet: Any) -> Any:
        assert isinstance(sheet, McpServerSheet)
        sheet.handle(KeyEvent("enter"))
        step = sheet._switch_detail_tab("prompts")
        assert step.effect is not None
        await step.effect()
        done = sheet.handle(KeyEvent("enter"))
        assert done.done is True
        assert isinstance(done.result, str) and done.result.startswith("/prompt docs")
        seen_prompts.append(done.result)
        return done.result

    io_prompt = LiveCommandIO(run_sheet_callback=_pick_prompt, agent_name="dev")
    outcome_prompt = await dispatch_live_slash_command(
        "/mcp",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io_prompt,
        is_turn_active=False,
    )
    assert outcome_prompt.handled is True
    assert seen_prompts == ["/prompt docs__summarize"]

    # D. Fallback to agent_obj.list_resources(namespace=srv) when no aggregator is present
    class _FallbackAgent:
        name = "dev"

        async def get_server_status(self) -> dict[str, ServerStatus]:
            return {"docs": srv_status}

        async def list_resources(self, namespace: str | None = None) -> dict[str, list[str]]:
            assert namespace == "docs"
            return {"docs": ["docs://fallback"]}

    async def _pick_fallback_resource(sheet: Any) -> Any:
        assert isinstance(sheet, McpServerSheet)
        assert sheet._list_prompts is None
        assert sheet._list_resources is not None
        sheet.handle(KeyEvent("enter"))
        step = sheet._switch_detail_tab("resources")
        assert step.effect is not None
        await step.effect()
        done = sheet.handle(KeyEvent("enter"))
        assert done.done is True
        return done.result

    io_fb = LiveCommandIO(run_sheet_callback=_pick_fallback_resource, agent_name="dev")
    outcome_fb = await dispatch_live_slash_command(
        "/mcp",
        prompt_provider=_FakeProvider({"dev": _FallbackAgent()}),
        current_agent="dev",
        available_agents=["dev"],
        io=io_fb,
        is_turn_active=True,
    )
    assert outcome_fb.buffer_prefill == "^docs:docs://fallback "
