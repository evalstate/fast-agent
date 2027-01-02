"""F5 changes actual model tools on the selected agent, without editing configuration."""

from __future__ import annotations

import asyncio
import io
from contextvars import Context as TaskContext
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.config import MCPServerSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.session.session_manager import SessionManager
from fast_agent.skills import SkillManifest
from fast_agent.skills.mcp_registry import McpRegistrySkill, McpSkillRegistry
from fast_agent.tools.function_tool_loader import build_default_function_tool
from fast_agent.trace import capture_run, enabled
from fast_agent.ui.live.command_io import LiveCommandIO
from fast_agent.ui.live.controller import LiveSessionController
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.picker_sheets import McpServerSheet
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, SheetHost, TextEvent
from fast_agent.ui.live.skill_sheet import SkillCapabilitySheet
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.widgets import ChromeStatic
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.skill_capabilities import build_skill_capability_model
from tests.support.mcp_lifecycle import seed_attachment

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.ui.live.harness_sheet import HarnessSheet


def _controller(*agents: ToolAgent) -> LiveSessionController:
    store = SessionActivityStore()
    by_name = {a.name: a for a in agents}
    provider = SimpleNamespace(agents=by_name, _agent=by_name.__getitem__)
    return LiveSessionController(
        store=store,
        reducer=ActivityReducer(store),
        prompt_provider=provider,
        current_agent=agents[0].name,
        available_agents=[a.name for a in agents],
    )


def _detail(sheet: HarnessSheet) -> str:
    detail = sheet.frame().detail
    assert detail is not None
    return " ".join(line.plain for line in detail.lines)


async def _tools(agent: ToolAgent) -> set[str]:
    return {t.name for t in (await agent.list_tools()).tools}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "enabled, mode, expected",
    [(True, "auto", "on (auto)"), (False, "auto", "off (auto)"), (True, "off", "off")],
)
async def test_ptc_detail_reports_effective_session_helpers(
    enabled: bool, mode: str, expected: str
) -> None:
    settings = Settings.model_validate({"ptc": {"enabled": enabled, "function_persistence": mode}})
    agent = McpAgent(
        AgentConfig("dev", model="passthrough", skills=[]),
        context=Context(config=settings, server_registry=ServerRegistry(settings)),
    )
    try:
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        index = next(
            i for i, row in enumerate(sheet.frame().rows) if row.label == "Programmatic tools (PTC)"
        )
        sheet.handle(KeyEvent("focus_row", row_index=index))
        assert f"@persist: {expected}" in _detail(sheet)
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_toggles_are_independent_and_refresh_model_tools_and_status() -> None:
    settings = Settings()
    settings.discovery.tools_enabled = False
    agent = McpAgent(
        AgentConfig("dev", model="passthrough", skills=[]),
        context=Context(config=settings, server_registry=ServerRegistry(settings)),
    )
    try:
        controller = _controller(agent)
        initial = await _tools(agent)
        sheet = controller.build_harness_sheet(LiveCommandIO(), lambda: False)
        assert await _tools(agent) == initial

        sheet.handle(KeyEvent("down"))
        sheet.handle(TextEvent(" "))
        assert await _tools(agent) == initial | {"slash_command", "get_resource"}
        assert controller.store.world.capability_mode == "harness_only"
        assert agent.config.subagents is None

        sheet.handle(KeyEvent("down"))
        sheet.handle(KeyEvent("space"))
        discovery = {"discover_search", "discover_connect_mcp", "discover_fetch_skill"}
        assert await _tools(agent) == initial | discovery | {"slash_command", "get_resource"}
        assert settings.discovery.tools_enabled is False

        sheet.handle(KeyEvent("home"))
        sheet.handle(KeyEvent("space"))
        assert controller.store.world.capability_mode == "orchestrate"
        sheet.handle(KeyEvent("down"))
        sheet.handle(KeyEvent("space"))
        assert await _tools(agent) == initial | discovery | {"subagent"}
        assert controller.store.world.capability_mode == "delegate"

        sheet.handle(KeyEvent("down"))
        sheet.handle(KeyEvent("space"))
        assert await _tools(agent) == initial | {"subagent"}
    finally:
        await agent.shutdown()


def test_runtime_locks_conflicts_and_reloads_do_not_change_access() -> None:
    agent = ToolAgent(AgentConfig("dev", subagents=False))
    controller = _controller(agent)
    busy = True
    sheet = controller.build_harness_sheet(LiveCommandIO(), lambda: busy)
    sheet.handle(KeyEvent("down"))
    sheet.handle(KeyEvent("space"))
    assert "inspect only" in sheet.frame().status
    assert agent.config.harness_tools is False

    busy = False
    sheet.handle(KeyEvent("home"))
    assert "disabled by configuration" in _detail(sheet)
    sheet.handle(KeyEvent("space"))
    assert agent.config.subagent_activation_source == "configuration"
    assert agent.config.subagents is False

    def slash_command() -> str:
        return "mine"

    custom = build_default_function_tool(slash_command)
    agent.add_tool(custom)
    sheet.handle(KeyEvent("down"))
    sheet.handle(KeyEvent("space"))
    assert "slash_command" in sheet.frame().status
    assert agent.config.harness_tools is False

    replacement = ToolAgent(AgentConfig("dev"))
    controller.prompt_provider.agents["dev"] = replacement
    sheet.handle(KeyEvent("space"))
    assert "reopen" in sheet.frame().status.lower()
    assert not replacement.config.harness_tools


@pytest.mark.parametrize("restricted", ["tool_only", "subagent_child"])
def test_restricted_agents_have_no_editable_controls(restricted: str) -> None:
    config = AgentConfig("restricted")
    setattr(config, restricted, True)
    agent = ToolAgent(config)
    sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
    for index in range(len(sheet.frame().rows)):
        sheet.handle(KeyEvent("focus_row", row_index=index))
        assert not any(hint.key == "space" for hint in sheet.frame().hints)
        sheet.handle(KeyEvent("space"))
    assert not agent.config.harness_tools
    assert not agent.config.subagents


@pytest.mark.asyncio
async def test_inspects_only_agent_visible_servers_and_skills_without_secrets(
    tmp_path: Path,
) -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    registry.register_card(
        "kb",
        MCPServerSettings(
            description="Project API documentation",
            transport="http",
            url="https://example.com/secret-path?token=secret-query",
            headers={"Authorization": "secret-header"},
            load_on_start=False,
        ),
    )
    registry.register_central(
        "local",
        MCPServerSettings(command="secret-command", args=["secret-arg"], env={"X": "secret-env"}),
    )
    registry.register_runtime("another-agent", MCPServerSettings(command="other"))
    manifest = SkillManifest("test", "A test skill", "secret-body", tmp_path / "SKILL.md")
    agent = McpAgent(
        AgentConfig("dev", skills=[], skill_manifests=[manifest]),
        context=Context(config=settings, server_registry=registry),
    )
    try:
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        sheet.handle(KeyEvent("tab"))
        assert {row.label for row in sheet.frame().rows} == {"kb", "local"}
        for index, row in enumerate(sheet.frame().rows):
            sheet.handle(KeyEvent("focus_row", row_index=index))
            assert "secret" not in repr(sheet.frame())
            if row.label == "kb":
                assert "Project API documentation" in _detail(sheet)
                assert "card" in _detail(sheet)
                assert "State: Not connected" in _detail(sheet)
                assert row.meta == "example.com"
                assert "URL: https://example.com/…" in _detail(sheet)
                assert "Auth: Authorization header" in _detail(sheet)
                sheet.handle(TextEvent("e"))
                assert "https://example.com/…" in sheet.frame().prompt
                assert "Auth: Authorization header" in sheet.frame().prompt
                assert "secret" not in repr(sheet.frame())
                sheet.handle(KeyEvent("escape"))
            sheet.handle(KeyEvent("space"))
        assert not agent.list_attached_mcp_servers()

        sheet.handle(KeyEvent("right"))
        sheet.handle(KeyEvent("end"))
        frame = sheet.frame()
        assert [tab.label for tab in frame.tabs] == ["Capabilities", "MCP Config"]
        assert frame.rows[frame.cursor].label == "Skills"
        assert frame.rows[frame.cursor].trail == "1 local · 0 MCP"
        assert "agent override" in _detail(sheet)
        assert "skills.mcp.enabled" in _detail(sheet)
        assert "A test skill" not in _detail(sheet)
        assert "secret-body" not in _detail(sheet)
        assert any(h.key == "enter" and h.verb == "/skills" for h in frame.hints)
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("cols", [38, 70, 110])
async def test_mcp_detail_fields_do_not_move_with_missing_or_long_descriptions(cols: int) -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    for key, description in (
        ("named", "HF Gist"),
        ("empty", None),
        ("blank", " \t "),
        ("long", "Long description 文 " * 20),
    ):
        registry.register_central(key, MCPServerSettings(description=description, command="unused"))
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    try:
        host = SheetHost(_controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False))
        host.handle_event(KeyEvent("tab"))
        positions = set()
        for index in range(4):
            host.handle_event(KeyEvent("focus_row", row_index=index))
            host.layout(cols, 32, reserved_rows=6)
            if cols == 38:
                host.handle_event(KeyEvent("enter"))
            _, rendered = host.layout(cols, 32, reserved_rows=6)
            lines = [line.plain.strip() for line, _ in rendered]
            positions.add(
                tuple(
                    next(i for i, line in enumerate(lines) if line.endswith(field))
                    for field in ("State: Not connected", "Source: project")
                )
            )
            if index in (1, 2):
                assert any(line.endswith("No description") for line in lines)
            if cols == 38:
                host.handle_event(KeyEvent("escape"))
        assert len(positions) == 1
        assert not agent.aggregator.initialized
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_workbench_edits_only_the_selected_mcp_description_and_preserves_draft() -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    registry.register_central("one", MCPServerSettings(name="docs", command="unused"))
    registry.register_central("two", MCPServerSettings(name="docs", command="unused"))
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    try:
        app = WorkbenchApp(controller=_controller(agent), settings=settings, initial_draft="draft")
        async with app.run_test(size=(72, 32)) as pilot:
            await pilot.press("f5", "tab", "down", "e")
            await pilot.pause()
            parent = app._open_sheet()
            assert parent is not None
            editor = parent.host.frame()
            assert editor.rows[editor.cursor].key == "description"
            assert not any(row.key in ("kind", "target", "binding") for row in editor.rows)
            assert any(row.key == "connection" and "[Keep]" in row.meta for row in editor.rows)
            await pilot.press("h", "f", "space", "s", "e", "t", "enter")
            await pilot.pause()
            frame = parent.host.frame()
            assert frame.rows[frame.cursor].key == "two"
            assert frame.detail is not None and frame.detail.lines[0].plain == "hf set"
            assert agent.mcp_config.get("one").description is None
            edited = agent.mcp_config.get("two")
            assert edited.description == "hf set" and edited.source == "central"
            assert registry.registry["two"].description is None
            await pilot.press("e", "ctrl+u", "escape")
            assert agent.mcp_config.get("two").description == "hf set"
            await pilot.press("e", "ctrl+u", "enter", "escape")
            assert agent.mcp_config.get("two").description is None
            assert app.get_buffer() == "draft"
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_description_edit_rechecks_busy_and_stale_selection_on_save() -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    registry.register_central("docs", MCPServerSettings(description="Original", command="unused"))
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    try:
        busy = False
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: busy)
        sheet.handle(KeyEvent("tab"))
        sheet.handle(TextEvent("e"))
        editor = sheet.frame()
        assert "Original" in editor.rows[editor.cursor].meta
        sheet.handle(TextEvent(" edit"))
        busy = True
        sheet.handle(KeyEvent("enter"))
        assert "turn" in sheet.frame().status
        assert agent.mcp_config.get("docs").description == "Original"
        busy = False
        registry.register_central("docs", MCPServerSettings(description="New", command="unused"))
        sheet.handle(KeyEvent("enter"))
        assert "changed" in sheet.frame().status
        assert agent.mcp_config.get("docs").description == "New"
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_edit_keeps_an_attached_target_locked_and_allows_description_changes() -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    registry.register_central("docs", MCPServerSettings(command="private-command"))
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    try:
        seed_attachment(agent.aggregator, "docs")
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        sheet.handle(KeyEvent("tab"))
        sheet.handle(TextEvent("e"))
        editor = sheet.frame()
        assert editor.rows[editor.cursor].key == "description"
        assert not any(row.key in ("kind", "target") for row in editor.rows)
        assert "private-command" not in repr(editor)
        sheet.handle(PasteEvent("API docs"))
        sheet.handle(KeyEvent("enter"))
        saved = agent.mcp_config.get("docs")
        assert saved.description == "API docs" and saved.state == "attached"
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_workbench_empty_mcp_offers_connection_and_nested_configuration() -> None:
    settings = Settings()
    agent = McpAgent(
        AgentConfig("dev", skills=[]),
        context=Context(config=settings, server_registry=ServerRegistry(settings)),
    )
    try:
        controller = _controller(agent)
        app = WorkbenchApp(controller=controller, settings=settings)
        async with app.run_test(size=(80, 26)) as pilot:
            await pilot.press("f4", "5", "f5")
            harness = app._open_sheet()
            assert harness is not None
            frame = harness.host.frame()
            assert frame.tabs[frame.active_tab].label == "MCP Config"
            await pilot.press("escape", "escape")

            await pilot.press(*"/mcp", "enter")
            parent = app._open_sheet()
            assert parent is not None
            assert [row.label for row in parent.host.frame().rows] == ["Connect now", "MCP Config"]
            await pilot.press("enter")
            prompt = app._open_sheet()
            assert prompt is not None and "Connect MCP server" in prompt.host.frame().title
            await pilot.press("escape")

            await pilot.press(*"/mcp", "enter")
            parent = app._open_sheet()
            await pilot.press("down", "enter")
            child = app._open_sheet()
            assert child is not None and child is not parent
            frame = child.host.frame()
            assert frame.tabs[frame.active_tab].label == "MCP Config"
            assert any(h.key == "esc" and h.verb == "back" for h in frame.hints)
            await pilot.press("a", *"docs", "tab", "tab", *"https://docs.example/mcp", "enter")
            await pilot.press("escape")
            assert parent is not None and app._open_sheet() is parent
            frame = parent.host.frame()
            assert frame.rows[frame.cursor].key == "docs"
            assert frame.rows[frame.cursor].meta == "docs.example"
            assert "OAuth: Enabled by default" in " ".join(line.plain for line in frame.preview)
            await pilot.press("ctrl+x", "5")
            config = app._open_sheet()
            assert config is not None and config is not parent
            frame = config.host.frame()
            assert frame.rows[frame.cursor].key == "docs"
            await pilot.press("escape")
            assert app._open_sheet() is parent
            await pilot.press("enter")
            assert app.get_buffer() == "/connect docs "
            menu = app.query_one("#composer-hint", ChromeStatic)
            options = str(menu.render())
            assert menu.display and "--oauth" in options and "--timeout" in options
            assert "--name" not in options and "--auth" not in options
            await pilot.press(*"--o", "tab")
            assert app.get_buffer() == "/connect docs --oauth "
            assert "--no-oauth" not in str(menu.render())
            assert not agent.aggregator.initialized
            assert not agent.list_attached_mcp_servers()
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_mcp_stages_exact_connect_key_not_display_alias_or_vanished_shortcut() -> None:
    from fast_agent.ui.command_payloads import McpConnectCommand
    from fast_agent.ui.prompt.parser import parse_special_input

    settings = Settings()
    registry = ServerRegistry(settings)
    for key in ("east", "west docs"):
        registry.register_central(key, MCPServerSettings(name="Docs", command="not-launched"))
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    try:
        picker = McpServerSheet({}, config=agent.mcp_config)
        index = next(i for i, row in enumerate(picker.frame().rows) if row.key == "west docs")
        picker.handle(KeyEvent("focus_row", row_index=index))
        step = picker.handle(KeyEvent("enter"))
        assert step and step.result and step.result.startswith("@prefill:/connect ")
        command = step.result.removeprefix("@prefill:")
        parsed = parse_special_input(command)
        assert isinstance(parsed, McpConnectCommand) and parsed.resolve_configured_name
        assert parsed.request and parsed.request.configured_name_candidate == "west docs"
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        sheet.focus_mcp("west docs")
        assert command.rstrip() in _detail(sheet)

        agent.mcp_config.remove(agent.mcp_config.get("west docs"))
        step = picker.handle(KeyEvent("enter"))
        assert step and not step.done and step.result is None
        assert "changed" in picker.frame().status
        assert not agent.aggregator.initialized
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_workbench_connects_the_selected_key_and_preserves_the_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from mcp_types import ListToolsResult, ServerCapabilities

    from fast_agent.mcp.runtime import AgentMcpRuntime

    settings = Settings()
    registry = ServerRegistry(settings)
    for key in ("east", "west docs"):
        registry.register_central(key, MCPServerSettings(name="Docs", command="not-launched"))
    agent = McpAgent(
        AgentConfig("dev", skills=[]),
        connection_persistence=False,
        context=Context(config=settings, server_registry=registry),
    )
    controller = _controller(agent)
    controller.prompt_provider.mcp_runtime = AgentMcpRuntime(lambda _: agent)
    monkeypatch.setattr(
        agent.aggregator, "run_on_server", AsyncMock(return_value=ListToolsResult(tools=[]))
    )
    monkeypatch.setattr(
        agent.aggregator, "get_capabilities", AsyncMock(return_value=ServerCapabilities())
    )
    try:
        app = WorkbenchApp(controller=controller, settings=settings, initial_draft="keep this")
        async with app.run_test(size=(80, 26)) as pilot:
            await pilot.press("f5", "tab", "down")
            widget = app._open_sheet()
            assert widget is not None
            frame = widget.host.frame()
            assert frame.rows[frame.cursor].key == "west docs"
            assert any(h.key == "c" and h.verb == "connect" for h in frame.hints)
            await pilot.press("c")
            await widget.host.wait_for_effects()
            assert app._open_sheet() is widget
            assert agent.aggregator.attached_server_keys == ("west docs",)
            frame = widget.host.frame()
            assert frame.rows[frame.cursor].key == "west docs"
            assert "connected" in frame.status
            assert not any(h.key == "c" for h in frame.hints)
            await pilot.press("escape")
            assert app.get_buffer() == "keep this"
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_connect_rechecks_active_turn_agent_and_changed_definition_before_launch() -> None:
    from unittest.mock import AsyncMock

    settings = Settings()
    registry = ServerRegistry(settings)
    registry.register_central("docs", MCPServerSettings(command="original"))
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    controller = _controller(agent)
    runtime = AsyncMock()
    controller.prompt_provider.mcp_runtime = runtime
    busy = True
    try:
        sheet = controller.build_harness_sheet(LiveCommandIO(settings=settings), lambda: busy)
        sheet.focus_mcp("docs")
        assert not any(h.key == "c" for h in sheet.frame().hints)
        assert sheet.handle(TextEvent("c")).effect is None
        busy = False
        step = sheet.handle(TextEvent("c"))
        assert step.effect is not None
        assert sheet.handle(TextEvent("c")).effect is None
        busy = True
        await step.effect()
        busy = False
        assert "turn" in sheet.frame().status

        step = sheet.handle(TextEvent("c"))
        assert step.effect is not None
        registry.register_central("docs", MCPServerSettings(command="replacement"))
        await step.effect()
        assert "Server changed" in sheet.frame().status

        step = sheet.handle(TextEvent("c"))
        assert step.effect is not None
        controller.current_agent = "another"
        await step.effect()
        assert "Agent changed" in sheet.frame().status
        runtime.attach.assert_not_awaited()
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_cancel_waits_for_cleanup_and_failure_keeps_the_target_private() -> None:
    from unittest.mock import AsyncMock

    settings = Settings()
    assert settings.mcp is not None
    settings.mcp.servers["docs"] = MCPServerSettings(command="private-command")
    agent = McpAgent(
        AgentConfig("dev", skills=[]),
        context=Context(config=settings, server_registry=ServerRegistry(settings)),
    )
    controller = _controller(agent)
    started = asyncio.Event()

    async def wait_for_cancel(*args: object, **kwargs: object) -> None:
        started.set()
        await asyncio.Event().wait()

    runtime = AsyncMock()
    runtime.inventory.return_value = agent.mcp_server_inventory()
    runtime.attach.side_effect = wait_for_cancel
    controller.prompt_provider.mcp_runtime = runtime
    messages = []
    io = LiveCommandIO(settings=settings, emit_callback=messages.append)
    try:
        sheet = controller.build_harness_sheet(io, lambda: False)
        sheet.focus_mcp("docs")
        host = SheetHost(sheet)
        host.handle_event(TextEvent("c"))
        await asyncio.wait_for(started.wait(), timeout=2)
        host.handle_event(KeyEvent("escape"))
        await host.wait_for_effects()
        assert not host.closed and "Cancelled" in host.frame().status
        runtime.detach.assert_awaited_once_with("dev", "docs")
        assert any(h.key == "c" for h in host.frame().hints)

        runtime.attach.side_effect = ConnectionError("private-diagnostic")
        host.handle_event(TextEvent("c"))
        await host.wait_for_effects()
        assert host.frame().status_kind == "warning"
        assert "private-" not in repr(host.frame()) + repr(messages)
        assert agent.mcp_config.get("docs").state == "detached"
        host.handle_event(KeyEvent("escape"))
        assert host.closed
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_compact_mcp_f5_targets_selected_server_and_returns_without_connecting() -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    registry.register_central("local", MCPServerSettings(command="not-launched"))
    registry.register_central("docs", MCPServerSettings(url="https://example.org/v2/mcp"))
    agent = McpAgent(
        AgentConfig("dev", servers=["local"], skills=[]),
        context=Context(config=settings, server_registry=registry),
    )
    try:
        controller = _controller(agent)
        stream = StreamSession(
            controller.store,
            reducer=controller.reducer,
            output_stream=io.StringIO(),
            cols=38,
            rows=19,
        )
        controller.attach_view(stream)
        stream.set_buffer("keep this", caret=3)
        command_io = LiveCommandIO(
            settings=settings,
            run_sheet_callback=stream.run_sheet,
            open_mcp_config=controller.open_mcp_config,
        )
        task = asyncio.create_task(controller.dispatch_slash("/mcp", command_io=command_io))
        await asyncio.sleep(0)
        parent = stream._active_sheet
        assert parent is not None
        frame = parent.frame()
        index = next(i for i, row in enumerate(frame.rows) if row.key == "docs")
        await stream.handle_event(KeyEvent("focus_row", row_index=index))
        await stream.handle_event(KeyEvent("f5"))
        await asyncio.sleep(0)
        child = stream._active_sheet
        assert child is not None and child is not parent
        frame = child.frame()
        assert frame.tabs[frame.active_tab].label == "MCP Config"
        assert frame.rows[frame.cursor].key == "docs"
        await stream.handle_event(KeyEvent("escape"))
        await parent.wait_for_effects()
        assert stream._active_sheet is parent and parent.frame().cursor == index
        await stream.handle_event(KeyEvent("escape"))
        await task
        assert not agent.aggregator.initialized
        assert stream.get_buffer() == "keep this"
        assert stream.get_caret() == 3
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_workbench_can_add_change_and_remove_an_entry_from_empty_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCS_SECRET", "private-value")
    settings = Settings()
    registry = ServerRegistry(settings)
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    try:
        app = WorkbenchApp(controller=_controller(agent), settings=settings, initial_draft="draft")
        async with app.run_test(size=(71, 32)) as pilot:
            await pilot.press("f5", "tab", "a", *"docs", "tab", "right", "tab")
            await pilot.press(
                *"@org/docs", "tab", *"API", "tab", "tab", *"KEY=$DOCS_SECRET", "enter"
            )
            parent = app._open_sheet()
            assert parent is not None
            frame = parent.host.frame()
            assert frame.rows[frame.cursor].key == "docs"
            saved = agent.mcp_config.get("docs")
            assert saved.launcher == "npx" and saved.description == "API"
            assert str(agent.mcp_config.draft(saved).binding) == "KEY=${DOCS_SECRET}"
            assert saved.state == "detached"
            assert frame.status == "Saved for this session."
            assert any(h.key == "e" and h.verb == "edit" for h in frame.hints)
            assert all(h.key != "t" for h in frame.hints)
            await pilot.press("e", "ctrl+u", *"Reference", "tab", "tab")
            editor = parent.host.frame()
            assert editor.rows[editor.cursor].label == "Environment"
            assert "KEY=${DOCS_SECRET}" in editor.rows[editor.cursor].meta
            assert "private-value" not in repr(editor)
            await pilot.press("tab", "right", "tab", *"docs-server", "enter")
            changed = agent.mcp_config.get("docs")
            assert changed.launcher == "uvx" and changed.description == "Reference"
            assert agent.mcp_config.draft(changed).target == "docs-server"
            assert agent.mcp_config.draft(changed).binding is None
            await pilot.press("x", "escape")
            assert agent.mcp_config.get("docs") == changed
            await pilot.press("x", "enter")
            assert not parent.host.frame().rows
            assert not agent.mcp_config.servers()
            assert not registry.registry
            assert not agent.aggregator.initialized
            await pilot.press("escape")
            assert app.get_buffer() == "draft"
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_file_backed_changes_are_guarded_and_reversible_without_exposing_the_target() -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    registry.register_central(
        "docs",
        MCPServerSettings(command="npx", args=["@private/docs", "secret"], env={"X": "secret"}),
    )
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    try:
        busy = True
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: busy)
        sheet.handle(KeyEvent("tab"))
        sheet.handle(TextEvent("e"))
        assert sheet.frame().tabs
        busy = False
        sheet.handle(TextEvent("e"))
        assert "secret" not in repr(sheet.frame()) and "@private" not in repr(sheet.frame())
        sheet.handle(KeyEvent("shift_tab"))
        sheet.handle(KeyEvent("right"))  # Replace, then enter a new package.
        assert any("[Replace]" in row.meta for row in sheet.frame().rows)
        sheet.handle(KeyEvent("tab"))
        sheet.handle(KeyEvent("tab"))
        sheet.handle(PasteEvent("-y @new/docs"))
        busy = True
        sheet.handle(KeyEvent("enter"))
        assert "turn" in sheet.frame().status
        assert agent.mcp_config.get("docs").source == "central"
        busy = False
        sheet.handle(KeyEvent("enter"))
        assert agent.mcp_config.get("docs").source == "session"
        sheet.handle(TextEvent("x"))
        sheet.handle(KeyEvent("enter"))
        assert agent.mcp_config.get("docs").source == "central"
        sheet.handle(TextEvent("x"))
        assert "Hide" in sheet.frame().title
        sheet.handle(KeyEvent("enter"))
        assert not sheet.frame().rows
        assert not agent.aggregator.list_configured_detached_servers()
        assert any(hint.key == "r" for hint in sheet.frame().hints)
        sheet.handle(TextEvent("r"))
        assert agent.aggregator.list_configured_detached_servers() == ["docs"]
        assert registry.registry["docs"].env == {"X": "secret"}
        assert not agent.aggregator.initialized
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_paste_inline_catalog_into_add_form_only_populates_a_draft() -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    try:
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        sheet.handle(KeyEvent("tab"))
        sheet.handle(TextEvent("a"))
        sheet.handle(
            PasteEvent("""{
            "identifier": "urn:air:example.org:wiki",
            "type": "application/mcp-server-card+json",
            "displayName": "My Wiki", "description": "From catalog",
            "data": {"name": "group/wiki", "title": "Internal Wiki", "description": "From card",
              "remotes": [{"type":"streamable-http","url":"https://example.org/exact"}]}
        }""")
        )
        assert not agent.mcp_config.servers()
        assert "https://example.org/exact" in repr(sheet.frame())
        sheet.handle(KeyEvent("enter"))
        entry = agent.mcp_config.get("my-wiki")
        assert entry.description == "From catalog" and entry.state == "detached"
        assert entry.transport == "http"
        assert agent.mcp_config.draft(entry).from_card
        assert not agent.aggregator.initialized
    finally:
        await agent.shutdown()


def test_history_status_tracks_attached_session(tmp_path: Path) -> None:
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path)
    controller = _controller(ToolAgent(AgentConfig("dev")))
    # Same fallback used when Live comes through a harness session.
    controller.harness_session = SimpleNamespace(session_manager=manager, id="in-memory")

    def history_status(expected: str) -> str:
        sheet = controller.build_harness_sheet(LiveCommandIO(), lambda: False)
        index = next(i for i, row in enumerate(sheet.frame().rows) if row.key == "session_history")
        for _ in range(index):
            sheet.handle(KeyEvent("down"))
        frame = sheet.frame()
        assert frame.rows[frame.cursor].trail == expected
        assert frame.rows[frame.cursor].marked is None
        assert not any(h.key == "space" for h in frame.hints)
        sheet.handle(TextEvent(" "))
        assert "Read-only" in sheet.frame().status
        return _detail(sheet)

    assert "--atif2-with-session" in history_status("Not saved")
    session_id, label = "fb12ac5f000000000000000000000000", "jfb12ac"
    session = manager.create_session_with_id(session_id)
    try:
        details = history_status("Journal v9")
        assert f"Session: {label}" in details
        assert "Storage:" in details
    finally:
        manager.release_session(session)
    assert "No saved session is attached" in history_status("Not saved")


@pytest.mark.asyncio
async def test_workbench_f5_sees_real_atif_capture_outside_its_task_context(tmp_path: Path) -> None:
    output = tmp_path / "workbench.atif.jsonl"

    async def inspect_from_frontend(controller: LiveSessionController) -> None:
        assert not enabled()  # The UI cannot read the producer's ContextVar.
        app = WorkbenchApp(controller=controller)
        async with app.run_test(size=(110, 32)) as pilot:
            await pilot.press("f5")
            await pilot.pause()
            sheet = app._open_sheet()
            assert sheet is not None
            rows = sheet.host.frame().rows
            assert next(row for row in rows if row.key == "session_history").trail == "Not saved"
            index = next(i for i, row in enumerate(rows) if row.key == "atif2")
            await pilot.press(*(["down"] * index))
            frame = sheet.host.frame()
            assert frame.rows[frame.cursor].trail == "Recording"
            assert frame.rows[frame.cursor].marked is None
            assert not any(h.key == "space" for h in frame.hints)
            assert frame.detail is not None
            details = " ".join(line.plain for line in frame.detail.lines)
            assert output.name in details
            assert "omitted (error codes kept)" in details

    async with capture_run(output, exclude_tool_errors=True):
        controller = _controller(ToolAgent(AgentConfig("dev")))
        await asyncio.create_task(inspect_from_frontend(controller), context=TaskContext())

    assert output.is_file()
    sheet = controller.build_harness_sheet(LiveCommandIO(), lambda: False)
    index = next(i for i, row in enumerate(sheet.frame().rows) if row.key == "atif2")
    for _ in range(index):
        sheet.handle(KeyEvent("down"))
    assert sheet.frame().rows[index].trail == "Off"
    assert "--atif2 PATH" in _detail(sheet)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["coordinator", "worker", "off"])
async def test_herdr_delegation_guidance_depends_on_actual_role(
    monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    monkeypatch.setattr(McpAgent, "herdr_role", property(lambda _: role))
    settings = Settings()
    agent = McpAgent(
        AgentConfig("dev", skills=[]),
        context=Context(config=settings, server_registry=ServerRegistry(settings)),
    )
    try:
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        assert ("herdr_delegate" in _detail(sheet)) is (role == "coordinator")
        host = SheetHost(sheet)
        host.set_viewport(38, 18)
        assert host.frame().detail is None
        for event in (TextEvent("?"), KeyEvent("enter")):
            host.handle_event(event)
            assert host.frame().detail is not None
            host.handle_event(KeyEvent("escape"))
            assert host.frame().detail is None
        host.handle_event(KeyEvent("ctrl_c"))
        assert host.closed
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("cols", "rows"), [(110, 32), (80, 24), (38, 19), (38, 32)])
async def test_harness_stays_anchored_while_browsing(cols: int, rows: int) -> None:
    settings = Settings()
    registry = ServerRegistry(settings)
    registry.register_central("docs", MCPServerSettings(description="Long description. " * 60))
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    try:
        host = SheetHost(_controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False))

        def render() -> list[str]:
            _, lines = host.layout(cols, rows, reserved_rows=6)
            return [line.plain for line, _ in lines]

        first = render()
        if rows == 32:
            assert len(first) == 26  # Full tall sheet on both wide and narrow terminals.
        top_row = next(i for i, line in enumerate(first) if "Subagents" in line)
        for key in ("down", "down", "end", "home", "tab", "tab", "?", "?"):
            host.handle_event(KeyEvent(key))
            lines = render()
            assert len(lines) == len(first), f"sheet moved after {key}"
            if key == "end":
                # At these sizes the whole capability list fits without scrolling.
                assert "Subagents" in lines[top_row]
                assert any("Skills" in line for line in lines)
        host.handle_event(KeyEvent("escape"))
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("policy", "available"), [(True, 2), ("static_only", 1), (False, 0)])
async def test_harness_and_skills_count_only_usable_mcp_skills(
    tmp_path: Path, policy: bool | Literal["static_only"], available: int
) -> None:
    settings = Settings()
    settings.skills.directories = [str(tmp_path)]
    agent = McpAgent(
        AgentConfig("dev", model="passthrough", skills=[], servers=["docs"]),
        context=Context(config=settings, server_registry=ServerRegistry(settings)),
    )
    try:
        agg = agent.aggregator
        seed_attachment(agg, "docs", MCPServerSettings(name="docs", skills=policy))
        registry = McpSkillRegistry(
            server_name="docs",
            server_version=None,
            skills=[
                McpRegistrySkill("guide", "User guide", "skill://docs/guide", "docs", resources=()),
                McpRegistrySkill("live", "Live docs", "skill://docs/live", "docs"),
            ],
        )
        agg._mcp_skill_registries["docs"] = registry

        sheet = _controller(agent).build_harness_sheet(
            LiveCommandIO(settings=settings), lambda: False
        )
        sheet.handle(KeyEvent("end"))
        assert sheet.frame().rows[-1].trail == f"0 local · {available} MCP"
        assert not agg.initialized

        model = build_skill_capability_model(settings, agent, mcp_registries=[registry])
        assert model.active_count == available
        rows = SkillCapabilitySheet(model).frame().rows
        assert sum(row.badge == "disabled" for row in rows) == 2 - available
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_workbench_skills_row_opens_manager_and_refreshes_on_return(tmp_path: Path) -> None:
    settings = Settings()
    settings.skills.directories = [str(tmp_path)]
    agent = McpAgent(
        AgentConfig("dev", model="passthrough"),
        context=Context(config=settings, server_registry=ServerRegistry(settings)),
    )
    try:
        controller = _controller(agent)
        app = WorkbenchApp(controller=controller, settings=settings, initial_draft="my draft")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("f5", "end")
            await pilot.pause()
            parent = app._open_sheet()
            assert parent is not None
            frame = parent.host.frame()
            assert frame.rows[frame.cursor].label == "Skills"
            assert frame.rows[frame.cursor].trail == "0 local · 0 MCP"
            await pilot.press("enter")
            await pilot.pause()
            picker = app._open_sheet()
            assert picker is not None and isinstance(picker.host.sheet, SkillCapabilitySheet)
            assert picker.host.sheet.active_tab == "installed"
            assert any(h.key == "esc" and h.verb == "back" for h in picker.host.frame().hints)

            (tmp_path / "proofread").mkdir()
            (tmp_path / "proofread" / "SKILL.md").write_text(
                "---\nname: proofread\ndescription: Check spelling\n---\n\n# Proofread\n"
            )
            await pilot.press("ctrl+r")
            await picker.host.wait_for_effects()
            assert any(row.label == "proofread" for row in picker.host.frame().rows)
            await pilot.press("escape")
            await pilot.pause()
            assert app._open_sheet() is parent
            refreshed = parent.host.frame()
            assert refreshed.cursor == frame.cursor
            assert refreshed.rows[refreshed.cursor].trail == "1 local · 0 MCP"
            assert app.get_buffer() == "my draft"

            # A shortcut from the other tab opens the same picker. Staging exits to the draft.
            await pilot.press("tab", "s")
            await pilot.pause()
            picker = app._open_sheet()
            assert picker is not None and isinstance(picker.host.sheet, SkillCapabilitySheet)
            await pilot.press("end", "s")
            await pilot.pause()
            assert app._open_sheet() is None
            assert app.get_buffer() == "Use the proofread skill my draft"
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_compact_stream_skills_shortcut_and_enter_preserve_draft(tmp_path: Path) -> None:
    settings = Settings()
    settings.skills.directories = [str(tmp_path)]
    agent = McpAgent(
        AgentConfig("dev", model="passthrough", skills=[]),
        context=Context(config=settings, server_registry=ServerRegistry(settings)),
    )
    try:
        controller = _controller(agent)
        command_io = LiveCommandIO(settings=settings)
        stream = StreamSession(
            controller.store,
            reducer=controller.reducer,
            output_stream=io.StringIO(),
            cols=38,
            rows=19,
            harness_sheet_builder=partial(controller.build_harness_sheet, command_io),
        )
        controller.attach_view(stream)
        stream.set_buffer("keep this", caret=3)
        await stream.handle_event(KeyEvent("f5"))
        await asyncio.sleep(0)
        parent = stream._active_sheet
        assert parent is not None
        for event in (TextEvent("s"), KeyEvent("enter")):
            if isinstance(event, KeyEvent):
                await stream.handle_event(KeyEvent("end"))
            frame = parent.frame()
            await stream.handle_event(event)
            await asyncio.sleep(0)
            child = stream._active_sheet
            assert child is not None and isinstance(child.sheet, SkillCapabilitySheet)
            await stream.handle_event(KeyEvent("escape"))
            await parent.wait_for_effects()
            assert stream._active_sheet is parent
            assert parent.frame().cursor == frame.cursor
        await stream.handle_event(KeyEvent("escape"))
        await asyncio.sleep(0)
        assert stream._active_sheet is None
        assert stream.get_buffer() == "keep this"
        assert stream.get_caret() == 3
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_workbench_harness_and_agent_switch_preserve_draft_and_tool_scope() -> None:
    dev = ToolAgent(AgentConfig("dev"))
    reviewer = ToolAgent(AgentConfig("reviewer"))
    controller = _controller(dev, reviewer)
    app = WorkbenchApp(
        controller=controller, initial_draft="draft", **controller.build_shortcut_callbacks()
    )
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.press("f5")
        await pilot.pause()
        assert app._open_sheet() is not None
        assert "subagent" not in await _tools(dev)
        await pilot.press("space", "escape")
        await pilot.pause()
        assert "subagent" in await _tools(dev)
        assert app.get_buffer() == "draft"

        await pilot.press("ctrl+g")
        assert controller.current_agent == "reviewer"
        await pilot.press("ctrl+x", "5")
        await pilot.pause()
        assert app._open_sheet() is not None
        await pilot.press("down", "space", "escape")
        await pilot.pause()
        assert "slash_command" in await _tools(reviewer)
        assert "subagent" not in await _tools(reviewer)
        assert "slash_command" not in await _tools(dev)
        assert app.get_buffer() == "draft"


@pytest.mark.asyncio
async def test_stream_f5_and_prefix_use_the_active_agent_without_submitting() -> None:
    dev = ToolAgent(AgentConfig("dev"))
    reviewer = ToolAgent(AgentConfig("reviewer"))
    controller = _controller(dev)
    stream = StreamSession(
        controller.store,
        reducer=controller.reducer,
        output_stream=io.StringIO(),
        harness_sheet_builder=partial(controller.build_harness_sheet, LiveCommandIO()),
        **controller.build_shortcut_callbacks(),
    )
    controller.attach_view(stream)
    stream.set_buffer("draft")
    await stream.handle_event(KeyEvent("f5"))
    await asyncio.sleep(0)
    assert stream._active_sheet is not None
    await stream.handle_event(TextEvent(" "))
    await stream.handle_event(KeyEvent("escape"))
    await asyncio.sleep(0)
    assert stream.get_buffer() == "draft"
    assert "subagent" in await _tools(dev)

    controller.prompt_provider.agents["reviewer"] = reviewer
    controller.set_available_agents(["dev", "reviewer"])
    await stream.handle_event(KeyEvent("ctrl_g"))
    assert controller.current_agent == "reviewer"
    await stream.handle_event(KeyEvent("ctrl_x"))
    await stream.handle_event(TextEvent("5"))
    await asyncio.sleep(0)
    sheet = stream._active_sheet
    assert sheet is not None and "reviewer" in sheet.frame().title
    await stream.handle_event(KeyEvent("ctrl_d"))
    await asyncio.sleep(0)
    assert "subagent" not in await _tools(reviewer)
    assert stream.get_buffer() == "draft"
