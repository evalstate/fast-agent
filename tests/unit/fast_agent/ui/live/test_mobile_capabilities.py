"""Touch focus must not trigger actions in capability sheets."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.types import ResourcesCapability, ServerCapabilities
from rich.cells import cell_len
from textual.app import App, ComposeResult

from fast_agent.a2a.remote_agent import A2ADiagnostics
from fast_agent.commands.handlers.a2a import A2AAgentSummary
from fast_agent.mcp.aggregator_status import ServerStatus
from fast_agent.mcp.common import SEP
from fast_agent.mcp.events_extension import EventDescriptor
from fast_agent.ui.live.a2a_sheet import A2AAgentSheet
from fast_agent.ui.live.picker_sheets import (
    EventsPickerSheet,
    McpServerSheet,
    ToolCapabilitySheet,
    ToolSheetFollowup,
)
from fast_agent.ui.live.sheet_host import KeyEvent, SheetHost, TextEvent, layout_frame
from fast_agent.ui.live.sheets import WorkbenchSheetWidget
from fast_agent.ui.live.skill_sheet import SkillCapabilitySheet
from fast_agent.ui.skill_capabilities import (
    InstalledSkillEntry,
    InstalledSkillGroup,
    SkillCapabilityModel,
)
from fast_agent.ui.tool_capabilities import (
    ToolCapabilityModel,
    ToolEntry,
    ToolGroup,
    ToolStagingResult,
)


def _tap(index: int) -> KeyEvent:
    return KeyEvent("focus_row", row_index=index)


def _tool_sheet() -> ToolCapabilitySheet:
    entries = tuple(
        ToolEntry(
            tier="searchable",
            name=name,
            python_name=name,
            source="weather",
            description="Look up weather information",
            stub=f"async def {name}(): ...",
            stub_tokens=20,
            context_tokens=0,
            seen=False,
            deferred=True,
            discovered=False,
            in_draft=False,
        )
        for name in ("forecast", "alerts", "history")
    )
    group = ToolGroup(key="weather", kind="mcp", entries=entries)
    model = ToolCapabilityModel((group,), surface_tokens=0, searchable_tokens=60, code_tool=None)
    return ToolCapabilitySheet(model, intent="stage", initial_query="weather")


def test_touch_tool_row_focuses_without_folding_or_staging() -> None:
    sheet = _tool_sheet()

    step = sheet.handle(_tap(0))
    assert not step.done and step.effect is None
    frame = sheet.frame()
    assert frame.cursor == 0 and frame.rows[0].folded is False
    assert sheet.focus == "list"

    step = sheet.handle(_tap(2))
    assert not step.done and step.effect is None
    frame = sheet.frame()
    assert frame.cursor == 2 and frame.rows[2].marked is False
    assert sheet.handle(_tap(100)).effect is None
    assert sheet.frame().cursor == 2

    sheet.handle(KeyEvent("space"))
    assert sheet.frame().rows[2].marked is True
    sheet.handle(_tap(3))
    assert sheet.frame().rows[3].marked is False
    applied = sheet.handle(KeyEvent("enter"))
    assert applied.done and isinstance(applied.result, ToolStagingResult)
    assert applied.result.added == ("alerts",)


@pytest.mark.parametrize("size", [(40, 16), (45, 18), (48, 18)])
@pytest.mark.asyncio
async def test_compact_workbench_touch_stages_after_explicit_toggle_and_apply(size) -> None:
    sheet = _tool_sheet()

    class TestApp(App[ToolStagingResult | ToolSheetFollowup]):
        def compose(self) -> ComposeResult:
            self.host = SheetHost(sheet, on_redraw=self._redraw, on_finish=self.exit)
            self.widget = WorkbenchSheetWidget(self.host)
            yield self.widget

        def _redraw(self) -> None:
            self.widget.refresh_sheet()

    app = TestApp()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()

        def target(label: str) -> tuple[int, int]:
            for y, strip in enumerate(app.screen._compositor.render_strips()):
                if label in strip.text:
                    return strip.text.index(label), y
            pytest.fail(f"{label!r} missing from compact Workbench sheet")

        assert app.host.frame().compact_controls
        await pilot.click(offset=target("alerts"))
        focused = app.host.frame()
        assert focused.rows[focused.cursor].label == "alerts"
        assert focused.rows[focused.cursor].marked is False and not app.host.closed

        await pilot.click(offset=target("toggle"))
        staged = app.host.frame()
        assert staged.rows[staged.cursor].marked is True and not app.host.closed

        await pilot.click(offset=target("apply"))

    assert isinstance(app.return_value, ToolStagingResult)
    assert app.return_value.added == ("alerts",)


def _skill_sheet(
    *, remove: AsyncMock, body_preview: str = "Read the source documents first."
) -> SkillCapabilitySheet:
    directory = Path("skills")
    entries = tuple(
        InstalledSkillEntry(
            name=name,
            description="Read or summarize documents",
            body_preview=body_preview,
            manifest_path=directory / name / "SKILL.md",
            skill_dir=directory / name,
            group_key="skills",
            is_managed_dir=True,
        )
        for name in ("reader", "summarizer")
    )
    group = InstalledSkillGroup(key="skills", kind="managed", directory=directory, entries=entries)
    model = SkillCapabilityModel(
        installed_groups=(group,),
        managed_directory=directory,
        managed_directory_display="skills",
        managed_source="test",
        has_agent_override=False,
        remote_env_warning=None,
        active_registry_url="",
        active_registry_display="",
        registries=(),
    )
    return SkillCapabilitySheet(model, remove_skill_fn=remove)


def test_touch_skill_row_only_focuses_and_leaves_confirmation_target_unchanged() -> None:
    remove = AsyncMock()
    sheet = _skill_sheet(remove=remove)

    step = sheet.handle(_tap(2))
    assert not step.done and step.effect is None
    assert sheet.frame().cursor == 2
    assert sheet.view == "split" and sheet.focus == "list"

    sheet.handle(TextEvent("x"))
    step = sheet.handle(_tap(1))
    assert not step.done and step.effect is None
    assert sheet.frame().cursor == 2
    remove.assert_not_called()

    sheet.handle(KeyEvent("escape"))  # cancel removal
    sheet.handle(_tap(1))
    staged = sheet.handle(TextEvent("s"))
    assert staged.done and staged.result is not None
    assert staged.result.buffer_prefill == "Use the reader skill "


def test_touch_event_row_does_not_subscribe() -> None:
    manager = Mock()
    manager.subscriptions.return_value = []
    manager.can_push.return_value = True
    sheet = EventsPickerSheet(
        manager=manager,
        descriptors_by_server={
            "weather": [EventDescriptor(name=name, delivery=["push"]) for name in ("rain", "storm")]
        },
    )
    frame = sheet.frame()
    assert len(frame.rows) == 2

    step = sheet.handle(_tap(1))
    assert step is not None and not step.done and step.effect is None
    assert sheet.frame().cursor == 1
    manager.subscribe.assert_not_called()
    action = sheet.handle(KeyEvent("enter"))
    assert action is not None and action.effect is not None


@pytest.mark.asyncio
async def test_touch_mcp_server_prompt_and_resource_rows_only_focus() -> None:
    prompts = AsyncMock(return_value=[SimpleNamespace(name=n) for n in ("first", "second")])
    resources = AsyncMock(
        return_value=[SimpleNamespace(name=n, uri=f"file:///{n}") for n in ("first", "second")]
    )
    sheet = McpServerSheet(
        {
            "alpha": ServerStatus(server_name="alpha"),
            "beta": ServerStatus(
                server_name="beta",
                prompts_count=2,
                server_capabilities=ServerCapabilities(resources=ResourcesCapability()),
            ),
        },
        list_prompts=prompts,
        list_resources=resources,
    )

    step = sheet.handle(_tap(1))
    assert step is not None and not step.done and step.effect is None
    assert sheet.frame(cols=45).cursor == 1 and sheet.frame(cols=45).title == "mcp servers"
    prompts.assert_not_called()
    resources.assert_not_called()

    sheet.handle(KeyEvent("enter"))
    sheet.handle(KeyEvent("tab"))  # activity
    step = sheet.handle(KeyEvent("tab"))  # prompts
    assert step is not None and step.effect is not None
    await step.effect()
    step = sheet.handle(_tap(1))
    assert step is not None and not step.done and step.effect is None
    assert sheet.frame(cols=45).cursor == 1
    loaded = sheet.handle(KeyEvent("enter"))
    assert loaded is not None and loaded.done and loaded.result == f"/prompt beta{SEP}second"

    step = sheet.handle(KeyEvent("tab"))  # resources
    assert step is not None and step.effect is not None
    await step.effect()
    step = sheet.handle(_tap(1))
    assert step is not None and not step.done and step.effect is None
    assert sheet.frame(cols=45).cursor == 1
    attached = sheet.handle(KeyEvent("enter"))
    assert (
        attached is not None
        and attached.done
        and attached.result == "@prefill:^beta:file:///second "
    )


def _a2a_summary(name: str) -> A2AAgentSummary:
    url = f"https://agents.example.com/{name}"
    return A2AAgentSummary(
        name=name,
        card_resolved=False,
        ready=False,
        remote_title=None,
        version=None,
        description=None,
        active_transport="JSONRPC",
        requested_transport=None,
        selected_transport_class=None,
        url=url,
        context_id=None,
        last_task_id=None,
        last_task_state=None,
        last_event_kind=None,
        done_count=0,
        pending_count=0,
        pending_task_ids=(),
        interfaces=(),
        skills_summary=(),
        raw_diagnostics=A2ADiagnostics(url, None, None, None, None, None, None, None),
    )


def test_touch_a2a_browse_and_form_rows_only_focus() -> None:
    connect = AsyncMock()
    sheet = A2AAgentSheet([_a2a_summary("one"), _a2a_summary("two")], connect_fn=connect)

    step = sheet.handle(_tap(1))
    assert not step.done and step.effect is None
    assert sheet.frame(cols=45).cursor == 1
    switched = sheet.handle(KeyEvent("enter"))
    assert switched.done and switched.result is not None
    assert switched.result.agent_name == "two"

    sheet.handle(TextEvent("n"))
    step = sheet.handle(_tap(2))
    assert not step.done and step.effect is None
    frame = sheet.frame(cols=45)
    assert frame.rows[frame.cursor].label == "transport"
    assert "auto" in frame.rows[frame.cursor].meta
    connect.assert_not_called()

    sheet.handle(KeyEvent("escape"))
    assert sheet.frame(cols=45).cursor == 1


@pytest.mark.parametrize("kind", ["skill", "a2a", "mcp"])
@pytest.mark.asyncio
async def test_compact_full_pane_can_scroll_to_end_of_long_line(kind) -> None:
    long_path = "https://service.example.com/" + "folder/" * 50 + "end-marker"
    if kind == "skill":
        host = SheetHost(_skill_sheet(remove=AsyncMock(), body_preview=long_path))
        open_key = "enter"
    elif kind == "a2a":
        host = SheetHost(A2AAgentSheet([replace(_a2a_summary("remote"), url=long_path)]))
        open_key = "space"
    else:
        host = SheetHost(
            McpServerSheet(
                {"remote": ServerStatus(server_name="remote", transport="http", endpoint=long_path)}
            )
        )
        open_key = "enter"

    cols, rows = 45, 18
    host.set_viewport(cols, rows)
    host.handle_event(KeyEvent(open_key))
    frame = host.frame()
    assert frame.detail is not None and any(
        "end-marker" in line.plain for line in frame.detail.lines
    )
    assert any(hint.key == "↓" for hint in frame.hints)
    assert all(cell_len(line.plain) <= cols - 3 for line in frame.detail.lines)

    def marker_is_visible() -> bool:
        return any(
            "end-marker" in line.plain for line, _ in layout_frame(host.frame(), cols, rows - 6)
        )

    assert not marker_is_visible()
    for _ in range(len(frame.detail.lines)):
        if marker_is_visible():
            break
        host.handle_event(KeyEvent("down"))
    assert marker_is_visible()
