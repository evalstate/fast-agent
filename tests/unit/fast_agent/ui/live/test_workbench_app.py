"""Contract and Textual Pilot tests for WorkbenchApp, sheets, widgets, and LiveCommandIO."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import pytest
from mcp.types import CallToolResult
from textual import events
from textual.containers import VerticalScroll
from textual.widgets import TextArea

from fast_agent.commands.results import CommandMessage
from fast_agent.human_input.elicitation_handler import format_elicitation_result
from fast_agent.human_input.elicitation_validation import parse_elicitation_field_specs
from fast_agent.ui.live import sheets, widgets, workbench_app
from fast_agent.ui.live.command_io import (
    LiveCommandIO,
    dispatch_live_slash_command,
)
from fast_agent.ui.live.model import (
    AssistantProseItem,
    ElicitationFieldSpec,
    ElicitationResponsePayload,
    ElicitationSheetRequest,
    MCPServerHealth,
    ReasoningItem,
    RequestInferenceMetrics,
    SessionActivityStore,
    ToolRowItem,
    TurnRecord,
    UserPromptItem,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.sheet_host import ElicitationInteractiveSheet
from fast_agent.ui.live.widgets import (
    AssistantProseWidget,
    ChromeStatic,
    InspectorPanel,
    PayloadStatic,
    ReasoningWidget,
    SandboxCellWidget,
    ToolRowWidget,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp

_HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")


def test_zero_rgb_hex_colors_in_css_and_zero_chrome_selection_flags() -> None:
    """Enforce ANSI-16-only CSS (zero #rrggbb) and strict ALLOW_SELECT separation."""
    css_sources = [
        WorkbenchApp.DEFAULT_CSS,
        workbench_app.EarlierTurnsBanner.DEFAULT_CSS,
        widgets.ChromeStatic.DEFAULT_CSS,
        widgets.PayloadStatic.DEFAULT_CSS,
        widgets.SandboxCellWidget.DEFAULT_CSS,
        widgets.ToolRowWidget.DEFAULT_CSS,
        widgets.ReasoningWidget.DEFAULT_CSS,
        widgets.AssistantProseWidget.DEFAULT_CSS,
        widgets.PeerCardWidget.DEFAULT_CSS,
        widgets.InspectorPanel.DEFAULT_CSS,
        widgets.QueuedInputBar.DEFAULT_CSS,
        widgets.LiveComposer.DEFAULT_CSS,
        sheets.WorkbenchSheetWidget.DEFAULT_CSS,
    ]
    for css in css_sources:
        assert not _HEX_COLOR_RE.search(css), f"Found forbidden RGB hex color in CSS: {css}"

    assert WorkbenchApp.ansi_color is True
    assert ChromeStatic.ALLOW_SELECT is False
    assert workbench_app.EarlierTurnsBanner.ALLOW_SELECT is False
    assert PayloadStatic.ALLOW_SELECT is True


def test_parse_elicitation_schema_and_format_result() -> None:
    """Verify MCP Elicitation JSON Schema normalization and sentinel formatting."""
    default_fields = parse_elicitation_field_specs(None, default_prompt="Enter API key")
    assert len(default_fields) == 1
    assert default_fields[0].name == "response"
    assert default_fields[0].required is True
    assert default_fields[0].description == "Enter API key"

    schema = {
        "type": "object",
        "required": ["name", "visibility"],
        "properties": {
            "name": {"type": "string", "title": "Dataset Name", "description": "slug"},
            "visibility": {
                "type": "string",
                "enum": ["public", "private"],
                "default": "private",
            },
            "retries": {"type": "integer", "minimum": 1, "maximum": 5, "default": 2},
            "confirm": {"type": "boolean", "default": True},
            "tags": {
                "type": "array",
                "items": {"type": "string", "enum": ["a", "b"]},
            },
        },
    }
    fields = parse_elicitation_field_specs(schema)
    by_name = {f.name: f for f in fields}
    assert by_name["name"].kind == "string"
    assert by_name["name"].required is True
    assert by_name["visibility"].kind == "enum"
    assert by_name["visibility"].options == [("public", "public"), ("private", "private")]
    assert by_name["retries"].kind == "integer"
    assert by_name["retries"].minimum == 1.0
    assert by_name["retries"].maximum == 5.0
    assert by_name["confirm"].kind == "boolean"
    assert by_name["tags"].kind == "multi_enum"

    assert format_elicitation_result(
        ElicitationResponsePayload(action="accept", data={"name": "demo"}),
        has_schema=True,
    ) == json.dumps({"name": "demo"})
    assert (
        format_elicitation_result(
            ElicitationResponsePayload(action="accept", data={"response": "hello"}),
            has_schema=False,
        )
        == "hello"
    )
    assert (
        format_elicitation_result(ElicitationResponsePayload(action="decline"), has_schema=True)
        == "__DECLINED__"
    )
    assert (
        format_elicitation_result(
            ElicitationResponsePayload(action="disable_server"), has_schema=True
        )
        == "__DISABLE_SERVER__"
    )
    assert (
        format_elicitation_result(ElicitationResponsePayload(action="cancel"), has_schema=True)
        == "__CANCELLED__"
    )


@pytest.mark.asyncio
async def test_dispatch_live_slash_commands_builtins() -> None:
    store = SessionActivityStore()
    io = LiveCommandIO(live_mode="scrollback", store=store)

    res_help = await dispatch_live_slash_command(
        "/help",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev", "reviewer"],
        io=io,
        store=store,
    )
    assert res_help.handled is True
    assert res_help.should_exit is False
    help_text = "\n".join(
        item.markdown_text
        for turn in store.turns
        if turn.turn_id.startswith("cmdturn-")
        for item in turn.items
        if isinstance(item, AssistantProseItem)
    )
    assert "MCP:" in help_text
    assert "Live stream commands" in help_text
    assert "/view clean|compact|standard|detailed" in help_text
    assert "/minimal" not in help_text

    res_none = await dispatch_live_slash_command(
        "/none",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
    )
    assert res_none.handled is True
    assert res_none.disclosure == "none"

    res_switch = await dispatch_live_slash_command(
        "@reviewer",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev", "reviewer"],
        io=io,
        store=store,
    )
    assert res_switch.handled is True
    assert res_switch.switch_agent == "reviewer"

    res_exit = await dispatch_live_slash_command(
        "/exit",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
    )
    assert res_exit.handled is True
    assert res_exit.should_exit is True

    fresh_store = SessionActivityStore()
    fresh_io = LiveCommandIO(store=fresh_store)
    await fresh_io.emit(CommandMessage(text="hello notice", channel="info"))
    assert len(fresh_store.pre_turn_notices) == 1


@pytest.mark.asyncio
async def test_workbench_layout_reflow_narrow_and_wide() -> None:
    """Pilot test #1: layout & reflow at (68, 24) Herdr narrow split and (140, 40) wide workbench."""
    store = SessionActivityStore()
    store.world.model = "claude-sonnet-4-5"
    store.world.context_used_pct = 42.0
    store.world.mcp_servers["docs"] = MCPServerHealth(
        server_name="docs", state="connected", tool_count=4
    )

    app_narrow = WorkbenchApp(store=store, default_agent="dev")
    async with app_narrow.run_test(size=(68, 24)) as pilot:
        await pilot.pause()
        assert app_narrow.ansi_color is True
        inspector = app_narrow.query_one("#inspector-panel", InspectorPanel)
        assert inspector.has_class("inspector-drawer")
        assert not inspector.has_class("inspector-side")

    app_wide = WorkbenchApp(store=store, default_agent="dev")
    async with app_wide.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        assert app_wide.ansi_color is True
        inspector = app_wide.query_one("#inspector-panel", InspectorPanel)
        assert inspector.has_class("inspector-side")
        assert not inspector.has_class("inspector-drawer")


@pytest.mark.asyncio
async def test_workbench_ptc_stream_expand_and_pure_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pilot test #2: submit prompt, stream PTC SandboxCellItem + child calls + prose + receipt, toggle expand, Ctrl+Y pure copy."""
    copied: list[str] = []

    def _fake_copy(text: str, **_kwargs: Any) -> bool:
        copied.append(text)
        return True

    monkeypatch.setattr(workbench_app, "copy_text_pure", _fake_copy)

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sample_script = "r = await shell(command='echo hi')\nprint(r['stdout'])"

    async def fake_send(_text: str, _agent: str) -> None:
        reducer.start_sandbox_cell(tool_use_id="tu-1", code=sample_script, agent_name="dev")
        reducer.start_sandbox_child_call(
            call_id="c-1",
            tool_name="shell",
            args={"command": "echo hi"},
        )
        reducer.finish_sandbox_child_call(
            call_id="c-1",
            result_text="exit 0",
        )
        reducer.finish_sandbox_cell(
            tool_use_id="tu-1",
            result_text="Script completed in 0.1s (1 call)\nOutput:\nhi\n",
            is_error=False,
        )
        reducer.append_prose("All done.", agent_name="dev")
        reducer.finalize_prose(agent_name="dev")

    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="dev",
    )

    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#live-composer", widgets.LiveComposer)
        composer.set_text("run sandbox check")
        await pilot.press("enter")
        await pilot.pause(0.1)

        sbx_widget = app.query_one(SandboxCellWidget)
        assert sbx_widget.item.cell_number == 1
        assert sbx_widget.item.expanded is False

        sbx_widget.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert sbx_widget.item.expanded is True

        await pilot.press("c")
        await pilot.pause()
        assert copied, "Expected 'c' on focused SandboxCellWidget to copy script"
        assert copied[-1] == sample_script
        assert "▎" not in copied[-1]
        assert "▸" not in copied[-1]
        assert "sandbox 1" not in copied[-1]

        await pilot.press("ctrl+x", "y")
        await pilot.pause()
        assert copied[-1] == "All done."


@pytest.mark.asyncio
async def test_workbench_f4_inspector_and_tabs() -> None:
    """Pilot test #3: F4 toggles Inference & MCP Inspector and 1/2/3 switches tabs."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    turn = reducer.begin_turn("check metrics", agent_name="dev")
    turn.hops.append(
        RequestInferenceMetrics(
            hop_index=1,
            turn_id=turn.turn_id,
            agent_name="dev",
            provider="anthropic",
            model="claude-sonnet-4-5",
            stop_reason="end_turn",
            ttft_s=0.42,
            output_tokens=256,
            output_tok_per_s=62.0,
        )
    )
    reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(120, 32)) as pilot:
        inspector = app.query_one("#inspector-panel", InspectorPanel)
        assert inspector.display is False

        await pilot.press("f4")
        await pilot.pause()
        assert inspector.display is True
        assert inspector.active_tab == 1

        await pilot.press("2")
        await pilot.pause()
        assert inspector.active_tab == 2

        await pilot.press("3")
        await pilot.pause()
        assert inspector.active_tab == 3

        await pilot.press("1")
        await pilot.pause()
        assert inspector.active_tab == 1

        await pilot.press("f4")
        await pilot.pause()
        assert inspector.display is False


@pytest.mark.asyncio
async def test_workbench_elicitation_sheet_accept_and_cancel() -> None:
    """Pilot test #4: ElicitationSheet resolves accept on submit and cancel on Escape."""
    store = SessionActivityStore()
    app = WorkbenchApp(store=store, default_agent="dev")

    async with app.run_test(size=(90, 28)) as pilot:
        req_accept = ElicitationSheetRequest(
            request_id="req-1",
            server_name="hf",
            agent_name="dev",
            message="Name your dataset",
            fields=[
                ElicitationFieldSpec(
                    name="dataset",
                    title="Dataset",
                    kind="string",
                    required=True,
                    default="imdb-live",
                )
            ],
        )
        task_accept = asyncio.create_task(app.request_elicitation(req_accept))
        await pilot.pause(0.05)
        assert store.active_elicitation is req_accept
        await pilot.press("enter")
        result_accept = await asyncio.wait_for(task_accept, timeout=2.0)
        assert result_accept.action == "accept"
        assert result_accept.data == {"dataset": "imdb-live"}
        assert store.active_elicitation is None

        req_cancel = ElicitationSheetRequest(
            request_id="req-2",
            server_name="github",
            agent_name="dev",
            message="Confirm sign-in",
            fields=[
                ElicitationFieldSpec(
                    name="token",
                    title="Token",
                    kind="string",
                    required=True,
                )
            ],
        )
        task_cancel = asyncio.create_task(app.request_elicitation(req_cancel))
        await pilot.pause(0.05)
        await pilot.press("escape")
        result_cancel = await asyncio.wait_for(task_cancel, timeout=2.0)
        assert result_cancel.action == "cancel"
        assert store.active_elicitation is None


@pytest.mark.asyncio
async def test_workbench_hc_paste_queues_mid_turn_and_drains() -> None:
    """Pilot test #5: pasting `<hc from="worker-1">done</hc>` while busy queues and drains after turn."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    received: list[str] = []
    first_turn_started = asyncio.Event()
    release_first_turn = asyncio.Event()
    second_turn_done = asyncio.Event()

    async def fake_send(text: str, _agent: str) -> None:
        received.append(text)
        if len(received) == 1:
            first_turn_started.set()
            await release_first_turn.wait()
        else:
            second_turn_done.set()

    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="dev",
    )

    async with app.run_test(size=(90, 28)) as pilot:
        composer = app.query_one("#live-composer", widgets.LiveComposer)
        composer.set_text("start long job")
        await pilot.press("enter")
        await asyncio.wait_for(first_turn_started.wait(), timeout=2.0)

        ta = app.query_one("#composer-input", TextArea)
        ta.post_message(events.Paste('<hc from="worker-1">done</hc>'))
        await pilot.pause(0.05)

        assert len(store.queued_inputs) == 1
        assert store.queued_inputs[0].source == "hc_peer"
        assert store.queued_inputs[0].sender == "worker-1"

        release_first_turn.set()
        await asyncio.wait_for(second_turn_done.wait(), timeout=2.0)
        await pilot.pause(0.05)

        assert received == ["start long job", '<hc from="worker-1">done</hc>']
        assert len(store.queued_inputs) == 0


@pytest.mark.asyncio
async def test_composer_real_typing_enter_submits_and_layout_geometry() -> None:
    """P0-A/B/C/D: real keystrokes submit via _ComposerTextArea, compact prose, 2-row header, 1-row composer."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    received: list[str] = []
    done = asyncio.Event()

    async def fake_send(text: str, _agent: str) -> None:
        received.append(text)
        reducer.append_prose("Here is **bold** and `code`:\nLine two.\nLine three.")
        reducer.finalize_prose()
        done.set()

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()

        # Single-bar layout: zero permanent #header-bar ceiling; transcript starts at row 0!
        assert len(app.query("#header-bar")) == 0
        assert app.query_one("#main-body").region.y == 0

        ta = app.query_one("#composer-input", TextArea)
        assert ta.has_focus
        assert ta.region.height == 1
        assert ta.styles.scrollbar_size_vertical == 1

        # Multiline composer grows dynamically past the old 6-line cap without clamping!
        from fast_agent.ui.live.widgets import LiveComposer

        comp = app.query_one("#live-composer", LiveComposer)
        comp.set_text("\n".join(f"line {i}" for i in range(12)))
        await pilot.pause()
        assert ta.region.height >= 12
        comp.clear_text()
        await pilot.pause()
        assert ta.region.height == 1

        await pilot.press("h", "e", "l", "l", "o", "enter")
        await asyncio.wait_for(done.wait(), timeout=2.0)
        await pilot.pause(0.05)

        assert received == ["hello"]
        assert ta.text == ""

        prose = app.query_one(widgets.AssistantProseWidget)
        assert prose.region.height < 10
        rendered_payloads = [str(w.render()) for w in prose.query(PayloadStatic)]
        joined = "\n".join(rendered_payloads)
        assert "**" not in joined
        assert "bold" in joined


@pytest.mark.asyncio
async def test_composer_multiline_stays_enabled_between_turns() -> None:
    received: list[str] = []

    async def fake_send(text: str, _agent: str) -> None:
        received.append(text)

    app = WorkbenchApp(send_func=fake_send, default_agent="dev")
    async with app.run_test(size=(80, 28)) as pilot:
        editor = app.query_one("#composer-input", TextArea)
        rule = app.query_one("#composer-rule", ChromeStatic)

        await pilot.press("ctrl+t")
        assert "Ctrl+J submits" in str(app.query_one("#keybar", ChromeStatic).render())
        await pilot.press("a", "enter", "b", "alt+enter")
        await pilot.pause()
        assert received == []
        assert editor.text == "a\nb\n"
        await pilot.press("ctrl+j")
        await pilot.pause()
        assert received == ["a\nb"]
        assert not app.is_turn_active
        assert editor.text == ""

        await pilot.press("c", "enter", "d")
        assert received == ["a\nb"]
        assert editor.text == "c\nd"
        await pilot.press("ctrl+j")
        await pilot.pause()
        assert received == ["a\nb", "c\nd"]
        assert not app.is_turn_active
        assert editor.text == ""

        assert rule.display
        assert "ctrl+j send" in str(rule.render())

        await pilot.press("ctrl+t", "e", "ctrl+j", "f")
        assert editor.text == "e\nf"
        assert received == ["a\nb", "c\nd"]
        await pilot.press("ctrl+m")
        assert editor.text == "e\nf\n"
        await pilot.press("enter")
        await pilot.pause()
        assert received == ["a\nb", "c\nd", "e\nf"]
        assert not rule.display


@pytest.mark.asyncio
async def test_idle_focused_composer_does_not_repaint_its_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SessionActivityStore()

    async def fake_send(_text: str, _agent: str) -> None:
        pass

    app = WorkbenchApp(
        send_func=fake_send, reducer=ActivityReducer(store), store=store, default_agent="dev"
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        editor = app.query_one("#composer-input", TextArea)
        assert editor.has_focus
        refreshes = 0
        refresh_lines = editor.refresh_lines

        def track_refresh(y_start: int, line_count: int = 1) -> None:
            nonlocal refreshes
            refreshes += 1
            refresh_lines(y_start, line_count)

        monkeypatch.setattr(editor, "refresh_lines", track_refresh)
        # Cross Textual's normal 500 ms cursor blink interval.
        await pilot.pause(0.7)
        assert refreshes == 0


@pytest.mark.asyncio
async def test_multiline_script_report_submits_separately_from_draft() -> None:
    store = SessionActivityStore()
    received: list[str] = []

    async def fake_send(text: str, _agent: str) -> None:
        received.append(text)

    app = WorkbenchApp(
        send_func=fake_send,
        reducer=ActivityReducer(store),
        store=store,
        default_agent="dev",
        initial_multiline=True,
    )
    async with app.run_test(size=(90, 30)) as pilot:
        composer = app.query_one("#composer-input", TextArea)
        composer.post_message(events.Paste("draft"))
        await pilot.press("enter")
        assert composer.text == "draft\n"
        assert received == []

        report = '<hc from="t4w">Ready</hc>'
        composer.post_message(events.Paste(report))
        await pilot.pause()
        await pilot.press("enter")
        assert received == [report]
        assert composer.text == "draft\n"


@pytest.mark.asyncio
async def test_hc_paste_and_enter_in_one_read_preserve_draft_and_next_submit() -> None:
    store = SessionActivityStore()
    received: list[str] = []

    async def fake_send(text: str, _agent: str) -> None:
        received.append(text)

    app = WorkbenchApp(
        send_func=fake_send, reducer=ActivityReducer(store), store=store, default_agent="dev"
    )
    async with app.run_test(size=(90, 30)) as pilot:
        editor = app.query_one("#composer-input", TextArea)
        editor.insert("probe")
        report = '<hc from="worker">late report</hc>'
        # A busy event loop may receive both before the composer can bubble a message.
        editor.post_message(events.Paste(report))
        editor.post_message(events.Key("enter", "\r"))
        await pilot.pause()
        assert received == [report]
        assert editor.text == "probe"

        await pilot.press("enter")
        assert received == [report, "probe"]
        assert editor.text == ""


@pytest.mark.asyncio
async def test_hc_paste_trailing_enter_preserves_draft_and_does_not_submit_elicitation() -> None:
    """P0-E: `<hc>` paste + trailing Enter preserves human draft and never submits open ElicitationSheet."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    received: list[str] = []
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def fake_send(text: str, _agent: str) -> None:
        received.append(text)
        if len(received) == 1:
            first_started.set()
            await release_first.wait()

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()
        # Start a busy turn so subsequent hc pastes queue
        await pilot.press("g", "o", "enter")
        await asyncio.wait_for(first_started.wait(), timeout=2.0)

        # User types a draft in composer
        ta = app.query_one("#composer-input", TextArea)
        await pilot.press("d", "r", "a", "f", "t")
        await pilot.pause()
        assert ta.text == "draft"

        # Peer `<hc>` arrives via Paste followed by herdr-core's trailing Enter
        ta.post_message(events.Paste('<hc from="peer-1">status update</hc>'))
        await pilot.pause(0.05)
        await pilot.press("enter")
        await pilot.pause(0.05)

        assert ta.text == "draft"
        assert len(store.queued_inputs) == 1
        assert store.queued_inputs[0].sender == "peer-1"
        assert received == ["go"]

        # Now open an ElicitationSheet with a defaulted required field
        req = ElicitationSheetRequest(
            request_id="req-hc",
            server_name="hf",
            agent_name="dev",
            message="Confirm deploy",
            fields=[
                ElicitationFieldSpec(
                    name="env",
                    title="Env",
                    kind="string",
                    required=True,
                    default="prod",
                )
            ],
        )
        elicit_task = asyncio.create_task(app.request_elicitation(req))
        await pilot.pause(0.05)
        sheet_widget = app.query_one(sheets.WorkbenchSheetWidget)

        # Peer `<hc>` paste arrives while WorkbenchSheetWidget is focused, followed by trailing Enter
        sheet_widget.post_message(events.Paste('<hc from="peer-2">another msg</hc>'))
        await pilot.pause(0.05)
        await pilot.press("enter")
        await pilot.pause(0.05)

        # Sheet must STILL be open and unresolved, and input value untouched!
        assert not elicit_task.done()
        assert store.active_elicitation is req
        assert isinstance(sheet_widget.host.sheet, ElicitationInteractiveSheet)
        assert sheet_widget.host.sheet._values["env"] == "prod"
        assert len(store.queued_inputs) == 2

        # Clean up
        await pilot.press("escape")
        res = await asyncio.wait_for(elicit_task, timeout=2.0)
        assert res.action == "cancel"
        release_first.set()
        await pilot.pause(0.05)


@pytest.mark.asyncio
async def test_shift_f3_terminal_sequences_in_fullscreen() -> None:
    from textual._xterm_parser import XTermParser

    app = WorkbenchApp()
    parser = XTermParser(False)
    async with app.run_test() as pilot:
        for sequence, expected in (
            ("\x1b[2;2R", "none"),
            ("\x1b[1;2R", "detail"),
            ("\x1b[13;2~", "calm"),
        ):
            for event in parser.feed(sequence):
                app.post_message(event)
            await pilot.pause()
            assert app.disclosure == expected


@pytest.mark.asyncio
async def test_keybindings_f3_f4_esc_cancel_and_sandbox_c_o_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F3 and Shift+F3 cycle views, F4 toggles inspector, Esc cancels running turn, c/o copy pure script/stdout."""
    copied: list[str] = []

    def fake_copy(text: str, **_kw: Any) -> bool:
        copied.append(text)
        return True

    monkeypatch.setattr(workbench_app, "copy_text_pure", fake_copy)

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    started = asyncio.Event()
    cancelled_seen = asyncio.Event()

    sample_script = "x = 1\nprint('pure stdout line')\n"

    async def fake_send(text: str, _agent: str) -> None:
        if text == "block":
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled_seen.set()
                raise
        else:
            reducer.start_sandbox_cell("sbx-1", code=sample_script)
            reducer.finish_sandbox_cell(
                "sbx-1",
                result_text="Script completed in 0.12s (0 calls)\nOutput:\npure stdout line\nResult:\n'ret-val'",
            )

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        # Start in Clean; Ctrl+L redraws without changing the mode.
        assert app.disclosure == "none"
        await pilot.press("f3")
        assert app.disclosure == "minimal"
        await pilot.press("f3")
        await pilot.pause()
        assert app.disclosure == "calm"
        await pilot.press("ctrl+l")
        await pilot.pause()
        assert app.disclosure == "calm"
        await pilot.press("f3")
        await pilot.pause()
        assert app.disclosure == "detail"
        await pilot.press("f3")
        await pilot.pause()
        assert app.disclosure == "none"
        await pilot.press("f3")
        await pilot.pause()
        assert app.disclosure == "minimal"
        await pilot.press("f3")
        await pilot.pause()
        assert app.disclosure == "calm"

        for expected in ("minimal", "none", "detail", "calm"):
            await pilot.press("shift+f3")
            assert app.disclosure == expected

        # F4 toggles inspector
        inspector = app.query_one("#inspector-panel", InspectorPanel)
        await pilot.press("f4")
        await pilot.pause()
        assert inspector.display is True
        await pilot.press("f4")
        await pilot.pause()
        assert inspector.display is False

        # Run sandbox cell and verify calm keeps script visible + c copies script + o copies stdout
        composer = app.query_one("#live-composer", widgets.LiveComposer)
        composer.set_text("run")
        await pilot.press("enter")
        await pilot.pause(0.1)

        sbx = app.query_one(SandboxCellWidget)
        assert sbx.query_one("#sbx-code", PayloadStatic).display is True
        sbx.focus()
        await pilot.press("c")
        await pilot.pause()
        assert copied[-1] == sample_script.strip()

        await pilot.press("o")
        await pilot.pause()
        assert copied[-1] == "pure stdout line"
        assert "ret-val" not in copied[-1]

        # Start blocking turn and cancel with Esc
        composer.focus_input()
        composer.set_text("block")
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), timeout=2.0)

        await pilot.press("escape")
        await asyncio.wait_for(cancelled_seen.wait(), timeout=2.0)
        await pilot.pause(0.05)
        assert store.turns[-1].receipt is not None
        assert store.turns[-1].receipt.cancelled is True


@pytest.mark.asyncio
async def test_copy_honesty_fallback_and_command_io_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When copy_text_pure returns False, save to temp file & toast path; LiveCommandIO fails closed."""
    monkeypatch.setattr(workbench_app, "copy_text_pure", lambda _text, **_kw: False)

    store = SessionActivityStore()
    emitted = []
    io = LiveCommandIO(live_mode="scrollback", emit_callback=emitted.append, store=store)
    assert await io.prompt_text("Name", default="fallback") is None
    assert await io.prompt_selection("Pick", options=["a", "b"], default="a") is None

    res_stream = await dispatch_live_slash_command(
        "/help",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
    )
    assert res_stream.handled is True
    assert any("Ctrl+O" in m.plain_text() for m in emitted)

    reducer = ActivityReducer(store)
    reducer.begin_turn("hi", agent_name="dev")
    reducer.append_prose("some content")
    reducer.finalize_prose()
    reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+x", "y")
        await pilot.pause()
        assert "saved" in app._toast_text
        assert "copied" not in app._toast_text


@pytest.mark.asyncio
async def test_shift_tab_and_scroll_focus_never_hang_composer_typing() -> None:
    """Regression: focusing #transcript-scroll + Shift+Tab + typing auto-focuses composer; header resize never truncates ctx."""
    from textual.containers import VerticalScroll

    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "gpt-6.2-sol"
    store.world.reasoning_effort = "high"
    store.world.context_used_pct = 1.0
    reducer = ActivityReducer(store)

    submitted: list[str] = []
    tiers: list[str] = []
    done = asyncio.Event()

    async def _send(text: str, _agent: str) -> None:
        submitted.append(text)
        done.set()

    def _cycle_tier() -> str:
        tiers.append("fast")
        store.world.service_tier = "fast"
        store.world.service_tier_supported = True
        return "service tier: fast"

    app = WorkbenchApp(
        send_func=_send,
        reducer=reducer,
        store=store,
        default_agent="agent",
        on_cycle_service_tier=_cycle_tier,
    )
    async with app.run_test(size=(112, 30)) as pilot:
        await pilot.pause()
        # Simulate user clicking transcript / losing composer focus, then pressing Shift+Tab!
        app.query_one("#transcript-scroll", VerticalScroll).focus()
        await pilot.pause()
        await pilot.press("shift+tab")
        await pilot.pause()
        assert tiers == ["fast"]

        # Scoped toast on single #keybar preserves the model anchor on the left
        bar_rendered = str(app.query_one("#keybar", ChromeStatic).render())
        assert "gpt-6.2-sol" in bar_rendered
        assert "service tier: fast" in bar_rendered
        assert "1%" not in bar_rendered

        # Even if #transcript-scroll gets focused again, typing printable chars goes straight to composer!
        app.query_one("#transcript-scroll", VerticalScroll).focus()
        await pilot.pause()
        await pilot.press("p", "i", "n", "g", "enter")
        await asyncio.wait_for(done.wait(), timeout=2.0)
        assert submitted == ["ping"]

        # Pressing Escape while idle keeps composer focused (never strands focus on scroll)!
        await pilot.press("escape")
        await pilot.pause()
        assert app.focused is app.query_one("#composer-input")

        # Resize 112 -> 76 -> 118 updates #keybar width dynamically!
        await pilot.resize_terminal(76, 30)
        await pilot.pause(0.05)
        narrow_bar = str(app.query_one("#keybar", ChromeStatic).render())
        await pilot.resize_terminal(118, 30)
        await pilot.pause(0.05)
        wide_bar = str(app.query_one("#keybar", ChromeStatic).render())
        assert len(wide_bar) > len(narrow_bar)
        assert "1%" not in wide_bar


@pytest.mark.asyncio
async def test_reasoning_widget_zero_doubling_and_markdown_table_in_workbench() -> None:
    """Streaming reasoning must NOT duplicate summary + raw body; GFM tables render cleanly."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    store.world.agent_name = "agent"
    store.world.model = "gpt-6.2-sol"

    reducer.begin_turn("write 300 words on the moon landing")
    reducer.append_reasoning("**Guided Eagle past rocks**\n\n**Setting up instruments**")

    app = WorkbenchApp(reducer=reducer, store=store, default_agent="agent")
    async with app.run_test(size=(100, 28)) as pilot:
        await pilot.pause()
        rw = app.query_one(ReasoningWidget)
        hdr = rw.query_one("#thought-header", ChromeStatic)
        body = rw.query_one("#thought-body", PayloadStatic)
        # While streaming in calm mode, body MUST stay hidden (zero doubling!)
        assert body.display is False
        hdr_plain = str(hdr.render())
        assert "▸" in hdr_plain and "thinking…" in hdr_plain
        assert "Guided Eagle past rocks" in hdr_plain
        assert "**" not in hdr_plain

        # Expanding reasoning shows formatted body without raw ** markers
        rw.toggle_expanded()
        await pilot.pause()
        assert body.display is True
        body_plain = str(body.render())
        assert "**Guided Eagle" not in body_plain
        assert "Setting up instruments" in body_plain

        # Markdown table in AssistantProseWidget renders box borders and reflows on resize
        reducer.append_prose(
            "| Code | Alt | Name |\n|---|---:|---|\n| SIN | 22 | Changi |\n| DEN | 5,434 | Denver |"
        )
        reducer.finalize_prose()
        app.sync_from_store()
        await pilot.pause()
        prose_w = app.query_one(AssistantProseWidget)
        prose_text = "\n".join(str(s.render()) for s in prose_w.query(PayloadStatic))
        assert "───┼───" in prose_text
        assert "|---|---:|---|" not in prose_text


@pytest.mark.asyncio
async def test_workbench_opens_at_bottom_col0_composer_and_pill_hover_nav() -> None:
    """Switching into screen mode anchors at bottom, aligns ❯ at col 0, and supports hover + keyboard pill nav."""
    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "gpt-6.2-sol"

    long_prose = "\n".join(f"Line {i}: lunar module telemetry nominal" for i in range(1, 55))
    t1 = TurnRecord(
        turn_id="t1",
        turn_number=1,
        agent_name="agent",
        ended_at=1.0,
        items=[
            UserPromptItem(item_id="u1", turn_id="t1", text="telemetry dump"),
            ReasoningItem(
                item_id="th1",
                turn_id="t1",
                text="Checked descent stage sensors.",
                summary_line="Checked sensors",
                streaming=False,
                duration_s=1.2,
            ),
            AssistantProseItem(
                item_id="a1", turn_id="t1", markdown_text=long_prose, finalized=True
            ),
        ],
    )
    t2 = TurnRecord(
        turn_id="t2",
        turn_number=2,
        agent_name="agent",
        ended_at=2.0,
        items=[
            UserPromptItem(item_id="u2", turn_id="t2", text="search landing site"),
            ToolRowItem(
                item_id="tr2",
                turn_id="t2",
                tool_use_id="tu2",
                tool_name="web_search",
                verb="search",
                subject="Sea of Tranquility",
                state="completed",
                duration_s=0.5,
                result_summary="3 hits",
                result_text="Hit 1: Sea of Tranquility coordinates",
            ),
            AssistantProseItem(
                item_id="a2",
                turn_id="t2",
                markdown_text="Landed at Tranquility Base.",
                finalized=True,
            ),
        ],
    )
    store.turns = [t1, t2]

    app = WorkbenchApp(store=store, default_agent="agent", allow_mode_switch=True)
    app.disclosure = "calm"
    async with app.run_test(size=(96, 24)) as pilot:
        await pilot.pause()
        await pilot.pause()

        # 1. Bottom-scroll invariant on open / mode-switch
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        assert scroll.max_scroll_y > 10
        assert scroll.scroll_y >= scroll.max_scroll_y - 1

        # 2. Column-0 alignment invariant + single-bar geometry (matches stream mode!)
        prompt_w = app.query_one("#composer-prompt")
        inp_w = app.query_one("#composer-input")
        keybar_w = app.query_one("#keybar")
        assert len(app.query("#header-bar")) == 0
        assert prompt_w.region.x == 0
        assert inp_w.region.x == 2
        assert keybar_w.region.x == 0

        # 3. Hover highlights expandable pill to pill.active without mutating expansion
        tool_w = app.query_one(ToolRowWidget)
        idle_hdr = tool_w._render_header()
        assert any("cyan" in str(sp.style) and "bold" not in str(sp.style) for sp in idle_hdr.spans)
        assert not any("reverse" in str(sp.style) for sp in idle_hdr.spans)
        await pilot.hover(ToolRowWidget)
        await pilot.pause()
        assert tool_w._hovered is True
        active_hdr = tool_w._render_header()
        assert any("bold" in str(sp.style) and "cyan" in str(sp.style) for sp in active_hdr.spans)
        assert not any("reverse" in str(sp.style) for sp in active_hdr.spans)

        # 4. Responses and cards share a chronological keyboard navigation order.
        first, last = app.query(AssistantProseWidget)
        await pilot.press("shift+up")
        assert app.focused is last
        await pilot.press("up")
        await pilot.pause()
        assert app.focused is tool_w
        assert tool_w.item.expanded is False

        await pilot.press("enter")
        await pilot.pause()
        assert tool_w.item.expanded is True
        assert "▾" in tool_w._render_header().plain and "searched" in tool_w._render_header().plain

        await pilot.press("up")
        await pilot.pause()
        assert app.focused is first
        await pilot.press("up")
        assert app.focused is app.query_one(ReasoningWidget)
        await pilot.press("down")
        assert app.focused is first
        await pilot.press("down")
        assert app.focused is tool_w
        await pilot.press("down")
        assert app.focused is last
        await pilot.press("down")
        await pilot.pause()
        assert app.focused is inp_w


@pytest.mark.asyncio
async def test_final_answer_divider_after_machinery_and_failed_sandbox_fold() -> None:
    """Final answer after tools gets green ▎◀ shelf rule; pre-tool prose is subdued; 0ms thought omitted; failed cell folds."""
    from fast_agent.ui.live.model import SandboxCellItem

    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "gpt-6.2-sol"

    t1 = TurnRecord(
        turn_id="t1",
        turn_number=1,
        agent_name="agent",
        ended_at=1.0,
        items=[
            UserPromptItem(item_id="u1", turn_id="t1", text="hi"),
            AssistantProseItem(item_id="a1", turn_id="t1", markdown_text="Hello!", finalized=True),
        ],
    )
    failed_sbx = SandboxCellItem(
        item_id="sbx-fail",
        turn_id="t2",
        cell_number=1,
        code="x = 1 / 0\n",
        state="failed",
        duration_s=0.024,
        error_headline="ZeroDivisionError: division by zero",
        error_traceback='Traceback (most recent call last):\n  File "t.py", line 1\nZeroDivisionError: division by zero',
    )
    t2 = TurnRecord(
        turn_id="t2",
        turn_number=2,
        agent_name="agent",
        ended_at=2.0,
        items=[
            UserPromptItem(item_id="u2", turn_id="t2", text="check repo"),
            AssistantProseItem(
                item_id="a_mid", turn_id="t2", markdown_text="Checking files first.", finalized=True
            ),
            failed_sbx,
            ReasoningItem(
                item_id="th_zero", turn_id="t2", text="Quick", streaming=False, duration_s=0.0003
            ),
            AssistantProseItem(
                item_id="a_final",
                turn_id="t2",
                markdown_text="Final summary ready.",
                finalized=True,
            ),
        ],
    )
    store.turns = [t1, t2]

    app = WorkbenchApp(store=store, default_agent="agent")
    app.disclosure = "calm"
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.pause()

        # 1. Sub-5ms thought omits "0ms" and aligns with tight-2 chevron at col 0
        rw = app.query_one(ReasoningWidget)
        assert rw._render_header().plain.strip() == "▸∴ thought"

        # 2. Pre-tool prose is subdued, while concluding answer is bright with zero `▎◀` header clutter!
        prose_widgets = list(app.query(AssistantProseWidget))
        mid_w = next(w for w in prose_widgets if w.item.item_id == "a_mid")
        fin_w = next(w for w in prose_widgets if w.item.item_id == "a_final")
        assert mid_w._subdued is True
        assert fin_w._subdued is False
        assert not fin_w.has_class("has-answer-lead")

        hdr_t2 = app.query_one("#asst-hdr-t2", ChromeStatic)
        assert hdr_t2.display is False

        # 3. Folding a failed SandboxCellWidget hides traceback & code, leaving crisp 1-line seal
        sbx_w = app.query_one(SandboxCellWidget)
        assert sbx_w.query_one("#sbx-error", PayloadStatic).display is True
        sbx_w.toggle_expanded()
        await pilot.pause()
        assert sbx_w.query_one("#sbx-code", PayloadStatic).display is False
        assert sbx_w.query_one("#sbx-error", PayloadStatic).display is False
        assert sbx_w.query_one("#sbx-seal", ChromeStatic).display is False
        assert "ZeroDivisionError" in sbx_w._render_header().plain


@pytest.mark.asyncio
async def test_mcp_connect_and_connect_alias_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """/mcp connect and /connect wire through handle_mcp_connect, stream progress, surface OAuth URLs, and validate errors."""
    from types import SimpleNamespace

    from fast_agent.commands.handlers import mcp_runtime as mcp_handlers
    from fast_agent.commands.results import CommandOutcome
    from fast_agent.mcp.runtime import CallbackMcpRuntime

    store = SessionActivityStore()
    emitted = []
    io = LiveCommandIO(emit_callback=emitted.append, store=store)

    connected_calls: list[dict[str, Any]] = []

    async def _fake_mcp_connect(
        ctx: Any,
        *,
        manager: Any,
        agent_name: str,
        request: Any,
        resolve_configured_name: bool = False,
        surface: str = "terminal_connect",
        on_progress: Any = None,
        on_oauth_event: Any = None,
    ) -> CommandOutcome:
        assert manager is fake_provider.mcp_runtime
        srv_name = request.target.server_name or "demo-srv"
        connected_calls.append(
            {
                "agent_name": agent_name,
                "server_name": srv_name,
                "timeout_seconds": request.options.timeout_seconds,
                "trigger_oauth": request.options.trigger_oauth,
                "resolve_configured_name": resolve_configured_name,
            }
        )
        if on_progress is not None:
            await on_progress(f"Starting MCP server {srv_name}…")
            if request.target.url:
                await on_progress(
                    "Open this link to authorize: https://example.test/oauth/authorize?code=123"
                )
        out = CommandOutcome()
        out.add_message(
            f"Connected MCP server '{srv_name}' (3 tools attached).",
            right_info="mcp",
            agent_name=agent_name,
        )
        return out

    monkeypatch.setattr(mcp_handlers, "handle_mcp_connect", _fake_mcp_connect)

    fake_provider = SimpleNamespace(
        mcp_runtime=CallbackMcpRuntime(),
        registered_agents=lambda: {"dev": SimpleNamespace(config=SimpleNamespace(model="gpt-5"))},
        _agent=lambda name: SimpleNamespace(config=SimpleNamespace(model="gpt-5")),
    )

    # 1. Missing target validation
    res_err = await dispatch_live_slash_command(
        "/mcp connect",
        prompt_provider=fake_provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
    )
    assert res_err.handled is True
    assert any(m.channel == "error" for m in emitted)

    # 2. /mcp connect with stdio command + --name
    emitted.clear()
    res_stdio = await dispatch_live_slash_command(
        "/mcp connect uvx mcp-server-fetch --name fetch-srv --timeout 15",
        prompt_provider=fake_provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
    )
    assert res_stdio.handled is True
    assert len(connected_calls) == 1
    assert connected_calls[0]["server_name"] == "fetch-srv"
    assert connected_calls[0]["timeout_seconds"] == 15.0
    assert any("Connected MCP server 'fetch-srv'" in m.plain_text() for m in emitted)
    # Progress detail is cleared on completion
    assert store.world.phase_detail == ""

    # 3. /connect alias with URL + OAuth link surfacing
    emitted.clear()
    res_url = await dispatch_live_slash_command(
        "/connect https://mcp.example.test/mcp --oauth",
        prompt_provider=fake_provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
    )
    assert res_url.handled is True
    assert len(connected_calls) == 2
    assert connected_calls[1]["trigger_oauth"] is True
    assert any("https://example.test/oauth/authorize" in m.plain_text() for m in emitted)


@pytest.mark.asyncio
async def test_workbench_first_start_single_bottom_panel_and_cmdturn_markdown() -> None:
    """First start + Ctrl+O mounts exactly one focused bottom composer/keybar and renders /help markdown without ▎◀ header."""
    store = SessionActivityStore()
    app = WorkbenchApp(
        store=store,
        default_agent="agent",
        available_agents=["agent"],
        allow_mode_switch=True,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        # Hidden dock bars must start display=False on Frame 0 so they never leave stale rows above the composer
        assert app.query_one("#phase-ribbon").display is False
        assert app.query_one("#live-badge").display is False
        assert app.query_one("#queued-bar").display is False
        assert app.query_one("#inspector-panel").display is False
        assert len(app.query("#live-composer")) == 1
        assert len(app.query("#keybar")) == 1
        assert app.focused is not None and app.focused.id == "composer-input"

        # Submit /help in empty initial screen and verify multi-line Markdown renders without ▎◀ agent header
        await pilot.press("/", "h", "e", "l", "p", "enter")
        await pilot.pause()
        await pilot.pause()

        cmd_turns = [t for t in store.turns if t.turn_id.startswith("cmdturn-")]
        assert len(cmd_turns) == 1
        prose_widgets = list(app.query(AssistantProseWidget))
        assert len(prose_widgets) == 1
        help_text = prose_widgets[0].item.markdown_text
        assert "/mcp connect" in help_text
        assert "normal mode, `Enter` sends and `Ctrl+J` inserts a newline" in help_text
        assert "multiline mode, `Enter` inserts a newline and `Ctrl+J` sends" in help_text
        # No ▎◀ agent header on command output!
        for hdr in app.query(ChromeStatic):
            if hdr.id and hdr.id.startswith("asst-hdr-"):
                assert hdr.display is False


@pytest.mark.asyncio
async def test_live_composer_rule_breaks_with_conduit_and_aligns_sandbox_and_thought(
    tmp_path: Any,
) -> None:
    from fast_agent.session import SessionManager
    from fast_agent.ui.live.model import SandboxCellItem
    from fast_agent.ui.live.renderers import render_status_bar
    from fast_agent.ui.live.widgets import LiveComposer
    from fast_agent.ui.prompt.completion_adapter import CompletionAdapter

    # 1. Session completion uses full width across a wide 120-col composer
    home = tmp_path / "env"
    manager = SessionManager(home_override=home)
    long_title = (
        "our goal is two-fold. first some context: 1) this is moon-landing, "
        "the hugging face application repository"
    )
    manager.create_session(metadata={"title": long_title})
    manager.create_session(metadata={"title": "current active session"})

    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "gemini-4-carbon"
    store.world.reasoning_effort = "medium"
    store.world.text_verbosity = "medium"

    # 2. The attached gauge grows one two-dot column at a time, with a built-in gap.
    for columns, effort in enumerate(("none", "minimal", "low", "medium", "high", "xhigh", "max")):
        store.world.reasoning_effort = effort
        bar_plain = render_status_bar(store.world, cols=100, no_color=True).plain
        gauge = bar_plain.split(store.world.model, 1)[1].split(" ", 1)[0]
        assert gauge.startswith("⠰" if columns else "⠀")
        assert sum((ord(ch) - 0x2800).bit_count() for ch in gauge) == 2 * columns
    store.world.reasoning_effort = "medium"

    sbx = SandboxCellItem(
        item_id="sbx-1",
        turn_id="t1",
        cell_number=1,
        code='print(slice_file("/home/evalstate/source/hf-mcp-server/server.ts", 1, 80))\n',
        state="completed",
        duration_s=0.189,
        stdout_text="\n".join(f"line {i}: content" for i in range(67)) + "\n",
        stdout_line_count=67,
    )
    thought = ReasoningItem(
        item_id="th-1",
        turn_id="t1",
        text="Detailed reasoning about OAuth scopes.",
        streaming=False,
        duration_s=37.3,
    )
    store.turns = [
        TurnRecord(
            turn_id="t1",
            turn_number=1,
            agent_name="agent",
            ended_at=1.0,
            items=[
                UserPromptItem(item_id="u1", turn_id="t1", text="add inference scope"),
                sbx,
                thought,
            ],
        )
    ]

    app = WorkbenchApp(store=store, default_agent="agent", available_agents=["agent"])
    app.disclosure = "calm"
    async with app.run_test(size=(120, 32)) as pilot:
        composer = app.query_one("#live-composer", LiveComposer)
        composer._completion_adapter = CompletionAdapter(
            agents=["agent"],
            session_manager=manager,
        )
        await pilot.pause()

        # 3a. Idle composer top slot is collapsed; bottom #keybar owns the permanent conduit slot
        rule_idle = str(composer.query_one("#composer-rule", ChromeStatic).render())
        assert rule_idle == ""
        assert composer.query_one("#composer-rule", ChromeStatic).display is False
        keybar_idle = str(app.query_one("#keybar", ChromeStatic).render())
        assert keybar_idle.startswith("▏       ▕ gemini-4-carbon")

        # 3b. Active turn shows `▏...▕ model · thinking · MM:SS` on #keybar + right-aligned `esc to interrupt`
        store.world.phase = "thinking"
        app._tick = 4
        app._refresh_header_and_phase()
        assert composer.query_one("#composer-rule", ChromeStatic).display is False
        keybar_active = str(app.query_one("#keybar", ChromeStatic).render())
        assert len(keybar_active) == 120
        assert "─" not in keybar_active
        assert keybar_active.startswith("▏ ⠰⠆    ▕ gemini-4-carbon")
        assert "· thinking · 00:" in keybar_active
        assert keybar_active.endswith("esc to interrupt")
        assert app.query_one("#phase-ribbon").display is False

        # Return to idle -> restores blank idle `▏       ▕` slot at exact same column without shifting model
        store.world.phase = "idle"
        app._refresh_header_and_phase()
        keybar_back = str(app.query_one("#keybar", ChromeStatic).render())
        assert keybar_back.startswith("▏       ▕ gemini-4-carbon")

        # 1b. Typing `/session resume ` renders way past 30 chars across the 120-col composer
        composer.set_text("/session resume ")
        await pilot.pause()
        hint_plain = str(composer.query_one("#composer-hint", ChromeStatic).render())
        assert "this is moon-landing, the hugging face" in hint_plain

        # 4. Verify exact column grid alignment between SandboxCell and ReasoningWidget in calm mode
        app.set_disclosure("calm")
        app.sync_from_store()
        await pilot.pause()
        sbx_w = app.query_one(SandboxCellWidget)
        rw = app.query_one(ReasoningWidget)
        sbx_hdr = sbx_w._render_header().plain
        sbx_stdout = str(sbx_w.query_one("#sbx-stdout-lbl", ChromeStatic).render())
        sbx_seal = sbx_w._render_seal().plain
        rw_hdr = rw._render_header().plain

        # Both headers share the unified tight-2 step grammar: chevron at 0, glyph at 1
        assert sbx_hdr.startswith("▸✓ read server.ts")
        assert rw_hdr.startswith("▸∴ thought 37.3s")
        assert sbx_hdr.index("✓") == 1
        assert rw_hdr.index("∴") == 1

        # Open sandbox seal carries stats without duplicate state glyph; closed ReasoningWidget sits tight (margin 0)
        assert sbx_stdout.startswith(" ╰─ ▸ stdout")
        assert sbx_seal.startswith("189ms · printed 67 lines")
        assert sbx_w.has_class("-open")
        assert rw.styles.margin.top == 0


@pytest.mark.asyncio
async def test_final_prose_stays_bright_after_trailing_reasoning_and_rich_footers() -> None:
    """Regression: trailing Gemini thought/signature chunks or post-turn rich blocks must never
    duplicate or dim the final assistant Markdown answer or push `▎◀ ────` below it.
    """
    from rich.style import Style
    from rich.text import Text

    from fast_agent.llm.stream_types import StreamChunk
    from fast_agent.ui.live.display_adapter import LiveDisplay
    from fast_agent.ui.live.widgets import TranscriptTurnContainer

    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "gemini-4-carbon"
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="agent")
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()

        # Turn 1: pre-tool narration -> sandbox -> final prose -> trailing whitespace thought
        # -> finalize -> clickable rich footer (citations / Mermaid link)
        reducer.begin_turn("implement oauth scopes", agent_name="agent")
        with display.streaming_assistant_message(name="agent", model="gemini-4-carbon") as h:
            h.update_chunk(
                StreamChunk(text="Let me inspect OAuthScopes.ts first.", is_reasoning=False)
            )
            await pilot.pause()
            h.handle_tool_event(
                "start",
                {"tool_name": "exec_sandbox", "tool_use_id": "sbx-1", "chunk": '{"code":"1"}'},
            )
            await pilot.pause()
        display.show_tool_call("exec_sandbox", {"code": "1"}, name="agent", tool_call_id="sbx-1")
        display.show_tool_result(
            CallToolResult(content=[], is_error=False),
            name="agent",
            tool_name="exec_sandbox",
            tool_call_id="sbx-1",
        )
        await pilot.pause()

        final_md = "\n".join(
            [
                "1. `server/lib/OAuthScopes.ts`",
                "   - Added `inference-api` and `write-endpoints`.",
                "",
                "---",
                "",
                "**Verification**",
                "- `pnpm type-check`: 0 errors",
                "",
                "Want me to commit, push, and open the PR?",
            ]
        )
        with display.streaming_assistant_message(name="agent", model="gemini-4-carbon") as h:
            h.update_chunk(StreamChunk(text="Verifying summary.", is_reasoning=True))
            await pilot.pause()
            h.update_chunk(StreamChunk(text=final_md, is_reasoning=False))
            await pilot.pause()
            # Trailing whitespace thought-signature chunk emitted at end of stream by Gemini
            h.update_chunk(StreamChunk(text="\n", is_reasoning=True))
            h.finalize(final_md)

        # Post-turn rich block with link (e.g. citations / Mermaid link)
        footer = Text("Sources: ")
        footer.append("OAuth RFC", style=Style(link="https://example.com/oauth"))
        display.show_status_message(footer)
        reducer.end_turn()
        await pilot.pause()
        await pilot.pause()

        tc1 = list(app.query(TranscriptTurnContainer))[0]
        prose_w1 = [w for w in tc1.children if isinstance(w, AssistantProseWidget)]
        # Pre-tool narration, ONE final markdown answer (no duplicate!), and ONE rich footer
        assert len(prose_w1) == 3
        pre_w, answer_w, footer_w = prose_w1
        assert pre_w._subdued is True
        assert answer_w._subdued is False
        assert footer_w._subdued is False
        assert "Want me to commit, push, and open the PR?" in answer_w.item.markdown_text

        # Superfluous `▎◀` header stays hidden while final Markdown answer stays bright
        hdr1 = tc1.query_one("#asst-hdr-turn-1", ChromeStatic)
        children1 = list(tc1.children)
        assert hdr1.display is False
        # And no empty trailing ReasoningWidget was created after answer_w
        assert not any(
            isinstance(ch, ReasoningWidget) and children1.index(ch) > children1.index(answer_w)
            for ch in children1
        )

        # Turn 2: even a non-empty trailing reasoning chunk after streamed prose does not duplicate or dim
        reducer.begin_turn("double check", agent_name="agent")
        reducer.start_sandbox_cell("sbx-2", code="print('ok')", agent_name="agent")
        reducer.finish_sandbox_cell("sbx-2", result_text="ok", is_error=False)
        with display.streaming_assistant_message(name="agent", model="gemini-4-carbon") as h:
            h.update_chunk(StreamChunk(text="Everything is clean and ready.", is_reasoning=False))
            await pilot.pause()
            h.update_chunk(StreamChunk(text="Post-answer verification thought.", is_reasoning=True))
            await pilot.pause()
            h.finalize("Everything is clean and ready.")
        reducer.end_turn()
        await pilot.pause()
        await pilot.pause()

        tc2 = list(app.query(TranscriptTurnContainer))[1]
        prose_w2 = [w for w in tc2.children if isinstance(w, AssistantProseWidget)]
        assert len(prose_w2) == 1
        assert prose_w2[0]._subdued is False
        hdr2 = tc2.query_one("#asst-hdr-turn-2", ChromeStatic)
        assert hdr2.display is False


@pytest.mark.asyncio
async def test_minimal_disclosure_mode_collapses_sandbox_code_in_workbench_and_stream() -> None:
    """Verify Option 2 `minimal` mode coalesces consecutive thought/read hops into 1 exploration line
    while keeping file edits & shell commands explicit in both PrimaryStreamRenderer and WorkbenchApp,
    and allows clicking the rollup (or `/calm`) to expand underlying cells.
    """
    import io

    from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer, strip_ansi
    from fast_agent.ui.live.widgets import LiveComposer, MinimalRollupWidget

    store = SessionActivityStore()
    store.world.agent_name = "agent"
    reducer = ActivityReducer(store)
    reducer.begin_turn("polish live mode", agent_name="agent")

    # Hop 1: thought + host slice_file reads
    reducer.append_reasoning("Inspect renderers and widgets", agent_name="agent")
    reducer.seal_reasoning()
    reducer.start_sandbox_cell(
        "sbx-1",
        code='print(slice_file("src/fast_agent/ui/live/renderers.py", 1, 80))\nprint(slice_file("src/fast_agent/ui/live/widgets.py", 1, 80))\n',
        agent_name="agent",
    )
    reducer.finish_sandbox_cell(
        "sbx-1", result_text="lines...\n" * 160, is_error=False, duration_ms=220.0
    )

    # Hop 2: thought + another read
    reducer.append_reasoning("Check stream_session too", agent_name="agent")
    reducer.seal_reasoning()
    reducer.start_sandbox_cell(
        "sbx-2",
        code='print(slice_file("src/fast_agent/ui/live/stream_session.py", 1, 50))\n',
        agent_name="agent",
    )
    reducer.finish_sandbox_cell(
        "sbx-2", result_text="lines...\n" * 50, is_error=False, duration_ms=140.0
    )

    # Hop 3: thought + explicit file edits + shell test run
    reducer.append_reasoning("Apply edits and run pytest", agent_name="agent")
    reducer.seal_reasoning()
    reducer.start_sandbox_cell("sbx-3", code="# edit and test", agent_name="agent")
    reducer.start_sandbox_child_call(
        "c-ed1",
        "edit_file",
        {"path": "src/fast_agent/ui/live/renderers.py"},
        parent_tool_use_id="sbx-3",
    )
    reducer.finish_sandbox_child_call("c-ed1", duration_ms=30.0)
    reducer.start_sandbox_child_call(
        "c-ed2",
        "edit_file",
        {"path": "src/fast_agent/ui/live/widgets.py"},
        parent_tool_use_id="sbx-3",
    )
    reducer.finish_sandbox_child_call("c-ed2", duration_ms=30.0)
    reducer.start_sandbox_child_call(
        "c-sh1", "shell", {"command": "uv run pytest -q"}, parent_tool_use_id="sbx-3"
    )
    reducer.finish_sandbox_child_call("c-sh1", result_text="95 passed", duration_ms=4200.0)
    reducer.finish_sandbox_cell("sbx-3", result_text="done\n", is_error=False, duration_ms=4300.0)

    reducer.append_prose("All set.", agent_name="agent")
    reducer.end_turn()

    # 1. StreamSession / PrimaryStreamRenderer in `minimal` mode coalesces reads & keeps edits/shell explicit
    buf = io.StringIO()
    sr = PrimaryStreamRenderer(buf, cols=100, rows=30, disclosure="minimal")
    sr.render(store)
    rendered_stream = strip_ansi(buf.getvalue())
    assert "python (sandbox)" not in rendered_stream
    assert "thought" not in rendered_stream
    assert "printed " not in rendered_stream
    assert "read renderers.py, widgets.py, stream_session.py" in rendered_stream
    assert "edited renderers.py, widgets.py" in rendered_stream
    assert "ran uv run pytest -q · 4.2s" in rendered_stream
    assert "All set." in rendered_stream

    # 2. WorkbenchApp: Clean groups steps; clicking rollup expands underlying cells; `!` turns prompt red
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="agent")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert len(app.query(SandboxCellWidget)) == 3

        comp_w = app.query_one("#live-composer", LiveComposer)
        assert comp_w.query_one("#composer-rule", ChromeStatic).display is False
        ta_w = comp_w.query_one("#composer-input")
        assert ta_w.region.y == app.query_one("#main-body").region.bottom + 1
        ph_style = ta_w.get_component_rich_style("text-area--placeholder")
        assert ph_style.dim is True

        # Typing `!` marks the composer prompt arrow red (`state.critical`)!
        await pilot.press("exclamation_mark", "l", "s")
        await pilot.pause()
        prompt_t = comp_w._render_prompt()
        assert "red" in str(prompt_t.style)
        comp_w.clear_text()
        await pilot.pause()

        # Clean uses the same rollups as Compact and stays quiet on the status bar.
        assert app.disclosure == "none"
        app.set_toast("")
        app._refresh_header_and_phase()
        assert "· Clean" not in str(app.query_one("#keybar", ChromeStatic).render())

        # Individual cells + thoughts are hidden behind 1 MinimalRollupWidget
        rollup_w = app.query_one(MinimalRollupWidget)
        assert rollup_w.display is True
        rollup_txt = str(rollup_w.query_one("#rollup-lines", ChromeStatic).render())
        assert "read renderers.py, widgets.py, stream_session.py" in rollup_txt
        assert "edited renderers.py, widgets.py" in rollup_txt
        assert "ran uv run pytest -q · 4.2s" in rollup_txt
        assert all(not w.display for w in app.query(SandboxCellWidget))

        # Clicking / toggling the rollup expands the underlying SandboxCellWidgets in place!
        rollup_w.toggle_expanded()
        await pilot.pause()
        assert all(w.display for w in app.query(SandboxCellWidget))

        # Slash command `/calm` restores calm mode
        await pilot.press("/", "c", "a", "l", "m", "enter")
        await pilot.pause()
        await pilot.pause()
        assert app.disclosure == "calm"
        assert len(app.query(MinimalRollupWidget)) == 0


@pytest.mark.asyncio
async def test_single_bar_startup_dim_shortcuts_mcp_alerts_and_live_keymap_card() -> None:
    """Contract test for the ultra-quiet single bar, startup dim shortcuts, MCP alerts, and `?` card
    across both StreamSession and WorkbenchApp (idle and mid-turn).
    """
    import io
    import sys
    from contextlib import suppress

    from fast_agent.ui.live.model import MCPServerHealth
    from fast_agent.ui.live.renderers import render_status_bar
    from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent
    from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer, strip_ansi
    from fast_agent.ui.live.stream_session import StreamSession
    from fast_agent.ui.live.widgets import LiveComposer

    store = SessionActivityStore()
    store.world.agent_name = "agent"
    store.world.model = "google/gemini-3-flash"
    store.world.reasoning_effort = "medium"
    store.world.capabilities = "TVD"
    store.world.cwd = "/home/user/project"
    store.world.version = "0.5.0"
    store.world.context_used_pct = 20.0
    store.world.mcp_servers["docs"] = MCPServerHealth(server_name="docs", state="connected")
    reducer = ActivityReducer(store)

    # 1. Pure status bar contract: startup dim shortcuts -> ultra-quiet `ctx 20% · ?`, silent healthy MCP
    startup_t = render_status_bar(
        store.world, cols=110, show_startup_hints=True, view_mode="scrollback", no_color=False
    )
    assert "gemini-3-flash⠰⠶" in startup_t.plain
    assert (
        "? shortcuts · / commands · F3 view mode · F4 stats · ctrl+o fullscreen" in startup_t.plain
    )
    assert "TVD" not in startup_t.plain
    assert "NRM" not in startup_t.plain
    assert "0.5.0" not in startup_t.plain
    assert "/home/user/project" not in startup_t.plain
    assert "docs" not in startup_t.plain  # Healthy MCP stays completely silent!
    # Verify model label on left uses accent cyan (`role.peer`) while startup shortcuts stay dim
    model_idx = startup_t.plain.index("gemini-3-flash")
    assert any(
        sp.start <= model_idx < sp.end
        and getattr(getattr(sp.style, "color", None), "name", None) == "cyan"
        for sp in startup_t.spans
    )
    hint_idx = startup_t.plain.index("? shortcuts")
    assert any(
        sp.start <= hint_idx < sp.end and bool(getattr(sp.style, "dim", False))
        for sp in startup_t.spans
    )

    running_t = render_status_bar(store.world, cols=110, show_startup_hints=False, no_color=True)
    assert running_t.plain.startswith("▏⠶⠆⠀⠀⠀⢸⠀▕ ")
    assert "20%" not in running_t.plain
    assert running_t.plain.endswith("?")

    # Unhealthy MCP server surfaces by name on the single bar!
    store.world.mcp_servers["github"] = MCPServerHealth(server_name="github", state="auth_expired")
    alert_t = render_status_bar(store.world, cols=110, show_startup_hints=False, no_color=True)
    assert "✗ github auth → /mcp" in alert_t.plain
    del store.world.mcp_servers["github"]

    # 2. StreamSession: `?` opens live card EVEN mid-turn, Esc closes card without cancelling turn!
    buf = io.StringIO()
    sr = PrimaryStreamRenderer(buf, cols=110, rows=28)
    cancelled = [False]

    async def _slow_turn(_txt: str) -> int:
        try:
            await asyncio.sleep(10.0)
            return 0
        except asyncio.CancelledError:
            cancelled[0] = True
            raise

    ss = StreamSession(store=store, reducer=reducer, submit_turn=_slow_turn, renderer=sr)
    # Before first turn: startup shortcuts shown, and `!` marks StreamSession prompt arrow red!
    s0 = "\n".join(strip_ansi(ln) for ln, _ in ss._build_status_and_menu_lines())
    assert "? shortcuts" in s0
    ss.set_buffer("!git status")
    comp_ansi = ss._build_composer_lines()[0][0]
    assert "\x1b[1;31m" in comp_ansi  # bold red prompt arrow in `!` shell mode
    ss.set_buffer("")

    # Start a live turn and press `?` mid-turn
    reducer.begin_turn("working", agent_name="agent")
    ss._active_turn_task = asyncio.create_task(_slow_turn("working"))
    try:
        await ss.handle_event(TextEvent("?"))
        assert ss._help_open is True
        s_card = "\n".join(strip_ansi(ln) for ln, _ in ss._build_status_and_menu_lines())
        assert "shortcuts & status" in s_card
        assert "view mode: Clean" in s_card
        assert "mcp: 1 healthy" in s_card
        assert "fast-agent 0.5.0" in s_card

        # First Esc closes `?` card WITHOUT cancelling the running turn!
        await ss.handle_event(KeyEvent("escape"))
        assert ss._help_open is False
        assert not ss._active_turn_task.cancelled()
        assert cancelled[0] is False
    finally:
        ss._active_turn_task.cancel()
        with suppress(asyncio.CancelledError):
            await ss._active_turn_task
        reducer.end_turn()

    # 3. WorkbenchApp: fresh startup dim shortcuts, `?` opens #shortcuts-panel, typing closes & inserts!
    fresh_store = SessionActivityStore()
    fresh_store.world.agent_name = "agent"
    fresh_store.world.model = "google/gemini-3-flash"
    fresh_store.world.mcp_servers["docs"] = MCPServerHealth(server_name="docs", state="connected")
    fresh_reducer = ActivityReducer(fresh_store)

    app = WorkbenchApp(store=fresh_store, reducer=fresh_reducer, default_agent="agent")
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        assert len(app.query("#header-bar")) == 0
        bar_init = str(app.query_one("#keybar", ChromeStatic).render())
        assert "? shortcuts" in bar_init
        if sys.platform == "win32":
            assert "ctrl+o" not in bar_init
        else:
            assert "ctrl+o scrollback" in bar_init

        # Pressing `?` on empty composer opens #shortcuts-panel without typing `?` into input
        await pilot.press("question_mark")
        await pilot.pause()
        assert app.shortcuts_open is True
        panel = app.query_one("#shortcuts-panel", ChromeStatic)
        assert panel.display is True
        panel_txt = str(panel.render())
        assert "shortcuts & status" in panel_txt
        assert "mcp: 1 healthy" in panel_txt
        assert app.query_one("#live-composer", LiveComposer).text == ""

        # Typing a character immediately closes #shortcuts-panel and inserts that character!
        await pilot.press("h")
        await pilot.pause()
        assert app.shortcuts_open is False
        assert panel.display is False
        assert app.query_one("#live-composer", LiveComposer).text == "h"


@pytest.mark.asyncio
async def test_wrapped_user_prompt_rail_hc_subagent_rollup_and_cache_warmth() -> None:
    """Contract test verifying:
    1) Pasted multi-line / wrapped user prompts keep `▎ ` on every wrapped row in both
       WorkbenchApp (`UserPromptWidget`) and StreamSession (`render_item_parts`), with pure payload.
    2) `herdr-core` (`hc`) worker shell commands coalesce into peer-styled `◈` subagent rows
       (`spawned`, `tasked`, `awaiting`/`collected` including `process(action='wait')`, `cleaned up`)
       while quiet `hc --skill`/`hc ls`/`hc templates` never create bash noise.
    3) `CacheWarmer` status syncs into `WorldStateSnapshot` and renders tastefully in muted dim
       (`cache 4:12`, `cache cold`, `warm ✓ 2`) and red only on failure (`warm failed`).
    """
    import time
    from types import SimpleNamespace

    from rich.cells import cell_len

    from fast_agent.core.cache_warmer import WarmPing, WarmStatus
    from fast_agent.ui.live.renderers import (
        render_item_parts,
        render_minimal_machinery_rollup,
        render_status_bar,
    )
    from fast_agent.ui.live.widgets import PayloadStatic, UserPromptWidget

    long_paste = (
        "we have added a live renderer to fast-agent. i got this feedback:\n"
        "I wouldn't ship this yet. Several changes affect the legacy path even when --live is absent.\n"
        "Priority | Finding\n"
        "---------+-----------------------------------------------------------------------------------\n"
        "P1       | Legacy output can go to the wrong terminal when shared console repair duplicates TTYs."
    )

    # 1a. StreamSession (`render_item_parts` for `UserPromptItem`) wraps every line with `▎ `
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn(long_paste, agent_name="agent")
    prompt_item = store.turns[0].items[0]
    parts = render_item_parts(prompt_item, cols=56, no_color=False)
    stream_lines = parts[0].text.plain.splitlines()
    assert len(stream_lines) >= 8
    for ln in stream_lines:
        assert ln.startswith("▎ "), f"missing user rail on wrapped stream line: {ln!r}"
        assert cell_len(ln) <= 56

    # 1b. WorkbenchApp (`UserPromptWidget`) renders `▎ ` on every physical row with pure PayloadStatic
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="agent")
    async with app.run_test(size=(56, 24)) as pilot:
        await pilot.pause()
        upw = app.query_one(UserPromptWidget)
        payload = upw.query_one(PayloadStatic)
        rendered_strips = payload.render_lines(payload.size.region)
        assert len(rendered_strips) >= 8
        for strip in rendered_strips:
            assert strip.text.startswith("▎ "), (
                f"missing user rail on wrapped widget row: {strip.text!r}"
            )
        for y in range(payload.size.height):
            assert "▎" not in payload.render_line(y).text

    # 2. First-class `herdr-core` (`hc`) worker rollup + `process_id` origin resolution
    hc_store = SessionActivityStore()
    hc_reducer = ActivityReducer(hc_store)
    hc_reducer.begin_turn("coordinate workers", agent_name="agent")

    c1 = hc_reducer.start_sandbox_cell("sbx-1", code="", agent_name="agent")
    hc_reducer.start_sandbox_child_call(
        "c1a", "shell", {"command": "hc --skill"}, parent_tool_use_id="sbx-1"
    )
    hc_reducer.finish_sandbox_child_call("c1a", duration_ms=50, result_text="skill docs")
    hc_reducer.start_sandbox_child_call(
        "c1b", "shell", {"command": "git status -sb"}, parent_tool_use_id="sbx-1"
    )
    hc_reducer.finish_sandbox_child_call("c1b", duration_ms=60, result_text="## main")
    hc_reducer.finish_sandbox_cell("sbx-1", result_text="Script completed in 0.1s")

    hc_reducer.start_sandbox_cell(
        "sbx-2",
        code="slice_file('src/console.py', 1, 50)\nslice_file('src/runner.py', 1, 50)",
        agent_name="agent",
    )
    hc_reducer.start_sandbox_child_call(
        "c2a", "shell", {"command": "hc templates"}, parent_tool_use_id="sbx-2"
    )
    hc_reducer.finish_sandbox_child_call("c2a", duration_ms=40, result_text="")
    hc_reducer.start_sandbox_child_call(
        "c2b", "shell", {"command": "hc ls --table"}, parent_tool_use_id="sbx-2"
    )
    hc_reducer.finish_sandbox_child_call("c2b", duration_ms=40, result_text="")
    hc_reducer.finish_sandbox_cell(
        "sbx-2", result_text="Script completed in 1.5s", duration_ms=1500
    )

    hc_reducer.start_sandbox_cell("sbx-3", code="", agent_name="agent")
    hc_reducer.start_sandbox_child_call(
        "c3a",
        "shell",
        {
            "command": "hc run --bg --name w1-tty -- fast-agent go --name w1-tty --model copilot.gemini-4-neon"
        },
        parent_tool_use_id="sbx-3",
    )
    hc_reducer.finish_sandbox_child_call("c3a", duration_ms=120, result_text="started")
    hc_reducer.start_sandbox_child_call(
        "c3b",
        "shell",
        {
            "command": "hc run --bg --name w2-tty -- fast-agent go --name w2-tty --model copilot.gemini-4-neon"
        },
        parent_tool_use_id="sbx-3",
    )
    hc_reducer.finish_sandbox_child_call("c3b", duration_ms=120, result_text="started")
    hc_reducer.finish_sandbox_cell("sbx-3", result_text="Script completed in 0.3s")

    hc_reducer.start_sandbox_cell("sbx-4", code="", agent_name="agent")
    hc_reducer.start_sandbox_child_call(
        "c4a",
        "shell",
        {"command": 'hc send w1-tty "$(cat /tmp/brief_w1.md)"'},
        parent_tool_use_id="sbx-4",
    )
    hc_reducer.finish_sandbox_child_call("c4a", duration_ms=80, result_text="sent")
    hc_reducer.start_sandbox_child_call(
        "c4b",
        "shell",
        {"command": 'hc send w2-tty "$(cat /tmp/brief_w2.md)"'},
        parent_tool_use_id="sbx-4",
    )
    hc_reducer.finish_sandbox_child_call("c4b", duration_ms=80, result_text="sent")
    hc_reducer.finish_sandbox_cell("sbx-4", result_text="Script completed in 0.2s")

    hc_reducer.start_sandbox_cell("sbx-5", code="", agent_name="agent")
    hc_reducer.start_sandbox_child_call(
        "c5",
        "shell",
        {"command": "hc wait --children all"},
        parent_tool_use_id="sbx-5",
    )
    hc_reducer.finish_sandbox_child_call(
        "c5",
        duration_ms=30100,
        result_text="exit_code=None status=running process_id=process-31",
    )
    hc_reducer.finish_sandbox_cell(
        "sbx-5", result_text="Script completed in 30.1s", duration_ms=30100
    )

    hc_reducer.start_sandbox_cell("sbx-6", code="", agent_name="agent")
    hc_reducer.start_sandbox_child_call(
        "c6",
        "process",
        {"action": "wait", "process_id": "process-31"},
        parent_tool_use_id="sbx-6",
    )
    assert "hc children" in hc_store.world.phase_detail
    assert "process-31" not in hc_store.world.phase_detail

    live_rollup = [
        r.plain
        for r in render_minimal_machinery_rollup(
            hc_store.turns[0].items[1:], cols=100, no_color=True
        )
    ]
    assert live_rollup == [
        " ✓ ran git status -sb",
        " ✓ read console.py, runner.py · 1.5s",
        " ◈ spawned w1-tty, w2-tty (gemini-4-neon)",
        " ◈ tasked w1-tty, w2-tty",
        " ● awaiting workers · 30.1s",
    ]

    hc_reducer.finish_sandbox_child_call("c6", duration_ms=10000, result_text="idle")
    hc_reducer.finish_sandbox_cell(
        "sbx-6", result_text="Script completed in 10.0s", duration_ms=10000
    )

    hc_reducer.start_sandbox_cell("sbx-7", code="", agent_name="agent")
    hc_reducer.start_sandbox_child_call(
        "c7a", "shell", {"command": "hc read --lines 60 w1-tty"}, parent_tool_use_id="sbx-7"
    )
    hc_reducer.finish_sandbox_child_call("c7a", duration_ms=100, result_text="screen 1")
    hc_reducer.start_sandbox_child_call(
        "c7b", "shell", {"command": "hc read --lines 60 w2-tty"}, parent_tool_use_id="sbx-7"
    )
    hc_reducer.finish_sandbox_child_call("c7b", duration_ms=100, result_text="screen 2")
    hc_reducer.start_sandbox_child_call(
        "c7c",
        "shell",
        {"command": "hc kill w1-tty w2-tty && hc rm w1-tty w2-tty"},
        parent_tool_use_id="sbx-7",
    )
    hc_reducer.finish_sandbox_child_call("c7c", duration_ms=100, result_text="removed")
    hc_reducer.finish_sandbox_cell("sbx-7", result_text="Script completed in 0.3s")

    done_texts = render_minimal_machinery_rollup(
        hc_store.turns[0].items[1:], cols=100, no_color=False
    )
    done_plain = [r.plain for r in done_texts]
    assert done_plain == [
        " ✓ ran git status -sb",
        " ✓ read console.py, runner.py · 1.5s",
        " ◈ spawned w1-tty, w2-tty (gemini-4-neon)",
        " ◈ tasked w1-tty, w2-tty",
        " ◈ collected w1-tty, w2-tty · 40.3s",
        " ◈ cleaned up w1-tty, w2-tty",
    ]
    assert "/tmp/brief" not in "\n".join(done_plain)
    assert c1 is not None

    # 3. CacheWarmer status syncs into WorldStateSnapshot and renders in muted style
    now_ts = time.time()
    fake_status_box = [
        WarmStatus(
            state="off",
            reason=None,
            next_ping_at=None,
            until=None,
            detail=None,
            pings=(),
            lapses_at=now_ts + 252.9,
        )
    ]
    fake_agent = SimpleNamespace(
        llm=SimpleNamespace(model_name="google/gemini-3-flash"),
        cache_warmer=SimpleNamespace(status=lambda: fake_status_box[0]),
    )
    fake_provider = SimpleNamespace(_agent=lambda _n: fake_agent)

    w_store = SessionActivityStore()
    w_store.turns.append(hc_store.turns[0])
    w_reducer = ActivityReducer(w_store)
    w_store.world.context_used_pct = 12.0

    w_reducer.sync_world_from_provider(fake_provider, "agent")
    bar_warm = render_status_bar(w_store.world, cols=100, no_color=False)
    assert "cache 4:1" in bar_warm.plain
    assert "12%" not in bar_warm.plain
    c_idx = bar_warm.plain.index("cache ")
    assert any(
        sp.start <= c_idx < sp.end and bool(getattr(sp.style, "dim", False))
        for sp in bar_warm.spans
    )

    fake_status_box[0] = WarmStatus(
        state="off",
        reason=None,
        next_ping_at=None,
        until=None,
        detail=None,
        pings=(),
        lapses_at=now_ts - 20.0,
    )
    w_reducer.sync_world_from_provider(fake_provider, "agent")
    bar_cold = render_status_bar(w_store.world, cols=100, no_color=False)
    # A lapsed cache is simply absent: only warmth is worth a chip
    assert "cache" not in bar_cold.plain

    fake_status_box[0] = WarmStatus(
        state="active",
        reason="/warm",
        next_ping_at=now_ts + 240.0,
        until=now_ts + 1200.0,
        detail=None,
        pings=(
            WarmPing(
                at=now_ts - 60,
                reason="/warm",
                duration_seconds=0.4,
                prompt_tokens=1010,
                cache_read_tokens=1000,
            ),
            WarmPing(
                at=now_ts - 10,
                reason="/warm",
                duration_seconds=0.3,
                prompt_tokens=1010,
                cache_read_tokens=1000,
            ),
        ),
        lapses_at=now_ts + 290.0,
    )
    w_reducer.sync_world_from_provider(fake_provider, "agent")
    bar_active = render_status_bar(w_store.world, cols=100, no_color=False)
    assert "warm ✓ 2" in bar_active.plain

    fake_status_box[0] = WarmStatus(
        state="failed",
        reason="/warm",
        next_ping_at=None,
        until=None,
        detail="429 rate limit",
        pings=(),
        lapses_at=None,
    )
    w_reducer.sync_world_from_provider(fake_provider, "agent")
    bar_failed = render_status_bar(w_store.world, cols=100, no_color=False)
    assert "warm failed" in bar_failed.plain

    # 4. `idle_cache_and_wake_status_pump` enters `keep_warm` when armed & idle, and exits when turn becomes active
    from contextlib import asynccontextmanager, suppress

    from fast_agent.ui.live.runner import idle_cache_and_wake_status_pump

    entered_events: list[str] = []
    idle_flag = [True]

    @asynccontextmanager
    async def _fake_keep_warm(reason: str, **kwargs: object):
        entered_events.append(f"enter:{reason}:{kwargs.get('armed')}")
        try:
            yield
        finally:
            entered_events.append("exit")

    fake_agent.cache_warmer = SimpleNamespace(
        armed_until=now_ts + 600.0,
        status=lambda: fake_status_box[0],
        keep_warm=_fake_keep_warm,
    )
    pump_task = asyncio.create_task(
        idle_cache_and_wake_status_pump(
            prompt_provider=fake_provider,
            reducer=w_reducer,
            get_agent_name=lambda: "agent",
            is_idle=lambda: idle_flag[0],
        )
    )
    try:
        await asyncio.sleep(0.15)
        assert entered_events == ["enter:/warm:True"]
        # Starting a turn (`is_idle() == False`) cleanly exits `keep_warm`!
        idle_flag[0] = False
        await asyncio.sleep(1.15)
        assert entered_events == ["enter:/warm:True", "exit"]
    finally:
        pump_task.cancel()
        with suppress(asyncio.CancelledError):
            await pump_task


@pytest.mark.asyncio
async def test_workbench_syncs_new_transcript_cards_before_their_children_mount() -> None:
    from fast_agent.ui.live.widgets import PeerCardWidget, TranscriptTurnContainer

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    turn = reducer.begin_turn("Review the worker report", agent_name="agent")
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="agent")
    app.disclosure = "detail"

    async with app.run_test(size=(110, 28)) as pilot:
        await pilot.pause()
        turn_container = app.query_one(TranscriptTurnContainer)
        assert turn_container.is_mounted

        reducer.append_mid_turn_input(
            '<hc from="t1k9 w1-tty">w1-tty finished: /tmp/fa-report-w1-tty.md</hc>',
        )
        reducer.append_reasoning("checking worker report")
        reducer.start_sandbox_cell("sbx-race", code="x = 1", agent_name="agent")
        reducer.start_tool_call("read_file", {"path": "a.py"}, tool_use_id="t-race")

        # The first sync mounts the cards; the second refreshes them before Textual
        # has composed their children. Deferred store notifications alone can coalesce.
        turn_container.sync_turn(turn)
        assert not turn_container.query("#peer-header")
        turn_container.sync_turn(turn)

        # The sandbox composes a nested stdout widget. Its first Resize can
        # arrive after the other cards have rendered, even after pilot.pause().
        sandbox = turn_container.query_one(SandboxCellWidget)
        async with asyncio.timeout(3):
            while not sandbox.is_mounted or not sandbox.size.width:
                await pilot.pause()
        await pilot.pause()  # Process the Resize posted by layout.
        peer = turn_container.query_one(PeerCardWidget)
        assert "t1k9 w1-tty" in str(peer.query_one("#peer-header", ChromeStatic).render())
        assert "/tmp/fa-report-w1-tty.md" in str(
            peer.query_one("#peer-body", PayloadStatic).render()
        )
        thought = turn_container.query_one(ReasoningWidget)
        assert "checking worker report" in str(
            thought.query_one("#thought-body", PayloadStatic).render()
        )
        assert "x = 1" in str(sandbox.query_one("#sbx-code", PayloadStatic).render())
        tool = turn_container.query_one(ToolRowWidget)
        assert "a.py" in str(tool.query_one("#tool-header", ChromeStatic).render())


@pytest.mark.asyncio
async def test_workbench_ctrl_l_clears_screen_without_erasing_history() -> None:
    """Ctrl+L clears rendered turns/notices from the workbench viewport while preserving store history."""
    from fast_agent.ui.live.widgets import TranscriptTurnContainer

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("first prompt", agent_name="dev")
    reducer.append_prose("first answer", agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert len(app.query(TranscriptTurnContainer)) == 1

        await pilot.press("ctrl+l")
        await pilot.pause()
        # Viewport is cleared, but underlying turn history is preserved
        assert len(app.query(TranscriptTurnContainer)) == 0
        assert len(store.turns) == 1

        # Subsequent turns appear fresh on the cleared screen
        reducer.begin_turn("second prompt", agent_name="dev")
        reducer.append_prose("second answer", agent_name="dev")
        reducer.finalize_prose(agent_name="dev")
        reducer.end_turn(exit_code=0)
        await pilot.pause()
        containers = list(app.query(TranscriptTurnContainer))
        assert len(containers) == 1
        assert containers[0].turn.turn_id == store.turns[-1].turn_id


@pytest.mark.asyncio
async def test_minimal_rollup_inline_chevron_expand_and_collapse_handles() -> None:
    """Clicking or pressing Enter/left/right on minimal rollup toggles expand/collapse while staying in minimal mode."""
    from fast_agent.ui.live.widgets import (
        ChromeStatic,
        LiveComposer,
        MinimalRollupWidget,
        ReasoningWidget,
        SandboxCellWidget,
        ToolRowWidget,
    )

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Inspect and edit widgets", agent_name="dev")
    reducer.append_reasoning("Checking minimal rollup handles.", agent_name="dev")
    reducer.seal_reasoning(token_count=24)
    reducer.start_tool_call(
        "read", {"path": "src/fast_agent/ui/live/widgets.py"}, tool_use_id="t-1", agent_name="dev"
    )
    reducer.finish_tool_call("t-1", result_text="file contents", duration_ms=150.0)
    reducer.start_sandbox_cell("sbx-1", "print('ok')", agent_name="dev")
    reducer.finish_sandbox_cell(
        "sbx-1", result_text="Script completed in 0.4s\nOutput:\nok", duration_ms=400.0
    )
    reducer.append_prose("Done updating minimal rollup handles.", agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    app.disclosure = "minimal"
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        assert app.disclosure == "minimal"

        rollup_w = app.query_one(MinimalRollupWidget)
        assert rollup_w.display is True
        assert rollup_w.expanded is False
        collapsed_txt = str(rollup_w.query_one("#rollup-lines", ChromeStatic).render())
        assert "▸" in collapsed_txt
        assert all(not w.display for w in app.query(ReasoningWidget))
        assert all(not w.display for w in app.query(ToolRowWidget))
        assert all(not w.display for w in app.query(SandboxCellWidget))

        # 1. Click collapsed chevron rollup -> expands in place while staying in `minimal` disclosure
        await pilot.click(MinimalRollupWidget)
        await pilot.pause()
        assert app.disclosure == "minimal"
        assert rollup_w.display is True
        assert rollup_w.expanded is True
        expanded_txt = str(rollup_w.query_one("#rollup-lines", ChromeStatic).render())
        assert "▾" in expanded_txt
        assert "collapse" in expanded_txt
        assert all(w.display for w in app.query(ReasoningWidget))
        assert all(w.display for w in app.query(ToolRowWidget))
        assert all(w.display for w in app.query(SandboxCellWidget))

        # 2. Click expanded chevron header -> folds cleanly back into collapsed minimal rollup
        await pilot.click(MinimalRollupWidget)
        await pilot.pause()
        assert app.disclosure == "minimal"
        assert rollup_w.expanded is False
        assert app.focused is rollup_w
        assert "▸" in str(rollup_w.query_one("#rollup-lines", ChromeStatic).render())
        assert all(not w.display for w in app.query(ToolRowWidget))
        assert all(not w.display for w in app.query(SandboxCellWidget))

        # 3. Keyboard Enter toggle (expand -> collapse) & arrow/vim keys (`l` / `h`) without leaking to composer
        await pilot.press("enter")
        await pilot.pause()
        assert app.disclosure == "minimal"
        assert rollup_w.expanded is True
        assert app.focused is rollup_w
        assert all(w.display for w in app.query(ToolRowWidget))

        await pilot.press("enter")
        await pilot.pause()
        assert rollup_w.expanded is False
        assert app.focused is rollup_w
        assert all(not w.display for w in app.query(ToolRowWidget))

        await pilot.press("l")
        await pilot.pause()
        assert rollup_w.expanded is True
        await pilot.press("h")
        await pilot.pause()
        assert rollup_w.expanded is False
        assert app.query_one("#live-composer", LiveComposer).text == ""


@pytest.mark.asyncio
async def test_workbench_herdr_prompt_marks_and_tty_control_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WorkbenchApp activates herdr lifecycle on mount, tracks C/D around turns, and wires tty control writer."""
    from fast_agent.integrations import herdr_lifecycle
    from fast_agent.ui import terminal_streams
    from fast_agent.ui.live import workbench_app as wb_mod

    class _FakeTty:
        def __init__(self) -> None:
            self.writes: list[str] = []

        def isatty(self) -> bool:
            return True

        def write(self, data: str) -> int:
            self.writes.append(data)
            return len(data)

        def flush(self) -> None:
            pass

    monkeypatch.setenv("HC_TERMINAL_ID", "t-wb-test")
    monkeypatch.delenv("FAST_AGENT_DISABLE_PROGRAM_STATUS", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)

    fake_tty = _FakeTty()
    reporter = herdr_lifecycle._HerdrLifecycleReporter()
    # Pre-seed resumed session metadata before WorkbenchApp mounts (simulating --resume).
    reporter.report_session_metadata(
        session_id="2612090912-Test",
        title="Resumed session",
        model=None,
        agent_name="dev",
        pinned=False,
        forked_from=None,
        context_usage=None,
        token_usage=None,
    )
    assert reporter._program_status._active is False

    marks: list[str] = []
    orig_report = herdr_lifecycle.report_prompt_mark

    def _spy_report_prompt_mark(code: str) -> None:
        marks.append(code)
        orig_report(code)

    driver_writes: list[str] = []
    orig_use_writer = terminal_streams.use_tty_control_writer

    def _spy_use_writer(writer: Any) -> Any:
        def _wrapped(data: str) -> Any:
            driver_writes.append(data)
            return writer(data)

        return orig_use_writer(_wrapped)

    monkeypatch.setattr(herdr_lifecycle, "_active_reporter", lambda: reporter)
    monkeypatch.setattr(wb_mod, "report_prompt_mark", _spy_report_prompt_mark)
    monkeypatch.setattr(wb_mod, "use_tty_control_writer", _spy_use_writer)

    turn_started = asyncio.Event()
    release_turn = asyncio.Event()

    async def _send(_text: str, _agent: str) -> str:
        turn_started.set()
        await release_turn.wait()
        return "ok"

    class _NonHeadlessWorkbenchApp(WorkbenchApp):
        @property
        def is_headless(self) -> bool:
            return False

    app = _NonHeadlessWorkbenchApp(send_func=_send, default_agent="dev")
    with terminal_streams.use_tty_control_stream(fake_tty):
        assert terminal_streams._ACTIVE_TTY_CONTROL_WRITER is None
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            assert marks == ["A"]
            assert reporter._program_status._active is True
            assert terminal_streams._ACTIVE_TTY_CONTROL_WRITER is not None
            # Mount wired use_tty_control_writer(driver.write), activated ProgramStatusReporter,
            # and flushed idle + app=fast-agent + resumed title through the driver writer.
            mount_osc = "".join(driver_writes)
            assert "app=fast-agent" in mount_osc
            assert "state=idle" in mount_osc
            assert "Resumed session" in mount_osc

            # Start a turn: emits C -> working, then D;0 -> idle on completion.
            driver_writes.clear()
            app._enqueue_or_run("hello world")
            await asyncio.wait_for(turn_started.wait(), timeout=2.0)
            assert marks == ["A", "C"]
            assert any("state=working" in w for w in driver_writes)

            driver_writes.clear()
            release_turn.set()
            await pilot.pause(0.05)
            assert marks == ["A", "C", "D;0"]
            assert any("state=idle" in w for w in driver_writes)

        # Unmount must unwind the tty control writer context cleanly.
        assert terminal_streams._ACTIVE_TTY_CONTROL_WRITER is None


@pytest.mark.asyncio
async def test_workbench_transcript_click_preserves_composer_focus() -> None:
    """Clicking #transcript-scroll in interactive mode must not steal focus from #composer-input."""
    from textual.containers import VerticalScroll

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("hello", agent_name="dev")
    reducer.append_prose("world", agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        inp = app.query_one("#composer-input")
        assert scroll.can_focus is False
        assert app.focused is inp

        await pilot.click("#transcript-scroll")
        await pilot.pause()
        assert app.focused is inp


@pytest.mark.asyncio
async def test_workbench_app_focus_restores_composer_when_unfocused() -> None:
    """AppFocus restores focus to #composer-input when nothing is focused and syncs PTY size."""
    from textual import events

    app = WorkbenchApp(default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        inp = app.query_one("#composer-input")

        sync_calls = 0

        def _fake_sync_pty_size() -> bool:
            nonlocal sync_calls
            sync_calls += 1
            return False

        assert app._driver is not None
        app._driver._sync_pty_size = _fake_sync_pty_size  # ty: ignore[missing-attribute]
        app._last_focused_on_app_blur = None
        app.screen.set_focus(None)
        await pilot.pause()
        assert app.focused is None

        app.post_message(events.AppFocus())
        await pilot.pause()
        assert sync_calls == 1
        assert app.focused is inp


@pytest.mark.asyncio
async def test_hangup_safe_driver_disables_mode_2048_and_resize_avoids_raw_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_HangupSafeLinuxDriver never negotiates Mode 2048, and resize never emits raw ESC[2J."""
    from fast_agent.ui.live.fullscreen import _HANGUP_SAFE_LINUX_DRIVER_CLS

    if _HANGUP_SAFE_LINUX_DRIVER_CLS is not None:
        drv = _HANGUP_SAFE_LINUX_DRIVER_CLS.__new__(_HANGUP_SAFE_LINUX_DRIVER_CLS)
        written: list[str] = []
        drv.write = lambda data: written.append(data)
        drv._query_in_band_window_resize()  # ty: ignore[missing-attribute]
        drv._enable_in_band_window_resize()  # ty: ignore[missing-attribute]
        assert written == ["\x1b[?2048l"]  # Disable inherited reporting; never query or enable.

    # WorkbenchApp must not hook on_resize before App._on_resize, and _after_screen_resized
    # must not write raw ESC[2J outside Textual synchronized output.
    assert "on_resize" not in WorkbenchApp.__dict__

    class _NonHeadlessWorkbenchApp(WorkbenchApp):
        @property
        def is_headless(self) -> bool:
            return False

    app = _NonHeadlessWorkbenchApp(default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        written_on_resize: list[str] = []
        assert app._driver is not None
        orig_write = app._driver.write
        monkeypatch.setattr(
            app._driver,
            "write",
            lambda data: (written_on_resize.append(data), orig_write(data))[1],
        )

        app._after_screen_resized()
        await pilot.pause()
        assert not any("\x1b[2J" in chunk for chunk in written_on_resize)


@pytest.mark.asyncio
async def test_peer_card_minimal_mode_chevron_expand_collapse_and_f3_cycle() -> None:
    """PeerCardWidget renders as a 1-line inline chevron in minimal mode, expands/collapses on click or keys, and switches to pill in calm mode."""
    from fast_agent.ui.live.widgets import (
        ChromeStatic,
        LiveComposer,
        PayloadStatic,
        PeerCardWidget,
    )

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn(
        '<hc from="worker-1">Build summary ready\nAll 42 tests passed\nReport at /tmp/report.md</hc>',
        agent_name="dev",
    )
    reducer.append_prose("Acknowledged worker report.", agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    app.disclosure = "minimal"
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert app.disclosure == "minimal"

        peer_w = app.query_one(PeerCardWidget)
        header_w = peer_w.query_one("#peer-header", ChromeStatic)
        body_w = peer_w.query_one("#peer-body", PayloadStatic)
        elision_w = peer_w.query_one("#peer-elision", ChromeStatic)

        # Starts collapsed as a single-line chevron row in minimal mode
        assert peer_w.disclosure == "minimal"
        assert peer_w.item.expanded is False
        assert body_w.display is False
        assert elision_w.display is False
        collapsed_hdr = str(header_w.render())
        assert "▸" in collapsed_hdr
        assert "hc · worker-1" in collapsed_hdr
        assert "Build summary ready" in collapsed_hdr
        assert "(+2 lines)" in collapsed_hdr

        # Expandable stepping includes short (<= 6 lines) PeerCardWidget in minimal mode
        assert peer_w in app._list_expandable_widgets()

        # Click header -> expands body in place while disclosure stays minimal
        await pilot.click("#peer-header")
        await pilot.pause()
        assert app.disclosure == "minimal"
        assert peer_w.item.expanded is True
        assert body_w.display is True
        assert elision_w.display is False
        expanded_hdr = str(header_w.render())
        assert "▾" in expanded_hdr
        assert "collapse" in expanded_hdr

        # Click header again -> collapses back to 1-line row
        await pilot.click("#peer-header")
        await pilot.pause()
        assert app.disclosure == "minimal"
        assert peer_w.item.expanded is False
        assert body_w.display is False
        assert "▸" in str(header_w.render())

        # Keyboard l / h / Enter expand & collapse without leaking to composer
        peer_w.focus()
        await pilot.pause()
        await pilot.press("l")
        await pilot.pause()
        assert peer_w.item.expanded is True
        assert body_w.display is True

        await pilot.press("h")
        await pilot.pause()
        assert peer_w.item.expanded is False
        assert body_w.display is False

        await pilot.press("enter")
        await pilot.pause()
        assert peer_w.item.expanded is True
        await pilot.press("enter")
        await pilot.pause()
        assert peer_w.item.expanded is False
        assert app.query_one("#live-composer", LiveComposer).text == ""

        # Cycle F3 to `calm` -> switches to inverse pill header + visible body preview
        await pilot.press("f3")
        await pilot.pause()
        assert app.disclosure == "calm"
        assert peer_w.disclosure == "calm"
        assert body_w.display is True
        calm_hdr_render = header_w.render()
        assert "hc · worker-1" in str(calm_hdr_render)
        assert "◈" not in str(calm_hdr_render)
        assert any(getattr(sp.style, "reverse", False) for sp in calm_hdr_render.spans)


@pytest.mark.asyncio
async def test_keyboard_navigation_full_multiturn_tour() -> None:
    """Full multi-turn keyboard navigation tour: Tab/Shift+Tab, arrows/jk, Enter/Space/rl/lh, parent fold, Esc, type-anywhere."""
    from fast_agent.ui.live.widgets import (
        LiveComposer,
        MinimalRollupWidget,
        PeerCardWidget,
        ReasoningWidget,
        SandboxCellWidget,
        ToolRowWidget,
    )

    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    # Turn 1: PeerCard + Reasoning + Tool + Sandbox (rolled into MinimalRollupWidget) + Prose
    reducer.begin_turn(
        '<hc from="worker-a">First worker line 1\nSecond line\nThird line</hc>',
        agent_name="dev",
    )
    reducer.append_reasoning("Thinking about turn 1 steps.", agent_name="dev")
    reducer.seal_reasoning()
    reducer.start_tool_call("search", {"q": "nav"}, tool_use_id="call-1", agent_name="dev")
    reducer.finish_tool_call("call-1", result_text="matched 3 files")
    reducer.start_sandbox_cell("sbx-1", "print('hello')", agent_name="dev")
    reducer.finish_sandbox_cell("sbx-1", result_text="hello\n")
    reducer.append_prose("Turn 1 answer.", agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)

    # Turn 2: PeerCard + Tool (rolled into MinimalRollupWidget) + Prose
    reducer.begin_turn(
        '<hc from="worker-b">Second worker line 1\nSecond line</hc>',
        agent_name="dev",
    )
    reducer.start_tool_call("read_file", {"path": "a.py"}, tool_use_id="call-2", agent_name="dev")
    reducer.finish_tool_call("call-2", result_text="file contents")
    reducer.append_prose("Turn 2 answer.", agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)

    tiers: list[str] = []

    def _cycle_tier() -> str:
        tiers.append("cycled")
        return "service tier: fast"

    app = WorkbenchApp(
        store=store,
        reducer=reducer,
        default_agent="dev",
        on_cycle_service_tier=_cycle_tier,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#live-composer", LiveComposer)
        inp = app.query_one("#composer-input")
        assert app.focused is inp

        expandables = app._list_expandable_widgets()
        peer1, rollup1, reply1, peer2, rollup2, reply2 = expandables
        assert [reply1, reply2] == list(app.query(AssistantProseWidget))
        assert isinstance(peer1, PeerCardWidget)
        assert isinstance(rollup1, MinimalRollupWidget)
        assert isinstance(peer2, PeerCardWidget)
        assert isinstance(rollup2, MinimalRollupWidget)

        # 1. Shift+Up focuses the latest response, one step after its tools.
        await pilot.press("shift+up")
        assert app.focused is reply2
        await pilot.press("tab")
        assert app.focused is rollup2

        # 2. Repeated Tab steps backward through older expandables (no 1-item bounce)
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is peer2

        # 3. Shift+Tab on expandable steps forward toward newer/composer WITHOUT cycling service tier!
        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.focused is rollup2
        assert tiers == []

        await pilot.press("shift+tab")
        assert app.focused is reply2
        await pilot.press("shift+tab")
        assert app.focused is inp
        assert tiers == []

        # Return to peer2 for the rest of the tour.
        await pilot.press("shift+up", "tab")
        await pilot.pause()
        assert app.focused is rollup2
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is peer2

        # 4. k / up steps backward across turns and releases _sticky_bottom
        await pilot.press("k")
        assert app.focused is reply1
        await pilot.press("k")
        await pilot.pause()
        assert app.focused is rollup1
        assert app._sticky_bottom is False

        await pilot.press("up")
        await pilot.pause()
        assert app.focused is peer1

        # 5. j / down steps forward to rollup1, then l expands rollup1
        await pilot.press("j")
        await pilot.pause()
        assert app.focused is rollup1
        assert rollup1.expanded is False

        await pilot.press("l")
        await pilot.pause()
        assert rollup1.expanded is True
        assert app.focused is rollup1

        # 6. Stepping down from expanded rollup1 enters its child widgets in order!
        await pilot.press("down")
        await pilot.pause()
        assert isinstance(app.focused, ReasoningWidget)
        reasoning_w = app.focused

        # Stepping up from first child returns to expanded rollup1 header
        await pilot.press("up")
        await pilot.pause()
        assert app.focused is rollup1

        # Step into ReasoningWidget -> expand/collapse with right/left & enter/space without leaking keys
        await pilot.press("j")
        await pilot.pause()
        assert app.focused is reasoning_w
        assert reasoning_w.item.expanded is False

        await pilot.press("right")
        await pilot.pause()
        assert reasoning_w.item.expanded is True
        assert app.focused is reasoning_w

        await pilot.press("left")
        await pilot.pause()
        assert reasoning_w.item.expanded is False
        assert app.focused is reasoning_w

        # Step to ToolRowWidget -> expand with l, collapse with space
        await pilot.press("j")
        await pilot.pause()
        assert isinstance(app.focused, ToolRowWidget)
        tool_w = app.focused

        await pilot.press("l")
        await pilot.pause()
        assert tool_w.item.expanded is True
        assert app.focused is tool_w

        await pilot.press("space")
        await pilot.pause()
        assert tool_w.item.expanded is False
        assert app.focused is tool_w

        # Step to SandboxCellWidget -> expand with enter, collapse with h
        await pilot.press("down")
        await pilot.pause()
        assert isinstance(app.focused, SandboxCellWidget)
        sbx_w = app.focused
        assert not sbx_w._is_visually_open()

        await pilot.press("enter")
        await pilot.pause()
        assert sbx_w._is_visually_open()
        assert app.focused is sbx_w

        # First h collapses the open SandboxCellWidget
        await pilot.press("h")
        await pilot.pause()
        assert not sbx_w._is_visually_open()
        assert app.focused is sbx_w

        # Second h on now-collapsed child folds the parent MinimalRollupWidget cleanly!
        await pilot.press("h")
        await pilot.pause()
        assert rollup1.expanded is False
        assert app.focused is rollup1

        # No navigation keys leaked into composer!
        assert composer.text == ""

        # 7. Esc from focused expandable returns immediately to composer
        await pilot.press("escape")
        await pilot.pause()
        assert app.focused is inp

        # 8. Type-anywhere auto-focus from focused expandable
        await pilot.press("shift+up", "tab")
        await pilot.pause()
        assert app.focused is rollup2
        await pilot.press("z")
        await pilot.pause()
        assert app.focused is inp
        assert composer.text == "z"


@pytest.mark.asyncio
async def test_mouse_wheel_scrolling_over_child_widgets_releases_sticky_bottom() -> None:
    """MouseScrollUp/Down over child widgets inside #transcript-scroll scrolls and releases _sticky_bottom while composer holds focus."""
    from textual import events
    from textual.containers import VerticalScroll

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for i in range(18):
        reducer.begin_turn(f"question {i}", agent_name="dev")
        reducer.append_prose(f"answer {i}\n" + "detail line\n" * 5, agent_name="dev")
        reducer.finalize_prose(agent_name="dev")
        reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause(0.1)
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        inp = app.query_one("#composer-input")
        assert app.focused is inp
        assert scroll.can_focus is False
        assert scroll.max_scroll_y > 10
        assert app._sticky_bottom is True
        start_y = scroll.scroll_y
        assert start_y >= scroll.max_scroll_y - 0.5

        # Target a child widget inside #transcript-scroll (e.g., PayloadStatic / AssistantProseWidget)
        child_w, _ = app.screen.get_widget_at(20, 8)
        assert app._is_scroll_passthrough_widget(child_w)

        child_w.post_message(
            events.MouseScrollUp(
                child_w,
                x=20,
                y=8,
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
            )
        )
        await pilot.pause(0.05)
        after_up_1 = scroll.scroll_y
        assert after_up_1 < start_y
        assert app._sticky_bottom is False
        assert scroll._anchored is False

        # Must NOT snap back on subsequent store syncs!
        app.sync_from_store()
        await pilot.pause(0.05)
        assert scroll.scroll_y == after_up_1
        assert app._sticky_bottom is False

        # Scrolling over #live-composer (outside #transcript-scroll) also scrolls transcript
        composer_w = app.query_one("#live-composer")
        composer_w.post_message(
            events.MouseScrollUp(
                composer_w,
                x=10,
                y=22,
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
            )
        )
        await pilot.pause(0.05)
        assert scroll.scroll_y < after_up_1
        assert app._sticky_bottom is False

        # Scroll back down to bottom re-engages sticky bottom
        for _ in range(5):
            child_w.post_message(
                events.MouseScrollDown(
                    child_w,
                    x=20,
                    y=8,
                    delta_x=0,
                    delta_y=0,
                    button=0,
                    shift=False,
                    meta=False,
                    ctrl=False,
                )
            )
        await pilot.pause(0.05)
        assert scroll.scroll_y >= scroll.max_scroll_y - 0.5
        assert app._sticky_bottom is True


@pytest.mark.asyncio
async def test_keyboard_scrolling_remote_and_mobile_bindings() -> None:
    """PageUp/PageDown, Ctrl+Up/Ctrl+Down, Ctrl+Home, and Ctrl+End/End scroll transcript reliably."""
    from textual.containers import VerticalScroll

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for i in range(18):
        reducer.begin_turn(f"prompt {i}", agent_name="dev")
        reducer.append_prose(f"reply {i}\n" + "body\n" * 5, agent_name="dev")
        reducer.finalize_prose(agent_name="dev")
        reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause(0.1)
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        assert scroll.max_scroll_y > 20
        bottom_y = scroll.scroll_y

        # Ctrl+Up scrolls up by 4 lines and releases sticky bottom
        await pilot.press("ctrl+up")
        await pilot.pause()
        y_after_ctrl_up = scroll.scroll_y
        assert y_after_ctrl_up == bottom_y - 4
        assert app._sticky_bottom is False

        # PageUp scrolls up a page
        await pilot.press("pageup")
        await pilot.pause()
        y_after_pgup = scroll.scroll_y
        assert y_after_pgup < y_after_ctrl_up

        # Ctrl+Down scrolls down by 4 lines
        await pilot.press("ctrl+down")
        await pilot.pause()
        assert scroll.scroll_y == y_after_pgup + 4

        # PageDown scrolls down a page
        await pilot.press("pagedown")
        await pilot.pause()
        assert scroll.scroll_y > y_after_pgup + 4

        # Ctrl+Home jumps to top
        await pilot.press("ctrl+home")
        await pilot.pause()
        assert scroll.scroll_y == 0
        assert app._sticky_bottom is False

        # Ctrl+End returns to live bottom and restores sticky bottom
        await pilot.press("ctrl+end")
        await pilot.pause(0.05)
        assert scroll.scroll_y >= scroll.max_scroll_y - 0.5
        assert app._sticky_bottom is True


@pytest.mark.asyncio
async def test_late_tick_during_active_turn_shutdown() -> None:
    class LateTickWorkbench(WorkbenchApp):
        late_tick_completed = False

        def on_unmount(self) -> None:
            # Deliver the tick after Textual drops the screen but before Workbench cleanup.
            assert not self.screen_stack
            self._on_tick()
            self.late_tick_completed = True

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    app = LateTickWorkbench(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test() as pilot:
        reducer.begin_turn("still running", agent_name="dev")
        await pilot.pause()

    assert app.late_tick_completed


@pytest.mark.asyncio
async def test_idle_external_wake_refreshes_at_1hz(monkeypatch: pytest.MonkeyPatch) -> None:
    """When idle with external_wake_active=True, _on_tick refreshes header/status bar at 1 Hz (not 10 Hz)."""
    import fast_agent.ui.live.workbench_app as wb_mod

    store = SessionActivityStore()
    store.world.phase = "idle"
    store.world.external_wake_active = True
    store.world.external_wake_summary = "waiting on worker-1"
    reducer = ActivityReducer(store)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        refresh_calls = 0
        orig_refresh = app._refresh_header_and_phase

        def _counting_refresh() -> None:
            nonlocal refresh_calls
            refresh_calls += 1
            orig_refresh()

        monkeypatch.setattr(app, "_refresh_header_and_phase", _counting_refresh)
        app._last_wake_refresh_sec = -1

        fake_now = [100.0]
        monkeypatch.setattr(wb_mod.time, "monotonic", lambda: fake_now[0])

        # Multiple 10 Hz ticks within second 100 -> only 1 refresh
        for t in (100.0, 100.1, 100.2, 100.5, 100.9):
            fake_now[0] = t
            app._on_tick()
        assert refresh_calls == 1

        # Next second 101 -> 2nd refresh
        for t in (101.0, 101.4, 101.8):
            fake_now[0] = t
            app._on_tick()
        assert refresh_calls == 2

        # Next second 102 -> 3rd refresh
        fake_now[0] = 102.0
        app._on_tick()
        assert refresh_calls == 3

        # When external_wake_active becomes False -> no idle refreshes
        store.world.external_wake_active = False
        fake_now[0] = 103.0
        app._on_tick()
        assert refresh_calls == 3


@pytest.mark.asyncio
async def test_fallback_wheel_routing_outside_transcript_no_double_scroll_and_inspector_isolated() -> (
    None
):
    """Fallback wheel routing handles Screen/#keybar/out-of-bounds SGR coords without double-scrolling or hijacking #inspector-panel."""
    from textual import events
    from textual.containers import VerticalScroll

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for i in range(18):
        reducer.begin_turn(f"question {i}", agent_name="dev")
        reducer.append_prose(f"answer {i}\n" + "detail line\n" * 5, agent_name="dev")
        reducer.finalize_prose(agent_name="dev")
        reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause(0.1)
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        inp = app.query_one("#composer-input")
        step = float(getattr(app, "scroll_sensitivity_y", 3) or 3)
        assert scroll.max_scroll_y > 20
        assert app.focused is inp

        # 1. Direct wheel scroll over #transcript-scroll scrolls once (step), never double-scrolls (2*step)
        y0 = scroll.scroll_y
        scroll.post_message(
            events.MouseScrollUp(
                scroll,
                x=10,
                y=5,
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
            )
        )
        await pilot.pause(0.05)
        y1 = scroll.scroll_y
        assert y0 - y1 == pytest.approx(step)

        # 2. Wheel scroll on #keybar routes to #transcript-scroll
        keybar = app.query_one("#keybar")
        keybar.post_message(
            events.MouseScrollUp(
                keybar,
                x=5,
                y=0,
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
            )
        )
        await pilot.pause(0.05)
        y2 = scroll.scroll_y
        assert y1 - y2 == pytest.approx(step)

        # 3. Wheel scroll on Screen routes to #transcript-scroll
        app.screen.post_message(
            events.MouseScrollUp(
                app.screen,
                x=0,
                y=0,
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
            )
        )
        await pilot.pause(0.05)
        y3 = scroll.scroll_y
        assert y2 - y3 == pytest.approx(step)

        # 4. Out-of-bounds pre-resize SGR wheel coords posted to App still scroll transcript & keep focus
        app.post_message(
            events.MouseScrollUp(
                None,
                x=220,
                y=60,
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
            )
        )
        await pilot.pause(0.05)
        y4 = scroll.scroll_y
        assert y3 - y4 == pytest.approx(step)
        assert app.focused is inp

        # Out-of-bounds MouseScrollDown also scrolls back down
        app.post_message(
            events.MouseScrollDown(
                None,
                x=220,
                y=60,
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
            )
        )
        await pilot.pause(0.05)
        assert scroll.scroll_y - y4 == pytest.approx(step)
        assert app.focused is inp

        # 5. Scrolling over #inspector-panel does NOT scroll #transcript-scroll
        await pilot.press("f4")
        await pilot.pause(0.05)
        inspector = app.query_one("#inspector-panel")
        y_before_inspector = scroll.scroll_y
        inspector.post_message(
            events.MouseScrollUp(
                inspector,
                x=5,
                y=5,
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
            )
        )
        inspector.post_message(
            events.MouseScrollDown(
                inspector,
                x=5,
                y=5,
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
            )
        )
        await pilot.pause(0.05)
        assert scroll.scroll_y == pytest.approx(y_before_inspector)


def test_hangup_safe_driver_disables_focus_reporting_only_in_herdr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_HangupSafeLinuxDriver emits ESC[?1004l on start/resume when HC_TERMINAL_ID is set, and skips it when unset."""
    from textual.drivers.linux_driver import LinuxDriver

    from fast_agent.ui.live.fullscreen import _HANGUP_SAFE_LINUX_DRIVER_CLS

    if _HANGUP_SAFE_LINUX_DRIVER_CLS is None:
        pytest.skip("_HangupSafeLinuxDriver is unavailable on this platform")

    monkeypatch.setattr(LinuxDriver, "start_application_mode", lambda self: None)
    monkeypatch.setattr(LinuxDriver, "resume_application_mode", lambda self: None)

    def _make_driver() -> tuple[Any, list[str]]:
        drv = _HANGUP_SAFE_LINUX_DRIVER_CLS.__new__(_HANGUP_SAFE_LINUX_DRIVER_CLS)
        written: list[str] = []
        drv._hung_up = False  # ty: ignore[missing-attribute]
        drv._suspended = False  # ty: ignore[missing-attribute]
        drv._loop = None  # ty: ignore[invalid-assignment]
        drv._last_pty_size = None  # ty: ignore[missing-attribute]
        drv._writer_thread = None  # ty: ignore[missing-attribute]
        drv.write = lambda data: written.append(data)
        drv.flush = lambda: None
        drv._get_terminal_size = lambda: (100, 30)  # ty: ignore[missing-attribute]
        drv._sync_pty_size = lambda: False  # ty: ignore[missing-attribute]
        return drv, written

    monkeypatch.setenv("HC_TERMINAL_ID", "t999")
    drv_herdr, written_herdr = _make_driver()
    drv_herdr.start_application_mode()
    assert "[?1004l" in written_herdr
    written_herdr.clear()
    drv_herdr.resume_application_mode()
    assert "[?1004l" in written_herdr

    monkeypatch.delenv("HC_TERMINAL_ID", raising=False)
    drv_plain, written_plain = _make_driver()
    drv_plain.start_application_mode()
    assert "[?1004l" not in written_plain
    drv_plain.resume_application_mode()
    assert "[?1004l" not in written_plain


@pytest.mark.asyncio
async def test_tab_keeps_short_live_transcript_in_place() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Inspect file")
    reducer.start_tool_call("read", {"path": "example.py"}, tool_use_id="call-1")
    reducer.finish_tool_call("call-1", result_text="ok")
    reducer.append_prose("Still working...")

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.pause()
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        card = app.query_one(widgets.MinimalRollupWidget)
        assert scroll.max_scroll_y == 0
        row = card.region.y
        assert row > scroll.region.y + scroll.region.height // 2

        await pilot.press("tab")
        assert app.focused is app.query_one(AssistantProseWidget)
        assert card.region.y == row
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is card
        assert card.region.y == row
        assert not app.query_one("#live-badge").display

        await pilot.press("escape")
        await pilot.pause()
        assert app.focused is app.query_one("#composer-input")
        assert card.region.y == row


@pytest.mark.asyncio
async def test_tab_enters_transcript_at_lowest_visible_card_after_scrolling() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for i in range(10):
        reducer.begin_turn(f"Inspect file {i}")
        reducer.start_tool_call("read", {"path": f"{i}.py"}, tool_use_id=f"call-{i}")
        reducer.finish_tool_call(f"call-{i}", result_text="ok")
        reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    app.disclosure = "calm"
    async with app.run_test(size=(100, 18)) as pilot:
        await pilot.pause()
        await pilot.press("pageup")
        await pilot.pause()
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        cards = list(app.query(ToolRowWidget))
        visible = [card for card in cards if scroll.region.overlaps(card.region)]
        assert len(visible) >= 2 and visible[-1] is not cards[-1]
        position = scroll.scroll_y

        await pilot.press("tab")
        assert app.focused is visible[-1]
        assert scroll.scroll_y == position
        await pilot.press("tab")
        assert app.focused is visible[-2]
        await pilot.press("escape")
        assert scroll.scroll_y == position


@pytest.mark.asyncio
async def test_tab_in_scrolled_prose_focuses_reply_before_preceding_card() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for i in range(2):
        reducer.begin_turn(f"Check {i}")
        reducer.start_tool_call("read", {"path": f"{i}.py"}, tool_use_id=f"call-{i}")
        reducer.finish_tool_call(f"call-{i}", result_text="ok")
        if i == 0:
            reducer.append_prose("\n".join(f"Answer line {j}" for j in range(50)))
            reducer.finalize_prose()
        reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test(size=(100, 18)) as pilot:
        await pilot.pause()
        await pilot.press("pageup")
        await pilot.pause()
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        earlier, later = app.query(widgets.MinimalRollupWidget)
        assert earlier.region.bottom <= scroll.region.y
        assert later.region.y >= scroll.region.bottom

        position = scroll.scroll_y
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is app.query_one(AssistantProseWidget)
        assert scroll.scroll_y == position
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is earlier
        assert scroll.region.overlaps(earlier.region)


@pytest.mark.asyncio
async def test_tab_from_composer_on_long_reply_releases_sticky_bottom_and_stays_scrolled_up() -> (
    None
):
    """Tab from empty composer onto an off-screen expandable releases _sticky_bottom and stays scrolled up."""
    from textual.containers import VerticalScroll

    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    reducer.begin_turn("Inspect logs", agent_name="dev")
    reducer.start_tool_call(
        "read_file", {"path": "app.log"}, tool_use_id="call-1", agent_name="dev"
    )
    reducer.finish_tool_call("call-1", result_text="ok")
    long_reply = "\n".join(f"Answer line {i}: detailed explanation content." for i in range(60))
    reducer.append_prose(long_reply, agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        assert scroll.max_scroll_y > 0
        assert app._sticky_bottom is True

        await pilot.press("shift+up")
        await pilot.pause()

        expandables = app._list_expandable_widgets()
        assert len(expandables) >= 1
        assert app.focused is expandables[-1]
        assert app._sticky_bottom is False
        assert app.focused is app.query_one(AssistantProseWidget)
        assert scroll.scroll_y == scroll.max_scroll_y
        await pilot.press("up")
        await pilot.pause()
        assert app.focused is app.query_one(widgets.MinimalRollupWidget)

        scrolled_y = scroll.scroll_y
        assert scrolled_y < scroll.max_scroll_y
        app._scroll_to_bottom_if_sticky()
        await pilot.pause()
        assert scroll.scroll_y == pytest.approx(scrolled_y)


@pytest.mark.asyncio
async def test_tab_walks_all_expandables_shift_tab_steps_forward_and_unfocused_tab_focuses_latest() -> (
    None
):
    """Tab walks to older blocks, Shift+Tab returns to the composer."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    for idx in range(1, 4):
        reducer.begin_turn(f"Turn {idx}", agent_name="dev")
        reducer.start_tool_call(
            "search", {"q": f"q{idx}"}, tool_use_id=f"c-{idx}", agent_name="dev"
        )
        reducer.finish_tool_call(f"c-{idx}", result_text=f"res {idx}")
        reducer.append_prose(f"Reply {idx}.", agent_name="dev")
        reducer.finalize_prose(agent_name="dev")
        reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        inp = app.query_one("#composer-input")
        cards = app.query(widgets.MinimalRollupWidget)
        replies = app.query(AssistantProseWidget)
        order = [w for pair in zip(cards, replies, strict=True) for w in pair]
        assert len(order) == 6
        assert app.focused is inp
        await pilot.press("shift+up")
        assert app.focused is order[-1]

        for block in reversed(order[:-1]):
            await pilot.press("tab")
            assert app.focused is block
        await pilot.press("tab")
        assert app.focused is order[0]  # clamp at the oldest block
        for block in order[1:]:
            await pilot.press("shift+tab")
            assert app.focused is block
        await pilot.press("shift+tab")
        assert app.focused is inp

        app.set_focus(None)
        await pilot.pause()
        assert app.focused is None
        await pilot.press("tab")
        assert app.focused is order[-1]


@pytest.mark.asyncio
async def test_shift_arrows_browse_and_return_to_draft_during_streaming() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Check status", agent_name="dev")
    reducer.start_tool_call("status", {}, tool_use_id="c-1", agent_name="dev")
    reducer.finish_tool_call("c-1", result_text="clean")
    reducer.append_prose("All clean.", agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)
    reducer.begin_turn("Check again", agent_name="dev")

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        inp = app.query_one("#composer-input", TextArea)
        app.set_buffer_with_caret("keep this draft", 4)
        await pilot.press("shift+up")
        assert app.focused is app.query_one(AssistantProseWidget)
        await pilot.press("shift+up")
        card = app.query_one(widgets.MinimalRollupWidget)
        assert app.focused is card
        await pilot.press("shift+up")
        assert app.focused is card  # No wrap at the top.
        reducer.append_prose(" Still checking.", agent_name="dev")
        app.sync_from_store()
        await pilot.press("shift+down")
        assert app.focused is inp
        assert app.get_buffer() == "keep this draft"
        assert app.get_caret() == 4
        assert app.is_turn_active
        assert app._sticky_bottom


@pytest.mark.asyncio
@pytest.mark.parametrize("term", ["xterm-256color", "dumb"])
async def test_composer_prompt_dimmed_and_nav_hint_shown_when_tabbed_outside_prompt(
    monkeypatch: pytest.MonkeyPatch, term: str
) -> None:
    """Navigation dims the prompt and shows local hints until Esc or typing restores it."""
    from fast_agent.ui.live.widgets import LiveComposer

    monkeypatch.setenv("TERM", term)
    back = "Shift+Down prompt" if term == "dumb" else "⇧↓ prompt"

    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    reducer.begin_turn("Check status", agent_name="dev")
    reducer.start_tool_call("status", {}, tool_use_id="c-1", agent_name="dev")
    reducer.finish_tool_call("c-1", result_text="clean")
    reducer.append_prose("All clean.", agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#live-composer", LiveComposer)
        inp = app.query_one("#composer-input", TextArea)
        assert app.focused is inp

        # Normal focused prompt: bright role.user_strong style, empty placeholder
        idle_prompt = composer._render_prompt()
        assert "blue" in str(idle_prompt.style)
        assert inp.placeholder == ""

        # Shift+Up out to expandable -> dimmed/grey prompt + navigation hint placeholder
        await pilot.press("shift+up")
        await pilot.pause()
        assert app.focused is app._list_expandable_widgets()[-1]

        nav_prompt = composer._render_prompt()
        assert "bright_black" in str(nav_prompt.style) or "dim" in str(nav_prompt.style)
        assert "blue" not in str(nav_prompt.style)
        assert "navigate" in inp.placeholder and "c copy" in inp.placeholder
        assert back in inp.placeholder
        assert str(inp.placeholder).isascii() == (term == "dumb")
        await pilot.press("up")
        assert "toggle" in inp.placeholder and "c copy" not in inp.placeholder
        assert back in inp.placeholder

        # Esc returns to #composer-input and restores normal prompt + empty placeholder
        await pilot.press("escape")
        await pilot.pause()
        assert app.focused is inp
        restored_prompt = composer._render_prompt()
        assert "blue" in str(restored_prompt.style)
        assert inp.placeholder == ""

        # Shift+Up out again, then type-anywhere auto-focus restores normal prompt + clears nav hint
        await pilot.press("shift+up")
        await pilot.pause()
        assert back in inp.placeholder

        await pilot.press("x")
        await pilot.pause()
        assert app.focused is inp
        assert composer.text == "x"
        assert "blue" in str(composer._render_prompt().style)
        assert inp.placeholder == ""


@pytest.mark.asyncio
async def test_bottom_status_rows_return_focus_without_changing_draft() -> None:
    from fast_agent.ui.live.model import QueuedInputMessage

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Check status", agent_name="dev")
    reducer.start_tool_call("status", {}, tool_use_id="c-1", agent_name="dev")
    store.queued_inputs.append(QueuedInputMessage("q", "user", None, "next task"))
    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test(size=(100, 30)) as pilot:
        app.set_buffer_with_caret("keep this draft", 3)
        inp = app.query_one("#composer-input", TextArea)
        for row in (
            "#keybar",
            "#queued-bar",
            "#composer-rule",
            "#live-composer",
            "#composer-prompt",
        ):
            await pilot.press("shift+up")
            assert app.focused is not inp
            await pilot.click(row, offset=(0 if row == "#composer-prompt" else 95, 0))
            assert app.focused is inp
            assert app.get_buffer() == "keep this draft"
            assert app.get_caret() == 3


@pytest.mark.asyncio
async def test_keystroke_perf_o1_open_sheet_and_no_redundant_header_refreshes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keystrokes keep _open_sheet() O(1) without DOM queries and avoid redundant header/layout/completion work."""
    from fast_agent.ui.live.sheet_host import TextSheet
    from fast_agent.ui.live.widgets import LiveComposer

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#live-composer", LiveComposer)

        query_calls: list[Any] = []
        orig_query = app.query

        def tracked_query(*args: Any, **kwargs: Any) -> Any:
            query_calls.append(args)
            return orig_query(*args, **kwargs)

        refresh_calls = 0
        orig_refresh = app._refresh_header_and_phase

        def tracked_refresh() -> None:
            nonlocal refresh_calls
            refresh_calls += 1
            orig_refresh()

        layout_calls = 0
        orig_layout = app.screen._refresh_layout

        def tracked_layout(*args: Any, **kwargs: Any) -> Any:
            nonlocal layout_calls
            layout_calls += 1
            return orig_layout(*args, **kwargs)

        comp_query_calls = 0
        orig_comp_query = composer._completion_adapter.query

        def tracked_comp_query(*args: Any, **kwargs: Any) -> Any:
            nonlocal comp_query_calls
            comp_query_calls += 1
            return orig_comp_query(*args, **kwargs)

        monkeypatch.setattr(app, "query", tracked_query)
        monkeypatch.setattr(app, "_refresh_header_and_phase", tracked_refresh)
        monkeypatch.setattr(app.screen, "_refresh_layout", tracked_layout)
        monkeypatch.setattr(composer._completion_adapter, "query", tracked_comp_query)

        # Type 10 ordinary characters on a single line
        await pilot.press(*list("helloworld"))
        await pilot.pause()

        assert composer.text == "helloworld"
        # _open_sheet() must not call app.query(...) on keystrokes
        assert query_calls == []
        # Only the initial empty -> non-empty transition refreshes header/phase
        assert refresh_calls == 1
        # Single-line ordinary typing must not trigger full screen layout reflows
        assert layout_calls == 0
        # Ordinary text without completion triggers skips CompletionAdapter.query()
        assert comp_query_calls == 0

        # Delete 9 characters (still non-empty -> 0 additional header refreshes)
        await pilot.press(*(["backspace"] * 9))
        await pilot.pause()
        assert composer.text == "h"
        assert refresh_calls == 1
        assert query_calls == []
        assert layout_calls == 0
        assert comp_query_calls == 0

        # Delete the final character (non-empty -> empty transition -> 1 refresh)
        await pilot.press("backspace")
        await pilot.pause()
        assert composer.text == ""
        assert refresh_calls == 2
        assert query_calls == []
        assert layout_calls == 0

        # Typing a completion trigger ("/") still invokes CompletionAdapter.query()
        await pilot.press("/")
        await pilot.pause()
        assert comp_query_calls >= 1
        await pilot.press("backspace")
        await pilot.pause()

        # Verify _open_sheet() still tracks mounted sheets in O(1) without calling app.query()
        assert app._open_sheet() is None
        sheet_task = asyncio.create_task(app.run_sheet(TextSheet("Name", default="alpha")))
        await pilot.pause()
        opened = app._open_sheet()
        assert isinstance(opened, sheets.WorkbenchSheetWidget)
        assert query_calls == []

        await pilot.press("escape")
        await pilot.pause()
        assert await sheet_task is None
        assert app._open_sheet() is None
        assert query_calls == []


@pytest.mark.asyncio
async def test_live_badge_scroll_up_while_busy_causes_zero_reflows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A2: #live-badge text is static from compose(); scrolling up while busy causes 0 reflows."""
    # The screen-wide layout counter also sees unrelated streaming cursor blinks.
    monkeypatch.setattr(widgets, "_flashing_cursor_visible", lambda: True)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for idx in range(12):
        reducer.begin_turn(f"Prompt {idx}", agent_name="assistant")
        reducer.append_prose(f"Answer line {idx}\n" * 4)
        reducer.end_turn()
    # Active busy turn
    reducer.begin_turn("Active prompt", agent_name="assistant")
    reducer.append_prose("Streaming response...")
    assert store.world.phase != "idle"

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="assistant")
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        badge = app.query_one("#live-badge", ChromeStatic)

        assert scroll.max_scroll_y > 10
        assert badge.display is False
        assert "↓ live · End" in str(badge.render())

        # First upward scroll shows the badge (single display transition); let the
        # 60Hz compositor flush its initial display-toggle layout before tracking.
        assert app._scroll_transcript_by(-3.0) is True
        await pilot.pause(0.05)
        if app.screen._layout_required:
            app.screen._refresh_layout()
        assert badge.display is True
        assert app._sticky_bottom is False

        # Track badge.update() and screen layout reflows on subsequent scroll steps + ticks
        badge_updates = 0
        orig_badge_update = badge.update

        def tracked_badge_update(*args: Any, **kwargs: Any) -> Any:
            nonlocal badge_updates
            badge_updates += 1
            return orig_badge_update(*args, **kwargs)

        full_layout_calls = 0
        orig_layout = app.screen._refresh_layout

        def tracked_layout(*args: Any, **kwargs: Any) -> Any:
            nonlocal full_layout_calls
            if not kwargs.get("scroll", False):
                full_layout_calls += 1
            return orig_layout(*args, **kwargs)

        monkeypatch.setattr(badge, "update", tracked_badge_update)
        monkeypatch.setattr(app.screen, "_refresh_layout", tracked_layout)

        for _ in range(5):
            assert app._scroll_transcript_by(-3.0) is True
        app._refresh_header_and_phase()
        assert app.screen._layout_required is False
        await pilot.pause()

        assert badge.display is True
        assert badge_updates == 0
        assert full_layout_calls == 0

        # Returning to live hides the badge cleanly without calling badge.update()
        app.action_scroll_to_live()
        await pilot.pause()
        assert badge.display is False
        assert badge_updates == 0


@pytest.mark.asyncio
async def test_store_notifications_coalesce_via_frame_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A4: rapid store notifications coalesce through FrameScheduler and flush cleanly."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Stream me", agent_name="assistant")

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="assistant")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        sync_calls = 0
        orig_sync = app.sync_from_store

        def tracked_sync() -> None:
            nonlocal sync_calls
            sync_calls += 1
            orig_sync()

        monkeypatch.setattr(app, "sync_from_store", tracked_sync)

        # Prime the scheduler's last_flush_at so the burst falls inside the 33 ms budget
        reducer.append_prose("seed ")
        await asyncio.sleep(0.05)
        await pilot.pause()
        assert sync_calls == 1
        assert app._sync_scheduler.is_dirty is False

        # Rapid burst of 25 streaming deltas must NOT sync synchronously on every notification
        sync_calls = 0
        for i in range(25):
            reducer.append_prose(f"tok{i} ")

        assert sync_calls == 0
        assert app._sync_scheduler.is_dirty is True

        # After one scheduler interval, all 25 deltas coalesce into a single sync
        await asyncio.sleep(0.06)
        await pilot.pause()
        assert sync_calls == 1
        assert app._sync_scheduler.is_dirty is False
        active_turn = store.active_turn
        assert active_turn is not None
        prose_items = [it for it in active_turn.items if isinstance(it, AssistantProseItem)]
        assert prose_items and "tok24" in prose_items[-1].markdown_text

        # User-initiated view change flushes pending dirty state immediately
        sync_calls = 0
        reducer.append_prose("final-chunk")
        assert app._sync_scheduler.is_dirty is True
        app.action_toggle_disclosure()
        assert app._sync_scheduler.is_dirty is False
        assert sync_calls == 1


@pytest.mark.asyncio
async def test_window_sync_before_banner_mount_finishes() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for idx in range(3):
        reducer.begin_turn(f"Prompt {idx}")
        reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        # No yield between syncs: Textual has registered the banner but not mounted it yet.
        app._dom_window_turns = 2
        app.sync_from_store()
        app._dom_window_turns = 1
        store.notify()
        app._on_tick()
        await pilot.pause()

        (banner,) = app.query(workbench_app.EarlierTurnsBanner)
        assert banner.hidden_count == 2
        assert len(app.query(widgets.TranscriptTurnContainer)) == 1


@pytest.mark.asyncio
async def test_window_shrink_expand_shrink_in_one_frame() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for idx in range(3):
        reducer.begin_turn(f"Prompt {idx}")
        reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        app._dom_window_turns = 1
        app.sync_from_store()
        app.action_load_earlier_turns()
        app._dom_window_turns = 2
        app.sync_from_store()
        await pilot.pause()

        (banner,) = app.query(workbench_app.EarlierTurnsBanner)
        assert banner.hidden_count == 1
        assert [c.turn for c in app.query(widgets.TranscriptTurnContainer)] == store.turns[1:]


@pytest.mark.asyncio
async def test_rapid_disclosure_changes_keep_one_rollup() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Check")
    reducer.start_tool_call("read", {"path": "example"}, tool_use_id="t-1")
    reducer.finish_tool_call("t-1", result_text="ok")
    reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test() as pilot:
        assert len(app.query(widgets.MinimalRollupWidget)) == 1
        app.set_disclosure("calm")
        app.set_disclosure("minimal")
        await pilot.pause()

        (rollup,) = app.query(widgets.MinimalRollupWidget)
        assert rollup.display
        assert not app.query_one(ToolRowWidget).display


@pytest.mark.asyncio
async def test_rapid_startup_and_same_turn_updates_keep_one_container_and_stable_focus() -> None:
    """Rapid startup plus repeated updates for the same turn keep one container and stable focus."""
    store = SessionActivityStore()
    store.world.model = "example-model"
    reducer = ActivityReducer(store)
    turn = reducer.begin_turn("Inspect status", agent_name="assistant")

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="assistant")
    async with app.run_test(size=(100, 30)) as pilot:
        focused_before = app.focused
        assert focused_before is not None
        assert focused_before.id == "composer-input"

        # Two rapid same-turn updates before Textual finishes initial mount/layout.
        reducer.append_prose("First chunk. ")
        app.sync_from_store()
        reducer.append_prose("Second chunk.")
        app.sync_from_store()
        await pilot.pause()

        (container,) = app.query(widgets.TranscriptTurnContainer)
        assert container.turn is turn
        assert container.model_label == "example-model"
        prose = container.query_one(widgets.AssistantProseWidget)
        assert prose.item.markdown_text == "First chunk. Second chunk."
        assert app.focused is focused_before


@pytest.mark.asyncio
async def test_replacing_a_middle_turn_preserves_order_and_first_visible_model_label() -> None:
    from dataclasses import replace

    store = SessionActivityStore()
    store.world.model = "example-model"
    reducer = ActivityReducer(store)
    for prompt in ("First", "Second", "Third"):
        reducer.begin_turn(prompt, agent_name="assistant")
        reducer.append_prose(f"Answer to {prompt}")
        reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="assistant")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        first, second, third = app.query(widgets.TranscriptTurnContainer)
        assert first.model_label == "example-model"
        assert second.model_label is None

        # Reusing the ID must not reuse a widget bound to the previous object.
        replacement = replace(store.turns[1])
        store.turns[1] = replacement
        app.sync_from_store()
        await pilot.pause()

        before, middle, after = app.query(widgets.TranscriptTurnContainer)
        assert before is first
        assert middle is not second
        assert middle.turn is replacement
        assert after is third

        store.turns.pop(0)
        app.sync_from_store()
        await pilot.pause()

        promoted, last = app.query(widgets.TranscriptTurnContainer)
        assert promoted is middle
        assert promoted.model_label == "example-model"
        assert last is third


@pytest.mark.asyncio
async def test_dom_windowing_60_turns_banner_expand_and_copy() -> None:
    """Option 1: 60-turn session mounts windowed subset behind EarlierTurnsBanner, lossless store."""
    store = SessionActivityStore()
    store.world.model = "claude-sonnet-4-6"
    reducer = ActivityReducer(store)
    for idx in range(60):
        reducer.begin_turn(f"Prompt {idx}", agent_name="assistant")
        reducer.append_prose(f"Answer {idx}")
        reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="assistant")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        # Store remains 100% lossless
        assert len(app.store.turns) == 60

        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        children = list(scroll.children)
        assert isinstance(children[0], workbench_app.EarlierTurnsBanner)
        banner = children[0]
        assert banner.id == "earlier-turns-banner"
        assert banner.hidden_count == 20
        assert "↑ Show earlier 20 turns (Enter/click)" in str(banner.render())

        mounted_turns = [c for c in children if isinstance(c, widgets.TranscriptTurnContainer)]
        assert len(mounted_turns) == WorkbenchApp.DEFAULT_DOM_WINDOW_TURNS == 40
        expected_initial_ids = [t.turn_id for t in store.turns[20:]]
        assert [c.turn.turn_id for c in mounted_turns] == expected_initial_ids
        # Window index 0 is store index 20, so model_label must NOT be attached there
        assert mounted_turns[0].model_label is None

        # Keep references to already-mounted sealed containers to prove they are preserved
        preserved_containers = {c.turn.turn_id: c for c in mounted_turns}

        # Copy latest reads store.turns and works while windowed
        app.action_copy_latest()
        assert app.last_copied_text == "Answer 59"

        # EarlierTurnsBanner is reachable in expandable navigation and Ctrl+Home scrolls to it
        expandables = app._list_expandable_widgets()
        assert expandables and expandables[0] is banner
        app.action_scroll_transcript_top()
        await pilot.pause()
        assert scroll.scroll_y == 0

        # Activating banner via Enter loads earlier turns in strict chronological order
        banner.focus()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

        # Banner is removed once all 60 turns are visible
        assert app.query("#earlier-turns-banner").results() is not None
        assert len(app.query("#earlier-turns-banner")) == 0

        all_children = list(scroll.children)
        all_mounted_turns = [
            c for c in all_children if isinstance(c, widgets.TranscriptTurnContainer)
        ]
        assert len(all_mounted_turns) == 60
        assert [c.turn.turn_id for c in all_mounted_turns] == [t.turn_id for t in store.turns]
        # Turn 0 now has the model label; previously mounted sealed turns were NOT recreated
        assert all_mounted_turns[0].model_label == "claude-sonnet-4-6"
        for c in all_mounted_turns[20:]:
            assert c is preserved_containers[c.turn.turn_id]

        # Copy latest continues to work after expanding the window
        app.action_copy_latest()
        assert app.last_copied_text == "Answer 59"


@pytest.mark.asyncio
async def test_dom_windowing_node_budget_and_active_turn_always_included() -> None:
    """Node-budget cap limits heavy turns while always keeping at least 1 turn and active turn."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for idx in range(10):
        turn = reducer.begin_turn(f"Heavy {idx}", agent_name="assistant")
        for tool_idx in range(10):
            turn.items.append(
                ToolRowItem(
                    item_id=f"tool-{idx}-{tool_idx}",
                    turn_id=turn.turn_id,
                    tool_name="read_file",
                    state="completed",
                )
            )
        reducer.append_prose(f"Done {idx}")
        reducer.end_turn()
    active = reducer.begin_turn("Active heavy", agent_name="assistant")
    reducer.append_prose("Still streaming...")

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="assistant")
    # Small node budget so node limit triggers well before 40 turns
    app._dom_window_nodes = 120
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        mounted_turns = [
            c for c in scroll.children if isinstance(c, widgets.TranscriptTurnContainer)
        ]
        assert 1 <= len(mounted_turns) < len(store.turns)
        assert mounted_turns[-1].turn.turn_id == active.turn_id

        banner = app.query_one("#earlier-turns-banner", workbench_app.EarlierTurnsBanner)
        assert banner.hidden_count == len(store.turns) - len(mounted_turns)

        # Clicking the banner also triggers action_load_earlier_turns()
        await pilot.click("#earlier-turns-banner")
        await pilot.pause()
        expanded_turns = [
            c for c in scroll.children if isinstance(c, widgets.TranscriptTurnContainer)
        ]
        assert len(expanded_turns) == len(store.turns)
        assert [c.turn.turn_id for c in expanded_turns] == [t.turn_id for t in store.turns]


@pytest.mark.asyncio
async def test_ctrl_y_copies_assistant_message_not_post_turn_plugin_text() -> None:
    """Ctrl+Y copies the assistant response rather than post-user-turn cost/performance plugin lines."""
    from fast_agent.ui.live.display_adapter import LiveDisplay
    from fast_agent.ui.live.stream_session import StreamSession

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store=store, reducer=reducer)

    reducer.begin_turn("Summarize the architecture", agent_name="assistant")
    reducer.finalize_prose("Here is the clean architecture summary.", agent_name="assistant")
    # Post-user-turn cost/performance plugin and auxiliary rich status blocks run after prose:
    display.show_plugin_post_user_turn(
        "[dim]cost $0.014 · 74.2 tok/s · cache 96% · ttft 420ms[/dim]"
    )
    display.attach_assistant_footer_chips(["web_search ×2"], agent_name="assistant")
    reducer.end_turn()

    artifacts = store.copyable_artifacts()
    assert [a.content for a in artifacts] == ["Here is the clean architecture summary."]
    prose_items = [
        it
        for it in store.turns[-1].items
        if isinstance(it, AssistantProseItem) and it.rich_text is None
    ]
    assert prose_items[0].footer_chips == ["web_search ×2"]

    # Verify Ctrl+Y in --live=screen (WorkbenchApp)
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="assistant")
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+x", "y")
        await pilot.pause()
        assert app.last_copied_text == "Here is the clean architecture summary."

    # Verify Ctrl+Y in --live=stream (PrimaryStreamSession)
    copied_stream: list[str] = []
    session = StreamSession(
        store=store,
        reducer=reducer,
        copy_fn=lambda txt: (copied_stream.append(txt), True)[1],
    )
    session._handle_copy_latest()
    assert copied_stream == ["Here is the clean architecture summary."]


@pytest.mark.asyncio
async def test_nav_lowlight_tracks_viewport_without_moving_focus() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    turn = reducer.begin_turn("Inspect files", agent_name="dev")
    for i in range(50):
        store.register_item(
            turn,
            ToolRowItem(
                item_id=f"t-{i}",
                turn_id=turn.turn_id,
                tool_name="read",
                verb="read",
                subject=f"{i}.py",
                state="completed",
                result_text="ok",
            ),
        )
    reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    app.disclosure = "calm"
    async with app.run_test(size=(100, 18)) as pilot:
        await pilot.pause()
        cards = list(app.query(ToolRowWidget))
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is cards[-1]
        assert not cards[-1].has_class("nav-dimmed")
        assert cards[-2].has_class("nav-dimmed")
        assert not cards[0].has_class("nav-dimmed")
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        above = next(card for card in reversed(cards) if card.region.bottom <= scroll.region.y)
        assert above.has_class("nav-dimmed")  # ready for the next wheel step

        # Scroll within one long turn, without a focus event to refresh the dimming.
        app.action_scroll_transcript_top()
        await pilot.pause()
        assert app.focused is cards[-1]
        assert cards[0].has_class("nav-dimmed")
        assert not cards[-2].has_class("nav-dimmed")

        farther_down = next(card for card in cards if not card.has_class("nav-dimmed"))
        await pilot.resize_terminal(100, 34)
        await pilot.pause()
        assert scroll.region.overlaps(farther_down.region)
        assert farther_down.has_class("nav-dimmed")

        await pilot.press("escape")
        await pilot.pause()
        assert not app.query(".nav-dimmed")


@pytest.mark.asyncio
async def test_nav_lowlight_and_multiline_prompt_glyph() -> None:
    """NAV focus dims unfocused transcript siblings; multiline mode switches prompt glyph to bold vertical line."""
    from fast_agent.ui.live.model import SessionActivityStore
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.stream_session import StreamSession
    from fast_agent.ui.live.styles import UNICODE_GLYPHS
    from fast_agent.ui.live.widgets import LiveComposer
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    turn = reducer.begin_turn("Inspect files", agent_name="assistant")
    store.register_item(
        turn,
        ToolRowItem(
            item_id="t-1",
            turn_id=turn.turn_id,
            tool_name="read",
            verb="read",
            subject="a.py",
            state="completed",
            result_text="content",
        ),
    )
    reducer.finalize_prose("Done.", agent_name="assistant")
    reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="assistant")
    app.disclosure = "minimal"
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        comp = app.query_one("#live-composer", LiveComposer)
        assert comp._render_prompt("").plain == UNICODE_GLYPHS.prompt

        comp.set_multiline(True)
        await pilot.pause()
        assert comp._render_prompt("").plain == UNICODE_GLYPHS.prompt_multiline

        comp.set_multiline(False)
        await pilot.pause()
        assert comp._render_prompt("").plain == UNICODE_GLYPHS.prompt

        header = app.query_one("#rollup-lines")
        original_region = header.region
        original_bg = header.styles.background

        # Tab into NAV mode -> highlight the reply without reflowing it.
        reply = app.query_one(AssistantProseWidget)
        payload = reply.query_one(widgets.PayloadStatic)
        before = payload.region
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is reply
        assert payload.styles.background.ansi == 0
        assert payload.region == before
        await pilot.press("up")
        await pilot.pause()
        assert len(app.query(".nav-dimmed")) > 0
        assert app.focused is not None
        assert not app.focused.has_class("nav-dimmed")

        assert app.focused.styles.border_left[1].ansi == 6  # cyan rail
        assert header.styles.background.ansi == 0  # black, not RGB or terminal default
        assert header.region == original_region

        # Esc back to composer -> .nav-dimmed cleared
        await pilot.press("escape")
        await pilot.pause()
        assert len(app.query(".nav-dimmed")) == 0
        assert header.styles.background == original_bg
        assert header.region == original_region

    # StreamSession multiline prompt uses bold vertical line glyph too
    session = StreamSession(store=store, reducer=reducer, initial_multiline=True)
    lines = session._build_composer_lines()
    assert any(UNICODE_GLYPHS.prompt_multiline in ln[0] for ln in lines)


@pytest.mark.asyncio
async def test_idle_slash_modal_sheet_remains_interactive_and_serializes_wake() -> None:
    """Idle slash opening a modal sheet holds TurnOwner, stays interactive, and drains wakes after close."""
    from fast_agent.ui.live.command_io import LiveSlashOutcome
    from fast_agent.ui.live.sheet_host import ListItem, ListSheet

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []
    sheet_opened = asyncio.Event()
    picked: list[object] = []

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")

    async def fake_invoke_slash(*args: Any, **kwargs: Any) -> LiveSlashOutcome:
        del args
        io = kwargs["command_io"]
        sheet = ListSheet(
            "Pick One",
            [ListItem(key="alpha", label="Alpha", value="alpha")],
        )
        sheet_opened.set()
        picked.append(await io.run_sheet(sheet))
        return LiveSlashOutcome(handled=True)

    app.controller._invoke_slash_command = fake_invoke_slash  # type: ignore[method-assign]

    async with app.run_test(size=(100, 30)) as pilot:
        app._submit_text_direct("/pick")
        await asyncio.wait_for(sheet_opened.wait(), timeout=2.0)
        await pilot.pause(0.05)

        assert app.is_turn_active is True
        assert app._open_sheet() is not None

        app.dispatch_wake_payload("wake-after-sheet")
        await pilot.pause(0.05)
        assert sent == []

        await pilot.press("enter")
        await pilot.pause(0.2)

        assert picked == ["alpha"]
        assert app._open_sheet() is None
        assert sent == ["wake-after-sheet"]


@pytest.mark.asyncio
async def test_idle_slash_requeue_text_and_should_exit_through_turn_owner() -> None:
    """Idle slash commands routed through TurnOwner honor requeue_text and should_exit."""
    from fast_agent.ui.live.command_io import LiveSlashOutcome

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")

    async def fake_invoke_slash(raw_cmd: str, *args: Any, **kwargs: Any) -> LiveSlashOutcome:
        del args, kwargs
        if raw_cmd == "/requeue":
            return LiveSlashOutcome(handled=True, requeue_text="hello from requeue")
        if raw_cmd == "/quit":
            return LiveSlashOutcome(handled=True, should_exit=True)
        return LiveSlashOutcome(handled=True)

    app.controller._invoke_slash_command = fake_invoke_slash  # type: ignore[method-assign]

    async with app.run_test(size=(100, 30)) as pilot:
        app._submit_text_direct("/requeue")
        await pilot.pause(0.2)
        assert sent == ["hello from requeue"]

        app._submit_text_direct("/quit")
        await pilot.pause(0.2)
        assert app._stopping is True


@pytest.mark.asyncio
async def test_shortcuts_overlay_async_click_closes_overlay() -> None:
    """Clicking the shortcuts overlay closes it cleanly via async _on_click."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("?")
        await pilot.pause()
        assert app.shortcuts_open is True

        await pilot.click("#shortcuts-overlay")
        await pilot.pause()
        assert app.shortcuts_open is False


@pytest.mark.asyncio
async def test_plugin_shortcut_idle_serializes_through_turn_owner_and_preserves_mid_turn_immediate() -> (
    None
):
    """Idle plugin shortcuts route through TurnOwner; mid-turn immediate shortcuts stay immediate."""
    from fast_agent.ui.live.command_io import LiveSlashOutcome
    from fast_agent.ui.live.plugin_keymap import PluginKeyBinding, PluginKeymap

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    events_log: list[tuple[str, object, bool | None]] = []
    session_started = asyncio.Event()
    release_session = asyncio.Event()
    turn_started = asyncio.Event()
    release_turn = asyncio.Event()
    detail_ran = asyncio.Event()

    async def fake_send(payload: object, _agent: str) -> None:
        if payload == "blocking-turn":
            turn_started.set()
            await release_turn.wait()
        events_log.append(("send", payload, None))

    keymap = PluginKeymap(
        bindings=(
            PluginKeyBinding(command="/session resume", spec_key="f7", sequence=("f7",)),
            PluginKeyBinding(command="/detail", spec_key="f8", sequence=("f8",)),
        )
    )
    app = WorkbenchApp(
        send_func=fake_send,
        reducer=reducer,
        store=store,
        default_agent="dev",
        plugin_keymap=keymap,
    )

    async def fake_invoke_slash(raw_cmd: str, *args: Any, **kwargs: Any) -> LiveSlashOutcome:
        del args
        is_active = bool(kwargs.get("is_turn_active", False))
        if raw_cmd == "/session resume":
            session_started.set()
            await release_session.wait()
            events_log.append(("slash", raw_cmd, is_active))
            return LiveSlashOutcome(handled=True)
        if raw_cmd == "/detail":
            events_log.append(("slash", raw_cmd, is_active))
            detail_ran.set()
            return LiveSlashOutcome(handled=True)
        return LiveSlashOutcome(handled=True)

    app.controller._invoke_slash_command = fake_invoke_slash  # type: ignore[method-assign]

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("f7")
        await asyncio.wait_for(session_started.wait(), timeout=2.0)
        await pilot.pause(0.05)

        assert app.is_turn_active is True

        app.dispatch_wake_payload("wake-after-shortcut")
        await pilot.pause(0.05)
        assert events_log == []

        release_session.set()
        await pilot.pause(0.2)

        assert events_log == [
            ("slash", "/session resume", False),
            ("send", "wake-after-shortcut", None),
        ]
        assert app.is_turn_active is False

        # Mid-turn immediate plugin shortcut still runs immediately while a turn is active.
        app._submit_text_direct("blocking-turn")
        await asyncio.wait_for(turn_started.wait(), timeout=2.0)
        assert app.is_turn_active is True

        await pilot.press("f8")
        await asyncio.wait_for(detail_ran.wait(), timeout=2.0)
        assert ("slash", "/detail", True) in events_log

        release_turn.set()
        await pilot.pause(0.2)
        assert ("send", "blocking-turn", None) in events_log


@pytest.mark.asyncio
async def test_idle_model_picker_shortcut_serializes_wake_through_turn_owner() -> None:
    """Opening the model picker shortcut while idle holds TurnOwner and queues wakes."""
    from fast_agent.ui.live.command_io import LiveSlashOutcome
    from fast_agent.ui.live.sheet_host import ListItem, ListSheet

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []
    sheet_opened = asyncio.Event()
    commands_seen: list[str] = []

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")

    async def fake_invoke_slash(raw_cmd: str, *args: Any, **kwargs: Any) -> LiveSlashOutcome:
        del args
        commands_seen.append(raw_cmd)
        io = kwargs["command_io"]
        sheet = ListSheet(
            "Models",
            [ListItem(key="m1", label="Model 1", value="m1")],
        )
        sheet_opened.set()
        await io.run_sheet(sheet)
        return LiveSlashOutcome(handled=True)

    app.controller._invoke_slash_command = fake_invoke_slash  # type: ignore[method-assign]

    async with app.run_test(size=(100, 30)) as pilot:
        app.action_open_model_picker()
        await asyncio.wait_for(sheet_opened.wait(), timeout=2.0)
        await pilot.pause(0.05)

        assert commands_seen == ["/models"]
        assert app.is_turn_active is True
        assert app._open_sheet() is not None

        app.dispatch_wake_payload("wake-after-model-picker")
        await pilot.pause(0.05)
        assert sent == []

        await pilot.press("enter")
        await pilot.pause(0.2)

        assert app._open_sheet() is None
        assert sent == ["wake-after-model-picker"]
