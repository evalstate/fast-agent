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
from textual.widgets import Input, TextArea

from fast_agent.commands.results import CommandMessage
from fast_agent.ui.live import sheet_host, sheets, widgets, workbench_app
from fast_agent.ui.live.command_io import (
    LiveCommandIO,
    dispatch_live_slash_command,
    format_elicitation_result,
    parse_elicitation_schema,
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
        sheets.ElicitationSheet.DEFAULT_CSS,
        sheet_host.WorkbenchSheetWidget.DEFAULT_CSS,
    ]
    for css in css_sources:
        assert not _HEX_COLOR_RE.search(css), f"Found forbidden RGB hex color in CSS: {css}"

    assert WorkbenchApp.ansi_color is True
    assert ChromeStatic.ALLOW_SELECT is False
    assert PayloadStatic.ALLOW_SELECT is True


def test_parse_elicitation_schema_and_format_result() -> None:
    """Verify MCP Elicitation JSON Schema normalization and sentinel formatting."""
    default_fields = parse_elicitation_schema(None, default_prompt="Enter API key")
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
    fields = parse_elicitation_schema(schema)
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

    assert (
        format_elicitation_result(
            ElicitationResponsePayload(action="accept", data={"name": "demo"}),
            has_schema=True,
        )
        == json.dumps({"name": "demo"})
    )
    assert (
        format_elicitation_result(
            ElicitationResponsePayload(action="accept", data={"response": "hello"}),
            has_schema=False,
        )
        == "hello"
    )
    assert (
        format_elicitation_result(
            ElicitationResponsePayload(action="decline"), has_schema=True
        )
        == "__DECLINED__"
    )
    assert (
        format_elicitation_result(
            ElicitationResponsePayload(action="disable_server"), has_schema=True
        )
        == "__DISABLE_SERVER__"
    )
    assert (
        format_elicitation_result(
            ElicitationResponsePayload(action="cancel"), has_schema=True
        )
        == "__CANCELLED__"
    )


@pytest.mark.asyncio
async def test_dispatch_live_slash_commands_builtins() -> None:
    store = SessionActivityStore()
    io = LiveCommandIO(store=store)

    res_help = await dispatch_live_slash_command(
        "/help",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev", "reviewer"],
        io=io,
        store=store,
    )
    assert res_help["handled"] is True
    assert res_help["should_exit"] is False
    assert any("Live stream commands" in m.plain_text() for m in io.emitted_messages)

    res_switch = await dispatch_live_slash_command(
        "@reviewer",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev", "reviewer"],
        io=io,
        store=store,
    )
    assert res_switch["handled"] is True
    assert res_switch["switch_agent"] == "reviewer"

    res_exit = await dispatch_live_slash_command(
        "/exit",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
    )
    assert res_exit["handled"] is True
    assert res_exit["should_exit"] is True

    # Markdown /help before Turn 1 renders as full AssistantProseItem inside a cmdturn, not a 1-line whisper!
    assert any(
        t.turn_id.startswith("cmdturn-")
        and any(isinstance(it, AssistantProseItem) and "MCP:" in it.markdown_text for it in t.items)
        for t in store.turns
    )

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
    store.world.mcp_servers["docs"] = MCPServerHealth(server_name="docs", tool_count=4)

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

        await pilot.press("ctrl+y")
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
async def test_workbench_inspect_only_exits_on_ctrl_o_and_escape() -> None:
    """Pilot test #6: inspect_only=True exits cleanly with 'return_to_stream' on Ctrl+O and Escape."""
    store = SessionActivityStore()

    app1 = WorkbenchApp(store=store, inspect_only=True)
    async with app1.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+o")
        await pilot.pause()
    assert app1.return_value == "return_to_stream"

    app2 = WorkbenchApp(store=store, inspect_only=True)
    async with app2.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
    assert app2.return_value == "return_to_stream"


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
        sheet_inp = app.query_one("#elicit-field-0", Input)
        assert sheet_inp.region.height == 1

        # Peer `<hc>` paste arrives while ElicitationSheet Input is focused, followed by trailing Enter
        sheet_inp.post_message(events.Paste('<hc from="peer-2">another msg</hc>'))
        await pilot.pause(0.05)
        await pilot.press("enter")
        await pilot.pause(0.05)

        # Sheet must STILL be open and unresolved, and input value untouched!
        assert not elicit_task.done()
        assert store.active_elicitation is req
        assert sheet_inp.value == "prod"
        assert len(store.queued_inputs) == 2

        # Clean up
        await pilot.press("escape")
        res = await asyncio.wait_for(elicit_task, timeout=2.0)
        assert res.action == "cancel"
        release_first.set()
        await pilot.pause(0.05)


@pytest.mark.asyncio
async def test_inspect_only_hc_paste_queues_without_starting_turn() -> None:
    """P0-E / P0-5: inspect_only=True queues `<hc>` pastes and never starts a turn task."""
    store = SessionActivityStore()
    called = False

    async def fake_send(_text: str, _agent: str) -> None:
        nonlocal called
        called = True

    app = WorkbenchApp(send_func=fake_send, store=store, inspect_only=True)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.post_message(events.Paste('<hc from="worker">finished</hc>'))
        await pilot.pause(0.05)
        assert called is False
        assert app.is_turn_active is False
        assert len(store.queued_inputs) == 1
        assert store.queued_inputs[0].sender == "worker"


@pytest.mark.asyncio
async def test_keybindings_f3_f4_esc_cancel_and_sandbox_c_o_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F3 toggles calm/detail, F4 toggles inspector, Esc cancels running turn, c/o copy pure script/stdout."""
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

        # F3 cycles minimal -> calm -> detail -> minimal; Ctrl+L redraws without changing disclosure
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
        assert app.disclosure == "minimal"
        await pilot.press("f3")
        await pilot.pause()
        assert app.disclosure == "calm"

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
    io = LiveCommandIO(store=store)
    assert await io.prompt_text("Name", default="fallback") is None
    assert await io.prompt_selection("Pick", options=["a", "b"], default="a") is None

    res_stream = await dispatch_live_slash_command(
        "/help",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
        mode="stream",
    )
    assert res_stream["handled"] is True
    assert any("Ctrl+O" in m.plain_text() for m in io.emitted_messages)

    reducer = ActivityReducer(store)
    reducer.begin_turn("hi", agent_name="dev")
    reducer.append_prose("some content")
    reducer.finalize_prose()
    reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+y")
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

        # Scoped toast on single #keybar preserves model anchor on left AND ctx 1% on right!
        bar_rendered = str(app.query_one("#keybar", ChromeStatic).render())
        assert "gpt-6.2-sol" in bar_rendered
        assert "service tier: fast" in bar_rendered
        assert "1%" in bar_rendered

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
        assert "1%" in wide_bar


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
        assert "▸ thinking…" in hdr_plain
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
            AssistantProseItem(item_id="a1", turn_id="t1", markdown_text=long_prose, finalized=True),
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
            AssistantProseItem(item_id="a2", turn_id="t2", markdown_text="Landed at Tranquility Base.", finalized=True),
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
        assert any("bright_black" in str(sp.style) and "reverse" in str(sp.style) for sp in idle_hdr.spans)
        await pilot.hover(ToolRowWidget)
        await pilot.pause()
        assert tool_w._hovered is True
        active_hdr = tool_w._render_header()
        assert any("cyan" in str(sp.style) and "reverse" in str(sp.style) for sp in active_hdr.spans)

        # 4. Keyboard Tab -> focuses latest expandable pill; Up -> previous pill; Down -> latest -> Down -> composer!
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is tool_w
        assert tool_w.item.expanded is False

        await pilot.press("enter")
        await pilot.pause()
        assert tool_w.item.expanded is True
        assert "▾ search" in tool_w._render_header().plain

        await pilot.press("up")
        await pilot.pause()
        reason_w = app.query_one(ReasoningWidget)
        assert app.focused is reason_w

        await pilot.press("down")
        await pilot.pause()
        assert app.focused is tool_w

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
            AssistantProseItem(item_id="a_mid", turn_id="t2", markdown_text="Checking files first.", finalized=True),
            failed_sbx,
            ReasoningItem(item_id="th_zero", turn_id="t2", text="Quick", streaming=False, duration_s=0.0003),
            AssistantProseItem(item_id="a_final", turn_id="t2", markdown_text="Final summary ready.", finalized=True),
        ],
    )
    store.turns = [t1, t2]

    app = WorkbenchApp(store=store, default_agent="agent")
    app.disclosure = "calm"
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.pause()

        # 1. Sub-5ms thought omits "0ms" and aligns with `──` rail anchor
        rw = app.query_one(ReasoningWidget)
        assert rw._render_header().plain.strip() == "─ ▸ thought"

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
        assert sbx_w.query_one("#sbx-seal", ChromeStatic).display is True



@pytest.mark.asyncio
async def test_mcp_connect_and_connect_alias_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """/mcp connect and /connect wire through handle_mcp_connect, stream progress, surface OAuth URLs, and validate errors."""
    from types import SimpleNamespace

    from fast_agent.commands.handlers import mcp_runtime as mcp_handlers
    from fast_agent.commands.results import CommandOutcome

    store = SessionActivityStore()
    io = LiveCommandIO(store=store)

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
                await on_progress("Open this link to authorize: https://example.test/oauth/authorize?code=123")
        out = CommandOutcome()
        out.add_message(
            f"Connected MCP server '{srv_name}' (3 tools attached).",
            right_info="mcp",
            agent_name=agent_name,
        )
        return out

    monkeypatch.setattr(mcp_handlers, "handle_mcp_connect", _fake_mcp_connect)

    fake_provider = SimpleNamespace(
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
    assert res_err["handled"] is True
    assert any(m.channel == "error" for m in io.emitted_messages)

    # 2. /mcp connect with stdio command + --name
    io.emitted_messages.clear()
    res_stdio = await dispatch_live_slash_command(
        "/mcp connect uvx mcp-server-fetch --name fetch-srv --timeout 15",
        prompt_provider=fake_provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
    )
    assert res_stdio["handled"] is True
    assert len(connected_calls) == 1
    assert connected_calls[0]["server_name"] == "fetch-srv"
    assert connected_calls[0]["timeout_seconds"] == 15.0
    assert any("Connected MCP server 'fetch-srv'" in m.plain_text() for m in io.emitted_messages)
    # Progress detail is cleared on completion
    assert store.world.phase_detail == ""

    # 3. /connect alias with URL + OAuth link surfacing
    io.emitted_messages.clear()
    res_url = await dispatch_live_slash_command(
        "/connect https://mcp.example.test/mcp --oauth",
        prompt_provider=fake_provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
    )
    assert res_url["handled"] is True
    assert len(connected_calls) == 2
    assert connected_calls[1]["trigger_oauth"] is True
    assert any("https://example.test/oauth/authorize" in m.plain_text() for m in io.emitted_messages)


@pytest.mark.asyncio
async def test_workbench_first_start_single_bottom_panel_and_cmdturn_markdown() -> None:
    """First start + Ctrl+O mounts exactly one focused bottom composer/keybar and renders /help markdown without ▎◀ header."""
    store = SessionActivityStore()
    app = WorkbenchApp(
        store=store,
        default_agent="agent",
        available_agents=["agent"],
        inspect_only=False,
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
        assert "/mcp connect" in prose_widgets[0].item.markdown_text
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

    # 2. Reasoning effort gauge for `medium` is symmetric even-height `⣤`
    for effort, expected_glyph in (
        ("minimal", "⣀"),
        ("low", "⣀"),
        ("medium", "⣤"),
        ("high", "⣶"),
        ("xhigh", "⣿"),
        ("max", "⣿"),
    ):
        store.world.reasoning_effort = effort
        bar_plain = render_status_bar(store.world, cols=100, no_color=True).plain
        assert expected_glyph in bar_plain
        assert "⣄" not in bar_plain
        assert "⡀" not in bar_plain
        assert "⣷" not in bar_plain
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

        # Both headers anchor at col 0 with 1-char `─`, pills start at col 1, chevrons at col 2, labels at col 4
        assert sbx_hdr.startswith("─ ▸ python (sandbox)")
        assert rw_hdr.startswith("─ ▸ thought 37.3s")
        assert sbx_hdr.index("python") == 4
        assert rw_hdr.index("thought") == 4

        # Branch `╰─` and seal `✓` both sit at col 1, and their text (`stdout`, `189ms`) starts at col 4!
        assert sbx_stdout.startswith(" ╰─ stdout")
        assert sbx_stdout.index("╰") == 1
        assert sbx_stdout.index("stdout") == 4
        assert sbx_seal.startswith(" ✓  189ms · printed 67 lines")
        assert sbx_seal.index("✓") == 1
        assert sbx_seal.index("189ms") == 4
        # ReasoningWidget has top margin=1 so it never collides flush against the sandbox seal
        assert rw.styles.margin.top == 1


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
            h.update_chunk(StreamChunk(text="Let me inspect OAuthScopes.ts first.", is_reasoning=False))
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
    reducer.finish_sandbox_cell("sbx-1", result_text="lines...\n" * 160, is_error=False, duration_ms=220.0)

    # Hop 2: thought + another read
    reducer.append_reasoning("Check stream_session too", agent_name="agent")
    reducer.seal_reasoning()
    reducer.start_sandbox_cell(
        "sbx-2",
        code='print(slice_file("src/fast_agent/ui/live/stream_session.py", 1, 50))\n',
        agent_name="agent",
    )
    reducer.finish_sandbox_cell("sbx-2", result_text="lines...\n" * 50, is_error=False, duration_ms=140.0)

    # Hop 3: thought + explicit file edits + shell test run
    reducer.append_reasoning("Apply edits and run pytest", agent_name="agent")
    reducer.seal_reasoning()
    reducer.start_sandbox_cell("sbx-3", code="# edit and test", agent_name="agent")
    reducer.start_sandbox_child_call(
        "c-ed1", "edit_file", {"path": "src/fast_agent/ui/live/renderers.py"}, parent_tool_use_id="sbx-3"
    )
    reducer.finish_sandbox_child_call("c-ed1", duration_ms=30.0)
    reducer.start_sandbox_child_call(
        "c-ed2", "edit_file", {"path": "src/fast_agent/ui/live/widgets.py"}, parent_tool_use_id="sbx-3"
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

    # 2. WorkbenchApp: F3 switches to minimal rollup; clicking rollup expands underlying cells; `!` turns prompt red
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="agent")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert len(app.query(SandboxCellWidget)) == 3

        comp_w = app.query_one("#live-composer", LiveComposer)
        assert comp_w.styles.margin.top == 1
        assert comp_w.query_one("#composer-rule", ChromeStatic).display is False
        ta_w = comp_w.query_one("#composer-input")
        ph_style = ta_w.get_component_rich_style("text-area--placeholder")
        assert ph_style.dim is True

        # Typing `!` marks the composer prompt arrow red (`state.critical`)!
        await pilot.press("exclamation_mark", "l", "s")
        await pilot.pause()
        prompt_t = comp_w._render_prompt()
        assert "red" in str(prompt_t.style)
        comp_w.clear_text()
        await pilot.pause()

        # WorkbenchApp opens in minimal by default; default mode stays quiet on the status bar
        assert app.disclosure == "minimal"
        app.set_toast("")
        app._refresh_header_and_phase()
        assert "· minimal" not in str(app.query_one("#keybar", ChromeStatic).render())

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
        store.world, cols=110, show_startup_hints=True, view_mode="stream", no_color=False
    )
    assert "gemini-3-flash ⣤" in startup_t.plain
    assert "? shortcuts · / commands · F3 view · F4 stats · ctrl+o screen" in startup_t.plain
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
    assert "20%" in running_t.plain
    assert "020%" not in running_t.plain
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
        assert "ctrl+o stream" in bar_init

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
            assert strip.text.startswith("▎ "), f"missing user rail on wrapped widget row: {strip.text!r}"
        for y in range(payload.size.height):
            assert "▎" not in payload.render_line(y).text

    # 2. First-class `herdr-core` (`hc`) worker rollup + `process_id` origin resolution
    hc_store = SessionActivityStore()
    hc_reducer = ActivityReducer(hc_store)
    hc_reducer.begin_turn("coordinate workers", agent_name="agent")

    c1 = hc_reducer.start_sandbox_cell("sbx-1", code="", agent_name="agent")
    hc_reducer.start_sandbox_child_call("c1a", "shell", {"command": "hc --skill"}, parent_tool_use_id="sbx-1")
    hc_reducer.finish_sandbox_child_call("c1a", duration_ms=50, result_text="skill docs")
    hc_reducer.start_sandbox_child_call("c1b", "shell", {"command": "git status -sb"}, parent_tool_use_id="sbx-1")
    hc_reducer.finish_sandbox_child_call("c1b", duration_ms=60, result_text="## main")
    hc_reducer.finish_sandbox_cell("sbx-1", result_text="Script completed in 0.1s")

    hc_reducer.start_sandbox_cell(
        "sbx-2",
        code="slice_file('src/console.py', 1, 50)\nslice_file('src/runner.py', 1, 50)",
        agent_name="agent",
    )
    hc_reducer.start_sandbox_child_call("c2a", "shell", {"command": "hc templates"}, parent_tool_use_id="sbx-2")
    hc_reducer.finish_sandbox_child_call("c2a", duration_ms=40, result_text="")
    hc_reducer.start_sandbox_child_call("c2b", "shell", {"command": "hc ls --table"}, parent_tool_use_id="sbx-2")
    hc_reducer.finish_sandbox_child_call("c2b", duration_ms=40, result_text="")
    hc_reducer.finish_sandbox_cell("sbx-2", result_text="Script completed in 1.5s", duration_ms=1500)

    hc_reducer.start_sandbox_cell("sbx-3", code="", agent_name="agent")
    hc_reducer.start_sandbox_child_call(
        "c3a",
        "shell",
        {"command": "hc run --bg --name w1-tty -- fast-agent go --name w1-tty --model copilot.gemini-4-neon"},
        parent_tool_use_id="sbx-3",
    )
    hc_reducer.finish_sandbox_child_call("c3a", duration_ms=120, result_text="started")
    hc_reducer.start_sandbox_child_call(
        "c3b",
        "shell",
        {"command": "hc run --bg --name w2-tty -- fast-agent go --name w2-tty --model copilot.gemini-4-neon"},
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
    hc_reducer.finish_sandbox_cell("sbx-5", result_text="Script completed in 30.1s", duration_ms=30100)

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
        for r in render_minimal_machinery_rollup(hc_store.turns[0].items[1:], cols=100, no_color=True)
    ]
    assert live_rollup == [
        " ✓ ran git status -sb",
        " ✓ read console.py, runner.py · 1.5s",
        " ◈ spawned w1-tty, w2-tty (gemini-4-neon)",
        " ◈ tasked w1-tty, w2-tty",
        " ● awaiting workers · 30.1s",
    ]

    hc_reducer.finish_sandbox_child_call("c6", duration_ms=10000, result_text="idle")
    hc_reducer.finish_sandbox_cell("sbx-6", result_text="Script completed in 10.0s", duration_ms=10000)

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
        "c7c", "shell", {"command": "hc kill w1-tty w2-tty && hc rm w1-tty w2-tty"}, parent_tool_use_id="sbx-7"
    )
    hc_reducer.finish_sandbox_child_call("c7c", duration_ms=100, result_text="removed")
    hc_reducer.finish_sandbox_cell("sbx-7", result_text="Script completed in 0.3s")

    done_texts = render_minimal_machinery_rollup(hc_store.turns[0].items[1:], cols=100, no_color=False)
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
    assert "12%" in bar_warm.plain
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
    assert "cache cold" in bar_cold.plain
    cold_idx = bar_cold.plain.index("cache cold")
    assert any(
        sp.start <= cold_idx < sp.end and bool(getattr(sp.style, "dim", False))
        for sp in bar_cold.spans
    )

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

    # 4. `_idle_cache_warm_pump` enters `keep_warm` when armed & idle, and exits when turn becomes active
    from contextlib import asynccontextmanager, suppress

    from fast_agent.ui.live.runner import _idle_cache_warm_pump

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
        _idle_cache_warm_pump(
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
async def test_peer_card_sync_race_and_balanced_markdown_table_layout() -> None:
    """Regression test for:
    1) Synchronous `sync_turn` / `refresh_from_item` bursts immediately after mounting
       `PeerCardWidget` (and `ReasoningWidget` / `SandboxCellWidget` / `ToolRowWidget`)
       before Textual finishes mounting child nodes (`#peer-header`, etc.).
    2) Balanced GFM Markdown table column allocation when a moderate 2nd column
       appears alongside a much longer multi-sentence explanation column.
    """
    from rich.cells import cell_len

    from fast_agent.ui.live.renderers import _render_markdown_prose_text
    from fast_agent.ui.live.widgets import PeerCardWidget, TranscriptTurnContainer

    # 1. Synchronous mount + immediate refresh burst must never raise `NoMatches('#peer-header')`
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="agent")

    async with app.run_test(size=(110, 28)) as pilot:
        await pilot.pause()
        # Synchronously begin an `<hc from="...">` peer turn AND immediately fire multiple
        # store updates + explicit `sync_turn` calls BEFORE `#peer-header` finishes mounting!
        reducer.begin_turn(
            '<hc from="t1k9 w1-tty">w1-tty finished: /tmp/fa-report-w1-tty.md</hc>',
            agent_name="agent",
        )
        reducer.append_reasoning("checking worker report")
        reducer.start_sandbox_cell("sbx-race", code="x = 1", agent_name="agent")
        reducer.start_tool_call("read_file", {"path": "a.py"}, tool_use_id="t-race")
        for turn_c in app.query(TranscriptTurnContainer):
            turn_c.sync_turn(store.turns[-1])
            turn_c.sync_turn(store.turns[-1])

        await pilot.pause()
        peer_w = app.query_one(PeerCardWidget)
        assert "t1k9 w1-tty" in str(peer_w.query_one("#peer-header", ChromeStatic).render())

    # 2. Multi-column Markdown table never crushes long explanation columns into 4-char strips
    md_table = (
        "| Priority | Finding | Verdict | Verification & Fix |\n"
        "| --- | --- | --- | --- |\n"
        "| P1 | Legacy output can go to the wrong terminal (`console.py:162`) | Confirmed | "
        "Reopened each standard stream on its own controlling device instead of duplicating stdout "
        "onto stderr when nonblocking flags were cleared. |\n"
        "| P2 | Legacy prompt drops an existing asyncio `SIGHUP` handler (`input_runtime.py:350`) | Confirmed | "
        "Saved and restored the active event-loop callback before installing the prompt SIGHUP "
        "handler, verified with an end-to-end regression test. |"
    )
    rendered_tbl = _render_markdown_prose_text(md_table, cols=110, no_color=True)
    tbl_lines = rendered_tbl.plain.splitlines()
    # Compact balanced wrapping: whole 2-row table + header + separator fits in <= 12 lines (not 40+!)
    assert len(tbl_lines) <= 12
    for ln in tbl_lines:
        assert cell_len(ln) <= 110
    # Separator line proves column 4 (`Verification & Fix`) received generous width (>= 40 cols)
    sep_parts = tbl_lines[1].split("─┼─")
    assert len(sep_parts) == 4
    assert len(sep_parts[0]) == 8  # `Priority` kept intact
    assert len(sep_parts[2]) == 9  # `Verdict` (`Confirmed`) kept intact
    assert len(sep_parts[3]) >= 40  # Content column gets generous share instead of 4 cols!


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

