"""Focused architectural contract tests for the live terminal UI."""

from __future__ import annotations

import ast
import asyncio
import io
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from fast_agent.commands.context import CommandContext
from fast_agent.commands.payload_routes import (
    OUTCOME_ROUTES_BY_PAYLOAD_TYPE,
    CommandOutcomeRoute,
    dispatch_standard_command_payload,
)
from fast_agent.commands.results import CommandOutcome
from fast_agent.ui.command_payloads import (
    ListToolsCommand,
    McpReconnectCommand,
    ModelStatusCommand,
    ShowUsageCommand,
)
from fast_agent.ui.live import model as model_mod
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.frame_scheduler import FrameScheduler
from fast_agent.ui.live.model import LifecycleNoticeItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_status_bar
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer, strip_ansi
from fast_agent.ui.live.stream_session import StreamSession


def test_stream_modules_do_not_import_textual() -> None:
    """Default stream-mode modules must never import Textual."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, "
                "fast_agent.ui.live.host_services, "
                "fast_agent.ui.live.sheet_host, "
                "fast_agent.ui.live.stream_renderer, "
                "fast_agent.ui.live.stream_session; "
                "assert 'textual' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Unexpected Textual import:\n{proc.stderr}"


@pytest.mark.asyncio
async def test_frame_scheduler_coalesces_bursts_without_sync_callback() -> None:
    """mark_dirty() never renders synchronously and coalesces rapid bursts into one flush."""
    render_calls = 0

    def _on_render() -> None:
        nonlocal render_calls
        render_calls += 1

    scheduler = FrameScheduler(_on_render, interval_s=0.02)
    try:
        for _ in range(50):
            scheduler.mark_dirty()
        assert render_calls == 0

        await asyncio.sleep(0.05)
        assert render_calls == 1

        scheduler.mark_dirty()
        assert render_calls == 1
        assert scheduler.flush_now() is True
        assert render_calls == 2
        assert scheduler.is_dirty is False

        # Pending timer was cancelled by flush_now(), so no extra flush fires.
        await asyncio.sleep(0.05)
        assert render_calls == 2
    finally:
        scheduler.close()


def test_stream_renderer_skips_committed_turns_in_constant_time() -> None:
    """PrimaryStreamRenderer advances its committed-turn cursor and resets cleanly on /clear."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    renderer = PrimaryStreamRenderer(io.StringIO(), cols=90, rows=24, no_color=True)

    for idx in range(40):
        reducer.begin_turn(f"prompt {idx}", agent_name="dev")
        reducer.append_prose(f"answer {idx}", agent_name="dev")
        reducer.end_turn()

    renderer.render(store)

    reducer.begin_turn("live prompt", agent_name="dev")
    reducer.append_prose("streaming...", agent_name="dev")
    renderer.render(store)

    assert renderer._first_uncommitted_turn_idx >= 40

    reducer.clear_transcript()
    renderer.render(store)
    assert renderer._first_uncommitted_turn_idx == 0


def test_store_notify_logs_listener_errors_and_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raising store listener is logged at DEBUG and never blocks subsequent listeners."""
    store = SessionActivityStore()
    debug_calls: list[tuple[str, dict[str, Any]]] = []

    class _SpyLogger:
        def debug(self, message: str, **kwargs: Any) -> None:
            debug_calls.append((message, kwargs))

    monkeypatch.setattr(model_mod, "get_logger", lambda _name: _SpyLogger())

    seen_versions: list[int] = []

    def _failing_listener(_version: int) -> None:
        raise RuntimeError("listener boom")

    def _healthy_listener(version: int) -> None:
        seen_versions.append(version)

    store.subscribe(_failing_listener)
    store.subscribe(_healthy_listener)

    version = store.notify()

    assert seen_versions == [version]
    assert len(debug_calls) == 1
    assert debug_calls[0][1].get("exc_info") is True


def test_live_display_fails_closed_on_base_console_print_helpers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Base console print helpers emit zero stdout bytes and record calm notices in store."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    live_display = LiveDisplay(store, reducer)

    live_display._print_plain_text("hello", truncate=False, style=None)
    live_display._print_pretty({"a": 1}, truncate=False, style=None)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""

    notices = [item for item in store.pre_turn_notices if isinstance(item, LifecycleNoticeItem)]
    assert len(notices) == 2
    assert "hello" in notices[0].message
    assert "a" in notices[1].message


@pytest.mark.asyncio
async def test_shared_payload_routes_cover_live_and_interactive_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OUTCOME_ROUTES_BY_PAYLOAD_TYPE dispatches catalog/display/model/mcp commands cleanly."""
    from types import SimpleNamespace

    recorded: list[tuple[str, dict[str, Any]]] = []

    def _make_stub_handler(label: str):
        async def _handler(_context: CommandContext, **kwargs: Any) -> CommandOutcome:
            recorded.append((label, kwargs))
            outcome = CommandOutcome()
            outcome.add_message(f"handled {label}")
            return outcome

        return _handler

    representative = [
        ("catalog", ListToolsCommand(argument=None)),
        ("display", ShowUsageCommand()),
        ("model", ModelStatusCommand()),
        ("mcp", McpReconnectCommand(server_name="github", error=None)),
    ]

    for group, payload in representative:
        route = OUTCOME_ROUTES_BY_PAYLOAD_TYPE.get(type(payload))
        assert route is not None, f"Missing route for {type(payload).__name__}"
        assert route.group == group
        monkeypatch.setitem(
            OUTCOME_ROUTES_BY_PAYLOAD_TYPE,
            type(payload),
            CommandOutcomeRoute(
                payload_type=route.payload_type,
                group=route.group,
                kind=route.kind,
                handler=_make_stub_handler(type(payload).__name__),
            ),
        )

    fake_provider = cast("Any", SimpleNamespace(mcp_runtime=object()))
    fake_context = CommandContext(
        agent_provider=fake_provider,
        current_agent_name="dev",
        io=cast("Any", object()),
    )

    for _group, payload in representative:
        outcome = await dispatch_standard_command_payload(
            payload,
            context=fake_context,
            prompt_provider=fake_provider,
            current_agent="dev",
        )
        assert isinstance(outcome, CommandOutcome)
        joined = " ".join(str(msg.text) for msg in outcome.messages)
        assert "not yet supported in live mode" not in joined

    mcp_calls = [kwargs for label, kwargs in recorded if label == "McpReconnectCommand"]
    assert len(mcp_calls) == 1
    assert mcp_calls[0]["server_name"] == "github"
    assert mcp_calls[0]["agent_name"] == "dev"
    assert mcp_calls[0]["manager"] is fake_provider.mcp_runtime


def test_batched_hc_notices_parse_without_leaking_tags_or_box_borders() -> None:
    """Newline-joined bare <hc> blocks parse into clean LifecycleNoticeItems without tags or borders."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    batched = "\n".join(
        [
            "<hc>worker alpha done\n╭─ Error ───────────╮\n│ first msg │\n╰───────────────────╯</hc>",
            "<hc>worker beta done\n╭─ Error ───────────╮\n│ second msg │\n╰───────────────────╯</hc>",
            "<hc>worker gamma done\n╭─ Error ───────────╮\n│ third msg │\n╰───────────────────╯</hc>",
        ]
    )
    turn = reducer.begin_turn(batched, agent_name="dev")

    notices = [
        item
        for item in turn.items
        if isinstance(item, LifecycleNoticeItem) and item.kind == "hc_notice"
    ]
    assert len(notices) == 3
    for notice in notices:
        assert "</hc>" not in notice.message
        assert "<hc>" not in notice.message
        assert "───" not in notice.message
        assert "╭" not in notice.message
        assert "╰" not in notice.message


def test_external_wake_hourglass_prompt_indicator() -> None:
    """Idle empty composer and status bar show ⧗ when external_wake_active is True, reverting to ❯ on input."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    store.world.phase = "idle"
    store.world.external_wake_active = True

    bar_plain = render_status_bar(store.world, cols=100, no_color=True).plain
    assert "⧗" in bar_plain

    renderer = PrimaryStreamRenderer(
        io.StringIO(), cols=100, rows=24, glyph_mode="unicode", no_color=True
    )
    session = StreamSession(store=store, reducer=reducer, renderer=renderer)

    empty_prompt = strip_ansi(session._build_composer_lines()[0][0])
    assert "⧗" in empty_prompt
    assert "❯" not in empty_prompt

    session.set_buffer("hello")
    typed_prompt = strip_ansi(session._build_composer_lines()[0][0])
    assert "❯" in typed_prompt
    assert "⧗" not in typed_prompt


def test_permanent_bottom_conduit_slot_zero_jitter() -> None:
    """Bottom status bar reserves a fixed-width left conduit across active, idle ctx, and external wake."""
    from fast_agent.ui.live.renderers import render_composer_rule
    from fast_agent.ui.live.styles import UNICODE_GLYPHS

    store = SessionActivityStore()
    store.world.model = "gemini-4-carbon"

    # 1. Turn 0 idle (no ctx yet) -> blank conduit `▏       ▕`
    b_fresh = render_status_bar(store.world, cols=110, glyphs=UNICODE_GLYPHS, no_color=True).plain
    assert b_fresh.startswith("▏       ▕ gemini-4-carbon")
    col_fresh = b_fresh.index("gemini-4-carbon")

    # 2. Active turn (`sending`) -> spinner in conduit, composer rule stays empty, model column unchanged
    store.world.phase = "sending"
    b_active = render_status_bar(
        store.world, cols=110, tick=3, glyphs=UNICODE_GLYPHS, no_color=True
    ).plain
    assert b_active.index("gemini-4-carbon") == col_fresh
    assert "· sending · 00:" in b_active
    assert b_active.endswith("esc to interrupt")
    assert render_composer_rule(store.world, None, cols=110, tick=3, no_color=True).plain == ""

    # 3. Idle with 14% context -> braille gauge in conduit (no percent anywhere), model column unchanged
    store.world.phase = "idle"
    store.world.context_used_pct = 14.0
    b_ctx = render_status_bar(store.world, cols=110, glyphs=UNICODE_GLYPHS, no_color=True).plain
    assert b_ctx.startswith("▏⠶⠀⠀⠀⠀⢸⠀▕ gemini-4-carbon")
    assert "14%" not in b_ctx
    assert b_ctx.index("gemini-4-carbon") == col_fresh

    # 4. Idle while awaiting hc children -> conduit keeps the gauge, `⧗` chip sits on the right
    store.world.external_wake_active = True
    store.world.external_wake_summary = "awaiting 2 hc children"
    b_wake = render_status_bar(store.world, cols=110, glyphs=UNICODE_GLYPHS, no_color=True).plain
    assert b_wake.startswith("▏⠶⠀⠀⠀⠀⢸⠀▕ gemini-4-carbon")
    assert "⧗ awaiting 2 hc children" in b_wake
    assert "ctx 14%" not in b_wake
    assert b_wake.index("gemini-4-carbon") == col_fresh


def test_user_prompt_renders_backtick_quotes_and_user_images() -> None:
    """User prompts parse inline `quotes` without raw backticks and render user-role images without assistant header."""
    from mcp_types import ImageContent, TextContent

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.ui.live.display_adapter import record_message_images
    from fast_agent.ui.live.model import ImageBlockItem, UserPromptItem
    from fast_agent.ui.live.renderers import render_item_parts
    from fast_agent.ui.live.widgets import UserPromptWidget

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    store.world.model = "gemini-4-carbon"
    turn = reducer.begin_turn(
        "why don't `quotes` and **bold** render?",
        agent_name="agent",
        attachments=["clipboard.png"],
    )
    prompt_item = next(it for it in turn.items if isinstance(it, UserPromptItem))
    parts = render_item_parts(prompt_item, cols=90, no_color=False)
    rendered_plain = parts[0].text.plain
    assert "`quotes`" not in rendered_plain
    assert "**bold**" not in rendered_plain
    assert "quotes" in rendered_plain
    assert "▣ clipboard.png" in rendered_plain

    widget = UserPromptWidget(prompt_item)
    w_children = list(widget.compose())
    assert len(w_children) == 1

    # Record user-role image from multimodal PromptMessageExtended and verify deduplication + no assistant header
    tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    msg = PromptMessageExtended(
        role="user",
        content=[
            TextContent(type="text", text="check image"),
            ImageContent(type="image", data=tiny_png_b64, mime_type="image/png"),
        ],
    )
    record_message_images(reducer, msg, agent_name="agent", role="user")
    record_message_images(reducer, msg, agent_name="agent", role="user")
    user_imgs = [it for it in turn.items if isinstance(it, ImageBlockItem)]
    assert len(user_imgs) == 1
    assert user_imgs[0].role == "user"
    assert PrimaryStreamRenderer._is_assistant_output_item(user_imgs[0]) is False


@pytest.mark.asyncio
async def test_workbench_mouse_scroll_up_survives_sync_from_store() -> None:
    """Textual 8.2.8 release_anchor() (_anchored=True, _anchor_released=True) must NOT snap back to bottom."""
    from textual.containers import VerticalScroll

    from fast_agent.ui.live.workbench_app import WorkbenchApp

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for idx in range(18):
        reducer.begin_turn(f"prompt {idx}")
        reducer.finalize_prose(f"answer line 1 for {idx}\nanswer line 2 for {idx}\nanswer line 3")
        reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="agent")
    async with app.run_test(size=(90, 20)) as pilot:
        await pilot.pause()
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        assert scroll.max_scroll_y > 5
        assert app._sticky_bottom is True

        # 1. Single mouse-wheel notch up over #transcript-scroll (moves 2 lines via scroll_sensitivity_y)
        #    must immediately unstick and survive sync_from_store() without snapping back to bottom.
        from textual import events

        target_w, _ = app.screen.get_widget_at(10, 5)
        app.screen._forward_event(
            events.MouseScrollUp(
                target_w,
                x=10,
                y=5,
                delta_x=0,
                delta_y=-1,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
                screen_x=10,
                screen_y=5,
            )
        )
        await pilot.pause()
        assert app._sticky_bottom is False
        scrolled_y = scroll.scroll_y
        assert scrolled_y < scroll.max_scroll_y

        # Subsequent store notifications / ticks must NOT snap scroll back to bottom!
        store.world.phase = "responding"
        app.sync_from_store()
        await pilot.pause()
        assert app._sticky_bottom is False
        assert scroll.scroll_y == scrolled_y

    # Also verify _HangupSafeLinuxDriver never enables ?1016h pixel mouse reporting
    # (which would deliver pixel coordinates when CSI 48;...t is suppressed).
    from fast_agent.ui.live.fullscreen import _HANGUP_SAFE_LINUX_DRIVER_CLS

    if _HANGUP_SAFE_LINUX_DRIVER_CLS is not None:
        writes: list[str] = []
        drv = object.__new__(_HANGUP_SAFE_LINUX_DRIVER_CLS)
        drv._mouse = True
        drv._mouse_pixels = False
        drv.write = writes.append  # type: ignore[method-assign]
        drv.flush = lambda: None  # type: ignore[method-assign]
        drv._enable_mouse_support()
        drv._enable_mouse_pixels()
        joined = "".join(writes)
        assert "\x1b[?1016l" in joined
        assert "\x1b[?1016h" not in joined
        assert drv._mouse_pixels is False


@pytest.mark.asyncio
async def test_compacting_animation_and_progress_bus_listener() -> None:
    """Compacting events on AsyncEventBus drive the descending braille crush animation in render_status_bar."""
    from fast_agent.core.logging.events import Event
    from fast_agent.event_progress import ProgressAction
    from fast_agent.ui.live.display_adapter import LiveProgressBusListener
    from fast_agent.ui.live.styles import ASCII_GLYPHS, UNICODE_GLYPHS

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    store.world.model = "gemini-4-carbon"
    listener = LiveProgressBusListener(store=store, reducer=reducer)

    await listener.handle_event(
        Event(
            type="info",
            namespace="fast_agent.llm",
            message="compacting",
            data={
                "data": {
                    "progress_action": ProgressAction.COMPACTING_IN_REQUEST,
                    "agent_name": "agent",
                }
            },
        )
    )
    assert store.world.phase == "compacting"
    assert store.world.phase_detail == "in-request"

    frames_seen = [
        render_status_bar(store.world, cols=110, tick=t, glyphs=UNICODE_GLYPHS, no_color=True).plain
        for t in range(5)
    ]
    assert frames_seen[0].startswith("▏⣿⣿⣿⣿⣿⣿⣿▕ gemini-4-carbon")
    assert frames_seen[1].startswith("▏⣶⣶⣶⣶⣶⣶⣶▕ gemini-4-carbon")
    assert frames_seen[2].startswith("▏⣤⣤⣤⣤⣤⣤⣤▕ gemini-4-carbon")
    assert frames_seen[3].startswith("▏⣀⣀⣀⣀⣀⣀⣀▕ gemini-4-carbon")
    assert frames_seen[4].startswith("▏       ▕ gemini-4-carbon")
    assert "· compacting in-request · 00:" in frames_seen[0]

    ascii_bar = render_status_bar(
        store.world, cols=110, tick=0, glyphs=ASCII_GLYPHS, no_color=True
    ).plain
    assert ascii_bar.startswith("[#####] gemini-4-carbon")

    await listener.handle_event(
        Event(
            type="info",
            namespace="fast_agent.llm",
            message="done",
            data={"data": {"progress_action": ProgressAction.FINISHED, "agent_name": "agent"}},
        )
    )
    assert store.world.phase == "idle"


@pytest.mark.asyncio
async def test_shell_display_never_fights_live_viewport_and_tracks_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live viewport owns stdout: ShellRuntime/ShellDisplayController never print over it,
    and managed process commands + lifecycle events flow cleanly into live state.
    """
    from mcp_types import CallToolResult
    from rich.console import Console

    from fast_agent.core.logging.events import Event
    from fast_agent.core.logging.logger import get_logger
    from fast_agent.event_progress import ProgressAction
    from fast_agent.tools.shell_runtime import ShellRuntime
    from fast_agent.ui import console as ui_console
    from fast_agent.ui.live.display_adapter import LiveProgressBusListener, LivePtcToolTranscript
    from fast_agent.ui.live.reducer import _infer_tool_verb_and_subject

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    live_display = LiveDisplay(store, reducer)

    class _FakeHost:
        display = live_display

    host = _FakeHost()
    runtime = ShellRuntime(
        activation_reason="test",
        logger=get_logger("test.shell_runtime.live_viewport"),
        host=cast("Any", host),
    )
    controller = runtime._display_controller

    # 1. Host display resolution & live viewport gating
    assert controller.display is live_display
    assert controller.display.manages_terminal_viewport is True
    display_state = controller.build_state(defer_display_to_tool_result=False)
    assert display_state.use_live_shell_display is False

    # 2. finalize_running_process with auto_await_cap prints zero chars to console.console
    buf = io.StringIO()
    capture_console = Console(file=buf, force_terminal=False, color_system=None)
    monkeypatch.setattr(ui_console, "console", capture_console)

    running_result = CallToolResult(content=[])
    controller.finalize_running_process(
        running_result,
        display_state=display_state,
        defer_display_to_tool_result=False,
        process_id="process-22",
        reason="auto_await_cap",
        elapsed_seconds=30.0,
        os_process_id=12345,
    )
    assert buf.getvalue() == ""

    # 3. Multi-line shell command preview closes unclosed quotes cleanly
    verb, subject = _infer_tool_verb_and_subject(
        "shell",
        {"command": "uv run python -c '\nprint(1)\n'"},
    )
    assert verb == "run"
    assert subject == "uv run python -c '…'"

    # 4. PTC CallToolResult structured_content registers process-22 origin command
    from types import SimpleNamespace

    reducer.begin_turn("run tests")
    reducer.start_sandbox_cell("ptc-1", code="await shell(command='uv run pytest tests/unit')")
    transcript = LivePtcToolTranscript(reducer, parent_tool_use_id="ptc-1")
    transcript.start(
        SimpleNamespace(name="shell"),
        SimpleNamespace(name="shell"),
        {"command": "uv run pytest tests/unit"},
        "call-shell-1",
    )
    transcript.finish(
        "call-shell-1",
        result=CallToolResult(
            content=[],
            structured_content={"process_id": "process-22", "status": "running"},
        ),
    )
    transcript.start(
        SimpleNamespace(name="process"),
        SimpleNamespace(name="process"),
        {"action": "wait", "process_id": "process-22"},
        "call-wait-1",
    )
    assert "call-wait-1" in reducer._child_calls_by_id
    _, wait_call = reducer._child_calls_by_id["call-wait-1"]
    assert wait_call.args is not None
    assert wait_call.args.get("_origin_command") == "uv run pytest tests/unit"
    assert wait_call.subject == "wait uv run pytest tests/unit"

    # 5. LiveProgressBusListener tracks background process lifecycle and clears on terminal
    listener = LiveProgressBusListener(store=store, reducer=reducer)
    reducer.set_phase("running", "process · wait process-22")

    await listener.handle_event(
        Event(
            type="info",
            namespace="fast_agent.tools.shell",
            message="shell running",
            data={
                "data": {
                    "progress_action": ProgressAction.CALLING_TOOL,
                    "agent_name": "agent",
                    "process_id": "process-22",
                    "process_command": "uv run pytest tests/unit",
                    "process_elapsed_seconds": 30.0,
                    "process_total_output_bytes": 4096,
                    "details": "running (auto-await cap)",
                    "tool_terminal": False,
                }
            },
        )
    )
    assert "process-22" in store.world.background_tasks
    task = store.world.background_tasks["process-22"]
    assert task.state == "running"
    assert task.label == "uv run pytest tests/unit"
    assert task.progress_text == "4KB"
    assert task.elapsed_s == 30.0
    assert store.world.phase_detail == "wait process-22 · 4KB"

    # A terminal `process(action="wait")` returning `<pid>: running` keeps the task active
    await listener.handle_event(
        Event(
            type="info",
            namespace="fast_agent.tools.shell",
            message="process wait still running",
            data={
                "data": {
                    "progress_action": ProgressAction.TOOL_PROGRESS,
                    "agent_name": "agent",
                    "process_id": "process-22",
                    "details": "process-22: running",
                    "tool_terminal": True,
                }
            },
        )
    )
    assert "process-22" in store.world.background_tasks

    await listener.handle_event(
        Event(
            type="info",
            namespace="fast_agent.tools.shell",
            message="shell completed",
            data={
                "data": {
                    "progress_action": ProgressAction.TOOL_PROGRESS,
                    "agent_name": "agent",
                    "process_id": "process-22",
                    "process_command": "uv run pytest tests/unit",
                    "process_elapsed_seconds": 42.0,
                    "details": "process-22: completed",
                    "tool_terminal": True,
                }
            },
        )
    )
    assert "process-22" not in store.world.background_tasks


def test_agent_app_use_display_propagates_to_llm_aggregator_and_shell_runtime() -> None:
    """AgentApp.use_display binds agent, LLM, aggregator, and shell runtime displays and restores them."""
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.ui.console_display import ConsoleDisplay

    agent = McpAgent(AgentConfig(name="dev", shell=True))
    orig_agent_display = agent.display
    orig_llm_display = ConsoleDisplay()

    class _DummyLlm:
        def __init__(self, display: ConsoleDisplay) -> None:
            self.display = display

    dummy_llm = _DummyLlm(orig_llm_display)
    agent._llm = cast("Any", dummy_llm)
    shell_runtime = agent.shell_runtime
    assert shell_runtime is not None
    assert agent._aggregator.display is orig_agent_display
    assert shell_runtime._display_controller.display is orig_agent_display

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    live_display = LiveDisplay(store, reducer)
    app = AgentApp({"dev": agent})

    with app.use_display(live_display):
        assert agent.display is live_display
        assert dummy_llm.display is live_display
        assert agent._aggregator.display is live_display
        assert shell_runtime._display_controller.display is live_display

    assert agent.display is orig_agent_display
    assert dummy_llm.display is orig_llm_display
    assert agent._aggregator.display is orig_agent_display
    assert shell_runtime._display_controller.display is orig_agent_display

    # Direct assignment to agent.display also propagates to _aggregator.display.
    agent.display = live_display
    assert agent._aggregator.display is live_display
    assert shell_runtime._display_controller.display is live_display
    agent.display = orig_agent_display
    assert agent._aggregator.display is orig_agent_display


def test_capture_console_for_live_intercepts_stray_prints_and_suspends_for_shell(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """capture_console_for_live intercepts shared console writes and suspends cleanly for shells."""
    from rich.text import Text

    from fast_agent.ui import console as console_mod
    from fast_agent.ui.console import capture_console_for_live, suspend_live_console_capture
    from fast_agent.ui.console_display import ConsoleDisplay

    captured_lines: list[tuple[str, bool]] = []

    with capture_console_for_live(lambda line, is_err: captured_lines.append((line, is_err))):
        console_mod.console.print("[bold]Open https://example.com/auth[/bold]")
        console_mod.error_console.print("Provider warning")
        ConsoleDisplay().show_status_message(Text("detached leak"))

        raw_during_capture = capsys.readouterr()
        assert raw_during_capture.out == ""
        assert raw_during_capture.err == ""

        with suspend_live_console_capture():
            console_mod.console.print("shell passthrough")

        raw_during_suspend = capsys.readouterr()
        assert "shell passthrough" in raw_during_suspend.out

    assert ("Open https://example.com/auth", False) in captured_lines
    assert ("Provider warning", True) in captured_lines
    assert ("detached leak", False) in captured_lines
    assert all("shell passthrough" not in line for line, _ in captured_lines)


def test_runtime_ast_has_no_untracked_console_displays_or_bare_prints() -> None:
    """Runtime agent/MCP/tool/LLM/hook layers must not add untracked ConsoleDisplay or bare print calls."""
    src_root = Path(__file__).resolve().parents[5] / "src" / "fast_agent"
    display_dirs = ("agents", "tools", "mcp", "llm", "hooks", "ptc", "session")
    print_dirs = ("agents", "tools", "mcp", "hooks", "ptc", "session")

    allowed_console_displays = {
        ("agents/llm_agent.py", "LlmAgent.__init__"),
        ("agents/mcp_ptc_coordinator.py", "McpPtcCoordinator.default_display"),
        ("hooks/hook_messages.py", "_resolve_display"),
        ("llm/fastagent_llm.py", "FastAgentLLM.__init__"),
        ("mcp/elicitation_handlers.py", "_handle_url_elicitation"),
        ("mcp/mcp_aggregator.py", "MCPAggregator.__aenter__"),
        ("tools/shell_display.py", "ShellDisplayController.__init__"),
    }
    allowed_bare_prints = {
        ("agents/llm_agent.py", "LlmAgent._log_web_metadata_debug"),
        ("mcp/mcp_aggregator.py", "_progress_trace"),
        ("mcp/oauth_client.py", "_trace_oauth_http"),
        ("mcp/oauth_client.py", "build_oauth_provider"),
    }

    found_console_displays: set[tuple[str, str]] = set()
    found_bare_prints: set[tuple[str, str]] = set()

    for subdir in display_dirs:
        root = src_root / subdir
        if not root.exists():
            continue
        for py_path in sorted(root.rglob("*.py")):
            rel_path = py_path.relative_to(src_root).as_posix()
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))

            def _walk(node: ast.AST, scope: str = "<module>") -> None:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    next_scope = node.name if scope == "<module>" else f"{scope}.{node.name}"
                else:
                    next_scope = scope
                if isinstance(node, ast.Call):
                    func = node.func
                    name = (
                        func.id
                        if isinstance(func, ast.Name)
                        else (func.attr if isinstance(func, ast.Attribute) else None)
                    )
                    if name == "ConsoleDisplay":
                        found_console_displays.add((rel_path, next_scope))
                    if subdir in print_dirs and isinstance(func, ast.Name) and func.id == "print":
                        found_bare_prints.add((rel_path, next_scope))
                for child in ast.iter_child_nodes(node):
                    _walk(child, next_scope)

            _walk(tree)

    unexpected_displays = found_console_displays - allowed_console_displays
    assert not unexpected_displays, (
        f"Untracked ConsoleDisplay() constructors in runtime code: {sorted(unexpected_displays)}"
    )

    unexpected_prints = found_bare_prints - allowed_bare_prints
    assert not unexpected_prints, (
        f"Untracked bare print() calls in runtime code: {sorted(unexpected_prints)}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved_turn", "collision"),
    [(False, False), (True, False), (True, True)],
    ids=["empty", "saved-turn", "colliding-label"],
)
async def test_workbench_ctrl_d_exit_only_offers_resume_for_saved_session(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    saved_turn: bool,
    collision: bool,
) -> None:
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.ui.live.runner import run_live_interactive
    from fast_agent.ui.live.workbench_app import WorkbenchApp
    from tests.support.journal import scripted_agent

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    wb = WorkbenchApp(store=store, reducer=reducer, default_agent="agent")
    async with wb.run_test(size=(80, 20)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+d")
        await pilot.pause()
    assert wb.return_value == "ctrl_d"

    async def _fake_wb_run_async(self: WorkbenchApp) -> str:
        return "ctrl_d"

    monkeypatch.setattr(WorkbenchApp, "run_async", _fake_wb_run_async)
    monkeypatch.setattr("fast_agent.ui.live.runner.unwrap_tty_stream", lambda stream: stream)
    monkeypatch.setenv("TERM", "xterm-256color")

    manager = SessionManager(cwd=tmp_path, home_override=tmp_path, respect_env_override=False)
    session_id = "fb12ac5f000000000000000000000000"
    if collision:
        manager.create_session_with_id("fb12ac5f111111111111111111111111", activate=False)
    session = manager.create_session_with_id(session_id)
    if saved_turn:
        async with scripted_agent(name="agent", enabled=False) as (agent, _):
            agent.load_message_history([Prompt.user("hello"), Prompt.assistant("hi")])
            await session.save_history(agent)

    class _FakeProvider:
        def _agent(self, _name: str) -> None:
            return None

    async def _noop_send(_msg: object, _agent: str) -> str:
        return ""

    await run_live_interactive(
        prompt_provider=_FakeProvider(),
        send_func=_noop_send,
        quiet_send_func=_noop_send,
        default_agent="agent",
        available_agents=["agent"],
        session_manager=manager,
        live_mode="fullscreen",
    )
    manager.close()
    out = capsys.readouterr().out
    assert "Ctrl+D received; exiting fast-agent session." in out
    if saved_turn:
        label = session_id if collision else "jfb12ac"
        assert f"Resume with:\nfast-agent --resume {label}\n" in out
    else:
        assert "Resume with:" not in out


def test_stream_and_workbench_implement_live_frontend_view_directly() -> None:
    """Both StreamSession and WorkbenchApp satisfy LiveFrontendView directly (no wrapper)."""
    from fast_agent.ui.live import runner as runner_mod
    from fast_agent.ui.live.controller import LiveFrontendView
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    assert not hasattr(runner_mod, "_StreamFrontendView")
    assert hasattr(runner_mod, "HostHandoff")

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    session = StreamSession(store, reducer=reducer, output_stream=io.StringIO(), cols=80, rows=24)
    wb = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")

    assert isinstance(session, LiveFrontendView)
    assert isinstance(wb, LiveFrontendView)
    assert not hasattr(store, "raw_stream_mode")
    assert not hasattr(reducer, "set_raw_stream_mode")


def test_host_services_hc_classifier_accepts_single_and_double_quotes() -> None:
    """Shared HC classifier handles both single- and double-quoted sender attributes."""
    from fast_agent.ui.live.host_services import classify_hc_paste, classify_queued_input

    assert classify_hc_paste('<hc from="t28t">hello</hc>') == ("hc_peer", "t28t")
    assert classify_hc_paste("<hc from='t28t'>hello</hc>") == ("hc_peer", "t28t")
    assert classify_hc_paste("<hc>notice</hc>") == ("hc_notice", None)
    assert classify_queued_input("<hc from='peer1'>hi</hc>") == ("hc_peer", "peer1")
    assert classify_queued_input('<hc from="peer2">hi</hc>') == ("hc_peer", "peer2")
    assert classify_queued_input("plain text") == ("user", None)


@pytest.mark.asyncio
async def test_stream_redraw_dedups_frame_inspector_completions_and_stamps_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_redraw() builds frame/inspector/completions at most once and stamps note_rendered()."""
    from fast_agent.ui.live.sheet_host import ListItem, ListSheet, SheetHost

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    store.inspector_open = True
    session = StreamSession(
        store, reducer=reducer, output_stream=io.StringIO(), cols=100, rows=30, no_color=True
    )

    # 1. With no sheet open: _query_completions runs once per _redraw, and composer memoises.
    session.set_buffer("/mo")
    query_calls = 0
    orig_query = session._query_completions

    def _counting_query(*, requested: bool = False):
        nonlocal query_calls
        query_calls += 1
        return orig_query(requested=requested)

    monkeypatch.setattr(session, "_query_completions", _counting_query)
    note_calls: list[float] = []
    orig_note = session._frame_scheduler.note_rendered

    def _counting_note(duration: float = 0.0) -> None:
        note_calls.append(duration)
        orig_note(duration)

    monkeypatch.setattr(session._frame_scheduler, "note_rendered", _counting_note)

    session._redraw(force=True)
    assert query_calls == 1
    assert len(note_calls) == 1

    # Composer memo invalidates when cursor, cols, multiline, or external_wake_active changes.
    first_lines = session._build_composer_lines()
    second_lines = session._build_composer_lines()
    assert first_lines == second_lines
    session._cursor = 1
    assert session._build_composer_lines() != first_lines

    # 2. With a sheet open: host.frame() and _build_inspector_lines() each run once per _redraw.
    host = SheetHost(ListSheet("Pick", [ListItem(key="a", label="Alpha", value="a")]))
    session._active_sheet = host
    frame_calls = 0
    orig_frame = host.frame

    def _counting_frame():
        nonlocal frame_calls
        frame_calls += 1
        return orig_frame()

    monkeypatch.setattr(host, "frame", _counting_frame)

    insp_calls = 0
    orig_insp = session._build_inspector_lines

    def _counting_insp():
        nonlocal insp_calls
        insp_calls += 1
        return orig_insp()

    monkeypatch.setattr(session, "_build_inspector_lines", _counting_insp)

    session._redraw(force=True)
    assert frame_calls == 1
    assert insp_calls == 1
    assert len(note_calls) == 2
