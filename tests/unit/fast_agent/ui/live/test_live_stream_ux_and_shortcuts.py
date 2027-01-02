"""Behavior tests for classic fast-agent + fx + codex stream UX, 110ms spinner cadence, and model shortcuts."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

import pytest

from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting, ReasoningEffortSpec
from fast_agent.llm.text_verbosity import TextVerbositySpec
from fast_agent.ui.live import renderers as renderers_mod
from fast_agent.ui.live.model import (
    SandboxCellItem,
    SessionActivityStore,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import (
    SPINNER_FRAME_SECONDS,
    export_ansi16_lines,
    render_item_parts,
    render_status_bar,
)
from fast_agent.ui.live.runner import build_live_shortcut_callbacks
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.styles import ASCII_GLYPHS, UNICODE_GLYPHS
from tests.unit.fast_agent.ui.live.test_stream_renderer import RecordingStream, VirtualVT

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.llm.reasoning_effort import ReasoningEffortLevel


def test_spinner_cadence_is_110ms_monotonic_and_immune_to_token_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spinner uses classic 110ms wall-clock frames and NEVER speeds up when token chunks stream rapidly."""
    assert SPINNER_FRAME_SECONDS == pytest.approx(0.110)

    clock = [100.0]
    monkeypatch.setattr(renderers_mod.time, "monotonic", lambda: clock[0])

    vt = VirtualVT(cols=90, rows=24)
    rec = RecordingStream(vt)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    renderer = PrimaryStreamRenderer(rec, cols=90, rows=24, glyph_mode="unicode", no_color=True)

    clock[0] = 2 * SPINNER_FRAME_SECONDS + 0.01  # frame 2 -> "⣉⣏⣉⣉⣉⣉⣉"
    reducer.begin_turn("stream fast", agent_name="fast-agent")

    # Simulate 40 rapid LLM token chunks arriving within 20ms (< 110ms frame interval!)
    for i in range(40):
        clock[0] += 0.0005  # +0.5ms per chunk = 20ms total
        reducer.append_prose(f"tok{i} ", agent_name="fast-agent")
        renderer.render(store)

    screen_after_burst = "\n".join(vt.non_empty_lines())
    assert "▏     ⠰⠆▕ writing · 00:00" in screen_after_burst

    # Advance monotonic clock by 110ms -> advances by 1 R->L frame (frame 3 -> "     ⠶ ")!
    clock[0] += SPINNER_FRAME_SECONDS
    renderer.render(store)
    screen_next_frame = "\n".join(vt.non_empty_lines())
    assert "▏     ⠶ ▕ writing · 00:00" in screen_next_frame


class _ConfigurableFakeLLM:
    def __init__(self) -> None:
        self.model_name = "gpt-5"
        self.provider = Provider.RESPONSES
        self.service_tier_supported = True
        self.available_service_tiers = ("fast", "flex")
        self.service_tier: str | None = None
        self.reasoning_effort_spec = ReasoningEffortSpec(
            kind="effort",
            allowed_efforts=["low", "medium", "high"],
            default=ReasoningEffortSetting(kind="effort", value="medium"),
        )
        self.reasoning_effort: ReasoningEffortSetting | None = ReasoningEffortSetting(
            kind="effort", value="medium"
        )
        self.text_verbosity_spec = TextVerbositySpec(
            allowed=("low", "medium", "high"),
            default="medium",
        )
        self.text_verbosity = "medium"
        self.web_search_supported = True
        self.web_search_enabled = False
        self.web_fetch_supported = True
        self.web_fetch_enabled = False
        self.model_info = SimpleNamespace(tdv_flags=(True, True, True), supports_vision=True)

    def set_service_tier(self, value: str | None) -> None:
        self.service_tier = value

    def set_reasoning_effort(self, value: ReasoningEffortSetting | None) -> None:
        self.reasoning_effort = value

    def set_text_verbosity(self, value: str | None) -> None:
        if value is not None:
            self.text_verbosity = value

    def set_web_search_enabled(self, value: bool | None) -> None:
        self.web_search_enabled = bool(value)

    def set_web_fetch_enabled(self, value: bool | None) -> None:
        self.web_fetch_enabled = bool(value)


def test_reasoning_gauge_counts_only_the_active_models_supported_levels() -> None:
    from fast_agent.llm.model_database import ModelDatabase

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    llm = _ConfigurableFakeLLM()
    agent = SimpleNamespace(name="fast-agent", llm=llm, usage_accumulator=None)
    provider = SimpleNamespace(_agent=lambda _n: agent)

    def gauge() -> str:
        reducer.sync_world_from_provider(provider, "fast-agent")
        bar = render_status_bar(store.world, cols=100, glyphs=UNICODE_GLYPHS)
        return bar.plain.split(store.world.model, 1)[1].split(" ", 1)[0]

    llm.model_name = "gpt-6.3-astra"
    params = ModelDatabase.get_model_params(llm.model_name)
    assert params is not None and params.reasoning_effort_spec is not None
    llm.reasoning_effort_spec = params.reasoning_effort_spec
    llm.reasoning_effort = ReasoningEffortSetting(kind="effort", value="low")
    assert gauge() == "⠰"

    # Switching models can add a lower level and remove an intermediate one.
    llm.model_name = "custom"
    llm.reasoning_effort_spec = ReasoningEffortSpec(
        kind="effort", allowed_efforts=["none", "minimal", "low", "high"], allow_auto=True
    )
    assert gauge() == "⠰⠆"
    llm.reasoning_effort = ReasoningEffortSetting(kind="effort", value="high")
    assert gauge() == "⠰⠶"

    llm.model_name = "gpt-6.3-astra"
    llm.reasoning_effort = ReasoningEffortSetting(kind="effort", value="persistent")
    for route in (Provider.RESPONSES, Provider.CODEX_RESPONSES):
        llm.provider = route
        reducer.sync_world_from_provider(provider, "fast-agent")
        for glyphs in (ASCII_GLYPHS, UNICODE_GLYPHS):
            bar = render_status_bar(store.world, cols=100, glyphs=glyphs)
            prefix = ""
            if route is Provider.CODEX_RESPONSES:
                prefix = "inf:" if glyphs is ASCII_GLYPHS else "∞"
            assert f" {prefix}gpt-6.3-astra persistent" in bar.plain
            assert "Codex" not in bar.plain
            assert "API" not in bar.plain


@pytest.mark.asyncio
async def test_f11_toggles_persistent_across_live_views_and_ctrl_x_l() -> None:
    from io import StringIO

    from fast_agent.llm.model_database import ModelDatabase
    from fast_agent.ui.live.controller import LiveSessionController
    from fast_agent.ui.live.status_bar import render_shortcuts_card
    from fast_agent.ui.live.stream_terminal import TerminalInputParser
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    store = SessionActivityStore()
    llm = _ConfigurableFakeLLM()
    llm.model_name = "gpt-6.3-astra"
    agent = SimpleNamespace(name="agent", llm=llm, usage_accumulator=None)
    controller = LiveSessionController(
        store=store,
        reducer=ActivityReducer(store),
        prompt_provider=SimpleNamespace(_agent=lambda name: agent),
        current_agent="agent",
    )

    def select(route: Provider, effort: ReasoningEffortLevel) -> None:
        params = ModelDatabase.get_model_params(llm.model_name, provider=route)
        assert params is not None and params.reasoning_effort_spec is not None
        llm.provider = route
        llm.reasoning_effort_spec = params.reasoning_effort_spec
        llm.reasoning_effort = ReasoningEffortSetting(kind="effort", value=effort)
        controller.sync_world()

    def startup() -> str:
        return render_status_bar(store.world, cols=80, show_startup_hints=True).plain

    def help_card() -> str:
        return "\n".join(row.plain for row in render_shortcuts_card(store.world, cols=120))

    select(Provider.COPILOT, "high")
    assert "F11" not in startup() and "F11" not in help_card()
    stream = StreamSession(store, output_stream=StringIO(), **controller.build_shortcut_callbacks())
    stream.set_buffer("draft")
    parser = TerminalInputParser()

    async def press(keys: bytes) -> None:
        for event in parser.feed(keys):
            await stream.handle_event(event)

    await press(b"\x1b[23~")
    assert store.world.reasoning_effort == "high"
    select(Provider.CODEX_RESPONSES, "xhigh")
    assert "F11 persistent" in startup()
    assert "F11/^x l" in help_card()
    await press(b"\x1b[23~")
    assert store.world.reasoning_effort == "persistent"
    assert "Codex subscription" in (stream._active_toast() or "")
    assert stream.buffer == "draft"

    # A fresh view builds fresh callbacks, but must remember the original effort.
    app = WorkbenchApp(controller=controller, **controller.build_shortcut_callbacks())
    async with app.run_test(size=(120, 32)) as pilot:
        await pilot.press("f11")
        assert store.world.reasoning_effort == "xhigh"
        await pilot.press("ctrl+x", "l")
        assert store.world.reasoning_effort == "persistent"

    select(Provider.RESPONSES, "persistent")
    assert "F11 leave persistent" in startup()
    await press(b"\x18l")
    assert store.world.reasoning_effort == "medium"  # API default, not the Codex selection
    await press(b"\x1b[23~")
    assert "OpenAI API billing" in (stream._active_toast() or "")
    await press(b"\x18l")
    assert store.world.reasoning_effort == "medium"
    select(Provider.RESPONSES, "max")
    await press(b"\x1b[17~")  # F6 cycles into persistent; F11 still restores the prior level.
    assert store.world.reasoning_effort == "persistent"
    await press(b"\x1b[23~")
    assert store.world.reasoning_effort == "max"
    assert stream.buffer == "draft"


@pytest.mark.asyncio
@pytest.mark.parametrize("session_format", [8, None], ids=["v8", "default"])
@pytest.mark.parametrize("during_save", [False, True])
@pytest.mark.parametrize("shortcut", ["on_cycle_reasoning", "on_toggle_persistent"])
async def test_reasoning_shortcut_updates_resume_without_another_turn(
    tmp_path: Path,
    session_format: Literal[8] | None,
    during_save: bool,
    shortcut: Literal["on_cycle_reasoning", "on_toggle_persistent"],
) -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.context import Context
    from fast_agent.llm.model_factory import ModelFactory
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.session import SessionManager

    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        session_format=session_format,
    )
    session = manager.create_session()
    agent = LlmAgent(AgentConfig("worker"), context=Context())
    try:
        await agent.attach_llm(ModelFactory.create_factory("astra?reasoning=max"))
        agent.load_message_history([Prompt.user("first question")])
        callbacks = build_live_shortcut_callbacks(
            prompt_provider=SimpleNamespace(agents={"worker": agent}),
            reducer=ActivityReducer(SessionActivityStore()),
            get_agent_name=lambda: "worker",
            session_manager=manager,
        )
        cycle = callbacks[shortcut]
        if during_save:
            # The save captures the agent synchronously, then yields for staging.
            # Change the selection on that first yield, before either format commits.
            asyncio.get_running_loop().call_soon(cycle)
        await session.save_history(agent)
        if not during_save:
            cycle()

        manager.release_session(session)
        resumed = manager.load_session(session.session_id)
        assert resumed is not None
        saved = resumed.snapshot.continuation.agents["worker"]
        assert saved.model_spec is not None
        resolved = ModelFactory.resolve_model_spec(saved.model_spec)
        assert resolved.provider is Provider.CODEX_RESPONSES
        assert resolved.model_config.reasoning_effort == ReasoningEffortSetting(
            kind="effort", value="persistent"
        )
        assert not list(resumed.directory.glob("*_previous.json"))
    finally:
        await agent.shutdown()
        manager.close()


@pytest.mark.asyncio
async def test_model_shortcuts_shift_tab_f6_f7_f8_f9_ctrl_t_and_f10() -> None:
    """Shift+Tab cycles service_tier (`»`), F6 reasoning (`⠰⠶`), F7 verbosity (`▲`), F8/F9 web tools, Ctrl+T MLT, F10 attachments."""
    vt = VirtualVT(cols=110, rows=24)
    rec = RecordingStream(vt)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    llm = _ConfigurableFakeLLM()
    agent = SimpleNamespace(name="fast-agent", llm=llm, usage_accumulator=None)
    provider = SimpleNamespace(
        _agent=lambda _n: agent, agent_names=lambda: ["fast-agent", "reviewer"]
    )

    reducer.sync_world_from_provider(provider, "fast-agent")
    cur_agent = ["fast-agent"]
    cbs = build_live_shortcut_callbacks(
        prompt_provider=provider,
        reducer=reducer,
        get_agent_name=lambda: cur_agent[0],
        set_agent_name=lambda nxt: cur_agent.__setitem__(0, nxt),
        available_agents=["fast-agent", "reviewer"],
    )

    submitted: list[str] = []

    async def _submit(txt: str) -> int:
        submitted.append(txt)
        return 0

    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=_submit,
        output_stream=rec,
        input_queue=input_q,
        cols=110,
        rows=24,
        on_cycle_service_tier=cbs["on_cycle_service_tier"],
        on_cycle_agent_mode=cbs["on_cycle_agent_mode"],
        on_cycle_reasoning=cbs["on_cycle_reasoning"],
        on_cycle_verbosity=cbs["on_cycle_verbosity"],
        on_cycle_web_search=cbs["on_cycle_web_search"],
        on_cycle_web_fetch=cbs["on_cycle_web_fetch"],
    )

    run_task = asyncio.create_task(session.run())
    try:
        await asyncio.sleep(0.03)
        bar0 = render_status_bar(store.world, cols=110, no_color=True).plain
        assert "TVD" not in bar0
        assert "NRM" not in bar0
        # Off / default modes stay off the bar; glyphs appear only once enabled
        assert "»" not in bar0
        assert "⊕" not in bar0
        assert "⇣" not in bar0
        # Startup dim shortcuts appear on fresh session before any turns
        startup_bar = "\n".join(vt.non_empty_lines())
        assert "? shortcuts" in startup_bar
        assert "F3 view" in startup_bar

        # Shift+Tab (\x1b[Z) cycles service_tier: None -> "fast" -> "flex" -> None
        assert store.world.service_tier is None
        await input_q.put(b"\x1b[Z")
        await asyncio.sleep(0.03)
        assert llm.service_tier == "fast"
        assert store.world.service_tier == "fast"

        await input_q.put(b"\x1b[Z")
        await asyncio.sleep(0.03)
        assert store.world.service_tier == "flex"

        await input_q.put(b"\x1b[Z")
        await asyncio.sleep(0.03)
        assert store.world.service_tier is None

        # F6 (\x1b[17~) cycles reasoning_effort: medium -> high
        await input_q.put(b"\x1b[17~")
        await asyncio.sleep(0.03)
        assert store.world.reasoning_effort == "high"

        # F7 (\x1b[18~) cycles text_verbosity: medium -> high
        await input_q.put(b"\x1b[18~")
        await asyncio.sleep(0.03)
        assert store.world.text_verbosity == "high"

        # F8 (\x1b[19~) & F9 (\x1b[20~) toggle web_search and web_fetch
        await input_q.put(b"\x1b[19~")
        await asyncio.sleep(0.03)
        assert store.world.web_search_enabled is True

        await input_q.put(b"\x1b[20~")
        await asyncio.sleep(0.03)
        assert store.world.web_fetch_enabled is True

        # F10 (\x1b[21~) strips ^file:... tokens while preserving user text
        session._buffer = "check this ^file:/tmp/demo.png please"
        session._cursor = len(session._buffer)
        await input_q.put(b"\x1b[21~")
        await asyncio.sleep(0.03)
        assert session.buffer == "check this please"
        await input_q.put(b"\x03")
        await asyncio.sleep(0.02)

        # Ctrl+T (\x14) toggles multiline: rule breaks with dim multiline hint & prompt switches to ▎
        from fast_agent.ui.live.renderers import render_composer_rule

        await input_q.put(b"\x14")
        await asyncio.sleep(0.03)
        assert session._multiline_mode is True
        screen_txt = "\n".join(vt.non_empty_lines())
        assert "input: multiline (Ctrl+J submits)" in screen_txt
        mlt_rule = render_composer_rule(
            store.world, None, cols=110, multiline=True, no_color=True
        ).plain
        assert "multiline · ctrl+j send · shift/alt+enter newline · ctrl+t" in mlt_rule

        await input_q.put(b"line one\rline two\n")
        await asyncio.sleep(0.04)
        assert submitted == ["line one\nline two"]

        # Normal mode still uses Enter to send, even with a newline in the draft.
        await input_q.put(b"\x14line three\nline four\x1bOP")
        await asyncio.sleep(0.04)
        assert session.buffer == "line three\nline four"
        shortcuts = " ".join(" ".join(vt.non_empty_lines()).split())
        assert "enter send" in shortcuts
        assert "ctrl+j newline" in shortcuts
        await input_q.put(b"\r")
        await asyncio.sleep(0.04)
        assert submitted == ["line one\nline two", "line three\nline four"]
    finally:
        await input_q.put(None)
        await asyncio.wait_for(run_task, timeout=2.0)


@pytest.mark.asyncio
async def test_inline_menu_soft_wrap_and_steering_pop_up() -> None:
    """Inline `/` menu navigates & completes; long drafts soft-wrap without clipping; Up pops queued user steering."""
    vt = VirtualVT(cols=68, rows=24)
    rec = RecordingStream(vt)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    gate = asyncio.Event()
    turn_started = asyncio.Event()
    submitted: list[str] = []

    async def _submit(txt: str) -> int:
        submitted.append(txt)
        if len(submitted) == 1:
            turn_started.set()
            await gate.wait()
        return 0

    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=_submit,
        output_stream=rec,
        input_queue=input_q,
        cols=68,
        rows=24,
        no_color=True,
    )

    run_task = asyncio.create_task(session.run())
    try:
        await asyncio.sleep(0.03)

        # 1. Docked `/` menu above `❯`: typing `/m` shows `/mcp`, `/model`, `/markdown` UNSELECTED until Down!
        await input_q.put(b"/m")
        await asyncio.sleep(0.03)
        screen_menu = "\n".join(vt.non_empty_lines())
        assert "/mcp" in screen_menu
        assert "› /mcp" not in screen_menu
        assert "/model" in screen_menu

        await input_q.put(
            b"\x1b[B\x1b[B\r"
        )  # Down (row 0 /mcp) + Down (row 1 /model) + Enter -> /model
        await asyncio.sleep(0.03)
        assert session.buffer == "/model "
        await input_q.put(b"\x03")
        await asyncio.sleep(0.02)

        # 2. Long draft on 68-col split wraps cleanly across 2+ physical rows without `…` truncation!
        long_draft = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon"
        await input_q.put(long_draft.encode("utf-8"))
        await asyncio.sleep(0.03)
        screen_wrap = "\n".join(vt.non_empty_lines())
        assert "upsilon" in screen_wrap
        assert "…" not in screen_wrap
        await input_q.put(b"\x03")
        await asyncio.sleep(0.02)

        # 3. Start turn 1, queue a steering message (`┋`), then press Up on empty buffer to pop it back for editing!
        await input_q.put(b"first task\r")
        await asyncio.wait_for(turn_started.wait(), timeout=2.0)

        await input_q.put(b"wait use pytest instead\r")
        await asyncio.sleep(0.03)
        assert len(store.queued_inputs) == 1
        assert "┋ you: wait use pytest instead" in "\n".join(vt.non_empty_lines())

        # Press Up on empty composer -> pops queued steering back into buffer!
        await input_q.put(b"\x1b[A")
        await asyncio.sleep(0.03)
        assert len(store.queued_inputs) == 0
        assert session.buffer == "wait use pytest instead"

        gate.set()
    finally:
        gate.set()
        await input_q.put(None)
        await asyncio.wait_for(run_task, timeout=2.0)


def test_progressive_paragraph_commit_and_quiet_recovered_child_failure() -> None:
    """Completed \n\n paragraphs commit to scrollback mid-stream (never splitting fences); recovered child errors stay dim."""
    vt = VirtualVT(cols=80, rows=16)
    rec = RecordingStream(vt)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    renderer = PrimaryStreamRenderer(rec, cols=80, rows=16, glyph_mode="unicode", no_color=False)

    reducer.begin_turn("write report", agent_name="analyst")
    reducer.append_prose(
        "First paragraph complete.\n\nSecond paragraph still ", agent_name="analyst"
    )
    renderer.render(store)

    assert store.active_turn is not None
    prose_item = store.active_turn.items[-1]
    assert renderer._partial_prose_chars.get(prose_item.item_id, 0) > 0

    # Unclosed code fence with internal blank line must NOT commit mid-fence!
    store2 = SessionActivityStore()
    reducer2 = ActivityReducer(store2)
    vt2 = VirtualVT(cols=80, rows=16)
    renderer2 = PrimaryStreamRenderer(RecordingStream(vt2), cols=80, rows=16, no_color=True)
    reducer2.begin_turn("code", agent_name="fast-agent")
    reducer2.append_prose("```python\nx = 1\n\ny = 2", agent_name="fast-agent")
    renderer2.render(store2)
    assert store2.active_turn is not None
    prose2 = store2.active_turn.items[-1]
    assert renderer2._partial_prose_chars.get(prose2.item_id, 0) == 0

    # Quiet recovered child failure: child failed inside a completed sandbox cell -> dim (NOT red \x1b[31m)!
    store3 = SessionActivityStore()
    reducer3 = ActivityReducer(store3)
    reducer3.begin_turn("try command", agent_name="fast-agent")
    reducer3.start_sandbox_cell(
        "tu-ok", code="r = await settle(shell(command='false'))", agent_name="fast-agent"
    )
    reducer3.start_sandbox_child_call(
        "c1", "shell", {"command": "false"}, parent_tool_use_id="tu-ok"
    )
    reducer3.finish_sandbox_child_call("c1", result_text="exit 1", is_error=True, duration_ms=12.0)
    reducer3.finish_sandbox_cell(
        "tu-ok", result_text="Script completed in 0.04s (1 call, 1 failed)", is_error=False
    )
    assert store3.active_turn is not None
    recovered_cell = next(i for i in store3.active_turn.items if isinstance(i, SandboxCellItem))
    parts_ok = render_item_parts(
        recovered_cell, cols=80, detail="detail", glyphs=UNICODE_GLYPHS, no_color=False
    )
    ansi_ok = "\n".join(export_ansi16_lines([p.text for p in parts_ok], cols=80, no_color=False))
    assert "\x1b[31m" not in ansi_ok and ";31m" not in ansi_ok

    # Unrecovered cell failure: parent sandbox cell failed -> red error styling IS used!
    recovered_cell.state = "failed"
    recovered_cell.error_headline = "RuntimeError: boom"
    parts_fail = render_item_parts(
        recovered_cell, cols=80, detail="detail", glyphs=UNICODE_GLYPHS, no_color=False
    )
    ansi_fail = "\n".join(
        export_ansi16_lines([p.text for p in parts_fail], cols=80, no_color=False)
    )
    assert "31m" in ansi_fail


@pytest.mark.asyncio
async def test_live_image_paste_end_to_end_and_mouse_focus_quietness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Verify clipboard/path image paste -> multimodal PromptMessageExtended in StreamSession & WorkbenchApp,
    truthful `sending` -> `thinking` phase transitions, and zero mouse/focus event spam across connected screens.
    """
    import base64
    from pathlib import Path

    from textual import events

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.ui.live.fullscreen import _build_hangup_safe_linux_driver_class
    from fast_agent.ui.live.runner import resolve_live_turn_input
    from fast_agent.ui.live.stream_session import (
        KeyEvent,
        PasteEvent,
        StreamSession,
        TerminalInputParser,
    )
    from fast_agent.ui.live.widgets import LiveComposer, UserPromptWidget
    from fast_agent.ui.live.workbench_app import WorkbenchApp
    from fast_agent.ui.prompt import clipboard_image as clip_mod
    from fast_agent.ui.prompt.clipboard_image import PastedClipboardImage

    tmp_dir = Path(tmp_path)

    # Minimal valid 1x1 PNG
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
    clip_png = tmp_dir / "fast-agent-clipboard-test123.png"
    clip_png.write_bytes(png_bytes)
    herdr_png = tmp_dir / "herdr-core" / "sess1" / "files" / "term1" / "shot.png"
    herdr_png.parent.mkdir(parents=True)
    herdr_png.write_bytes(png_bytes)

    monkeypatch.setattr(
        clip_mod,
        "paste_clipboard_image_to_temp_png",
        lambda: PastedClipboardImage(path=clip_png, width=1, height=1),
    )

    # 1. Input decoder: Ctrl+V (\x16), Alt+V (\x1bv), CSI-u Ctrl+V, and stray X10/SGR mouse sequences
    dec = TerminalInputParser()
    evs = dec.feed(b"\x16\x1bv\x1b[118;5u\x1b[<35;40;12M\x1b[M !!")
    assert [getattr(e, "name", None) for e in evs] == ["ctrl_v", "alt_v", "ctrl_v"]

    # 2. StreamSession: Ctrl+V attaches clipboard image, empty PasteEvent attaches clipboard image,
    #    and focus_in with unchanged terminal size writes ZERO spurious redraw bytes!
    vt = VirtualVT(cols=90, rows=24)
    rec = RecordingStream(vt)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    renderer = PrimaryStreamRenderer(rec, cols=90, rows=24, glyph_mode="unicode", no_color=True)
    sess = StreamSession(
        store,
        reducer=reducer,
        renderer=renderer,
        output_stream=rec,
        enable_clipboard_image_paste=True,
    )
    sess._redraw(force=True)
    frames_before_focus = len(rec.frames)
    await sess.handle_event(KeyEvent("focus_in"))
    assert len(rec.frames) == frames_before_focus

    await sess.handle_event(KeyEvent("ctrl_v"))
    assert sess.buffer == "[clipboard.png] "
    assert f"^file:{clip_png}" in sess.expanded_buffer
    sess.set_buffer("")
    await sess.handle_event(PasteEvent(""))
    assert sess.buffer == "[clipboard.png] "
    assert f"^file:{clip_png}" in sess.expanded_buffer

    # Resolve live turn input -> multimodal PromptMessageExtended containing real ImageContent + clean chip!
    payload, display_label, chips, warnings = await resolve_live_turn_input(
        f"inspect this {sess.expanded_buffer.strip()}",
        prompt_provider=None,
        agent_name="fast-agent",
    )
    assert not warnings
    assert display_label == "inspect this"
    assert chips == ["clipboard.png"]
    assert isinstance(payload, PromptMessageExtended)
    assert any(getattr(b, "type", None) == "image" for b in payload.content)

    # 3. WorkbenchApp: button-motion mouse mode (`?1002h`, NEVER `?1003h` free-motion!) + image paste -> send_func
    drv_cls = _build_hangup_safe_linux_driver_class()
    assert drv_cls is not None
    written_seqs: list[str] = []
    dummy_drv: Any = object.__new__(drv_cls)
    dummy_drv._mouse = True
    dummy_drv.write = lambda data: written_seqs.append(data)
    dummy_drv.flush = lambda: None
    dummy_drv._enable_mouse_support()
    joined_mouse = "".join(written_seqs)
    assert "\x1b[?1000h" in joined_mouse
    assert "\x1b[?1002h" in joined_mouse
    assert "\x1b[?1006h" in joined_mouse
    assert "\x1b[?1003h" not in joined_mouse
    assert "\x1b[?1003l" in joined_mouse
    assert "\x1b[?1015h" not in joined_mouse
    assert "\x1b[?1015l" in joined_mouse

    sent_payloads: list[object] = []

    async def _fake_send(msg: object, _agent: str = "agent") -> str:
        sent_payloads.append(msg)
        return "ok"

    wb_store = SessionActivityStore()
    wb_reducer = ActivityReducer(wb_store)
    app = WorkbenchApp(
        send_func=_fake_send,
        store=wb_store,
        reducer=wb_reducer,
        default_agent="agent",
    )
    async with app.run_test(size=(100, 28)) as pilot:
        await pilot.pause()
        from fast_agent.ui.live.widgets import _ComposerTextArea

        comp = app.query_one("#live-composer", LiveComposer)
        ta = comp.query_one("#composer-input", _ComposerTextArea)
        # Paste Herdr image path via bracketed paste -> inserts compact `[shot.png]` token
        ta._on_paste(events.Paste(str(herdr_png)))
        await pilot.pause()
        assert comp.text == "[shot.png] "
        assert f"^file:{herdr_png}" in comp.expanded_text

        # Submit turn -> delivers multimodal PromptMessageExtended to send_func and renders `[shot.png]` chip
        await app._execute_single_turn(f"check screenshot {comp.expanded_text.strip()}")
        await pilot.pause()
        assert len(sent_payloads) == 1
        assert isinstance(sent_payloads[0], PromptMessageExtended)
        assert any(getattr(b, "type", None) == "image" for b in sent_payloads[0].content)
        up_w = app.query_one(UserPromptWidget)
        assert up_w.item.text == "check screenshot"
        assert up_w.item.attachments == ["shot.png"]

    # 4. Phase transitions: `sending` on turn start -> `running` on tool -> `sending` after tool -> `thinking` on reasoning
    p_store = SessionActivityStore()
    p_red = ActivityReducer(p_store)
    p_red.begin_turn("run check")
    assert p_store.world.phase == "sending"
    p_red.start_tool_call("shell", {"command": "ls"}, tool_use_id="t1")
    assert p_store.world.phase == "running"
    p_red.finish_tool_call("t1", result_text="done")
    assert p_store.world.phase == "sending"
    p_red.append_reasoning("Evaluating output")
    assert p_store.world.phase == "thinking"
