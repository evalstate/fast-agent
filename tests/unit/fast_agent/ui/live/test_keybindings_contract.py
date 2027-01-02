"""Contract & Textual Pilot tests for live TUI keybindings, [Tab] nav, Ctrl+X prefix, and UX polish."""

from __future__ import annotations

import asyncio
from io import StringIO
from typing import Any

import pytest
from textual.binding import Binding

from fast_agent.command_actions.models import PluginCommandActionSpec
from fast_agent.ui.live.keymap_spec import (
    CTRL_X_SPECS,
    FORBIDDEN_TUI_KEYS,
    RESERVED_CTRL_X_SECOND_KEYS,
    RESERVED_LIVE_KEYS,
    WORKBENCH_KEY_SPECS,
    build_shortcuts_card_rows,
    is_forbidden_tui_key,
    is_never_sole_binding_key,
)
from fast_agent.ui.live.model import (
    AssistantProseItem,
    QueuedInputMessage,
    ReasoningItem,
    RequestInferenceMetrics,
    SessionActivityStore,
    SubagentGroupItem,
    SubagentRow,
    ToolRowItem,
    TurnRecord,
)
from fast_agent.ui.live.plugin_keymap import PluginKeyBinding, build_plugin_keymap
from fast_agent.ui.live.sheet_host import KeyEvent, SheetFrame, SheetStep, TextEvent
from fast_agent.ui.live.status_bar import render_shortcuts_card
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.widgets import (
    ChromeStatic,
    InspectorPanel,
    SubagentGroupWidget,
    _ComposerTextArea,
)
from fast_agent.ui.live.workbench_app import (
    _EXPANDABLE_WIDGET_TYPES,
    EarlierTurnsBanner,
    WorkbenchApp,
)
from fast_agent.ui.prompt.editor import EditorOutcome


def _make_store_with_cards() -> SessionActivityStore:
    store = SessionActivityStore()
    store.world.agent_name = "test-agent"
    store.world.model = "claude-sonnet-4-5"
    t1 = TurnRecord(turn_id="turn-1", turn_number=1, phase="done", ended_at=1.0)
    t1.items.append(ReasoningItem(item_id="r-1", turn_id="turn-1", text="thinking step 1"))
    t1.items.append(
        ToolRowItem(
            item_id="tc-1",
            turn_id="turn-1",
            tool_name="read_file",
            state="completed",
            result_text="file contents line 1\nline 2",
        )
    )
    t2 = TurnRecord(turn_id="turn-2", turn_number=2, phase="done", ended_at=2.0)
    t2.items.append(
        ToolRowItem(
            item_id="tc-2",
            turn_id="turn-2",
            tool_name="execute",
            state="completed",
            result_text="command output",
        )
    )
    t2.items.append(
        AssistantProseItem(
            item_id="ap-2", turn_id="turn-2", markdown_text="All done!", finalized=True
        )
    )
    store.turns.extend([t1, t2])
    return store


# ---------------------------------------------------------------------------
# 1. Registry & Forbidden / Non-Alt Primary Contracts
# ---------------------------------------------------------------------------


def test_no_forbidden_keys_in_keymap_spec_or_workbench_bindings() -> None:
    """No key in keymap_spec or WorkbenchApp.BINDINGS may be in FORBIDDEN_TUI_KEYS or ctrl+shift+*."""
    for spec in WORKBENCH_KEY_SPECS:
        for k in (*spec.keys, *spec.aliases):
            assert not is_forbidden_tui_key(k), f"Forbidden key {k!r} in WORKBENCH_KEY_SPECS"
            assert k.lower() not in FORBIDDEN_TUI_KEYS

    for binding in WorkbenchApp.BINDINGS:
        key = binding.key if isinstance(binding, Binding) else binding[0]
        assert not is_forbidden_tui_key(key), f"Forbidden key {key!r} in WorkbenchApp.BINDINGS"
        assert key.lower() not in ("ctrl+e", "ctrl+y", "ctrl+d", "ctrl+q")


def test_every_alt_or_ctrl_arrow_action_has_non_alt_primary() -> None:
    """Every action bound to Alt+* or Ctrl+Up/Down must have a non-Alt/non-restricted primary."""
    ctrl_x_actions = {spec.action for spec in CTRL_X_SPECS}
    direct_safe_actions: set[str] = set()
    for spec in WORKBENCH_KEY_SPECS:
        for k in spec.keys:
            if not is_never_sole_binding_key(k):
                direct_safe_actions.add(spec.action)

    # Scroll actions share scroll_transcript_page as primary for scroll_transcript_lines
    scroll_line_actions = {"scroll_transcript_lines(-4)", "scroll_transcript_lines(4)"}

    for spec in WORKBENCH_KEY_SPECS:
        for k in (*spec.keys, *spec.aliases):
            if is_never_sole_binding_key(k):
                has_safe = (
                    spec.action in direct_safe_actions
                    or spec.action in ctrl_x_actions
                    or spec.action in scroll_line_actions
                )
                assert has_safe, (
                    f"Action {spec.action!r} with restricted key {k!r} has no safe primary binding"
                )


def test_plugin_cannot_intercept_distinct_ctrl_m_newline() -> None:
    command = PluginCommandActionSpec(name="custom", handler="h:f", key="c-m", description="plugin")
    keymap = build_plugin_keymap({"custom": command})
    assert not keymap.bindings
    assert any("built-in ctrl_m" in conflict for conflict in keymap.conflicts)


def test_plugin_keymap_reserves_builtin_ctrl_x_second_keys() -> None:
    """Plugin bindings on built-in ^x second keys are rejected with a conflict notice; others work."""
    assert "ctrl_x" not in RESERVED_LIVE_KEYS
    assert "e" in RESERVED_CTRL_X_SECOND_KEYS
    assert "y" in RESERVED_CTRL_X_SECOND_KEYS

    km = build_plugin_keymap(
        {
            "bad_editor": PluginCommandActionSpec(
                name="bad_editor", handler="h:f", key="c-x e", description="conflict"
            ),
            "bad_ctrl_editor": PluginCommandActionSpec(
                name="bad_ctrl_editor", handler="h:f", key="c-x c-e", description="conflict ctrl"
            ),
            "good_custom": PluginCommandActionSpec(
                name="good_custom", handler="h:f", key="c-x z", description="custom plugin"
            ),
        }
    )
    bound_cmds = {b.command for b in km.bindings}
    assert "/good_custom" in bound_cmds
    assert "/bad_editor" not in bound_cmds
    assert "/bad_ctrl_editor" not in bound_cmds
    assert len(km.conflicts) == 2
    assert all("^x e" in c for c in km.conflicts)


def test_shortcuts_card_shows_herdr_address_only_when_present() -> None:
    world = SessionActivityStore().world
    assert not any("herdr:" in row.plain for row in render_shortcuts_card(world, cols=80))

    world.herdr_terminal_id = " t42 "
    for mode in ("fullscreen", "scrollback"):
        rows = render_shortcuts_card(world, cols=80, view_mode=mode, max_rows=12)
        footer = " ".join(row.plain for row in rows).partition("env ")[2]
        assert "herdr: t42" in footer


def test_shortcuts_card_tracks_the_active_session_with_or_without_herdr(tmp_path) -> None:
    from types import SimpleNamespace

    from fast_agent.session import SessionManager
    from fast_agent.ui.live.controller import LiveSessionController
    from fast_agent.ui.live.reducer import ActivityReducer

    manager = SessionManager(cwd=tmp_path, home_override=tmp_path, respect_env_override=False)
    store = SessionActivityStore()
    controller = LiveSessionController(
        store=store,
        reducer=ActivityReducer(store),
        prompt_provider=SimpleNamespace(_agent=lambda name: None),
        session_manager=manager,
    )

    def card() -> str:
        controller.sync_world()
        rows = render_shortcuts_card(store.world, cols=80, max_rows=12)
        return "\n".join(row.plain for row in rows)

    try:
        session = manager.create_session_with_id("fb12ac5f000000000000000000000000")
        assert "session: jfb12ac" in card()
        assert store.world.session_id == session.session_id
        store.world.herdr_terminal_id = "t42"
        assert "herdr: t42 · session: jfb12ac" in card()
        manager.release_session(session)
        assert "session:" not in card()
    finally:
        manager.close()


def test_shortcuts_card_grouped_by_intent_and_macos_hints() -> None:
    """Shortcuts card renders a framed multi-column layout without truncating sections."""
    store = _make_store_with_cards()
    store.world.version = "0.10.82"
    lines = render_shortcuts_card(store.world, cols=110, view_mode="fullscreen")
    plain = "\n".join(ln.plain for ln in lines)
    assert lines[0].plain.startswith("╭") and lines[0].plain.endswith("╮")
    assert lines[-1].plain.startswith("╰") and lines[-1].plain.endswith("╯")
    for section in ("send", "edit", "find", "move", "copy", "model", "view", "^x", "exit"):
        assert section in plain
    # ^x chords and version wrap instead of being clipped with ellipsis.
    assert "0-9 = F-keys" in plain
    assert "fast-agent 0.10.82" in plain

    normal_card = " ".join(plain.split())
    assert "enter send" in normal_card
    assert "ctrl+j newline" in normal_card
    assert "shift/alt+enter newline" in normal_card
    assert "ctrl+m newline if distinct" in normal_card

    multiline_card = " ".join(
        " ".join(row.plain.split())
        for row in render_shortcuts_card(store.world, cols=110, multiline=True)
    )
    assert "ctrl+j send" in multiline_card
    assert "enter newline" in multiline_card
    assert "shift/alt+enter newline" in multiline_card
    assert "ctrl+m newline if distinct" in multiline_card

    # Tight vertical budget still preserves the frame and stays within max_rows.
    capped = render_shortcuts_card(store.world, cols=80, view_mode="scrollback", max_rows=12)
    assert len(capped) <= 12
    assert capped[0].plain.startswith("╭")
    assert capped[-1].plain.startswith("╰")

    mac_rows = build_shortcuts_card_rows(is_macos=True)
    mac_text = " ".join(k for _, items in mac_rows for k, _, _ in items)
    assert "F6 (^x 6)" in mac_text
    assert "F3 (^x 3)" in mac_text


@pytest.mark.asyncio
async def test_shortcuts_overlay_floats_without_shifting_composer() -> None:
    """Opening `?` pops up a centered overlay layer without displacing the composer."""
    from fast_agent.ui.live.widgets import LiveComposer

    app = WorkbenchApp(store=_make_store_with_cards())
    async with app.run_test(size=(110, 32)) as pilot:
        await pilot.pause()
        composer = app.query_one("#live-composer", LiveComposer)
        overlay = app.query_one("#shortcuts-overlay")
        panel = app.query_one("#shortcuts-panel")
        initial_composer_y = composer.region.y
        assert overlay.display is False

        await pilot.press("question_mark")
        await pilot.pause()
        assert app.shortcuts_open is True
        assert overlay.display is True
        assert panel.display is True
        # Composer stays anchored at the bottom; card floats centered over the screen.
        assert composer.region.y == initial_composer_y
        assert panel.region.x > 0
        assert panel.region.y > 0

        # Esc closes the overlay cleanly.
        await pilot.press("escape")
        await pilot.pause()
        assert app.shortcuts_open is False
        assert overlay.display is False
        assert panel.display is False


# ---------------------------------------------------------------------------
# 2. Ctrl+Q Unbound
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_q_does_not_quit_workbench_app() -> None:
    """Inherited App.BINDINGS ctrl+q must be unbound and never quit WorkbenchApp."""
    app = WorkbenchApp(store=_make_store_with_cards())
    assert "ctrl+q" not in app._bindings.key_to_bindings
    assert app.check_action("quit", ()) is False

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+q")
        await pilot.pause()
        assert app.is_running
        assert not app._stopping


# ---------------------------------------------------------------------------
# 3. Readline-Faithful Composer & Word-Jump Fix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_composer_readline_keys_and_herdr_word_jump() -> None:
    """Ctrl+A, Ctrl+E, Ctrl+D (non-empty), Ctrl+Y, Alt+B, Alt+F edit the composer normally."""
    app = WorkbenchApp(store=_make_store_with_cards())
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#composer-input", _ComposerTextArea)
        ta.focus()
        ta.insert("hello world")
        await pilot.pause()

        # Ctrl+A -> line start
        await pilot.press("ctrl+a")
        await pilot.pause()
        assert ta.cursor_location == (0, 0)

        # Alt+F -> word right (Herdr Option/Ctrl+Right rewrite)
        await pilot.press("alt+f")
        await pilot.pause()
        assert ta.cursor_location[1] >= 5

        # Alt+B -> word left (Herdr Option/Ctrl+Left rewrite)
        await pilot.press("alt+b")
        await pilot.pause()
        assert ta.cursor_location == (0, 0)

        # Ctrl+D on non-empty draft -> delete_right (does NOT exit app!)
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert app.is_running
        assert ta.text == "ello world"

        # Ctrl+E -> end of line (does NOT open external editor)
        await pilot.press("ctrl+e")
        await pilot.pause()
        assert ta.cursor_location == (0, len(ta.text))

        # Ctrl+E again at EOL while at live bottom -> migration toast once
        await pilot.press("ctrl+e")
        await pilot.pause()
        assert "editor is now ^x e" in app._toast_text

        # Ctrl+Z undo + Ctrl+Y redo
        ta.history.checkpoint()
        ta.insert("!")
        assert ta.text == "ello world!"
        await pilot.press("ctrl+z")
        await pilot.pause()
        assert ta.text == "ello world"
        await pilot.press("ctrl+y")
        await pilot.pause()
        assert ta.text == "ello world!"

        # Ctrl+Y with empty redo stack -> migration toast once
        await pilot.press("ctrl+y")
        await pilot.pause()
        assert "copy latest is now ^x y" in app._toast_text


# ---------------------------------------------------------------------------
# 4. [Tab] / [Shift+Tab] & Transcript Navigation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tab_nav_direction_clamp_shift_tab_and_subagent_group() -> None:
    """Empty composer Tab enters nav at newest card, 2nd Tab moves older, clamps at top, Shift+Tab returns."""
    assert SubagentGroupWidget in _EXPANDABLE_WIDGET_TYPES

    store = _make_store_with_cards()
    store.turns[-1].items.append(
        SubagentGroupItem(
            item_id="sg-1",
            turn_id="turn-2",
            rows={"row-1": SubagentRow(row_id="row-1", label="worker-1", state="completed")},
        )
    )
    app = WorkbenchApp(store=store)
    async with app.run_test(size=(110, 35)) as pilot:
        await pilot.pause()
        ta = app.query_one("#composer-input", _ComposerTextArea)
        ta.focus()
        await pilot.pause()

        expandables = app._list_expandable_widgets()
        assert len(expandables) >= 3
        assert any(isinstance(w, SubagentGroupWidget) for w in expandables)

        # 1st Tab on empty composer -> newest expandable card
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is expandables[-1]

        # Keybar shows NAV i/n
        keybar = app.query_one("#keybar", ChromeStatic)
        keybar_txt = str(keybar.render())
        assert f"NAV {len(expandables)}/{len(expandables)}" in keybar_txt

        # 2nd Tab -> next older card
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is expandables[-2]

        # Press Tab repeatedly until oldest card -> clamps (does NOT wrap to composer!)
        for _ in range(len(expandables) + 2):
            await pilot.press("tab")
            await pilot.pause()
        assert app.focused is expandables[0]
        assert "top" in app._toast_text

        # Shift+Tab walks forward toward composer and returns home
        for _ in range(len(expandables)):
            await pilot.press("shift+tab")
            await pilot.pause()
        assert app.focused is ta

        # Non-empty composer Shift+Tab NEVER leaks focus
        ta.insert("hello")
        await pilot.pause()
        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.focused is ta

        # Non-empty composer Tab with nothing to complete stays in composer
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is ta
        assert "nothing to complete" in app._toast_text


@pytest.mark.asyncio
async def test_earlier_turns_banner_tab_direction_matches_cards() -> None:
    """EarlierTurnsBanner Tab clamps at top (-1) and Shift+Tab moves to newer (+1)."""
    store = _make_store_with_cards()
    # Add enough turns so EarlierTurnsBanner is mounted when window is capped
    for i in range(3, 18):
        t = TurnRecord(turn_id=f"turn-{i}", turn_number=i, phase="done", ended_at=float(i))
        t.items.append(
            ToolRowItem(
                item_id=f"tc-{i}",
                turn_id=f"turn-{i}",
                tool_name="echo",
                state="completed",
                result_text="ok",
            )
        )
        store.turns.append(t)

    app = WorkbenchApp(store=store)
    app._dom_window_turns = 2
    async with app.run_test(size=(110, 35)) as pilot:
        await pilot.pause()
        expandables = app._list_expandable_widgets()
        assert isinstance(expandables[0], EarlierTurnsBanner)
        expandables[0].focus()
        await pilot.pause()

        # Tab on EarlierTurnsBanner -> -1 (clamps on banner, flashes load-earlier hint)
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is expandables[0]
        assert "enter loads earlier" in app._toast_text

        # Shift+Tab on EarlierTurnsBanner -> +1 (next newer card)
        await pilot.press("shift+tab")
        await pilot.pause()
        assert app.focused is expandables[1]


# ---------------------------------------------------------------------------
# 5. Ctrl+X Prefix, Which-Key Strip, Selection-Aware Cut, Plugin Merge
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_x_prefix_strip_actions_selection_cut_and_unknown_swallow() -> None:
    """Ctrl+X shows strip, dispatches ^x e / ^x ^E / ^x y, cuts on selection, swallows unknown."""
    editor_calls: list[str] = []

    def fake_editor(text: str, cursor: int) -> EditorOutcome:
        editor_calls.append(text)
        return EditorOutcome(text=text + " edited", cursor=cursor, changed=True)

    copied: list[str] = []
    plugin_km = build_plugin_keymap(
        {
            "myplug": PluginCommandActionSpec(
                name="myplug", handler="h:f", key="c-x p", description="run plug"
            )
        }
    )
    plugin_hits: list[PluginKeyBinding] = []

    async def on_plug(binding: PluginKeyBinding) -> None:
        plugin_hits.append(binding)

    app = WorkbenchApp(
        store=_make_store_with_cards(),
        editor_fn=fake_editor,
        copy_fn=lambda s: copied.append(s) or True,
        plugin_keymap=plugin_km,
        on_plugin_shortcut=on_plug,
    )
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#composer-input", _ComposerTextArea)
        ta.focus()
        await pilot.pause()

        # 1. Press Ctrl+X -> pending strip visible in #keybar, plugin item included
        await pilot.press("ctrl+x")
        await pilot.pause()
        assert app._ctrl_x_pending is True
        keybar_txt = str(app.query_one("#keybar", ChromeStatic).render())
        assert "^x" in keybar_txt
        assert "e editor" in keybar_txt

        # Cancel with Esc
        await pilot.press("escape")
        await pilot.pause()
        assert app._ctrl_x_pending is False

        # 2. ^x e triggers editor
        await pilot.press("ctrl+x", "e")
        await pilot.pause()
        assert len(editor_calls) == 1

        # 3. ^x ^E (Ctrl held) also triggers editor
        await pilot.press("ctrl+x", "ctrl+e")
        await pilot.pause()
        assert len(editor_calls) == 2

        # 4. ^x y triggers copy latest
        await pilot.press("ctrl+x", "y")
        await pilot.pause()
        assert app.last_copied_text is not None

        # 5. Unknown ^x z is swallowed without inserting 'z' into composer
        before_text = ta.text
        await pilot.press("ctrl+x", "z")
        await pilot.pause()
        assert ta.text == before_text
        assert "^x z undefined" in app._toast_text

        # 6. Plugin c-x p dispatches plugin command
        await pilot.press("ctrl+x", "p")
        await pilot.pause()
        assert [b.command for b in plugin_hits] == ["/myplug"]

        # 7. Non-empty text selection: Ctrl+X cuts instead of entering prefix!
        ta.load_text("abcdef")
        ta.selection = ((0, 0), (0, 3))
        await pilot.press("ctrl+x")
        await pilot.pause()
        assert app._ctrl_x_pending is False
        assert ta.text == "def"


# ---------------------------------------------------------------------------
# 6. InspectorPanel [ / ] Turn Stepping
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workbench_handoff_keeps_editing_draft_with_inspector_visible() -> None:
    store = SessionActivityStore()
    store.inspector_open = True
    app = WorkbenchApp(store=store, initial_draft="items")
    async with app.run_test(size=(110, 35)) as pilot:
        draft = app.query_one("#composer-input", _ComposerTextArea)
        await pilot.press("left_square_bracket", "2", "right_square_bracket")
        assert draft.text == "items[2]"
        assert store.inspector_open and store.inspector_tab == "inference"

        await pilot.press("f4", "f4", "2")
        assert store.inspector_tab == "cost"
        assert draft.text == "items[2]"


@pytest.mark.asyncio
async def test_inspector_bracket_keys_step_turns() -> None:
    """InspectorPanel matches left_square_bracket / right_square_bracket to step turns."""
    store = _make_store_with_cards()
    for turn in store.turns:
        turn.hops.append(RequestInferenceMetrics(1, turn.turn_id, "dev", input_tokens=1234))
    app = WorkbenchApp(store=store)
    async with app.run_test(size=(110, 35)) as pilot:
        await pilot.press("f4")
        inspector = app.query_one("#inspector-panel", InspectorPanel)

        def screen() -> str:
            return "\n".join(strip.text for strip in app.screen._compositor.render_strips())

        assert screen().index("Turn 2") < screen().index("Turn 1")
        await pilot.press("left_square_bracket")
        assert "Turn 1 · history" in screen()
        assert "Turn 2" not in screen()
        assert inspector._selected_turn() is store.turns[0]
        await pilot.press("right_square_bracket")
        assert "Turn 2" in screen()
        await pilot.press("left_square_bracket", "home")
        assert "Turn 2" in screen()
        assert "· history" not in screen()


# ---------------------------------------------------------------------------
# 7. Double-End / Ctrl+E at EOL Jumps to Live
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_double_end_and_ctrl_e_at_eol_jump_to_live() -> None:
    """Pressing End or Ctrl+E at EOL while scrolled up jumps back to live bottom."""
    app = WorkbenchApp(store=_make_store_with_cards())
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#composer-input", _ComposerTextArea)
        ta.focus()
        ta.insert("abc")
        ta.move_cursor((0, 0))
        app._sticky_bottom = False

        # First End moves to EOL (stays unsticky)
        await pilot.press("end")
        await pilot.pause()
        assert ta.cursor_location == (0, 3)
        assert app._sticky_bottom is False

        # Second End at EOL jumps to live
        await pilot.press("end")
        await pilot.pause()
        assert app._sticky_bottom is True

        # Same with Ctrl+E when already at EOL
        app._sticky_bottom = False
        await pilot.press("ctrl+e")
        await pilot.pause()
        assert app._sticky_bottom is True


# ---------------------------------------------------------------------------
# 8. Ctrl+D Busy Confirmation, Undoable Ctrl+C Clear, Esc Safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_d_busy_confirm_ctrl_c_undoable_and_esc_safety() -> None:
    """Ctrl+D requires 2nd press while busy/queued; Ctrl+C clear is undoable; Esc with draft won't cancel turn."""
    store = _make_store_with_cards()
    cancelled: list[bool] = []
    app = WorkbenchApp(store=store)
    app._external_cancel_turn = lambda: cancelled.append(True) or True

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#composer-input", _ComposerTextArea)
        ta.focus()

        # Simulate active turn
        running_task = asyncio.create_task(asyncio.sleep(10))
        app._active_turn_task = running_task
        ta.insert("draft in progress")
        await pilot.pause()

        # Esc with non-empty draft does NOT cancel running turn
        await pilot.press("escape")
        await pilot.pause()
        assert not running_task.cancelled()
        assert cancelled == []

        # Clear draft with Ctrl+C when idle -> undoable via Ctrl+Z
        running_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running_task
        app._active_turn_task = None
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert ta.text == ""
        assert "ctrl+z restores" in app._toast_text

        await pilot.press("ctrl+z")
        await pilot.pause()
        assert ta.text == "draft in progress"

        # Empty composer + non-empty queue: 1st Ctrl+D asks for confirmation, does NOT exit
        ta.load_text("")
        store.queued_inputs.append(
            QueuedInputMessage(queue_id="q1", text="next", source="user", sender=None)
        )
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert app.is_running
        assert not app._stopping
        assert "ctrl+d again to exit" in app._toast_text


# ---------------------------------------------------------------------------
# 9. StreamSession Ctrl+X Prefix & Sheet Cancel Fallback Parity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_session_ctrl_x_and_sheet_cancel_fallback() -> None:
    """StreamSession handles Ctrl+X chords and closes sheets that decline ctrl_c/escape."""
    store = _make_store_with_cards()
    out = StringIO()
    renderer = PrimaryStreamRenderer(stream=out, cols=100)
    copied: list[str] = []
    session = StreamSession(
        store=store, renderer=renderer, copy_fn=lambda s: copied.append(s) or True
    )

    # ^x opens pending state; unknown ^x z is swallowed without inserting 'z'
    await session.handle_event(KeyEvent("ctrl_x"))
    assert session._ctrl_x_pending is True
    await session.handle_event(TextEvent("z"))
    assert session._ctrl_x_pending is False
    assert session._buffer == ""

    # ^x y copies latest
    await session.handle_event(KeyEvent("ctrl_x"))
    await session.handle_event(TextEvent("y"))
    assert len(copied) == 1

    # Sheet declining ctrl_c still gets cancelled via host fallback
    class _StubbornSheet:
        def frame(self, *, cols: int, max_rows: int = 20) -> SheetFrame:
            return SheetFrame(title="stubborn")

        def handle(self, event: Any) -> SheetStep[Any] | None:
            return None  # declines everything

    task = asyncio.create_task(session.run_sheet(_StubbornSheet()))
    await asyncio.sleep(0)
    assert session._active_sheet is not None
    await session.handle_event(KeyEvent("ctrl_c"))
    res = await asyncio.wait_for(task, timeout=1.0)
    assert res is None
    assert session._active_sheet is None
