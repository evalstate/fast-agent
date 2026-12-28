"""Phase 1 Host Integration parity & behavior tests for StreamSession and WorkbenchApp."""

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import pytest

from fast_agent.ui.live.model import QueuedInputMessage, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.stream_session import (
    KeyEvent,
    StreamSession,
    TerminalInputParser,
    TextEvent,
)
from fast_agent.ui.live.widgets import LiveComposer, _ComposerTextArea
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.prompt.completion_adapter import CompletionAdapter
from fast_agent.ui.prompt.editor import EditorOutcome


def _make_sample_workspace(tmp_path: Path) -> Path:
    live_dir = tmp_path / "src" / "fast_agent" / "ui" / "live"
    live_dir.mkdir(parents=True)
    (live_dir / "sheet_host.py").write_text("# sheet host\n", encoding="utf-8")
    (live_dir / "stream_session.py").write_text("# stream session\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# readme\n", encoding="utf-8")
    return tmp_path


def _make_stream_session(
    tmp_path: Path,
    *,
    initial_history: list[str] | None = None,
    editor_fn: Any = None,
) -> StreamSession:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    out = io.StringIO()
    renderer = PrimaryStreamRenderer(stream=out, cols=100, rows=30, no_color=True)
    adapter = CompletionAdapter(cwd=tmp_path)
    adapter.path_index.refresh_sync()
    session = StreamSession(
        store,
        reducer=reducer,
        renderer=renderer,
        output_stream=out,
        completion_adapter=adapter,
        initial_history=initial_history or (),
        editor_fn=editor_fn,
        no_color=True,
    )
    session._running = True
    return session


def _make_workbench_app(
    tmp_path: Path,
    *,
    initial_history: list[str] | None = None,
    editor_fn: Any = None,
) -> WorkbenchApp:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    adapter = CompletionAdapter(cwd=tmp_path)
    adapter.path_index.refresh_sync()
    return WorkbenchApp(
        store=store,
        reducer=reducer,
        completion_adapter=adapter,
        initial_history=initial_history or (),
        editor_fn=editor_fn,
    )


# ---------------------------------------------------------------------------
# 1. Sticky directory drilling parity (Stream & Workbench)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sticky_directory_drilling_stream_and_workbench(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path)

    # --- Stream ---
    session = _make_stream_session(ws)
    await session.handle_event(TextEvent("sr"))
    await session.handle_event(KeyEvent("tab"))

    assert session.buffer == "src/"
    assert session._force_path_menu is True
    cands_after_src, _ = session._query_completions()
    assert any("fast_agent" in c.text for c in cands_after_src)

    # Pressing Tab again drills directly into src/fast_agent/ without Ctrl+Space!
    await session.handle_event(KeyEvent("tab"))
    assert session.buffer == "src/fast_agent/"
    assert session._force_path_menu is True
    cands_after_fa, _ = session._query_completions()
    assert any("ui" in c.text for c in cands_after_fa)

    # Backspace across '/' keeps sticky path menu open
    await session.handle_event(KeyEvent("backspace"))
    assert session.buffer == "src/fast_agent"
    assert session._force_path_menu is True

    # --- Workbench ---
    app = _make_workbench_app(ws)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        comp.focus_input()
        await pilot.press("s", "r")
        await pilot.press("tab")
        await pilot.pause()

        assert comp.text == "src/"
        assert comp._force_open is True
        assert comp.has_open_completion_menu()
        assert any("fast_agent" in c.text for c in comp._current_candidates)

        # Pressing Tab again drills into src/fast_agent/
        await pilot.press("tab")
        await pilot.pause()
        assert comp.text == "src/fast_agent/"
        assert comp._force_open is True
        assert any("ui" in c.text for c in comp._current_candidates)

        # Backspace across '/' keeps sticky path menu open
        await pilot.press("backspace")
        await pilot.pause()
        assert comp.text == "src/fast_agent"
        assert comp._force_open is True


# ---------------------------------------------------------------------------
# 2. Ctrl+W path-segment pop & Ctrl+A ^file: upgrade (Stream & Workbench)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_w_path_pop_and_ctrl_a_attach_upgrade(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path)

    # --- Stream: Ctrl+W path pop ---
    session = _make_stream_session(ws)
    await session.handle_event(TextEvent("src/fast_agent/ui/"))
    await session.handle_event(KeyEvent("ctrl_w"))
    assert session.buffer == "src/fast_agent/"
    assert session._force_path_menu is True

    # --- Stream: Ctrl+A attach upgrade on #ui/l/sh ---
    session.set_buffer("")
    await session.handle_event(TextEvent("#ui/l/sh"))
    cands, _ = session._query_completions()
    assert any(c.rel_path.endswith("sheet_host.py") for c in cands)
    await session.handle_event(KeyEvent("ctrl_a"))
    assert session.buffer == "^file:src/fast_agent/ui/live/sheet_host.py "
    assert session._active_toast() == "attached as ^file: · Ctrl+Z undo"

    # When menu is closed, Ctrl+A moves cursor to start of line (Home)
    await session.handle_event(KeyEvent("ctrl_a"))
    assert session.cursor == 0

    # --- Workbench: Ctrl+W path pop & Ctrl+A attach upgrade ---
    app = _make_workbench_app(ws)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        comp.focus_input()
        comp.apply_external_edit("src/fast_agent/ui/")
        await pilot.pause()
        await pilot.press("ctrl+w")
        await pilot.pause()
        assert comp.text == "src/fast_agent/"
        assert comp._force_open is True

        # Fuzzy mention + Ctrl+A upgrade to ^file:
        comp.apply_external_edit("#ui/l/sh")
        await pilot.pause()
        assert comp.has_open_completion_menu()
        await pilot.press("ctrl+a")
        await pilot.pause()
        assert comp.text == "^file:src/fast_agent/ui/live/sheet_host.py "


# ---------------------------------------------------------------------------
# 3. Ctrl+P FindFileSheet mid-sentence splice (Stream & Workbench)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_p_find_file_sheet_splices_mid_sentence(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path)

    # --- Stream ---
    session = _make_stream_session(ws)
    session._buffer = "review please"
    session._cursor = len("review")  # right between "review" and " please"
    await session.handle_event(KeyEvent("ctrl_p"))
    await asyncio.sleep(0.05)
    assert session._active_sheet is not None

    await session.handle_event(TextEvent("sheet_host"))
    await session.handle_event(KeyEvent("enter"))
    await asyncio.sleep(0.05)

    assert session._active_sheet is None
    assert session.buffer == "review #src/fast_agent/ui/live/sheet_host.py  please"

    # --- Workbench ---
    app = _make_workbench_app(ws)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        ta = comp.query_one("#composer-input", _ComposerTextArea)
        comp.focus_input()
        comp.apply_external_edit("review please", cursor=len("review"))
        await pilot.pause()

        await pilot.press("ctrl+p")
        await pilot.pause()
        assert app._open_sheet() is not None

        for ch in "sheet_host":
            await pilot.press(ch)
        await pilot.press("enter")
        await pilot.pause()

        assert app._open_sheet() is None
        assert ta.text == "review #src/fast_agent/ui/live/sheet_host.py  please"


# ---------------------------------------------------------------------------
# 4. Ctrl+E External Editor in Workbench & Stream (with undo & sheet gating)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_e_external_editor_workbench_and_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _make_sample_workspace(tmp_path)
    calls: list[tuple[str, int | None]] = []

    def _fake_editor(
        initial_text: str = "", *, cursor: int | None = None, env: Any = None
    ) -> EditorOutcome:
        _ = env
        calls.append((initial_text, cursor))
        updated = initial_text + " edited"
        return EditorOutcome(
            text=updated,
            cursor=len(updated),
            changed=True,
            editor_label="nvim",
        )

    monkeypatch.setattr("fast_agent.ui.prompt.editor.edit_text_in_editor", _fake_editor)

    # --- Workbench ---
    app = _make_workbench_app(ws)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        ta = comp.query_one("#composer-input", _ComposerTextArea)
        comp.focus_input()
        comp.apply_external_edit("draft")
        await pilot.pause()

        await pilot.press("ctrl+x", "e")
        await pilot.pause()

        assert len(calls) == 1
        assert calls[0][0] == "draft"
        assert ta.text == "draft edited"

        # Undo via Ctrl+Z restores pre-editor draft!
        await pilot.press("ctrl+z")
        await pilot.pause()
        assert ta.text == "draft"

        # When a sheet is open, Ctrl+E is NOT intercepted by WorkbenchApp!
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert app._open_sheet() is not None
        assert app.check_action("open_external_editor", ()) is False
        prev_calls = len(calls)
        await pilot.press("ctrl+e")
        await pilot.pause()
        assert len(calls) == prev_calls
        await pilot.press("escape")
        await pilot.pause()

    # --- Stream ---
    def _stream_editor(buf: str) -> EditorOutcome:
        return EditorOutcome(
            text="",
            cursor=0,
            changed=True,
            cleared=True,
            editor_label="vim",
        )

    session = _make_stream_session(ws, editor_fn=_stream_editor)
    session.set_buffer("keep me")
    await session.handle_event(KeyEvent("ctrl_e"))
    assert session.buffer == ""
    assert session._active_toast() == "draft cleared in editor · Ctrl+Z undo"
    # Ctrl+Z recovers emptied draft!
    await session.handle_event(KeyEvent("ctrl_z"))
    assert session.buffer == "keep me"


# ---------------------------------------------------------------------------
# 5. Ctrl+R HistorySearchSheet, Up Queue-Pop in Workbench & Alt+Q / /queue
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_r_history_up_queue_pop_and_queue_sheet(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path)
    history = ["first alpha task", "deploy beta service", "fix gamma bug"]

    # --- Stream: Ctrl+R ---
    session = _make_stream_session(ws, initial_history=history)
    await session.handle_event(KeyEvent("ctrl_r"))
    await asyncio.sleep(0.05)
    assert session._active_sheet is not None
    await session.handle_event(TextEvent("beta"))
    await session.handle_event(KeyEvent("enter"))
    await asyncio.sleep(0.05)
    assert session._active_sheet is None
    assert session.buffer == "deploy beta service"

    # --- Workbench: Ctrl+R, Up queue-pop preserving <hc>, and Alt+Q QueueSheet ---
    app = _make_workbench_app(ws, initial_history=history)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        comp.focus_input()

        # Ctrl+R filters history and loads into composer
        await pilot.press("ctrl+r")
        await pilot.pause()
        assert app._open_sheet() is not None
        for ch in "gamma":
            await pilot.press(ch)
        await pilot.press("enter")
        await pilot.pause()
        assert app._open_sheet() is None
        assert comp.text == "fix gamma bug"

        # Clear composer and seed queued_inputs with user + <hc> peer messages
        comp.clear_text()
        await pilot.pause()
        app.store.queued_inputs.extend(
            [
                QueuedInputMessage(
                    queue_id="q1", source="user", sender=None, text="queued user one"
                ),
                QueuedInputMessage(
                    queue_id="q2", source="hc_peer", sender="t1", text='<hc from="t1">peer msg</hc>'
                ),
                QueuedInputMessage(
                    queue_id="q3", source="user", sender=None, text="queued user two"
                ),
            ]
        )
        await pilot.pause()

        # Up on empty composer pops the LAST user-queued message, leaving <hc> peer intact!
        await pilot.press("up")
        await pilot.pause()
        assert comp.text == "queued user two"
        assert [m.queue_id for m in app.store.queued_inputs] == ["q1", "q2"]

        # Alt+Q opens QueueSheet
        await pilot.press("alt+q")
        await pilot.pause()
        assert app._open_sheet() is not None
        # Press Enter on first item ("queued user one") to edit in composer
        await pilot.press("enter")
        await pilot.pause()
        assert app._open_sheet() is None
        assert "queued user one" in comp.text
        assert [m.queue_id for m in app.store.queued_inputs] == ["q2"]


# ---------------------------------------------------------------------------
# 6. Stream editing keys, Workbench token highlighting, draft pill & agent-touched
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_composer_newline_aliases_work_in_both_modes(tmp_path: Path) -> None:
    session = _make_stream_session(_make_sample_workspace(tmp_path))
    parser = TerminalInputParser()
    assert parser.feed(b"\x1b[109;5u") == [KeyEvent("ctrl_m")]
    assert parser.feed(b"\x1b[27;5;109~") == [KeyEvent("ctrl_m")]

    for multiline in (False, True):
        session._multiline_mode = multiline
        for alias in ("shift_enter", "alt_enter", "ctrl_m"):
            session.set_buffer("draft")
            await session.handle_event(KeyEvent(alias))
            assert session.buffer == "draft\n"


@pytest.mark.asyncio
async def test_stream_editing_keys_highlighting_pill_and_agent_touched(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path)
    session = _make_stream_session(ws)

    # Shift+Enter CSI-u and modifyOtherKeys parsing
    parser = TerminalInputParser()
    ev1 = parser.feed(b"\x1b[13;2u")
    ev2 = parser.feed(b"\x1b[27;2;13~")
    ev3 = parser.feed(b"\x1a")
    assert ev1 == [KeyEvent("shift_enter")]
    assert ev2 == [KeyEvent("shift_enter")]
    assert ev3 == [KeyEvent("ctrl_z")]

    # Word jump, Shift+Enter newline, Ctrl+Z undo
    await session.handle_event(TextEvent("hello world"))
    assert session.cursor == 11
    await session.handle_event(KeyEvent("ctrl_left"))
    assert session.cursor == 6
    await session.handle_event(KeyEvent("alt_b"))
    assert session.cursor == 0
    await session.handle_event(KeyEvent("ctrl_right"))
    assert session.cursor == 6

    await session.handle_event(KeyEvent("shift_enter"))
    assert session.buffer == "hello \nworld"

    await session.handle_event(KeyEvent("ctrl_z"))
    assert session.buffer == "hello world"

    # ActivityReducer notifies CompletionAdapter.record_agent_touched
    assert session.reducer is not None
    session.reducer.start_tool_call(
        "edit_file",
        {"path": "src/fast_agent/ui/live/sheet_host.py"},
        tool_use_id="call-1",
    )
    matches = session._completion_adapter.path_index.search("sheet_host")
    assert any(m.touched_by_agent and m.entry.rel_path.endswith("sheet_host.py") for m in matches)

    # Workbench token highlighting + draft attachment pill (including missing file)
    app = _make_workbench_app(ws)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        ta = comp.query_one("#composer-input", _ComposerTextArea)
        comp.apply_external_edit(
            "check ^file:README.md and ^file:does_not_exist.py using ^tool:bash"
        )
        await pilot.pause()

        styled_line = ta.get_line(0)
        assert len(styled_line.spans) >= 3
        rule_text = comp._render_top_rule().plain
        assert "1 missing file" in rule_text
        assert "1 file" in rule_text
        assert "1 tool" in rule_text


# ---------------------------------------------------------------------------
# 7. Regression tests for Phase 1 review findings (queue safety, #file submit,
#    pure lexical draft scanner, stale Ctrl+A, #path sticky drill, Ctrl+R store)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_queue_sheet_live_drain_does_not_delete_next_or_peer(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path)
    session = _make_stream_session(ws)
    assert session.reducer is not None

    # Case 1: [q1 (user), q2 (/status user), q3 (hc_peer)] — take_mid_turn_messages() drains q1 only
    session.reducer.enqueue_input(
        QueuedInputMessage(queue_id="q1", source="user", sender=None, text="first user msg")
    )
    session.reducer.enqueue_input(
        QueuedInputMessage(queue_id="q2", source="user", sender=None, text="/status")
    )
    session.reducer.enqueue_input(
        QueuedInputMessage(queue_id="q3", source="hc_peer", sender="peer1", text="peer report")
    )

    await session.handle_event(KeyEvent("alt_q"))
    await asyncio.sleep(0.05)
    assert session._active_sheet is not None

    drained = session.reducer.take_mid_turn_messages()
    assert drained == ["first user msg"]
    assert [m.queue_id for m in session.store.queued_inputs] == ["q2", "q3"]

    # Pressing Enter on QueueSheet (which was anchored on q1) must NOT delete q2 or q3!
    await session.handle_event(KeyEvent("enter"))
    await asyncio.sleep(0.05)
    assert [m.queue_id for m in session.store.queued_inputs] == ["q2", "q3"]

    # And remove_queued_input_by_id with require_user=True refuses to delete peer q3
    assert session.reducer.remove_queued_input_by_id("q3", require_user=True) is None
    assert [m.queue_id for m in session.store.queued_inputs] == ["q2", "q3"]


@pytest.mark.asyncio
async def test_leading_file_mention_submits_as_prompt_vs_hash_agent(tmp_path: Path) -> None:
    from fast_agent.ui.live.command_io import (
        LiveCommandIO,
        dispatch_live_slash_command,
        is_leading_file_mention,
    )

    ws = _make_sample_workspace(tmp_path)
    agents = ["alpha", "beta"]

    assert is_leading_file_mention(
        "#src/fast_agent/ui/live/sheet_host.py explain this",
        known_agents=agents,
        cwd=ws,
    )
    assert is_leading_file_mention("#README.md please review", known_agents=agents, cwd=ws)
    assert not is_leading_file_mention("#alpha hi", known_agents=agents, cwd=ws)
    assert not is_leading_file_mention("##alpha hi", known_agents=agents, cwd=ws)
    assert not is_leading_file_mention("##README.md hi", known_agents=agents, cwd=ws)

    store = SessionActivityStore()
    store.world.cwd = str(ws)
    io_adapter = LiveCommandIO(store=store)

    # Leading #file path must NOT be handled as HashAgentCommand (returns handled=False)
    file_outcome = await dispatch_live_slash_command(
        "#src/fast_agent/ui/live/sheet_host.py explain this",
        prompt_provider=None,
        io=io_adapter,
        store=store,
        current_agent="alpha",
        available_agents=agents,
    )
    assert file_outcome.handled is False

    # Known #alpha hi delegates to agent alpha
    delegated: list[tuple[str, str]] = []

    async def _quiet_send(msg: Any, target: str) -> str:
        delegated.append((target, str(msg)))
        return "alpha reply"

    agent_outcome = await dispatch_live_slash_command(
        "#alpha hi",
        prompt_provider=None,
        io=io_adapter,
        store=store,
        current_agent="beta",
        available_agents=agents,
        quiet_send_func=_quiet_send,
    )
    assert agent_outcome.handled is True
    assert delegated == [("alpha", "hi")]
    assert agent_outcome.buffer_prefill == "alpha reply"

    # Quiet ##alpha hi stays quiet delegation (no buffer_prefill)
    delegated.clear()
    quiet_outcome = await dispatch_live_slash_command(
        "##alpha hi",
        prompt_provider=None,
        io=io_adapter,
        store=store,
        current_agent="beta",
        available_agents=agents,
        quiet_send_func=_quiet_send,
    )
    assert quiet_outcome.handled is True
    assert delegated == [("alpha", "hi")]
    assert quiet_outcome.buffer_prefill is None


def test_pure_lexical_scan_draft_tokens_and_cursor_exemption(tmp_path: Path) -> None:
    from fast_agent.ui.live.command_io import (
        format_draft_pill,
        resolve_missing_draft_file_refs,
        scan_draft_tokens,
    )

    ws = _make_sample_workspace(tmp_path)

    # Must NEVER raise RuntimeError on invalid ~user
    bad_ref = "^file:~no_such_fast_agent_user_xyz"
    toks = scan_draft_tokens(bad_ref)
    assert len(toks) == 1
    assert toks[0].kind == "file"

    missing = resolve_missing_draft_file_refs(bad_ref, cwd=ws)
    assert "~no_such_fast_agent_user_xyz" in missing

    # In-progress ^file:src/fa under cursor is NOT marked missing
    draft = "inspect ^file:src/fa"
    missing_in_progress = resolve_missing_draft_file_refs(draft, cwd=ws)
    assert "src/fa" in missing_in_progress

    toks_at_cursor = scan_draft_tokens(
        draft,
        cursor_offset=len(draft),
        missing_refs=missing_in_progress,
    )
    assert len(toks_at_cursor) == 1
    assert toks_at_cursor[0].kind == "file"

    pill_at_cursor = format_draft_pill(
        draft,
        cursor_offset=len(draft),
        missing_refs=missing_in_progress,
    )
    assert pill_at_cursor is not None
    assert "missing" not in pill_at_cursor.plain

    # Once cursor leaves the token, it IS marked missing as "1 missing file"
    toks_away = scan_draft_tokens(
        draft,
        cursor_offset=0,
        missing_refs=missing_in_progress,
    )
    assert toks_away[0].kind == "missing_file"
    pill_away = format_draft_pill(
        draft,
        cursor_offset=0,
        missing_refs=missing_in_progress,
    )
    assert pill_away is not None
    assert "1 missing file" in pill_away.plain


@pytest.mark.asyncio
async def test_workbench_ctrl_a_stale_cursor_and_directory_swallow(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path)
    app = _make_workbench_app(ws)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        ta = comp.query_one("#composer-input", _ComposerTextArea)
        comp.focus_input()

        # Type "read #sheet", press Home, press Ctrl+A -> cursor stays at col 0 and #sheet is NOT rewritten!
        comp.apply_external_edit("read #sheet")
        await pilot.pause()
        assert comp.has_open_completion_menu()
        await pilot.press("home")
        await pilot.pause()
        assert LiveComposer._cursor_offset(ta) == 0
        await pilot.press("ctrl+a")
        await pilot.pause()
        assert LiveComposer._cursor_offset(ta) == 0
        assert comp.text == "read #sheet"

        # Directory candidate on Ctrl+A swallows key and toasts "^A attaches files only"
        comp.apply_external_edit("read #sr")
        await pilot.pause()
        assert comp.has_open_completion_menu()
        await pilot.press("ctrl+a")
        await pilot.pause()
        assert comp.text == "read #sr"
        assert LiveComposer._cursor_offset(ta) == len("read #sr")
        assert app._toast_text == "^A attaches files only"


@pytest.mark.asyncio
async def test_hash_prefixed_sticky_directory_drilling_stream_and_workbench(tmp_path: Path) -> None:
    ws = _make_sample_workspace(tmp_path)

    # --- Stream ---
    session = _make_stream_session(ws)
    await session.handle_event(TextEvent("#sr"))
    await session.handle_event(KeyEvent("tab"))
    assert session.buffer == "#src/"
    assert session._force_path_menu is True

    await session.handle_event(KeyEvent("tab"))
    assert session.buffer == "#src/fast_agent/"
    assert session._force_path_menu is True

    # --- Workbench ---
    app = _make_workbench_app(ws)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        comp.focus_input()
        comp.apply_external_edit("#sr")
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert comp.text == "#src/"
        assert comp._force_open is True

        await pilot.press("tab")
        await pilot.pause()
        assert comp.text == "#src/fast_agent/"
        assert comp._force_open is True


def test_collect_prompt_history_includes_user_prompt_items() -> None:
    from fast_agent.ui.live.command_io import (
        collect_prompt_history,
        history_initial_query_for_draft,
    )

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("resumed prompt from transcript", agent_name="alpha")
    reducer.begin_turn('<hc from="t1">peer wakeup</hc>', agent_name="alpha")

    collected = collect_prompt_history(["live history entry"], store)
    assert "resumed prompt from transcript" in collected
    assert "live history entry" in collected
    assert not any("<hc" in entry for entry in collected)

    assert history_initial_query_for_draft("deploy") == "deploy"
    assert history_initial_query_for_draft("a full half written sentence") == ""
    assert history_initial_query_for_draft("line1\nline2") == ""
