"""Regression tests for FIFO key-order preservation in the live composer TextArea."""

from __future__ import annotations

import pytest
from textual import events
from textual.widgets.text_area import Selection

from fast_agent.ui.live.widgets import LiveComposer, _ComposerTextArea
from fast_agent.ui.live.workbench_app import WorkbenchApp

_PRINTABLE_KEY_NAMES: dict[str, str] = {
    " ": "space",
    "'": "apostrophe",
    "!": "exclamation_mark",
    "?": "question_mark",
}

type BurstItem = str | tuple[str, str | None]


def _post_burst(app: WorkbenchApp, *items: BurstItem) -> None:
    """Post a back-to-back burst of Key events without yielding between events."""
    for item in items:
        if isinstance(item, tuple):
            key, char = item
            app.post_message(events.Key(key, char))
        else:
            for ch in item:
                app.post_message(events.Key(_PRINTABLE_KEY_NAMES.get(ch, ch), ch))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial", "selection", "burst", "expected"),
    [
        pytest.param(
            "im",
            Selection((0, 2), (0, 2)),
            (("backspace", "\x7f"), ("backspace", "\x7f"), "I'm "),
            "I'm ",
            id="ime_im_autocorrect",
        ),
        pytest.param(
            "testing tearig",
            Selection((0, 14), (0, 14)),
            (
                ("backspace", "\x7f"),
                ("backspace", "\x7f"),
                ("backspace", "\x7f"),
                ("backspace", "\x7f"),
                "sting ",
            ),
            "testing testing ",
            id="ime_testing_autocorrect",
        ),
        pytest.param(
            "teh",
            Selection((0, 3), (0, 3)),
            (
                ("backspace", "\x7f"),
                ("backspace", "\x7f"),
                "he wrold",
                ("backspace", "\x7f"),
                ("backspace", "\x7f"),
                ("backspace", "\x7f"),
                ("backspace", "\x7f"),
                "orld",
            ),
            "the world",
            id="ime_chained_autocorrect",
        ),
        pytest.param(
            "abc",
            Selection((0, 0), (0, 2)),
            (("delete", None), "Z"),
            "Zc",
            id="delete_over_selection",
        ),
        pytest.param(
            "abc",
            Selection((0, 0), (0, 2)),
            (("ctrl+d", "\x04"), "Q"),
            "Qc",
            id="ctrl_d_over_selection",
        ),
        pytest.param(
            "hello world",
            Selection((0, 11), (0, 11)),
            (("ctrl+w", "\x17"), "new"),
            "hello new",
            id="word_delete_left",
        ),
        pytest.param(
            "old text",
            Selection((0, 8), (0, 8)),
            (("ctrl+u", "\x15"), "hi"),
            "hi",
            id="delete_to_line_start",
        ),
        pytest.param(
            "\nb",
            Selection((0, 0), (0, 0)),
            (("ctrl+k", "\x0b"), "X"),
            "Xb",
            id="async_ctrl_k_empty_line",
        ),
        pytest.param(
            "abcd",
            Selection((0, 4), (0, 4)),
            (("left", None), ("left", None), "X"),
            "abXcd",
            id="left_arrows_then_insert",
        ),
        pytest.param(
            "body",
            Selection((0, 4), (0, 4)),
            (("ctrl+a", "\x01"), "PRE "),
            "PRE body",
            id="ctrl_a_then_prefix",
        ),
        pytest.param(
            "abcd",
            Selection((0, 4), (0, 4)),
            (("shift+left", None), ("shift+left", None), "Z"),
            "abZ",
            id="shift_left_then_replace",
        ),
        pytest.param(
            "top\nbottom",
            Selection((1, 3), (1, 3)),
            (("up", None), "!"),
            "top!\nbottom",
            id="multiline_up_then_insert",
        ),
    ],
)
async def test_composer_editing_and_cursor_bursts_preserve_fifo_order(
    initial: str,
    selection: Selection,
    burst: tuple[BurstItem, ...],
    expected: str,
) -> None:
    """Editing and cursor bindings apply in strict FIFO order with following printable keys."""
    app = WorkbenchApp()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#composer-input", _ComposerTextArea)
        ta.focus()
        ta.load_text(initial)
        ta.selection = selection
        await pilot.pause()

        _post_burst(app, *burst)
        await pilot.pause()

        assert app.is_running
        assert ta.text == expected


@pytest.mark.asyncio
async def test_undo_and_redo_bursts_preserve_fifo_order() -> None:
    """Undo and redo complete before subsequent printable keys in the same burst."""
    app = WorkbenchApp()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#composer-input", _ComposerTextArea)
        ta.focus()

        ta.load_text("hello")
        ta.move_cursor((0, 5))
        ta.history.checkpoint()
        ta.insert("!")
        await pilot.pause()
        _post_burst(app, ("ctrl+z", "\x1a"), "?")
        await pilot.pause()
        assert ta.text == "hello?"

        ta.load_text("hello")
        ta.move_cursor((0, 5))
        ta.history.checkpoint()
        ta.insert("!")
        ta.undo()
        await pilot.pause()
        _post_burst(app, ("ctrl+y", "\x19"), "?")
        await pilot.pause()
        assert ta.text == "hello!?"


@pytest.mark.asyncio
async def test_cut_copy_and_paste_bursts_preserve_fifo_order() -> None:
    """Cut, copy, and paste stay strictly ordered with adjacent selection and typing."""
    app = WorkbenchApp()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#composer-input", _ComposerTextArea)
        ta.focus()

        # Cut (non-empty selection passes through WorkbenchApp's ^X handler) + replacement.
        ta.load_text("hello world")
        ta.selection = Selection((0, 6), (0, 11))
        await pilot.pause()
        _post_burst(app, ("ctrl+x", "\x18"), "there")
        await pilot.pause()
        assert app.clipboard == "world"
        assert ta.text == "hello there"

        # Super+C must copy before Right clears the selection and Ctrl+V pastes.
        app.copy_to_clipboard("OLD")
        ta.load_text("abc")
        ta.selection = Selection((0, 0), (0, 2))
        await pilot.pause()
        _post_burst(app, ("super+c", None), ("right", None), ("ctrl+v", "\x16"))
        await pilot.pause()
        assert app.clipboard == "ab"
        assert ta.text == "ababc"

        # Paste + trailing printable key.
        app.copy_to_clipboard("world")
        ta.load_text("hi ")
        ta.move_cursor((0, 3))
        await pilot.pause()
        _post_burst(app, ("ctrl+v", "\x16"), "!")
        await pilot.pause()
        assert ta.text == "hi world!"


@pytest.mark.asyncio
async def test_history_recall_burst_edits_recalled_entry_and_preserves_draft() -> None:
    """Up followed immediately by Backspace edits the recalled history entry, not the saved draft."""
    app = WorkbenchApp()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#live-composer", LiveComposer)
        ta = app.query_one("#composer-input", _ComposerTextArea)
        ta.focus()

        composer._history = ["hello"]
        ta.load_text("abc")
        ta.move_cursor((0, 3))
        await pilot.pause()

        _post_burst(app, ("up", None), ("backspace", "\x7f"))
        await pilot.pause()
        assert ta.text == "hell"

        _post_burst(app, ("down", None))
        await pilot.pause()
        assert ta.text == "abc"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial", "cursor", "burst", "expected"),
    [
        pytest.param("/h", None, ("el", ("tab", "\t")), "/help ", id="type_then_tab"),
        pytest.param(
            "/he",
            None,
            (("backspace", "\x7f"), ("tab", "\t")),
            "/history ",
            id="backspace_then_tab",
        ),
        pytest.param("/hel", 2, (("end", None), ("tab", "\t")), "/help ", id="move_then_tab"),
        pytest.param(
            "/h", None, (("down", None), ("down", None), ("tab", "\t")), "/help ", id="selected_row"
        ),
        pytest.param("/hel", None, (("tab", "\t"), "me"), "/help me", id="tab_then_type"),
    ],
)
async def test_tab_burst_uses_current_draft_and_selection(
    initial: str, cursor: int | None, burst: tuple[BurstItem, ...], expected: str
) -> None:
    app = WorkbenchApp()
    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one(LiveComposer)
        composer.focus_input()
        composer.apply_external_edit(initial, cursor)
        await pilot.pause()
        assert composer.has_open_completion_menu()

        _post_burst(app, *burst)
        await pilot.pause()
        assert app.get_buffer() == expected


@pytest.mark.asyncio
async def test_tab_then_enter_submits_completed_command(monkeypatch: pytest.MonkeyPatch) -> None:
    app = WorkbenchApp()
    submitted: list[str] = []
    monkeypatch.setattr(app, "_submit_text_direct", submitted.append)
    async with app.run_test(size=(100, 30)) as pilot:
        app.set_buffer("/m")
        await pilot.pause()
        _post_burst(app, "od", ("tab", "\t"), ("enter", "\r"))
        await pilot.pause()
        assert submitted == ["/model"]
