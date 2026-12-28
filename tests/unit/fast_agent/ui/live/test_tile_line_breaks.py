"""Fullscreen draft offsets must agree with Textual's document across line breaks."""

from __future__ import annotations

import pytest
from textual import events
from textual.widgets import TextArea

from fast_agent.ui.live.workbench_app import WorkbenchApp

pytestmark = pytest.mark.asyncio

TOKEN = "^file:/example/wanted/same.txt"


async def test_history_recalls_trailing_unicode_line_break_after_tile() -> None:
    app = WorkbenchApp(initial_history=[f"recalled {TOKEN}\u2028"])
    async with app.run_test() as pilot:
        area = app.query_one("#composer-input", TextArea)
        area.focus()
        await pilot.press("up")
        assert area.text == "recalled [same.txt]\n"
        assert area.cursor_location == (1, 0)
        assert app.get_buffer() == f"recalled {TOKEN}\n"


async def test_paste_line_breaks_before_tile_survives_undo_redo() -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        area = app.query_one("#composer-input", TextArea)
        for separator in ("\r\n", *"\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029"):
            app.set_buffer(TOKEN)
            area.move_cursor((0, 0))
            area.post_message(events.Paste("prefix " + separator))
            await pilot.pause()
            assert area.text == "prefix \n[same.txt]"
            assert app.get_buffer() == f"prefix \n{TOKEN}"
            assert area.cursor_location == (1, 0)
            area.undo()
            assert app.get_buffer() == TOKEN
            area.redo()
            assert app.get_buffer() == f"prefix \n{TOKEN}"


async def test_external_edit_maps_caret_through_crlf_and_compaction() -> None:
    app = WorkbenchApp()
    async with app.run_test():
        area = app.query_one("#composer-input", TextArea)
        prefix = f"é\r\n{TOKEN}\u2029ab"
        app.set_buffer_with_caret(prefix + "cd\r\nend\u2028", len(prefix))
        assert area.cursor_location == (2, 2)
        assert app.get_caret() == len(f"é\n{TOKEN}\nab")
        assert app.get_buffer() == f"é\n{TOKEN}\nabcd\nend\n"
