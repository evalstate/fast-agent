"""Fullscreen edit history must preserve file identity, not just tile spelling."""

from __future__ import annotations

import pytest
from textual import events
from textual.widgets.text_area import Selection

from fast_agent.ui.live.composer_sheets import QueueActionResult
from fast_agent.ui.live.widgets import LiveComposer, _ComposerTextArea
from fast_agent.ui.live.workbench_app import WorkbenchApp

pytestmark = pytest.mark.asyncio

FIRST = "^file:/example/first/same.txt"
SECOND = "^file:/example/second/same.txt"
LABEL = "[same.txt]"


async def test_clear_paste_literal_and_replay_edits() -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        composer.set_text(FIRST)
        area.focus()
        await pilot.press("f10")
        assert not composer.text
        area.post_message(events.Paste(f"literal {LABEL}"))
        await pilot.pause()
        assert composer.expanded_text == f"literal {LABEL}"

        area.undo()
        assert not composer.text
        area.undo()
        assert composer.expanded_text == FIRST
        area.redo()
        area.redo()
        assert composer.expanded_text == f"literal {LABEL}"


@pytest.mark.parametrize(
    ("draft", "location", "expected"),
    [
        ("```\n\n```", (1, 0), f"```\n{FIRST}\n```"),
        ("see:", (0, 4), f"see:{FIRST}"),
    ],
)
async def test_paste_keeps_paths_in_literal_contexts(
    draft: str, location: tuple[int, int], expected: str
) -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        composer.set_text(draft)
        area.move_cursor(location)
        area.post_message(events.Paste(FIRST))
        await pilot.pause()
        assert composer.text == composer.expanded_text == expected


async def test_paste_replaces_selection_and_partial_tile_atomically() -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        composer.set_text("old\ntext")
        area.select_all()
        area.post_message(events.Paste(FIRST))
        await pilot.pause()
        assert composer.text == LABEL
        assert composer.expanded_text == FIRST
        assert area.selection.is_empty

        # Replacing a backwards selection within the tile changes only its identity.
        area.selection = Selection((0, 5), (0, 2))
        area.post_message(events.Paste(SECOND))
        await pilot.pause()
        assert composer.text == LABEL
        assert composer.expanded_text == SECOND
        area.undo()
        assert composer.expanded_text == FIRST
        area.redo()
        assert composer.expanded_text == SECOND

        area.selection = Selection((0, 2), (0, 5))
        await pilot.press("backspace")
        assert not composer.text


async def test_duplicate_literal_before_tile_moves_binding_and_highlight() -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        composer.set_text(FIRST)
        area.move_cursor((0, 0))
        area.post_message(events.Paste(f"{LABEL}\r\n"))
        await pilot.pause()
        assert composer.expanded_text == f"{LABEL}\n{FIRST}"
        assert not area.get_line(0).spans
        assert area.get_line(1).spans
        area.move_cursor((0, 0))
        await pilot.press("x", "space")
        assert composer.expanded_text == f"x {LABEL}\n{FIRST}"
        area.undo()
        assert composer.expanded_text == f"{LABEL}\n{FIRST}"
        area.redo()
        assert composer.expanded_text == f"x {LABEL}\n{FIRST}"


async def test_history_round_trip_and_external_edit_with_identical_display() -> None:
    app = WorkbenchApp()
    async with app.run_test():
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        composer.set_text(FIRST)
        composer.set_history([SECOND])
        composer.step_history("up")
        assert composer.expanded_text == SECOND
        composer.step_history("down")
        assert composer.expanded_text == FIRST

        app.set_buffer_with_caret(SECOND, len(SECOND))
        assert composer.text == LABEL
        assert app.get_buffer() == SECOND
        assert app.get_caret() == len(SECOND)
        area.undo()
        assert composer.expanded_text == FIRST
        area.redo()
        assert composer.expanded_text == SECOND


async def test_queue_edit_appends_without_rebinding_the_existing_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = WorkbenchApp()

    async def edit_queued(_sheet: object) -> QueueActionResult:
        return QueueActionResult(action="edit", text=f"queued {SECOND}")

    monkeypatch.setattr(app, "run_sheet", edit_queued)
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        composer.set_text(FIRST)
        area.insert(f" literal {LABEL}")
        original = f"{FIRST} literal {LABEL}"
        await app._run_queue_sheet()
        assert composer.expanded_text == f"{original}\nqueued {SECOND}"
        await pilot.pause()
        await pilot.press("ctrl+z")
        assert composer.expanded_text == original
