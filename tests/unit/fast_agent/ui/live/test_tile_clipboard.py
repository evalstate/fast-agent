"""Fullscreen clipboard transfers preserve bound file tiles, not lookalike text."""

from pathlib import Path

import pytest
from textual import events
from textual.widgets.text_area import Selection

from fast_agent.ui.live.widgets import LiveComposer, _ComposerTextArea
from fast_agent.ui.live.workbench_app import WorkbenchApp

pytestmark = pytest.mark.asyncio

FIRST = "^file:/example/first/same.txt"
SECOND = "^file:/example/second/same.txt"
LABEL = "[same.txt]"


@pytest.mark.parametrize("shortcut", ["super+c", "ctrl+x"])
async def test_clipboard_round_trip_preserves_tiles_and_identical_literal(shortcut: str) -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        area.focus()
        composer.set_text(f"keep {FIRST}\n{SECOND}")
        # Add the same spelling as the first tile after the labels have been assigned.
        area.insert(f" {LABEL}")
        selected = f"{FIRST}\n{SECOND} {LABEL}"
        area.selection = Selection(area.document.end, (0, len("keep ")))
        await pilot.press(shortcut)
        assert app.clipboard == selected
        assert composer.expanded_text == ("keep " if shortcut == "ctrl+x" else f"keep {selected}")

        composer.set_text("moved ")
        await pilot.press("ctrl+v")
        assert composer.expanded_text == f"moved {selected}"
        assert "^file:" not in composer.text


@pytest.mark.parametrize("following", ["next", ""])
async def test_empty_selection_cuts_current_line_and_undo_restores_it(following: str) -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        area.focus()
        line = f"line {SECOND}" + ("\n" if following else "")
        draft = f"{FIRST}\n{line}{following}"
        composer.set_text(draft)
        area.move_cursor((1, 2))

        # Ctrl+X without a selection is a workbench chord; exercise Textual's action.
        area.action_cut()
        assert app.clipboard == line
        assert composer.expanded_text == f"{FIRST}\n{following}"
        assert area.cursor_location == (1, 2 if following else 0)
        await pilot.press("ctrl+z")
        assert composer.expanded_text == draft
        assert area.cursor_location == (1, 2)


async def test_copy_respects_selection_boundaries_at_punctuation() -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        area.focus()
        composer.set_text(FIRST)
        area.insert(", next")
        area.selection = Selection((0, 0), (0, len(LABEL)))
        await pilot.press("super+c")
        assert app.clipboard == FIRST

        area.select_all()
        await pilot.press("super+c")
        assert app.clipboard == f"{FIRST} , next"


async def test_partial_copy_is_literal_but_cut_transfers_the_whole_deleted_tile() -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        area.focus()
        composer.set_text(FIRST)
        area.selection = Selection((0, 5), (0, 1))
        await pilot.press("super+c")
        assert app.clipboard == "same"
        await pilot.press("ctrl+x")
        assert app.clipboard == FIRST
        assert not composer.text
        await pilot.press("ctrl+z")
        assert composer.expanded_text == FIRST
        await pilot.press("ctrl+y", "ctrl+v")
        assert composer.expanded_text == FIRST


@pytest.mark.parametrize(("shortcut", "tail"), [("super+c", "."), ("super+x", "notes")])
async def test_pasted_tile_stays_separate_from_following_text(shortcut: str, tail: str) -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        area.focus()
        composer.set_text(FIRST)
        area.select_all()
        await pilot.press(shortcut)

        composer.set_text(f"read {tail}")
        area.move_cursor((0, len("read ")))
        await pilot.press("ctrl+v")
        assert composer.text == f"read {LABEL} {tail}"
        assert composer.expanded_text == f"read {FIRST} {tail}"
        assert area.cursor_location == (0, len(f"read {LABEL} "))
        area.undo()
        assert composer.text == f"read {tail}"
        assert area.cursor_location == (0, len("read "))
        area.redo()
        assert composer.expanded_text == f"read {FIRST} {tail}"


async def test_cut_and_paste_before_another_tile_preserves_both_paths() -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        area.focus()
        composer.set_text(f"{FIRST} {SECOND}")
        area.selection = Selection((0, len(LABEL) + 1), area.document.end)
        await pilot.press("super+x")
        area.move_cursor((0, 0))
        await pilot.press("ctrl+v")
        assert composer.expanded_text == f"{SECOND} {FIRST} "


@pytest.mark.parametrize("prefix", ["# Review\nread ", "#helper read "])
async def test_copy_paste_in_hash_led_prompt(prefix: str) -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        area.focus()
        composer.set_text(FIRST)
        area.select_all()
        await pilot.press("super+c")
        composer.set_text(prefix + ".")
        area.move_cursor(area.draft_document.get_location_from_index(len(prefix)))
        await pilot.press("ctrl+v")
        assert composer.text == f"{prefix}{LABEL} ."
        assert composer.expanded_text == f"{prefix}{FIRST} ."


@pytest.mark.parametrize("tail", ["", ".", ","])
async def test_paste_after_a_bound_tile(tail: str) -> None:
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        area.focus()
        composer.set_text(SECOND)
        area.select_all()
        await pilot.press("super+c")

        composer.set_text(FIRST)
        # On load punctuation would be part of the path, not a separate edit.
        if tail:
            area.insert(tail)
        area.move_cursor((0, len(LABEL)))
        await pilot.press("ctrl+v")
        suffix = f" {tail}" if tail else ""
        assert composer.expanded_text == f"{FIRST} {SECOND}{suffix}"
        assert "^file:" not in composer.text
        area.undo()
        assert composer.text == LABEL + tail
        area.redo()
        assert composer.expanded_text == f"{FIRST} {SECOND}{suffix}"


async def test_paste_event_separates_only_a_trailing_tile_in_prose(tmp_path: Path) -> None:
    image = tmp_path / "shot.png"
    image.touch()
    app = WorkbenchApp()
    async with app.run_test() as pilot:
        composer = app.query_one(LiveComposer)
        area = app.query_one(_ComposerTextArea)
        for prefix, pasted, suffix, expected in [
            ("", f"see {FIRST}", "word", f"see {LABEL} word"),
            ("", FIRST, " word", f"{LABEL} word"),
            ("", "plain", ".", "plain."),
            ("", f"{FIRST} text", ".", f"{LABEL} text."),
            ("see:", FIRST, ".", f"see:{FIRST}."),
            (LABEL, FIRST, ".", f"{LABEL}{FIRST}."),
            ("#helper ", str(image), "", f"#helper {image}"),
            ("!cat ", FIRST, ".", f"!cat {FIRST}."),
            ("` ", FIRST, ".`", f"` {FIRST}.`"),
            ("/cmd ", FIRST, ".", f"/cmd {FIRST}."),
        ]:
            composer.set_text(prefix + suffix)
            area.move_cursor((0, len(prefix)))
            area.post_message(events.Paste(pasted))
            await pilot.pause()
            assert composer.text == expected
