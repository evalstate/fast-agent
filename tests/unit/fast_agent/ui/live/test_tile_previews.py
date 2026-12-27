"""Attachment identity in the shared history and queue previews."""

import pytest

from fast_agent.ui.live.composer_sheets import HistorySearchSheet, QueueSheet
from fast_agent.ui.live.model import QueuedInputMessage
from fast_agent.ui.live.sheet_host import KeyEvent, layout_frame


def _sheet(kind: str, first: str, second: str) -> HistorySearchSheet | QueueSheet:
    if kind == "history":
        return HistorySearchSheet([second, first])
    return QueueSheet(
        [
            QueuedInputMessage("1", "user", None, first),
            QueuedInputMessage("2", "user", None, second),
        ]
    )


@pytest.mark.parametrize("kind", ["history", "queue"])
def test_preview_identifies_same_name_files_under_a_shared_directory(kind: str) -> None:
    root = "/long/common/path/that/would/be/clipped/in/the/detail/pane"
    first = f"inspect ^file:{root}/one/docs/same.txt"
    second = f"inspect ^file:{root}/two/docs/same.txt"
    sheet = _sheet(kind, first, second)

    for index, folder in enumerate(("one", "two")):
        if index:
            sheet.handle(KeyEvent("down"))
        frame = sheet.frame()
        assert frame.rows[frame.cursor].label == "inspect [same.txt]"
        for cols in (80, 120):
            preview = "\n".join(line.plain for line, _ in layout_frame(frame, cols, 16))
            assert f"{folder}/docs/same.txt" in preview
            assert root not in preview

    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.result is not None
    assert step.result.text == second


@pytest.mark.parametrize("kind", ["history", "queue"])
def test_preview_never_marks_a_literal_label_as_an_attachment(kind: str) -> None:
    literal = "inspect [same.txt]"
    attachment = "inspect ^file:/tmp/real/same.txt"
    sheet = _sheet(kind, attachment, literal)

    frame = sheet.frame()
    assert [row.label for row in frame.rows] == [literal, literal]
    assert frame.detail is not None
    assert any("real/same.txt" in line.plain for line in frame.detail.lines)

    sheet.handle(KeyEvent("down"))
    detail = sheet.frame().detail
    assert detail is not None
    assert [line.plain for line in detail.lines] == [literal]
    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.result is not None
    assert step.result.text == literal


def test_queue_preview_only_marks_ambiguous_files_while_both_are_queued() -> None:
    first = QueuedInputMessage("1", "user", None, "read ^file:/one/same.txt")
    items = [first]
    sheet = QueueSheet(lambda: items)
    items.append(QueuedInputMessage("2", "user", None, "send ^file:/two/same.txt"))
    detail = sheet.frame().detail
    assert detail is not None
    assert any("one/same.txt" in line.plain for line in detail.lines)

    items.pop()
    detail = sheet.frame().detail
    assert detail is not None
    assert [line.plain for line in detail.lines] == ["read [same.txt]"]
