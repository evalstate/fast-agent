"""The same reference setup choices and shortcuts must work in both Live hosts."""

from __future__ import annotations

from dataclasses import replace

import pytest
from rich.cells import cell_len

from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, SheetHost, TextEvent, layout_frame
from fast_agent.ui.live.stream_terminal import TerminalInputParser
from fast_agent.ui.model_reference_picker import (
    ModelReferencePickerItem,
    ModelReferencePickerResult,
    ModelReferencePickerSheet,
)

_MISSING = ModelReferencePickerItem(
    token="$team.reviewer",
    priority="required",
    status="missing",
    summary="Choose a review model.",
    current_value=None,
    references=("agent-a", "agent-b"),
)
_CONFIGURED = ModelReferencePickerItem(
    token="$system.fast",
    priority="configured",
    status="configured",
    summary="A faster model.",
    current_value="local-small",
    references=(),
    removable=True,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (b"\r", ModelReferencePickerResult("set", "$team.reviewer")),
        (b"\x1b[B\r", ModelReferencePickerResult("set", "$system.fast")),
        (b"add\r", ModelReferencePickerResult("custom", None)),
        (b"done\r", ModelReferencePickerResult("done", None)),
        (b"\x1b[A\x1b[B\r", ModelReferencePickerResult("set", "$team.reviewer")),
        (b"q\x15\x1b[A\r", ModelReferencePickerResult("done", None)),
        (b"local\r", ModelReferencePickerResult("set", "$system.fast")),
        (b"agent-b\r", ModelReferencePickerResult("set", "$team.reviewer")),
        (b"\x03", None),
        (b"\x1b", None),
    ],
)
async def test_setup_choices(keys: bytes, expected: ModelReferencePickerResult | None) -> None:
    host = SheetHost(ModelReferencePickerSheet((_MISSING, _CONFIGURED)))
    parser = TerminalInputParser()
    for event in [*parser.feed(keys), *parser.flush_pending_escape()]:
        host.handle_event(event)
    assert host.closed and host.future.result() == expected


def test_removing_a_saved_reference_requires_confirmation() -> None:
    sheet = ModelReferencePickerSheet((_MISSING, _CONFIGURED))
    for index in (0, 2, 3):
        sheet.handle(KeyEvent("focus_row", row_index=index))
        assert not sheet.handle(KeyEvent("delete")).done
        assert not sheet.frame().prompt
        assert all(hint.verb != "remove" for hint in sheet.frame().hints)
    sheet.handle(PasteEvent("fast"))
    assert any(hint.verb == "remove" for hint in sheet.frame().hints)
    assert not sheet.handle(KeyEvent("delete")).done
    assert "$system.fast" in sheet.frame().prompt
    assert not sheet.handle(KeyEvent("escape")).done
    assert not sheet.frame().prompt and sheet.frame().query == "fast"
    sheet.handle(KeyEvent("delete"))
    result = sheet.handle(KeyEvent("enter"))
    assert result.done and result.result == ModelReferencePickerResult("unset", "$system.fast")


def test_letters_and_backspace_filter_even_on_a_removable_row() -> None:
    sheet = ModelReferencePickerSheet((_CONFIGURED, replace(_CONFIGURED, token="$custom.xai")))
    for char in "xaiqjk":
        assert not sheet.handle(TextEvent(char)).done
    assert not sheet.frame().rows and sheet.frame().query == "xaiqjk"
    assert not sheet.handle(KeyEvent("delete")).done
    for _ in range(3):
        assert not sheet.handle(KeyEvent("backspace")).done
    assert [row.key for row in sheet.frame().rows] == ["$custom.xai"]
    assert not sheet.handle(KeyEvent("escape")).done
    assert not sheet.frame().query
    assert sheet.handle(KeyEvent("escape")).done


@pytest.mark.asyncio
@pytest.mark.parametrize(("cols", "rows"), [(40, 14), (40, 18), (32, 16), (60, 16), (100, 24)])
async def test_setup_keeps_selected_reference_and_its_diagnostics_visible(
    cols: int, rows: int
) -> None:
    items = tuple(
        replace(_MISSING, token=f"$team.item{i}", summary=f"Summary {i}") for i in range(20)
    )
    host = SheetHost(ModelReferencePickerSheet(items))
    host.set_viewport(cols, rows)

    def visible() -> str:
        lines = layout_frame(host.frame(), cols, min(rows - 1, 18), no_color=True)
        assert len(lines) < rows
        assert all(cell_len(t.plain) < cols for t, _ in lines)
        return "\n".join(t.plain for t, _ in lines)

    initial = visible()
    assert "$team.item0" in initial and "Summary 0" in initial and "agent-a" in initial
    host.handle_event(KeyEvent("end"))
    assert "Done" in visible()
    host.handle_event(KeyEvent("up"))
    host.handle_event(KeyEvent("up"))
    active = visible()
    assert "$team.item19" in active and "Summary 19" in active
    assert "$team.item0" not in active
    host.handle_event(KeyEvent("enter"))
    assert host.future.result() == ModelReferencePickerResult("set", "$team.item19")


def test_multicell_diagnostics_are_bounded_and_control_free() -> None:
    item = replace(
        _CONFIGURED,
        current_value="\x1b[31m👩‍💻🇺🇸" * 10,
        references=("a\nb",),
    )
    frame = ModelReferencePickerSheet((item,)).frame(cols=40)
    for line, _ in layout_frame(frame, 40, 12):
        assert cell_len(line.plain) < 40
        assert "\x1b" not in line.plain and "\n" not in line.plain
