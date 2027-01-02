"""Keyboard, display and probe contracts for the Live llama.cpp sheet."""

from __future__ import annotations

import asyncio

import pytest
from rich.cells import cell_len
from rich.console import Console

from fast_agent.llm.llamacpp_discovery import LlamaCppModelListing
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, SheetHost, TextEvent, layout_frame
from fast_agent.ui.live.stream_terminal import TerminalInputParser
from fast_agent.ui.llamacpp_model_picker import (
    LlamaCppModelPickerContext,
    LlamaCppModelPickerResult,
    LlamaCppModelPickerSheet,
)

_MODELS = (
    LlamaCppModelListing("example/model", "llamacpp", 131072, 16384, 32768, "loaded"),
    LlamaCppModelListing("example/another", "llamacpp", None, status="unloaded"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (b"\r\r", LlamaCppModelPickerResult("start_now", "example/model")),
        (
            b"\x1b[B\x1b[C\x1b[B\r",
            LlamaCppModelPickerResult("start_now_with_shell", "example/another"),
        ),
        (b"\x1b[A\tk\r", LlamaCppModelPickerResult("generate_overlay", "example/another")),
        (b"\tjh\x1b[B\t\r", LlamaCppModelPickerResult("start_now_with_shell", "example/another")),
        (b"\r\x1b[Z\x1b[B\r\r", LlamaCppModelPickerResult("start_now", "example/another")),
        (b"\x1b[C\x1b[D\x1b[A\r\r", LlamaCppModelPickerResult("start_now", "example/another")),
        (b"\x1b", None),
        (b"\tq", None),
        (b"\r\x03", None),
        (b"\r\x1b", None),
    ],
)
async def test_choose_model_and_action(
    keys: bytes, expected: LlamaCppModelPickerResult | None
) -> None:
    host = SheetHost(LlamaCppModelPickerSheet(_MODELS))
    parser = TerminalInputParser()
    for event in [*parser.feed(keys), *parser.flush_pending_escape()]:
        host.handle_event(event)
    assert host.closed and host.future.result() == expected


def test_direct_choice_never_offers_an_action_the_caller_will_ignore() -> None:
    sheet = LlamaCppModelPickerSheet(_MODELS, mode="choose")
    sheet.handle(KeyEvent("tab"))
    assert "session only" in sheet.frame().status
    assert not sheet.handle(KeyEvent("focus_row", row_index=1)).done
    result = sheet.handle(KeyEvent("enter"))
    assert result.done and result.result is not None and result.result.model_id == "example/another"


@pytest.mark.parametrize("name", ["Qwen", "Llama", "Jamba", "Kimi", "Hermes"])
def test_shortcut_letters_always_find_matching_models(name: str) -> None:
    model = LlamaCppModelListing(f"local/{name}-7B", "llamacpp", 8192)
    sheet = LlamaCppModelPickerSheet((*_MODELS, model), mode="choose")
    for event in TerminalInputParser().feed(name.lower().encode()):
        assert not sheet.handle(event).done
    assert [row.key for row in sheet.frame().rows] == [model.model_id]
    assert sheet.handle(KeyEvent("enter")).result == LlamaCppModelPickerResult(
        "start_now", model.model_id
    )


@pytest.mark.parametrize("key", ["j", "k", "q", "c"])
def test_unsuccessful_filter_never_moves_or_launches_a_model(key: str) -> None:
    sheet = LlamaCppModelPickerSheet(_MODELS)
    assert not sheet.handle(TextEvent(key)).done
    assert sheet.frame().query == key
    assert not sheet.handle(KeyEvent("enter")).done
    assert not sheet.frame().rows


def test_paste_cannot_open_actions_and_empty_results_have_no_stale_selection() -> None:
    sheet = LlamaCppModelPickerSheet(_MODELS)
    sheet.handle(PasteEvent("  \x1b[31mAnother\x1b[0m\nEXAMPLE\r"))
    assert sheet.frame().query == "Another EXAMPLE"
    assert sheet.frame().rows[0].key == "example/another"
    sheet.handle(TextEvent("z"))
    assert not sheet.frame().rows and not sheet.frame().preview
    for key in ("tab", "right", "enter", "down"):
        assert not sheet.handle(KeyEvent(key)).done
    assert "No matching" in sheet.frame().empty_message
    sheet.handle(KeyEvent("backspace"))
    sheet.handle(KeyEvent("enter"))
    assert sheet.frame().title == "llama.cpp actions"
    assert not sheet.handle(PasteEvent("q")).done
    sheet.handle(TextEvent("h"))
    assert sheet.frame().query == "Another EXAMPLE"
    sheet.handle(KeyEvent("ctrl_u"))
    assert len(sheet.frame().rows) == len(_MODELS)
    sheet.handle(TextEvent("q"))
    assert not sheet.handle(KeyEvent("escape")).done
    assert len(sheet.frame().rows) == len(_MODELS)
    assert sheet.handle(KeyEvent("escape")).done


def test_tapping_a_filtered_row_selects_the_matching_model_and_context() -> None:
    model = LlamaCppModelListing("org/final", "llamacpp", 8192, aliases=("Kimi local model",))
    sheet = LlamaCppModelPickerSheet((_MODELS[0], _MODELS[1], model))
    sheet.handle(TextEvent("k"))
    assert sheet.frame().rows[0].key == "org/final"
    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(PasteEvent("mo"))
    sheet.handle(KeyEvent("focus_row", row_index=1))
    assert "Training 8,192" in _preview(sheet)
    sheet.handle(KeyEvent("tab"))
    assert sheet.frame().echo == "org/final"
    sheet.handle(KeyEvent("focus_row", row_index=2))
    assert sheet.handle(KeyEvent("enter")).result == LlamaCppModelPickerResult(
        "generate_overlay", "org/final"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("cols", "rows"), [(40, 14), (40, 18), (32, 16), (60, 16), (100, 24)])
async def test_picker_reflows_and_shows_runtime_configured_and_training_separately(
    cols: int, rows: int
) -> None:
    host = SheetHost(LlamaCppModelPickerSheet(_MODELS))

    def visible(width: int, height: int) -> str:
        host.set_viewport(width, height)
        lines = layout_frame(host.frame(), width, min(height - 1, 18), no_color=True)
        assert len(lines) < height
        assert all(cell_len(t.plain) < width for t, _ in lines)
        return "\n".join(line.plain for line, _ in lines)

    models = visible(cols, rows)
    assert "example/model" in models and "loaded" in models
    assert "Runtime 16,384" in models
    assert "Configured 32,768" in models
    assert "Training 131,072" in models
    assert "enter" in models
    host.handle_event(KeyEvent("enter"))
    assert not host.closed
    actions = visible(cols, rows)
    assert "example/model" in actions
    assert "Start now" in actions and "Write overlay only" in actions
    assert len([line for line in actions.splitlines() if "Start now" in line]) == 2
    host.handle_event(KeyEvent("down"))
    assert "shell" in visible(40, 16)
    assert "fast-agent go -x" in visible(108, 25)
    host.handle_event(KeyEvent("enter"))
    assert host.future.result() == LlamaCppModelPickerResult(
        "start_now_with_shell", "example/model"
    )


def _preview(sheet: LlamaCppModelPickerSheet) -> str:
    return " ".join(t.plain for t in sheet.frame().preview)


@pytest.mark.asyncio
async def test_compact_picker_highlights_the_entire_two_line_tap_target() -> None:
    console = Console()
    host = SheetHost(LlamaCppModelPickerSheet(_MODELS))
    host.set_viewport(45, 18)
    lines = layout_frame(host.frame(), 45, 17)
    first = next(i for i, (line, _) in enumerate(lines) if "example/model" in line.plain)
    for line, _ in lines[first : first + 2]:
        style = line.get_style_at_offset(console, 43)
        assert style.meta.get("sheet_row") == 0
        assert style.reverse
    await host.aclose()


@pytest.mark.asyncio
async def test_probe_results_are_cached_by_model_even_when_they_arrive_out_of_order() -> None:
    first = asyncio.Event()
    calls: list[str] = []

    async def probe(model_id: str) -> LlamaCppModelPickerContext | int:
        calls.append(model_id)
        if model_id == "example/model":
            await first.wait()
            return 75264
        return LlamaCppModelPickerContext(8192, 262144)

    sheet = LlamaCppModelPickerSheet(_MODELS, probe)
    host = SheetHost(sheet)
    host.handle_event(KeyEvent("down"))
    host.handle_event(KeyEvent("up"))
    host.handle_event(KeyEvent("down"))
    await asyncio.sleep(0)
    assert calls == ["example/model", "example/another"]
    first.set()
    await asyncio.sleep(0)
    assert "Runtime 8,192" in _preview(sheet) and "Training 262,144" in _preview(sheet)
    host.handle_event(KeyEvent("up"))
    assert "Runtime 75,264" in _preview(sheet) and "Training 131,072" in _preview(sheet)
    await asyncio.sleep(0)
    assert len(calls) == 2
    await host.aclose()


@pytest.mark.asyncio
async def test_probe_failure_can_be_retried_and_closing_cancels_pending_work() -> None:
    stopped = asyncio.Event()
    attempts = 0

    async def probe(model_id: str) -> int:
        nonlocal attempts
        if model_id == "example/another":
            attempts += 1
            if attempts == 1:
                raise ValueError("failed lookup")
            return 2048
        try:
            await asyncio.Future()
        finally:
            stopped.set()
        raise AssertionError("expected cancellation")

    sheet = LlamaCppModelPickerSheet(_MODELS, probe)
    host = SheetHost(sheet)
    host.handle_event(KeyEvent("down"))
    await asyncio.sleep(0)
    assert "unavailable" in _preview(sheet)
    host.handle_event(KeyEvent("up"))
    host.handle_event(KeyEvent("down"))
    await asyncio.sleep(0)
    assert "Runtime 2,048" in _preview(sheet)
    host.handle_event(KeyEvent("escape"))
    await host.aclose()
    assert stopped.is_set()
