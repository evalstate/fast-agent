"""Sandbox returns are independent of printed output and compact previews."""

from __future__ import annotations

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent
from textual.app import App

from fast_agent.types import PromptMessageExtended
from fast_agent.ui.live.model import SandboxCellItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_item_parts
from fast_agent.ui.live.widgets import CopyArtifactRequested, PayloadStatic, SandboxCellWidget

_HEADER = "Script completed in 0.27s (1 call)\n"
_CODE = 'print("printed")\nvalue'


def _finish(envelope: str) -> tuple[SessionActivityStore, SandboxCellItem]:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("run")
    cell = reducer.start_sandbox_cell("sbx", _CODE)
    reducer.finish_sandbox_cell("sbx", result_text=envelope)
    return store, cell


def test_return_preserves_sanitized_payload_and_excludes_runtime_trailers() -> None:
    value = "  first\n\n    " + "x" * 200 + "\nNote: user text\nError:\nOutput:\nResult:\nlast\n"
    raw = value.replace("first", "\x1b[31mfirst\x1b[0m\x00").replace("\n", "\r\n")
    store, cell = _finish(
        _HEADER
        + "Output:\nprinted\nResult:\n"
        + raw
        + "\nNote: 1 command returned while still running, so the output this script "
        "saw from it is incomplete:\n- process-1\nWait for it"
    )
    assert cell.stdout_text == "printed"
    assert cell.return_text == value
    assert cell.return_preview == "first " + "x" * 154
    assert cell.error_traceback is None
    assert [(a.label, a.content) for a in store.copyable_artifacts()] == [
        ("sandbox 1 script", _CODE),
        ("sandbox 1 stdout", "printed"),
        ("sandbox 1 result", value),
    ]


@pytest.mark.parametrize(
    "envelope",
    [
        _HEADER + "Output:\njust a print",
        "Script failed in 0.2s (0 calls)\nError:\nResult:\nnot a return",
        _HEADER + "(no output; print() values or end with an expression)",
        "raw stdout",
    ],
)
def test_no_synthetic_result(envelope: str) -> None:
    store, cell = _finish(envelope)
    assert not cell.return_text
    assert cell.return_preview is None
    assert not any(a.item_id.endswith(":result") for a in store.copyable_artifacts())


def test_media_handles_summarized_without_swallowing_other_values() -> None:
    ordinary = '{"media_id": 17, "title": "document"}'
    _, cell = _finish(
        _HEADER
        + "Result:\n"
        + ordinary
        + "\nNote: a function call was not awaited, so its result was lost (the call still ran). "
        "Use `r = await name(...)`."
    )
    assert cell.return_text == ordinary

    handle = '{"type": "image", "mime_type": "image/png", "media_id": "media-1"}'
    trailer = "\nAttached 1 media item(s) referenced by the result."
    store, cell = _finish(_HEADER + f"Result:\n[{handle}]" + trailer)
    assert cell.return_text == cell.return_preview == "image attached"
    assert store.copyable_artifacts()[-1].content == "image attached"

    title = "x" * 200
    _, mixed = _finish(_HEADER + f'Result:\n["{title}", {handle}]' + trailer)
    assert mixed.return_text == f'["{title}", "image attached"]'


def test_hydrate_return_only_from_history() -> None:
    value = "row\n  " + "x" * 200 + "\nend"
    result = CallToolResult(content=[TextContent(type="text", text=_HEADER + "Result:\n" + value)])
    call = CallToolRequest(
        method="tools/call",
        params=CallToolRequestParams(name="exec_sandbox", arguments={"code": "value"}),
    )
    store = SessionActivityStore()
    ActivityReducer(store).hydrate_from_history(
        [
            PromptMessageExtended(role="user", content=[TextContent(type="text", text="run")]),
            PromptMessageExtended(role="assistant", content=[], tool_calls={"sbx": call}),
            PromptMessageExtended(role="user", content=[], tool_results={"sbx": result}),
        ]
    )
    (cell,) = [item for item in store.all_items() if isinstance(item, SandboxCellItem)]
    assert not cell.stdout_text
    assert cell.return_text == value
    assert store.copyable_artifacts()[-1].content == value


def test_scrollback_result_separate_and_bounded_even_when_expanded() -> None:
    value = "begin\n  " + "x" * 3000 + "\nlast"
    _, cell = _finish(_HEADER + "Output:\nprinted\nResult:\n" + value)
    for detail in ("minimal", "calm"):
        parts = render_item_parts(cell, cols=100, detail=detail)
        assert not any(p.copy_artifact and p.copy_artifact.content == value for p in parts)
    for detail in ("detail", "calm"):
        if detail == "calm":
            cell.expanded = True
            cell.auto_expanded_reason = "user"
        parts = render_item_parts(cell, cols=100, detail=detail)
        payloads = [p for p in parts if p.kind == "payload"]
        assert [p.copy_artifact.content for p in payloads if p.copy_artifact] == [
            _CODE,
            "printed",
            value,
        ]
        body = payloads[-1].text.plain
        assert body.startswith(value[:2400])
        assert "last" not in body
        assert parts[parts.index(payloads[-1]) - 1].text.plain.strip() == (
            "result · 3,013 chars · /copy for full result"
        )
        assert body.endswith("613 chars omitted · /copy for full result")


@pytest.mark.parametrize("ending", ["", "\n", "\r\n"])
def test_scrollback_copy_hint_counts_only_omitted_lines(ending: str) -> None:
    value = (ending or "\n").join(f"row {n}" for n in range(60)) + ending
    _, cell = _finish(_HEADER + "Result:\n" + value)
    cell.return_text = value  # Also cover display-only input without reducer normalization.
    parts = render_item_parts(cell, cols=100, detail="detail")
    label, body = [p.text.plain for p in parts if "/copy for full result" in p.text.plain]
    assert label.strip() == "result · 60 lines · /copy for full result"
    assert body.endswith("20 lines omitted · /copy for full result")


def test_scrollback_exact_line_cap_with_final_newline_is_quiet() -> None:
    value = "row\n" * 40
    _, cell = _finish(_HEADER + "Result:\n" + value)
    parts = render_item_parts(cell, cols=100, detail="detail")
    assert any(p.text.plain.strip() == "result" for p in parts)
    assert any(p.text.plain == value for p in parts)
    assert not any("/copy for full result" in p.text.plain for p in parts)


@pytest.mark.asyncio
async def test_fullscreen_disclosure_and_copy_use_separate_full_payloads() -> None:
    copied: list[str] = []

    class Host(App[None]):
        def on_copy_artifact_requested(self, message: CopyArtifactRequested) -> None:
            copied.append(message.artifact.content)

    value = "  row\n" * 50 + "end"
    _, cell = _finish(_HEADER + "Output:\nprinted\nResult:\n" + value)
    card = SandboxCellWidget(cell, disclosure="minimal")
    app = Host()
    async with app.run_test() as pilot:
        await app.mount(card)
        await pilot.pause()
        card.focus()
        assert not card.query("#sbx-result")
        card.refresh_from_item(cell, disclosure="calm")
        label = card.query_one("#sbx-result-lbl")
        result = card.query_one("#sbx-result", PayloadStatic)
        assert not result.display
        card.refresh_from_item(cell, disclosure="detail")
        assert result.display
        assert str(label.render()).strip() == (
            "result · 51 lines · Enter expand · r copy full result"
        )
        assert str(result.render()).endswith("11 lines omitted · Enter expand · r copy full result")
        assert "end" not in str(result.render())
        await pilot.press("c", "o", "r")
        assert copied == [_CODE, "printed", value]

        card.refresh_from_item(cell, disclosure="calm")
        await pilot.press("enter")
        assert result.display
        assert str(label.render()).strip() == "result"
        assert str(result.render()) == value

        # A changed tail with the same preview must invalidate the cached body.
        cell.return_text = "  row\n" * 2100 + "last"
        card.refresh_from_item(cell)
        body = str(result.render())
        assert str(label.render()).strip() == "result · 2,101 lines · r copy full result"
        assert "101 lines omitted · r copy full result" in body
        assert body.endswith("last")
        assert len(body) < len(cell.return_text)
        await pilot.press("r")
        assert copied[-1] == cell.return_text

        cell.return_text = "row\n" * 2001
        card.refresh_from_item(cell)
        assert str(label.render()).strip() == "result · 2,001 lines · r copy full result"
        assert "1 line omitted · r copy full result" in str(result.render())

        cell.return_text = "row\n" * 2000
        card.refresh_from_item(cell)
        assert str(label.render()).strip() == "result"
        assert str(result.render()) == cell.return_text

        cell.return_text = "x" * (256 * 1024 + 1)
        card.refresh_from_item(cell)
        assert str(label.render()).strip() == "result · 262,145 chars · r copy full result"
        assert "1 char omitted · r copy full result" in str(result.render())


def test_legacy_envelope_does_not_treat_printed_labels_as_errors_or_notes() -> None:
    output = "start\nError:\n0 errors\nOutput:\nNote: user note\nAttached file\nend"
    _, cell = _finish(_HEADER + "Output:\n" + output + "\nResult:\nactual")
    assert cell.stdout_text == output
    assert not cell.error_traceback
    assert cell.return_text == "actual"


def test_an_oversized_line_reference_in_an_error_is_not_an_integer() -> None:
    detail = "ValueError: line " + "9" * 5000
    _, cell = _finish("Script failed in 0.2s (0 calls)\nError:\n" + detail)
    assert cell.error_traceback == detail
    assert cell.error_line_no is None
