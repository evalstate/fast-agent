"""Sandbox inputs are projected as program + text counts on every display surface."""

from __future__ import annotations

import json

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent

from fast_agent.config import LoggerSettings, Settings, ToolDisplaySettings
from fast_agent.constants import FAST_AGENT_TOOL_METADATA
from fast_agent.types import PromptMessageExtended
from fast_agent.ui import console
from fast_agent.ui.console_display import ConsoleDisplay
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.history_formatters import format_history_turn_markdown
from fast_agent.ui.live.model import SandboxCellItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_item_parts
from fast_agent.ui.sandbox_display import SandboxStream
from fast_agent.ui.streaming.segments import StreamSegmentAssembler

_NAME = "exec_sandbox"
_META = {"variant": "code", "language": "python", "code_arg": "code", "literal_blocks": True}
_RAW = {**_META, "code_arg": "input", "code_format": "raw"}
_CODE = "print(42)"
_BODY = "secret\r\nπ"
_SUMMARY = "literal code · 2 lines · 10 bytes"
_INPUT = f"{_CODE}\n# %% literal:code\n{_BODY}"
_MAP = {"literals": {"code": _BODY, "empty": ""}, "code": _CODE}


@pytest.mark.parametrize("layout", ["compact", "full"])
@pytest.mark.parametrize(("args", "meta"), [(_MAP, _META), ({"input": _INPUT}, _RAW)])
def test_console_separates_program_from_literal_text(layout, args, meta) -> None:
    settings = ToolDisplaySettings(layout=layout)
    display = ConsoleDisplay(Settings(logger=LoggerSettings(tool_display=settings)))
    with console.console.capture() as capture:
        display.show_tool_call(_NAME, args, metadata=meta)
    text = capture.get()
    assert _CODE in text and _SUMMARY in text
    assert "secret" not in text and "# %% literal:" not in text
    if args is _MAP:
        assert "literal empty · 0 lines · 0 bytes" in text


@pytest.mark.parametrize(
    ("wire", "meta"),
    [
        (json.dumps(_MAP), _META),
        (json.dumps({"code": _CODE, "literals": {"code": _BODY}}), _META),
        (json.dumps({"literals": {"a": '"},"code":"secret', "code": _BODY}, "code": _CODE}), _META),
        (_INPUT, _RAW),
        (json.dumps({"input": _INPUT}), _META),
        (json.dumps({"input": _INPUT}), _RAW),
        (json.dumps(_MAP), _RAW),
    ],
)
@pytest.mark.parametrize("name", [_NAME, "Exec_Sandbox"])
def test_stream_never_previews_a_literal_even_for_split_headers(wire, meta, name) -> None:
    stream = StreamSegmentAssembler(
        base_kind="markdown",
        tool_prefix="->",
        tool_metadata_resolver=lambda tool: meta if tool == _NAME else None,
    )
    store = SessionActivityStore()
    live = LiveDisplay(store, ActivityReducer(store))
    event = {"tool_name": name, "tool_use_id": "sb"}
    with live.streaming_assistant_message(
        tool_metadata_resolver=lambda tool: meta if tool == _NAME else None
    ) as handle:
        for char in wire:
            chunk = {**event, "chunk": char}
            stream.handle_tool_event("delta", chunk)
            handle.handle_tool_event("delta", chunk)
            [cell] = [item for item in store.all_items() if isinstance(item, SandboxCellItem)]
            assert _CODE.startswith(cell.code.rstrip("\n"))
            [segment] = stream.segments
            assert "secret" not in segment.text and "literals" not in segment.text
            if preview := segment.code_preview:
                assert _CODE.startswith(preview.code.rstrip("\n"))
        assert cell.code.rstrip("\n") == _CODE
        stream.handle_tool_event("stop", event)
        handle.handle_tool_event("stop", event)
    [segment] = stream.segments
    assert segment.code_preview and segment.code_preview.code.rstrip("\n") == _CODE
    assert _SUMMARY in segment.text


def test_live_cell_and_copy_project_program_only_and_reject_malformed_replacement() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    live = LiveDisplay(store, reducer)
    live.show_tool_call(_NAME, _MAP, tool_call_id="sb", metadata=_META)
    [cell] = [item for item in store.all_items() if isinstance(item, SandboxCellItem)]
    parts = render_item_parts(cell, cols=100, no_color=True)
    assert _SUMMARY in "\n".join(p.text.plain for p in parts if p.kind == "chrome")
    assert [p.copy_artifact.content for p in parts if p.copy_artifact] == [_CODE]

    pending = reducer.stream_sandbox_code_delta("bad", '{"code":"print(42)"')
    live.show_tool_call(
        _NAME,
        {"code": _CODE, "literals": {"src": ["secret"]}},
        tool_call_id="bad",
        metadata=_META,
    )
    assert not pending.code
    assert pending.literal_rows == ("Invalid sandbox arguments",)


def _history(args, meta, name=_NAME):
    call = CallToolRequest(
        method="tools/call", params=CallToolRequestParams(name=name, arguments=args)
    )
    history = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="go")]),
        PromptMessageExtended(role="assistant", content=[], tool_calls={"sb": call}),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={"sb": CallToolResult(content=[])},
            channels={
                FAST_AGENT_TOOL_METADATA: [TextContent(type="text", text=json.dumps({"sb": meta}))]
            },
        ),
    ]
    inspector, _ = format_history_turn_markdown(history)
    store = SessionActivityStore()
    ActivityReducer(store).hydrate_from_history(history)
    [cell] = [item for item in store.all_items() if isinstance(item, SandboxCellItem)]
    assert call.params.arguments == args
    return inspector, "\n".join([cell.code, *cell.literal_rows])


@pytest.mark.parametrize("name", [_NAME, "Exec_Sandbox"])
@pytest.mark.parametrize("enabled", [True, False])
def test_history_uses_recorded_policy_and_keeps_native_arguments(enabled: bool, name: str) -> None:
    meta = dict(_RAW)
    if not enabled:
        del meta["literal_blocks"]
    for text in _history({"input": _INPUT}, meta, name):
        assert _CODE in text
        assert (_SUMMARY in text) == enabled
        assert ("secret" in text) != enabled


@pytest.mark.parametrize(
    ("wire", "meta"),
    [
        (r'{"code":"print(42)\u","literals":{"code":"secret"}}', _META),
        ('{"code":"print(42)","literals":{"x":"secret","x":"more"}}', _META),
        ('{"literals":{"code":"secret"}}', _META),
        ("print(42)\n# %% literal:invalid name\nsecret", _RAW),
    ],
)
def test_malformed_stream_never_falls_back_to_rendering_json_or_body(wire, meta) -> None:
    stream = StreamSegmentAssembler(
        base_kind="markdown", tool_prefix="->", tool_metadata_resolver=lambda _: meta
    )
    event = {"tool_name": _NAME, "tool_use_id": "sb"}
    stream.handle_tool_event("delta", {**event, "chunk": wire})
    [segment] = stream.segments
    assert "secret" not in segment.text
    stream.handle_tool_event("stop", event)
    [segment] = stream.segments
    assert not segment.code_preview
    assert "Invalid sandbox arguments" in segment.text
    assert "secret" not in segment.text


def test_legacy_freeform_and_json_code_keep_literal_comments() -> None:
    off = dict(_RAW)
    del off["literal_blocks"]
    store = SessionActivityStore()
    live = LiveDisplay(store, ActivityReducer(store))
    with live.streaming_assistant_message(tool_metadata_resolver=lambda _: off) as handle:
        handle.handle_tool_event(
            "delta", {"tool_name": _NAME, "tool_use_id": "old", "chunk": _INPUT}
        )
        [cell] = [item for item in store.all_items() if isinstance(item, SandboxCellItem)]
        assert "secret" in cell.code
    live.show_tool_call(_NAME, {"code": _INPUT}, tool_call_id="new", metadata=_META)
    [_, new] = [item for item in store.all_items() if isinstance(item, SandboxCellItem)]
    assert "secret" in new.code and not new.literal_rows


def test_streaming_json_surrogate_pair_can_split_at_any_character() -> None:
    stream = StreamSegmentAssembler(
        base_kind="markdown", tool_prefix="->", tool_metadata_resolver=lambda _: _META
    )
    code = "print('🌲')"
    for char in json.dumps({"literals": {"code": "secret"}, "code": code}):
        stream.handle_tool_event("delta", {"tool_name": _NAME, "tool_use_id": "sb", "chunk": char})
        if preview := stream.segments[0].code_preview:
            assert code.startswith(preview.code)
    assert preview is not None and preview.code == code


@pytest.mark.parametrize("wire", ["{'x': 1}", "{\n  'x': 1\n}"])
def test_raw_dictionary_expression_is_still_python(wire: str) -> None:
    stream = StreamSegmentAssembler(
        base_kind="markdown", tool_prefix="->", tool_metadata_resolver=lambda _: _RAW
    )
    event = {"tool_name": _NAME, "tool_use_id": "sb"}
    for char in wire:
        stream.handle_tool_event("delta", {**event, "chunk": char})
    preview = stream.segments[0].code_preview
    assert preview and preview.code == wire
    stream.handle_tool_event("stop", event)
    preview = stream.segments[0].code_preview
    assert preview and preview.code == wire


def test_raw_fallback_skips_long_whitespace_before_and_after_brace() -> None:
    stream = SandboxStream.for_tool(_RAW)
    for chunk in (" " * 100_000, "{", "\n" * 100_000):
        assert stream.feed(chunk) == ""
        assert len(stream.header) <= 128
    assert stream.feed(json.dumps({"input": _INPUT})[1:]).strip() == _CODE


@pytest.mark.parametrize(
    "args",
    [
        {"code": _CODE, "extra": 1},
        _MAP,
        {"input": _INPUT, "extra": "ignored"},
        {"__freeform__": _INPUT},
    ],
)
def test_off_ignores_extras_and_preserves_historical_fields(args) -> None:
    meta = {k: v for k, v in _META.items() if k != "literal_blocks"}
    display = ConsoleDisplay(Settings())
    with console.console.capture() as capture:
        display.show_tool_call(_NAME, args, metadata=meta)
    for text in (capture.get(), *_history(args, meta)):
        assert _CODE in text
        assert "Invalid sandbox" not in text and "literal code ·" not in text
        assert ("secret" in text) == ("code" not in args)


def test_legacy_json_completion_ignores_duplicates_and_unused_invalid_unicode() -> None:
    meta = {"variant": "code", "code_arg": "code", "language": "python"}
    stream = StreamSegmentAssembler(
        base_kind="markdown", tool_prefix="->", tool_metadata_resolver=lambda _: meta
    )
    event = {"tool_name": _NAME, "tool_use_id": "sb"}
    wire = r'{"code":"print(42)","extra":"\ud800","extra":"unused","ignored":"\ud800"}'
    stream.handle_tool_event("delta", {**event, "chunk": wire})
    stream.handle_tool_event("stop", event)
    preview = stream.segments[0].code_preview
    assert preview and preview.code == _CODE and not preview.literal_rows


@pytest.mark.parametrize(
    ("name", "meta"),
    [
        ("other__exec_sandbox", None),
        ("Exec_Sandbox", {"variant": "code", "code_arg": "content", "language": "text"}),
    ],
)
def test_different_tools_keep_their_own_arguments(name, meta) -> None:
    display = ConsoleDisplay(Settings())
    with console.console.capture() as capture:
        display.show_tool_call(name, {"content": "other tool's data"}, metadata=meta)
    assert "other tool's data" in capture.get()


@pytest.mark.parametrize("enabled", [True, False])
def test_completed_dict_then_statement_and_incomplete_json(enabled: bool) -> None:
    program = '{"x": 1}\nprint(42)'
    raw = SandboxStream.for_tool({**_RAW, "literal_blocks": enabled})
    raw.feed(program)
    assert raw.finish(program).code == program
    partial = '{"code":"print(42)"'
    wrapped = SandboxStream.for_tool({**_META, "literal_blocks": enabled})
    assert wrapped.feed(partial) == _CODE
    assert wrapped.finish(partial).code == ("" if enabled else _CODE)


def test_freeform_stream_starting_with_double_quoted_dict() -> None:
    program = '{"x": 1}\nprint(42)\n'
    wire = f"{program}# %% literal:code\n{_BODY}"
    stream = SandboxStream.for_tool(_RAW)
    preview = "".join(stream.feed(char) for char in wire)
    assert "secret" not in preview and "# %% literal:" not in preview
    display = stream.finish(wire)
    assert display.code == program and display.rows == (_SUMMARY,)


@pytest.mark.parametrize("chunk_size", [4096, 5 * 1024 * 1024])
def test_large_leading_map_is_pending_without_rendering_payload_deltas(chunk_size: int) -> None:
    stream = StreamSegmentAssembler(
        base_kind="markdown", tool_prefix="->", tool_metadata_resolver=lambda _: _META
    )
    event = {"tool_name": _NAME, "tool_use_id": "sb"}
    head = '{"literals":{"code":"'
    assert stream.handle_tool_event("delta", {**event, "chunk": head})
    assert stream.has_pending_content()
    body = "x" * (4 * 1024 * 1024)
    for offset in range(0, len(body), chunk_size):
        chunk = body[offset : offset + chunk_size]
        assert not stream.handle_tool_event("delta", {**event, "chunk": chunk})
    assert stream.handle_tool_event("delta", {**event, "chunk": '"},"code":"print(42)"}'})
    preview = stream.segments[0].code_preview
    assert preview and preview.code == _CODE
    assert stream.handle_tool_event("stop", event)
    assert not stream.has_pending_content()
    assert "4194304 bytes" in stream.segments[0].text


def test_single_fallback_event_with_large_escape_heavy_body() -> None:
    program = "# " + "x" * 4088 + "\n"
    body = "\n" * 200_000 + "hidden"
    wire = json.dumps({"input": f"{program}# %% literal:body\n{body}"})
    stream = SandboxStream.for_tool(_RAW)
    assert stream.feed(wire) == program
    assert stream.finish(wire).rows == ("literal body · 200001 lines · 200006 bytes",)


def test_interrupted_call_without_metadata_does_not_guess_legacy_mode() -> None:
    for text in _history({"input": _INPUT, "extra": 1}, None):
        assert "Sandbox arguments not displayable" in text
        assert "secret" not in text
