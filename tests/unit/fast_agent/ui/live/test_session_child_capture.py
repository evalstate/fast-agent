"""Live projection → saved session → fresh transcript, without re-running tools."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent, Tool

from fast_agent.agents.tool_result_channels import build_tool_result_message
from fast_agent.config import ProgrammaticToolCallingSettings
from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.mcp.prompt_serialization import from_json, to_json, to_json_bytes
from fast_agent.mcp.tool_result_metadata import update_tool_result_display_metadata
from fast_agent.ptc.runtime import ProgrammaticToolRuntime
from fast_agent.ptc.transcript import SandboxResult, session_transcript_metadata
from fast_agent.types import PromptMessageExtended
from fast_agent.ui.live.display_adapter import LiveDisplay, LivePtcToolTranscript
from fast_agent.ui.live.model import SandboxCellItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer

if TYPE_CHECKING:
    from fast_agent.ptc.search import ToolSearchResult


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_live_session_retains_only_visible_text_and_typed_search(fails: bool) -> None:
    pytest.importorskip("pydantic_monty")
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    transcript = LivePtcToolTranscript(reducer)
    code = (
        'found = await search_tools(query="issue")\n'
        "first = await docs__issue()\n"
        "second = await docs__issue()\n"
        'print("checked")\n'
    ) + ('raise ValueError("oops")' if fails else '"ok"')
    cell = reducer.start_sandbox_cell("sb", code)
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.search_forced = True
    runtime.model_tools(
        [
            Tool(
                name="docs__issue",
                description="Read issue",
                input_schema={"type": "object", "properties": {}},
            )
        ]
    )
    hidden = iter([True, False])

    async def dispatch(name: str, args: dict[str, Any], cid: str) -> CallToolResult:
        transcript.start(SimpleNamespace(name=name), None, args, cid)
        hide = next(hidden)
        value = "hidden-only" if hide else "\x1b[32mprivate-visible\x1b[0m\n第二行"
        result = CallToolResult(content=[TextContent(type="text", text=value)])
        update_tool_result_display_metadata(result, {"hide_output": hide})
        transcript.finish(cid, result=result)
        return result

    def search(cid: str, args: dict[str, Any], result: ToolSearchResult) -> None:
        display.show_tool_search(args, result, tool_call_id=cid)

    try:
        result = await runtime.execute(
            {"code": code}, dispatch, parent_call_id="sb", on_search=search
        )
    finally:
        await runtime.close()
    assert result.is_error == fails
    original = result.model_dump_json()
    display.show_tool_result(result, tool_name="exec_sandbox", tool_call_id="sb")
    assert result.model_dump_json() == original
    assert "private-visible" not in repr(result)
    request = CallToolRequest(
        params=CallToolRequestParams(name="exec_sandbox", arguments={"code": code})
    )
    messages = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="check")]),
        PromptMessageExtended(role="assistant", tool_calls={"sb": request}),
        build_tool_result_message({"sb": result}),
    ]
    raw = to_json_bytes(messages, metadata=session_transcript_metadata(messages)).decode()
    assert "hidden-only" not in raw and "private-visible" in raw
    loaded = from_json(raw)
    assert "private-visible" not in to_json(loaded)
    assert "fast-agent-sandbox-sections" not in to_json(loaded)
    restored = SessionActivityStore()
    replay = ActivityReducer(restored)
    replay.hydrate_from_history(loaded)
    [resumed] = [it for it in restored.all_items() if isinstance(it, SandboxCellItem)]
    match, first, second = resumed.calls
    assert match.search is not None and match.search == cell.calls[0].search
    assert restored.discovered_tools == {"docs__issue"}
    assert first.result_artifact is None
    assert second.result_artifact and second.result_artifact.content == "private-visible\n第二行"
    assert (resumed.stdout_text, resumed.return_text) == (cell.stdout_text, cell.return_text)
    replay.clear_transcript()
    assert not restored.discovered_tools


def _message(*bodies: str) -> PromptMessageExtended:
    rows = [{"id": str(i), "tool": "lookup"} for i in range(len(bodies))]
    result = SandboxResult(content=[], meta={FAST_AGENT_PTC_CALLS: rows})
    result.remember((str(i), body, None) for i, body in enumerate(bodies))
    return build_tool_result_message({"sb": result})


def test_skip_whole_oversized_entries_and_keep_newest_messages_with_reused_ids() -> None:
    messages = [_message(f"entry{i}:" + "a" * 262_137) for i in range(9)]
    messages.append(_message("oversized" + "b" * 262_144, "sibling"))
    raw = to_json_bytes(messages, metadata=session_transcript_metadata(messages)).decode()
    assert "oversized" not in raw and "sibling" in raw and "entry0:" not in raw
    assert "entry8:" in raw
    loaded = from_json(raw)
    for index, message in enumerate(loaded):
        assert message.tool_results
        result = message.tool_results["sb"]
        if index < 2:
            assert not isinstance(result, SandboxResult)
        else:
            assert isinstance(result, SandboxResult)
            if index == 9:
                assert result.transcript["1"].text == "sibling"
            else:
                assert result.transcript["0"].text == f"entry{index}:" + "a" * 262_137


def test_corrupt_entry_does_not_discard_its_siblings_or_restore_hidden_parent() -> None:
    messages = [_message("one", "two"), _message("not saved")]
    assert messages[1].tool_results
    update_tool_result_display_metadata(messages[1].tool_results["sb"], {"hide_output": True})
    raw = to_json_bytes(messages, metadata=session_transcript_metadata(messages)).decode()
    assert "not saved" not in raw
    loaded = from_json(raw.replace('"one"', "[42]"))
    assert loaded[0].tool_results
    result = loaded[0].tool_results["sb"]
    assert isinstance(result, SandboxResult)
    assert [child.text for child in result.transcript.values()] == ["two"]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["", "'real return'", 'raise ValueError("bad")'])
async def test_printed_section_names_stay_stdout_after_resume(outcome: str) -> None:
    pytest.importorskip("pydantic_monty")
    printed = "start\nError:\nOutput:\nResult:\nNote: a test\nend"
    code = f"print({printed!r})\n{outcome}"
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.model_tools([])

    async def unexpected(*args: Any) -> CallToolResult:
        raise AssertionError(args)

    try:
        result = await runtime.execute({"code": code}, unexpected, parent_call_id="sb")
    finally:
        await runtime.close()
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    cell = reducer.start_sandbox_cell("sb", code)
    LiveDisplay(store, reducer).show_tool_result(
        result, tool_name="exec_sandbox", tool_call_id="sb"
    )
    request = CallToolRequest(
        params=CallToolRequestParams(name="exec_sandbox", arguments={"code": code})
    )
    messages = [
        PromptMessageExtended(role="assistant", tool_calls={"sb": request}),
        build_tool_result_message({"sb": result}),
    ]
    loaded = from_json(
        to_json_bytes(messages, metadata=session_transcript_metadata(messages)).decode()
    )
    restored = SessionActivityStore()
    ActivityReducer(restored).hydrate_from_history(loaded)
    [resumed] = [it for it in restored.all_items() if isinstance(it, SandboxCellItem)]
    for item in (cell, resumed):
        assert item.stdout_text == printed
        assert item.return_text == ("real return" if outcome.startswith("'") else "")
        assert bool(item.error_traceback) == outcome.startswith("raise")


def test_empty_child_does_not_abort_snapshot_of_its_siblings() -> None:
    msg = _message("", "   ", "kept")
    assert msg.tool_results
    result = msg.tool_results["sb"]
    assert isinstance(result, SandboxResult)
    assert list(result.transcript) == ["2"]
