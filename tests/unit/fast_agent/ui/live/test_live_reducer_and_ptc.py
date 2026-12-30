"""Unit tests for ActivityReducer, PTC SandboxCellItem, clipboard, and LiveDisplay."""

from __future__ import annotations

import asyncio
import base64
import io
from types import SimpleNamespace

import pytest
from mcp.types import CallToolResult, TextContent

from fast_agent.llm.stream_types import StreamChunk
from fast_agent.ui.live.clipboard import (
    copy_text_pure,
    format_osc52_sequence,
    strip_copy_chrome,
)
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.hc_parser import ParsedHcCommand, parse_hc_shell_commands
from fast_agent.ui.live.model import (
    AssistantProseItem,
    LifecycleNoticeItem,
    PeerReportItem,
    ReasoningItem,
    SandboxCellItem,
    SessionActivityStore,
    ToolRowItem,
    UserPromptItem,
)
from fast_agent.ui.live.reducer import ActivityReducer, _extract_streaming_code
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.styles import sanitize_display_text


class _FakeTty:
    def __init__(self) -> None:
        self.writes: list[str] = []

    def isatty(self) -> bool:
        return True

    def write(self, value: str) -> int:
        self.writes.append(value)
        return len(value)

    def flush(self) -> None:
        return None


def test_clipboard_pure_and_osc52() -> None:
    raw = "def f():  \r\n    return 1\t\r\n\r\n"
    cleaned = strip_copy_chrome(raw)
    assert cleaned == "def f():\n    return 1"

    seq = format_osc52_sequence(cleaned)
    assert seq is not None
    expected_b64 = base64.b64encode(cleaned.encode("utf-8")).decode("ascii")
    assert seq == f"\x1b]52;c;{expected_b64}\x1b\\"

    assert format_osc52_sequence("") is None
    assert format_osc52_sequence("a" * 100, max_bytes=50) is None

    tty = _FakeTty()
    ok = copy_text_pure(raw, stream=tty, try_system_clipboard=False)
    assert ok is True
    assert tty.writes == [seq]


def test_streaming_json_code_delta_and_dedup() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("run ls")

    # Split mid-key and mid-escape (\ before " and \ before n)
    raw_json = '{"code": "x = await shell(command=\\"ls\\")\\nprint(x)"}'
    chunks = [raw_json[i : i + 3] for i in range(0, len(raw_json), 3)]
    for ch in chunks:
        cell = reducer.stream_sandbox_code_delta("call-1", ch, agent_name="dev")
        assert store.world.phase == "scripting"

    assert cell.code == 'x = await shell(command="ls")\nprint(x)'
    assert cell.state == "streaming_code"

    # Transition to executing deduplicates with the streamed cell
    started = reducer.start_sandbox_cell("call-1", cell.code, agent_name="dev")
    assert started is cell
    assert started.state == "executing"
    assert store.world.phase == "running"
    assert len([i for i in store.all_items() if isinstance(i, SandboxCellItem)]) == 1


def test_concurrent_child_batch_folding_and_monty_parsing() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("search repos")
    cell = reducer.start_sandbox_cell(
        "sbx-1",
        'await asyncio.gather(search(repo="a", q="live"), search(repo="b", q="live"))',
    )

    c1 = reducer.start_sandbox_child_call(
        "c1", "search", {"repo": "evalstate/fast-agent", "q": "live"}, server_name="hf"
    )
    c2 = reducer.start_sandbox_child_call(
        "c2", "search", {"repo": "evalstate/fa-docs", "q": "live"}, server_name="hf"
    )
    assert c1.batch_index == c2.batch_index == 0
    assert len(cell.batches) == 1
    batch = cell.batches[0]
    assert batch.is_parallel is True
    assert batch.shared_args == {"q": "live"}
    assert batch.varying_key == "repo"
    assert batch.varying_values == ["evalstate/fast-agent", "evalstate/fa-docs"]

    reducer.finish_sandbox_child_call("c1", duration_ms=120.0, result_text="3 hits")
    reducer.finish_sandbox_child_call("c2", duration_ms=140.0, result_text="1 hit")
    assert batch.completed_count == 2

    monty_out = (
        "Script completed in 0.27s (2 calls)\nOutput:\nline 1\nline 2\nResult:\n{'total': 4}"
    )
    finished = reducer.finish_sandbox_cell("sbx-1", result_text=monty_out)
    assert finished is cell
    assert cell.state == "completed"
    assert cell.duration_s == 0.27
    assert cell.stdout_text == "line 1\nline 2"
    assert cell.stdout_line_count == 2
    assert cell.return_preview == "{'total': 4}"


def test_sandbox_failure_auto_expand_and_retry_unified_diff() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store, tools_expand="failures")
    reducer.begin_turn("fix bug")

    cell1 = reducer.start_sandbox_cell("sbx-1", "data = {}\nprint(data['foo'])")
    fail_out = (
        "Script failed in 0.12s (1 call, 1 failed)\n"
        "Output before the error:\n"
        "starting\n"
        "Error:\n"
        "Traceback (most recent call last):\n"
        '  File "<python-input-1>", line 2, in <module>\n'
        "KeyError: 'foo'"
    )
    reducer.finish_sandbox_cell("sbx-1", result_text=fail_out, is_error=True)

    assert cell1.state == "failed"
    assert cell1.expanded is True
    assert cell1.auto_expanded_reason == "failure"
    assert cell1.stdout_text == "starting"
    assert cell1.error_headline == "KeyError: 'foo'"
    assert cell1.error_line_no == 2

    # Retry with fixed code computes unified diff against cell1
    cell2 = reducer.start_sandbox_cell("sbx-2", "data = {}\nprint(data.get('foo'))")
    assert cell2.retry_of_cell_number == cell1.cell_number
    assert cell2.previous_code == cell1.code
    assert any(ln.startswith("-print(data['foo'])") for ln in cell2.retry_diff_lines)
    assert any(ln.startswith("+print(data.get('foo'))") for ln in cell2.retry_diff_lines)
    assert not any(ln.startswith(("---", "+++")) for ln in cell2.retry_diff_lines)


def test_herdr_peer_report_and_coalesced_hc_notices() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    reducer.begin_turn('<hc from="ux-opus">\n# Design Ready\nAll specs finalized.\n</hc>')
    items = store.all_items()
    assert len(items) == 1
    assert isinstance(items[0], PeerReportItem)
    assert items[0].sender == "ux-opus"
    assert items[0].summary_line == "Design Ready"

    reducer.end_turn()

    # Two consecutive bare <hc>idle</hc> notices coalesce into a single LifecycleNoticeItem(count=2)
    reducer.begin_turn("<hc>idle</hc>")
    reducer.begin_turn("<hc>idle</hc>")
    notices = [i for i in store.all_items() if isinstance(i, LifecycleNoticeItem)]
    assert len(notices) == 1
    assert notices[0].kind == "hc_notice"
    assert notices[0].message == "idle"
    assert notices[0].count == 2


def test_cache_bust_detection_and_turn_receipt() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("turn 1")
    h1 = reducer.record_hop_metrics(
        agent_name="dev",
        model="claude-sonnet-4-5",
        input_tokens=10_000,
        cached_input_tokens=9_000,
        output_tokens=500,
        output_tok_per_s=65.0,
    )
    assert h1.cache_hit_pct == 90.0
    assert h1.cache_busted is False

    h2 = reducer.record_hop_metrics(
        agent_name="dev",
        model="claude-sonnet-4-5",
        input_tokens=10_000,
        cached_input_tokens=1_000,
        output_tokens=400,
        output_tok_per_s=70.0,
    )
    assert h2.cache_hit_pct == 10.0
    assert h2.cache_busted is True

    receipt = reducer.end_turn()
    assert receipt is not None
    assert receipt.cache_busted is True
    assert receipt.hop_count == 2
    assert store.world.phase == "idle"


def test_sandbox_commentary_is_finalized_once_before_the_tool() -> None:
    store = SessionActivityStore()
    display = LiveDisplay(store, ActivityReducer(store))
    display.show_user_message("check startup")
    text = "I’ll check startup."
    with display.streaming_assistant_message() as handle:
        handle.update_chunk(StreamChunk(text=text))
        handle.handle_tool_event("start", {"tool_name": "exec_sandbox", "tool_use_id": "sb"})
        handle.handle_tool_event("stop", {"tool_use_id": "sb"})
        handle.finalize(text)

    _, before, cell = store.all_items()
    assert isinstance(before, AssistantProseItem) and before.markdown_text == text
    assert isinstance(cell, SandboxCellItem)

    # An independent response may legitimately repeat the same words.
    display.show_tool_call("exec_sandbox", {"code": "1"}, tool_call_id="sb")
    display.show_tool_result(
        CallToolResult(content=[]), tool_name="exec_sandbox", tool_call_id="sb"
    )
    with display.streaming_assistant_message() as handle:
        handle.finalize(text)
    _, _, _, after = store.all_items()
    assert isinstance(after, AssistantProseItem) and after.markdown_text == text


def test_sandbox_final_text_completes_partial_commentary_in_place() -> None:
    store = SessionActivityStore()
    display = LiveDisplay(store, ActivityReducer(store))
    display.show_user_message("check startup")
    with display.streaming_assistant_message() as handle:
        handle.update("I’ll check")
        handle.handle_tool_event("start", {"tool_name": "exec_sandbox", "tool_use_id": "sb"})
        handle.finalize("I’ll check startup.")

    _, before, cell = store.all_items()
    assert isinstance(before, AssistantProseItem) and before.markdown_text == "I’ll check startup."
    assert isinstance(cell, SandboxCellItem)


def test_live_display_end_to_end_ptc_no_duplicate_tools() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    assert display.consumes_streamed_assistant_message is True

    display.show_user_message("check repo status", name="dev")

    # 1. Stream reasoning + exec_sandbox code via LiveStreamingHandle
    with display.streaming_assistant_message(name="dev", model="claude-sonnet-4-5") as handle:
        handle.update_chunk(StreamChunk(text="Let me inspect git status.", is_reasoning=True))
        handle.handle_tool_event(
            "start",
            {"tool_name": "exec_sandbox", "tool_use_id": "tu-1", "chunk": '{"code": "r = await '},
        )
        handle.handle_tool_event(
            "delta",
            {"tool_use_id": "tu-1", "chunk": 'shell(command=\\"git status\\")\\nprint(r)"}'},
        )
        handle.handle_tool_event("stop", {"tool_use_id": "tu-1"})

    # 2. Coordinator invokes show_tool_call for exec_sandbox + ptc_tool_display for inner calls
    display.show_tool_call(
        "exec_sandbox",
        {"code": 'r = await shell(command="git status")\nprint(r)'},
        name="dev",
        tool_call_id="tu-1",
    )
    transcript = display.ptc_tool_display("dev")
    route = SimpleNamespace(
        origin="mcp",
        name="git_status",
        destination=SimpleNamespace(server_name="git", tool_name="status"),
    )
    tool = SimpleNamespace(name="status")
    transcript.start(route, tool, {"porcelain": True}, "inner-1")
    # Even if show_tool_call with source_label="PTC" also fires for inner-1, it deduplicates!
    display.show_tool_call(
        "status",
        {"porcelain": True},
        tool_call_id="inner-1",
        source_label="PTC",
        server_name="git",
    )
    res_inner = CallToolResult(content=[TextContent(type="text", text="clean")])
    transcript.finish("inner-1", result=res_inner, timing_ms=42.0)

    transcript.start_shell("inner-2")
    transcript.finish_shell("inner-2", result=res_inner, timing_ms=15.0)
    transcript.close()

    # 3. Finish sandbox cell
    sbx_res = CallToolResult(
        content=[
            TextContent(type="text", text="Script completed in 0.15s (2 calls)\nOutput:\nclean")
        ]
    )
    display.show_tool_result(sbx_res, name="dev", tool_name="exec_sandbox", tool_call_id="tu-1")

    # 4. Stream final assistant prose with a code fence
    with display.streaming_assistant_message(name="dev") as handle:
        handle.update("All clean:\n\n```python\nprint(1)\n```")
        handle.finalize("All clean:\n\n```python\nprint(1)\n```")

    items = store.all_items()
    sandbox_cells = [i for i in items if isinstance(i, SandboxCellItem)]
    tool_rows = [i for i in items if isinstance(i, ToolRowItem)]
    reasonings = [i for i in items if isinstance(i, ReasoningItem)]
    proses = [i for i in items if isinstance(i, AssistantProseItem)]

    assert len(sandbox_cells) == 1
    assert len(sandbox_cells[0].calls) == 2
    assert len(tool_rows) == 0
    assert len(reasonings) == 1
    assert reasonings[0].streaming is False
    assert len(proses) == 1
    assert len(proses[0].code_fences) == 1
    assert proses[0].code_fences[0].code == "print(1)"


def test_clipboard_osc52_short_circuits_and_fallback_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    from fast_agent.ui.live import clipboard as clip_mod
    from fast_agent.ui.live.clipboard import copy_text_with_fallback_file

    called_sys = False

    def _boom(_text: str) -> bool:
        nonlocal called_sys
        called_sys = True
        return True

    monkeypatch.setattr(clip_mod, "_write_system_clipboard", _boom)
    tty = _FakeTty()
    ok = copy_text_pure("hello", stream=tty, try_system_clipboard=True)
    assert ok is True
    assert called_sys is False

    # Oversized payload (> 74,994 bytes) with unavailable system clipboard writes fallback file
    monkeypatch.setattr(clip_mod, "_write_system_clipboard", lambda _t: False)
    big_text = "x" * 80_000
    ok2, msg = copy_text_with_fallback_file(big_text, label="big script", stream=tty)
    assert ok2 is False
    assert msg.startswith("saved to /tmp/fast-agent-copy-")
    saved_path = Path(msg.removeprefix("saved to "))
    try:
        assert saved_path.exists()
        assert saved_path.read_text(encoding="utf-8") == big_text
    finally:
        saved_path.unlink(missing_ok=True)


def test_untrusted_escape_sanitization_at_reducer_boundaries() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    malicious_osc = "\x1b]52;c;SGVsbG8=\x07"
    malicious_csi = "\x1b[2J\x1b[31m"
    reducer.begin_turn(f'<hc from="peer{malicious_csi}">{malicious_osc}report\x1b[2J body</hc>')
    reducer.add_notice("info", f"notice {malicious_osc}clean")
    reducer.append_reasoning(f"think {malicious_csi}safe\n  indented")
    reducer.seal_reasoning()
    reducer.start_tool_call("shell", {"command": f"echo {malicious_csi}hi"}, tool_use_id="t1")
    reducer.finish_tool_call("t1", result_text=f"out {malicious_osc}{malicious_csi}ok")
    reducer.append_prose(f"answer {malicious_osc}{malicious_csi}final\n  line2")
    reducer.finalize_prose()

    for item in store.all_items():
        for attr in (
            "text",
            "body",
            "sender",
            "message",
            "result_text",
            "markdown_text",
            "plain_text",
        ):
            val = getattr(item, attr, None)
            if isinstance(val, str):
                assert "\x1b" not in val, (
                    f"Raw ESC leaked into {type(item).__name__}.{attr}: {val!r}"
                )
                assert "\r" not in val

    proses = [i for i in store.all_items() if isinstance(i, AssistantProseItem)]
    assert proses[0].markdown_text == "answer final\n  line2"


def test_single_begin_turn_owner_decorates_attachments() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)

    turn = reducer.begin_turn("check logs", agent_name="dev")
    # LlmAgent calling show_user_message while turn is open must NOT create a second TurnRecord
    display.show_user_message("check logs", name="dev", attachments=["app.log"])
    assert len(store.turns) == 1
    assert store.active_turn is turn
    first_item = store.turns[0].items[0]
    assert isinstance(first_item, UserPromptItem)
    assert first_item.attachments == ["app.log"]


def test_concurrent_ptc_parent_routing_and_freeform_and_reconciliation() -> None:
    from fast_agent.constants import FAST_AGENT_PTC_CALLS

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    reducer.begin_turn("parallel sandboxes")

    # Start cell A using freeform input field, and cell B using code field
    display.show_tool_call("exec_sandbox", {"input": "await shell(command='a')"}, tool_call_id="A")
    display.show_tool_call("exec_sandbox", {"code": "await shell(command='b')"}, tool_call_id="B")

    # Route A::ptc-1 and B::ptc-1 concurrently
    transcript = display.ptc_tool_display("dev")
    assert transcript is not None
    transcript.start_shell("A::ptc-1")
    transcript.start_shell("B::ptc-1")

    cells = {c.tool_use_id: c for c in store.all_items() if isinstance(c, SandboxCellItem)}
    assert cells["A"].code == "await shell(command='a')"
    assert cells["B"].code == "await shell(command='b')"
    assert [c.call_id for c in cells["A"].calls] == ["A::ptc-1"]
    assert [c.call_id for c in cells["B"].calls] == ["B::ptc-1"]

    # Reconcile FAST_AGENT_PTC_CALLS ledger on finish_sandbox_cell (backfills shell args!)
    res_a = CallToolResult(
        content=[TextContent(type="text", text="Script completed in 0.20s (1 call)")],
    )
    res_a.meta = {
        FAST_AGENT_PTC_CALLS: [
            {
                "id": "A::ptc-1",
                "tool": "shell",
                "arguments": {"command": "echo alpha"},
                "is_error": False,
                "status": "completed",
                "duration_ms": 125.0,
            }
        ]
    }
    display.show_tool_result(res_a, tool_name="exec_sandbox", tool_call_id="A")
    assert cells["A"].calls[0].args == {"command": "echo alpha"}
    assert "echo alpha" in cells["A"].calls[0].subject
    assert cells["A"].calls[0].state == "completed"


@pytest.mark.parametrize("name", ["web_search", "web_fetch"])
@pytest.mark.parametrize(
    "status,expected", [("cancelled", "cancelled"), ("incomplete", "failed"), ("failed", "failed")]
)
def test_hosted_web_call_keeps_terminal_outcome(name: str, status: str, expected: str) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    turn = reducer.begin_turn("browse")
    payload = {
        "tool_use_id": "web",
        "tool_name": name,
        "provider_hosted": True,
        "presentation_family": "web_search" if name == "web_search" else "tool",
    }
    with display.streaming_assistant_message(name="dev") as handle:
        handle.handle_tool_event("start", payload)
        handle.handle_tool_event("stop", {**payload, "status": status})
        handle.finalize("done")
    (row,) = [item for item in turn.items if isinstance(item, ToolRowItem)]
    assert row.tool_name == name and row.state == expected


def test_stream_rollback_removes_only_this_attempt_across_channels_and_tools() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    turn = reducer.begin_turn("test rollback")
    search = {"tool_use_id": "web", "presentation_family": "web_search"}
    sandbox = {"tool_use_id": "s1", "tool_name": "exec_sandbox"}

    with display.streaming_assistant_message(name="dev") as handle:
        handle.update_chunk(StreamChunk("kept"))
        handle.update_chunk(StreamChunk(event="commit"))
        committed = list(turn.items)

        handle.update_chunk(StreamChunk("discarded"))
        handle.update_chunk(StreamChunk("draft thought", is_reasoning=True))
        handle.handle_tool_event("start", search)
        handle.handle_tool_event("stop", search)
        handle.handle_tool_event("delta", {**sandbox, "chunk": "bad_code"})
        handle.update_chunk(StreamChunk("more thought", is_reasoning=True))
        discarded = turn.items[len(committed) :]
        assert any(isinstance(row, ReasoningItem) for row in discarded)
        assert any(isinstance(row, ToolRowItem) for row in discarded)
        assert any(isinstance(row, SandboxCellItem) for row in discarded)
        notice = reducer.add_notice("info", "unrelated")

        handle.update_chunk(StreamChunk(event="rollback"))
        assert turn.items == [*committed, notice]
        assert isinstance(committed[-1], AssistantProseItem)
        assert committed[-1].markdown_text == "kept"
        assert all(store.get_item(row.item_id) is None for row in discarded)
        assert not store.world.phase_detail

        handle.handle_tool_event("start", search)
        handle.handle_tool_event("delta", {**sandbox, "chunk": "fresh_code"})
        handle.update_chunk(StreamChunk(event="commit"))

    assert [row.code for row in turn.items if isinstance(row, SandboxCellItem)] == ["fresh_code"]
    assert len([row for row in turn.items if isinstance(row, ToolRowItem)]) == 1


def test_stream_rollback_marks_only_irreversible_scrollback() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    renderer = PrimaryStreamRenderer(io.StringIO(), cols=80, rows=16, no_color=True)
    reducer.begin_turn("test rollback")

    with LiveDisplay(store, reducer).streaming_assistant_message(name="dev") as handle:
        handle.update_chunk(StreamChunk("draft"))
        renderer.render(store)
        handle.update_chunk(StreamChunk(event="rollback"))
        lines, *_ = renderer._collect_commits_and_active(store)
        assert not lines

        handle.update_chunk(StreamChunk("first paragraph\n\nsecond paragraph"))
        renderer.render(store)
        handle.update_chunk(StreamChunk(event="rollback"))
        lines, *_ = renderer._collect_commits_and_active(store)
        assert "discarded" in "".join(lines)
        assert not renderer._committed_prose_prefixes
        lines, *_ = renderer._collect_commits_and_active(store)
        assert not lines


def test_stream_chunk_rollback_replace_and_end_turn_sealing() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    turn = reducer.begin_turn("test rollback and cancel")

    with display.streaming_assistant_message(name="dev") as handle:
        handle.update_chunk(StreamChunk(text="draft wrong", is_reasoning=False, event="delta"))
        handle.update_chunk(StreamChunk(text="", is_reasoning=False, event="rollback"))
        handle.update_chunk(StreamChunk(text="final good", is_reasoning=False, event="delta"))

        # Tool replace event replaces buffer rather than concatenating
        handle.handle_tool_event(
            "delta", {"tool_use_id": "s1", "tool_name": "exec_sandbox", "chunk": "bad_code = 1"}
        )
        handle.handle_tool_event(
            "replace", {"tool_use_id": "s1", "tool_name": "exec_sandbox", "chunk": "good_code = 2"}
        )

    proses = [i for i in store.all_items() if isinstance(i, AssistantProseItem)]
    assert proses[0].markdown_text == "final good"
    cells = [i for i in store.all_items() if isinstance(i, SandboxCellItem)]
    assert cells[0].code == "good_code = 2"

    # Start another executing cell and tool, then cancel turn: everything must seal!
    reducer.start_sandbox_cell("s2", "await shell(command='sleep 99')")
    reducer.start_sandbox_child_call("s2::ptc-1", "shell", {"command": "sleep 99"})
    reducer.start_tool_call("read_file", {"path": "a.py"}, tool_use_id="t9")
    reducer.record_hop_metrics(agent_name="dev", duration_s=1.5, input_tokens=100, output_tokens=20)

    receipt = reducer.end_turn(cancelled=True, exit_code=130)
    assert receipt is not None
    assert receipt.wall_time_s >= 1.5
    assert "scripting" in turn.phases_seen
    assert "running" in turn.phases_seen

    for item in turn.items:
        if isinstance(item, SandboxCellItem):
            assert item.state == "cancelled"
            for ch in item.calls:
                assert ch.state == "cancelled"
        elif isinstance(item, ToolRowItem):
            assert item.state == "cancelled"


def test_hc_parser_info_and_real_subcommands() -> None:
    assert parse_hc_shell_commands("hc get sep-prose") == [
        ParsedHcCommand(kind="info", subcmd="get", targets=("sep-prose",))
    ]
    assert parse_hc_shell_commands("hc get --json sep-prose") == [
        ParsedHcCommand(kind="info", subcmd="get", targets=("sep-prose",))
    ]
    assert parse_hc_shell_commands("hc get") == [
        ParsedHcCommand(kind="info", subcmd="get", targets=())
    ]
    assert parse_hc_shell_commands("hc events") == [ParsedHcCommand(kind="info", subcmd="events")]
    assert parse_hc_shell_commands("hc schema") == [ParsedHcCommand(kind="info", subcmd="schema")]
    assert parse_hc_shell_commands("hc --licenses") == [
        ParsedHcCommand(kind="info", subcmd="--licenses")
    ]
    assert parse_hc_shell_commands("hc inspect w1") == [
        ParsedHcCommand(kind="info", subcmd="inspect", targets=("w1",))
    ]
    assert parse_hc_shell_commands("hc peek w1") == [
        ParsedHcCommand(kind="info", subcmd="peek", targets=("w1",))
    ]
    assert parse_hc_shell_commands("hc interrupt sep-prose") == [
        ParsedHcCommand(kind="cleanup", subcmd="interrupt", targets=("sep-prose",))
    ]
    assert parse_hc_shell_commands("hc keys sep-prose ctrl+c") == [
        ParsedHcCommand(kind="send", subcmd="keys", targets=("sep-prose",))
    ]
    assert parse_hc_shell_commands("hc put sep-prose /tmp/brief.md") == [
        ParsedHcCommand(kind="send", subcmd="put", targets=("sep-prose",))
    ]
    assert parse_hc_shell_commands("hc wait --output DONE sep-prose") == [
        ParsedHcCommand(kind="wait", subcmd="wait", targets=("sep-prose",))
    ]
    assert parse_hc_shell_commands("hc get sep-prose && hc ls") == [
        ParsedHcCommand(kind="info", subcmd="get", targets=("sep-prose",)),
        ParsedHcCommand(kind="info", subcmd="ls"),
    ]
    assert parse_hc_shell_commands("hc exec 'pytest'") is None
    assert parse_hc_shell_commands("hc file write /tmp/x.txt") is None


def test_set_model_and_assistant_message_strip_display_suffixes() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)

    reducer.set_model("gemini-4-neon (5.42%)")
    assert store.world.model == "gemini-4-neon"

    reducer.set_model("gemini-4-neon ↔ (5.42%)")
    assert store.world.model == "gemini-4-neon"

    reducer.set_model("gemini-4-neon ↔ ↗ (100%+)")
    assert store.world.model == "gemini-4-neon"

    reducer.set_model("gemini-4-neon ↗")
    assert store.world.model == "gemini-4-neon"

    reducer.set_model("anthropic/claude-opus-4-6[1m]?reasoning=high (12%)")
    assert store.world.model == "anthropic/claude-opus-4-6[1m]?reasoning=high"

    reducer.set_model("copilot.gpt-5.2:codex ↔")
    assert store.world.model == "copilot.gpt-5.2:codex"

    reducer.begin_turn("test display model normalization")
    asyncio.run(
        display.show_assistant_message(
            "All set.",
            name="dev",
            model="gemini-4-neon (5.42%)",
        )
    )
    assert store.world.model == "gemini-4-neon"

    reducer.record_hop_metrics(
        agent_name="dev",
        model="gemini-4-neon ↔ (7.89%)",
        duration_s=0.4,
        input_tokens=100,
        output_tokens=20,
    )
    assert store.world.model == "gemini-4-neon"


def test_incremental_sandbox_code_decoding_matches_full_buffer_across_splits() -> None:
    payloads = [
        # Leading whitespace, preceding JSON key, all escapes, unicode & invalid unicode, trailing key
        '   \n\t {"other": 1, "code" : "hello\\n\\tworld\\r\\n\\"q\\"\\\\end\\u0041\\u2603\\uZZZZ\\b\\f\\/\\q", "after": "ignored"}',
        # Split CRLF / CR / LF and tabs across chunk boundaries
        '{"code": "a\\r\\nb\\rc\\nd\\nab\\tc\\td"}',
        # Split ANSI CSI and OSC sequences inside JSON unicode escapes
        '{"code": "pre\\u001b[31mred\\u001b[0mpost\\u001b]52;c;SGVsbG8=\\u0007ok"}',
        # Raw non-JSON fallback with leading whitespace
        '   raw_x = 1\r\n\tprint("hi")\n',
        # Whitespace-only input and JSON without code key
        "   \t  ",
        '{"not_code": "value"}',
        # Empty code string
        '{"code": ""}',
    ]

    for idx, payload in enumerate(payloads):
        for step in (1, 2, 3, 5, 11):
            store = SessionActivityStore()
            reducer = ActivityReducer(store)
            reducer.begin_turn("decode")
            acc = ""
            for pos in range(0, len(payload), step):
                chunk = payload[pos : pos + step]
                acc += chunk
                cell = reducer.stream_sandbox_code_delta("call-eq", chunk, agent_name="dev")
                expected = sanitize_display_text(
                    _extract_streaming_code(acc), preserve_newlines=True
                )
                assert cell.code == expected, (
                    f"payload[{idx}] step={step} pos={pos}: {cell.code!r} != {expected!r}"
                )


def test_sandbox_code_delta_replace_and_decoder_cleanup() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("replace test")

    # Start streaming JSON with a pending backslash at chunk end
    cell = reducer.stream_sandbox_code_delta("call-r", '{"code": "line1\\', agent_name="dev")
    assert cell.code == "line1"
    assert cell.item_id in reducer._sandbox_code_decoders

    # replace=True resets decoder state cleanly (no stale pending escape)
    cell = reducer.stream_sandbox_code_delta(
        "call-r", '{"code": "fresh\\n', agent_name="dev", replace=True
    )
    assert cell.code == "fresh\n"
    cell = reducer.stream_sandbox_code_delta("call-r", 'second"}', agent_name="dev")
    assert cell.code == "fresh\nsecond"

    # replace=True switching from JSON to raw code
    cell = reducer.stream_sandbox_code_delta("call-r", "raw = 42", agent_name="dev", replace=True)
    assert cell.code == "raw = 42"
    cell = reducer.stream_sandbox_code_delta("call-r", "\nprint(raw)", agent_name="dev")
    assert cell.code == "raw = 42\nprint(raw)"

    # replace=True with empty/incomplete header clears code
    cell = reducer.stream_sandbox_code_delta("call-r", "{", agent_name="dev", replace=True)
    assert cell.code == ""

    # Starting execution cleans up the streaming decoder
    reducer.start_sandbox_cell("call-r", "final = 1", agent_name="dev")
    assert cell.item_id not in reducer._sandbox_code_decoders

    # end_turn and clear_transcript clean up any lingering streaming decoders
    cell2 = reducer.stream_sandbox_code_delta("call-r2", '{"code": "abc', agent_name="dev")
    assert cell2.item_id in reducer._sandbox_code_decoders
    reducer.end_turn()
    assert cell2.item_id not in reducer._sandbox_code_decoders

    reducer.begin_turn("clear test")
    cell3 = reducer.stream_sandbox_code_delta("call-r3", '{"code": "xyz', agent_name="dev")
    assert cell3.item_id in reducer._sandbox_code_decoders
    reducer.clear_transcript()
    assert not reducer._sandbox_code_decoders


def test_assistant_prose_plain_text_mirrors_markdown_text() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("prose test")

    item = reducer.append_prose("Hello ")
    assert item is not None
    assert item.markdown_text == "Hello "
    assert item.plain_text == "Hello "

    reducer.append_prose("**world**")
    assert item.markdown_text == "Hello **world**"
    assert item.plain_text == "Hello **world**"

    reducer.replace_prose("Replaced")
    assert item.markdown_text == "Replaced"
    assert item.plain_text == "Replaced"

    reducer.finalize_prose("Final answer")
    assert item.markdown_text == "Final answer"
    assert item.plain_text == "Final answer"

    # Constructor compatibility when callers pass plain_text=...
    legacy = AssistantProseItem(item_id="p1", turn_id="t1", plain_text="fallback text")
    assert legacy.markdown_text == "fallback text"
    assert legacy.plain_text == "fallback text"


def test_images_from_nested_ptc_calls_are_shown_inline() -> None:
    from io import BytesIO

    from mcp.types import ImageContent
    from PIL import Image

    from fast_agent.ui.live.model import ImageBlockItem

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    display.show_tool_call(
        "exec_sandbox", {"code": "await generate_image(prompt='fox')"}, tool_call_id="tu-1"
    )
    buf = BytesIO()
    Image.new("RGB", (8, 8), (200, 40, 40)).save(buf, format="PNG")
    image = ImageContent(
        type="image", data=base64.b64encode(buf.getvalue()).decode("ascii"), mime_type="image/png"
    )
    # call_nested_tool reports built-in tools called from sandbox code like this.
    display.show_tool_call(
        "generate_image", {"prompt": "fox"}, tool_call_id="tu-1::ptc-1", source_label="PTC"
    )
    display.show_tool_result(
        CallToolResult(content=[image, TextContent(type="text", text="Saved fox.png")]),
        name="dev",
        tool_name="generate_image",
        tool_call_id="tu-1::ptc-1",
        timing_ms=10.0,
        source_label="PTC",
    )

    [item] = [i for i in store.all_items() if isinstance(i, ImageBlockItem)]
    assert item.data == buf.getvalue()
    assert item.metadata == ("Saved fox.png",)
