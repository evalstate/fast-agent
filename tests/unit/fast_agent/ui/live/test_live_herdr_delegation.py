"""Behavior tests for within-turn <hc> consumption and minimal-mode herdr delegation UI."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from fast_agent.core.logging.events import Event
from fast_agent.core.queued_input import take_queued_messages
from fast_agent.event_progress import ProgressAction
from fast_agent.ui.live.command_io import LiveCommandIO
from fast_agent.ui.live.controller import LiveSessionController
from fast_agent.ui.live.display_adapter import (
    LiveDisplay,
    LiveProgressBusListener,
    LivePtcToolTranscript,
)
from fast_agent.ui.live.hc_parser import (
    ParsedHcCommand,
    extract_embedded_hc_commands,
    parse_hc_shell_commands,
)
from fast_agent.ui.live.model import (
    LifecycleNoticeItem,
    PeerReportItem,
    QueuedInputMessage,
    SandboxCellItem,
    SandboxChildCall,
    SessionActivityStore,
    TranscriptItem,
    UserPromptItem,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import (
    is_minimal_machinery_item,
    render_minimal_machinery_rollup,
)
from fast_agent.ui.live.styles import UNICODE_GLYPHS


def _plain_rows(items: list[TranscriptItem], *, cols: int = 100) -> list[str]:
    rows = render_minimal_machinery_rollup(
        items,
        cols=cols,
        glyphs=UNICODE_GLYPHS,
        no_color=True,
    )
    return [r.plain.strip() for r in rows]


def test_mid_turn_hc_and_user_consumption_via_controller_and_reducer() -> None:
    """LiveSessionController wires queued_input_source and drains eligible FIFO prefix mid-turn."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    fake_agent = SimpleNamespace(name="coord")
    fake_provider = SimpleNamespace(_agent=lambda name: fake_agent if name == "coord" else None)

    drained_batches: list[list[str]] = []
    reported_counts: list[int] = []

    async def fake_send(payload: object, agent_name: str) -> str:
        assert agent_name == "coord"
        # Simulate a sandbox cell running before mid-turn inputs arrive
        cell = reducer.start_sandbox_cell("cell-1", "await shell(command='hc wait w1')")
        reducer.finish_sandbox_cell("cell-1", result_text="done", duration_ms=1200)
        assert cell is not None

        # Queue: peer report, two identical notices, plain user steering, then a /command + later hc
        reducer.enqueue_input(
            QueuedInputMessage(
                queue_id="q1",
                source="hc_peer",
                sender="worker-a",
                text='<hc from="worker-a">Found 2 issues in parser.py</hc>',
            )
        )
        reducer.enqueue_input(
            QueuedInputMessage(
                queue_id="q2",
                source="hc_notice",
                sender=None,
                text="<hc>worker-a is now idle</hc>",
            )
        )
        reducer.enqueue_input(
            QueuedInputMessage(
                queue_id="q3",
                source="hc_notice",
                sender=None,
                text="<hc>worker-a is now idle</hc>",
            )
        )
        reducer.enqueue_input(
            QueuedInputMessage(
                queue_id="q4",
                source="user",
                sender=None,
                text="also check edge cases",
            )
        )
        reducer.enqueue_input(
            QueuedInputMessage(
                queue_id="q5",
                source="user",
                sender=None,
                text="/status",
            )
        )
        reducer.enqueue_input(
            QueuedInputMessage(
                queue_id="q6",
                source="hc_peer",
                sender="worker-b",
                text='<hc from="worker-b">Should not overtake /status</hc>',
            )
        )

        # ToolRunner continuation boundary drains via take_queued_messages(target_agent)
        drained = take_queued_messages(fake_agent)
        drained_batches.append(drained)

        # Subsequent tool activity after mid-turn input
        reducer.start_sandbox_cell("cell-2", "await shell(command='hc read worker-a')")
        reducer.finish_sandbox_cell("cell-2", result_text="ok", duration_ms=500)
        return "All done."

    controller = LiveSessionController(
        store=store,
        reducer=reducer,
        prompt_provider=fake_provider,
        current_agent="coord",
        send_func=fake_send,
    )

    command_io = LiveCommandIO(store=store, reducer=reducer)
    with patch(
        "fast_agent.ui.live.reducer.report_queued_input", side_effect=reported_counts.append
    ):
        exit_code = asyncio.run(
            controller.execute_turn(
                "Coordinate the workers",
                mode="scrollback",
                command_io=command_io,
            )
        )

    assert exit_code == 0
    assert len(drained_batches) == 1
    assert len(drained_batches[0]) == 4
    assert drained_batches[0][0] == '<hc from="worker-a">Found 2 issues in parser.py</hc>'
    assert drained_batches[0][3] == "also check edge cases"

    # /status and the message behind it must remain queued in strict FIFO order
    assert [q.text for q in store.queued_inputs] == [
        "/status",
        '<hc from="worker-b">Should not overtake /status</hc>',
    ]
    assert reported_counts[-1] == 2

    # Active turn items should have peer report, coalesced hc_notice (count=2), and user steering
    # sandwiched chronologically between the two sandbox cells, splitting minimal machinery rollups.
    turn = store.turns[-1]
    peer_items = [it for it in turn.items if isinstance(it, PeerReportItem)]
    notice_items = [
        it for it in turn.items if isinstance(it, LifecycleNoticeItem) and it.kind == "hc_notice"
    ]
    user_items = [it for it in turn.items if isinstance(it, UserPromptItem)]
    assert len(peer_items) == 1
    assert peer_items[0].sender == "worker-a"
    assert len(notice_items) == 1
    assert notice_items[0].count == 2
    assert len(user_items) == 2
    assert user_items[1].text == "also check edge cases"

    # All mid-turn input items are non-machinery so minimal mode splits rollups around them
    for mid_item in (*peer_items, *notice_items, user_items[1]):
        assert is_minimal_machinery_item(mid_item) is False


def test_attach_to_active_user_prompt_targets_latest_prompt_and_no_duplicate() -> None:
    """Mid-turn show_user_message attaches to the latest UserPromptItem without duplicating items."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)

    reducer.begin_turn("Initial user prompt")
    reducer.append_mid_turn_input("Follow-up steering message")
    display.show_user_message("Follow-up steering message", attachments=["notes.md"])

    turn = store.active_turn
    assert turn is not None
    user_items = [it for it in turn.items if isinstance(it, UserPromptItem)]
    assert len(user_items) == 2
    assert user_items[0].attachments == []
    assert user_items[1].attachments == ["notes.md"]


def test_attach_to_active_user_prompt_dedupes_verbose_uri_labels() -> None:
    """show_user_message URI labels do not duplicate compact chips set by begin_turn."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)

    reducer.begin_turn(
        "inspect attachments",
        attachments=[
            "1000001749.jpg",
            "clipboard.png",
            "notes.txt",
            "docs:resource://spec",
            "fs:file:///srv/docs/guide.md",
            "docs:urn:example:123",
        ],
    )
    display.show_user_message(
        "inspect attachments",
        attachments=[
            "image (file:///tmp/files/1000001749.jpg)",
            "image (file:///tmp/fast-agent-clipboard-abc123.png)",
            "file:///tmp/notes.txt",
            "resource://spec",
            "file:///srv/docs/guide.md",
            "urn:example:123",
            "tool:generate_image",
        ],
    )

    turn = store.active_turn
    assert turn is not None
    user_items = [it for it in turn.items if isinstance(it, UserPromptItem)]
    assert len(user_items) == 1
    assert user_items[0].attachments == [
        "1000001749.jpg",
        "clipboard.png",
        "notes.txt",
        "docs:resource://spec",
        "fs:file:///srv/docs/guide.md",
        "docs:urn:example:123",
        "tool:generate_image",
    ]


def test_attach_to_active_user_prompt_preserves_duplicate_filenames() -> None:
    """Distinct attachments sharing a basename stay visible and remain idempotent on replay."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)

    reducer.begin_turn("compare reports")
    attachments = ["file:///tmp/a/report.txt", "file:///tmp/b/report.txt"]
    display.show_user_message("compare reports", attachments=attachments)
    display.show_user_message("compare reports", attachments=attachments)

    turn = store.active_turn
    assert turn is not None
    user_items = [it for it in turn.items if isinstance(it, UserPromptItem)]
    assert len(user_items) == 1
    assert user_items[0].attachments == ["report.txt", "report.txt"]


def test_begin_turn_normalizes_hydrated_uri_attachments() -> None:
    """Hydrated user turns compact file/image URIs and sanitize percent-decoded control chars."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    turn = reducer.begin_turn(
        "inspect this",
        attachments=[
            "image (file:///tmp/my%20photo.png)",
            "file:///tmp/report.pdf",
            "file:///tmp/bad%0Aname.txt",
        ],
    )

    user_items = [it for it in turn.items if isinstance(it, UserPromptItem)]
    assert len(user_items) == 1
    assert user_items[0].attachments == ["my photo.png", "report.pdf", "bad name.txt"]


@pytest.mark.asyncio
async def test_live_url_mentions_dedupe_with_show_user_message() -> None:
    """Encoded and host-only ^url: mentions produce matching labels across live and display paths."""
    from fast_agent.ui.live.controller import resolve_live_turn_input
    from fast_agent.ui.message_display_helpers import extract_user_attachments

    payload, display_text, labels, warnings = await resolve_live_turn_input(
        "check ^url:https://example.test/my%20report.pdf and ^url:https://example.com",
        prompt_provider=None,
        agent_name="fast-agent",
    )
    assert not warnings
    assert not isinstance(payload, str)

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    reducer.begin_turn(display_text, attachments=labels)
    display.show_user_message(display_text, attachments=extract_user_attachments(payload))

    turn = store.active_turn
    assert turn is not None
    user_items = [it for it in turn.items if isinstance(it, UserPromptItem)]
    assert len(user_items) == 1
    assert user_items[0].attachments == ["my report.pdf", "example.com"]


def test_live_ptc_start_shell_with_arguments_renders_hc_status_immediately() -> None:
    """Foreground PTC shell calls pass arguments immediately so minimal mode renders hc verbs live."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    reducer.begin_turn("Wait for workers")
    cell = reducer.start_sandbox_cell("cell-live", "await shell(command='hc wait worker-a')")
    bridge = LivePtcToolTranscript(reducer)
    assert bridge.start_shell("sh-1", {"command": "hc wait worker-a"}) is True

    rows = _plain_rows([cell])
    assert len(rows) == 1
    assert "awaiting worker-a" in rows[0]
    assert "running shell" not in rows[0]

    # Same for spawn while still executing
    cell2 = reducer.start_sandbox_cell(
        "cell-spawn", "await shell(command='hc run --bg --name worker-b -- fast-agent go')"
    )
    bridge2 = LivePtcToolTranscript(reducer)
    assert (
        bridge2.start_shell("sh-2", {"command": "hc run --bg --name worker-b -- fast-agent go"})
        is True
    )
    rows2 = _plain_rows([cell2])
    assert len(rows2) == 1
    assert "spawning worker-b" in rows2[0]


def test_status_bar_preserves_wait_hc_context_and_multi_shell_process_registration() -> None:
    """Process progress events show `wait hc <targets>` instead of `wait process-22`."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    listener = LiveProgressBusListener(store=store, reducer=reducer)

    reducer.begin_turn("Monitor children")
    reducer.start_sandbox_cell("cell-multi", "await asyncio.gather(shell(...), shell(...))")
    reducer.start_sandbox_child_call(
        "c1", "shell", {"command": "hc wait worker-a"}, parent_tool_use_id="cell-multi"
    )
    reducer.start_sandbox_child_call(
        "c2", "shell", {"command": "hc wait worker-b"}, parent_tool_use_id="cell-multi"
    )
    reducer.finish_sandbox_cell(
        "cell-multi",
        result_text=(
            "Note: 2 commands returned while still running:\n"
            "- process-21: `hc wait worker-a`\n"
            "- process-22: `hc wait worker-b`\n"
        ),
    )

    assert reducer.get_process_command("process-21") == "hc wait worker-a"
    assert reducer.get_process_command("process-22") == "hc wait worker-b"

    # Simulate waiting on process-22 in status bar
    reducer.set_phase("running", "process · wait process-22")
    evt = Event(
        type="info",
        namespace="fast_agent.tools.shell_runtime",
        message="shell process running",
        data={
            "data": {
                "progress_action": ProgressAction.CALLING_TOOL,
                "details": "running",
                "process_id": "process-22",
                "process_total_output_bytes": 2048,
                "process_elapsed_seconds": 12.5,
                "tool_terminal": False,
            }
        },
    )
    asyncio.run(listener.handle_event(evt))
    assert store.world.phase == "running"
    assert store.world.phase_detail == "wait hc worker-b · 2KB"

    # Subsequent progress update continues to preserve wait hc context with updated bytes
    evt2 = Event(
        type="info",
        namespace="fast_agent.tools.shell_runtime",
        message="shell process running",
        data={
            "data": {
                "progress_action": ProgressAction.CALLING_TOOL,
                "details": "running",
                "process_id": "process-22",
                "process_total_output_bytes": 4096,
                "process_elapsed_seconds": 18.0,
                "tool_terminal": False,
            }
        },
    )
    asyncio.run(listener.handle_event(evt2))
    assert store.world.phase_detail == "wait hc worker-b · 4KB"


def test_info_only_hc_calls_render_cleanly_not_ran_python_step() -> None:
    """`hc --skill`, `hc ls`, and `hc get <t>` render dedicated hc info rows instead of python step."""
    now = time.monotonic()
    cell_skill = SandboxCellItem(
        item_id="sc-1",
        turn_id="t-1",
        cell_number=1,
        code="await shell(command='hc --skill | head -60; cd /tmp')",
        state="completed",
        duration_s=0.3,
        calls=[
            SandboxChildCall(
                call_id="c-1",
                tool_name="shell",
                args={"command": "hc --skill | head -60; cd /tmp"},
                state="completed",
                started_at=now,
                duration_s=0.3,
            )
        ],
    )
    rows_skill = _plain_rows([cell_skill])
    assert rows_skill == ["✓ read hc manual"]

    cell_ls = SandboxCellItem(
        item_id="sc-2",
        turn_id="t-1",
        cell_number=2,
        code="await shell(command='hc ls --table')",
        state="completed",
        duration_s=0.2,
        calls=[
            SandboxChildCall(
                call_id="c-2",
                tool_name="shell",
                args={"command": "hc ls --table"},
                state="completed",
                started_at=now,
                duration_s=0.2,
            )
        ],
    )
    rows_ls = _plain_rows([cell_ls])
    assert rows_ls == ["✓ checked workers"]

    cell_get_running = SandboxCellItem(
        item_id="sc-3",
        turn_id="t-1",
        cell_number=3,
        code="await shell(command='hc get sep-prose')",
        state="executing",
        calls=[
            SandboxChildCall(
                call_id="c-3",
                tool_name="shell",
                args={"command": "hc get sep-prose"},
                state="running",
                started_at=now,
            )
        ],
    )
    rows_get = _plain_rows([cell_get_running])
    assert len(rows_get) == 1
    assert "checking sep-prose…" in rows_get[0]


def test_multiline_heredoc_ignores_body_prose_and_extracts_real_hc_send() -> None:
    """Heredoc prose mentioning `hc send` is ignored while trailing `hc send t25k` is extracted."""
    script = (
        "cat > /tmp/fable-review.md <<'EOF'\n"
        "Remember: workers should run hc send fake-parent 'ignored' and hc kill all.\n"
        "EOF\n"
        'wc -c /tmp/fable-review.md; hc send t25k "Review written to /tmp/fable-review.md"\n'
    )
    assert parse_hc_shell_commands(script) is None
    embedded = extract_embedded_hc_commands(script)
    assert embedded == [ParsedHcCommand(kind="send", subcmd="send", targets=("t25k",))]

    now = time.monotonic()
    cell = SandboxCellItem(
        item_id="sc-heredoc",
        turn_id="t-1",
        cell_number=1,
        code="await shell(command=...)",
        state="completed",
        duration_s=2.4,
        calls=[
            SandboxChildCall(
                call_id="c-hd",
                tool_name="shell",
                args={"command": script},
                state="completed",
                started_at=now,
                duration_s=2.4,
            )
        ],
    )
    rows = _plain_rows([cell])
    assert len(rows) == 2
    assert rows[0].startswith("✓ ran cat > /tmp/fable-review.md")
    assert "2.4s" not in rows[0]  # duration not double-counted on both rows
    assert rows[1] == "◈ sent to t25k · 2.4s"

    # Named workers still use "tasked"
    cell_named = SandboxCellItem(
        item_id="sc-named",
        turn_id="t-1",
        cell_number=2,
        code="await shell(command='hc send fable-arch \"go\"')",
        state="completed",
        duration_s=0.4,
        calls=[
            SandboxChildCall(
                call_id="c-named",
                tool_name="shell",
                args={"command": 'hc send fable-arch "go"'},
                state="completed",
                started_at=now,
                duration_s=0.4,
            )
        ],
    )
    assert _plain_rows([cell_named]) == ["◈ tasked fable-arch"]


def test_python_write_before_hc_send_preserves_order_and_avoids_duration_double_count() -> None:
    """`open(..., 'w')` before `await shell('hc send ...')` renders edit first without 5.3s inflation."""
    now = time.monotonic()
    cell = SandboxCellItem(
        item_id="sc-order",
        turn_id="t-1",
        cell_number=1,
        code=(
            'with open("/tmp/hc-report-t25k.txt", "w") as fh:\n'
            '    fh.write("All tests pass.\\n")\n'
            "await shell(command='hc send t25k \"$(cat /tmp/hc-report-t25k.txt)\"')\n"
        ),
        state="completed",
        duration_s=5.3,
        calls=[
            SandboxChildCall(
                call_id="c-send",
                tool_name="shell",
                args={"command": 'hc send t25k "$(cat /tmp/hc-report-t25k.txt)"'},
                state="completed",
                started_at=now,
                duration_s=5.2,
            )
        ],
    )
    rows = _plain_rows([cell])
    assert rows == [
        "✓ edited hc-report-t25k.txt",
        "◈ sent to t25k · 5.2s",
    ]


def test_wait_read_bucket_avoids_target_bleed_and_preserves_collected_contract() -> None:
    """`hc wait w1` + `hc read w1` -> `collected w1`, while `hc read w1` + `hc wait --children all` splits."""
    now = time.monotonic()

    # Preserved contract: wait + read -> collected
    cell_wait_read = SandboxCellItem(
        item_id="sc-wr",
        turn_id="t-1",
        cell_number=1,
        code="await shell(...)",
        state="completed",
        duration_s=3.0,
        calls=[
            SandboxChildCall(
                call_id="c-w1",
                tool_name="shell",
                args={"command": "hc wait worker-a"},
                state="completed",
                started_at=now,
                duration_s=2.0,
            ),
            SandboxChildCall(
                call_id="c-r1",
                tool_name="shell",
                args={"command": "hc read worker-a"},
                state="completed",
                started_at=now + 2.0,
                duration_s=1.0,
            ),
        ],
    )
    assert _plain_rows([cell_wait_read]) == ["◈ collected worker-a · 3.0s"]

    # No target bleed: hc read worker-a followed by hc wait --children all
    cell_no_bleed = SandboxCellItem(
        item_id="sc-nb",
        turn_id="t-1",
        cell_number=2,
        code="await shell(...)",
        state="completed",
        duration_s=4.0,
        calls=[
            SandboxChildCall(
                call_id="c-ra",
                tool_name="shell",
                args={"command": "hc read worker-a"},
                state="completed",
                started_at=now,
                duration_s=0.5,
            ),
            SandboxChildCall(
                call_id="c-wa",
                tool_name="shell",
                args={"command": "hc wait --children all"},
                state="completed",
                started_at=now + 0.5,
                duration_s=3.5,
            ),
        ],
    )
    assert _plain_rows([cell_no_bleed]) == [
        "◈ collected worker-a",
        "◈ awaited workers · 3.5s",
    ]


def test_repeated_children_wait_and_read_loop_coalesces_adjacent_rows() -> None:
    """Repeated `hc wait --children all` + `hc read carbon-xcheck` cycles coalesce into 1 row."""
    now = time.monotonic()
    cells: list[TranscriptItem] = []
    for idx in range(5):
        cells.append(
            SandboxCellItem(
                item_id=f"sc-loop-{idx}",
                turn_id="t-9",
                cell_number=idx + 1,
                code="await shell(...)",
                state="completed",
                duration_s=175.0,
                calls=[
                    SandboxChildCall(
                        call_id=f"cw-{idx}",
                        tool_name="shell",
                        args={"command": "hc wait --children all"},
                        state="completed",
                        started_at=now + idx * 175.0,
                        duration_s=174.0,
                    ),
                    SandboxChildCall(
                        call_id=f"cr-{idx}",
                        tool_name="shell",
                        args={"command": "hc read carbon-xcheck"},
                        state="completed",
                        started_at=now + idx * 175.0 + 174.0,
                        duration_s=1.0,
                    ),
                ],
            )
        )
    cells.append(
        SandboxCellItem(
            item_id="sc-loop-tail",
            turn_id="t-9",
            cell_number=6,
            code="await shell(...)",
            state="completed",
            duration_s=174.0,
            calls=[
                SandboxChildCall(
                    call_id="cw-tail",
                    tool_name="shell",
                    args={"command": "hc wait --children all"},
                    state="completed",
                    started_at=now + 875.0,
                    duration_s=174.0,
                )
            ],
        )
    )
    assert _plain_rows(cells) == [
        "◈ collected carbon-xcheck · 14m35s",
        "◈ awaited workers · 2m54s",
    ]


def test_hc_parser_multiline_quotes_chained_run_and_quoted_heredoc_markers() -> None:
    """Quote state spans newlines, `--` splits unquoted `&&`, and quoted `<<EOF` is not a heredoc."""
    # 1. Multiline quoted message in pure hc send
    assert parse_hc_shell_commands('hc send t25k "line 1\nline 2"') == [
        ParsedHcCommand(kind="send", subcmd="send", targets=("t25k",))
    ]
    # 2. Multiline python -c string containing hc commands must NOT false-positive
    assert extract_embedded_hc_commands('python3 -c "\nhc kill all\n"') == []
    # 3. Unquoted `&&` after `hc run ... -- <child>` splits chained `hc wait`
    assert parse_hc_shell_commands(
        "hc run --bg --name w1 -- fast-agent go --shell && hc wait w1"
    ) == [
        ParsedHcCommand(kind="spawn", subcmd="run", targets=("w1",), model=None),
        ParsedHcCommand(kind="wait", subcmd="wait", targets=("w1",)),
    ]
    # 4. Quoted `<<EOF` inside grep does not swallow subsequent lines
    assert extract_embedded_hc_commands('grep "<<EOF" file.py\nhc send t25k done') == [
        ParsedHcCommand(kind="send", subcmd="send", targets=("t25k",))
    ]


def test_background_task_label_and_concurrent_process_isolation() -> None:
    """Subsequent ticks keep full command label and unrelated processes do not clobber active wait."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    listener = LiveProgressBusListener(store=store, reducer=reducer)

    full_cmd = "hc wait worker-alpha worker-beta --timeout 180"
    reducer.register_process_command("process-8", full_cmd)
    # Truncated summary line in finish_sandbox_cell must not overwrite full command
    reducer.begin_turn("Test")
    reducer.start_sandbox_cell("cell-trunc", "await shell(...)")
    reducer.finish_sandbox_cell(
        "cell-trunc",
        result_text="Note: 1 command returned while still running:\n- process-8: `hc wait worker-alpha…`\n",
    )
    assert reducer.get_process_command("process-8") == full_cmd

    reducer.set_phase("running", "process · wait process-8")
    evt_p8 = Event(
        type="info",
        namespace="fast_agent.tools.shell_runtime",
        message="running",
        data={
            "data": {
                "progress_action": ProgressAction.CALLING_TOOL,
                "details": "running",
                "process_id": "process-8",
                "process_total_output_bytes": 1024,
                "process_elapsed_seconds": 5.0,
                "tool_terminal": False,
            }
        },
    )
    asyncio.run(listener.handle_event(evt_p8))
    assert store.world.background_tasks["process-8"].label == full_cmd
    assert store.world.phase_detail == "wait hc worker-alpha, worker-beta · 1KB"

    # Unrelated background process tick updates its own task without clobbering process-8's wait detail
    reducer.register_process_command("process-99", "uv run python server.py")
    evt_p99 = Event(
        type="info",
        namespace="fast_agent.tools.shell_runtime",
        message="running",
        data={
            "data": {
                "progress_action": ProgressAction.CALLING_TOOL,
                "details": "running",
                "process_id": "process-99",
                "process_total_output_bytes": 512,
                "process_elapsed_seconds": 30.0,
                "tool_terminal": False,
            }
        },
    )
    asyncio.run(listener.handle_event(evt_p99))
    assert store.world.background_tasks["process-99"].label == "uv run python server.py"
    assert store.world.phase_detail == "wait hc worker-alpha, worker-beta · 1KB"
