"""Comprehensive tests for PrimaryStreamRenderer and StreamSession (`--live-mode stream`)."""

from __future__ import annotations

import asyncio
import io
import os
import pty
import termios
import time
from typing import Any

import pytest

from fast_agent.ui.live.model import (
    AssistantProseItem,
    ElicitationFieldSpec,
    ElicitationSheetRequest,
    MCPServerHealth,
    SandboxCellItem,
    SandboxChildCall,
    SessionActivityStore,
    TurnReceiptItem,
    TurnRecord,
    UserPromptItem,
)
from fast_agent.ui.live.stream_renderer import (
    AUTOWRAP_OFF,
    AUTOWRAP_ON,
    BSU,
    ESU,
    PrimaryStreamRenderer,
    measure_physical_rows,
    strip_ansi,
)
from fast_agent.ui.live.stream_session import (
    BRACKETED_PASTE_OFF,
    BRACKETED_PASTE_ON,
    CURSOR_SHOW,
    TERMINAL_CLEANUP_SEQ,
    StreamSession,
    TerminalInputParser,
)

FORBIDDEN_SEQUENCES: tuple[str, ...] = (
    "\x1b[?1049h",
    "\x1b[2J",
    "\x1b[?1000h",
    "\x1b[?1002h",
    "\x1b[?1003h",
    "\x1b[?1006h",
    "38;2;",
    "48;2;",
)


class VirtualVT:
    """Minimal primary-screen VT emulator for verifying differential cursor-up & scrollback."""

    def __init__(self, cols: int = 100, rows: int = 30) -> None:
        self.cols = cols
        self.rows = rows
        self.lines: list[str] = [""]
        self.row = 0
        self.col = 0
        self.cursor_visible = True
        self.autowrap = True
        self.sync_depth = 0
        self.raw_chunks: list[str] = []

    def resize(self, cols: int, rows: int) -> None:
        self.cols = cols
        self.rows = rows

    def feed(self, data: str) -> None:
        self.raw_chunks.append(data)
        i = 0
        n = len(data)
        while i < n:
            ch = data[i]
            if ch == "\x1b":
                if i + 1 < n and data[i + 1] == "[":
                    j = i + 2
                    while j < n and not (0x40 <= ord(data[j]) <= 0x7E):
                        j += 1
                    seq = data[i : j + 1]
                    self._handle_csi(seq)
                    i = j + 1
                    continue
                if i + 1 < n and data[i + 1] in ("]", "_"):
                    # OSC / APC terminated by BEL or ST
                    bel = data.find("\x07", i + 2)
                    st = data.find("\x1b\\", i + 2)
                    if bel != -1 and (st == -1 or bel < st):
                        i = bel + 1
                        continue
                    if st != -1:
                        i = st + 2
                        continue
                    break
                i += 1
                continue

            if ch == "\r":
                self.col = 0
                i += 1
                continue
            if ch == "\n":
                self.row += 1
                self.col = 0
                while len(self.lines) <= self.row:
                    self.lines.append("")
                i += 1
                continue

            # Printable character
            if self.col >= self.cols:
                if self.autowrap:
                    self.row += 1
                    self.col = 0
                    while len(self.lines) <= self.row:
                        self.lines.append("")
                else:
                    # Clip at right margin when ?7l is active
                    i += 1
                    continue

            cur = self.lines[self.row]
            if self.col > len(cur):
                cur += " " * (self.col - len(cur))
            if self.col < len(cur):
                self.lines[self.row] = cur[: self.col] + ch + cur[self.col + 1 :]
            else:
                self.lines[self.row] = cur + ch
            self.col += 1
            i += 1

    def _handle_csi(self, seq: str) -> None:
        if seq == BSU:
            self.sync_depth += 1
            return
        if seq == ESU:
            self.sync_depth = max(0, self.sync_depth - 1)
            return
        if seq == AUTOWRAP_OFF:
            self.autowrap = False
            return
        if seq == AUTOWRAP_ON:
            self.autowrap = True
            return
        if seq == "\x1b[?25l":
            self.cursor_visible = False
            return
        if seq == "\x1b[?25h":
            self.cursor_visible = True
            return
        if seq.endswith("A"):
            param = seq[2:-1]
            count = int(param) if param else 1
            self.row = max(0, self.row - count)
            return
        if seq.endswith("C"):
            param = seq[2:-1]
            count = int(param) if param else 1
            self.col = min(self.cols - 1, self.col + count)
            return
        if seq in ("\x1b[J", "\x1b[0J"):
            cur = self.lines[self.row]
            self.lines[self.row] = cur[: self.col]
            del self.lines[self.row + 1 :]
            return
        if seq in ("\x1b[K", "\x1b[0K"):
            cur = self.lines[self.row]
            self.lines[self.row] = cur[: self.col]
            return
        # SGR (m) and other benign sequences do not alter cursor geometry.

    def non_empty_lines(self) -> list[str]:
        return [ln for ln in self.lines if ln.strip()]


class RecordingStream(io.StringIO):
    """StringIO that records every write chunk individually for per-frame assertions."""

    def __init__(self, vt: VirtualVT | None = None) -> None:
        super().__init__()
        self.frames: list[str] = []
        self._vt = vt

    def write(self, s: str) -> int:
        if s:
            self.frames.append(s)
            if self._vt is not None:
                self._vt.feed(s)
        return super().write(s)

    def isatty(self) -> bool:
        return True


def _assert_hygiene(raw_output: str, frames: list[str]) -> None:
    for forbidden in FORBIDDEN_SEQUENCES:
        assert forbidden not in raw_output, f"Forbidden escape sequence {forbidden!r} emitted!"

    # Every synchronized frame must have balanced ?2026h/?2026l and ?7l/?7h.
    for idx, frame in enumerate(frames):
        if BSU in frame:
            assert frame.count(BSU) == frame.count(ESU), f"Unbalanced ?2026 in frame {idx}"
        elif ESU in frame:
            assert frame == TERMINAL_CLEANUP_SEQ, f"Unexpected standalone ?2026l in frame {idx}"
        if AUTOWRAP_OFF in frame:
            assert frame.count(AUTOWRAP_OFF) == frame.count(AUTOWRAP_ON), (
                f"Unbalanced ?7l/?7h in frame {idx}"
            )


# ---------------------------------------------------------------------------
# 1. Byte-level hygiene & ANSI-16 enforcement
# ---------------------------------------------------------------------------


def test_byte_level_hygiene_zero_forbidden_sequences() -> None:
    vt = VirtualVT(cols=90, rows=24)
    stream = RecordingStream(vt)
    store = SessionActivityStore()
    store.world.phase = "scripting"
    store.world.phase_detail = "sandbox 1"
    store.world.context_used_pct = 42.0

    turn = TurnRecord(turn_id="t1", turn_number=1)
    store.turns.append(turn)
    store.register_item(turn, UserPromptItem(item_id="u1", turn_id="t1", text="Run tests"))

    cell = SandboxCellItem(
        item_id="s1",
        turn_id="t1",
        cell_number=1,
        state="streaming_code",
        code="async def main():\n    r = await shell(command='pytest -q')\n    print(r)\n",
    )
    store.register_item(turn, cell)
    renderer = PrimaryStreamRenderer(stream, cols=90, rows=24, no_color=False, disclosure="calm")
    renderer.render(store)

    cell.state = "executing"
    cell.calls.append(
        SandboxChildCall(call_id="c1", tool_name="shell", subject="pytest -q", state="running")
    )
    renderer.render(store)

    cell.calls[0].state = "completed"
    cell.calls[0].duration_s = 0.42
    cell.state = "completed"
    cell.duration_s = 0.55
    cell.stdout_text = "12 passed in 0.40s\n"
    prose = AssistantProseItem(
        item_id="p1",
        turn_id="t1",
        markdown_text="All 12 tests passed cleanly.\n",
        streaming=False,
        finalized=True,
    )
    store.register_item(turn, prose)
    store.register_item(
        turn,
        TurnReceiptItem(
            item_id="r1",
            turn_id="t1",
            wall_time_s=1.2,
            input_tokens=1500,
            output_tokens=220,
            cache_hit_pct=80.0,
        ),
    )
    turn.ended_at = time.monotonic()
    store.world.phase = "idle"
    renderer.render(store)

    raw = stream.getvalue()
    _assert_hygiene(raw, stream.frames)
    assert vt.sync_depth == 0
    assert vt.autowrap is True

    # Verify borderless copy-clean output (no │ side rails).
    rendered_doc = "\n".join(vt.lines)
    assert "│" not in rendered_doc
    assert "async def main():" in rendered_doc
    assert "All 12 tests passed cleanly." in rendered_doc


# ---------------------------------------------------------------------------
# 2. Differential streaming updates (25 chunks PTC + child calls + prose)
# ---------------------------------------------------------------------------


def test_differential_streaming_25_chunks_no_duplicates_or_orphans() -> None:
    vt = VirtualVT(cols=100, rows=16)
    stream = RecordingStream(vt)
    store = SessionActivityStore()
    turn = TurnRecord(turn_id="t1", turn_number=1)
    store.turns.append(turn)
    store.world.phase = "scripting"

    cell = SandboxCellItem(item_id="s1", turn_id="t1", cell_number=1, state="streaming_code")
    store.register_item(turn, cell)
    renderer = PrimaryStreamRenderer(
        stream, cols=100, rows=16, no_color=False, disclosure="detail"
    )

    # Stream 25 chunks of Python code (exceeding rows - 4 so partial scrollback commits trigger!)
    code_lines = [f"step_{i:02d} = await shell(command='echo {i}')" for i in range(1, 26)]
    for idx, line in enumerate(code_lines, start=1):
        cell.code += line + "\n"
        if idx in (8, 16, 22):
            cell.calls.append(
                SandboxChildCall(
                    call_id=f"c{idx}",
                    tool_name="shell",
                    subject=f"echo {idx}",
                    state="running",
                )
            )
        renderer.render(store)

    # Complete child calls & seal sandbox cell
    for call in cell.calls:
        call.state = "completed"
        call.duration_s = 0.1
    cell.state = "completed"
    cell.duration_s = 1.4
    renderer.render(store)

    # Stream assistant prose in chunks then finalize
    store.world.phase = "responding"
    prose = AssistantProseItem(item_id="p1", turn_id="t1", markdown_text="", streaming=True)
    store.register_item(turn, prose)
    prose_chunks = [
        "Summary of execution:\n",
        "- Ran 25 sandbox steps\n",
        "- All 3 child calls succeeded\n",
        "Done!",
    ]
    for ch in prose_chunks:
        prose.markdown_text += ch
        renderer.render(store)

    prose.streaming = False
    prose.finalized = True
    turn.ended_at = time.monotonic()
    store.world.phase = "idle"
    renderer.render(store)

    _assert_hygiene(stream.getvalue(), stream.frames)
    assert vt.sync_depth == 0
    assert renderer.tail_line_count == 0

    # Every single Python code line must appear EXACTLY ONCE in the final VT document!
    doc_lines = vt.lines
    for expected in code_lines:
        matches = [ln for ln in doc_lines if expected in ln]
        assert len(matches) == 1, f"Expected {expected!r} exactly once, found {len(matches)}"

    # Every prose line must appear EXACTLY ONCE!
    for expected_prose in (
        "Summary of execution:",
        "• Ran 25 sandbox steps",
        "• All 3 child calls succeeded",
        "Done!",
    ):
        matches = [ln for ln in doc_lines if expected_prose in ln]
        assert len(matches) == 1, f"Expected {expected_prose!r} exactly once, found {len(matches)}"


# ---------------------------------------------------------------------------
# 3. Mid-stream width resize (120x30 -> 68x24 -> 100x30)
# ---------------------------------------------------------------------------


def test_mid_stream_resize_reflows_tail_cleanly() -> None:
    vt = VirtualVT(cols=120, rows=30)
    stream = RecordingStream(vt)
    store = SessionActivityStore()
    turn = TurnRecord(turn_id="t1", turn_number=1)
    store.turns.append(turn)
    store.world.phase = "responding"
    store.world.phase_detail = "streaming response"

    prose = AssistantProseItem(
        item_id="p1",
        turn_id="t1",
        markdown_text=(
            "First paragraph with enough words to wrap cleanly when the terminal narrows.\n"
            "Second line of active streaming prose.\n"
        ),
        streaming=True,
    )
    store.register_item(turn, prose)

    renderer = PrimaryStreamRenderer(stream, cols=120, rows=30, no_color=False)
    renderer.render(store)
    assert renderer.cols == 120
    assert renderer.tail_line_count <= max(3, 30 - 2)

    # Resize down to 68x24 mid-stream
    vt.resize(68, 24)
    renderer.on_resize(68, 24, store=store)
    assert renderer.cols == 68
    assert renderer.rows == 24
    assert renderer.tail_line_count <= max(3, 24 - 2)

    # Stream more content at narrow width
    prose.markdown_text += "Third line streamed at 68 cols.\n"
    renderer.render(store)

    # Resize back to 100x30
    vt.resize(100, 30)
    renderer.on_resize(100, 30, store=store)
    assert renderer.cols == 100
    assert renderer.rows == 30

    # Seal cleanly
    prose.streaming = False
    prose.finalized = True
    turn.ended_at = time.monotonic()
    store.world.phase = "idle"
    renderer.render(store)

    _assert_hygiene(stream.getvalue(), stream.frames)
    assert vt.sync_depth == 0
    assert renderer.tail_line_count == 0
    doc = "\n".join(vt.lines)
    assert "Third line streamed at 68 cols." in doc


def test_measure_physical_rows_strips_ansi_and_osc8() -> None:
    styled = "\x1b[34mhello\x1b[0m \x1b]8;;https://example.com\x1b\\world\x1b]8;;\x1b\\"
    assert strip_ansi(styled) == "hello world"
    assert measure_physical_rows(styled, cols=11, autowrap=True) == 1
    assert measure_physical_rows(styled, cols=10, autowrap=True) == 2
    assert measure_physical_rows(styled, cols=5, autowrap=False) == 1


# ---------------------------------------------------------------------------
# 4. Mid-turn `hc send` simulation (bracketed paste + 200ms + trailing \r)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mid_turn_hc_send_queues_and_drains_without_spurious_submit() -> None:
    vt = VirtualVT(cols=100, rows=24)
    stream = RecordingStream(vt)
    store = SessionActivityStore()
    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()

    submitted_prompts: list[str] = []
    turn1_started = asyncio.Event()
    allow_turn1_finish = asyncio.Event()
    turn2_done = asyncio.Event()
    prompt_marks: list[str] = []

    async def submit_turn(prompt: str) -> int:
        submitted_prompts.append(prompt)
        if len(submitted_prompts) == 1:
            turn1_started.set()
            await allow_turn1_finish.wait()
        else:
            turn2_done.set()
        return 0

    session = StreamSession(
        store,
        submit_turn=submit_turn,
        output_stream=stream,
        input_queue=input_q,
        prompt_mark_fn=prompt_marks.append,
        cols=100,
        rows=24,
        no_color=False,
    )

    run_task = asyncio.create_task(session.run())
    try:
        # Start turn 1 via normal typed input + Enter
        await input_q.put(b"initial task\r")
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        # Simulate herdr-core `hc send`: bracketed paste followed 200ms later by \r
        hc_payload = b'\x1b[200~<hc from="peer">status ok</hc>\x1b[201~'
        await input_q.put(hc_payload)
        await asyncio.sleep(0.05)

        assert len(store.queued_inputs) == 1
        assert store.queued_inputs[0].source == "hc_peer"
        assert store.queued_inputs[0].sender == "peer"
        assert store.queued_inputs[0].text == '<hc from="peer">status ok</hc>'
        assert "┋ peer: status ok" in strip_ansi(stream.getvalue())

        # Wait 200ms (herdr PASTE_GAP) and send trailing \r
        await asyncio.sleep(0.2)
        await input_q.put(b"\r")
        await asyncio.sleep(0.05)

        # Trailing \r must NOT create a second queued entry or empty submit!
        assert len(store.queued_inputs) == 1
        assert len(submitted_prompts) == 1

        # Let turn 1 complete -> queued hc message must drain automatically as turn 2!
        allow_turn1_finish.set()
        await asyncio.wait_for(turn2_done.wait(), timeout=2.0)
        await asyncio.sleep(0.05)

        assert submitted_prompts == ["initial task", '<hc from="peer">status ok</hc>']
        assert len(store.queued_inputs) == 0

        # Exit cleanly via EOF
        await input_q.put(None)
        await asyncio.wait_for(run_task, timeout=2.0)
    finally:
        if not run_task.done():
            run_task.cancel()

    _assert_hygiene(stream.getvalue(), stream.frames)
    # Verify OSC 133 lifecycle marks: idle (A,B) -> turn1 (C,D;0) -> turn2 (C,D;0) -> idle (A,B)
    assert prompt_marks[:2] == ["A", "B"]
    assert "C" in prompt_marks
    assert prompt_marks.count("D;0") == 2
    assert prompt_marks[-2:] == ["A", "B"]


# ---------------------------------------------------------------------------
# 5. Exception safety & POSIX PTY termios restoration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pty_exception_restores_termios_and_emits_cleanup() -> None:
    master_fd, slave_fd = pty.openpty()
    try:
        original_termios = termios.tcgetattr(slave_fd)
        stream = RecordingStream()
        store = SessionActivityStore()

        session = StreamSession(
            store,
            output_stream=stream,
            input_fd=slave_fd,
            prompt_mark_fn=lambda _code: None,
            cols=80,
            rows=24,
        )

        # Force an unexpected RuntimeError mid-session inside handle_event
        async def _boom(event: Any) -> None:
            raise RuntimeError("simulated crash mid-session")

        session.handle_event = _boom  # type: ignore[method-assign]

        run_task = asyncio.create_task(session.run())
        await asyncio.sleep(0.05)

        # Verify raw mode was entered (ECHO & ICANON cleared) and ?2004h emitted
        mid_termios = termios.tcgetattr(slave_fd)
        assert not (mid_termios[3] & termios.ECHO)
        assert not (mid_termios[3] & termios.ICANON)
        assert BRACKETED_PASTE_ON in stream.getvalue()

        # Trigger the crash by writing a byte to master PTY
        os.write(master_fd, b"x")
        with pytest.raises(RuntimeError, match="simulated crash mid-session"):
            await asyncio.wait_for(run_task, timeout=2.0)

        # Verify termios was restored identically and cleanup sequences were emitted!
        restored_termios = termios.tcgetattr(slave_fd)
        assert restored_termios == original_termios
        raw = stream.getvalue()
        assert BRACKETED_PASTE_OFF in raw
        assert CURSOR_SHOW in raw
        assert AUTOWRAP_ON in raw
        assert ESU in raw
        _assert_hygiene(raw, stream.frames)
    finally:
        os.close(master_fd)
        os.close(slave_fd)


# ---------------------------------------------------------------------------
# 6. Keybindings (Tab, Ctrl+Y, F4, Ctrl+L, Ctrl+O, Ctrl+C) & Inline Elicitation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_keybindings_and_workbench_handoff() -> None:
    stream = RecordingStream()
    store = SessionActivityStore()
    store.world.available_agents = ["reviewer", "builder"]
    store.world.provider = "anthropic"
    store.world.model = "claude-sonnet-4-6"
    store.world.mcp_servers["fs"] = MCPServerHealth(
        server_name="fs", state="connected", tool_count=5, call_count=2, avg_latency_ms=18.0
    )
    turn = TurnRecord(turn_id="t1", turn_number=1, ended_at=time.monotonic())
    store.turns.append(turn)
    store.register_item(
        turn,
        AssistantProseItem(
            item_id="p1",
            turn_id="t1",
            markdown_text="Latest answer body",
            streaming=False,
            finalized=True,
        ),
    )

    copied: list[str] = []
    workbench_calls: list[str] = []

    async def fake_workbench() -> None:
        workbench_calls.append("opened")

    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    session = StreamSession(
        store,
        output_stream=stream,
        input_queue=input_q,
        copy_fn=lambda txt: (copied.append(txt) or True),
        workbench_launcher=fake_workbench,
        prompt_mark_fn=lambda _c: None,
        cols=90,
        rows=24,
    )

    run_task = asyncio.create_task(session.run())
    await asyncio.sleep(0.03)

    # Tab completion for /commands and @agents
    await input_q.put(b"/co\t")
    await asyncio.sleep(0.03)
    assert session.buffer == "/copy "

    await input_q.put(b"@rev\t")
    await asyncio.sleep(0.03)
    assert session.buffer == "/copy @reviewer "

    # Ctrl+C clears non-empty buffer
    await input_q.put(b"\x03")
    await asyncio.sleep(0.03)
    assert session.buffer == ""

    # Ctrl+Y copies latest artifact
    await input_q.put(b"\x19")
    await asyncio.sleep(0.03)
    assert copied == ["Latest answer body"]

    # F3 cycles minimal -> calm -> detail -> minimal; Ctrl+L forces redraw without changing disclosure
    assert session.renderer.disclosure == "minimal"
    await input_q.put(b"\x1bOR")
    await asyncio.sleep(0.03)
    assert session.renderer.disclosure == "calm"
    await input_q.put(b"\x0c")
    await asyncio.sleep(0.03)
    assert session.renderer.disclosure == "calm"

    # F4 opens Inspector in the mutable tail (never committed to scrollback); Esc closes it
    await input_q.put(b"\x1bOS")
    await asyncio.sleep(0.03)
    assert store.inspector_open is True
    assert "[inference]" in strip_ansi(stream.getvalue())
    await input_q.put(b"\x1b")
    await asyncio.sleep(0.08)
    assert store.inspector_open is False

    # Ctrl+O suspends stream, launches WorkbenchApp, then restores bracketed paste
    await input_q.put(b"\x0f")
    await asyncio.sleep(0.05)
    assert workbench_calls == ["opened"]
    assert stream.getvalue().count(BRACKETED_PASTE_ON) >= 2

    # Ctrl+D exits cleanly when buffer empty
    await input_q.put(b"\x04")
    await asyncio.wait_for(run_task, timeout=2.0)
    _assert_hygiene(stream.getvalue(), stream.frames)


@pytest.mark.asyncio
async def test_inline_elicitation_accept_and_cancel() -> None:
    stream = RecordingStream()
    store = SessionActivityStore()
    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()

    session = StreamSession(
        store,
        output_stream=stream,
        input_queue=input_q,
        prompt_mark_fn=lambda _c: None,
        cols=90,
        rows=24,
    )
    run_task = asyncio.create_task(session.run())
    await asyncio.sleep(0.03)

    req = ElicitationSheetRequest(
        request_id="req1",
        server_name="github",
        agent_name="agent",
        message="Provide repository details",
        fields=[
            ElicitationFieldSpec(name="repo", title="Repository", kind="string", required=True),
            ElicitationFieldSpec(name="dry_run", title="Dry run", kind="boolean", default=False),
        ],
    )
    elicit_task = asyncio.create_task(session.request_elicitation(req))
    await asyncio.sleep(0.03)

    assert "github needs input" in strip_ansi(stream.getvalue())

    # Type repo name, Enter to move to dry_run, 'y' to toggle True, Enter to submit
    await input_q.put(b"fast-agent\ry\r")
    result = await asyncio.wait_for(elicit_task, timeout=2.0)
    assert result.action == "accept"
    assert result.data == {"repo": "fast-agent", "dry_run": True}

    await input_q.put(b"\x04")
    await asyncio.wait_for(run_task, timeout=2.0)
    _assert_hygiene(stream.getvalue(), stream.frames)


@pytest.mark.asyncio
async def test_ctrl_c_cancels_active_turn_and_double_ctrl_c_exits() -> None:
    stream = RecordingStream()
    store = SessionActivityStore()
    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    started = asyncio.Event()
    prompt_marks: list[str] = []

    async def slow_turn(_prompt: str) -> int:
        started.set()
        await asyncio.sleep(10.0)
        return 0

    session = StreamSession(
        store,
        submit_turn=slow_turn,
        output_stream=stream,
        input_queue=input_q,
        prompt_mark_fn=prompt_marks.append,
        cols=80,
        rows=24,
    )
    run_task = asyncio.create_task(session.run())
    await asyncio.sleep(0.03)

    await input_q.put(b"long task\r")
    await asyncio.wait_for(started.wait(), timeout=2.0)

    # First Ctrl+C cancels active turn -> OSC 133;D;130
    await input_q.put(b"\x03")
    await asyncio.sleep(0.05)
    assert "D;130" in prompt_marks

    # Double Ctrl+C within 2.0s exits cleanly
    await input_q.put(b"\x03")
    await asyncio.sleep(0.03)
    assert not run_task.done()
    await input_q.put(b"\x03")
    await asyncio.wait_for(run_task, timeout=2.0)
    _assert_hygiene(stream.getvalue(), stream.frames)


def test_input_parser_handles_chunked_utf8_and_paste() -> None:
    parser = TerminalInputParser()
    # Split a multi-byte UTF-8 char and bracketed paste marker across chunks
    ev1 = parser.feed(b"\x1b[200")
    assert ev1 == []
    ev2 = parser.feed(b"~hello \xe2\x9c")
    assert ev2 == []
    ev3 = parser.feed(b"\x93\x1b[201")
    assert ev3 == []
    ev4 = parser.feed(b"~")
    assert len(ev4) == 1
    assert getattr(ev4[0], "text", None) == "hello ✓"


@pytest.mark.asyncio
async def test_real_pty_return_clears_icrnl_and_submits() -> None:
    """P0-1: Real POSIX PTY writing b'hello\\r' must arrive as KeyEvent('enter') and submit."""
    import pty
    import termios

    master_fd, slave_fd = pty.openpty()
    original_termios = termios.tcgetattr(slave_fd)
    # Ensure ICRNL starts enabled (default POSIX PTY line discipline)
    original_termios[0] |= termios.ICRNL
    termios.tcsetattr(slave_fd, termios.TCSADRAIN, original_termios)

    stream = RecordingStream()
    store = SessionActivityStore()
    submitted: list[str] = []
    submitted_ev = asyncio.Event()

    async def submit_turn(prompt: str) -> int:
        submitted.append(prompt)
        submitted_ev.set()
        return 0

    session = StreamSession(
        store,
        submit_turn=submit_turn,
        output_stream=stream,
        input_fd=slave_fd,
        cols=80,
        rows=24,
        no_color=True,
    )

    run_task = asyncio.create_task(session.run())
    try:
        await asyncio.sleep(0.05)
        mid_termios = termios.tcgetattr(slave_fd)
        assert not (mid_termios[0] & termios.ICRNL), "ICRNL must be cleared in raw mode!"

        os.write(master_fd, b"hello\r")
        await asyncio.wait_for(submitted_ev.wait(), timeout=2.0)
        assert submitted == ["hello"]

        os.write(master_fd, b"\x04")
        await asyncio.wait_for(run_task, timeout=2.0)
    finally:
        if not run_task.done():
            run_task.cancel()
            try:
                await run_task
            except asyncio.CancelledError:
                pass
        restored = termios.tcgetattr(slave_fd)
        os.close(master_fd)
        os.close(slave_fd)

    assert restored == original_termios


@pytest.mark.asyncio
async def test_hc_paste_preserves_unfinished_draft_and_open_elicitation() -> None:
    """P0-6: <hc> paste + 200ms \\r must NEVER corrupt a human draft or answer an elicitation."""
    stream = RecordingStream()
    store = SessionActivityStore()
    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()

    submitted: list[str] = []
    hc_started = asyncio.Event()

    async def submit_turn(prompt: str) -> int:
        submitted.append(prompt)
        hc_started.set()
        return 0

    session = StreamSession(
        store,
        submit_turn=submit_turn,
        output_stream=stream,
        input_queue=input_q,
        cols=90,
        rows=24,
        no_color=True,
    )

    run_task = asyncio.create_task(session.run())
    try:
        await asyncio.sleep(0.03)
        # Human starts typing an unfinished draft
        await input_q.put(b"my unfinished draft")
        await asyncio.sleep(0.03)
        assert session.buffer == "my unfinished draft"

        # Peer <hc> paste arrives at idle + trailing \r 200ms later
        await input_q.put(b'\x1b[200~<hc from="peer">ping</hc>\x1b[201~')
        await asyncio.wait_for(hc_started.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        await input_q.put(b"\r")
        await asyncio.sleep(0.05)

        # Peer turn ran, human draft is STILL intact and was NOT submitted!
        assert submitted == ['<hc from="peer">ping</hc>']
        assert session.buffer == "my unfinished draft"

        # Now open an inline elicitation form while draft exists
        req = ElicitationSheetRequest(
            request_id="el-hc",
            server_name="github",
            agent_name="dev",
            message="Confirm count",
            fields=[
                ElicitationFieldSpec(name="count", title="Count", kind="integer", required=True),
            ],
        )
        elicit_task = asyncio.create_task(session.request_elicitation(req))
        await asyncio.sleep(0.04)

        # Peer <hc> paste + trailing \r arrives while elicitation form is open
        await input_q.put(b'\x1b[200~<hc from="peer">status</hc>\x1b[201~')
        await asyncio.sleep(0.03)
        await input_q.put(b"\r")
        await asyncio.sleep(0.04)

        # Form must STILL be pending, peer message queued, XML NOT pasted into form field
        assert not elicit_task.done()
        assert len(store.queued_inputs) == 1
        assert store.queued_inputs[0].text == '<hc from="peer">status</hc>'

        # Invalid integer is rejected (NOT coerced to 0); Ctrl+D declines cleanly
        await input_q.put(b"not_a_number\r")
        await asyncio.sleep(0.04)
        assert not elicit_task.done()
        assert "must be an integer" in strip_ansi(stream.getvalue())

        await input_q.put(b"\x04")  # Ctrl+D declines elicitation
        res = await asyncio.wait_for(elicit_task, timeout=2.0)
        assert res.action == "decline"

        # Clear draft and exit
        await input_q.put(b"\x03\x04")
        await asyncio.wait_for(run_task, timeout=2.0)
    finally:
        if not run_task.done():
            run_task.cancel()
            try:
                await run_task
            except asyncio.CancelledError:
                pass


def test_resize_132_to_68_to_132_preserves_committed_sentinel() -> None:
    """P1-5 / Scrollback integrity: resizing 132 -> 68 -> 132 never erases committed sentinel."""
    vt = VirtualVT(cols=132, rows=20)
    stream = RecordingStream(vt)
    store = SessionActivityStore()
    turn = TurnRecord(turn_id="t1", turn_number=1)
    store.turns.append(turn)

    sentinel = UserPromptItem(item_id="u-sent", turn_id="t1", text="SENTINEL_LINE_ABOVE_TAIL")
    store.register_item(turn, sentinel)
    prose = AssistantProseItem(
        item_id="p-long",
        turn_id="t1",
        markdown_text="A" * 110 + "\n" + "B" * 110 + "\n" + "C" * 110,
        streaming=True,
    )
    store.register_item(turn, prose)

    renderer = PrimaryStreamRenderer(stream, cols=132, rows=20, no_color=True)
    renderer.render(store)

    # Resize down to 68 cols and back to 132 cols while streaming tail is active
    vt.resize(68, 16)
    renderer.on_resize(68, 16)
    prose.markdown_text += "\n" + "D" * 90
    renderer.render(store)

    vt.resize(132, 20)
    renderer.on_resize(132, 20)

    prose.streaming = False
    prose.finalized = True
    turn.ended_at = time.monotonic()
    store.world.phase = "idle"
    renderer.render(store)

    doc = "\n".join(vt.lines)
    assert "SENTINEL_LINE_ABOVE_TAIL" in doc
    assert "D" * 90 in doc
    _assert_hygiene(stream.getvalue(), stream.frames)


def test_committable_prose_boundary_open_fence_linear_and_closes_cleanly() -> None:
    """A5: open fence with 400 blank lines scans in O(N) (<20 ms) and commits once closed."""
    open_fence_md = "```python\n" + "x = 1\n\n" * 400
    t0 = time.perf_counter()
    boundary = PrimaryStreamRenderer._committable_prose_boundary(open_fence_md, 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert boundary == 0
    assert elapsed_ms < 20.0, f"expected <20ms, got {elapsed_ms:.1f}ms"

    # Once the fence closes and a paragraph follows, commit cleanly at the paragraph boundary.
    closed_md = open_fence_md + "```\n\nAfter fence paragraph.\n\nTail still streaming"
    boundary_after = PrimaryStreamRenderer._committable_prose_boundary(closed_md, 0)
    expected = closed_md.index("Tail still streaming")
    assert boundary_after == expected

    # Tilde fences and 4-backtick fences containing 3-backtick lines behave identically.
    tilde_open = "~~~txt\na\n\nb\n\n"
    assert PrimaryStreamRenderer._committable_prose_boundary(tilde_open, 0) == 0
    tilde_closed = tilde_open + "~~~\n\ndone\n\n"
    assert PrimaryStreamRenderer._committable_prose_boundary(tilde_closed, 0) == len(tilde_closed)

    four_bt_open = "````md\n```\n\nstill inside\n\n"
    assert PrimaryStreamRenderer._committable_prose_boundary(four_bt_open, 0) == 0
    four_bt_closed = four_bt_open + "````\n\noutside\n\n"
    assert PrimaryStreamRenderer._committable_prose_boundary(four_bt_closed, 0) == len(four_bt_closed)
