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
    CURSOR_MARKER,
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


def test_idle_command_sheet_does_not_report_a_model_send() -> None:
    store = SessionActivityStore()
    store.world.phase = "sending"
    out = io.StringIO()
    renderer = PrimaryStreamRenderer(out, cols=100, rows=26, no_color=True)
    renderer.render(store, elicitation_lines=[("Choose a session", True)])
    assert "Choose a session" in out.getvalue()
    assert "sending" not in out.getvalue()
    renderer.render(store)
    assert "sending" in out.getvalue()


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
        if seq.endswith("B"):
            param = seq[2:-1]
            count = int(param) if param else 1
            self.row = min(max(0, len(self.lines) - 1), self.row + count)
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
    renderer = PrimaryStreamRenderer(stream, cols=100, rows=16, no_color=False, disclosure="detail")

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
async def test_view_commands_are_local_even_when_invalid_or_mid_turn() -> None:
    from unittest.mock import AsyncMock

    from fast_agent.ui.live.command_io import LiveCommandIO
    from fast_agent.ui.live.controller import LiveSessionController
    from fast_agent.ui.live.reducer import ActivityReducer

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    session = StreamSession(store, reducer=reducer, output_stream=io.StringIO())
    emitted = []
    command_io = LiveCommandIO(
        live_mode="scrollback", emit_callback=emitted.append, store=store, reducer=reducer
    )
    send = AsyncMock()
    controller = LiveSessionController(store=store, reducer=reducer, send_func=send)
    controller.attach_view(session)

    async def run(command: str) -> None:
        await controller.execute_turn(command, command_io=command_io)

    await run("/view standard")
    assert session.renderer.disclosure == "calm"
    assert session._active_toast() == "View Mode: Standard"
    for command in ("/view", "/view unknown", "/view\tinvalid", "/view compact extra"):
        await run(command)
        assert session.renderer.disclosure == "calm"
        assert session._active_toast() == "Usage: /view clean|compact|standard|detailed"

    reducer.begin_turn("busy", agent_name="agent")
    await controller.dispatch_mid_turn_slash("/view clean", command_io=command_io)
    assert session._active_toast() == "View Mode: Clean"
    assert not store.queued_inputs
    assert not emitted
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_keybindings_and_workbench_handoff() -> None:
    stream = RecordingStream()
    store = SessionActivityStore()
    store.world.available_agents = ["reviewer", "builder"]
    store.world.provider = "anthropic"
    store.world.model = "claude-sonnet-4-6"
    store.world.mcp_servers["fs"] = MCPServerHealth(
        server_name="fs", state="connected", tool_count=5, tool_call_count=2, operation_count=2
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

    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    session = StreamSession(
        store,
        output_stream=stream,
        input_queue=input_q,
        copy_fn=lambda txt: copied.append(txt) or True,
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

    # F3 goes forward; Ctrl+L forces redraw without changing disclosure.
    assert session.renderer.disclosure == "none"
    await input_q.put(b"\x1bOR")
    await asyncio.sleep(0.03)
    assert session.renderer.disclosure == "minimal"
    await input_q.put(b"\x1bOR")
    await asyncio.sleep(0.03)
    assert session.renderer.disclosure == "calm"
    await input_q.put(b"\x0c")
    await asyncio.sleep(0.03)
    assert session.renderer.disclosure == "calm"

    # Both xterm and Kitty Shift+F3 sequences step backward, including wraparound.
    await input_q.put(b"\x1b[1;2R")
    await asyncio.sleep(0.03)
    assert session.renderer.disclosure == "minimal"
    await input_q.put(b"\x1b[13;2~\x1b[1;2R")
    await asyncio.sleep(0.03)
    assert session.renderer.disclosure == "detail"

    # F4 opens Inspector in the mutable tail (never committed to scrollback); Esc closes it
    await input_q.put(b"\x1bOS")
    await asyncio.sleep(0.03)
    assert store.inspector_open is True
    assert "[1 Inference]" in strip_ansi(stream.getvalue())
    await input_q.put(b"\x1b")
    await asyncio.sleep(0.08)
    assert store.inspector_open is False

    # Ctrl+O when allow_mode_switch=False stays in stream and flashes calm notice
    await input_q.put(b"\x0f")
    await asyncio.sleep(0.05)
    assert not run_task.done()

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


def test_scrollback_decodes_sheet_detail_scroll_gestures() -> None:
    from fast_agent.ui.live.sheet_host import detail_scroll_delta

    parser = TerminalInputParser()
    assert not parser.feed(b"\x1b[1;")
    events = parser.feed(b"2B\x1b[1;2A\x1b[6;2~\x1b[5;2~")
    assert [detail_scroll_delta(event, line_step=1, page_step=8) for event in events] == [
        1,
        -1,
        8,
        -8,
    ]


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
async def test_stream_first_prompt_uses_current_pty_not_previous_viewer() -> None:
    master, slave = pty.openpty()
    try:
        termios.tcsetwinsize(slave, (18, 45))
        stream = RecordingStream()
        renderer = PrimaryStreamRenderer(stream, cols=132, rows=44)
        session = StreamSession(
            SessionActivityStore(), renderer=renderer, output_stream=stream, input_fd=slave
        )
        task = asyncio.create_task(session.run())
        try:
            await asyncio.sleep(0)  # first prompt, before a key or resize notification
            assert (renderer.cols, renderer.rows) == (45, 18)
            assert "\x1b[?1016l" in stream.getvalue()
        finally:
            os.write(master, b"\x04")
            await asyncio.wait_for(task, timeout=2)
    finally:
        os.close(master)
        os.close(slave)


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
@pytest.mark.parametrize("multiline", [False, True])
async def test_hc_paste_preserves_unfinished_draft_and_open_elicitation(multiline: bool) -> None:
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
        initial_multiline=multiline,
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
        assert "Invalid integer" in strip_ansi(stream.getvalue())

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
    assert PrimaryStreamRenderer._committable_prose_boundary(four_bt_closed, 0) == len(
        four_bt_closed
    )


def test_long_tail_lazy_serialization_matches_eager_byte_for_byte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A1: serializing body_tail after _cap_tail_lines is byte-identical and skips dropped lines."""
    import fast_agent.ui.live.renderers as renderers_mod
    import fast_agent.ui.live.stream_renderer as sr_mod

    monkeypatch.setattr(renderers_mod, "_flashing_cursor_visible", lambda now=None: True)
    monkeypatch.setattr(sr_mod, "current_spinner_tick", lambda now=None: 0)

    long_fence = "```python\n" + "".join(f"value_{i} = {i} * 2\n" for i in range(160))
    long_list = "".join(f"- item number {i} with some descriptive text\n" for i in range(120))

    class _EagerStreamRenderer(PrimaryStreamRenderer):
        def _format_active_item_tail(self, item: Any, *, extra_link_refs: Any = None) -> list[Any]:
            return [
                self._render_chrome(t)
                for t in super()._format_active_item_tail(item, extra_link_refs=extra_link_refs)
            ]

    for payload in (long_fence, long_list):
        for no_color in (False, True):
            store = SessionActivityStore()
            turn = TurnRecord(turn_id="t1", turn_number=1)
            store.turns.append(turn)
            prose = AssistantProseItem(
                item_id="p1",
                turn_id="t1",
                markdown_text=payload,
                streaming=True,
            )
            store.register_item(turn, prose)

            lazy_buf = io.StringIO()
            eager_buf = io.StringIO()
            lazy_renderer = PrimaryStreamRenderer(lazy_buf, cols=100, rows=24, no_color=no_color)
            eager_renderer = _EagerStreamRenderer(eager_buf, cols=100, rows=24, no_color=no_color)

            ansi_calls = 0
            orig_render_ansi = sr_mod.render_text_ansi16

            def _counting_ansi(text: Any, *, no_color: bool = False) -> str:
                nonlocal ansi_calls
                ansi_calls += 1
                return orig_render_ansi(text, no_color=no_color)

            monkeypatch.setattr(sr_mod, "render_text_ansi16", _counting_ansi)
            lazy_renderer.render(
                store,
                composer_lines=[("> ", True)],
                status_lines=[("status", True)],
            )
            lazy_calls = ansi_calls

            monkeypatch.setattr(sr_mod, "render_text_ansi16", orig_render_ansi)
            eager_renderer.render(
                store,
                composer_lines=[("> ", True)],
                status_lines=[("status", True)],
            )

            assert lazy_buf.getvalue() == eager_buf.getvalue()
            assert "earlier lines" in strip_ansi(lazy_buf.getvalue())
            # Bounded by visible rows (~22), never proportional to 120+ total tail lines.
            assert lazy_calls <= 30


def test_render_text_ansi16_reuses_console_cleanly_and_recovers_on_error() -> None:
    """A2: cached Console/StringIO per no_color produces clean output and resets on error."""
    from rich.console import Console
    from rich.text import Text

    import fast_agent.ui.live.stream_renderer as sr_mod

    for no_color in (False, True):
        sample1 = Text("hello ", style="bold green") + Text("world", style="cyan")
        sample2 = Text("second line", style="yellow")

        def _fresh(t: Text) -> str:
            buf = io.StringIO()
            c = Console(
                file=buf,
                color_system=None if no_color else "standard",
                force_terminal=not no_color,
                no_color=no_color,
                width=100_000,
                legacy_windows=False,
                soft_wrap=True,
            )
            c.print(t, end="", overflow="ignore", crop=False)
            return buf.getvalue()

        assert sr_mod.render_text_ansi16(sample1, no_color=no_color) == _fresh(sample1)
        assert sr_mod.render_text_ansi16(sample2, no_color=no_color) == _fresh(sample2)

        # Simulate an error mid-print and verify the cached StringIO is truncated in finally.
        console, buf = sr_mod._ANSI16_CONSOLES[no_color]
        orig_print = console.print

        def _failing_print(*args: Any, **kwargs: Any) -> None:
            buf.write("partial-garbage")
            raise RuntimeError("boom")

        console.print = _failing_print  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="boom"):
                sr_mod.render_text_ansi16(sample1, no_color=no_color)
        finally:
            console.print = orig_print  # type: ignore[method-assign]

        assert buf.getvalue() == ""
        assert sr_mod.render_text_ansi16(sample2, no_color=no_color) == _fresh(sample2)


# ---------------------------------------------------------------------------
# B8, B9, B10 performance & rendering-contract tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b8_input_chunk_coalesces_multi_key_burst_and_separates_force_repaint() -> None:
    """B8: 10 decoded events in one input chunk trigger 1 redraw (force=False), not 10."""
    stream = RecordingStream()
    store = SessionActivityStore()
    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()

    session = StreamSession(
        store,
        output_stream=stream,
        input_queue=input_q,
        prompt_mark_fn=lambda _c: None,
        cols=80,
        rows=24,
        no_color=True,
    )

    render_calls: list[bool] = []
    orig_render = session.renderer.render

    def _spy_render(*args: Any, **kwargs: Any) -> bool:
        render_calls.append(bool(kwargs.get("force", False)))
        return orig_render(*args, **kwargs)

    session.renderer.render = _spy_render  # type: ignore[method-assign]

    run_task = asyncio.create_task(session.run())
    try:
        await asyncio.sleep(0.03)
        # Initial idle prompt does 1 synchronous force=True render.
        assert render_calls == [True]
        render_calls.clear()

        # 10 rapid events in a single chunk: 5 printable chars + 5 arrow movements.
        ten_events_chunk = b"a\x1b[Db\x1b[Cc\x1b[Dd\x1b[Ce\x1b[C"
        parsed = TerminalInputParser().feed(ten_events_chunk)
        assert len(parsed) == 10

        await input_q.put(ten_events_chunk)
        await asyncio.sleep(0.03)
        assert render_calls == [False], (
            f"Expected 1 coalesced force=False render, got {render_calls}"
        )
        assert session._buffer == "badce"

        # Clear buffer, then type 'xy' + 2 backspaces in one chunk (4 events returning to empty):
        # coalesced into 1 render(force=False) which writes 0 terminal bytes via short-circuit!
        await input_q.put(b"\x15")  # Ctrl+U clears line
        await asyncio.sleep(0.03)
        render_calls.clear()
        frames_before_noop = len(stream.frames)

        await input_q.put(b"xy\x7f\x7f")
        await asyncio.sleep(0.03)
        assert render_calls == [False]
        assert len(stream.frames) == frames_before_noop

        # Explicit full repaint shortcut (Alt+R) still triggers force=True.
        render_calls.clear()
        await input_q.put(b"\x1br")
        await asyncio.sleep(0.03)
        assert render_calls == [True]

        await input_q.put(b"\x04")
        await asyncio.wait_for(run_task, timeout=2.0)
    finally:
        if not run_task.done():
            run_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run_task

    _assert_hygiene(stream.getvalue(), stream.frames)


@pytest.mark.asyncio
async def test_b8_idle_prompt_preserves_synchronous_osc133_mark_ordering() -> None:
    """B8 invariant: OSC 133;A -> prompt render -> OSC 133;B is strictly synchronous."""
    events: list[str] = []

    class _OrderStream(RecordingStream):
        def write(self, s: str) -> int:
            if BSU in s:
                events.append("FRAME")
            return super().write(s)

    stream = _OrderStream()
    store = SessionActivityStore()
    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    turn_done = asyncio.Event()

    async def fast_turn(_prompt: str) -> int:
        turn_done.set()
        return 0

    session = StreamSession(
        store,
        submit_turn=fast_turn,
        output_stream=stream,
        input_queue=input_q,
        prompt_mark_fn=lambda code: events.append(f"OSC:{code}"),
        cols=80,
        rows=24,
        no_color=True,
    )

    run_task = asyncio.create_task(session.run())
    try:
        await asyncio.sleep(0.03)
        # Initial idle prompt must bracket a synchronous FRAME between OSC:A and OSC:B.
        assert events[:3] == ["OSC:A", "FRAME", "OSC:B"]

        events.clear()
        await input_q.put(b"hi\r")
        await asyncio.wait_for(turn_done.wait(), timeout=2.0)
        await asyncio.sleep(0.05)

        # Turn lifecycle: OSC:C -> turn frame(s) -> OSC:D;0 -> OSC:A -> prompt FRAME -> OSC:B
        c_idx = events.index("OSC:C")
        d_idx = events.index("OSC:D;0")
        a_idx = events.index("OSC:A")
        b_idx = events.index("OSC:B")
        assert c_idx < d_idx < a_idx < b_idx
        assert events[a_idx : b_idx + 1] == ["OSC:A", "FRAME", "OSC:B"]

        # Even if _render_idle_prompt is invoked while _input_chunk_depth > 0,
        # immediate=True must bypass deferral so OSC:A -> FRAME -> OSC:B stays intact.
        events.clear()
        session._input_chunk_depth += 1
        try:
            session._render_idle_prompt()
        finally:
            session._input_chunk_depth -= 1
        # flush_sealed clears the prior tail before OSC:A, then synchronous prompt FRAME before OSC:B.
        assert events[-3:] == ["OSC:A", "FRAME", "OSC:B"]

        await input_q.put(b"\x04")
        await asyncio.wait_for(run_task, timeout=2.0)
    finally:
        if not run_task.done():
            run_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run_task


def test_b9_incremental_uncommitted_prose_fence_list_table_byte_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B9: incremental uncommitted caches match uncached render_item_parts byte-for-byte."""
    import fast_agent.ui.live.renderers as renderers_mod
    from fast_agent.ui.live.renderers import render_item_parts
    from fast_agent.ui.live.stream_renderer import _sanitize_text_object, render_text_ansi16
    from fast_agent.ui.live.styles import ASCII_GLYPHS, resolve_glyph_set

    doc = (
        "Intro paragraph with **bold** and `code` tokens.\n\n"
        "```python\n"
        + "".join(f"def compute_{i}(x: int) -> int:\n    return (x + {i}) * 2\n" for i in range(18))
        + "```\n\n"
        + "".join(f"{i}. Ordered item {i} crossing marker width boundary\n" for i in range(1, 14))
        + "\n| Key | Value | Notes |\n| --- | --- | --- |\n"
        + "".join(
            f"| k_{i} | {'wide_' * (1 + (i % 4))}{i} | cell description for row {i} with extra words |\n"
            for i in range(12)
        )
    )

    # The streaming cursor blinks on wall-clock time; pin it so both renders agree.
    monkeypatch.setattr(renderers_mod, "_flashing_cursor_visible", lambda now=None: True)

    store = SessionActivityStore()
    turn = TurnRecord(turn_id="t1", turn_number=1)
    store.turns.append(turn)
    prose = AssistantProseItem(item_id="p1", turn_id="t1", markdown_text="", streaming=True)
    store.register_item(turn, prose)

    buf = io.StringIO()
    renderer = PrimaryStreamRenderer(buf, cols=78, rows=24, no_color=False)

    step = 19
    for pos in range(step, len(doc) + step, step):
        prose.markdown_text = doc[:pos]
        # Switch terminal width and color mode mid-stream to exercise cache invalidation.
        if pos > len(doc) // 2:
            renderer._last_cols = 62
        if pos > (len(doc) * 3) // 4:
            renderer._no_color = True
            renderer._glyphs = ASCII_GLYPHS
        else:
            renderer._no_color = False
            renderer._glyphs = resolve_glyph_set("auto")

        inc_lines = renderer._format_active_item_tail(prose)
        uncached_parts = render_item_parts(
            prose,
            cols=renderer.cols,
            detail=renderer._disclosure,
            glyphs=renderer._glyphs,
            focused=False,
            tick=renderer._spinner_tick,
            no_color=renderer._no_color,
            show_chevron=False,
        )
        ref_lines = []
        for p in uncached_parts:
            safe = _sanitize_text_object(p.text)
            if p.kind == "chrome":
                ref_lines.append(safe)
            else:
                ref_lines.extend(safe.split("\n"))

        assert len(inc_lines) == len(ref_lines)
        for inc_t, ref_t in zip(inc_lines, ref_lines, strict=True):
            assert render_text_ansi16(inc_t, no_color=renderer._no_color) == render_text_ansi16(
                ref_t, no_color=renderer._no_color
            )


def test_b9_highlight_code_ansi16_lru_copy_safety_and_turn_cursor_pruning() -> None:
    """B9 + §5.2: highlight_code_ansi16 returns safe copies and committed sets stay bounded."""
    from fast_agent.ui.live.model import LifecycleNoticeItem
    from fast_agent.ui.live.styles import highlight_code_ansi16

    code = "def greet(name: str) -> str:\n    return f'hi {name}'"
    first = highlight_code_ansi16(code, "python", no_color=False)
    first[0].append(" MUTATED_SENTINEL")
    second = highlight_code_ansi16(code, "python", no_color=False)
    assert "MUTATED_SENTINEL" not in second[0].plain

    buf = io.StringIO()
    store = SessionActivityStore()
    renderer = PrimaryStreamRenderer(buf, cols=80, rows=24, no_color=True)

    for idx in range(1, 10):
        store.append_pre_turn_notice(
            LifecycleNoticeItem(
                item_id=f"n{idx}",
                turn_id=None,
                kind="info",
                message=f"notice-{idx}",
            )
        )
        turn = TurnRecord(turn_id=f"t{idx}", turn_number=idx, ended_at=time.time())
        store.turns.append(turn)
        item = AssistantProseItem(
            item_id=f"p{idx}",
            turn_id=f"t{idx}",
            markdown_text=f"reply-{idx}\n\n",
            streaming=False,
            finalized=True,
        )
        store.register_item(turn, item)
        renderer.render(store, composer_lines=[("> ", True)], status_lines=[("idle", True)])

    plain_out = strip_ansi(buf.getvalue())
    for idx in range(1, 10):
        assert plain_out.count(f"reply-{idx}") == 1
        assert plain_out.count(f"notice-{idx}") == 1

    # Completed earlier turns/items were pruned rather than growing without bound.
    assert len(renderer._committed_turn_headers) <= 3
    assert len(renderer._committed_item_ids) <= 4


def test_b10_line_diff_skips_unchanged_prefix_and_matches_virtual_vt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B10: prefix/line diff reduces bytes written and matches full repaint on VirtualVT."""
    import fast_agent.ui.live.renderers as renderers_mod

    # Compare the same cursor phase even if the two paints straddle a blink.
    monkeypatch.setattr(renderers_mod, "_flashing_cursor_visible", lambda now=None: True)
    cols, rows = 48, 22
    diff_stream = RecordingStream()
    full_stream = RecordingStream()
    diff_vt = VirtualVT(cols=cols, rows=rows)
    full_vt = VirtualVT(cols=cols, rows=rows)

    diff_renderer = PrimaryStreamRenderer(diff_stream, cols=cols, rows=rows, no_color=True)
    full_renderer = PrimaryStreamRenderer(full_stream, cols=cols, rows=rows, no_color=True)

    store = SessionActivityStore()
    turn = TurnRecord(turn_id="t1", turn_number=1)
    store.turns.append(turn)
    prose = AssistantProseItem(item_id="p1", turn_id="t1", markdown_text="", streaming=True)
    store.register_item(turn, prose)

    def _step(
        *,
        md: str,
        composer: list[tuple[str, bool]],
        inspector: list[tuple[str, bool]] | None = None,
        status: list[tuple[str, bool]],
        hide_cursor: bool = False,
    ) -> tuple[str, str]:
        prose.markdown_text = md
        before_diff = len(diff_stream.frames)
        before_full = len(full_stream.frames)
        diff_renderer.render(
            store,
            composer_lines=composer,
            inspector_lines=inspector,
            status_lines=status,
            hide_cursor=hide_cursor,
            force=False,
        )
        full_renderer.render(
            store,
            composer_lines=composer,
            inspector_lines=inspector,
            status_lines=status,
            hide_cursor=hide_cursor,
            force=True,
        )
        d_frame = "".join(diff_stream.frames[before_diff:])
        f_frame = "".join(full_stream.frames[before_full:])
        if d_frame:
            diff_vt.feed(d_frame)
        if f_frame:
            full_vt.feed(f_frame)
        assert [ln.rstrip() for ln in diff_vt.lines] == [ln.rstrip() for ln in full_vt.lines]
        assert (diff_vt.row, diff_vt.col) == (full_vt.row, full_vt.col)
        assert diff_vt.cursor_visible == full_vt.cursor_visible
        return d_frame, f_frame

    # 1. Initial 14-line fence + composer + status
    base_lines = [f"line_{i:02d} = {i * 10}" for i in range(12)]
    md1 = "```python\n" + "\n".join(base_lines)
    _step(
        md=md1,
        composer=[(f"> draft{CURSOR_MARKER}", True)],
        status=[("streaming 1", True)],
    )

    # 2. Unchanged leading rows skipped: change only the trailing line -> much smaller frame!
    md2 = md1 + " + 1"
    d_frame, f_frame = _step(
        md=md2,
        composer=[(f"> draft{CURSOR_MARKER}", True)],
        status=[("streaming 1", True)],
    )
    assert len(d_frame) < len(f_frame) * 0.45
    assert "line_00" not in d_frame

    # 3. Growing tail: add 4 more lines + inspector rows
    md3 = md2 + "\n" + "\n".join(f"extra_{i} = {i}" for i in range(4))
    _step(
        md=md3,
        composer=[(f"> draft{CURSOR_MARKER}", True)],
        inspector=[("inspector row 1", True), ("inspector row 2", True)],
        status=[("streaming 2", True)],
    )

    # 4. Shrinking tail: drop inspector + shorten uncommitted block -> leftover rows cleared!
    md4 = "```python\nline_00 = 0\nline_01 = 10"
    _step(
        md=md4,
        composer=[(f"> draft{CURSOR_MARKER}", True)],
        inspector=None,
        status=[("streaming 3", True)],
    )

    # 5. Soft-wrapped composer (> cols wide -> 2 physical rows) with cursor in unchanged vs changed rows:
    long_prefix = "> " + ("alphabeta " * 5)  # wraps past 48 cols onto a second physical row
    # 5a. Initial wrapped composer with cursor on wrapped row 2
    _step(
        md=md4,
        composer=[(f"{long_prefix}tail{CURSOR_MARKER}end", True)],
        status=[("status A", True)],
    )
    # 5b. Status changes below composer while soft-wrapped composer (containing cursor!) is unchanged
    d_stat, f_stat = _step(
        md=md4,
        composer=[(f"{long_prefix}tail{CURSOR_MARKER}end", True)],
        status=[("status B", True)],
    )
    assert "alphabeta" not in d_stat
    assert len(d_stat) < len(f_stat) * 0.5

    # 5c. Cursor-only horizontal movement inside soft-wrapped composer (identical visible text!)
    d_cur, f_cur = _step(
        md=md4,
        composer=[(f"{long_prefix}ta{CURSOR_MARKER}ilend", True)],
        status=[("status B", True)],
    )
    assert len(d_cur) < len(f_cur) * 0.35

    # 5d. Cursor moves up onto row 1 of the soft-wrapped composer
    _step(
        md=md4,
        composer=[(f"> alpha{CURSOR_MARKER}" + long_prefix[7:] + "tailend", True)],
        status=[("status B", True)],
    )

    # 6. force=True full repaint restores screen even if terminal buffer was externally clobbered
    diff_vt.lines[diff_vt.row] = "CLOBBERED_EXTERNAL_OUTPUT"
    before_force = len(diff_stream.frames)
    diff_renderer.render(
        store,
        composer_lines=[(f"> alpha{CURSOR_MARKER}" + long_prefix[7:] + "tailend", True)],
        status_lines=[("status B", True)],
        force=True,
    )
    forced_frame = "".join(diff_stream.frames[before_force:])
    diff_vt.feed(forced_frame)
    assert "line_00" in forced_frame
    assert [ln.rstrip() for ln in diff_vt.lines] == [ln.rstrip() for ln in full_vt.lines]
    assert (diff_vt.row, diff_vt.col) == (full_vt.row, full_vt.col)

    _assert_hygiene(diff_stream.getvalue(), diff_stream.frames)


# ---------------------------------------------------------------------------
# §6 Correctness audit: progressive prose rewrites, reference links, B9/B10
# ---------------------------------------------------------------------------


def test_progressive_prose_finalize_image_rewrite_shorter_prefix_does_not_drop_tail() -> None:
    """§6.1a: Stripping `sandbox:` in an already-committed paragraph must not slice mid-word into the tail."""
    from fast_agent.ui.live.reducer import ActivityReducer

    vt = VirtualVT(cols=90, rows=24)
    stream = RecordingStream(vt)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    renderer = PrimaryStreamRenderer(stream, cols=90, rows=24, no_color=True)

    reducer.begin_turn("show chart", agent_name="agent")
    reducer.append_prose(
        "First paragraph ![chart](sandbox:/tmp/nonexistent_chart_dir/chart.png) done.\n\n"
        "Second paragraph intact.",
        agent_name="agent",
    )
    renderer.render(store)

    assert store.active_turn is not None
    prose_item = next(it for it in store.active_turn.items if isinstance(it, AssistantProseItem))
    assert renderer._partial_prose_chars.get(prose_item.item_id, 0) > 0

    reducer.finalize_prose(None, agent_name="agent")
    reducer.end_turn(exit_code=0)
    renderer.flush_sealed(store)

    screen_text = "\n".join(vt.non_empty_lines())
    assert "Second paragraph intact." in screen_text
    assert "aragraph intact." not in [ln.strip() for ln in vt.non_empty_lines()]


def test_progressive_prose_finalize_local_image_longer_prefix_does_not_duplicate(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§6.1b: Expanding `./plot.png` -> `[plot](file:///...)` in committed paragraphs must not duplicate text."""
    from fast_agent.ui.live.reducer import ActivityReducer

    monkeypatch.chdir(tmp_path)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
        b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    (tmp_path / "p.png").write_bytes(png_bytes)

    vt = VirtualVT(cols=100, rows=24)
    stream = RecordingStream(vt)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    renderer = PrimaryStreamRenderer(stream, cols=100, rows=24, no_color=True)

    reducer.begin_turn("plot", agent_name="agent")
    reducer.append_prose(
        "Alpha intro.\n\n![plot](./p.png)\n\nOmega conclusion.",
        agent_name="agent",
    )
    renderer.render(store)

    reducer.finalize_prose(None, agent_name="agent")
    reducer.end_turn(exit_code=0)
    renderer.flush_sealed(store)

    lines = [ln.strip() for ln in vt.non_empty_lines()]
    full_text = "\n".join(lines)
    assert full_text.count("Omega conclusion.") == 1
    assert "p.png)" not in full_text


def test_progressive_prose_replace_prose_rollback_and_shorter_rewrite_preserve_new_content() -> (
    None
):
    """§6.1c: `replace_prose` rollback/retry and shorter rewrites must not drop or mid-word split new text."""
    from fast_agent.ui.live.reducer import ActivityReducer

    # 1. Coalesced rollback + retry (no render frame at "")
    vt = VirtualVT(cols=90, rows=24)
    stream = RecordingStream(vt)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    renderer = PrimaryStreamRenderer(stream, cols=90, rows=24, no_color=True)

    reducer.begin_turn("explain", agent_name="agent")
    reducer.append_prose(
        "Aborted first attempt paragraph with many words.\n\nAborted partial",
        agent_name="agent",
    )
    renderer.render(store)

    # Provider emits rollback (`replace_prose("")`) then streams retry before next frame
    reducer.replace_prose("", agent_name="agent")
    reducer.append_prose("Recovered retry alpha.\n\nRecovered retry beta.", agent_name="agent")
    renderer.render(store)
    reducer.finalize_prose(None, agent_name="agent")
    reducer.end_turn(exit_code=0)
    renderer.flush_sealed(store)

    rendered_all = "\n".join(vt.non_empty_lines())
    assert "Recovered retry alpha." in rendered_all
    assert "Recovered retry beta." in rendered_all

    # 2. Shorter complete replacement after long progressive commit
    vt2 = VirtualVT(cols=90, rows=24)
    store2 = SessionActivityStore()
    reducer2 = ActivityReducer(store2)
    renderer2 = PrimaryStreamRenderer(RecordingStream(vt2), cols=90, rows=24, no_color=True)

    reducer2.begin_turn("summarize", agent_name="agent")
    reducer2.append_prose(("Long initial paragraph " * 5) + "\n\ndraft tail", agent_name="agent")
    renderer2.render(store2)
    reducer2.replace_prose("Concise replacement.", agent_name="agent")
    reducer2.finalize_prose(None, agent_name="agent")
    reducer2.end_turn(exit_code=0)
    renderer2.flush_sealed(store2)

    assert "Concise replacement." in "\n".join(vt2.non_empty_lines())

    # 3. Cumulative snapshot `replace_prose` preserving committed prefix does NOT duplicate prefix
    vt3 = VirtualVT(cols=90, rows=24)
    store3 = SessionActivityStore()
    reducer3 = ActivityReducer(store3)
    renderer3 = PrimaryStreamRenderer(RecordingStream(vt3), cols=90, rows=24, no_color=True)

    reducer3.begin_turn("snapshot", agent_name="agent")
    reducer3.append_prose("Stable first paragraph.\n\ndraft v1", agent_name="agent")
    renderer3.render(store3)
    reducer3.replace_prose(
        "Stable first paragraph.\n\nPolished second paragraph.", agent_name="agent"
    )
    reducer3.finalize_prose(None, agent_name="agent")
    reducer3.end_turn(exit_code=0)
    renderer3.flush_sealed(store3)

    joined3 = "\n".join(vt3.non_empty_lines())
    assert joined3.count("Stable first paragraph.") == 1
    assert joined3.count("Polished second paragraph.") == 1

    # 4. `finalize_prose(full_text)` with stripped leading newline / minor whitespace normalization
    vt4 = VirtualVT(cols=90, rows=24)
    store4 = SessionActivityStore()
    reducer4 = ActivityReducer(store4)
    renderer4 = PrimaryStreamRenderer(RecordingStream(vt4), cols=90, rows=24, no_color=True)

    reducer4.begin_turn("normalize", agent_name="agent")
    reducer4.append_prose(
        "\nFirst  paragraph with conclusion anchor.\n\nSecond paragraph clean.",
        agent_name="agent",
    )
    renderer4.render(store4)
    reducer4.finalize_prose(
        "First paragraph with conclusion anchor.\n\nSecond paragraph clean.",
        agent_name="agent",
    )
    reducer4.end_turn(exit_code=0)
    renderer4.flush_sealed(store4)

    joined4 = "\n".join(vt4.non_empty_lines())
    assert joined4.count("Second paragraph clean.") == 1
    assert "conclusion anchor." in joined4


def test_b9_caches_invalidate_cleanly_on_non_append_replace_prose() -> None:
    """§6.1/3: `_committable_prose_boundary_cached` and `IncrementalProseTailCache` invalidate on `replace_prose`."""
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.renderers import render_item_parts

    # 1. Same-length earlier edit opening a code fence must NOT collide on 32-char tail fingerprint
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    vt = VirtualVT(cols=80, rows=24)
    renderer = PrimaryStreamRenderer(RecordingStream(vt), cols=80, rows=24, no_color=True)

    reducer.begin_turn("fence edit", agent_name="agent")
    padding = "x = 12345\n" * 6  # > 32 chars
    reducer.append_prose("Header A\n" + padding + "tail", agent_name="agent")
    renderer.render(store)

    # Same 9-char prefix length ("```py   \n" == len("Header A\n")), identical 60-char middle,
    # followed by `\n\n` inside the now-UNCLOSED fence!
    reducer.replace_prose("```py   \n" + padding + "y = 2\n\nin_fence = True", agent_name="agent")
    renderer.render(store)

    assert store.active_turn is not None
    prose = next(it for it in store.active_turn.items if isinstance(it, AssistantProseItem))
    assert renderer._partial_prose_chars.get(prose.item_id, 0) == 0

    # 2. Table row edit via `replace_prose` with unchanged widths/row-count updates `_completed_wrapped`
    store_t = SessionActivityStore()
    reducer_t = ActivityReducer(store_t)
    vt_t = VirtualVT(cols=80, rows=24)
    renderer_t = PrimaryStreamRenderer(RecordingStream(vt_t), cols=80, rows=24, no_color=True)

    reducer_t.begin_turn("table edit", agent_name="agent")
    reducer_t.append_prose(
        "| Key  | Val  |\n| ---- | ---- |\n| old1 | 1111 |\n| old2 | 2222 |\n| tail | 3333 |",
        agent_name="agent",
    )
    renderer_t.render(store_t)

    reducer_t.replace_prose(
        "| Key  | Val  |\n| ---- | ---- |\n| NEW1 | 1111 |\n| old2 | 2222 |\n| tail | 3333 |",
        agent_name="agent",
    )
    renderer_t.render(store_t)

    assert store_t.active_turn is not None
    t_item = next(it for it in store_t.active_turn.items if isinstance(it, AssistantProseItem))
    fresh_parts = render_item_parts(t_item, cols=80, no_color=True, show_chevron=False)
    fresh_plain = "\n".join(p.text.plain for p in fresh_parts)
    vt_plain = "\n".join(vt_t.non_empty_lines())
    assert "NEW1" in fresh_plain
    assert "NEW1" in vt_plain
    assert "old1" not in vt_plain

    # 3. Checkpoint-boundary mutation (terminating line of a table turns into a wide table row)
    store_cb = SessionActivityStore()
    reducer_cb = ActivityReducer(store_cb)
    vt_cb = VirtualVT(cols=80, rows=24)
    renderer_cb = PrimaryStreamRenderer(RecordingStream(vt_cb), cols=80, rows=24, no_color=True)

    reducer_cb.begin_turn("ckpt boundary", agent_name="agent")
    reducer_cb.append_prose(
        "| A | B |\n| --- | --- |\n| 1 | 2 |\nplain terminator\nafter 1\nafter 2",
        agent_name="agent",
    )
    renderer_cb.render(store_cb)
    reducer_cb.replace_prose(
        "| A | B |\n| --- | --- |\n| 1 | 2 |\n| very_wide_cell | 3 |\nafter 1\nafter 2",
        agent_name="agent",
    )
    renderer_cb.render(store_cb)

    assert store_cb.active_turn is not None
    cb_item = next(it for it in store_cb.active_turn.items if isinstance(it, AssistantProseItem))
    cb_fresh = "\n".join(
        p.text.plain for p in render_item_parts(cb_item, cols=80, no_color=True, show_chevron=False)
    )
    assert "very_wide_cell │ 3" in cb_fresh
    assert "very_wide_cell │ 3" in "\n".join(vt_cb.non_empty_lines())


def test_reference_style_links_defined_in_later_paragraph_or_across_fences_resolve_cleanly() -> (
    None
):
    """§6.2: Reference links `[text][id]` / `[text][]` resolve across paragraphs and fences without losing URLs."""
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.widgets import AssistantProseWidget

    # 1. Forward reference links streamed across paragraphs (including mid-URL newline guard)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    vt = VirtualVT(cols=100, rows=28)
    stream = RecordingStream(vt)
    renderer = PrimaryStreamRenderer(stream, cols=100, rows=28, no_color=False)

    reducer.begin_turn("docs", agent_name="agent")
    reducer.append_prose("Intro paragraph.\n\n", agent_name="agent")
    reducer.append_prose(
        "Read [FastAgent Docs][docs] and [Quickstart][].\n\nMiddle details.\n\n",
        agent_name="agent",
    )
    renderer.render(store)

    assert store.active_turn is not None
    prose = next(it for it in store.active_turn.items if isinstance(it, AssistantProseItem))
    # Intro paragraph committed immediately, but paragraph with unresolved `[docs]` is held back!
    committed_so_far = renderer._partial_prose_chars.get(prose.item_id, 0)
    assert committed_so_far == len("Intro paragraph.\n\n")

    # Partial URL without trailing newline must NOT trigger premature commit with truncated URL
    reducer.append_prose(
        "[quickstart]: https://fast-agent.ai/quick\n[docs]: https://fast-agent.ai/do",
        agent_name="agent",
    )
    renderer.render(store)
    assert renderer._partial_prose_chars.get(prose.item_id, 0) == committed_so_far

    # Complete the URL line + finalize
    reducer.append_prose("cs\n", agent_name="agent")
    reducer.finalize_prose(None, agent_name="agent")
    reducer.end_turn(exit_code=0)
    renderer.flush_sealed(store)

    final_commit_frame = stream.frames[-1]
    screen_plain = "\n".join(vt.non_empty_lines())
    assert "https://fast-agent.ai/docs\x1b\\" in final_commit_frame
    assert "https://fast-agent.ai/quick\x1b\\" in final_commit_frame
    assert "https://fast-agent.ai/do\x1b\\" not in final_commit_frame
    assert "Read FastAgent Docs and Quickstart." in screen_plain
    assert "[docs]" not in screen_plain
    assert "[Quickstart][]" not in screen_plain

    # 2. Backward reference link (`[api]: url` committed in earlier paragraph, `[API][api]` in later paragraph)
    store_b = SessionActivityStore()
    reducer_b = ActivityReducer(store_b)
    stream_b = RecordingStream()
    renderer_b = PrimaryStreamRenderer(stream_b, cols=100, rows=28, no_color=False)

    reducer_b.begin_turn("backward", agent_name="agent")
    reducer_b.append_prose("Setup:\n[api]: https://fast-agent.ai/api\n\nNext", agent_name="agent")
    renderer_b.render(store_b)
    reducer_b.append_prose(" step uses [API Endpoint][api] cleanly.", agent_name="agent")
    reducer_b.finalize_prose(None, agent_name="agent")
    reducer_b.end_turn(exit_code=0)
    renderer_b.flush_sealed(store_b)

    raw_b = stream_b.getvalue()
    assert "https://fast-agent.ai/api\x1b\\" in raw_b
    assert "[api]" not in strip_ansi(raw_b)

    # 3. Reference link across a fenced code block (both Stream and Workbench widget)
    store_f = SessionActivityStore()
    reducer_f = ActivityReducer(store_f)
    stream_f = RecordingStream()
    renderer_f = PrimaryStreamRenderer(stream_f, cols=100, rows=28, no_color=False)

    md_across_fence = (
        "Check [Spec][spec] below:\n\n"
        "```python\nx = 42\n```\n\n"
        "[spec]: https://fast-agent.ai/spec\n"
    )
    reducer_f.begin_turn("fence ref", agent_name="agent")
    reducer_f.finalize_prose(md_across_fence, agent_name="agent")
    reducer_f.end_turn(exit_code=0)
    renderer_f.flush_sealed(store_f)

    assert "https://fast-agent.ai/spec\x1b\\" in stream_f.getvalue()
    assert "[spec]" not in strip_ansi(stream_f.getvalue())

    f_item = next(it for it in store_f.turns[0].items if isinstance(it, AssistantProseItem))
    wb_widget = AssistantProseWidget(f_item)
    segs = wb_widget._build_rendered_segments(f_item, cols=100, cursor_on=False)
    wb_plain = "\n".join(t.plain for _, _, t in segs)
    assert "Check Spec below:" in wb_plain
    assert "[spec]" not in wb_plain

    # 4. Ordinary `[NOTE]`, `- [x]`, `arr[0][1]`, `` `[a][b]` `` do NOT hold back progressive commit
    non_ref_md = (
        "> [!NOTE]\n> Important note.\n\n"
        "- [x] Task with arr[0][1] and `[code][ref]` and [1].\n\n"
        "Trailing text"
    )
    b_idx = PrimaryStreamRenderer._committable_prose_boundary(non_ref_md, 0)
    assert b_idx == len(non_ref_md) - len("Trailing text")

    # 5. Forward shortcut link `[FastAgent]` committed early preserves `[FastAgent]: url` footnote
    store_s = SessionActivityStore()
    reducer_s = ActivityReducer(store_s)
    vt_s = VirtualVT(cols=100, rows=28)
    stream_s = RecordingStream(vt_s)
    renderer_s = PrimaryStreamRenderer(stream_s, cols=100, rows=28, no_color=False)

    reducer_s.begin_turn("shortcut", agent_name="agent")
    reducer_s.append_prose("See [FastAgent] for details.\n\nMore prose", agent_name="agent")
    renderer_s.render(store_s)
    reducer_s.append_prose(" here.\n\n[FastAgent]: https://fast-agent.ai\n", agent_name="agent")
    reducer_s.finalize_prose(None, agent_name="agent")
    reducer_s.end_turn(exit_code=0)
    renderer_s.flush_sealed(store_s)

    assert "https://fast-agent.ai\x1b\\" in stream_s.frames[-1]
    assert "[FastAgent]: https://fast-agent.ai" in "\n".join(vt_s.non_empty_lines())


def test_b10_clear_tail_resize_and_exact_col_cursor_interactions() -> None:
    """§6.3: B10 prefix diff stays consistent across `clear_tail()`, `on_resize()`, and exact-`cols` cursor."""
    cols, rows = 20, 14
    vt_diff = VirtualVT(cols=cols, rows=rows)
    vt_full = VirtualVT(cols=cols, rows=rows)
    s_diff = RecordingStream(vt_diff)
    s_full = RecordingStream(vt_full)

    r_diff = PrimaryStreamRenderer(s_diff, cols=cols, rows=rows, no_color=True)
    r_full = PrimaryStreamRenderer(s_full, cols=cols, rows=rows, no_color=True)

    store = SessionActivityStore()
    turn = TurnRecord(turn_id="t1", turn_number=1)
    store.turns.append(turn)
    prose = AssistantProseItem(
        item_id="p1", turn_id="t1", markdown_text="streaming line", streaming=True
    )
    store.register_item(turn, prose)

    # Exact `cols` (20 cells) soft-wrapped composer line with cursor at EOL above a status bar:
    # cursor must remain on the composer row, never spill onto the status bar row!
    exact_composer = [(f"> {'a' * 18}{CURSOR_MARKER}", False)]
    status = [("idle", True)]
    r_diff.render(store, composer_lines=exact_composer, status_lines=status, force=False)
    r_full.render(store, composer_lines=exact_composer, status_lines=status, force=True)

    status_row_idx = next(i for i, ln in enumerate(vt_diff.lines) if "idle" in ln)
    assert vt_diff.row == status_row_idx - 1
    assert (vt_diff.row, vt_diff.col) == (vt_full.row, vt_full.col)

    # `clear_tail()` followed by `force=False` render repaints cleanly
    r_diff.clear_tail()
    r_full.clear_tail()
    prose.markdown_text = "after clear_tail"
    r_diff.render(
        store, composer_lines=[(f"> ok{CURSOR_MARKER}", False)], status_lines=status, force=False
    )
    r_full.render(
        store, composer_lines=[(f"> ok{CURSOR_MARKER}", False)], status_lines=status, force=True
    )
    assert [ln.rstrip() for ln in vt_diff.lines] == [ln.rstrip() for ln in vt_full.lines]
    assert (vt_diff.row, vt_diff.col) == (vt_full.row, vt_full.col)

    # `on_resize()` followed by subsequent `force=False` B10 diff frames matches full repaint
    vt_diff.resize(32, 16)
    vt_full.resize(32, 16)
    r_diff.on_resize(
        32,
        16,
        store=store,
        composer_lines=[(f"> ok{CURSOR_MARKER}", False)],
        status_lines=[("resized 1", True)],
    )
    r_full.on_resize(
        32,
        16,
        store=store,
        composer_lines=[(f"> ok{CURSOR_MARKER}", False)],
        status_lines=[("resized 1", True)],
    )
    r_diff.render(
        store,
        composer_lines=[(f"> ok{CURSOR_MARKER}", False)],
        status_lines=[("resized 2", True)],
        force=False,
    )
    r_full.render(
        store,
        composer_lines=[(f"> ok{CURSOR_MARKER}", False)],
        status_lines=[("resized 2", True)],
        force=True,
    )
    assert [ln.rstrip() for ln in vt_diff.lines] == [ln.rstrip() for ln in vt_full.lines]
    assert (vt_diff.row, vt_diff.col) == (vt_full.row, vt_full.col)
