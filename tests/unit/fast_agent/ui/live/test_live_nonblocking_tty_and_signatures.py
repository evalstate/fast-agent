"""Regression tests for uvloop O_NONBLOCK PTY safety, resize reflow, and signature braille/dot indicators."""

from __future__ import annotations

import fcntl
import os
import pty
import select
import selectors
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from typing import Any

import pytest

from fast_agent.ui.live.model import AssistantProseItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import (
    export_ansi16_lines,
    render_header_bar,
    render_item_parts,
    render_phase_ribbon,
)
from fast_agent.ui.live.styles import UNICODE_GLYPHS, resolve_glyph_set
from fast_agent.ui.live.widgets import AssistantProseWidget, PayloadStatic
from fast_agent.ui.live.workbench_app import WorkbenchApp


@pytest.mark.asyncio
async def test_fullscreen_disable_input_wakes_idle_selector_on_each_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.ui.live.fullscreen import _HANGUP_SAFE_LINUX_DRIVER_CLS, FullscreenApp

    if _HANGUP_SAFE_LINUX_DRIVER_CLS is None:
        pytest.skip("Linux terminal driver unavailable")

    waiting = threading.Event()
    woke = threading.Event()

    class ObservedSelector(selectors.SelectSelector):
        def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
            waiting.set()
            ready = super().select(timeout)
            if ready:
                woke.set()
            return ready

    monkeypatch.setattr(selectors, "SelectSelector", ObservedSelector)
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    app = FullscreenApp[None]()
    app.input_poll_interval = 1.0
    driver: Any = _HANGUP_SAFE_LINUX_DRIVER_CLS(app, mouse=False)
    driver._disable_mouse_support = lambda: None
    master, slave = pty.openpty()
    driver.fileno = slave
    try:
        # Suspend/resume starts a new input thread on the same driver.
        for _ in range(2):
            waiting.clear()
            woke.clear()
            driver._key_thread = threading.Thread(target=driver.run_input_thread)
            driver._key_thread.start()
            try:
                assert waiting.wait(2)
            finally:
                driver.disable_input()
            assert not driver._key_thread.is_alive()
            assert woke.is_set(), "input stopped only after the selector timed out"
    finally:
        os.close(slave)
        os.close(master)


def test_pty_nonblocking_stdin_never_makes_stdout_or_stderr_nonblocking() -> None:
    """Reproduces the exact uvloop + Textual LinuxDriver fd-2 O_NONBLOCK bug on a real PTY."""
    master_fd, slave_fd = pty.openpty()
    # Set initial PTY window size to 100x30
    fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))

    child_code = """
import asyncio
import os
import sys
import threading

from fast_agent.ui.console import ensure_blocking_console
from fast_agent.ui.terminal_streams import ensure_blocking_tty_outputs
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.workbench_app import WorkbenchApp

ensure_blocking_tty_outputs()
ensure_blocking_console()

# Simulate uvloop registering a reader on stdin (fd 0), which sets O_NONBLOCK on fd 0's open file description!
os.set_blocking(0, False)

assert os.get_blocking(0) is False, "stdin fd 0 should be non-blocking"
assert os.get_blocking(1) is True, "stdout fd 1 MUST stay blocking after stdin becomes O_NONBLOCK"
assert os.get_blocking(2) is True, "stderr fd 2 MUST stay blocking after stdin becomes O_NONBLOCK"

store = SessionActivityStore()
reducer = ActivityReducer(store)

async def main() -> None:
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")

    async def drive() -> None:
        await asyncio.sleep(0.15)
        reducer.begin_turn("stream stress test", agent_name="dev")
        chunk = "Fast-agent live streaming markdown paragraph with **bold** and `code` tokens. "
        for i in range(300):
            reducer.append_prose(f"[{i}] {chunk}\\n", agent_name="dev")
            if i % 100 == 0:
                await asyncio.sleep(0.01)
        reducer.finalize_prose(agent_name="dev")
        reducer.end_turn()
        await asyncio.sleep(0.12)
        # Verify Textual's WriterThread ('textual-output') is still alive!
        names = [t.name for t in threading.enumerate()]
        assert "textual-output" in names, f"textual-output thread died! Active threads: {names}"
        app._request_exit(None)

    asyncio.create_task(drive())
    await app.run_async()

try:
    import uvloop
    uvloop.run(main())
except ImportError:
    asyncio.run(main())
print("PTY_STRESS_OK", flush=True)
"""

    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        close_fds=True,
        start_new_session=True,
    )
    os.close(slave_fd)

    captured = bytearray()
    resized = False
    deadline = time.monotonic() + 35.0
    try:
        while time.monotonic() < deadline:
            rlist, _, _ = select.select([master_fd], [], [], 0.05)
            if rlist:
                try:
                    data = os.read(master_fd, 65536)
                    if data:
                        captured.extend(data)
                except OSError:
                    break
            if not resized and len(captured) > 8192:
                # Trigger a real SIGWINCH mid-stream!
                fcntl.ioctl(master_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 68, 0, 0))
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGWINCH)
                resized = True
            if proc.poll() is not None:
                # Drain any trailing bytes
                while True:
                    r2, _, _ = select.select([master_fd], [], [], 0.02)
                    if not r2:
                        break
                    try:
                        chunk = os.read(master_fd, 65536)
                        if not chunk:
                            break
                        captured.extend(chunk)
                    except OSError:
                        break
                break
        if proc.poll() is None:
            try:
                proc.wait(timeout=max(2.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        assert proc.poll() is not None, "WorkbenchApp hung under PTY streaming + SIGWINCH!"
        text_out = captured.decode("utf-8", errors="replace")
        assert proc.returncode == 0, f"Child exited {proc.returncode}:\n{text_out[-2000:]}"
        assert "PTY_STRESS_OK" in text_out
        assert "BlockingIOError" not in text_out
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        os.close(master_fd)


@pytest.mark.asyncio
async def test_assistant_prose_inplace_streaming_cursor_and_resize_reflow() -> None:
    """Streaming prose updates PayloadStatic in-place, shows flashing dot only while active, and reflows on resize."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")

    async with app.run_test(size=(110, 32)) as pilot:
        await pilot.pause()
        reducer.begin_turn("explain architecture", agent_name="dev")
        reducer.append_prose("Hello **world**", agent_name="dev")
        await pilot.pause()

        prose_widget = app.query_one(AssistantProseWidget)
        first_payload = prose_widget.query_one(PayloadStatic)
        first_id = id(first_payload)

        # Stream 40 rapid token chunks and assert zero DOM child replacement
        for i in range(40):
            reducer.append_prose(f" token_{i}", agent_name="dev")
        app.sync_from_store()
        await pilot.pause()

        same_payload = prose_widget.query_one(PayloadStatic)
        assert id(same_payload) == first_id, (
            "PayloadStatic should update in-place without remove_children/mount churn"
        )

        # Resize window mid-stream from 110 cols -> 64 cols -> 96 cols and ensure app stays responsive
        await pilot.resize_terminal(64, 24)
        await pilot.pause()
        assert app.size.width == 64

        await pilot.resize_terminal(96, 30)
        await pilot.pause()
        assert app.size.width == 96

        # Finalize prose and verify the streaming cursor dot is stripped from finished text
        reducer.finalize_prose(agent_name="dev")
        reducer.end_turn()
        app.sync_from_store()
        await pilot.pause()

        final_rendered = str(prose_widget.query_one(PayloadStatic).render())
        assert "●" not in final_rendered
        assert "token_39" in final_rendered


def test_authentic_braille_pulse_and_flashing_dot_signatures() -> None:
    """Verify middle-2-row braille spinner framed by vertical bars (`▕...▏`), zero `─` rules, and 1 Hz dot."""
    g = resolve_glyph_set("unicode")
    assert g.conduit_border_left == "▏"
    assert g.conduit_border_right == "▕"
    assert g.braille_pulse_frames[0] == "⠆      "
    assert g.braille_pulse_frames[1] == "⠶      "
    assert g.braille_pulse_frames[2] == "⠰⠆     "
    assert g.braille_pulse_frames[3] == " ⠶     "
    assert g.braille_pulse_frames[-1] == "       "
    # Strictly middle-2-row braille dots only: top row (0x01|0x08) and bottom row (0x40|0x80) are NEVER lit!
    top_bottom_bits = 0x01 | 0x08 | 0x40 | 0x80
    for frame in (*g.braille_pulse_frames, *g.braille_pulse_reverse_frames):
        for ch in frame:
            if ch != " ":
                mask = ord(ch) - 0x2800
                assert mask > 0 and (mask & top_bottom_bits) == 0
    assert g.stream_cursor == "●"

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("check signatures", agent_name="dev")

    # Single-spinner discipline: header bar stays calm (`●`), while phase line owns the framed spinner!
    hdr = render_header_bar(store.world, cols=90, tick=2, glyphs=UNICODE_GLYPHS, no_color=False)
    assert hdr.plain.startswith("● ")

    # Initial upload / TTFT wait (`sending`): conduit sweeps Left -> Right (`▕ ⠶     ▏` at tick=3), zero `─` rules
    ribbon = render_phase_ribbon(
        store.world,
        store.active_turn,
        cols=90,
        tick=3,
        glyphs=UNICODE_GLYPHS,
        no_color=False,
    )
    assert ribbon is not None
    assert "─" not in ribbon.plain
    assert ribbon.plain.startswith("▏ ⠶     ▕ sending · ")
    assert ribbon.plain.endswith("esc to interrupt")

    # Reasoning chunks streaming (`thinking`): upgrades truthfully from `sending` -> `thinking`
    reducer.append_reasoning("analyzing constraints", agent_name="dev")
    ribbon_think = render_phase_ribbon(
        store.world,
        store.active_turn,
        cols=90,
        tick=3,
        glyphs=UNICODE_GLYPHS,
        no_color=False,
    )
    assert ribbon_think is not None
    assert ribbon_think.plain.startswith("▏ ⠶     ▕ thinking · ")

    # Responding (`responding`): conduit sweeps Right -> Left (`▏      ⠰▕` at tick=0 -> `▏     ⠶ ▕` at tick=3)
    reducer.append_prose("streaming back", agent_name="dev")
    ribbon_resp_0 = render_phase_ribbon(
        store.world,
        store.active_turn,
        cols=90,
        tick=0,
        glyphs=UNICODE_GLYPHS,
        no_color=False,
    )
    ribbon_resp_3 = render_phase_ribbon(
        store.world,
        store.active_turn,
        cols=90,
        tick=3,
        glyphs=UNICODE_GLYPHS,
        no_color=False,
    )
    assert ribbon_resp_0 is not None
    assert ribbon_resp_3 is not None
    assert ribbon_resp_0.plain.startswith("▏      ⠰▕ writing · ")
    assert ribbon_resp_3.plain.startswith("▏     ⠶ ▕ writing · ")

    # Running tool operations (`running`): full 4-row volumetric `diffuse_cloud` (`▏⣿⣿⣿⣿⣿⣿⣿▕` at peak)
    reducer.start_tool_call("shell", {"command": "sleep 10"}, tool_use_id="t-1", agent_name="dev")
    cloud_peak = render_phase_ribbon(
        store.world,
        store.active_turn,
        cols=90,
        tick=28,
        glyphs=UNICODE_GLYPHS,
        no_color=False,
    )
    assert cloud_peak is not None
    assert "─" not in cloud_peak.plain
    assert cloud_peak.plain.startswith("▏⣿⣿⣿⣿⣿⣿⣿▕ running · ")
    # Mid-condensation frames in cycle 0 vs cycle 1 take freshly seeded organic paths
    c0 = render_phase_ribbon(
        store.world, store.active_turn, cols=90, tick=10, glyphs=UNICODE_GLYPHS
    )
    c1 = render_phase_ribbon(
        store.world, store.active_turn, cols=90, tick=10 + 59, glyphs=UNICODE_GLYPHS
    )
    assert c0 is not None and c1 is not None
    assert c0.plain[:9] != c1.plain[:9]

    # Pre-tool prose seals its streaming cursor dot as soon as a sandbox cell starts!
    reducer.append_prose("I will generate an image.", agent_name="dev")
    reducer.start_sandbox_cell("tu-img", code="r = await generate_image()", agent_name="dev")
    assert store.active_turn is not None
    pre_prose = [it for it in store.active_turn.items if isinstance(it, AssistantProseItem)][0]
    assert pre_prose.streaming is False and pre_prose.finalized is True

    # Streaming AssistantProseItem has cursor when visible, and NO cursor once finalized
    item_live = AssistantProseItem(
        item_id="p1",
        turn_id="t1",
        markdown_text="Streaming answer",
        plain_text="Streaming answer",
        streaming=True,
        finalized=False,
    )
    parts_live = render_item_parts(item_live, cols=80, glyphs=UNICODE_GLYPHS, no_color=False)
    assert parts_live[0].text.plain.startswith("Streaming answer")
    assert len(parts_live[0].text.plain) == len("Streaming answer") + 1
    assert parts_live[0].text.plain[-1] in ("●", " ")

    item_done = AssistantProseItem(
        item_id="p1",
        turn_id="t1",
        markdown_text="Streaming answer",
        plain_text="Streaming answer",
        streaming=False,
        finalized=True,
    )
    parts_done = render_item_parts(item_done, cols=80, glyphs=UNICODE_GLYPHS, no_color=False)
    assert parts_done[0].text.plain == "Streaming answer"
    assert "●" not in parts_done[0].text.plain

    # Zero 24-bit RGB sequences on pulse/cursor ANSI output
    ansi_lines = export_ansi16_lines([hdr, ribbon, parts_live[0].text], cols=90, no_color=False)
    for ln in ansi_lines:
        assert "38;2;" not in ln and "48;2;" not in ln


@pytest.mark.asyncio
async def test_normal_bracketed_paste_into_composer_and_transcript_never_crashes() -> None:
    """Normal (non-<hc>) Paste events insert cleanly into composer whether focused on input or transcript."""
    from textual import events
    from textual.containers import VerticalScroll

    from fast_agent.ui.live.widgets import LiveComposer

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#live-composer", LiveComposer)
        inp = composer.query_one("#composer-input")

        # 1. Paste directly into focused composer input (must insert EXACTLY once, never doubled!)
        inp.post_message(events.Paste("hello from clipboard"))
        await pilot.pause()
        assert composer.text == "hello from clipboard"

        # 2. Focus transcript scroll and paste — routes into composer without AttributeError or doubling
        composer.set_text("")
        app.query_one("#transcript-scroll", VerticalScroll).focus()
        await pilot.pause()
        app.post_message(events.Paste("pasted while browsing"))
        await pilot.pause()
        assert composer.text == "pasted while browsing"

        # 3. Paste into WorkbenchSheetWidget hosting a TextSheet (must insert EXACTLY once, never TypeError)
        import asyncio

        from fast_agent.ui.live.sheet_host import TextSheet
        from fast_agent.ui.live.sheets import WorkbenchSheetWidget

        sheet_task = asyncio.create_task(app.run_sheet(TextSheet(prompt="Value")))
        await pilot.pause(0.05)
        sheet_widget = app.query_one(WorkbenchSheetWidget)
        sheet_widget.post_message(events.Paste("sheet-val"))
        await pilot.pause(0.05)
        assert sheet_widget.host.sheet._value == "sheet-val"
        await pilot.press("escape")
        await asyncio.wait_for(sheet_task, timeout=2.0)


def test_stream_session_exact_hardware_cursor_and_ptc_inline_image(
    tmp_path: os.PathLike[str],
) -> None:
    """Verify exact (row, col) cursor placement in `--live=stream` and inline PTC image extraction."""
    import base64
    from io import BytesIO
    from types import SimpleNamespace

    from mcp.types import CallToolResult, ImageContent
    from PIL import Image as PILImage

    from fast_agent.ui.live.display_adapter import LiveDisplay
    from fast_agent.ui.live.model import ImageBlockItem
    from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
    from fast_agent.ui.live.stream_session import StreamSession
    from tests.unit.fast_agent.ui.live.test_stream_renderer import RecordingStream, VirtualVT

    vt = VirtualVT(cols=80, rows=24)
    rec = RecordingStream(vt)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    renderer = PrimaryStreamRenderer(rec, cols=80, rows=24, glyph_mode="unicode", no_color=True)

    async def dummy_submit(_t: str) -> int:
        return 0

    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=dummy_submit,
        renderer=renderer,
        output_stream=rec,
        no_color=True,
    )

    # 1. Idle prompt: cursor sits at column 2 right after `❯ ` (NOT floating at col 35 on a hint row!)
    session._redraw(force=True)
    assert vt.cursor_visible is True
    assert vt.col == 2
    assert vt.lines[vt.row].startswith("❯ ")

    # 2. Mid-buffer editing (`▶ hel|lo`): cursor sits at exact edit offset (col 2 + 3 = 5)
    session._buffer = "hello"
    session._cursor = 3
    session._redraw(force=True)
    assert vt.cursor_visible is True
    assert vt.col == 5

    # 3. Running turn with empty draft: cursor hides (`?25l`), and ONLY ONE braille spinner exists!
    session._buffer = ""
    session._cursor = 0
    reducer.begin_turn("make a cat", agent_name="dev")
    reducer.start_sandbox_cell(
        "tu-1", code="r = await generate_image(prompt='cat')", agent_name="dev"
    )
    # Simulate active turn task
    import fast_agent.ui.live.stream_renderer as sr_mod

    fake_task = SimpleNamespace(done=lambda: False)
    session._active_turn_task = fake_task  # type: ignore[assignment]
    orig_tick_fn = sr_mod.current_spinner_tick
    sr_mod.current_spinner_tick = lambda: 2  # frame 2 -> "⣉⣏⣉⣉⣉⣉⣉"
    try:
        session._redraw(force=True)
    finally:
        sr_mod.current_spinner_tick = orig_tick_fn
    assert vt.cursor_visible is False
    screen_text = "\n".join(vt.non_empty_lines())
    assert screen_text.count("▏") == 1 and "· running · 00:" in screen_text, (
        f"Expected exactly 1 diffuse_cloud spinner in the bottom status conduit, got:\n{screen_text}"
    )

    # 4. PTC inner `generate_image` returning ImageContent produces an ImageBlockItem and clean seal!
    img_buf = BytesIO()
    PILImage.new("RGB", (16, 16), color=(240, 140, 40)).save(img_buf, format="PNG")
    png_b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")

    display = LiveDisplay(store, reducer)
    ptc_tx = display.ptc_tool_display("dev")
    ptc_tx.start(
        SimpleNamespace(destination=None, name="generate_image"), None, {"prompt": "cat"}, "c-img"
    )
    ptc_tx.finish(
        "c-img",
        result=CallToolResult(
            content=[ImageContent(type="image", data=png_b64, mimeType="image/png")]
        ),
        timing_ms=120.0,
    )
    reducer.finish_sandbox_cell(
        "tu-1",
        result_text='Script completed in 0.2s (1 call)\nResult:\n[{"type": "image", "mime_type": "image/png", "media_id": "media-1"}]',
        is_error=False,
    )
    img_items = [it for it in store.active_turn.items if isinstance(it, ImageBlockItem)]
    assert len(img_items) == 1
    sbx_cell = [it for it in store.active_turn.items if hasattr(it, "return_preview")][0]
    assert sbx_cell.return_preview == "image attached"


def test_ensure_blocking_tty_outputs_preserves_distinct_stdout_and_stderr_ptys() -> None:
    """When stdout and stderr point to separate PTYs, each must keep its own device."""
    master_out, slave_out = os.openpty()
    master_err, slave_err = os.openpty()

    child_code = r"""
import os
import sys

from fast_agent.ui.terminal_streams import ensure_blocking_tty_outputs

os.set_blocking(1, False)
os.set_blocking(2, False)

tty_out_before = os.ttyname(1)
tty_err_before = os.ttyname(2)
assert tty_out_before != tty_err_before

ensure_blocking_tty_outputs()

assert os.get_blocking(1) is True
assert os.get_blocking(2) is True
assert os.ttyname(1) == tty_out_before
assert os.ttyname(2) == tty_err_before

# Re-running must be idempotent and keep each fd on its own PTY.
ensure_blocking_tty_outputs()
assert os.ttyname(1) == tty_out_before
assert os.ttyname(2) == tty_err_before

sys.stdout.write("PTY_A_STDOUT\n")
sys.stdout.flush()
sys.stderr.write("PTY_B_STDERR\n")
sys.stderr.flush()
"""

    def _drain(master_fd: int) -> str:
        out = bytearray()
        while True:
            rlist, _, _ = select.select([master_fd], [], [], 0.1)
            if not rlist:
                break
            try:
                chunk = os.read(master_fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            out.extend(chunk)
        return out.decode("utf-8", "replace")

    try:
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdin=subprocess.DEVNULL,
            stdout=slave_out,
            stderr=slave_err,
            close_fds=True,
        )
        os.close(slave_out)
        os.close(slave_err)
        slave_out = -1
        slave_err = -1

        rc = proc.wait(timeout=15)
        stdout_text = _drain(master_out)
        stderr_text = _drain(master_err)
        assert rc == 0, f"child exited {rc}\nstdout={stdout_text!r}\nstderr={stderr_text!r}"
    finally:
        for fd in (master_out, master_err, slave_out, slave_err):
            if fd >= 0:
                os.close(fd)

    assert "PTY_A_STDOUT" in stdout_text
    assert "PTY_B_STDERR" not in stdout_text
    assert "PTY_B_STDERR" in stderr_text
    assert "PTY_A_STDOUT" not in stderr_text
