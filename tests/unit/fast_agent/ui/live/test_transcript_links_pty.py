"""OSC 8 links leave the Linux workbench PTY and its input under app control."""

from __future__ import annotations

import errno
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
from contextlib import suppress
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux fullscreen PTY driver")

# Run only the workbench, not the CLI, a resumed session, or a provider. Report
# input effects over a separate pipe. The end marker uses the driver's output
# queue to separate any in-flight rendering from the normal terminal teardown.
PROBE = r"""
import fcntl
import json
import os
import sys
import termios
import webbrowser

from textual.widgets import TextArea
from textual.widgets.text_area import Selection

from fast_agent.ui.live import workbench_app
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer

fcntl.ioctl(0, termios.TIOCSCTTY)  # Only this isolated child session owns the PTY.
events_fd = int(sys.argv[1])

def emit(name, **data):
    os.write(events_fd, (json.dumps({"name": name, **data}) + "\n").encode())

def denied_open(url, *args, **kwargs):
    emit("open", url=url)
    return False

webbrowser.open = webbrowser.open_new = webbrowser.open_new_tab = denied_open
workbench_app.copy_text_pure = lambda *args, **kwargs: False

class Probe(workbench_app.WorkbenchApp):
    open_url = staticmethod(denied_open)

    def snapshot(self, name, **data):
        editor = self.query_one("#composer-input", TextArea)
        emit(name, draft=editor.text, cursor=editor.cursor_location,
             selection=editor.selection, focused=editor.has_focus,
             scroll=self.query_one("#transcript-scroll").scroll_y, **data)

    def on_ready(self):
        editor = self.query_one("#composer-input", TextArea)
        editor.selection = Selection((0, 5), (0, 10))
        self.call_after_refresh(self.snapshot, "ready")

    def on_click(self, event):
        if event.style.link and not self.screen.get_selected_text():
            self.call_after_refresh(
                self.snapshot, "click", link=event.style.link,
                cell=(event.screen_x + 1, event.screen_y + 1), button=event.button,
            )

    def _scroll_transcript_by(self, delta):
        result = super()._scroll_transcript_by(delta)
        if result:
            self.call_after_refresh(self.snapshot, "wheel")
        return result

    def on_text_area_changed(self, event):
        if event.text_area.id == "composer-input" and "pasted" in event.text_area.text:
            self.call_after_refresh(self.snapshot, "paste")

    def on_text_selected(self, event):
        if selected := self.screen.get_selected_text():
            self.call_after_refresh(self.snapshot, "drag", selected=selected)

    def _submit_text_direct(self, raw_text):
        self._driver.write("\x1b]777;probe:end\x1b\\")
        emit("submit", text=raw_text)

    def _enqueue_or_run(self, raw_text):
        emit("queue", text=raw_text)

store = SessionActivityStore()
reducer = ActivityReducer(store)
for index in range(12):
    reducer.begin_turn(f"Scroll control {index}")
    reducer.finalize_prose("[OPEN PROBE](https://example.invalid/probe)")
    reducer.end_turn()
Probe(store=store, reducer=reducer, initial_draft="left draft right").run()
"""

END_OF_INPUT = b"\x1b]777;probe:end\x1b\\"
URL = "https://example.invalid/probe"
# The fixture puts the link at column one on its own visual line. Resolve the
# row in the rendered frame, rather than assuming a workbench layout.
RENDERED_LINK = re.compile(
    rb"\x1b\[(\d+);1H(?:(?!\x1b\[\d+;\d+H).)*?"
    rb"\x1b\]8;[^;\x1b]*;https://example\.invalid/probe(?:\x1b\\|\x07)"
    rb"(?:\x1b\[[\d;]*m)*OPEN PROBE(?:\x1b\[[\d;]*m)*\x1b\]8;;(?:\x1b\\|\x07)"
)


def test_transcript_link_click_keeps_linux_pty_input_working(tmp_path: Path) -> None:
    import termios

    script = tmp_path / "probe.py"
    script.write_text(PROBE, encoding="utf-8")
    screen = bytearray()
    events: list[dict] = []
    pending = b""
    master, slave = os.openpty()
    read_events, write_events = os.pipe()
    proc: subprocess.Popen | None = None

    try:
        termios.tcsetwinsize(slave, (26, 90))
        original_attrs = termios.tcgetattr(slave)
        proc = subprocess.Popen(
            [sys.executable, str(script), str(write_events)],
            cwd=tmp_path,
            env={
                "HOME": str(tmp_path),
                "PATH": str(tmp_path),
                "LANG": "C.UTF-8",
                "TERM": "xterm-256color",
            },
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
            pass_fds=(write_events,),
        )
    finally:
        os.close(slave)
        os.close(write_events)
        if proc is None:
            os.close(master)
            os.close(read_events)

    readers = {master, read_events}

    def wait_until(predicate, checkpoint):
        nonlocal pending
        deadline = time.monotonic() + 10
        while not predicate():
            remaining = deadline - time.monotonic()
            if not readers or remaining <= 0:
                pytest.fail(f"Missing {checkpoint}; events={events}; tail={bytes(screen[-800:])!r}")
            for fd in select.select(list(readers), [], [], remaining)[0]:
                try:
                    chunk = os.read(fd, 65536)
                except OSError as exc:
                    if fd != master or exc.errno != errno.EIO:
                        raise
                    chunk = b""  # Linux PTY EOF.
                if not chunk:
                    readers.remove(fd)
                elif fd == master:
                    screen.extend(chunk)
                else:
                    *lines, pending = (pending + chunk).split(b"\n")
                    parsed = [json.loads(line) for line in lines]
                    events.extend(parsed)
                    assert not any(e["name"] in ("open", "queue") for e in parsed), parsed

    def event(name):
        wait_until(lambda: any(record["name"] == name for record in events), name)
        return next(record for record in events if record["name"] == name)

    def link_row(start=0):
        wait_until(lambda: RENDERED_LINK.search(screen, start), "rendered OSC 8 link")
        return int(RENDERED_LINK.findall(screen, start)[-1])

    def assert_editor(state, text, start, end):
        assert state["draft"] == text
        assert state["focused"] is True
        assert state["cursor"] == end
        assert state["selection"] == [start, end]

    try:
        draft = "left draft right"
        ready = event("ready")
        assert_editor(ready, draft, [0, 5], [0, 10])
        assert ready["scroll"] > 0
        row = link_row()
        os.write(master, f"\x1b[<0;2;{row}M\x1b[<0;2;{row}m".encode())
        click = event("click")
        assert (click["link"], click["cell"], click["button"]) == (URL, [2, row], 1)
        assert_editor(click, draft, [0, 5], [0, 10])
        assert click["scroll"] == ready["scroll"]

        before_wheel = len(screen)
        os.write(master, f"\x1b[<64;2;{row}M".encode())
        wheel = event("wheel")
        assert wheel["scroll"] < click["scroll"]
        assert_editor(wheel, draft, [0, 5], [0, 10])

        os.write(master, b"\x1b[200~pasted\nline\x1b[201~")
        pasted = "left pasted\nline right"
        assert_editor(event("paste"), pasted, [1, 4], [1, 4])

        # Drag across the visible link; select text rather than opening it.
        row = link_row(before_wheel)
        os.write(master, f"\x1b[<0;1;{row}M\x1b[<32;4;{row}M\x1b[<0;4;{row}m".encode())
        drag = event("drag")
        assert drag["selected"] == "OPEN"
        assert_editor(drag, pasted, [1, 4], [1, 4])
        assert not any(e["name"] == "submit" for e in events)

        # A deliberate Enter serves as a positive control for the submit spy.
        os.write(master, b"\r")
        assert event("submit")["text"] == pasted
        wait_until(lambda: END_OF_INPUT in screen, "post-input driver output")
        os.write(master, b"\x04")  # Ctrl+D on the now-empty composer.
        wait_until(lambda: not readers, "PTY shutdown")
        assert proc.wait(timeout=5) == 0
        assert [e["text"] for e in events if e["name"] == "submit"] == [pasted]

        # The driver may repeat an enable/disable, but must not disable live
        # modes (or re-enable them during teardown).
        running, _, teardown = screen.partition(END_OF_INPUT)
        dec_mode = re.compile(rb"\x1b\[\?([\d;]+)([hl])")
        for mode in (25, 1000, 1002, 1004, 1006, 1049, 2004):
            on, off = (b"l", b"h") if mode == 25 else (b"h", b"l")
            number = str(mode).encode()
            assert {
                verb for modes, verb in dec_mode.findall(running) if number in modes.split(b";")
            } == {on}, mode
            assert {
                verb for modes, verb in dec_mode.findall(teardown) if number in modes.split(b";")
            } == {off}, mode
        keyboard = re.compile(rb"\x1b\[([>=<])[\d;]*u")
        assert keyboard.findall(running) == [b">"]
        assert keyboard.findall(teardown) == [b"<"]
        assert termios.tcgetattr(master) == original_attrs
    finally:
        if proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        os.close(master)
        os.close(read_events)
