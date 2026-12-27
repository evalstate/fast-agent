"""Exercise the fullscreen input driver, which Textual's pilot normally bypasses."""

from __future__ import annotations

import signal
import socket
from typing import Any

import pytest
from textual.widgets import TextArea

from fast_agent.ui.live.fullscreen import _HANGUP_SAFE_LINUX_DRIVER_CLS
from fast_agent.ui.live.workbench_app import WorkbenchApp


@pytest.mark.asyncio
@pytest.mark.parametrize("multiline", [False, True])
@pytest.mark.parametrize("ctrl_j", [b"\n", b"\x1b[106;5u", b"\x1b[27;5;106~"])
async def test_fullscreen_newline_transport(
    monkeypatch: pytest.MonkeyPatch, multiline: bool, ctrl_j: bytes
) -> None:
    if _HANGUP_SAFE_LINUX_DRIVER_CLS is None:
        pytest.skip("Linux terminal driver unavailable")

    received: list[str] = []

    async def send(text: str, _agent: str) -> None:
        received.append(text)

    app = WorkbenchApp(send_func=send, default_agent="dev")
    async with app.run_test() as pilot:
        if multiline:
            await pilot.press("ctrl+t")
        editor = app.query_one("#composer-input", TextArea)
        with monkeypatch.context() as patch:
            patch.setattr(signal, "signal", lambda *_: None)
            driver: Any = _HANGUP_SAFE_LINUX_DRIVER_CLS(app, mouse=False)
        driver.process_message = app.post_message
        driver._trigger_hangup = lambda: None

        def feed(data: bytes) -> None:
            reader, writer = socket.socketpair()
            with reader, writer:
                driver.fileno = reader.fileno()
                writer.sendall(data)
                writer.shutdown(socket.SHUT_WR)
                driver.run_input_thread()

        feed(
            b"a\x1b\rlegacy\x1b\nb"  # Legacy Alt+Enter with CR or LF
            b"\x1b[27;2;13~c\x1b[27;3;13~d\x1b[27;5;109~e"  # xterm modifyOtherKeys
            b"\x1b[13;2uf\x1b[13;3ug\x1b[109;5uh"  # CSI-u
        )
        feed(b"\r" if multiline else ctrl_j)
        feed(b"\x1b[200~i\r\nj\x1b[201~")
        await pilot.pause()
        expected = "a\nlegacy\nb\nc\nd\ne\nf\ng\nh\ni\nj"
        assert received == []
        assert editor.text == expected

        feed(ctrl_j if multiline else b"\r")
        await pilot.pause()
        assert received == [expected]
        assert editor.text == ""
