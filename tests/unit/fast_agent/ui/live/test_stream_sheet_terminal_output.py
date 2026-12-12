"""Stream sheets write a terminal frame, not text for Rich to interpret."""

import asyncio
import io
from typing import TextIO, cast

import pytest
from rich.console import Console
from rich.file_proxy import FileProxy

from fast_agent.ui.live.command_io import create_queue_sheet
from fast_agent.ui.live.model import QueuedInputMessage, SessionActivityStore
from fast_agent.ui.live.sheet_host import KeyEvent
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer, strip_ansi
from fast_agent.ui.live.stream_session import BRACKETED_PASTE_ON, StreamSession


class _TTY(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("shared_renderer", [False, True])
async def test_queue_footer_stays_on_one_line_while_rich_proxies_the_terminal(
    shared_renderer: bool,
) -> None:
    output = _TTY()
    proxy = cast(
        "TextIO",
        FileProxy(
            Console(file=output, force_terminal=True, color_system="standard", width=76),
            output,
        ),
    )
    store = SessionActivityStore()
    store.queued_inputs.extend(
        [
            QueuedInputMessage("wake", "mcp_wake", None, "Build finished"),
            QueuedInputMessage("user", "user", None, "Check the result"),
        ]
    )
    keys: asyncio.Queue[bytes | None] = asyncio.Queue()
    session = StreamSession(
        store,
        output_stream=proxy,
        input_queue=keys,
        renderer=PrimaryStreamRenderer(proxy, cols=76, rows=36) if shared_renderer else None,
        cols=76,
        rows=36,
        glyph_mode="unicode",
        no_color=False,
    )

    hold = asyncio.create_task(asyncio.Event().wait())
    session.adopt_turn_task(hold)
    running = asyncio.create_task(session.run())
    sheet = asyncio.create_task(session.run_sheet(create_queue_sheet(store)))
    try:
        await asyncio.sleep(0)  # let the queued sheet mount before selecting the wake
        await session.handle_event(KeyEvent("enter"))
        raw = output.getvalue()
        plain = strip_ansi(raw)
        assert "background wakes are read-only" in plain
        assert any("[ ] reorder" in line and "esc close" in line for line in plain.splitlines())
        assert "[?7l" not in plain
        assert BRACKETED_PASTE_ON in raw
    finally:
        await session.handle_event(KeyEvent("escape"))
        await sheet
        hold.cancel()
        keys.put_nowait(None)
        await running
