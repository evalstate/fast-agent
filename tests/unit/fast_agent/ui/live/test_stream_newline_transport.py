"""Scrollback composer keys from terminal bytes through dispatch."""

import asyncio
import io

import pytest

from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.stream_session import StreamSession


@pytest.mark.asyncio
@pytest.mark.parametrize("multiline", [False, True])
@pytest.mark.parametrize(
    "key",
    [
        b"\x1b\r",
        b"\x1b\n",
        b"\x1b[13;3u",
        b"\x1b[13;66u",  # Shift+Enter with Caps Lock
        b"\x1b[13;131u",  # Alt+Enter with Num Lock
        b"\x1b[109;197u",  # Ctrl+M with both
        b"\x1b[27;3;13~",
        b"\x1b[13;2u",
        b"\x1b[27;2;13~",
        b"\x1b[109;5u",
        b"\x1b[27;5;109~",
    ],
)
async def test_split_newline_is_one_undoable_edit(multiline: bool, key: bytes) -> None:
    session = StreamSession(
        SessionActivityStore(), initial_multiline=multiline, output_stream=io.StringIO()
    )
    await session._dispatch_input_chunk(b"ab\x1b[D")  # Left between a and b.
    for byte in key:
        await session._dispatch_input_chunk(bytes([byte]))
    assert session.buffer == "a\nb"
    await session._dispatch_input_chunk(b"\x1a")  # Ctrl+Z
    assert session.buffer == "ab"
    assert not session.history


@pytest.mark.asyncio
@pytest.mark.parametrize("multiline", [False, True])
@pytest.mark.parametrize("ctrl_j", [b"\n", b"\x1b[106;5u", b"\x1b[27;5;106~", b"\x1b[106;133u"])
async def test_enter_and_ctrl_j_submit_one_turn(multiline: bool, ctrl_j: bytes) -> None:
    turns: list[str] = []

    async def submit(text: str) -> None:
        turns.append(text)

    keys: asyncio.Queue[bytes | None] = asyncio.Queue()
    session = StreamSession(
        SessionActivityStore(),
        input_queue=keys,
        output_stream=io.StringIO(),
        initial_multiline=multiline,
        submit_turn=submit,
    )
    newline, send = (b"\r", ctrl_j) if multiline else (ctrl_j, b"\r")
    keys.put_nowait(b"one" + newline + b"two" + send)
    keys.put_nowait(None)
    await session.run()
    assert turns == ["one\ntwo"]
    assert not session.buffer


@pytest.mark.asyncio
async def test_lone_escape_dismisses_help_only_after_flush() -> None:
    session = StreamSession(SessionActivityStore(), output_stream=io.StringIO())
    await session._dispatch_input_chunk(b"?\x1b")
    assert session._help_open
    await session._dispatch_input_events(session._parser.flush_pending_escape())
    assert not session._help_open
    assert not session.buffer
