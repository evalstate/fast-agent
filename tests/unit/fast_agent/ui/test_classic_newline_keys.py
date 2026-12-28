"""Exercise actual terminal input through both classic prompt_toolkit consumers."""

import asyncio

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from fast_agent.ui.prompt import input as prompt_input
from fast_agent.ui.prompt.keybindings import create_keybindings
from fast_agent.ui.prompt.turn_input import TurnInputReader

# Guard against hangs, allowing for prompt_toolkit task cleanup after submission on busy CI.
_PROMPT_TIMEOUT = 5


@pytest.mark.asyncio
@pytest.mark.parametrize("multiline", [False, True])
@pytest.mark.parametrize(
    ("alias", "ctrl_j"),
    [
        (b"\x1b\r", b"\n"),
        (b"\x1b\n", b"\n"),
        (b"\x1b[13;66u", b"\x1b[106;133u"),  # Caps / Num Lock
        (b"\x1b[13;131u", b"\x1b[106;69u"),
        (b"\x1b[109;197u", b"\x1b[106;197u"),  # Both locks
        (b"\x1b[13;2u", b"\x1b[106;5u"),
        (b"\x1b[13;3u", b"\x1b[106;5u"),
        (b"\x1b[109;5u", b"\x1b[106;5u"),
        (b"\x1b[27;2;13~", b"\x1b[27;5;106~"),
        (b"\x1b[27;3;13~", b"\x1b[27;5;106~"),
        (b"\x1b[27;5;109~", b"\x1b[27;5;106~"),
    ],
)
async def test_classic_newline_and_submission(
    monkeypatch, multiline: bool, alias: bytes, ctrl_j: bytes
) -> None:
    monkeypatch.setattr(prompt_input, "in_multiline_mode", multiline)
    newline, submit = (b"\r", ctrl_j) if multiline else (ctrl_j, b"\r")
    keys = b"first" + alias + b"second" + newline + b"third" + submit
    expected = "first\nsecond\nthird"

    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput(), key_bindings=create_keybindings())
        pipe.send_bytes(keys)
        assert await asyncio.wait_for(prompt.prompt_async(), timeout=_PROMPT_TIMEOUT) == expected

    with create_pipe_input() as pipe:
        reader = TurnInputReader(
            input=pipe, multiline=multiline, on_cancel=lambda: pytest.fail("unexpected cancel")
        )
        # A terminal can split an escape sequence across reads.
        for byte in keys:
            pipe.send_bytes(bytes([byte]))
            reader._readable()
        reader.flush()
        assert reader.take_messages() == [expected]
        assert reader.draft_text == ""


@pytest.mark.asyncio
async def test_bracketed_paste_keeps_literal_modified_keys(monkeypatch) -> None:
    monkeypatch.setattr(prompt_input, "in_multiline_mode", False)
    text = "literal \x1b[13;2u and \x1b[27;3;13~"
    keys = f"\x1b[200~{text}\x1b[201~\r"
    with create_pipe_input() as pipe:
        prompt = PromptSession(input=pipe, output=DummyOutput(), key_bindings=create_keybindings())
        pipe.send_text(keys)
        assert await asyncio.wait_for(prompt.prompt_async(), timeout=_PROMPT_TIMEOUT) == text
    with create_pipe_input() as pipe:
        reader = TurnInputReader(input=pipe)
        pipe.send_text(keys)
        assert reader.take_messages() == [text]
