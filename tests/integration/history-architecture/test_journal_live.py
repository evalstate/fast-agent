"""Journal chat through the real Live input parser and renderer, without a TTY."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from functools import partial
from io import StringIO
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fast_agent.mcp.prompt import Prompt
from fast_agent.session.journal.host import JournalHost
from fast_agent.session.journal.records import Origin
from fast_agent.ui.live import journal
from fast_agent.ui.live.journal import _JournalStream
from fast_agent.ui.live.model import QueuedInputMessage
from fast_agent.ui.live.stream_renderer import strip_ansi
from tests.support.journal import scripted_session

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from fast_agent.session.journal.records import Cursor
    from fast_agent.session.journal.runtime import LocalSession

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]

_APPROVE = "\x1b[B\r"  # Down, Enter; Cancel is the default.
_HC_PASTE = '\x1b[200~<hc from="peer">hello</hc>\x1b[201~'


class Terminal:
    def __init__(self, live: LocalSession) -> None:
        self.keys: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.output = StringIO()
        self.stream = _JournalStream(live, input_queue=self.keys, output_stream=self.output)
        self.task: asyncio.Task[str | None]

    @property
    def display(self) -> str:
        return strip_ansi(self.output.getvalue())

    async def type(self, text: str, *, sheet: bool = False) -> None:
        self.keys.put_nowait(text.encode())
        while not self.keys.empty():
            await asyncio.sleep(0)
        if sheet:
            while not (self.stream._active_sheet and self.stream._active_sheet.is_armed()):
                await asyncio.sleep(0.01)
        else:
            await self.idle()

    async def idle(self) -> None:
        while self.stream.is_turn_active:
            await asyncio.sleep(0.001)


@asynccontextmanager
async def terminal(live: LocalSession) -> AsyncGenerator[Terminal]:
    term = Terminal(live)
    async with asyncio.timeout(10), asyncio.TaskGroup() as group:
        term.task = group.create_task(term.stream.run())
        yield term
        if not term.task.done():
            term.keys.put_nowait(None)


async def test_public_adapter_eof_finishes_turn_on_host_lease(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys: asyncio.Queue[bytes | None] = asyncio.Queue()
    keys.put_nowait(b"hello journal\r")
    keys.put_nowait(None)
    output = StringIO()
    factory = partial(_JournalStream, input_queue=keys, output_stream=output)
    monkeypatch.setattr(journal, "_JournalStream", factory)

    host = JournalHost(workspace / ".fast-agent", workspace, "passthrough")
    async with asyncio.timeout(10), host.session() as live:
        await journal.run_live(live)
        selected = live.cursor

    pinned = await asyncio.to_thread(host.read, live.session_id)
    assert pinned.cursor == selected
    messages = await asyncio.to_thread(pinned.messages)
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[-1].first_text() in strip_ansi(output.getvalue())


async def test_eof_before_confirmation_does_not_hang_or_navigate(workspace: Path) -> None:
    async with scripted_session(workspace, None) as (live, llm):
        await live.send("A")
        selected = live.cursor
        async with terminal(live) as term:
            term.keys.put_nowait(b"/history rewind 1\r")
            term.keys.put_nowait(None)
            done, _ = await asyncio.wait({term.task}, timeout=2)
            assert done and term.task.result() == "ctrl_d"
            assert live.cursor == selected and llm.calls == 1


async def test_edit_rewind_preview_switch_and_reply(workspace: Path) -> None:
    async with (
        scripted_session(workspace, Prompt.assistant("actual reply"), None) as (live, llm),
        terminal(live) as term,
    ):
        await term.type("first prompt\r")
        assert "actual reply" in term.display and "coder · b1" in term.display
        original = live.cursor
        await term.type("/history rewind 1\r", sheet=True)
        assert live.cursor == original
        await term.type(_APPROVE)
        assert live.cursor.branch == "b2" and "coder · b2" in term.display
        assert term.stream.get_buffer() == "first prompt"
        assert llm.calls == 1 and not live.history.turns()

        await term.type("\x03")  # Drop the draft, not the selection.
        await term.type("/history branches\r")
        await term.type("/history branch show b1\r")
        await term.type("/history branch switch b1\r", sheet=True)
        assert "Switch to b1" in term.display and "sandbox" in term.display
        await term.type("\r")
        assert live.cursor.branch == "b2" and llm.calls == 1

        await term.type("/history branch switch b1\r", sheet=True)
        await term.type(_APPROVE)
        assert live.cursor.tip == original.tip and live.cursor.branch == "b1"
        assert llm.calls == 1
        await term.type("next prompt\r")
        assert len(live.history.turns()) == 2 and llm.calls == 2
        await term.type("/exit\r")
        assert await term.task == "command_exit"


@pytest.mark.parametrize("command", ["/history branch switch b1", "/history rewind 1"])
async def test_confirmation_pins_generation_even_after_a_round_trip(
    workspace: Path, command: str
) -> None:
    async with scripted_session(workspace, None, None) as (live, llm):
        await live.send("A")
        await live.send("B")
        await live.rewind(2)
        async with terminal(live) as term:
            await term.type(command + "\r", sheet=True)
            await live.switch("b1")
            await live.switch("b2")
            latest = live.cursor
            await term.type(_APPROVE)
            assert "stale picker" in term.display
            assert live.cursor == latest and len(live.history.tips) == 2
            assert not term.stream.get_buffer() and llm.calls == 2


async def test_return_previews_pending_but_only_explicit_delivery_sends(workspace: Path) -> None:
    async with scripted_session(workspace, None, Prompt.assistant("wake reply")) as (live, llm):
        await live.send("start")
        await live.park(Origin.at(live.cursor, "work"), "item", "untrusted content")
        await live.rewind(1)
        async with terminal(live) as term:
            await term.type("/history branch switch b1\r", sheet=True)
            assert "1 pending" in term.display
            await term.type(_APPROVE)
            await term.type("/pending\r")
            assert llm.calls == 1 and live.pending() == ("item",)
            assert "untrusted content" not in term.display
            await term.type("/deliver item\r")
            assert llm.calls == 2 and not live.pending()
            assert "wake reply" in term.display and len(live.history.turns()) == 1


async def test_busy_enter_and_paste_cannot_send_or_replace_a_draft(workspace: Path) -> None:
    async with scripted_session(workspace, None) as (live, llm), terminal(live) as term:
        await term.type("original\r")
        # Two submissions in one terminal read. The second is not a post-rewind turn.
        await term.type("/history rewind 1\runsent\r", sheet=True)
        assert "replace unsent draft" in term.display
        await term.type("\r")
        assert term.stream.get_buffer() == "unsent" and live.cursor.branch == "b1"
        await term.type(_HC_PASTE + "\r")
        assert term.stream.get_buffer() == "unsent" and llm.calls == 1

        await term.type("\x1b[A\r", sheet=True)  # Recall rewind over a draft.
        assert term.stream.get_buffer() == "unsent"
        parked = QueuedInputMessage("pending", "user", None, "do not deliver")
        term.stream.reducer.enqueue_input(parked)
        await term.type(_APPROVE)
        assert term.stream.get_buffer() == "original" and live.cursor.branch == "b2"
        assert term.stream.store.queued_inputs == [parked] and llm.calls == 1
        await term.type("\x1a")  # Ctrl+Z can undo draft replacement, not checkout.
        assert term.stream.get_buffer() == "unsent" and live.cursor.branch == "b2"


async def test_hc_burst_cannot_confirm_rewind_or_send_its_draft(workspace: Path) -> None:
    async with scripted_session(workspace, None, None) as (live, llm), terminal(live) as term:
        await term.type("original\r")
        original = live.cursor
        burst = _HC_PASTE * 2 + "\r\r"  # Both reports arrive before either trailing CR.
        await term.type("/history rewind 1\r", sheet=True)
        # Highlight Rewind, receive both reports, then move back to Cancel and accept.
        await term.type("\x1b[B" + burst + "\x1b[A\r")
        assert live.cursor == original

        await term.type("/history rewind 1\r", sheet=True)
        await term.type(_APPROVE)
        await term.type(burst)
        assert live.cursor.branch == "b2" and not live.history.turns()
        assert term.stream.get_buffer() == "original" and llm.calls == 1
        await term.type(" edited\r")
        assert live.agent.message_history[0].first_text() == "original edited" and llm.calls == 2


async def test_delayed_hc_enter_cannot_send_an_edited_draft(workspace: Path) -> None:
    async with scripted_session(workspace, None) as (live, llm), terminal(live) as term:
        await term.type("draft!" + _HC_PASTE)
        await asyncio.sleep(1.05)  # Beyond Live's ordinary trailing-Enter window.
        await term.type("\x7f?\r")  # Editing remains available before the delayed CR.
        assert term.stream.get_buffer() == "draft?" and not llm.calls
        await term.type("\r")
        assert live.agent.message_history[0].first_text() == "draft?" and llm.calls == 1


async def test_draft_typed_during_checkout_survives(workspace: Path) -> None:
    async with scripted_session(workspace, None) as (live, llm), terminal(live) as term:
        await term.type("original\r")
        rewind = live.rewind
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed(number: int, *, expected: Cursor | None = None) -> str:
            started.set()
            await release.wait()
            return await rewind(number, expected=expected)

        with patch.object(live, "rewind", delayed):
            await term.type("/history rewind 1\r", sheet=True)
            term.keys.put_nowait(_APPROVE.encode())
            await started.wait()
            term.keys.put_nowait(b"new draft\r")
            while not term.keys.empty():
                await asyncio.sleep(0)
            release.set()
            await term.idle()
        assert live.cursor.branch == "b2" and llm.calls == 1
        assert term.stream.get_buffer() == "new draft"


async def test_cancel_turn_reject_unknown_command_and_exit(workspace: Path) -> None:
    async with scripted_session(workspace) as (live, llm), terminal(live) as term:
        started = asyncio.Event()

        async def blocked(text: str) -> None:
            started.set()
            await asyncio.Event().wait()

        with patch.object(live, "send", blocked):
            term.keys.put_nowait(b"request\r")
            await started.wait()
            await term.type("/history rewind 1\r\x03")
        assert term.stream.get_buffer() == "/history rewind 1"
        assert not term.stream.store.queued_inputs and "Interrupted" in term.display
        await term.type("\x03/clear\r")
        assert "Journal error" in term.display and not llm.calls
        await term.type("\x04")
        assert await term.task == "ctrl_d"
