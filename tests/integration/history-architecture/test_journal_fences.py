"""Faults between local dispatch, journal publication and live-state installation."""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.session.journal import storage
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.sandbox import SandboxImage
from fast_agent.session.journal.storage import Journal, Paused, Stopped, Uncertain, read_session
from fast_agent.session.ptc_checkpoint import HelperScope
from tests.support.journal import scripted_session as _session

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from unittest.mock import AsyncMock

    from fast_agent.session.journal.local import Snapshot
    from fast_agent.session.journal.runtime import LocalSession

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal and helper verification"),
]

_WRITE = 'await store("answer", 42)\nawait load("answer")'
_DEFINE = "@persist\ndef twice(n: int): return n * 2\n"


@pytest.fixture
def dispatch() -> Iterator[AsyncMock]:
    with patch.object(McpAgent, "run_tools", autospec=True, side_effect=McpAgent.run_tools) as spy:
        yield spy


def _spend(live: LocalSession, calls: int, tools: int, *, unknown: int = 0) -> None:
    usage = live.agent.usage_accumulator
    assert usage is not None
    assert [turn.cost_usd for turn in usage.turns] == [0.01] * calls
    assert usage.summary.provider_attempts == calls and usage.summary.total == 12 * calls
    assert usage.summary.tool_calls == tools
    assert [a.usage is not None for a in live.view.attempts.values()] == (
        [True] * calls + [False] * unknown
    )


async def _assert_answer(live: LocalSession) -> None:
    store = live.agent.ptc_store
    assert store is not None and await store.functions()["load"]("answer") == 42


async def test_failed_seal_preserves_pending_request_for_explicit_repair(
    workspace: Path, dispatch: AsyncMock
) -> None:
    async with _session(workspace, _DEFINE, None, _WRITE) as (live, llm):
        sid = live.session_id
        await live.send("define helper")
        store = live.agent.ptc_store
        assert store is not None and store.function_state is not None
        helpers = store.function_state
        seal = HelperScope.seal

        def fail_on_request(scope: HelperScope, values: str, state: str) -> str | None:
            # The prompt must seal normally. Fail only after the tool request arrives.
            return None if llm.calls == 3 else seal(scope, values, state)

        with patch.object(HelperScope, "seal", fail_on_request), pytest.raises(Paused):
            await live.send("write")
        blocked = live.history.head()
        assert live.paused and blocked.root.registry == "unavailable"
        assert blocked.in_progress and blocked.pending == ("call",)
        dispatch.assert_awaited_once()
        with pytest.raises(Paused):
            await live.repair()

        await live.retry()
        pending = live.history.head()
        assert not live.paused and pending.in_progress and pending.turn == blocked.turn
        assert pending.pending == blocked.pending and not pending.receipts
        assert pending.root.messages == blocked.root.messages
        assert live.agent.ptc_store is not None and live.agent.ptc_store.function_state == helpers
        calls = live.agent.message_history[-1].tool_calls
        assert calls and calls["call"].params.arguments == {"code": _WRITE}
        with pytest.raises(Conflict, match="repair"):
            await live.send("do not continue")
        await live.repair()
        closed = live.history.head()
        assert not closed.in_progress and not closed.pending
        assert [(r.call, r.outcome) for r in closed.receipts] == [("call", "unknown")]
        assert llm.calls == 3

    async with _session(workspace, sid=sid) as (live, llm):
        assert live.history.head() == closed and llm.calls == 0
        results = live.agent.message_history[-1].tool_results
        assert results and results["call"].is_error
        store = live.agent.ptc_store
        assert store is not None and store.function_state == helpers and not store.keys()
        _spend(live, 3, 2)
        dispatch.assert_awaited_once()


async def test_lost_tool_result_ack_retries_same_work_without_execution(
    workspace: Path, dispatch: AsyncMock
) -> None:
    acknowledge = Journal._acknowledge

    def lose_result_ack(writer: Journal, prepared: Snapshot) -> None:
        if prepared.view.agents["coder"].head().receipts:
            raise OSError("lost tool result acknowledgement")
        acknowledge(writer, prepared)

    async with _session(workspace, _WRITE) as (live, llm):
        sid = live.session_id
        with patch.object(Journal, "_acknowledge", lose_result_ack), pytest.raises(Uncertain):
            await live.send("write")
        assert live.paused and live.history.head().pending == ("call",)
        published = read_session(workspace / ".fast-agent", sid)
        head = published.view.agents["coder"].head()
        assert [(r.call, r.outcome) for r in head.receipts] == [("call", "completed")]
        with pytest.raises(Paused):
            await live.send("blocked")
        await live.retry()
        assert not live.paused and live.snapshot == published
        assert live.history.head().in_progress and not live.history.head().pending
        results = live.agent.message_history[-1].tool_results
        assert results and not results["call"].is_error
        await _assert_answer(live)
        _spend(live, 1, 1, unknown=1)
        await live.repair()
        assert llm.calls == 1
        repaired = live.snapshot

    async with _session(workspace, sid=sid) as (live, llm):
        assert live.snapshot == repaired and llm.calls == 0
        assert not live.history.head().in_progress and not live.history.head().receipts
        assert live.agent.message_history[-1].tool_results == results
        await _assert_answer(live)
        _spend(live, 1, 1, unknown=1)
        dispatch.assert_awaited_once()


async def test_install_failure_retries_acknowledged_selection(
    workspace: Path, dispatch: AsyncMock
) -> None:
    async with _session(workspace, _WRITE, None) as (live, llm):
        await live.send("write")
        target, messages = live.cursor, list(live.agent.message_history)
        await live.rewind(1)
        with (
            patch.object(SandboxImage, "install", side_effect=OSError("install failed")),
            pytest.raises(OSError, match="install failed"),
        ):
            await live.switch(target.branch)
        assert live.paused and live.cursor.tip == target.tip
        published = read_session(workspace / ".fast-agent", live.session_id)
        assert published == live.snapshot
        with pytest.raises(Paused):
            await live.send("blocked")
        await live.retry()
        assert not live.paused and live.snapshot == published
        assert live.agent.message_history == messages and llm.calls == 2
        await _assert_answer(live)
        _spend(live, 2, 1)
        dispatch.assert_awaited_once()


async def test_cancel_during_rewind_publishes_and_installs_before_propagating(
    workspace: Path,
) -> None:
    async with _session(workspace, None, _WRITE, None) as (live, llm):
        sid = live.session_id
        await live.send("base")
        base, messages = live.cursor.tip, list(live.agent.message_history)
        await live.send("write")
        loop = asyncio.get_running_loop()
        acknowledge = Journal._acknowledge

        def cancel_at_publication(writer: Journal, prepared: Snapshot) -> None:
            # The worker has replaced the manifest but not yet acknowledged the selection.
            loop.call_soon_threadsafe(task.cancel)
            acknowledge(writer, prepared)

        with patch.object(Journal, "_acknowledge", cancel_at_publication):
            task = asyncio.create_task(live.rewind(2))
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not live.paused and live.cursor.tip == base
        assert live.agent.message_history == messages and llm.calls == 3
        assert live.agent.ptc_store is not None and not live.agent.ptc_store.keys()
        _spend(live, 3, 1)
        selected = live.cursor

    async with _session(workspace, sid=sid) as (live, llm):
        assert live.cursor == selected and live.agent.message_history == messages
        assert llm.calls == 0
        _spend(live, 3, 1)


@pytest.mark.parametrize("cancel", [True, False], ids=["cancel", "lost-ack"])
async def test_interrupted_fork_leaves_published_child_discoverable(
    workspace: Path, cancel: bool
) -> None:
    async with _session(workspace, None) as (parent, llm):
        await parent.send("base")
        source, messages = parent.cursor, list(parent.agent.message_history)
        loop = asyncio.get_running_loop()
        acknowledge = Journal._acknowledge

        def interrupt_child(writer: Journal, prepared: Snapshot) -> None:
            if not cancel:
                raise OSError("lost child acknowledgement")
            loop.call_soon_threadsafe(task.cancel)
            acknowledge(writer, prepared)

        with patch.object(Journal, "_acknowledge", interrupt_child):
            task = asyncio.create_task(parent.fork())
            with pytest.raises(asyncio.CancelledError if cancel else Uncertain):
                await task
        sid = parent.last_fork_id
        assert sid is not None and sid != parent.session_id
        assert parent.cursor == source and not parent.paused and llm.calls == 1
        _spend(parent, 1, 0)

    async with _session(workspace, sid=sid) as (child, llm):
        assert child.history.source == source and child.agent.message_history == messages
        assert llm.calls == 0 and not child.view.attempts
        usage = child.agent.usage_accumulator
        assert usage is not None and not usage.turns


async def test_cancel_during_request_publication_skips_dispatch(
    workspace: Path, dispatch: AsyncMock
) -> None:
    async with _session(workspace, _WRITE) as (live, llm):
        sid = live.session_id
        loop = asyncio.get_running_loop()
        acknowledge = Journal._acknowledge

        def cancel_on_request(writer: Journal, prepared: Snapshot) -> None:
            if prepared.view.agents["coder"].head().pending:
                loop.call_soon_threadsafe(task.cancel)
            acknowledge(writer, prepared)

        with patch.object(Journal, "_acknowledge", cancel_on_request):
            task = asyncio.create_task(live.send("write"))
            with pytest.raises(asyncio.CancelledError):
                await task
        closed = live.history.head()
        assert not live.paused and llm.calls == 1
        assert closed.cause == "cancelled" and not closed.in_progress and not closed.pending
        assert [(r.call, r.outcome) for r in closed.receipts] == [("call", "skipped")]

    async with _session(workspace, sid=sid) as (live, llm):
        assert live.history.head() == closed and llm.calls == 0
        results = live.agent.message_history[-1].tool_results
        assert results and results["call"].is_error
        assert live.agent.ptc_store is not None and not live.agent.ptc_store.keys()
        dispatch.assert_not_called()


@pytest.mark.parametrize("cancel", [False, True], ids=["send-error", "cancel"])
async def test_failed_close_preserves_send_error_or_cancellation(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    def full(staging: Path, data: bytes) -> Path:
        raise OSError("disk full")

    original: BaseException | None = None
    with pytest.raises(asyncio.CancelledError if cancel else OSError) as caught:
        async with _session(workspace) as (live, llm):
            # Keep the disk full through the final drain of the failed prompt.
            monkeypatch.setattr(storage, "_stage", full)
            try:
                await live.send("write")
            except OSError as exc:
                assert live.paused and llm.calls == 0
                if cancel:
                    original = asyncio.CancelledError("cancel pending retry")
                    raise original from exc
                original = exc
                raise
    assert caught.value is original
    notes = getattr(caught.value, "__notes__", ())
    assert isinstance(caught.value.__cause__, Stopped) or any("unresolved" in n for n in notes)


async def test_abort_discards_unpublished_prompt(workspace: Path) -> None:
    async with _session(workspace) as (live, llm):
        sid, before = live.session_id, live.snapshot
        with (
            patch.object(storage, "_stage", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            await live.send("discard me")
        assert live.paused and llm.calls == 0
        await live.abort()
        with pytest.raises(Stopped):
            await live.retry()

    async with _session(workspace, sid=sid) as (live, llm):
        assert live.snapshot == before and not live.agent.message_history
        assert llm.calls == 0
