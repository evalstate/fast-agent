"""Record, sandbox and real storage failure behavior at runtime."""

from __future__ import annotations

import asyncio
import errno
import os
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fast_agent.session.journal import runtime, storage, turn
from fast_agent.session.journal.storage import Paused
from fast_agent.session.ptc_checkpoint import HelperScope
from tests.support.journal import scripted_session

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal and helper verification"),
]

_DEFINE = "@persist\ndef twice(n: int): return n * 2\n"
_WRITE = 'await store("answer", twice(21))\nawait load("answer")'


async def test_failed_prompt_write_never_dispatches_inference(workspace: Path) -> None:
    async with scripted_session(workspace, _DEFINE, None, _WRITE) as (live, llm):
        await live.send("define helper")
        store = live.agent.ptc_store
        assert store is not None and store.function_state is not None
        before, messages = live.snapshot, list(live.agent.message_history)
        with (
            patch.object(storage, "_stage_commit", side_effect=OSError(errno.ENOSPC, "full")),
            pytest.raises(OSError, match="full"),
        ):
            await live.send("write")
        assert llm.calls == 2 and not store.keys()
        assert live.paused and live.snapshot == before
        assert live.agent.message_history == messages
        await live.retry()
        await live.repair()
        assert llm.calls == 2 and not live.history.head().in_progress


async def test_reseal_recovers_before_explicit_repair(workspace: Path) -> None:
    async with scripted_session(workspace, _DEFINE, None, _WRITE) as (live, llm):
        await live.send("define helper")
        seal = HelperScope.seal

        def fail_on_request(scope: HelperScope, values: str, state: str) -> str | None:
            return None if llm.calls == 3 else seal(scope, values, state)

        with patch.object(HelperScope, "seal", fail_on_request), pytest.raises(Paused):
            await live.send("write")
        await live.retry()
        assert live.history.head().pending == ("call",)
        await live.repair()
        head = live.history.head()
        assert not live.paused
        assert not head.in_progress and not head.pending
        assert [(r.call, r.outcome) for r in head.receipts] == [("call", "unknown")]
        assert llm.calls == 3 and live.agent.ptc_store is not None
        assert not live.agent.ptc_store.keys()


async def test_interrupted_write_can_reseal_and_reopen(workspace: Path) -> None:
    async with scripted_session(workspace, _DEFINE, None, _WRITE) as (live, llm):
        sid = live.session_id
        await live.send("define helper")
        store = live.agent.ptc_store
        assert store is not None
        seal = HelperScope.seal

        def fail_after_write(scope: HelperScope, values: str, state: str) -> str | None:
            return None if "answer" in store.keys() else seal(scope, values, state)

        async def cancel_on_load(key: str) -> None:
            # Cancel the send, not the cell's load(), which Monty could catch.
            sending.cancel()
            await asyncio.Event().wait()

        with (
            patch.object(store, "_load", cancel_on_load),
            patch.object(HelperScope, "seal", fail_after_write),
            pytest.raises(Paused),
        ):
            async with asyncio.timeout(10):
                sending = asyncio.create_task(live.send("write"))
                await sending
        blocked = live.history.head()
        assert blocked.cause == "cancelled" and blocked.root.registry == "unavailable"
        assert [(r.call, r.outcome) for r in blocked.receipts] == [("call", "unknown")]
        await live.retry()
        assert not live.paused
        assert not live.history.head().in_progress and llm.calls == 3
        saved = live.snapshot

    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert live.snapshot == saved and not llm.calls
        results = live.agent.message_history[-1].tool_results
        assert results and results["call"].is_error
        restored = live.agent.ptc_store
        assert restored is not None and restored.function_state is not None
        assert await restored.functions()["load"]("answer") == 42


async def test_failed_navigation_preserves_selection_until_storage_retry(
    workspace: Path,
) -> None:
    async with scripted_session(workspace, None, None) as (live, llm):
        await live.send("base")
        await live.send("other")
        branch = live.cursor.branch
        await live.rewind(2)
        before = live.snapshot
        messages = list(live.agent.message_history)
        with patch.object(storage, "_stage_commit", side_effect=OSError(errno.EDQUOT, "quota")):
            with pytest.raises(OSError, match="quota"):
                await live.switch(branch)
            with pytest.raises(Paused):
                await live.rewind(1)
        assert live.paused and live.snapshot == before
        assert live.agent.message_history == messages and llm.calls == 2
        await live.retry()
        assert live.cursor.branch == branch
        source = live.cursor
        messages = list(live.agent.message_history)
        child = await live.fork()

    async with scripted_session(workspace, sid=child) as (live, llm):
        assert live.history.source == source and not llm.calls
        assert live.agent.message_history == messages


async def test_store_limit_rejects_the_extra_write_before_the_effect(workspace: Path) -> None:
    code = 'await store("first", 1)\nawait store("overflow", 2)'
    async with scripted_session(workspace, code, None) as (live, llm):
        sid = live.session_id
        with patch.object(runtime, "MAX_ENTRIES", 1):
            await live.send("write")
        assert llm.calls == 2 and not live.paused
        results = live.agent.message_history[-2].tool_results
        assert results and results["call"].is_error
    async with scripted_session(workspace, sid=sid) as (live, llm):
        store = live.agent.ptc_store
        assert not llm.calls and store is not None and store.keys() == ("first",)
        assert await store.functions()["load"]("first") == 1


async def test_oversize_prompt_is_rejected_before_dispatch(workspace: Path) -> None:
    async with scripted_session(workspace) as (live, llm):
        before = live.snapshot
        with (
            patch.object(turn, "MAX_PROMPT_BYTES", 4096),
            pytest.raises(ValueError, match="step limit"),
        ):
            await live.send("x" * 4096)
        assert not llm.calls and live.snapshot == before and not live.agent.message_history
