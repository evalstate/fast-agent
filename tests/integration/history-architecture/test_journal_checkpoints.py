"""Checkpointed local sessions must behave like a full replay, without replaying effects."""

from __future__ import annotations

import os
import shutil
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fast_agent.constants import DEFAULT_PTC_OUTPUT_BYTE_LIMIT
from fast_agent.ptc.runtime import ProgrammaticToolRuntime
from fast_agent.session.journal import local, wire
from tests.support.journal import scripted_session

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import AsyncMock


pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal and helper verification"),
]

_DEFINE = '@persist\ndef twice(n: int): return n * 2\nawait store("seed", 21)'
_OVERSIZED = DEFAULT_PTC_OUTPUT_BYTE_LIMIT + 1
_DROP = f'await forget_helper("twice")\n"x" * {_OVERSIZED}'
_USE = f'await store("answer", twice(await load("seed")))\n"y" * {_OVERSIZED}'


def _assert_recovery(home: Path, expected: local.Snapshot, *, skipped: int) -> None:
    with patch.object(wire, "decode", wraps=wire.decode) as decode:
        assert local.read_session(home, expected.manifest.session_id) == expected
        assert decode.call_count == expected.view.sequence - skipped
        decode.reset_mock()
        assert local.recover(expected.path, use_checkpoint=False) == expected
        assert decode.call_count == expected.view.sequence


@patch.object(
    ProgrammaticToolRuntime, "execute", autospec=True, side_effect=ProgrammaticToolRuntime.execute
)
async def test_checkpoint_and_tail_restore_branches_without_execution(
    execute: AsyncMock, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("fast_agent.session.journal.checkpoint.MIN_COMMITS", 1)
    home = workspace / ".fast-agent"
    async with scripted_session(workspace, _DEFINE, None, _DROP, None, None) as (live, llm):
        sid = live.session_id
        await live.send("define")
        await live.send("drop")
        await live.compact(keep_turns=1)
        compacted = list(live.agent.message_history)
        assert await live.rewind(2) == "drop"
        assert live.show("b1").registry == "absent"
        assert live.show("b2").registry == "sealed"
        assert (llm.calls, execute.await_count) == (5, 2)
        prefix = live.snapshot

    _assert_recovery(home, prefix, skipped=prefix.view.sequence)
    async with scripted_session(workspace, _USE, None, sid=sid) as (live, llm):
        assert live.snapshot == prefix
        assert live.cursor.branch == "b2"
        store = live.agent.ptc_store
        assert store is not None and store.keys() == ("seed",)
        assert [t.cost_usd for t in llm.usage_accumulator.turns] == [0.01] * 5
        assert (llm.calls, execute.await_count) == (0, 2)

        await live.send("use")
        assert await store.functions()["load"]("answer") == 42
        # The first oversized output is on the other branch, but its handle stays reserved.
        assert store.keys() == ("seed", "answer", "truncated_output_2")
        assert (llm.calls, execute.await_count) == (2, 3)
        tail = live.snapshot
        await live.abort()  # Leave the published tail beyond the last clean close.

    _assert_recovery(home, tail, skipped=prefix.view.sequence)
    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert live.snapshot == tail
        store = live.agent.ptc_store
        assert store is not None and await store.functions()["load"]("answer") == 42
        await live.switch(live.show("b1"))
        assert live.agent.message_history == compacted
        assert store.function_state is None and "truncated_output_1" in store.keys()
        await live.switch("b2")
        assert [t.cost_usd for t in llm.usage_accumulator.turns] == [0.01] * 7
        source = live.cursor
        child = await live.fork()
        assert (llm.calls, execute.await_count) == (0, 3)
        refreshed = live.snapshot

    _assert_recovery(home, refreshed, skipped=refreshed.view.sequence)
    shutil.rmtree(refreshed.path)
    async with scripted_session(workspace, sid=child) as (live, llm):
        assert live.snapshot == local.recover(live.snapshot.path, use_checkpoint=False)
        assert live.history.source == source and len(live.branches()) == 1
        assert not llm.usage_accumulator.turns
        store = live.agent.ptc_store
        assert store is not None and store.function_state is not None
        assert await store.functions()["load"]("answer") == 42
        assert (llm.calls, execute.await_count) == (0, 3)


async def test_only_the_helper_key_can_authorize_a_registry(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("fast_agent.session.journal.checkpoint.MIN_COMMITS", 1)
    state = workspace / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    async with scripted_session(workspace, _DEFINE, None) as (live, _):
        await live.send("define")
        sid = live.session_id

    # Losing a cache key costs a replay, not the helper.
    (state / "fast-agent" / "journal-checkpoint.key").unlink()
    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert live.snapshot.cached_sequence == 0
        assert live.agent.ptc_store and live.agent.ptc_store.function_state is not None
        assert llm.calls == 0
    # Conversely a valid, rebuilt projection never authorizes helper installation.
    (state / "fast-agent" / "ptc-checkpoint.key").unlink()
    _assert_recovery(workspace / ".fast-agent", live.snapshot, skipped=live.view.sequence)
    with pytest.raises(ValueError, match="unverified session helpers"):
        async with scripted_session(workspace, sid=sid):
            pytest.fail("checkpoint activated an unverified helper")
