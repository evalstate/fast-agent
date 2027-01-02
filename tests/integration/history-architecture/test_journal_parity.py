"""Differential coverage of real local tool turns, compaction and continuation."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from contextlib import closing
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from fast_agent.agents.tool_runner import ToolRunner
from fast_agent.config import CompactionSettings
from fast_agent.constants import (
    FAST_AGENT_COMPACTION_CHANNEL,
    FAST_AGENT_TIMING,
    FAST_AGENT_TOOL_TIMING,
    FAST_AGENT_USAGE,
)
from fast_agent.history.compaction import (
    compact_conversation,
    is_compaction_message,
    should_auto_compact,
)
from fast_agent.history.turns import typed_turn_starts
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc.runtime import ProgrammaticToolRuntime
from fast_agent.ptc.session_helpers import HELPER_NOTICE_META, HELPERS_META
from fast_agent.session import SessionHydrator
from fast_agent.session.session_manager import SessionManager
from fast_agent.types import LlmStopReason
from tests.support.journal import request, scripted_session
from tests.support.journal import scripted_agent as _agent

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import AsyncMock

    from fast_agent.agents.mcp_agent import McpAgent


pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal and helper verification"),
]

_A = 'await store("a", (1, b"tagged"))'
_TWICE = "@persist\ndef twice(n: int): return n * 2\n"
_REPLACE = 'await forget("a")\nawait store("b", 4)'
_FAILED_EDIT = (
    "@persist\ndef twice(n: int): return n * 3\n"
    + _REPLACE
    + '\nraise ValueError("failed after writing")'
)
_C = 'await store("c", (await load("a"), await helpers()))'
_D = 'await store("d", twice(await load("b")))\nawait load("d")'


type _Snapshot = tuple[list[dict[str, Any]], str, str | None]


def _without_clocks(data: dict[str, Any]) -> dict[str, Any]:
    # A compaction channel embeds the summary response, including its own channels.
    for field in ("compacted_at", "start_time", "end_time", "duration_ms", "timing_ms"):
        if field in data:
            data[field] = "<time>"
    for name, blocks in (data.get("channels") or {}).items():
        if name in (
            FAST_AGENT_TIMING,
            FAST_AGENT_TOOL_TIMING,
            FAST_AGENT_USAGE,
            FAST_AGENT_COMPACTION_CHANNEL,
        ):
            for block in blocks:
                block["text"] = json.loads(block["text"], object_hook=_without_clocks)
    return data


def _snapshot(agent: McpAgent, *, differential: bool = False) -> _Snapshot:
    store = agent.ptc_store
    assert store is not None
    messages = [m.model_dump(mode="json") for m in agent.message_history]
    if differential:
        # Helper epochs are minted afresh at restore. Preserve their identity relationships.
        epochs: dict[int, int] = {}
        for message in messages:
            message["timestamp"] = message["timestamp"] is not None
            _without_clocks(message)
            for block in message["content"]:
                meta = block["meta"] or {}
                if HELPER_NOTICE_META in meta:
                    meta[HELPER_NOTICE_META] = epochs.setdefault(
                        meta[HELPER_NOTICE_META], len(epochs)
                    )
            for result in (message["tool_results"] or {}).values():
                helpers = result["meta"][HELPERS_META]
                helpers["epoch"] = epochs.setdefault(helpers["epoch"], len(epochs))
                header = result["content"][0]
                header["text"] = re.sub(
                    r"^(Script (?:completed|failed) in )\d+\.\d+s", r"\1<time>", header["text"]
                )
    return messages, store.to_state(), store.function_state


def _assert_spend(agent: McpAgent, attempts: int, tools: int) -> None:
    usage = agent.usage_accumulator
    assert usage is not None
    assert usage.summary.provider_attempts == attempts
    assert usage.summary.total == 12 * attempts
    assert usage.summary.tool_calls == tools
    assert [t.cost_usd for t in usage.turns] == [0.01] * attempts


async def _application_saves(home: Path, workspace: Path) -> dict[str, _Snapshot]:
    def manager() -> SessionManager:
        return SessionManager(cwd=workspace, home_override=home, respect_env_override=False)

    expected = {}
    with closing(manager()) as first:
        session = first.create_session()
        async with _agent(_TWICE + _A, None, _FAILED_EDIT, None, None) as (agent, llm):
            for prompt in ("A", "B"):
                reply = await ToolRunner(agent=agent, messages=[Prompt.user(prompt)]).until_done()
                assert reply.first_text() == "done"
                assert await session.save_history(agent, checkpoint=True)
                expected[prompt] = _snapshot(agent, differential=True)
            results = agent.message_history[-2].tool_results
            assert results and results["call"].is_error
            assert agent.ptc_store is not None and agent.ptc_store.keys() == ("b",)
            assert await agent.ptc_store.functions()["load"]("b") == 4
            await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
            assert is_compaction_message(agent.message_history[0])
            assert await session.save_history(agent, checkpoint=True)
            _assert_spend(agent, 5, 2)
            assert llm.calls == 5
            compacted = _snapshot(agent)
            expected["compact"] = _snapshot(agent, differential=True)

    with closing(manager()) as second:
        resumed = second.load_session(session.session_id)
        assert resumed is not None
        async with _agent(_D, None) as (agent, llm):
            result = await SessionHydrator().hydrate_session(
                session=resumed, agents={"coder": agent}, fallback_agent_name="coder"
            )
            assert not result.warnings
            assert _snapshot(agent) == compacted
            reply = await ToolRunner(agent=agent, messages=[Prompt.user("D")]).until_done()
            assert reply.first_text() == "done"
            assert llm.calls == 2
            assert agent.ptc_store is not None
            assert await agent.ptc_store.functions()["load"]("d") == 8
            assert await resumed.save_history(agent, checkpoint=True)
            expected["D"] = _snapshot(agent, differential=True)
    return expected


async def test_local_session_matches_application_saves_through_compaction_and_resume(
    workspace: Path,
) -> None:
    from fast_agent.session.journal.runtime import LocalSession

    home = workspace / ".fast-agent"
    expected = await _application_saves(home, workspace)
    async with (
        _agent(_TWICE + _A, None, _FAILED_EDIT, None, None) as (agent, llm),
        LocalSession.create(home, agent, workspace=workspace) as live,
    ):
        sid = live.session_id
        for prompt in ("A", "B"):
            assert (await live.send(prompt)).first_text() == "done"
            assert _snapshot(agent, differential=True) == expected[prompt]
        await live.compact(keep_turns=1)
        compacted_tokens = llm.usage_accumulator.current_context_tokens
        assert compacted_tokens is not None and compacted_tokens > 12
        assert _snapshot(agent, differential=True) == expected["compact"]
        compacted = _snapshot(agent)
        assert llm.calls == 5
        _assert_spend(agent, 5, 2)

    async with (
        _agent(_D, None) as (agent, llm),
        LocalSession.open(home, sid, agent, workspace=workspace) as live,
    ):
        assert _snapshot(agent) == compacted
        assert llm.usage_accumulator.current_context_tokens == compacted_tokens
        # The ledger retains the spend from A and the summary, even after compaction.
        _assert_spend(agent, 5, 2)
        assert (await live.send("D")).first_text() == "done"
        assert _snapshot(agent, differential=True) == expected["D"]
        await live.rewind(2)
        assert _snapshot(agent, differential=True) == expected["A"]
        assert llm.calls == 2
        assert len(live.view.attempts) == 7
        _assert_spend(agent, 7, 3)
        # Only the last measurement on A counts, not the seven charges.
        usage = llm.usage_accumulator
        usage.set_context_window_size(80)
        assert usage.current_context_tokens == 12
        assert not should_auto_compact(usage, CompactionSettings(auto=True))


@patch.object(
    ProgrammaticToolRuntime, "execute", autospec=True, side_effect=ProgrammaticToolRuntime.execute
)
async def test_rewind_exit_and_switch_restore_branches_without_execution(
    execute: AsyncMock, workspace: Path
) -> None:
    from fast_agent.session.journal.runtime import LocalSession

    home = workspace / ".fast-agent"
    home.mkdir()
    async with (
        _agent(_A, None, _TWICE + _REPLACE, None) as (agent, llm),
        LocalSession.create(home, agent, workspace=workspace) as live,
    ):
        sid = live.session_id
        await live.send("A")
        a = _snapshot(agent)
        await live.send("B")
        assert agent.ptc_store is not None and agent.ptc_store.keys() == ("b",)
        assert agent.ptc_store.function_state is not None
        ab = _snapshot(agent)
        assert (llm.calls, execute.await_count) == (4, 2)

    async with (
        _agent() as (agent, llm),
        LocalSession.open(home, sid, agent, workspace=workspace) as live,
    ):
        assert _snapshot(agent) == ab
        await live.rewind(2)
        assert _snapshot(agent) == a
        assert (llm.calls, execute.await_count) == (0, 2)
        _assert_spend(agent, 4, 2)

    # Exit immediately after rewind: no new prompt to accidentally persist selection.
    async with (
        _agent(_C, None, _D, None) as (agent, llm),
        LocalSession.open(home, sid, agent, workspace=workspace) as live,
    ):
        assert live.view.cursor("coder").branch == "b2"
        assert _snapshot(agent) == a
        await live.send("C")
        assert agent.ptc_store is not None and agent.ptc_store.keys() == ("a", "c")
        assert await agent.ptc_store.functions()["load"]("c") == ((1, b"tagged"), {})
        assert agent.ptc_store.function_state is None
        ac = _snapshot(agent)
        await live.switch("b1")
        assert _snapshot(agent) == ab
        assert (llm.calls, execute.await_count) == (2, 3)
        _assert_spend(agent, 6, 3)

        await live.send("D")
        history = agent.message_history
        assert [history[i].first_text() for i in typed_turn_starts(history)] == ["A", "B", "D"]
        assert agent.ptc_store.keys() == ("b", "d")
        assert await agent.ptc_store.functions()["load"]("d") == 8
        abd = _snapshot(agent)
        await live.switch("b2")
        assert _snapshot(agent) == ac
        assert (llm.calls, execute.await_count) == (4, 4)

    async with (
        _agent() as (agent, llm),
        LocalSession.open(home, sid, agent, workspace=workspace) as live,
    ):
        assert _snapshot(agent) == ac
        await live.switch("b1")
        assert _snapshot(agent) == abd
        assert (llm.calls, execute.await_count) == (0, 4)
        attempts = live.view.attempts.values()
        assert Counter(a.origin.branch for a in attempts) == {"b1": 6, "b2": 2}
        assert all(a.usage is not None for a in attempts)
        _assert_spend(agent, 8, 4)


@pytest.mark.parametrize("reason", [LlmStopReason.END_TURN, LlmStopReason.CANCELLED])
async def test_terminal_reply_with_partial_calls_is_not_a_dispatch(
    workspace: Path,
    reason: LlmStopReason,
) -> None:
    def terminal():
        return request(call=_A).model_copy(update={"stop_reason": reason})

    async with _agent(terminal()) as (agent, _):
        await ToolRunner(agent=agent, messages=[Prompt.user("terminal")]).until_done()
        expected = _snapshot(agent, differential=True)
    async with scripted_session(workspace, terminal()) as (live, llm):
        sid = live.session_id
        with patch.object(live.agent, "run_tools") as dispatch:
            reply = await live.send("terminal")
            dispatch.assert_not_called()
        assert reply.stop_reason == reason and llm.calls == 1
        assert _snapshot(live.agent, differential=True) == expected
        head = live.history.head()
        assert head.cause == ("cancelled" if reason == LlmStopReason.CANCELLED else "completed")
        assert not head.pending and not head.receipts
    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert not llm.calls and _snapshot(live.agent, differential=True) == expected
