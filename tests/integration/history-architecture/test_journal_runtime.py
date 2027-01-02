"""Real local execution: partial batches, admission and failed summaries."""

from __future__ import annotations

import asyncio
import errno
import json
import os
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL
from fast_agent.history.compaction import CompactionError, CompactionSkipped
from fast_agent.mcp.helpers.content_helpers import tool_result_text_for_llm
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.journal import storage, turn
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.storage import Journal, Stopped
from fast_agent.types import LlmStopReason
from tests.support.journal import request, scripted_session

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]

_WRITE = 'await store("answer", 42)\nawait load("answer")'


async def test_parallel_cancellation_retains_returned_calls_and_mutation_order(
    workspace: Path,
) -> None:
    batch = request(last="0", second='await store("answer", 43)\n43', first=_WRITE)
    async with scripted_session(workspace, batch) as (live, llm):
        sid = live.session_id
        first_done, second_done = asyncio.Event(), asyncio.Event()
        execute = live.agent._execute_mcp_planned_tool_call

        async def order(call: Any, **kwargs: Any):
            if call.correlation_id == "last":
                await asyncio.Event().wait()
            if call.correlation_id == "second":
                await first_done.wait()
            return await execute(call, **kwargs)

        async def presented(call: Any, *args: Any, **kwargs: Any) -> None:
            (first_done if call.correlation_id == "first" else second_done).set()

        with (
            patch.object(live.agent, "_execute_mcp_planned_tool_call", order),
            patch.object(live.agent, "_planned_tool_result_display_request", presented),
        ):
            async with asyncio.timeout(10), asyncio.TaskGroup() as group:
                task = group.create_task(live.send("parallel"))
                await second_done.wait()
                task.cancel()
        assert task.cancelled() and llm.calls == 1

    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert not llm.calls
        head = live.history.head()
        assert head.cause == "cancelled"
        assert [(r.call, r.outcome, r.order) for r in head.receipts] == [
            ("last", "unknown", None),
            ("second", "completed", 2),
            ("first", "completed", 1),
        ]
        results = live.agent.message_history[-1].tool_results
        assert results and results["last"].is_error
        assert tool_result_text_for_llm(results["first"]).strip().endswith("42")
        assert tool_result_text_for_llm(results["second"]).strip().endswith("43")
        store = live.agent.ptc_store
        assert store is not None and await store.functions()["load"]("answer") == 43


@pytest.mark.parametrize("unsupported", [True, False])
async def test_no_false_execution_claims(workspace: Path, unsupported: bool) -> None:
    reply = request(call=_WRITE)
    if unsupported:
        assert reply.tool_calls
        reply.tool_calls["call"].params.name = "not_local"
    async with scripted_session(workspace, reply) as (live, llm):
        with patch.object(live.agent, "run_tools", side_effect=RuntimeError("lost")) as invoke:
            if unsupported:
                with pytest.raises(ValueError, match="local sandbox"):
                    await live.send("write")
                invoke.assert_not_called()
            else:
                await live.send("write")
                invoke.assert_awaited_once()
        assert llm.calls == 1
        head = live.history.head()
        assert head.cause == "failed" and not head.pending
        assert head.receipts[0].outcome == ("skipped" if unsupported else "unknown")
        results = live.agent.message_history[-1].tool_results
        assert results and results["call"].is_error


async def test_failed_result_publication_retries_bytes_never_tools_or_inference(
    workspace: Path,
) -> None:
    async with scripted_session(workspace, _WRITE) as (live, llm):
        sid = live.session_id
        stage = storage._stage_commit

        def fail_after_tool(*args, **kwargs):
            store = live.agent.ptc_store
            assert store is not None
            if "answer" in store.keys():
                raise OSError(errno.ENOSPC, "full")
            return stage(*args, **kwargs)

        with patch.object(storage, "_stage_commit", fail_after_tool):
            with pytest.raises(OSError, match="full"):
                await live.send("write")
        assert llm.calls == 1 and live.paused
        assert live.history.head().pending == ("call",)
        await live.retry()
        await live.repair()
        assert llm.calls == 1 and not live.paused
    async with scripted_session(workspace, sid=sid) as (live, llm):
        head = live.history.head()
        assert head.cause == "cancelled"
        assert any(
            r.outcome == "completed"
            for rev in live.history.revisions.values()
            for r in rev.receipts
        )
        store = live.agent.ptc_store
        assert store is not None and await store.functions()["load"]("answer") == 42
        assert live.agent.message_history[-1].tool_results and not llm.calls


async def test_oversize_reply_closes_at_admitted_input(workspace: Path) -> None:
    huge = Prompt.assistant("x" * 16384, stop_reason=LlmStopReason.END_TURN)
    async with scripted_session(workspace, huge) as (live, llm):
        sid = live.session_id
        with patch.object(turn, "MAX_REPLY_BYTES", 8192):
            with pytest.raises(ValueError, match="step limit"):
                await live.send("short")
        assert not live.paused and llm.calls == 1
        assert live.history.head().cause == "failed"
    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert [m.first_text() for m in live.agent.message_history] == ["short"]
        assert not llm.calls and len(llm.usage_accumulator.turns) == 1


@pytest.mark.parametrize("malformed", [False, True])
async def test_interrupted_render_validates_the_committed_reply(
    workspace: Path,
    malformed: bool,
) -> None:
    reply = Prompt.assistant("bad", stop_reason=LlmStopReason.TOOL_USE) if malformed else None
    async with scripted_session(workspace, reply) as (live, llm):
        sid = live.session_id
        step = live.agent._tool_runner_llm_step

        async def render(*args: Any, **kwargs: Any) -> PromptMessageExtended:
            await step(*args, **kwargs)
            raise asyncio.CancelledError

        with patch.object(live.agent, "_tool_runner_llm_step", render):
            with pytest.raises(asyncio.CancelledError):
                await live.send("reply")
        assert llm.calls == 1
    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert not llm.calls and live.history.head().cause == "cancelled"
        expected = ["reply"] if malformed else ["reply", "done"]
        assert [m.first_text() for m in live.agent.message_history] == expected
        assert len(llm.usage_accumulator.turns) == 1


async def test_preflight_and_summary_failure_account_for_real_attempts_only(
    workspace: Path,
) -> None:
    async with scripted_session(workspace, None, None, _WRITE, None) as (live, llm):
        sid = live.session_id
        before = live.snapshot
        with pytest.raises(CompactionSkipped):
            await live.compact()
        assert not llm.calls and live.snapshot == before
        await live.send("one")
        await live.send("two")
        saved = live.cursor
        with pytest.raises(CompactionError, match="tool use"):
            await live.compact()
        assert llm.calls == 3 and len(live.view.attempts) == 3 and live.cursor == saved
        with patch.object(turn, "encode_messages", side_effect=ValueError("codec failure")):
            with pytest.raises(ValueError, match="codec failure"):
                await live.compact()
        assert llm.calls == 4 and not live.paused and live.cursor == saved
        assert [m.first_text() for m in live.agent.message_history] == [
            "one",
            "done",
            "two",
            "done",
        ]
    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert not llm.calls and live.cursor == saved and len(live.view.attempts) == 4
        assert len(llm.usage_accumulator.turns) == 4


async def test_rejected_write_cannot_be_retried_or_used(workspace: Path) -> None:
    async with scripted_session(workspace, None) as (live, llm):
        with patch.object(Journal, "commit", side_effect=Conflict("rejected")):
            with pytest.raises(Conflict, match="rejected"):
                await live.send("not admitted")
        with pytest.raises(Stopped):
            await live.retry()
        with pytest.raises(Stopped):
            await live.send("blocked")
        assert live.paused and not llm.calls
        await live.abort()


async def test_failed_presentation_does_not_replace_real_results(workspace: Path) -> None:
    batch = request(one="41", two="42")
    async with scripted_session(workspace, batch) as (live, llm):
        sid = live.session_id
        with patch.object(
            live.agent, "_planned_tool_result_display_request", side_effect=RuntimeError("display")
        ):
            await live.send("run")
        assert llm.calls == 1

    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert not llm.calls
        head = live.history.head()
        assert head.cause == "failed"
        assert [r.outcome for r in head.receipts] == ["completed", "completed"]
        results = live.agent.message_history[-1].tool_results
        assert results and all(not result.is_error for result in results.values())
        assert tool_result_text_for_llm(results["one"]).strip().endswith("41")
        assert tool_result_text_for_llm(results["two"]).strip().endswith("42")


async def test_explicit_compaction_respects_current_prompt(workspace: Path) -> None:
    async with scripted_session(workspace, None, None, None) as (live, llm):
        context = live.agent.context
        assert context is not None and context.config is not None
        settings = context.config.compaction
        settings.prompt = "Retain all file names."
        settings.keep_turns = 2
        await live.send("one")
        await live.send("two")
        await live.compact(keep_turns=1)
        assert llm.calls == 3 and settings.keep_turns == 2
        channels = live.agent.message_history[0].channels
        assert channels
        block = channels[FAST_AGENT_COMPACTION_CHANNEL][0]
        assert block.type == "text"
        assert json.loads(block.text)["prompt"] == settings.prompt
        sid = live.session_id
        after = llm.usage_accumulator.current_context_tokens
        assert after is not None and after > llm.usage_accumulator.turns[-1].total

    async with scripted_session(workspace, sid=sid) as (_, resumed):
        # The compactor's own inference is spend, not the selected context.
        assert resumed.usage_accumulator.current_context_tokens == after
        assert len(resumed.usage_accumulator.turns) == 3


@pytest.mark.parametrize("limit", [0, 1])
async def test_provider_continuation_counts_once_without_an_extra_input(
    workspace: Path,
    limit: int,
) -> None:
    reply = Prompt.assistant("first", stop_reason=LlmStopReason.CONTINUE)
    async with scripted_session(workspace, reply, None) as (live, llm):
        sid = live.session_id
        with patch("fast_agent.agents.tool_runner.DEFAULT_MAX_ITERATIONS", limit):
            result = await live.send("one")
        assert result.stop_reason == (
            LlmStopReason.END_TURN if limit else LlmStopReason.MAX_ITERATIONS
        )
        assert llm.calls == limit + 1
    async with scripted_session(workspace, sid=sid) as (live, llm):
        head = live.history.head()
        assert head.cause == ("completed" if limit else "failed")
        assert not head.in_progress and not llm.calls
        assert len(live.view.attempts) == limit + 1
        expected = ["one", "first", "done"] if limit else ["one", "first"]
        assert [m.first_text() for m in live.agent.message_history] == expected
        assert await live.rewind(1) == "one"
        assert not live.agent.message_history
