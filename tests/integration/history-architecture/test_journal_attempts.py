"""Attempt identity must not depend on a provider returning usage, or on ATIF."""

from __future__ import annotations

import asyncio
import errno
import json
import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from fast_agent import trace
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.journal import storage
from fast_agent.session.journal.commands import dispatch
from fast_agent.session.journal.storage import Journal, Paused, Uncertain, read_session
from fast_agent.types import LlmStopReason
from tests.support.journal import scripted_session

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.session.journal.local import Snapshot

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]


@pytest.mark.parametrize("record", [False, True])
async def test_unmetered_timeout_never_receives_the_retry_receipt(
    workspace: Path, record: bool
) -> None:
    output = workspace / "retry.atif.jsonl"
    async with (
        scripted_session(workspace, None) as (live, llm),
        trace.capture_run(output) if record else nullcontext(),
    ):
        sid = live.session_id
        llm.retry_count = 1
        llm.retry_backoff_seconds = 0
        original = llm._apply_prompt_provider_specific
        dispatched = []

        async def respond(*args: Any, **kwargs: Any) -> PromptMessageExtended:
            dispatched.append(tuple(live.view.attempts))
            if len(dispatched) == 1:
                raise TimeoutError("no receipt")
            return await original(*args, **kwargs)

        with patch.object(llm, "_apply_prompt_provider_specific", respond):
            await live.send("try again")
        attempts = live.view.attempts
        first, second = attempts.values()
        assert dispatched == [(first.attempt,), (first.attempt, second.attempt)]
        assert first.origin == second.origin
        assert first.observation == 1 and first.usage is None
        assert second.observation == 2 and second.usage is not None
        usage = (await dispatch(live, "/usage")).text
        assert "context ~12 tokens" in usage
        assert "2 incurred attempts" in usage
        assert "12 known tokens (1 unknown)" in usage
        assert "$0.010000 priced (1 unpriced)" in usage

    if record:
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        (metrics,) = [row["session"]["final_metrics"] for row in rows if "session" in row]
        assert metrics["total_llm_calls"] == 2
        notes = [row.get("event", row).get("extension", {}).get("data", {}) for row in rows]
        assert [n["attempt_id"] for n in notes if n.get("kind") == "session.attempt"] == list(
            attempts
        )

    async with scripted_session(workspace, sid=sid) as (live, llm):
        await live.rewind(1)
        assert live.view.attempts == attempts and not llm.calls
        assert [t.total for t in llm.usage_accumulator.turns] == [12]


async def test_known_and_missing_receipts_stay_in_dispatch_order(workspace: Path) -> None:
    async with scripted_session(workspace, TimeoutError(), None) as (live, llm):
        llm.retry_count = 2
        llm.retry_backoff_seconds = 0
        original = llm._apply_prompt_provider_specific
        admissions = []

        async def respond(*args: Any, **kwargs: Any) -> PromptMessageExtended:
            admissions.append([a.usage is not None for a in live.view.attempts.values()])
            if len(admissions) == 2:
                raise ConnectionError("no receipt")
            return await original(*args, **kwargs)

        with patch.object(llm, "_apply_prompt_provider_specific", respond):
            await live.send("mixed retries")
        assert admissions == [[False], [True, False], [True, False, False]]
        assert [a.usage is not None for a in live.view.attempts.values()] == [True, False, True]
        assert llm.usage_accumulator.summary.total == 24


async def test_no_dispatch_when_retry_ack_is_lost(workspace: Path) -> None:
    acknowledge = Journal._acknowledge

    def lose_ack(writer: Journal, prepared: Snapshot) -> None:
        if len(prepared.view.attempts) == 2:
            raise OSError("lost retry acknowledgement")
        acknowledge(writer, prepared)

    async with scripted_session(workspace, TimeoutError(), None) as (live, llm):
        llm.retry_count = 2
        llm.retry_backoff_seconds = 0
        with patch.object(Journal, "_acknowledge", lose_ack), pytest.raises(Uncertain):
            await live.send("no speculative dispatch")
        assert live.paused and llm.calls == 1
        with pytest.raises(Paused):
            await live.send("blocked")
        published = read_session(workspace / ".fast-agent", live.session_id)
        first, retry = published.view.attempts.values()
        assert first.usage is not None and retry.usage is None
        await live.retry()
        assert live.snapshot == published
        await live.repair()
        assert live.view.attempts == published.view.attempts
        assert llm.calls == 1 and llm.usage_accumulator.summary.total == 12


async def test_cancelled_backoff_has_no_phantom_retry(workspace: Path) -> None:
    async with scripted_session(workspace, TimeoutError(), None) as (live, llm):
        llm.retry_count = 1
        with (
            patch.object(llm, "_wait_before_retry", side_effect=asyncio.CancelledError),
            pytest.raises(asyncio.CancelledError),
        ):
            await live.send("interrupted")
        (first,) = live.view.attempts.values()
        assert llm.calls == 1 and first.usage is not None
        assert live.history.head().cause == "cancelled"


async def test_failed_retry_admission_preserves_first_receipt_on_storage_retry(
    workspace: Path,
) -> None:
    async with scripted_session(workspace, TimeoutError(), None) as (live, llm):
        llm.retry_count = 2
        llm.retry_backoff_seconds = 0
        stage = storage._stage_commit

        def fail_retry(*args, **kwargs):
            if llm.calls:
                raise OSError(errno.EDQUOT, "quota")
            return stage(*args, **kwargs)

        with (
            patch.object(storage, "_stage_commit", fail_retry),
            pytest.raises(OSError, match="quota"),
        ):
            await live.send("one attempt only")
        assert len(live.view.attempts) == llm.calls == 1 and live.paused
        await live.retry()
        first, retry = live.view.attempts.values()
        assert llm.calls == 1 and retry.usage is None and first.attempt != retry.attempt
        await live.repair()
        assert not live.paused and not live.history.head().in_progress


async def test_exhausted_summary_retries_are_unknown_without_replacing_history(
    workspace: Path,
) -> None:
    async with scripted_session(workspace, None, None) as (live, llm):
        await live.send("one")
        await live.send("two")
        before = live.cursor
        llm.retry_count = 2
        llm.retry_backoff_seconds = 0
        with (
            patch.object(llm, "_apply_prompt_provider_specific", side_effect=TimeoutError) as infer,
            pytest.raises(TimeoutError),
        ):
            await live.compact(keep_turns=1)
        assert infer.await_count == 3 and live.cursor == before
        assert [a.usage is not None for a in live.view.attempts.values()] == [
            True,
            True,
            False,
            False,
            False,
        ]
        assert llm.usage_accumulator.summary.total == 24


async def test_summary_overflow_readmits_the_new_generate_call(workspace: Path) -> None:
    class Overflow(Exception):
        status_code = 400

    async with scripted_session(workspace, None, None, None) as (live, llm):
        await live.send("one")
        await live.send("two")
        original = llm._apply_prompt_provider_specific
        admissions = []

        async def respond(*args: Any, **kwargs: Any) -> PromptMessageExtended:
            admissions.append(len(live.view.attempts))
            if len(admissions) == 1:
                raise Overflow("context_length_exceeded")
            return await original(*args, **kwargs)

        with patch.object(llm, "_apply_prompt_provider_specific", respond):
            await live.compact(keep_turns=1)
        assert admissions == [3, 4]
        first, second = list(live.view.attempts.values())[-2:]
        assert first.usage is None and second.usage is not None
        assert first.origin == second.origin


@pytest.mark.parametrize("metered", [False, True])
async def test_provider_local_fallback_is_a_separate_attempt(
    workspace: Path, metered: bool
) -> None:
    async with scripted_session(workspace, None) as (live, llm):
        original = llm._apply_prompt_provider_specific

        async def fallback(*args: Any, **kwargs: Any) -> PromptMessageExtended:
            llm._record_provider_retry(TimeoutError())
            if not metered:
                return Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN)
            return await original(*args, **kwargs)

        with patch.object(llm, "_apply_prompt_provider_specific", fallback):
            await live.send("fallback")
        first, second = live.view.attempts.values()
        assert first.usage is None and (second.usage is not None) is metered
        assert first.origin == second.origin


@pytest.mark.parametrize("reason", [LlmStopReason.SAFETY, LlmStopReason.MAX_TOKENS])
async def test_unsuccessful_reply_is_preserved_but_not_completed(
    workspace: Path, reason: LlmStopReason
) -> None:
    response = Prompt.assistant("partial", stop_reason=reason)
    async with scripted_session(workspace, response) as (live, _):
        sid = live.session_id
        await live.send("question")
    async with scripted_session(workspace, sid=sid) as (live, llm):
        assert live.history.head().cause == "failed"
        assert live.agent.message_history[-1].stop_reason == reason
        assert llm.usage_accumulator.summary.total == 12 and not llm.calls
