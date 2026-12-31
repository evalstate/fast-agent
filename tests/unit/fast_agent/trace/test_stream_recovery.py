"""Recover OpenAI Chat usage from a live ATIF journal without a completed stream."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING

import atif
import pytest
from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument
from openai.types.chat import ChatCompletionChunk

from fast_agent.context import Context
from fast_agent.llm.provider.openai.llm_generic import GenericLLM
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.trace_export_common import message_usage_report
from fast_agent.trace import capture_run
from fast_agent.trace.writer import journal_path
from fast_agent.types import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable
    from pathlib import Path

    from atif.v2 import Step, TrajectoryWithSteps

    from fast_agent.types import PromptMessageExtended

pytestmark = pytest.mark.asyncio


def _chunk(*, text: str | None = None, tokens: int | None = None) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "same-provider-id-on-every-attempt",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": text, "role": "assistant"},
                    "finish_reason": "stop",
                }
            ]
            if text is not None
            else [],
            "usage": {
                "prompt_tokens": tokens,
                "completion_tokens": 3,
                "total_tokens": tokens + 3,
            }
            if tokens is not None
            else None,
        }
    )


def _llm(
    monkeypatch: pytest.MonkeyPatch,
    stream: Callable[[int], AsyncIterator[ChatCompletionChunk]],
    provider: type[OpenAILLM] = OpenAILLM,
) -> OpenAILLM:
    attempts = 0

    async def create(**_kwargs: object) -> AsyncIterator[ChatCompletionChunk]:
        nonlocal attempts
        attempts += 1
        return stream(attempts)

    @asynccontextmanager
    async def client() -> AsyncGenerator[SimpleNamespace]:
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    llm = provider(context=Context(), model="test-model")
    monkeypatch.setattr(llm, "_openai_client", client)
    llm._runtime_context_window_probed = True
    llm.retry_count = 1
    llm.retry_backoff_seconds = 0
    return llm


async def _generate(llm: OpenAILLM) -> PromptMessageExtended:
    return await llm.generate([Prompt.user("hello")], RequestParams(streaming_timeout=0.25))


def _recover(output: Path) -> TrajectoryWithSteps:
    assert not output.exists()
    prefix = journal_path(output).read_bytes()
    assert not atif.validate_bytes(prefix)
    events = atif.loads(prefix)
    assert isinstance(events, AtifEventsDocument)
    (run,) = atif.consolidate(events).trajectories
    return run


def _published(output: Path) -> TrajectoryWithSteps:
    assert not atif.validate(output)
    document = atif.load(output)
    assert isinstance(document, AtifTrajectoriesDocument)
    (run,) = document.trajectories
    return run


def _attempts(run: TrajectoryWithSteps) -> list[Step]:
    return [step for step in run.steps if step.source == "agent"]


def _usage(step: Step, tokens: int | None) -> str:
    assert step.extensions is not None
    assert step.extensions["ai.fast-agent"]["usage_status"] == (
        "unknown" if tokens is None else "reported"
    )
    assert step.metrics is not None
    assert step.metrics.input_tokens == tokens
    assert step.metrics.output_tokens == (None if tokens is None else 3)
    assert step.metrics.response_id
    return step.metrics.response_id


def _timed_out(step: Step, tokens: int | None) -> str:
    assert step.error is not None
    assert step.error.code == "stream_idle"
    assert step.stop_reason == "timed_out"
    assert not step.content
    return _usage(step, tokens)


@pytest.mark.parametrize("first_tokens", [77, None])
async def test_stream_retry_retains_the_received_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first_tokens: int | None
) -> None:
    first_waiting, second_started, finish_retry = (asyncio.Event() for _ in range(3))

    async def stream(attempt: int) -> AsyncIterator[ChatCompletionChunk]:
        if attempt == 1:
            yield _chunk(text="discard this")
            if first_tokens is not None:
                yield _chunk(tokens=first_tokens)
            first_waiting.set()
            await asyncio.Event().wait()
        else:
            assert attempt == 2
            second_started.set()
            await finish_retry.wait()
            yield _chunk(text="answer")
            yield _chunk(tokens=11)

    output = tmp_path / "retry.atif.jsonl"
    llm = _llm(monkeypatch, stream)
    async with capture_run(output), asyncio.timeout(5), asyncio.TaskGroup() as group:
        reply_task = group.create_task(_generate(llm))
        await first_waiting.wait()
        (streaming,) = _attempts(_recover(output))
        first_id = _usage(streaming, first_tokens)
        assert streaming.stop_reason is None

        await second_started.wait()
        recovered = _recover(output)
        failed, pending = _attempts(recovered)
        assert _timed_out(failed, first_tokens) == first_id
        second_id = _usage(pending, None)
        assert second_id != first_id
        assert pending.stop_reason is None and pending.error is None
        assert recovered.trajectory.final_metrics is not None
        assert recovered.trajectory.final_metrics.total_input_tokens == first_tokens
        finish_retry.set()

    assert reply_task.result().first_text() == "answer"
    report = message_usage_report(reply_task.result())
    assert report is not None
    assert [turn.prompt.total for turn in report.provider_attempts] == (
        [77, 11] if first_tokens is not None else [11]
    )
    published = _published(output)
    failed, succeeded = _attempts(published)
    assert _timed_out(failed, first_tokens) == first_id
    assert _usage(succeeded, 11) == second_id
    assert succeeded.message_text == "answer"
    assert (totals := published.trajectory.final_metrics) is not None
    assert (totals.total_input_tokens, totals.total_output_tokens, totals.total_llm_calls) == (
        (88, 6, 2) if first_tokens is not None else (11, 3, 2)
    )


@pytest.mark.parametrize("first_tokens", [77, None])
async def test_stream_retry_exhaustion_does_not_copy_prior_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first_tokens: int | None
) -> None:
    async def stream(attempt: int) -> AsyncIterator[ChatCompletionChunk]:
        yield _chunk(text="discard this")
        if attempt == 1 and first_tokens is not None:
            yield _chunk(tokens=first_tokens)
        await asyncio.Event().wait()

    output = tmp_path / "exhausted.atif.jsonl"
    async with capture_run(output), asyncio.timeout(5):
        reply = await _generate(_llm(monkeypatch, stream))

    assert reply.stop_reason == LlmStopReason.ERROR
    published = _published(output)
    assert published.trajectory.status == "failed"
    first, last = _attempts(published)
    assert _timed_out(first, first_tokens) != _timed_out(last, None)
    assert (totals := published.trajectory.final_metrics) is not None
    assert totals.total_input_tokens == first_tokens
    assert totals.total_output_tokens == (None if first_tokens is None else 3)
    assert totals.total_llm_calls == 2


async def test_cancel_in_retry_backoff_preserves_failure_without_a_phantom_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backoff_started = asyncio.Event()

    async def stream(attempt: int) -> AsyncIterator[ChatCompletionChunk]:
        assert attempt == 1
        yield _chunk(text="discard this")
        yield _chunk(tokens=77)
        await asyncio.Event().wait()

    async def pause_retry(*_args: object, **_kwargs: object) -> None:
        backoff_started.set()
        await asyncio.Event().wait()

    output = tmp_path / "cancelled.atif.jsonl"
    llm = _llm(monkeypatch, stream)
    monkeypatch.setattr(llm, "_wait_before_retry", pause_retry)

    with pytest.raises(asyncio.CancelledError):
        async with capture_run(output), asyncio.timeout(5), asyncio.TaskGroup() as group:
            task = group.create_task(_generate(llm))
            await backoff_started.wait()
            (before_cancel,) = _attempts(_recover(output))
            response_id = _timed_out(before_cancel, 77)
            task.cancel()
            await task

    published = _published(output)
    (after_cancel,) = _attempts(published)
    assert _timed_out(after_cancel, 77) == response_id
    assert published.trajectory.status == "cancelled"


async def test_clean_eof_does_not_turn_an_intermediate_count_into_a_final_bill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def stream(attempt: int) -> AsyncIterator[ChatCompletionChunk]:
        assert attempt == 1
        progress = _chunk(text="start", tokens=77)
        progress.choices[0].finish_reason = None
        yield progress
        yield _chunk(text="more without usage")

    output = tmp_path / "partial.atif.jsonl"
    llm = _llm(monkeypatch, stream, GenericLLM)
    async with capture_run(output):
        await _generate(llm)
    result = _published(output)
    (step,) = _attempts(result)
    assert step.metrics and step.metrics.input_tokens == 77
    assert step.extensions and step.extensions["ai.fast-agent"]["usage_status"] == "partial"
    assert not llm.usage_accumulator.turns
    assert result.trajectory.extensions
    assert result.trajectory.extensions["ai.fast-agent"]["provider_usage_complete"] is False
