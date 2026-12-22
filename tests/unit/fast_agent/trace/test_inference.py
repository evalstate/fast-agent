"""Exercise the provider boundaries offline and inspect actual consolidated steps."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from pydantic import BaseModel

from fast_agent.context import Context
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.internal.playback import PlaybackLLM
from fast_agent.llm.prompt_cache import CACHE_KEEP_WARM_MESSAGE
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.trace_export_common import message_usage_report
from fast_agent.trace import capture_run
from fast_agent.trace.propagation import new_context
from fast_agent.trace.writer import journal_path
from fast_agent.types import LlmStopReason, PromptMessageExtended, RequestParams

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.asyncio


def _usage(tokens: int) -> TurnUsage:
    return TurnUsage(
        provider=Provider.OPENAI,
        usage_schema=UsageSchema.OPENAI_CHAT,
        model="test-model",
        prompt=PromptTokenUsage(total=tokens),
        completion=CompletionTokenUsage(total=2),
        cost_usd=tokens / 100,
        raw_usage={"private": "not-for-export"},
    )


def _rows(output: Path, kind: str) -> list[dict[str, Any]]:
    rows = map(json.loads, output.read_text().splitlines())
    return [row[kind] for row in rows if row["type"] == kind]


@pytest.mark.parametrize("initial", ["Request instructions", ""])
async def test_first_request_prompt_without_agent(tmp_path: Path, initial: str) -> None:
    output = tmp_path / "prompt.atif.jsonl"
    llm = PassthroughLLM()
    async with capture_run(output):
        await llm.generate([Prompt.user("start")], RequestParams(system_prompt=initial))
        await llm.generate([Prompt.user("again")], RequestParams(system_prompt="later"))

    (trajectory,) = _rows(output, "trajectory")
    if initial:
        assert trajectory["agent"]["system_instructions"] == initial
    else:
        assert "system_instructions" not in trajectory["agent"]


async def test_passthrough_structured_and_replayed_history(tmp_path: Path) -> None:
    class Answer(BaseModel):
        count: int

    output = tmp_path / "structured.atif.jsonl"
    llm = PassthroughLLM()
    messages = [Prompt.user('{"count": 7}')]
    async with capture_run(output):
        await llm.generate([Prompt.user("***CALL_TOOL lookup {}")])
        parsed, reply = await llm.structured(messages, Answer)
        assert parsed == Answer(count=7)
        await llm.structured_schema(messages, Answer.model_json_schema())
        await llm.generate([reply])
        playback = PlaybackLLM()
        await playback.generate([*messages, reply])
        await playback.generate(messages)

    tool, structured, schema = _rows(output, "step")
    assert tool["actions"][0]["name"] == "lookup"
    assert structured["content"] == schema["content"] == [{"type": "text", "text": '{"count": 7}'}]
    notes = [row["data"] for row in _rows(output, "extension")]
    assert sum(note["kind"] == "model.replay" for note in notes) == 2
    assert sum(note.get("structured", False) for note in notes) == 2


@pytest.mark.parametrize("provider", ["chat", "responses"])
@pytest.mark.parametrize("retry_tokens", [None, 17])
async def test_empty_completion_is_distinct_even_if_retry_unmetered(
    provider: str, retry_tokens: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "retry.atif.jsonl"
    attempts = iter([(11, ""), (retry_tokens, "done")])
    llm = (
        OpenAILLM(context=Context(), model="test-model")
        if provider == "chat"
        else ResponsesLLM(context=Context(), model="test-model", transport="sse")
    )

    async def once(*args: Any, **kwargs: Any) -> PromptMessageExtended:
        tokens, text = next(attempts)
        if tokens:
            llm._finalize_turn_usage(_usage(tokens))
        return Prompt.assistant(text, stop_reason=LlmStopReason.END_TURN)

    if provider == "chat":
        monkeypatch.setattr(llm, "_openai_completion_once", once)
    else:
        monkeypatch.setattr(llm, "_run_responses_transport", once)
        monkeypatch.setattr(llm, "_finalize_responses_completion", lambda **kw: kw["result"])

    async with capture_run(output):
        reply = await llm.generate([Prompt.user("go")])

    first, second = _rows(output, "step")
    assert first["metrics"]["input_tokens"] == 11
    assert second["content"] == [{"type": "text", "text": "done"}]
    assert second.get("metrics", {}).get("input_tokens") == retry_tokens
    assert second.get("metrics", {}).get("retry_count", 0) == 0
    assert sum(s.get("metrics", {}).get("cost_usd", 0) for s in [first, second]) == pytest.approx(
        (11 + (retry_tokens or 0)) / 100
    )
    report = message_usage_report(reply)
    assert report is not None
    assert len(report.provider_attempts) == (2 if retry_tokens else 1)
    assert "not-for-export" not in journal_path(output).read_text()


@pytest.mark.parametrize("charged", [True, False])
async def test_transport_failure_is_an_attempt_even_without_a_receipt(
    tmp_path: Path, charged: bool
) -> None:
    class Flaky(PassthroughLLM):
        first = True

        async def _apply_prompt_provider_specific(self, *args, **kwargs):
            if self.first:
                self.first = False
                if charged:
                    self.usage_accumulator.add_turn(_usage(7))
                raise httpx.ReadError("private diagnostic")
            self.usage_accumulator.add_turn(_usage(13))
            return Prompt.assistant("success")

    output = tmp_path / "transport.atif.jsonl"
    llm = Flaky()
    llm.retry_count = 1
    llm.retry_backoff_seconds = 0
    parent = new_context(tmp_path / "parent.atif.jsonl", None)
    producer = {
        "name": "fast-agent",
        "version": version("fast-agent-mcp"),
        "capture_mode": "direct",
        "event_producer": True,
    }
    async with capture_run(output, parent=parent):
        await llm.generate([Prompt.user("hello")])
        patches = [
            event["session"]["extensions"]["ai.fast-agent"]
            for event in _rows(journal_path(output), "event")
            if "session" in event
        ]
        assert "provider_usage_complete" not in patches[0]
        assert patches[-1].get("provider_usage_complete") is (None if charged else False)
    (session,) = _rows(output, "session")
    ns = session["extensions"]["ai.fast-agent"]
    for patch in [*patches, ns]:
        assert patch["producer"] == producer
        assert patch["version"] == patch["media_version"] == 1
        assert patch["parent_run_id"] == parent.run_id
        assert patch["root_run_id"] == parent.root_run_id
        assert patch["run_id"] == ns["run_id"] != parent.run_id
    assert ns["capture_duration_ms"] >= 0
    failed, succeeded = _rows(output, "step")
    assert failed["error"]["code"] == "provider_error"
    assert failed.get("metrics", {}).get("input_tokens") == (7 if charged else None)
    assert succeeded["metrics"]["input_tokens"] == 13
    assert succeeded["metrics"]["duration_ms"] >= 0
    (trajectory,) = _rows(output, "trajectory")
    totals = trajectory["final_metrics"]
    assert totals["total_llm_calls"] == 2
    if charged:
        assert totals["total_cost_usd"] == pytest.approx(0.2)
    else:
        assert "total_cost_usd" not in totals
        assert trajectory["extensions"]["ai.fast-agent"]["provider_usage_complete"] is False
        assert ns["provider_usage_complete"] is False
        assert ns["token_totals"] == "observed_lower_bounds"
    assert "private diagnostic" not in journal_path(output).read_text()


async def test_concurrent_requests_on_same_llm_do_not_share_usage_or_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, resume = asyncio.Event(), asyncio.Event()
    first_start = "2026-12-18T00:00:01+00:00"
    second_start = "2026-12-18T00:00:02+00:00"
    second_end = "2026-12-18T00:00:03+00:00"
    first_end = "2026-12-18T00:00:04+00:00"
    now = first_start
    monkeypatch.setattr("fast_agent.trace.runtime._now", lambda: now)

    class Overlap(PassthroughLLM):
        async def _apply_prompt_provider_specific(self, multipart_messages, *args, **kwargs):
            nonlocal now
            text = multipart_messages[-1].first_text()
            self._observe_stream_usage(_usage(int(text)), partial=True)
            self.usage_accumulator.add_turn(_usage(int(text)))
            if text == "1":
                started.set()
                await resume.wait()
            else:
                now = second_end
                self._notify_tool_stream_listeners("start")
            return Prompt.assistant(text)

    output = tmp_path / "overlap.atif.jsonl"
    llm = Overlap()
    async with capture_run(output):
        pending = asyncio.create_task(llm.generate([Prompt.user("1")]))
        await started.wait()
        now = second_start
        second = await llm.generate([Prompt.user("2")])
        now = first_end
        resume.set()
        first = await pending

    # Journal order is by first receipt, not completion order.
    steps = _rows(output, "step")
    assert [(step["content"][0]["text"], step["metrics"]["input_tokens"]) for step in steps] == [
        ("1", 1),
        ("2", 2),
    ]
    assert [(s["start_time"], s["end_time"]) for s in steps] == [
        (first_start, first_end),
        (second_start, second_end),
    ]
    (trajectory,) = _rows(output, "trajectory")
    assert trajectory["final_metrics"]["total_duration_ms"] == 3_000
    assert "time_to_first_token_ms" not in steps[0]["metrics"]
    assert "time_to_first_token_ms" in steps[1]["metrics"]
    for expected, reply in enumerate([first, second], 1):
        report = message_usage_report(reply)
        assert report
        (attempt,) = report.provider_attempts
        assert attempt.prompt.total == expected
        assert attempt.timing is not None


async def test_cache_warming_is_a_child_charge_not_a_user_turn(tmp_path: Path) -> None:
    class Warm(PassthroughLLM):
        async def _apply_prompt_provider_specific(self, *args, **kwargs):
            self._finalize_turn_usage(_usage(123))
            return Prompt.assistant("discard me")

    output = tmp_path / "warm.atif.jsonl"
    async with capture_run(output):
        await Warm().warm_cache([Prompt.user("history")])
    (step,) = _rows(output, "step")
    assert step["source"] == "agent"
    assert step["metrics"]["input_tokens"] == 123
    assert step["metrics"]["duration_ms"] >= 0
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    root, child_row = [row for row in rows if row["type"] == "trajectory"]
    child = child_row["trajectory"]
    assert child["parent_trajectory_id"] == root["trajectory_id"]
    assert child["parent_reason"] == "other"
    assert child["step_count"] == 1
    journal = journal_path(output).read_text()
    for value in (CACHE_KEEP_WARM_MESSAGE, "discard me", "history"):
        assert value not in journal


@pytest.mark.parametrize("charged", [False, True])
async def test_raised_failure_keeps_charges_but_never_exception_text(
    tmp_path: Path, charged: bool
) -> None:
    class Failing(PassthroughLLM):
        async def _apply_prompt_provider_specific(self, *args, **kwargs):
            if charged:
                self._finalize_turn_usage(_usage(15))
            raise httpx.ReadError("private exception detail")

    output = tmp_path / "raised.atif.jsonl"
    llm = Failing()
    llm.retry_count = 0
    async with capture_run(output):
        with pytest.raises(httpx.ReadError, match="private exception detail"):
            await llm.generate([Prompt.user("go")])
    (step,) = _rows(output, "step")
    assert step["error"]["code"] == "provider_error"
    assert step.get("metrics", {}).get("input_tokens") == (15 if charged else None)
    assert step["extensions"]["ai.fast-agent"]["usage_status"] == (
        "reported" if charged else "unknown"
    )
    assert "private exception detail" not in journal_path(output).read_text()


async def test_multiple_reported_turns_only_declare_the_final_intent_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = "2026-12-18T00:00:00+00:00"
    first = "2026-12-18T00:00:02+00:00"
    last = "2026-12-18T00:00:10+00:00"
    now = start
    monkeypatch.setattr("fast_agent.trace.runtime._now", lambda: now)

    class Multi(PassthroughLLM):
        async def _apply_prompt_provider_specific(self, *args, **kwargs):
            nonlocal now
            now = first
            self._finalize_turn_usage(_usage(3))
            now = last
            self._finalize_turn_usage(_usage(5))
            return await super()._apply_prompt_provider_specific(*args, **kwargs)

    output = tmp_path / "attempts.atif.jsonl"
    async with capture_run(output):
        await Multi().generate([Prompt.user("***CALL_TOOL lookup {}")])
    prior, final = _rows(output, "step")
    assert not prior.get("actions")
    assert prior["metrics"]["input_tokens"] == 3
    assert final["metrics"]["input_tokens"] == 5
    assert len(final["actions"]) == 1
    assert (prior["start_time"], prior["end_time"]) == (start, first)
    assert final["start_time"] == final["end_time"] == last
    assert all("duration_ms" not in step["metrics"] for step in (prior, final))
    assert "request_duration_ms" in final["extensions"]["ai.fast-agent"]


@pytest.mark.parametrize("partial", [True, False])
async def test_failed_warm_stream_never_changes_context(tmp_path: Path, partial: bool) -> None:
    class Warm(PassthroughLLM):
        async def _warm_cache_request(self, *args, **kwargs):
            self._observe_stream_usage(_usage(77), partial=partial)
            raise TimeoutError("sensitive")

    llm = Warm()
    llm.usage_accumulator.set_context_estimate(1234)
    output = tmp_path / "warm-error.atif.jsonl"
    async with capture_run(output):
        with pytest.raises(TimeoutError):
            await llm.warm_cache([Prompt.user("history")])
    assert llm.usage_accumulator.current_context_tokens == 1234
    assert len(llm.usage_accumulator.turns) == (0 if partial else 1)
    (step,) = _rows(output, "step")
    assert step["stop_reason"] == "timed_out"
    assert step["metrics"]["input_tokens"] == 77
    assert step["metrics"].get("cost_usd") == (None if partial else 0.77)
    assert step["extensions"]["ai.fast-agent"]["usage_status"] == (
        "partial" if partial else "reported"
    )
    for private in ("sensitive", "not-for-export"):
        assert private not in journal_path(output).read_text()


async def test_stream_retry_bounds_exclude_backoff_but_trajectory_includes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = "2026-12-18T00:00:01+00:00"
    failed = "2026-12-18T00:00:03+00:00"
    retry = "2026-12-18T00:00:08+00:00"
    end = "2026-12-18T00:00:11+00:00"
    now = start
    monkeypatch.setattr("fast_agent.trace.runtime._now", lambda: now)
    monkeypatch.setattr("time.perf_counter", lambda: datetime.fromisoformat(now).second)

    class Stream(PassthroughLLM):
        async def _apply_prompt_provider_specific(self, *args: Any, **kwargs: Any):
            nonlocal now
            if now == start:
                now = "2026-12-18T00:00:02+00:00"
                self._notify_stream_listeners(StreamChunk(text="partial"))
                self._observe_stream_usage(_usage(7))
                now = failed
                raise httpx.ReadError("interrupted")
            now = "2026-12-18T00:00:09+00:00"
            self._observe_stream_usage(_usage(8), partial=True)
            now = "2026-12-18T00:00:10+00:00"
            self._notify_stream_listeners(StreamChunk(text="done"))
            now = end
            final = _usage(11)
            self._observe_stream_usage(final)
            self._finalize_turn_usage(final)
            return Prompt.assistant("done")

        async def _wait_before_retry(self, *args: Any, **kwargs: Any) -> None:
            nonlocal now
            now = retry

    output = tmp_path / "stream.atif.jsonl"
    llm = Stream(provider=Provider.OPENAI)
    llm.retry_count = 1
    async with capture_run(output):
        await llm.generate([Prompt.user("hello")])
        now = "2026-12-18T00:00:16+00:00"  # idle time after the response

    steps = _rows(output, "step")
    assert [(s["start_time"], s["end_time"]) for s in steps] == [(start, failed), (retry, end)]
    assert [s["metrics"]["duration_ms"] for s in steps] == [2_000, 3_000]
    assert [s["metrics"]["time_to_first_token_ms"] for s in steps] == [1_000, 2_000]
    assert "request_duration_ms" not in steps[0]["extensions"]["ai.fast-agent"]
    final = steps[1]["extensions"]["ai.fast-agent"]
    assert final["request_duration_ms"] == 10_000
    timing = llm.usage_accumulator.turns[-1].timing
    assert timing is not None and timing.duration_ms == 10_000 and timing.ttft_ms == 1_000
    (session,) = _rows(output, "session")
    assert session["extensions"]["ai.fast-agent"]["capture_duration_ms"] == 15_000
    assert session["final_metrics"]["total_duration_ms"] == 10_000
    (trajectory,) = _rows(output, "trajectory")
    assert trajectory["final_metrics"]["total_duration_ms"] == 10_000
    assert trajectory["final_metrics"]["total_input_tokens"] == 18
    terminal = [
        e["step"]
        for e in _rows(journal_path(output), "event")
        if "stop_reason" in e.get("step", {})
    ]
    assert [(s["start_time"], s["end_time"]) for s in terminal] == [(start, failed), (retry, end)]


async def test_receipts_replace_counters_and_never_leak_stale_subsets(tmp_path: Path) -> None:
    class Stream(PassthroughLLM):
        async def _apply_prompt_provider_specific(self, *args, **kwargs):
            progress = _usage(5000)
            progress.prompt.cache_read = 4900
            self._observe_stream_usage(progress, partial=True)
            final = _usage(4500)
            self._observe_stream_usage(final)
            self._finalize_turn_usage(final)
            return Prompt.assistant("done")

    output = tmp_path / "cumulative.atif.jsonl"
    async with capture_run(output):
        await Stream().generate([Prompt.user("go")])
    (step,) = _rows(output, "step")
    assert step["metrics"]["input_tokens"] == 4500
    assert "cache_read_tokens" not in step["metrics"]
    assert "in_progress" not in step["extensions"]["ai.fast-agent"]
    assert _rows(output, "trajectory")[0]["final_metrics"]["total_cost_usd"] == 45


async def test_assistant_replay_does_not_open_a_billable_attempt(tmp_path: Path) -> None:
    llm = OpenAILLM(context=Context(), model="test-model")
    previous = Prompt.assistant("supplied", stop_reason=LlmStopReason.CONTINUE)
    output = tmp_path / "replay.atif.jsonl"
    async with capture_run(output):
        assert await llm.generate([previous]) is previous
    assert not _rows(output, "step")
