"""Exercise the Chat repetition guard from SDK wire input through published ATIF."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import atif
import httpx2
import pytest
from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument
from openai import AsyncOpenAI

from fast_agent import trace
from fast_agent.config import GenericSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.provider.openai.llm_generic import GenericLLM
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.repetition import RepetitionError, prevent_repetition_replay
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.trace.writer import journal_path

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from atif.v2 import Step, TrajectoryWithSteps


pytestmark = pytest.mark.asyncio

_ENDPOINT = "https://offline.invalid/v1"
_CYCLE = "hiddenXY"
_SECRETS = ("discarded-prose", "discarded-call", "discarded-tool", "discarded-argument", _CYCLE)


def _chunk(
    delta: dict[str, Any] | None, *, tokens: int | None = None, finish: str | None = None
) -> bytes:
    chunk: dict[str, Any] = {
        "id": "same-provider-id",
        "created": 0,
        "model": "synthetic",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
        if delta is not None
        else [],
    }
    if tokens is not None:
        chunk["usage"] = {
            "prompt_tokens": 5,
            "completion_tokens": tokens,
            "total_tokens": 5 + tokens,
        }
    return f"data: {json.dumps(chunk)}\n\n".encode()


class _Stream(httpx2.AsyncByteStream):
    def __init__(self, *, reject: bool, metered: bool, events: list[str]) -> None:
        self.reject = reject
        self.metered = metered
        self.events = events

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _chunk({"role": "assistant"})
        if self.reject:
            yield _chunk({"content": "discarded-prose"})
            call = {
                "index": 0,
                "type": "function",
                "id": "discarded-call",
                "function": {"name": "discarded-tool", "arguments": '{"arg":"discarded-argument'},
            }
            yield _chunk({"tool_calls": [call]})
            for count in range(1, 5):
                # Cumulative snapshots, including the frame crossing the threshold.
                yield _chunk(
                    {"reasoning_content": _CYCLE * 128}, tokens=count if self.metered else None
                )
            self.events.append("read past match")
        yield _chunk({"content": "accepted"}, finish="stop")
        yield _chunk(None, tokens=2)
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        self.events.append("close")


class _Chat:
    def __init__(self, *, rejects: int, partial_first: bool = False) -> None:
        self.rejects = rejects
        self.partial_first = partial_first
        self.bodies: list[dict[str, Any]] = []
        self.events: list[str] = []

    def respond(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        self.events.append("dispatch")
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_Stream(
                reject=len(self.bodies) <= self.rejects,
                metered=self.partial_first and len(self.bodies) == 1,
                events=self.events,
            ),
        )

    def client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key="offline",
            base_url=_ENDPOINT,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.respond)),
            max_retries=0,
        )


def _assert_redacted(text: str) -> None:
    for secret in _SECRETS:
        assert secret not in text


def _validated_run(output: Path) -> TrajectoryWithSteps:
    for path in (journal_path(output), output):
        assert not atif.validate(path)
        _assert_redacted(path.read_text())
    journal = atif.load(journal_path(output))
    published = atif.load(output)
    assert isinstance(journal, AtifEventsDocument)
    assert isinstance(published, AtifTrajectoriesDocument)
    (run,) = published.trajectories
    assert atif.consolidate(journal).trajectories == published.trajectories
    assert [s.message_text for s in run.steps if s.source == "user"] == ["hello"]
    return run


def _attempts(run: TrajectoryWithSteps, *, rejected: int) -> list[Step]:
    attempts = [step for step in run.steps if step.source == "agent"]
    ids = set()
    for generation, step in enumerate(attempts, 1):
        assert step.metrics and step.metrics.response_id
        ids.add(step.metrics.response_id)
        assert not step.metrics.retry_count
        assert step.extensions
        guard = step.extensions["ai.fast-agent"]["repetition_guard"]
        assert guard["generation"] == generation
        assert guard["hint_index"] == (0, 0, 1, 2)[generation - 1]
        assert guard["discarded"] is (generation <= rejected)
        if generation <= rejected:
            assert step.stop_reason == "errored"
            assert step.error and step.error.code == "repetition"
            assert not step.content and not step.actions
            assert step.modified_fields
            assert (guard["period"], guard["offset"], guard["window"]) == (8, 4096, 4096)
    assert len(ids) == len(attempts)
    assert run.trajectory.extensions
    assert run.trajectory.extensions["ai.fast-agent"]["provider_usage_complete"] is False
    return attempts


def _assert_usage(step: Step, status: str, tokens: int | None) -> None:
    assert step.extensions and step.extensions["ai.fast-agent"]["usage_status"] == status
    assert step.metrics
    assert step.metrics.input_tokens == (5 if tokens is not None else None)
    assert step.metrics.output_tokens == tokens


@pytest.mark.parametrize("provider", [OpenAILLM, GenericLLM, HuggingFaceLLM])
async def test_recovery_after_three_rejections(
    provider: type[OpenAILLM], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chat = _Chat(rejects=3, partial_first=True)
    context = Context(config=Settings(generic=GenericSettings(base_url=_ENDPOINT)))
    if provider is HuggingFaceLLM:
        # Generic uses manual accumulation; this HF route uses SDK accumulation.
        llm = provider(context=context, model="thinkingmachines/Inkling-2-Small:together")
        monkeypatch.setattr(llm, "_reasoning_display_enabled", lambda: False)
    else:
        llm = provider(context=context, model="synthetic", context_window=16000)
    monkeypatch.setattr(llm, "_openai_client", chat.client)
    llm.retry_count = 0
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))
    output = tmp_path / "recovered.atif.jsonl"
    messages = [Prompt.user("hello")]
    async with trace.capture_run(output):
        with trace.invocation("test", messages):
            reply = await llm.generate(messages)

    assert chat.events == ["dispatch", "close"] * 4
    assert events.count("rollback") == 3
    original, unchanged, first_hint, second_hint = chat.bodies
    assert "repetition_guard" not in original
    assert original == unchanged
    for body in (first_hint, second_hint):
        *prefix, hint = body["messages"]
        assert {**body, "messages": prefix} == original
        assert hint["role"] == "user" and hint["content"]
    note_a = str(first_hint["messages"][-1]["content"])
    note_b = str(second_hint["messages"][-1]["content"])
    assert "Start fresh" in note_a
    assert "Try a different approach" in note_b and "Start fresh" not in note_b
    _assert_redacted(str(chat.bodies))
    assert [m.first_text() for m in messages] == ["hello"]
    assert reply.first_text() == "accepted" and not reply.tool_calls
    history = llm.history.get()
    assert [m["role"] for m in history] == [m["role"] for m in original["messages"]] + ["assistant"]
    _assert_redacted(str(history))
    _assert_redacted(reply.model_dump_json())
    assert len(llm.usage_accumulator.turns) == 1

    run = _validated_run(output)
    assert run.trajectory.status == "completed"
    first, second, third, accepted = _attempts(run, rejected=3)
    _assert_usage(first, "partial", 4)
    _assert_usage(second, "unknown", None)
    _assert_usage(third, "unknown", None)
    _assert_usage(accepted, "reported", 2)
    assert accepted.message_text == "accepted" and not accepted.error
    totals = run.trajectory.final_metrics
    assert totals and totals.total_llm_calls == 4
    assert (totals.total_input_tokens, totals.total_output_tokens) == (10, 6)
    assert totals.total_cost_usd is None


@pytest.mark.parametrize("budget", [0, 3])
async def test_unmetered_exhaustion_is_terminal(
    budget: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chat = _Chat(rejects=budget + 1)
    settings = Settings(generic=GenericSettings(base_url=_ENDPOINT))
    settings.repetition_guard.max_replacements = budget
    llm = GenericLLM(context=Context(config=settings), model="synthetic", context_window=16000)
    monkeypatch.setattr(llm, "_openai_client", chat.client)
    llm.retry_count = 2
    llm.retry_backoff_seconds = 0
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))
    output = tmp_path / "exhausted.atif.jsonl"
    with pytest.raises(RepetitionError) as exc:
        async with trace.capture_run(output):
            with trace.invocation("test", ["hello"]):
                await llm.generate([Prompt.user("hello")])

    assert exc.value.code == "repetition_exhausted"
    _assert_redacted(str(exc.value))
    assert chat.events == ["dispatch", "close"] * (budget + 1)
    assert events.count("rollback") == budget + 1
    assert not llm.history.get()
    assert not llm.usage_accumulator.turns

    run = _validated_run(output)
    assert run.trajectory.status == "failed"
    assert run.trajectory.error and run.trajectory.error.code == "repetition_exhausted"
    attempts = _attempts(run, rejected=budget + 1)
    assert len(attempts) == budget + 1
    for step in attempts:
        _assert_usage(step, "unknown", None)
    totals = run.trajectory.final_metrics
    assert totals and totals.total_llm_calls == budget + 1
    assert totals.total_input_tokens is totals.total_output_tokens is totals.total_cost_usd is None


def _generic(chat: _Chat, monkeypatch: pytest.MonkeyPatch, *, enabled: bool = True) -> GenericLLM:
    settings = Settings(generic=GenericSettings(base_url=_ENDPOINT))
    settings.repetition_guard.enabled = enabled
    llm = GenericLLM(context=Context(config=settings), model="synthetic", context_window=16000)
    monkeypatch.setattr(llm, "_openai_client", chat.client)
    monkeypatch.setattr(llm, "_retry_wait_seconds", lambda attempt: 0.0)
    return llm


@pytest.mark.parametrize(
    ("enabled", "request_override"), [(False, True), (True, False), (True, None)]
)
async def test_legitimate_prose_is_not_rejected(
    enabled: bool, request_override: bool | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prose = "1,2,3,4\n" * 512

    async def emit(self: _Stream) -> AsyncIterator[bytes]:
        yield _chunk({"role": "assistant"})
        if not enabled or request_override is False:
            yield _chunk({"reasoning": "a" * 4096})
        yield _chunk({"content": prose}, finish="stop")
        yield b"data: [DONE]\\n\\n"

    monkeypatch.setattr(_Stream, "__aiter__", emit)
    chat = _Chat(rejects=0)
    llm = _generic(chat, monkeypatch, enabled=enabled)
    output = tmp_path / "visible.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("test", ["hello"]):
            reply = await llm.generate(
                [Prompt.user("hello")], RequestParams(repetition_guard=request_override)
            )
    assert len(chat.bodies) == 1
    assert "repetition_guard" not in chat.bodies[0]
    assert reply.first_text() == prose
    document = atif.load(output)
    assert isinstance(document, AtifTrajectoriesDocument)
    step = document.trajectories[0].steps[-1]
    assert step.extensions
    metadata = step.extensions["ai.fast-agent"].get("repetition_guard")
    if enabled and request_override is None:
        assert metadata is not None
        assert metadata["visible_observation"]["period"] == 8
        assert not metadata["discarded"]
    else:
        assert metadata is None


@pytest.mark.parametrize("block", ["sink", "cleanup", "cancel"])
async def test_no_replay_when_blocked(
    block: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chat = _Chat(rejects=1)
    llm = _generic(chat, monkeypatch)

    async def interrupted(self: _Stream) -> None:
        if block == "cancel":
            raise asyncio.CancelledError
        raise OSError("failed to close original stream")

    if block != "sink":
        monkeypatch.setattr(_Stream, "aclose", interrupted)
    output = tmp_path / "blocked.atif.jsonl"
    expected = asyncio.CancelledError if block == "cancel" else RepetitionError
    with pytest.raises(expected) as exc:
        async with trace.capture_run(output):
            with trace.invocation("test", ["hello"]):
                if block == "sink":
                    with prevent_repetition_replay():
                        await llm.generate([Prompt.user("hello")])
                else:
                    await llm.generate([Prompt.user("hello")])
    assert len(chat.bodies) == 1
    run = _validated_run(output)
    assert len(_attempts(run, rejected=1)) == 1
    if block == "cancel":
        assert run.trajectory.status == "cancelled"
    else:
        assert isinstance(exc.value, RepetitionError)
        assert exc.value.code == "repetition_unsafe_replay"
        assert run.trajectory.error and run.trajectory.error.code == exc.value.code


async def test_transport_retry_reuses_hint_and_does_not_restart_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class MixedChat(_Chat):
        def respond(self, request: httpx2.Request) -> httpx2.Response:
            if len(self.bodies) == 2:
                self.bodies.append(json.loads(request.content))
                return httpx2.Response(503, json={"error": {"message": "service unavailable"}})
            return super().respond(request)

    chat = MixedChat(rejects=4)
    llm = _generic(chat, monkeypatch)
    llm.retry_count = 1
    output = tmp_path / "mixed.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("test", ["hello"]):
            await llm.generate([Prompt.user("hello")])
    run = _validated_run(output)
    attempts = [step for step in run.steps if step.source == "agent"]
    assert len(attempts) == len(chat.bodies) == 5
    assert chat.bodies[2] == chat.bodies[3] != chat.bodies[4]
    assert [step.error.code if step.error else None for step in attempts] == [
        "repetition",
        "repetition",
        "provider_error",
        "repetition",
        None,
    ]
    assert [
        step.extensions["ai.fast-agent"]["repetition_guard"]["generation"]
        for step in attempts
        if step.extensions
    ] == [1, 2, 3, 3, 4]


async def test_nonstream_replacement_retains_final_receipt_and_stays_nonstream(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Fallback(_Chat):
        def respond(self, request: httpx2.Request) -> httpx2.Response:
            self.bodies.append(json.loads(request.content))
            if len(self.bodies) == 1:
                return httpx2.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=b"data: [DONE]\\n\\n",
                )
            message = {"role": "assistant", "content": "accepted"}
            if len(self.bodies) == 2:
                message.update(
                    reasoning_content=(_CYCLE * 31 + "!" * 8) * 128, content="discarded-prose"
                )
            return httpx2.Response(
                200,
                json={
                    "id": "synthetic",
                    "model": "synthetic",
                    "created": 0,
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
                },
            )

    chat = Fallback(rejects=0)
    llm = _generic(chat, monkeypatch)
    output = tmp_path / "fallback.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("test", ["hello"]):
            reply = await llm.generate([Prompt.user("hello")])
    assert reply.first_text() == "accepted"
    assert [bool(body.get("stream")) for body in chat.bodies] == [True, False, False]
    run = _validated_run(output)
    empty, rejected, accepted = [s for s in run.steps if s.source == "agent"]
    assert empty.error and rejected.error and rejected.error.code == "repetition"
    assert rejected.extensions
    guard = rejected.extensions["ai.fast-agent"]["repetition_guard"]
    assert guard["output_complete"]
    assert (guard["period"], guard["offset"], guard["window"]) == (256, 32768, 32768)
    _assert_usage(rejected, "reported", 7)
    _assert_usage(accepted, "reported", 7)
    assert [turn.discarded for turn in llm.usage_accumulator.turns] == [True, False]
    assert run.trajectory.final_metrics and run.trajectory.final_metrics.total_output_tokens == 14


async def test_new_decision_after_unsafe_replay_starts_fresh_without_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _Chat(rejects=2)
    llm = _generic(chat, monkeypatch)
    with pytest.raises(RepetitionError, match="repetition_unsafe_replay"):
        with prevent_repetition_replay():
            await llm.generate([Prompt.user("hello")])
    assert len(chat.bodies) == 1
    result = await llm.generate([Prompt.user("hello")])
    assert result.first_text() == "accepted"
    assert len(chat.bodies) == 3
    assert chat.bodies[0] == chat.bodies[1] == chat.bodies[2]
