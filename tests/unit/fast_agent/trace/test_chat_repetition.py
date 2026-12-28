"""Exercise the Chat repetition guard from SDK wire input through published ATIF."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any, Literal

import atif
import httpx2
import pytest
from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument
from mcp import Tool
from openai import AsyncOpenAI

from fast_agent import trace
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import GenericSettings, GroqSettings, RepetitionGuardSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider.openai.llm_generic import GenericLLM
from fast_agent.llm.provider.openai.llm_groq import GroqLLM
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.repetition import RepetitionError, prevent_repetition_replay
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.trace.writer import journal_path
from fast_agent.types import LlmStopReason
from tests.unit.fast_agent.history.test_atif_reconstruction import _exchange

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from atif.v2 import Step, TrajectoryWithSteps


pytestmark = pytest.mark.asyncio

_ENDPOINT = "https://offline.invalid/v1"
_CYCLE = "hiddenXY"
_SECRETS = ("discarded-prose", "discarded-call", "discarded-tool", "discarded-argument", _CYCLE)


def _chunk(
    delta: dict[str, Any] | None,
    *,
    tokens: int | None = None,
    finish: str | None = None,
    reasoning: int | None = None,
    cost: float | None = None,
    total_tokens: int | None = None,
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
        usage: dict[str, Any] = {
            "prompt_tokens": 5,
            "completion_tokens": tokens,
            "total_tokens": 5 + tokens if total_tokens is None else total_tokens,
        }
        if reasoning is not None:
            usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
        if cost is not None:
            usage["cost"] = cost
        chunk["usage"] = usage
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


@pytest.mark.parametrize("provider", [OpenAILLM, GenericLLM, HuggingFaceLLM, GroqLLM])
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


class _LengthChat(_Chat):
    """Simulated Chat wire receipts, with deliberately non-repetitive reasoning."""

    def __init__(
        self,
        *,
        tokens: int = 65_536,
        reasoning: int | None = 65_526,
        delta: dict[str, Any] | None = None,
        twice: bool = False,
        receipt: Literal["final", "partial", "missing"] = "final",
        total_tokens: int | None = None,
        repeat_finish: bool = False,
    ) -> None:
        super().__init__(rejects=0)
        self.tokens = tokens
        self.reasoning = reasoning
        self.delta = delta or {}
        self.twice = twice
        self.receipt = receipt
        self.total_tokens = total_tokens
        self.repeat_finish = repeat_finish

    def respond(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        if len(self.bodies) == 1 or self.twice:
            frames = [
                _chunk(
                    {"role": "assistant", "reasoning_content": "private-plan-123"},
                    tokens=self.tokens if self.receipt == "partial" else None,
                    reasoning=self.reasoning,
                ),
                _chunk(self.delta, finish="length"),
            ]
            if self.receipt == "final":
                frames.append(
                    _chunk(
                        {} if self.repeat_finish else None,
                        finish="length" if self.repeat_finish else None,
                        tokens=self.tokens,
                        reasoning=self.reasoning,
                        cost=0.25,
                        total_tokens=self.total_tokens,
                    )
                )
        else:
            tool = {
                "index": 0,
                "type": "function",
                "id": "lookup-1",
                "function": {"name": "lookup", "arguments": "{}"},
            }
            frames = [
                _chunk({"role": "assistant", "tool_calls": [tool]}),
                _chunk({}, finish="tool_calls"),
                _chunk(None, tokens=23, cost=0.01),
            ]
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"".join(frames) + b"data: [DONE]\n\n",
        )


def _glm(
    chat: _Chat, monkeypatch: pytest.MonkeyPatch, *, backend: str = "primeintellect"
) -> HuggingFaceLLM:
    factory = ModelFactory.create_factory(f"hf.zai-org/GLM-5.4:{backend}?reasoning=high&ptc=on")
    settings = Settings(
        _env_file=None, repetition_guard=RepetitionGuardSettings(recover_reasoning_exhaustion=True)
    )
    llm = factory(agent=LlmAgent(AgentConfig(name="test")), context=Context(config=settings))
    assert isinstance(llm, HuggingFaceLLM)
    monkeypatch.setattr(llm, "_openai_client", chat.client)
    llm.retry_count = 0
    return llm


_LOOKUP = Tool(name="lookup", input_schema={"type": "object"})


@pytest.mark.parametrize(
    ("backend", "tokens", "reasoning"),
    [
        ("primeintellect", 65_536, 65_526),
        ("modal", 131_072, 131_072),
    ],
)
async def test_reasoning_only_length_recovers_one_tool_action(
    backend: str, tokens: int, reasoning: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chat = _LengthChat(tokens=tokens, reasoning=reasoning)
    llm = _glm(chat, monkeypatch, backend=backend)
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))
    messages = [Prompt.user("hello")]
    output = tmp_path / "limit.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("test", messages):
            reply = await llm.generate(messages, tools=[_LOOKUP])

    assert len(chat.bodies) == 2
    original, recovery = chat.bodies
    *prefix, note = recovery["messages"]
    assert {**recovery, "messages": prefix} == original
    assert note["role"] == "user" and "tool" in note["content"]
    assert events.count("rollback") == 1
    assert reply.tool_calls and list(reply.tool_calls) == ["lookup-1"]
    assert [m.first_text() for m in messages] == ["hello"]
    assert len(llm.history.get()) == len(original["messages"]) + 1
    turns = llm.usage_accumulator.turns
    assert [t.completion.total for t in turns] == [tokens, 23]
    assert turns[0].completion.reasoning == reasoning
    assert [t.upstream_provider for t in turns] == [backend, backend]
    assert turns[0].discarded and not turns[1].discarded

    run = _validated_run(output)
    first, accepted = [s for s in run.steps if s.source == "agent"]
    assert run.trajectory.status == "completed"
    assert first.stop_reason == "max_tokens" and not first.content and not first.actions
    assert first.error is None and first.modified_fields
    redaction = first.modified_fields["content"].redactions
    assert redaction and redaction[0].strategy == "omitted" and redaction[0].reason == "policy"
    assert first.extensions
    assert "empty_response" not in first.extensions["ai.fast-agent"]
    discarded = first.extensions["ai.fast-agent"]["repetition_guard"]
    assert discarded["output_complete"] is True
    assert discarded["discarded"] and discarded["discard_reason"] == "reasoning_exhaustion"
    _assert_usage(first, "reported", tokens)
    _assert_usage(accepted, "reported", 23)
    assert accepted.extensions
    recovery_guard = accepted.extensions["ai.fast-agent"]["repetition_guard"]
    assert recovery_guard["cause"] == recovery_guard["hint_kind"] == "reasoning_exhaustion"
    assert recovery_guard["hint_index"] == 1
    assert recovery_guard["request_id"] == discarded["request_id"]
    assert first.metrics and accepted.metrics
    assert first.metrics.reasoning_tokens == reasoning
    assert first.model and accepted.model
    assert first.model.reasoning_effort == accepted.model.reasoning_effort == "high"
    assert first.metrics.response_id != accepted.metrics.response_id
    assert recovery_guard["last_rejected_id"] == first.metrics.response_id
    totals = run.trajectory.final_metrics
    assert totals and totals.total_llm_calls == 2 and totals.total_output_tokens == tokens + 23
    assert totals.total_cost_usd == pytest.approx(0.26)
    for text in (
        str(llm.history.get()),
        reply.model_dump_json(),
        output.read_text(),
        journal_path(output).read_text(),
    ):
        assert "private-plan-123" not in text and note["content"] not in text


async def test_ergo_reasoning_only_limit_resumes_tool_use_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REPETITION_GUARD", raising=False)
    monkeypatch.delenv("REPETITION_GUARD__RECOVER_REASONING_EXHAUSTION", raising=False)
    chat = _LengthChat(tokens=131_072, reasoning=131_072)
    factory = ModelFactory.create_factory(
        "hf.Amazon-FMR/Ergo:amazon-bedrock?reasoning=high&ptc=off"
    )
    llm = factory(
        agent=LlmAgent(AgentConfig(name="test")), context=Context(config=Settings(_env_file=None))
    )
    assert isinstance(llm, HuggingFaceLLM)
    monkeypatch.setattr(llm, "_openai_client", chat.client)
    llm.retry_count = 0
    reply = await llm.generate([Prompt.user("hello"), *_exchange(1)], tools=[_LOOKUP])

    original, recovery = chat.bodies
    assert original["model"] == "Amazon-FMR/Ergo:amazon-bedrock"
    assert recovery["messages"][:-1] == original["messages"]
    assert reply.stop_reason == LlmStopReason.TOOL_USE
    assert list(reply.tool_calls or {}) == ["lookup-1"]


def _groq(chat: _Chat, monkeypatch: pytest.MonkeyPatch) -> GroqLLM:
    settings = Settings(_env_file=None, groq=GroqSettings(base_url=_ENDPOINT))
    llm = GroqLLM(context=Context(config=settings), model="synthetic", context_window=131_072)
    monkeypatch.setattr(llm, "_openai_client", chat.client)
    llm.retry_count = 0
    return llm


@pytest.mark.parametrize("provider", [GenericLLM, GroqLLM])
@pytest.mark.parametrize("reasoning", [65_536, 65_520], ids=["no-margin", "16-token-margin"])
async def test_chat_recovers_reasoning_exhaustion_by_default(
    provider: type[OpenAILLM], reasoning: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("REPETITION_GUARD", raising=False)
    monkeypatch.delenv("REPETITION_GUARD__RECOVER_REASONING_EXHAUSTION", raising=False)
    chat = _LengthChat(reasoning=reasoning)
    llm = _groq(chat, monkeypatch) if provider is GroqLLM else _generic(chat, monkeypatch)
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))
    output = tmp_path / "chat-recovery.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("test", ["hello"]):
            reply = await llm.generate([Prompt.user("hello")], tools=[_LOOKUP])

    original, recovery = chat.bodies
    assert original["model"] == "synthetic" and original["stream"]
    assert "recover_reasoning_exhaustion" not in original
    *prefix, note = recovery["messages"]
    assert {**recovery, "messages": prefix} == original
    assert note["role"] == "user" and "tool" in note["content"]
    assert events.count("rollback") == 1
    assert reply.stop_reason == LlmStopReason.TOOL_USE
    assert list(reply.tool_calls or {}) == ["lookup-1"]
    assert [turn.discarded for turn in llm.usage_accumulator.turns] == [True, False]
    discarded, accepted = [step for step in _validated_run(output).steps if step.source == "agent"]
    _assert_usage(discarded, "reported", 65_536)
    _assert_usage(accepted, "reported", 23)
    assert discarded.stop_reason == "max_tokens" and not discarded.error
    assert discarded.extensions
    guard = discarded.extensions["ai.fast-agent"]["repetition_guard"]
    assert guard["discarded"] and guard["discard_reason"] == "reasoning_exhaustion"


@pytest.mark.parametrize("provider", [GenericLLM, GroqLLM])
@pytest.mark.parametrize("setting", ["true", "false"])
async def test_exhaustion_setting_keeps_exact_repetition_recovery(
    provider: type[OpenAILLM], setting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REPETITION_GUARD__RECOVER_REASONING_EXHAUSTION", setting)
    chat = _Chat(rejects=1)
    llm = _groq(chat, monkeypatch) if provider is GroqLLM else _generic(chat, monkeypatch)
    reply = await llm.generate([Prompt.user("hello")], tools=[_LOOKUP])
    assert reply.first_text() == "accepted"
    original, retry = chat.bodies
    assert original == retry
    assert "recover_reasoning_exhaustion" not in original


@pytest.mark.parametrize(("enabled", "request_override"), [("false", True), ("true", False)])
async def test_groq_respects_global_and_request_opt_out(
    enabled: str, request_override: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REPETITION_GUARD__ENABLED", enabled)

    async def emit(self: _Stream) -> AsyncIterator[bytes]:
        yield _chunk({"role": "assistant"})
        for _ in range(4):
            yield _chunk({"reasoning_content": _CYCLE * 128})
        yield _chunk({"content": "accepted"}, finish="stop")
        yield _chunk(None, tokens=2)
        yield b"data: [DONE]\n\n"

    monkeypatch.setattr(_Stream, "__aiter__", emit)
    chat = _Chat(rejects=0)
    llm = _groq(chat, monkeypatch)
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))
    reply = await llm.generate(
        [Prompt.user("hello")], RequestParams(repetition_guard=request_override), tools=[_LOOKUP]
    )

    assert len(chat.bodies) == 1
    assert "rollback" not in events
    assert reply.stop_reason == LlmStopReason.END_TURN and reply.first_text() == "accepted"


@pytest.mark.parametrize(
    ("content", "skip"),
    [(None, "recovery_disabled"), ("partial answer", "visible_content")],
)
async def test_disabled_exhaustion_recovery_classifies_and_preserves_output(
    content: str | None,
    skip: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("REPETITION_GUARD", raising=False)
    monkeypatch.setenv("REPETITION_GUARD__RECOVER_REASONING_EXHAUSTION", "false")
    chat = _LengthChat(delta={"content": content} if content else None)
    llm = _generic(chat, monkeypatch)
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))
    output = tmp_path / "disabled-recovery.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("test", ["hello"]):
            reply = await llm.generate([Prompt.user("hello")], tools=[_LOOKUP])

    assert len(chat.bodies) == 1
    assert "rollback" not in events
    assert reply.stop_reason == LlmStopReason.MAX_TOKENS
    if content:
        assert reply.first_text() == content
    assert [turn.discarded for turn in llm.usage_accumulator.turns] == [False]
    (step,) = [step for step in _validated_run(output).steps if step.source == "agent"]
    assert step.stop_reason == "max_tokens" and not step.error
    _assert_usage(step, "reported", 65_536)
    assert step.extensions
    guard = step.extensions["ai.fast-agent"]["repetition_guard"]
    assert guard["length_recovery_skip"] == skip
    assert not guard["discarded"]


async def test_length_repeated_on_usage_frame_is_one_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chat = _LengthChat(repeat_finish=True)
    llm = _glm(chat, monkeypatch)
    output = tmp_path / "trailer.atif.jsonl"
    messages = [Prompt.user("hello"), *_exchange(1)]
    async with trace.capture_run(output):
        with trace.invocation("test", messages):
            reply = await llm.generate(messages, tools=[_LOOKUP])
    first, second = [s for s in _validated_run(output).steps if s.source == "agent"]
    assert first.extensions and second.extensions
    assert (
        first.extensions["ai.fast-agent"]["repetition_guard"]["length_trailer"] == "repeated_length"
    )
    assert "length_trailer" not in second.extensions["ai.fast-agent"]["repetition_guard"]
    assert len(chat.bodies) == 2
    assert chat.bodies[0]["messages"][-1]["role"] == "tool"
    assert chat.bodies[1]["messages"][:-1] == chat.bodies[0]["messages"]
    assert reply.stop_reason == LlmStopReason.TOOL_USE
    assert [t.completion.total for t in llm.usage_accumulator.turns] == [chat.tokens, 23]


async def test_length_veto_is_audited_without_provider_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chat = _LengthChat(delta={"refusal": "do not copy this"})
    llm = _glm(chat, monkeypatch)
    output = tmp_path / "veto.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("test", ["hello"]):
            await llm.generate([Prompt.user("hello")], tools=[_LOOKUP])
    assert len(chat.bodies) == 1
    run = _validated_run(output)
    assert run.trajectory.status == "failed"
    step = run.steps[-1]
    assert step.stop_reason == "max_tokens" and not step.error
    assert step.extensions
    guard = step.extensions["ai.fast-agent"]["repetition_guard"]
    assert guard["length_recovery_skip"] == "interrupted"
    assert "do not copy this" not in str(guard)


async def test_reasoning_limit_recovery_has_no_transport_resend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Unavailable(_LengthChat):
        def respond(self, request: httpx2.Request) -> httpx2.Response:
            if len(self.bodies) == 1:
                self.bodies.append(json.loads(request.content))
                return httpx2.Response(503, json={"error": {"message": "service unavailable"}})
            return super().respond(request)

    chat = Unavailable()
    llm = _glm(chat, monkeypatch)
    llm.retry_count = 2
    llm.retry_backoff_seconds = 0
    output = tmp_path / "unavailable.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("test", ["hello"]):
            reply = await llm.generate([Prompt.user("hello")], tools=[_LOOKUP])
    assert len(chat.bodies) == 2
    assert reply.stop_reason == LlmStopReason.ERROR
    run = _validated_run(output)
    first, failed = [s for s in run.steps if s.source == "agent"]
    _assert_usage(first, "reported", chat.tokens)
    assert failed.error and failed.error.code == "provider_error"
    assert not failed.metrics or failed.metrics.output_tokens is None


async def test_second_reasoning_only_limit_is_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chat = _LengthChat(twice=True)
    llm = _glm(chat, monkeypatch)
    llm.retry_count = 2
    output = tmp_path / "twice.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("test", ["hello"]):
            reply = await llm.generate([Prompt.user("hello")], tools=[_LOOKUP])
    run = _validated_run(output)
    assert run.trajectory.status == "failed"
    first, last = [s for s in run.steps if s.source == "agent"]
    assert first.stop_reason == last.stop_reason == "max_tokens"
    assert last.extensions
    guard = last.extensions["ai.fast-agent"]["repetition_guard"]
    assert guard["cause"] == "reasoning_exhaustion" and not guard["discarded"]
    assert guard["length_recovery_skip"] == "recovery_exhausted"
    assert not last.error and not first.error
    assert reply.stop_reason == LlmStopReason.MAX_TOKENS
    assert len(chat.bodies) == 2
    assert [t.completion.total for t in llm.usage_accumulator.turns] == [65_536, 65_536]
    assert "Runtime recovery note" not in str(llm.history.get())


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"delta": {"content": "partial answer"}}, id="visible-content"),
        pytest.param({"delta": {"refusal": "declined"}}, id="refusal"),
        pytest.param({"tokens": 65_535, "reasoning": 65_535}, id="below-threshold"),
        pytest.param({"reasoning": 65_519}, id="17-token-margin"),
        pytest.param({"reasoning": 65_537}, id="reasoning-exceeds-completion"),
        pytest.param({"reasoning": None}, id="missing-reasoning-count"),
        pytest.param({"receipt": "missing"}, id="missing-usage"),
        pytest.param({"receipt": "partial"}, id="partial-usage"),
        pytest.param({"total_tokens": 65_536}, id="inconsistent-total"),
    ],
)
async def test_length_requires_unambiguous_reasoning_only_receipt(
    kwargs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REPETITION_GUARD__RECOVER_REASONING_EXHAUSTION", "true")
    chat = _LengthChat(**kwargs)
    llm = _generic(chat, monkeypatch)
    reply = await llm.generate([Prompt.user("hello")], tools=[_LOOKUP])
    assert len(chat.bodies) == 1
    assert reply.stop_reason == LlmStopReason.MAX_TOKENS
    if content := chat.delta.get("content"):
        assert reply.first_text() == content


async def test_length_during_tool_call_keeps_existing_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = {
        "index": 0,
        "id": "call-1",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{"},
    }
    chat = _LengthChat(delta={"tool_calls": [call]})
    llm = _glm(chat, monkeypatch)
    with pytest.raises(RuntimeError, match="tool call never finished"):
        await llm.generate([Prompt.user("hello")], tools=[_LOOKUP])
    assert len(chat.bodies) == 1


@pytest.mark.parametrize("setting", ["true", "false"])
@pytest.mark.parametrize(
    ("case", "skip"),
    [
        ("no_tools", "no_tools"),
        ("explicit_limit", "explicit_limit"),
        ("disabled", None),
        ("no_budget", "no_budget"),
        ("sink", "unsafe_replay"),
        ("unmetered", "incomplete_receipt"),
        ("structured", "structured"),
    ],
)
async def test_reasoning_limit_respects_request_and_replay_policy(
    setting: str, case: str, skip: str | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("REPETITION_GUARD__RECOVER_REASONING_EXHAUSTION", setting)
    chat = _LengthChat(receipt="missing" if case == "unmetered" else "final")
    llm = _generic(chat, monkeypatch)
    params = RequestParams()
    tools = [] if case == "no_tools" else [_LOOKUP]
    if case == "explicit_limit":
        params.max_tokens = chat.tokens
    elif case == "disabled":
        params.repetition_guard = False
    elif case == "no_budget":
        assert llm.context.config
        llm.context.config.repetition_guard.max_replacements = 0
    elif case == "structured":
        params.response_format = {"type": "json_object"}

    output = tmp_path / "policy.atif.jsonl"
    async with trace.capture_run(output):
        with trace.invocation("test", ["hello"]):
            if case == "sink":
                with prevent_repetition_replay():
                    reply = await llm.generate([Prompt.user("hello")], params, tools=tools)
            else:
                reply = await llm.generate([Prompt.user("hello")], params, tools=tools)
    run = _validated_run(output)
    assert run.trajectory.status == "failed"
    last = run.steps[-1]
    assert last.extensions
    guard = last.extensions["ai.fast-agent"].get("repetition_guard")
    if skip is None:
        assert guard is None
    else:
        assert guard is not None and guard["length_recovery_skip"] == skip
    assert len(chat.bodies) == 1
    assert reply.stop_reason == LlmStopReason.MAX_TOKENS
    assert not any(turn.discarded for turn in llm.usage_accumulator.turns)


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
    settings = Settings(_env_file=None, generic=GenericSettings(base_url=_ENDPOINT))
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


@pytest.mark.parametrize("provider", [GenericLLM, GroqLLM])
async def test_nonstream_replacement_retains_final_receipt_and_stays_nonstream(
    provider: type[OpenAILLM], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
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
    llm = _groq(chat, monkeypatch) if provider is GroqLLM else _generic(chat, monkeypatch)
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
