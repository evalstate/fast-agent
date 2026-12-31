"""Exercise the Responses repetition guard from SDK wire input through published ATIF."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal

import atif
import httpx2
import pytest
from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument
from mcp import Tool
from openai import AsyncOpenAI

from fast_agent import trace
from fast_agent.config import OpenAISettings, OpenResponsesSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM
from fast_agent.llm.provider.openai.openresponses import OpenResponsesLLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.openai.xai_responses import XAIResponsesLLM
from fast_agent.llm.repetition import RepetitionError, prevent_repetition_replay
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.trace.writer import journal_path
from fast_agent.types import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from atif.v2 import Step, TrajectoryWithSteps


pytestmark = pytest.mark.asyncio

_ENDPOINT = "https://offline.invalid/v1"
_CYCLE = "hiddenXY"
_SECRETS = ("discarded-prose", "enc-private", _CYCLE)
_LOOKUP = Tool(name="lookup", input_schema={"type": "object"})
_LIMIT = 65_536

Script = Literal[
    "loop", "tool_loop", "summary_loop", "tail", "accept", "sparse", "raw", "tool", "limit"
]


def _usage(tokens: int, reasoning: int = 0) -> dict[str, Any]:
    return {
        "input_tokens": 5,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": 5 + tokens,
    }


def _message(item_id: str, text: str, index: int) -> tuple[list[dict], list[dict], dict]:
    """Return (opening events, closing events, final item) for one streamed text message."""
    item = {"type": "message", "id": item_id, "role": "assistant", "status": "completed"}
    done = {**item, "content": [{"type": "output_text", "text": text, "annotations": []}]}
    where = {"item_id": item_id, "output_index": index, "content_index": 0}
    opening = [
        {
            "type": "response.output_item.added",
            "output_index": index,
            "item": {**item, "status": "in_progress", "content": []},
        },
        {
            "type": "response.content_part.added",
            "part": {"type": "output_text", "text": "", "annotations": []},
            **where,
        },
        {"type": "response.output_text.delta", "delta": text, "logprobs": [], **where},
    ]
    return opening, [_done(index, done)], done


def _done(index: int, item: dict[str, Any]) -> dict[str, Any]:
    return {"type": "response.output_item.done", "output_index": index, "item": item}


def _added(index: int, item: dict[str, Any]) -> dict[str, Any]:
    return {"type": "response.output_item.added", "output_index": index, "item": item}


def _call(call_id: str, arguments: str = "{}") -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": "lookup",
        "arguments": arguments,
        "status": "completed",
    }


class _Stream(httpx2.AsyncByteStream):
    def __init__(self, number: int, script: Script, owner: _Responses) -> None:
        self.number = number
        self.script = script
        self.owner = owner

    def response(self, status: str, output: list[dict[str, Any]], **extra: Any) -> dict:
        return {
            "id": f"resp_{self.number}",
            "object": "response",
            "created_at": 0,
            "status": status,
            "model": "synthetic",
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            **extra,
        }

    def _completed(self, output: list[dict[str, Any]], tokens: int) -> dict[str, Any]:
        response = self.response("completed", output, usage=_usage(tokens))
        return {"type": "response.completed", "response": response}

    def _scripted(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return events before and after the point a guard should stop reading."""
        n = self.number
        if self.script == "raw":
            completed = self._completed([], 2)
            completed["response"].update(output=None, output_text="accepted")
            return [completed], []
        if self.script in ("accept", "sparse"):
            opening, closing, item = _message(f"msg_{n}", "accepted", 0)
            completed = self._completed([item], 2)
            if self.script == "sparse":
                completed["response"]["output"] = None
            return [*opening, *closing, completed], []
        if self.script == "tool":
            call = _call("lookup-1")
            return [_added(0, call), _done(0, call), self._completed([call], 23)], []
        if self.script == "limit":
            return self.owner.limit_events(self), []
        # Exact loops arrive as raw reasoning deltas, after discardable visible prose.
        raw = self.script != "summary_loop"
        text = ("!" if self.script == "tail" else "") + _CYCLE * 512
        reasoning = {"type": "reasoning", "id": f"rs_{n}", "summary": [], "content": []}
        final_reasoning = {
            **reasoning,
            "summary": [] if raw else [{"type": "summary_text", "text": text}],
            "content": [{"type": "reasoning_text", "text": text}] if raw else [],
        }
        loop = {
            "type": "response.reasoning_text.delta"
            if raw
            else "response.reasoning_summary_text.delta",
            "item_id": f"rs_{n}",
            "output_index": 0,
            "content_index": 0,
            "summary_index": 0,
            "delta": _CYCLE * 128,
        }
        if self.script == "tail":
            # The leading character pushes the match one past the last detector stride.
            loop["delta"] = text
            return [_added(0, reasoning), loop, self._completed([final_reasoning], 2000)], []
        opening, closing, message = _message(f"msg_{n}", "discarded-prose", 1)
        output = [final_reasoning, message]
        before = [_added(0, reasoning), *opening]
        after = [_done(0, final_reasoning), *closing]
        if self.script == "tool_loop":
            call = _call("prior-call", '{"arg":"seen"}')
            before += [
                _added(2, {**call, "arguments": "", "status": "in_progress"}),
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": call["id"],
                    "output_index": 2,
                    "delta": call["arguments"],
                },
            ]
            after.append(_done(2, call))
            output.append(call)
        return [*before, *([loop] * 4)], [*after, self._completed(output, 2)]

    async def __aiter__(self) -> AsyncIterator[bytes]:
        before, after = self._scripted()
        created = {"type": "response.created", "response": self.response("in_progress", [])}
        if self.script == "sparse":
            del created["response"]["output"]
        for number, event in enumerate([created, *before, None, *after]):
            if event is None:
                if after:
                    self.owner.events.append("read past match")
                continue
            payload = json.dumps({**event, "sequence_number": number})
            yield f"event: {event['type']}\ndata: {payload}\n\n".encode()

    async def aclose(self) -> None:
        self.owner.events.append("close")


class _Responses:
    """Simulated Responses endpoint returning one scripted SSE stream per request."""

    def __init__(
        self,
        *scripts: Script,
        limit_output: list[dict[str, Any]] | None = None,
        reasoning_tokens: int = _LIMIT,
    ) -> None:
        self.scripts = scripts
        self.limit_output = limit_output
        self.reasoning_tokens = reasoning_tokens
        self.bodies: list[dict[str, Any]] = []
        self.events: list[str] = []

    def limit_events(self, stream: _Stream) -> list[dict[str, Any]]:
        encrypted = {"type": "reasoning", "id": "rs_limit", "summary": []}
        output = (
            [{**encrypted, "encrypted_content": "enc-private"}]
            if self.limit_output is None
            else self.limit_output
        )
        response = stream.response(
            "incomplete",
            output,
            incomplete_details={"reason": "max_output_tokens"},
            usage=_usage(_LIMIT, self.reasoning_tokens),
        )
        items = [e for i, item in enumerate(output) for e in (_added(i, item), _done(i, item))]
        return [*items, {"type": "response.incomplete", "response": response}]

    def respond(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        self.events.append("dispatch")
        number = len(self.bodies)
        script = self.scripts[min(number, len(self.scripts)) - 1]
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_Stream(number, script, self),
        )

    def client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key="offline",
            base_url=_ENDPOINT,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.respond)),
            max_retries=0,
        )


def _llm(
    server: _Responses,
    monkeypatch: pytest.MonkeyPatch,
    *,
    provider: type[ResponsesLLM] = ResponsesLLM,
    model: str = "synthetic",
    enabled: bool = True,
    recover: bool = True,
) -> ResponsesLLM:
    settings = Settings(
        _env_file=None,
        responses=OpenAISettings(api_key="offline", base_url=_ENDPOINT),
        openresponses=OpenResponsesSettings(api_key="offline", base_url=_ENDPOINT),
    )
    settings.repetition_guard.enabled = enabled
    settings.repetition_guard.recover_reasoning_exhaustion = recover
    llm = provider(
        context=Context(config=settings),
        model=model,
        context_window=131_072,
        transport="sse",
        web_search=False,
    )
    monkeypatch.setattr(llm, "_responses_client", server.client)
    llm.retry_count = 0
    return llm


async def _generate(
    llm: ResponsesLLM,
    output: Path,
    params: RequestParams | None = None,
    tools: list[Tool] | None = None,
    *,
    sink: bool = False,
):
    messages = [Prompt.user("hello")]
    async with trace.capture_run(output):
        with trace.invocation("test", messages):
            if sink:
                with prevent_repetition_replay():
                    return await llm.generate(messages, params, tools=tools)
            return await llm.generate(messages, params, tools=tools)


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
    return run


def _agent_steps(output: Path) -> list[Step]:
    return [step for step in _validated_run(output).steps if step.source == "agent"]


def _guard(step: Step) -> dict[str, Any] | None:
    assert step.extensions
    return step.extensions["ai.fast-agent"].get("repetition_guard")


def _assert_usage(step: Step, status: str, tokens: int | None) -> None:
    assert step.extensions and step.extensions["ai.fast-agent"]["usage_status"] == status
    assert step.metrics and step.metrics.output_tokens == tokens


def _assert_appended_note(original: dict[str, Any], recovery: dict[str, Any]) -> str:
    *prefix, note = recovery["input"]
    assert {**recovery, "input": prefix} == original
    assert note["role"] == "user"
    return json.dumps(note["content"])


def _assert_request_shape(body: dict[str, Any]) -> None:
    assert body["store"] is False and body["stream"] is True
    assert "repetition_guard" not in body
    assert not any(tool.get("type") == "web_search" for tool in body.get("tools", []))


@pytest.mark.parametrize("script", ["sparse", "raw"])
async def test_openresponses_preserves_sparse_output_with_guard_enabled(
    script: Script, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _Responses(script)
    llm = _llm(server, monkeypatch, provider=OpenResponsesLLM)
    reply = await _generate(llm, tmp_path / "sparse.atif.jsonl")
    assert reply.first_text() == "accepted"
    assert len(server.bodies) == 1


# Exact repetition


async def test_loop_detected_after_terminal_receipt_keeps_complete_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    llm = _llm(_Responses("tail", "accept"), monkeypatch)
    output = tmp_path / "tail.atif.jsonl"
    await _generate(llm, output)
    discarded, accepted = _agent_steps(output)
    guard = _guard(discarded)
    assert guard and guard["discarded"] and guard["output_complete"]
    _assert_usage(discarded, "reported", 2000)
    assert accepted.message_text == "accepted"


@pytest.mark.parametrize(
    "provider", [ResponsesLLM, OpenResponsesLLM, CodexResponsesLLM, XAIResponsesLLM]
)
async def test_reasoning_text_loop_recovers_after_two_rejections(
    provider: type[ResponsesLLM], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _Responses("loop", "loop", "accept")
    llm = _llm(server, monkeypatch, provider=provider)
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))
    output = tmp_path / "recovered.atif.jsonl"
    reply = await _generate(llm, output, tools=[_LOOKUP])

    assert server.events == ["dispatch", "close"] * 3
    assert events.count("rollback") == 2
    original, unchanged, hinted = server.bodies
    _assert_request_shape(original)
    assert original == unchanged
    assert "Start fresh" in _assert_appended_note(original, hinted)
    _assert_redacted(json.dumps(server.bodies))
    assert reply.first_text() == "accepted" and not reply.tool_calls
    assert reply.stop_reason == LlmStopReason.END_TURN
    _assert_redacted(str(llm.history.get()))
    _assert_redacted(reply.model_dump_json())
    assert "Start fresh" not in str(llm.history.get())
    assert [turn.discarded for turn in llm.usage_accumulator.turns] == [False]

    run = _validated_run(output)
    assert run.trajectory.status == "completed"
    steps = [step for step in run.steps if step.source == "agent"]
    assert len(steps) == 3
    ids = set()
    for generation, step in enumerate(steps, 1):
        guard = _guard(step)
        assert guard and guard["generation"] == generation
        assert guard["hint_index"] == (0, 0, 1)[generation - 1]
        assert guard["discarded"] is (generation < 3)
        assert step.metrics and step.metrics.response_id
        ids.add(step.metrics.response_id)
        if generation < 3:
            assert step.stop_reason == "errored"
            assert step.error and step.error.code == "repetition"
            assert not guard["output_complete"]
            assert not step.content and not step.actions and step.modified_fields
            assert (guard["period"], guard["offset"], guard["window"]) == (8, 4096, 4096)
    assert len(ids) == 3
    _assert_usage(steps[0], "unknown", None)
    _assert_usage(steps[-1], "reported", 2)
    assert steps[-1].message_text == "accepted"


@pytest.mark.parametrize(
    ("script", "enabled", "request_override"),
    [
        pytest.param("summary_loop", True, None, id="summary-only"),
        pytest.param("tool_loop", True, None, id="after-tool-frames"),
        pytest.param("loop", False, True, id="global-opt-out"),
        pytest.param("loop", True, False, id="request-opt-out"),
    ],
)
async def test_loop_without_intervention_reads_to_completion(
    script: Script,
    enabled: bool,
    request_override: bool | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server = _Responses(script, "accept")
    llm = _llm(server, monkeypatch, enabled=enabled)
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))
    output = tmp_path / "unguarded.atif.jsonl"
    params = RequestParams(repetition_guard=request_override)
    reply = await _generate(llm, output, params, [_LOOKUP])
    assert server.events == ["dispatch", "read past match", "close"]
    assert "rollback" not in events
    assert reply.stop_reason != LlmStopReason.ERROR
    if script == "tool_loop":
        # Tool frames were already observed; the call is kept rather than replayed.
        assert list(reply.tool_calls or {}) == ["prior-call"]
    document = atif.load(output)
    assert isinstance(document, AtifTrajectoriesDocument)
    (step,) = [s for s in document.trajectories[0].steps if s.source == "agent"]
    assert not step.error


async def test_loop_under_unsafe_replay_raises_without_resend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _Responses("loop", "accept")
    llm = _llm(server, monkeypatch)
    output = tmp_path / "sink.atif.jsonl"
    with pytest.raises(RepetitionError) as exc:
        await _generate(llm, output, tools=[_LOOKUP], sink=True)
    assert exc.value.code == "repetition_unsafe_replay"
    assert server.events == ["dispatch", "close"]
    run = _validated_run(output)
    assert run.trajectory.error and run.trajectory.error.code == exc.value.code


async def test_codex_discarded_turn_state_does_not_enter_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _Responses("loop", "accept")
    llm = _llm(server, monkeypatch, provider=CodexResponsesLLM)
    assert isinstance(llm, CodexResponsesLLM)
    respond = server.respond

    def issue_turn_state(request: httpx2.Request) -> httpx2.Response:
        assert "x-codex-turn-state" not in request.headers
        llm._observe_response_headers({"x-codex-turn-state": f"state-{len(server.bodies)}"})
        return respond(request)

    monkeypatch.setattr(server, "respond", issue_turn_state)
    reply = await _generate(llm, tmp_path / "codex.atif.jsonl")
    assert reply.first_text() == "accepted"
    assert llm._turn_state == "state-1"


async def test_failed_exact_replacement_cannot_rebuild_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _Responses("loop", "accept")
    llm = _llm(server, monkeypatch)
    llm.retry_count = 2
    respond = server.respond
    calls = 0

    def unavailable(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls == 2:
            return httpx2.Response(503, json={"error": {"message": "unavailable"}})
        return respond(request)

    monkeypatch.setattr(server, "respond", unavailable)
    reply = await _generate(llm, tmp_path / "failed.atif.jsonl")
    assert reply.stop_reason == LlmStopReason.ERROR
    assert calls == 2


@pytest.mark.parametrize("provider", [ResponsesLLM, OpenResponsesLLM])
async def test_cleanup_failure_does_not_resend_rejected_stream(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: type[ResponsesLLM]
) -> None:
    async def fail_close(self: _Stream) -> None:
        raise OSError("cannot confirm stream closure")

    monkeypatch.setattr(_Stream, "aclose", fail_close)
    server = _Responses("loop", "accept")
    llm = _llm(server, monkeypatch, provider=provider)
    llm.retry_count = 1
    monkeypatch.setattr(llm, "_retry_wait_seconds", lambda attempt: 0.0)
    output = tmp_path / "close.atif.jsonl"
    with pytest.raises(RepetitionError, match="repetition_unsafe_replay"):
        await _generate(llm, output)
    assert len(server.bodies) == 1
    (step,) = _agent_steps(output)
    assert step.error and step.error.code == "repetition"


async def test_repeated_loop_stops_at_budget_even_with_transport_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _Responses("loop")
    llm = _llm(server, monkeypatch)
    llm.retry_count = 1
    output = tmp_path / "exhausted.atif.jsonl"
    with pytest.raises(RepetitionError, match="repetition_exhausted"):
        await _generate(llm, output)
    assert len(server.bodies) == 4
    assert len(_agent_steps(output)) == 4


# Reasoning-only output limit


_ENCRYPTED = None
_NO_REASONING: list[dict[str, Any]] = []


@pytest.mark.parametrize("limit_output", [_ENCRYPTED, _NO_REASONING], ids=["encrypted", "none"])
@pytest.mark.parametrize("next_script", ["tool", "accept"])
@pytest.mark.parametrize(
    "provider", [ResponsesLLM, OpenResponsesLLM, CodexResponsesLLM, XAIResponsesLLM]
)
async def test_reasoning_only_incomplete_recovers_once(
    provider: type[ResponsesLLM],
    limit_output: list[dict[str, Any]] | None,
    next_script: Script,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server = _Responses("limit", next_script, limit_output=limit_output)
    llm = _llm(server, monkeypatch, provider=provider)
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))
    output = tmp_path / "limit.atif.jsonl"
    reply = await _generate(llm, output, tools=[_LOOKUP])

    original, recovery = server.bodies
    _assert_request_shape(original)
    assert "max_output_tokens" not in original
    note = _assert_appended_note(original, recovery)
    assert "tool" in note
    assert "enc-private" not in json.dumps(recovery)
    assert events.count("rollback") == 1
    if next_script == "tool":
        assert reply.stop_reason == LlmStopReason.TOOL_USE
        assert list(reply.tool_calls or {}) == ["lookup-1"]
    else:
        assert reply.stop_reason == LlmStopReason.END_TURN
        assert reply.first_text() == "accepted"
    for text in (str(llm.history.get()), reply.model_dump_json()):
        assert "enc-private" not in text and note not in text
    turns = llm.usage_accumulator.turns
    assert [t.discarded for t in turns] == [True, False]
    assert turns[0].completion.total == _LIMIT and turns[0].completion.reasoning == _LIMIT

    run = _validated_run(output)
    assert run.trajectory.status == "completed"
    first, accepted = [s for s in run.steps if s.source == "agent"]
    assert first.stop_reason == "max_tokens" and not first.error
    assert not first.content and not first.actions and first.modified_fields
    discarded = _guard(first)
    assert discarded and discarded["output_complete"] is True
    assert discarded["discarded"] and discarded["discard_reason"] == "reasoning_exhaustion"
    _assert_usage(first, "reported", _LIMIT)
    assert first.metrics and first.metrics.reasoning_tokens == _LIMIT
    recovered = _guard(accepted)
    assert recovered and recovered["cause"] == recovered["hint_kind"] == "reasoning_exhaustion"
    assert recovered["hint_index"] == 1
    assert recovered["request_id"] == discarded["request_id"]
    assert recovered["last_rejected_id"] == first.metrics.response_id
    assert accepted.metrics and accepted.metrics.response_id != first.metrics.response_id
    for text in (output.read_text(), journal_path(output).read_text()):
        assert note not in text
    totals = run.trajectory.final_metrics
    assert totals and totals.total_llm_calls == 2
    assert totals.total_output_tokens == _LIMIT + (23 if next_script == "tool" else 2)


async def test_second_reasoning_only_incomplete_is_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _Responses("limit", "limit", "accept")
    llm = _llm(server, monkeypatch)
    output = tmp_path / "twice.atif.jsonl"
    reply = await _generate(llm, output, tools=[_LOOKUP])
    assert len(server.bodies) == 2
    assert reply.stop_reason == LlmStopReason.MAX_TOKENS
    assert [t.completion.total for t in llm.usage_accumulator.turns] == [_LIMIT, _LIMIT]
    assert "enc-private" not in str(llm.history.get())
    first, last = _agent_steps(output)
    assert first.stop_reason == last.stop_reason == "max_tokens"
    assert not first.error and not last.error
    guard = _guard(last)
    assert guard and guard["cause"] == "reasoning_exhaustion" and not guard["discarded"]
    assert guard["length_recovery_skip"] == "recovery_exhausted"


_HOSTED = {
    "type": "web_search_call",
    "id": "ws_1",
    "status": "completed",
    "action": {"type": "search", "query": "q"},
}
_PARTIAL = {
    "type": "message",
    "id": "msg_partial",
    "role": "assistant",
    "status": "incomplete",
    "content": [{"type": "output_text", "text": "partial answer", "annotations": []}],
}


@pytest.mark.parametrize(
    ("case", "skip"),
    [
        ("recovery_disabled", "recovery_disabled"),
        ("no_tools", "no_tools"),
        ("explicit_limit", "explicit_limit"),
        ("sink", "unsafe_replay"),
        ("hosted", "unsafe_replay"),
        ("hosted_declaration", "unsafe_replay"),
        ("stateful", "unsafe_replay"),
        ("explicit_wire_limit", "explicit_limit"),
        ("structured", "structured"),
        ("visible", "visible_content"),
        ("guard_disabled", None),
        ("partial_reasoning_count", "token_threshold"),
    ],
)
async def test_reasoning_only_incomplete_respects_policy(
    case: str, skip: str | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    limit_output = {"hosted": [_HOSTED], "visible": [_PARTIAL]}.get(case)
    server = _Responses(
        "limit",
        "tool",
        limit_output=limit_output,
        reasoning_tokens=_LIMIT - 1024 if case == "partial_reasoning_count" else _LIMIT,
    )
    llm = _llm(server, monkeypatch, recover=case != "recovery_disabled")
    params = RequestParams()
    if case == "explicit_limit":
        params.max_tokens = _LIMIT
    elif case == "guard_disabled":
        params.repetition_guard = False
    elif case == "hosted_declaration":
        llm.set_web_search_enabled(True)
    elif case == "stateful":
        params.metadata = {"conversation": "conv_123"}
    elif case == "explicit_wire_limit":
        params.metadata = {"extra_body": {"max_output_tokens": _LIMIT}}
    elif case == "structured":
        params.response_format = {"type": "json_object"}
    tools = [] if case == "no_tools" else [_LOOKUP]
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))
    output = tmp_path / "policy.atif.jsonl"
    reply = await _generate(llm, output, params, tools, sink=case == "sink")

    assert len(server.bodies) == 1
    if case == "hosted_declaration":
        assert any(tool["type"].startswith("web_search") for tool in server.bodies[0]["tools"])
    else:
        _assert_request_shape(server.bodies[0])
    assert "rollback" not in events
    assert reply.stop_reason == LlmStopReason.MAX_TOKENS
    if case == "visible":
        assert reply.first_text() == "partial answer"
    assert not any(turn.discarded for turn in llm.usage_accumulator.turns)
    (step,) = _agent_steps(output)
    assert step.stop_reason == "max_tokens" and not step.error
    _assert_usage(step, "reported", _LIMIT)
    guard = _guard(step)
    if skip is None:
        assert guard is None
    else:
        assert guard and guard["length_recovery_skip"] == skip and not guard["discarded"]


@pytest.mark.parametrize(
    "provider, model", [(ResponsesLLM, "gpt-5.2"), (XAIResponsesLLM, "grok-4.7")]
)
@pytest.mark.parametrize("limit_source", [None, "request", "metadata", "extra_body"])
async def test_catalog_output_ceiling_is_not_a_caller_cap(
    provider: type[ResponsesLLM],
    model: str,
    limit_source: str | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server = _Responses("limit", "accept")
    llm = _llm(server, monkeypatch, provider=provider, model=model)
    cap = llm.default_request_params.max_tokens
    assert cap is not None
    params = RequestParams()
    if limit_source == "request":
        params.max_tokens = cap
    elif limit_source == "metadata":
        params.metadata = {"max_output_tokens": cap}
    elif limit_source == "extra_body":
        params.metadata = {"extra_body": {"max_output_tokens": cap}}

    output = tmp_path / "catalog-limit.atif.jsonl"
    reply = await _generate(llm, output, params, [_LOOKUP])
    assert server.bodies[0]["max_output_tokens"] == cap
    if limit_source is None:
        original, recovered = server.bodies
        _assert_appended_note(original, recovered)
        assert reply.first_text() == "accepted"
    else:
        assert len(server.bodies) == 1
        assert reply.stop_reason == LlmStopReason.MAX_TOKENS
        (step,) = _agent_steps(output)
        guard = _guard(step)
        assert guard and guard["length_recovery_skip"] == "explicit_limit"
