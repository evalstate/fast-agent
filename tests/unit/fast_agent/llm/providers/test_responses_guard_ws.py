from __future__ import annotations

import json
from collections import deque
from typing import TYPE_CHECKING, Any, cast

import pytest
import pytest_asyncio
from mcp import Tool
from test_responses_websocket import (
    _COPILOT_HEADERS_FRAME,
    _CapturingLogger,
    _FakeResponsesClient,
    _FakeSession,
    _FakeWebSocket,
    _ws_event,
)

from fast_agent.config import Settings
from fast_agent.context import Context
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.openai.responses_websocket import ManagedWebSocketConnection
from fast_agent.llm.repetition import RepetitionError
from fast_agent.mcp.prompt import Prompt
from fast_agent.types import LlmStopReason, RequestParams

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from types import SimpleNamespace


_LOOKUP = Tool(name="lookup", input_schema={"type": "object", "properties": {}})


class _GuardWebSocketLLM(ResponsesLLM):
    def __init__(self) -> None:
        super().__init__(
            context=Context(config=Settings.model_construct()),
            model="gpt-5.2",
            transport="auto",
        )
        self.logger = cast("Any", _CapturingLogger())
        self.retry_count = 2
        self.retry_backoff_seconds = 0
        self.peers: deque[_FakeWebSocket] = deque()
        self.connections: list[ManagedWebSocketConnection] = []

    def _responses_client(self) -> Any:
        return _FakeResponsesClient()

    def _base_url(self) -> str:
        return "https://api.openai.com/v1"

    def _build_websocket_headers(self) -> dict[str, str]:
        return {}

    async def _create_websocket_connection(
        self, url: str, headers: dict[str, str], timeout_seconds: float | None
    ) -> ManagedWebSocketConnection:
        if self.connections:
            assert self.connections[-1].websocket.closed, "interrupted peer was not released"
        assert self.peers, "unexpected WebSocket reconnect"
        connection = ManagedWebSocketConnection(
            session=_FakeSession(), websocket=self.peers.popleft()
        )
        self.connections.append(connection)
        return connection

    async def _responses_completion_sse(self, **kwargs: Any) -> Any:
        pytest.fail("unexpected SSE fallback")

    def queue_peer(self, *frames: SimpleNamespace) -> _FakeWebSocket:
        peer = _FakeWebSocket(list(frames))
        self.peers.append(peer)
        return peer


@pytest_asyncio.fixture
async def llm(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_GuardWebSocketLLM]:
    monkeypatch.setattr(
        "fast_agent.llm.provider.openai.responses._stream_capture_filename", lambda turn: None
    )
    model = _GuardWebSocketLLM()
    try:
        yield model
    finally:
        await model.close()


def _reasoning_delta(delta: str) -> SimpleNamespace:
    return _ws_event(
        {
            "type": "response.reasoning_text.delta",
            "item_id": "rs_test",
            "output_index": 0,
            "content_index": 0,
            "sequence_number": 1,
            "delta": delta,
        }
    )


def _usage(output: int, reasoning: int = 0) -> dict[str, Any]:
    return {
        "input_tokens": 5,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": output,
        "output_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": 5 + output,
    }


def _completed(response_id: str, text: str) -> SimpleNamespace:
    return _ws_event(
        {
            "type": "response.completed",
            "response": {
                "id": response_id,
                "status": "completed",
                "output": [
                    {
                        "id": f"msg_{response_id}",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                ],
                "usage": _usage(7),
            },
        }
    )


def _reasoning_limit() -> tuple[SimpleNamespace, SimpleNamespace]:
    return _reasoning_delta("Consider one possible lookup."), _ws_event(
        {
            "type": "response.incomplete",
            "response": {
                "id": "resp_limit",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
                "usage": _usage(65_536, reasoning=65_526),
            },
        }
    )


def _request(peer: _FakeWebSocket) -> dict[str, Any]:
    (payload,) = peer.sent_payloads
    return json.loads(payload)


@pytest.mark.asyncio
async def test_ws_exact_reasoning_repetition_retries_unchanged_on_fresh_peer(
    llm: _GuardWebSocketLLM,
) -> None:
    rejected = llm.queue_peer(_reasoning_delta("x" * 4096), _completed("resp_bad", "too late"))
    replacement = llm.queue_peer(_completed("resp_ok", "accepted"))
    events: list[str] = []
    llm.add_stream_listener(lambda chunk: events.append(chunk.event))

    reply = await llm.generate([Prompt.user("Try a synthetic request")])

    assert reply.stop_reason == LlmStopReason.END_TURN
    assert reply.first_text() == "accepted"
    assert events.count("rollback") == 1
    assert len(llm.connections) == 2
    assert rejected.closed and not replacement.closed
    assert _request(rejected) == _request(replacement)
    assert "previous_response_id" not in _request(replacement)
    # The first peer was stopped before any usage receipt, so only the accepted call is metered.
    (turn,) = llm.usage_accumulator.turns
    assert (turn.prompt.total, turn.completion.total, turn.discarded) == (5, 7, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame", "should_retry"),
    [
        (_COPILOT_HEADERS_FRAME, True),
        ({**_COPILOT_HEADERS_FRAME, "extension": {}}, False),
        ({"headers": []}, False),
    ],
    ids=["headers-only", "unknown-extension", "malformed-headers"],
)
async def test_ws_guard_treats_only_headers_frame_as_neutral(
    llm: _GuardWebSocketLLM, frame: dict[str, Any], should_retry: bool
) -> None:
    first = llm.queue_peer(
        _ws_event(frame), _reasoning_delta("x" * 4096), _completed("resp_first", "first")
    )
    if should_retry:
        llm.queue_peer(_completed("resp_retry", "retried"))

    reply = await llm.generate([Prompt.user("Try a synthetic request")])

    assert reply.first_text() == ("retried" if should_retry else "first")
    assert first.closed is should_retry


@pytest.mark.asyncio
async def test_ws_unconfirmed_close_prevents_replacement(
    llm: _GuardWebSocketLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    peer = llm.queue_peer(_reasoning_delta("x" * 4096))

    async def fail() -> None:
        raise OSError("cannot confirm socket closure")

    monkeypatch.setattr(peer, "close", fail)
    monkeypatch.setattr(
        "fast_agent.llm.provider.openai.responses_websocket.block_fast_exit", lambda reason: None
    )
    with pytest.raises(RepetitionError, match="repetition_unsafe_replay"):
        await llm.generate([Prompt.user("Try a synthetic request")])
    assert len(llm.connections) == 1
    assert llm.connections[0].session.closed


@pytest.mark.asyncio
async def test_ws_terminal_output_text_is_preserved(llm: _GuardWebSocketLLM) -> None:
    _, terminal = _reasoning_limit()
    payload = json.loads(terminal.data)
    payload["response"]["output_text"] = "partial answer"
    llm.queue_peer(_ws_event(payload))
    reply = await llm.generate([Prompt.user("Try a synthetic request")], tools=[_LOOKUP])
    assert reply.stop_reason == LlmStopReason.MAX_TOKENS
    assert reply.first_text() == "partial answer"
    assert len(llm.connections) == 1


@pytest.mark.asyncio
async def test_ws_explicit_extra_body_limit_matching_catalog_is_respected(
    llm: _GuardWebSocketLLM,
) -> None:
    cap = llm.default_request_params.max_tokens
    assert cap is not None
    llm.queue_peer(*_reasoning_limit())
    params = RequestParams(metadata={"extra_body": {"max_output_tokens": cap}})
    reply = await llm.generate([Prompt.user("Try a synthetic request")], params, tools=[_LOOKUP])
    assert reply.stop_reason == LlmStopReason.MAX_TOKENS
    assert len(llm.connections) == 1


@pytest.mark.asyncio
async def test_ws_reasoning_limit_with_tools_retries_once_on_fresh_peer(
    llm: _GuardWebSocketLLM,
) -> None:
    limited = llm.queue_peer(*_reasoning_limit())
    replacement = llm.queue_peer(_completed("resp_ok", "accepted"))

    reply = await llm.generate([Prompt.user("Try a synthetic request")], tools=[_LOOKUP])

    assert reply.first_text() == "accepted"
    # The recovery note must not become part of the socket’s continuation state.
    assert limited.closed and replacement.closed
    original, recovered = _request(limited), _request(replacement)
    assert original["tools"][0]["name"] == "lookup"
    *prefix, note = recovered["input"]
    assert {**recovered, "input": prefix} == original
    assert note["role"] == "user"
    assert "Runtime recovery note" in json.dumps(note["content"])
    assert [(t.completion.total, t.discarded) for t in llm.usage_accumulator.turns] == [
        (65_536, True),
        (7, False),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("exact", [False, True], ids=["length", "exact"])
async def test_ws_reasoning_guard_does_not_replay_a_continuation(
    llm: _GuardWebSocketLLM, exact: bool
) -> None:
    stopped = (
        (_reasoning_delta("x" * 4096), _completed("resp_bad", "too late"))
        if exact
        else _reasoning_limit()
    )
    peer = llm.queue_peer(_completed("resp_first", "first answer"), *stopped)
    initial = Prompt.user("Initial request")
    first = await llm.generate([initial], tools=[_LOOKUP])
    messages = [initial, first, Prompt.user("Follow-up")]

    if exact:
        with pytest.raises(RepetitionError, match="repetition_unsafe_replay"):
            await llm.generate(messages, tools=[_LOOKUP])
    else:
        reply = await llm.generate(messages, tools=[_LOOKUP])
        assert reply.stop_reason == LlmStopReason.MAX_TOKENS

    assert len(llm.connections) == 1
    original, continuation = map(json.loads, peer.sent_payloads)
    assert "previous_response_id" not in original
    assert continuation["previous_response_id"] == "resp_first"


@pytest.mark.asyncio
async def test_ws_reasoning_limit_recovery_failure_does_not_reconnect_or_fallback(
    llm: _GuardWebSocketLLM,
) -> None:
    limited = llm.queue_peer(*_reasoning_limit())
    failed = llm.queue_peer(
        _ws_event(
            {
                "type": "error",
                "error": {
                    "code": "websocket_connection_limit_reached",
                    "message": "Connection unavailable",
                },
            }
        )
    )

    reply = await llm.generate([Prompt.user("Try a synthetic request")], tools=[_LOOKUP])

    assert reply.stop_reason == LlmStopReason.ERROR
    assert len(llm.connections) == 2
    assert limited.closed and failed.closed
    assert "Runtime recovery note" in json.dumps(_request(failed)["input"])
    (turn,) = llm.usage_accumulator.turns
    assert (turn.completion.total, turn.discarded) == (65_536, True)
