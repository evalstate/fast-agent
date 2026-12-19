"""Provider receipts survive stream failure without relying on finalization."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest
from aiohttp import WSMsgType
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.responses import ResponseUsage

from fast_agent.config import Settings
from fast_agent.context import Context
from fast_agent.llm.provider.openai.llm_generic import GenericLLM
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider.openai.llm_openai import (
    EmptyStreamError,
    OpenAILLM,
    _OpenAICompletionRequest,
)
from fast_agent.llm.provider.openai.openresponses import OpenResponsesLLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.openai.responses_raw_stream import RawResponsesStream
from fast_agent.llm.provider.openai.responses_websocket import (
    ManagedWebSocketConnection,
    ResponsesWebSocketError,
)
from fast_agent.llm.request_params import RequestParams

if TYPE_CHECKING:
    from openai import AsyncOpenAI

    from fast_agent.llm.fastagent_llm import FastAgentLLM
    from fast_agent.llm.provider.openai.responses_websocket import ClientSessionLike, WebSocketLike
    from fast_agent.llm.usage_tracking import TurnUsage

CHAT_USAGE = {"prompt_tokens": 77, "completion_tokens": 3, "total_tokens": 80}
RESPONSES_USAGE = {
    "input_tokens": 77,
    "output_tokens": 3,
    "total_tokens": 80,
    "input_tokens_details": {"cached_tokens": 16},
    "output_tokens_details": {"reasoning_tokens": 2},
}


def _watch_receipts(
    llm: FastAgentLLM[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> list[tuple[TurnUsage, bool]]:
    seen: list[tuple[TurnUsage, bool]] = []

    def observe(turn: TurnUsage, *, partial: bool = False) -> None:
        assert not llm.usage_accumulator.turns
        seen.append((turn, partial))

    monkeypatch.setattr(llm, "_observe_stream_usage", observe)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "generic", "hf"])
async def test_chat_reports_usage_before_reading_past_the_chunk(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    model = "gpt-4.1"
    wire_model = model
    context = Context(config=Settings())
    llm: OpenAILLM
    if provider == "generic":
        llm = GenericLLM(context=context, model=model)
    elif provider == "hf":
        model = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        wire_model = f"{model}:together"
        llm = HuggingFaceLLM(context=context, model=wire_model)
    else:
        llm = OpenAILLM(context=context, model=model)
    seen = _watch_receipts(llm, monkeypatch)

    async def chunks():
        common = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": wire_model,
        }
        choice = {"index": 0, "delta": {"role": "assistant", "content": "hello"}}
        if provider == "generic":
            # Some compatible endpoints report usage on a running choice.
            yield ChatCompletionChunk.model_validate(
                {**common, "choices": [{**choice, "usage": CHAT_USAGE}]}
            )
        else:
            yield ChatCompletionChunk.model_validate(
                {**common, "choices": [{**choice, "finish_reason": "stop"}]}
            )
            assert not seen
            usage = {**CHAT_USAGE, "cost": 0.00009} if provider == "hf" else CHAT_USAGE
            yield ChatCompletionChunk.model_validate({**common, "choices": [], "usage": usage})
        [(turn, partial)] = seen
        assert (turn.prompt.total, turn.completion.total) == (77, 3)
        assert partial is (provider == "generic")
        assert turn.model == model
        if provider == "hf":
            assert turn.upstream_provider == "together"
            assert turn.cost_usd == 0.00009
        raise httpx.ReadError("truncated response")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=chunks())))
    )
    request = _OpenAICompletionRequest(
        params=RequestParams(model=model),
        model_name=model,
        messages=[],
        arguments={"model": wire_model, "messages": [], "stream": True},
    )
    with pytest.raises(httpx.ReadError, match="truncated response"):
        await llm._create_openai_streaming_response(cast("AsyncOpenAI", client), request, None)


@pytest.mark.asyncio
async def test_empty_chat_stream_closes_its_attempt_before_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "gpt-4.1"
    llm = GenericLLM(context=Context(), model=model)
    seen = _watch_receipts(llm, monkeypatch)
    common = {"id": "chatcmpl-1", "created": 0, "model": model}

    async def chunks():
        yield ChatCompletionChunk.model_validate(
            {**common, "object": "chat.completion.chunk", "choices": [], "usage": CHAT_USAGE}
        )

    retry_errors: list[BaseException] = []

    def close_attempt(error: BaseException) -> None:
        assert [(turn.total, partial) for turn, partial in seen] == [(80, False)]
        retry_errors.append(error)

    monkeypatch.setattr(llm, "_record_provider_retry", close_attempt)

    async def create(*, stream: bool, **_kwargs: Any):
        if stream:
            return chunks()
        assert len(retry_errors) == 1
        assert isinstance(retry_errors[0], EmptyStreamError)
        return ChatCompletion.model_validate(
            {
                **common,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": ""},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 0, "total_tokens": 11},
            }
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    request = _OpenAICompletionRequest(
        params=RequestParams(model=model),
        model_name=model,
        messages=[],
        arguments={"model": model, "messages": [], "stream": True},
    )
    with pytest.raises(EmptyStreamError, match="non-streaming fallback response"):
        await llm._create_openai_streaming_response(cast("AsyncOpenAI", client), request, None)
    assert [(turn.total, partial) for turn, partial in seen] == [(80, False), (11, False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [False, True], ids=["responses", "openresponses-raw"])
async def test_responses_reports_running_and_terminal_usage_before_stream_eof(
    monkeypatch: pytest.MonkeyPatch, raw: bool
) -> None:
    model = "gpt-4.1"
    llm = (OpenResponsesLLM if raw else ResponsesLLM)(context=Context(), model=model)
    seen = _watch_receipts(llm, monkeypatch)
    usage_payload = {
        **RESPONSES_USAGE,
        "input_tokens_details": {"cached_tokens": 16, "cache_write_tokens": 4},
    }

    async def events():
        for event_type, output_tokens in (("response.in_progress", 2), ("response.completed", 3)):
            usage = ResponseUsage.model_validate(
                {
                    **usage_payload,
                    "output_tokens": output_tokens,
                    "total_tokens": 77 + output_tokens,
                }
            )
            yield SimpleNamespace(
                type=event_type,
                response=SimpleNamespace(usage=usage, service_tier="flex", output=[]),
            )
        assert [(turn.completion.total, partial) for turn, partial in seen] == [
            (2, True),
            (3, False),
        ]
        turn = seen[-1][0]
        assert turn.prompt.cache_read == 16
        assert turn.prompt.cache_write == 4
        assert turn.completion.reasoning == 2
        assert turn.service_tier == "flex"
        raise httpx.ReadError("truncated response")

    stream = RawResponsesStream(events()) if raw else events()
    with pytest.raises(httpx.ReadError, match="truncated response"):
        await llm._process_stream(stream, model, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True], ids=["completed", "failed"])
async def test_websocket_terminal_frames_report_usage_even_when_raised_as_error(
    monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    model = "gpt-4.1"
    llm = ResponsesLLM(context=Context(), model=model, api_key="offline")
    seen = _watch_receipts(llm, monkeypatch)
    frame = {
        "type": "response.failed" if failed else "response.completed",
        "response": {
            "status": "failed" if failed else "completed",
            "output": [],
            "usage": RESPONSES_USAGE,
            **({"error": {"message": "remote failure"}} if failed else {}),
        },
    }
    socket = SimpleNamespace(
        closed=False,
        close=AsyncMock(),
        send_str=AsyncMock(),
        receive=AsyncMock(
            return_value=SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps(frame))
        ),
    )
    session = SimpleNamespace(closed=False, close=AsyncMock())
    monkeypatch.setattr(
        llm,
        "_create_websocket_connection",
        AsyncMock(
            return_value=ManagedWebSocketConnection(
                session=cast("ClientSessionLike", session), websocket=cast("WebSocketLike", socket)
            )
        ),
    )

    async def complete():
        return await llm._responses_completion_ws(
            input_items=[],
            request_params=RequestParams(model=model, streaming_timeout=2),
            tools=None,
            model_name=model,
        )

    try:
        if failed:
            with pytest.raises(ResponsesWebSocketError, match="remote failure"):
                await complete()
        else:
            await complete()
    finally:
        await llm.close()
    [(turn, partial)] = seen
    assert partial is False
    assert (turn.prompt.total, turn.completion.total) == (77, 3)
    assert turn.prompt.cache_read == 16
    assert turn.prompt.cache_write is None
    assert turn.completion.reasoning == 2
