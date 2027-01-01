from __future__ import annotations

import json

import pytest
from anthropic import AsyncAnthropic
from httpx2 import AsyncClient, MockTransport, Request, Response
from pydantic import BaseModel

from fast_agent.config import AnthropicSettings, Settings
from fast_agent.constants import FAST_AGENT_ERROR_CHANNEL
from fast_agent.context import Context
from fast_agent.llm.fastagent_llm import RequestParams
from fast_agent.llm.provider.anthropic.llm_anthropic import AnthropicLLM
from fast_agent.mcp.prompt import Prompt
from fast_agent.types.llm_stop_reason import LlmStopReason

MODEL = "claude-opus-5-6"


class Answer(BaseModel):
    answer: str


def _anthropic_llm(monkeypatch: pytest.MonkeyPatch, client: AsyncAnthropic) -> AnthropicLLM:
    context = Context()
    context.config = Settings(anthropic=AnthropicSettings(api_key="test-key"))
    llm = AnthropicLLM(context=context, model=MODEL)
    monkeypatch.setattr(llm, "_initialize_anthropic_client", lambda: client)
    return llm


def _message_stream(stop_reason: str, *events: tuple[str, dict[str, object]]) -> bytes:
    frames = [
        (
            "message_start",
            {
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": MODEL,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 12, "output_tokens": 0},
                }
            },
        ),
        *events,
        (
            "message_delta",
            {
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 8},
            },
        ),
        ("message_stop", {}),
    ]
    return "".join(
        f"event: {event}\ndata: {json.dumps({'type': event, **body})}\n\n" for event, body in frames
    ).encode()


def _text_events(text: str) -> list[tuple[str, dict[str, object]]]:
    return [
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"index": 0}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_schema", [False, True])
async def test_schema_failure_discards_even_parseable_structured_output(
    monkeypatch: pytest.MonkeyPatch, raw_schema: bool
) -> None:
    async def respond(request: Request) -> Response:
        body = json.loads(request.content)
        assert body["output_config"]["format"]["type"] == "json_schema"
        return Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_message_stream(
                "schema_enforcement_failed", *_text_events('{"answer":"discard me"}')
            ),
        )

    async with AsyncAnthropic(
        api_key="test-key", http_client=AsyncClient(transport=MockTransport(respond))
    ) as client:
        llm = _anthropic_llm(monkeypatch, client)
        if raw_schema:
            result, message = await llm.structured_schema(
                [Prompt.user("Extract the answer")], Answer.model_json_schema()
            )
        else:
            result, message = await llm.structured([Prompt.user("Extract the answer")], Answer)

    assert result is None
    assert message.stop_reason == LlmStopReason.ERROR
    assert "discard me" not in message.model_dump_json()
    assert message.channels is not None
    [diagnostic] = message.channels[FAST_AGENT_ERROR_CHANNEL]
    assert diagnostic.type == "text"
    assert diagnostic.text == "schema_enforcement_failed"


@pytest.mark.asyncio
async def test_schema_failure_with_open_strict_tool_discards_all_calls_and_is_not_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def start(index: int, tool_id: str, args: dict[str, object]) -> tuple[str, dict[str, object]]:
        return (
            "content_block_start",
            {
                "index": index,
                "content_block": {
                    "type": "tool_use",
                    "id": tool_id,
                    "name": "lookup",
                    "input": args,
                },
            },
        )

    requests = []

    async def respond(request: Request) -> Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            content = _message_stream(
                "schema_enforcement_failed",
                start(0, "toolu_closed", {"query": "not to be executed"}),
                ("content_block_stop", {"index": 0}),
                start(1, "toolu_open", {}),
                (
                    "content_block_delta",
                    {
                        "index": 1,
                        "delta": {"type": "input_json_delta", "partial_json": '{"query":'},
                    },
                ),
                # No content_block_stop for an unfinished strict tool call.
            )
        else:
            content = _message_stream("end_turn", *_text_events("No tool calls."))
        return Response(200, headers={"content-type": "text/event-stream"}, content=content)

    strict_tool = {
        "name": "lookup",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    }

    async with AsyncAnthropic(
        api_key="test-key", http_client=AsyncClient(transport=MockTransport(respond))
    ) as client:
        llm = _anthropic_llm(monkeypatch, client)
        first_user = Prompt.user("Look it up")
        failed = await llm.generate([first_user], RequestParams(metadata={"tools": [strict_tool]}))

        assert len(requests) == 1  # No automatic retry, which could run server tools again.
        assert requests[0]["tools"] == [strict_tool]
        assert failed.stop_reason == LlmStopReason.ERROR
        assert not failed.tool_calls
        assert "toolu_" not in failed.model_dump_json()
        assert "not to be executed" not in failed.model_dump_json()

        result = await llm.generate(
            [first_user, failed, Prompt.user("Try again")], RequestParams(use_history=True)
        )

    assert result.last_text() == "No tool calls."
    assert [message["role"] for message in requests[1]["messages"]] == ["user", "user"]
