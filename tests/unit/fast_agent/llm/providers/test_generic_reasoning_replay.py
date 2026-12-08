from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp.types import CallToolRequest, CallToolRequestParams, TextContent
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice

from fast_agent.constants import REASONING
from fast_agent.context import Context
from fast_agent.llm.provider.openai.llm_generic import GenericLLM
from fast_agent.llm.provider.openai.llm_openai import (
    OpenAILLM,
    _OpenAICompletionRequest,
    _OpenAICompletionResponse,
)
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.types import PromptMessageExtended
from fast_agent.utils.reasoning_chunk_join import ReasoningTextAccumulator

if TYPE_CHECKING:
    from fast_agent.llm.stream_types import StreamChunk


@dataclass
class StubFunction:
    name: str | None = None
    arguments: str | None = None


@dataclass
class StubToolCallDelta:
    index: int | None
    id: str | None = None
    type: str | None = "function"
    function: StubFunction | None = None


@dataclass
class StubDelta:
    content: str | None = None
    reasoning_content: str | None = None
    reasoning: str | None = None
    tool_calls: list[StubToolCallDelta] | None = None
    role: str | None = None
    function_call: object | None = None
    refusal: object | None = None


@dataclass
class StubChoice:
    delta: StubDelta
    finish_reason: str | None = None
    index: int = 0
    logprobs: object | None = None


@dataclass
class StubChunk:
    choices: list[StubChoice]
    usage: object | None = None


async def _stream_chunks(chunks: list[StubChunk]):
    for chunk in chunks:
        yield chunk


def _assistant_with_reasoning(
    text: str,
    reasoning: str,
    *,
    with_tool_call: bool = False,
) -> PromptMessageExtended:
    tool_calls = None
    if with_tool_call:
        tool_calls = {
            "call_1": CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(name="lookup", arguments={"q": "x"}),
            )
        }
    return PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text=text)] if text else [],
        tool_calls=tool_calls,
        channels={REASONING: [TextContent(type="text", text=reasoning)]},
    )


async def _finalize_streamed_turn(
    llm: OpenAILLM,
    model: str,
    chunks: list[StubChunk],
) -> tuple[PromptMessageExtended, list[StreamChunk]]:
    stream_events: list[StreamChunk] = []
    llm.add_stream_listener(stream_events.append)
    response, streamed_reasoning = await llm._process_stream(_stream_chunks(chunks), model)
    request = _OpenAICompletionRequest(
        params=llm.get_request_params(RequestParams(model=model)),
        model_name=model,
        messages=[{"role": "user", "content": "hi"}],
        arguments={"model": model, "messages": [{"role": "user", "content": "hi"}]},
    )
    finalized = await llm._finalize_openai_completion(
        request,
        _OpenAICompletionResponse(
            response=response,
            streamed_reasoning=streamed_reasoning,
            streamed=True,
        ),
    )
    return finalized, stream_events


@pytest.mark.asyncio
async def test_unknown_generic_model_streams_and_replays_reasoning_content_on_tool_turn() -> None:
    model = "custom-thinking-model"
    llm = GenericLLM(context=Context(), model=model)
    assert llm._get_model_params(model) is None

    chunks = [
        StubChunk([StubChoice(StubDelta(role="assistant", reasoning_content="step 1"))]),
        StubChunk(
            [
                StubChoice(
                    StubDelta(
                        tool_calls=[
                            StubToolCallDelta(
                                index=0,
                                id="call_1",
                                function=StubFunction(name="lookup", arguments='{"q": "x"}'),
                            )
                        ]
                    ),
                    finish_reason="tool_calls",
                )
            ]
        ),
    ]

    turn1_msg, stream_events = await _finalize_streamed_turn(llm, model, chunks)

    reasoning_chunks = [chunk for chunk in stream_events if chunk.is_reasoning]
    assert [chunk.text for chunk in reasoning_chunks] == ["step 1"]
    assert turn1_msg.channels is not None
    assert REASONING in turn1_msg.channels
    assert (
        "".join(
            block.text for block in turn1_msg.channels[REASONING] if isinstance(block, TextContent)
        )
        == "step 1"
    )

    history = [Prompt.user("hi"), turn1_msg]
    provider_msgs = llm._convert_extended_messages_to_provider(history)
    assistant_msgs = [
        cast("dict[str, Any]", msg) for msg in provider_msgs if msg.get("role") == "assistant"
    ]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["reasoning_content"] == "step 1"

    api_request = llm._prepare_api_request(
        provider_msgs,
        tools=None,
        request_params=llm.get_request_params(RequestParams(model=model)),
    )
    outbound_assistants = [msg for msg in api_request["messages"] if msg.get("role") == "assistant"]
    assert len(outbound_assistants) == 1
    assert outbound_assistants[0]["reasoning_content"] == "step 1"
    assert "reasoning_effort" not in api_request


@pytest.mark.asyncio
async def test_unknown_generic_model_streams_and_replays_reasoning_content_on_plain_text_turn() -> (
    None
):
    model = "custom-thinking-model"
    llm = GenericLLM(context=Context(), model=model)

    chunks = [
        StubChunk([StubChoice(StubDelta(role="assistant", reasoning_content="step 1"))]),
        StubChunk([StubChoice(StubDelta(content="final answer"), finish_reason="stop")]),
    ]

    turn1_msg, stream_events = await _finalize_streamed_turn(llm, model, chunks)

    reasoning_chunks = [chunk for chunk in stream_events if chunk.is_reasoning]
    assert [chunk.text for chunk in reasoning_chunks] == ["step 1"]
    assert turn1_msg.channels is not None
    assert (
        "".join(
            block.text for block in turn1_msg.channels[REASONING] if isinstance(block, TextContent)
        )
        == "step 1"
    )

    provider_msgs = llm._convert_extended_messages_to_provider(
        [Prompt.user("hi"), turn1_msg, Prompt.user("follow up")]
    )
    assistant_msgs = [
        cast("dict[str, Any]", msg) for msg in provider_msgs if msg.get("role") == "assistant"
    ]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["content"] == "final answer"
    assert assistant_msgs[0]["reasoning_content"] == "step 1"


@pytest.mark.asyncio
async def test_unknown_generic_model_non_streaming_fallback_replays_reasoning_content() -> None:
    model = "custom-thinking-model"
    llm = GenericLLM(context=Context(), model=model)

    fallback_message = ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": "fallback answer",
            "reasoning_content": "fallback thought",
        }
    )
    reasoning_parts = llm._message_reasoning_parts(fallback_message)
    assert reasoning_parts == ["fallback thought"]

    completion = ChatCompletion(
        id="chatcmpl-fallback",
        created=0,
        model=model,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message=fallback_message)],
    )
    request = _OpenAICompletionRequest(
        params=llm.get_request_params(RequestParams(model=model)),
        model_name=model,
        messages=[{"role": "user", "content": "hi"}],
        arguments={"model": model, "messages": [{"role": "user", "content": "hi"}]},
    )
    turn1_msg = await llm._finalize_openai_completion(
        request,
        _OpenAICompletionResponse(
            response=completion,
            streamed_reasoning=reasoning_parts,
            streamed=False,
        ),
    )

    provider_msgs = llm._convert_extended_messages_to_provider(
        [Prompt.user("hi"), turn1_msg, Prompt.user("next")]
    )
    assistant_msgs = [
        cast("dict[str, Any]", msg) for msg in provider_msgs if msg.get("role") == "assistant"
    ]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["reasoning_content"] == "fallback thought"


@pytest.mark.asyncio
async def test_unknown_non_thinking_generic_model_omits_reasoning_fields() -> None:
    model = "custom-instruct-model"
    llm = GenericLLM(context=Context(), model=model)
    assert llm._get_model_params(model) is None

    chunks = [
        StubChunk([StubChoice(StubDelta(role="assistant", content="hello"), finish_reason="stop")]),
    ]
    turn1_msg, stream_events = await _finalize_streamed_turn(llm, model, chunks)

    assert not [chunk for chunk in stream_events if chunk.is_reasoning]
    assert not (turn1_msg.channels and REASONING in turn1_msg.channels)

    provider_msgs = llm._convert_extended_messages_to_provider(
        [Prompt.user("hi"), turn1_msg, Prompt.user("next")]
    )
    assistant_msgs = [
        cast("dict[str, Any]", msg) for msg in provider_msgs if msg.get("role") == "assistant"
    ]
    assert len(assistant_msgs) == 1
    assert "reasoning_content" not in assistant_msgs[0]

    api_request = llm._prepare_api_request(
        provider_msgs,
        tools=None,
        request_params=llm.get_request_params(RequestParams(model=model)),
    )
    assert "reasoning_effort" not in api_request


def test_generic_gpt_oss_preserves_gpt_oss_replay_semantics() -> None:
    model = "openai/gpt-oss-120b"
    llm = GenericLLM(context=Context(), model=model)
    params = llm._get_model_params(model)
    assert params is not None
    assert params.reasoning == "gpt_oss"

    plain_assistant = _assistant_with_reasoning(
        "plain reply", "secret thought", with_tool_call=False
    )
    plain_msgs = llm._convert_extended_messages_to_provider([Prompt.user("q"), plain_assistant])
    plain_oai = cast("dict[str, Any]", plain_msgs[1])
    assert "reasoning_content" not in plain_oai
    assert plain_oai["content"] == "plain reply"

    tool_assistant = _assistant_with_reasoning("calling tool", "tool thought", with_tool_call=True)
    tool_msgs = llm._convert_extended_messages_to_provider([Prompt.user("q"), tool_assistant])
    tool_oai = cast("dict[str, Any]", tool_msgs[1])
    assert "reasoning_content" not in tool_oai
    assert tool_oai["content"] == "tool thoughtcalling tool"


def test_known_non_reasoning_generic_model_does_not_replay_reasoning_content() -> None:
    model = "deepseek-ai/deepseek-v3.1"
    llm = GenericLLM(context=Context(), model=model)
    params = llm._get_model_params(model)
    assert params is not None
    assert params.reasoning is None

    assistant_msg = _assistant_with_reasoning("answer", "prior cross-model thought")
    provider_msgs = llm._convert_extended_messages_to_provider([Prompt.user("q"), assistant_msg])
    oai_assistant = cast("dict[str, Any]", provider_msgs[1])
    assert "reasoning_content" not in oai_assistant


@pytest.mark.parametrize("model", ["gpt-4.1", "ft:gpt-4.1-custom"])
def test_official_openai_llm_never_injects_reasoning_content(model: str) -> None:
    llm = OpenAILLM(context=Context(), model=model)
    assistant_msg = _assistant_with_reasoning("answer", "prior cross-model thought")
    provider_msgs = llm._convert_extended_messages_to_provider([Prompt.user("q"), assistant_msg])
    oai_assistant = cast("dict[str, Any]", provider_msgs[1])
    assert "reasoning_content" not in oai_assistant


def test_reasoning_replay_ignores_non_assistant_messages() -> None:
    llm = GenericLLM(context=Context(), model="custom-thinking-model")
    synthetic_user = PromptMessageExtended(
        role="user",
        content=[TextContent(type="text", text="hello")],
        channels={REASONING: [TextContent(type="text", text="should not attach")]},
    )
    provider_msgs = llm._convert_extended_messages_to_provider([synthetic_user])
    assert len(provider_msgs) == 1
    assert "reasoning_content" not in cast("dict[str, Any]", provider_msgs[0])


@pytest.mark.asyncio
async def test_known_non_reasoning_generic_model_does_not_emit_reasoning_stream_chunks() -> None:
    known_model = "deepseek-ai/deepseek-v3.1"
    known_llm = GenericLLM(context=Context(), model=known_model)
    chunks = [
        StubChunk([StubChoice(StubDelta(role="assistant", reasoning_content="hidden thought"))]),
        StubChunk([StubChoice(StubDelta(content="answer"), finish_reason="stop")]),
    ]
    _, known_events = await _finalize_streamed_turn(known_llm, known_model, chunks)
    assert [chunk for chunk in known_events if chunk.is_reasoning] == []

    unknown_model = "custom-thinking-model"
    unknown_llm = GenericLLM(context=Context(), model=unknown_model)
    _, unknown_events = await _finalize_streamed_turn(unknown_llm, unknown_model, chunks)
    assert [chunk.text for chunk in unknown_events if chunk.is_reasoning] == ["hidden thought"]


def test_handle_reasoning_delta_suppresses_none_and_disabled_modes() -> None:
    llm = GenericLLM(context=Context(), model="custom-thinking-model")
    received: list[StreamChunk] = []
    llm.add_stream_listener(received.append)

    for disabled_mode in (None, "off", "none"):
        llm._handle_reasoning_delta(
            reasoning_mode=disabled_mode,
            reasoning_text="suppressed",
            reasoning_active=False,
            reasoning_segments=ReasoningTextAccumulator(),
        )
    assert received == []
