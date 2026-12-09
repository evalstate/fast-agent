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


@pytest.mark.asyncio
async def test_custom_base_url_openai_llm_replays_and_streams_reasoning_content() -> None:
    from fast_agent.config import OpenAISettings, Settings

    model = "custom-thinking-model"
    context = Context(
        config=Settings(openai=OpenAISettings(base_url="https://vllm.example.com/v1"))
    )
    llm = OpenAILLM(context=context, model=model)
    assert llm._get_model_params(model) is None

    assert llm._effective_reasoning_mode(model) == "reasoning_content"

    chunks = [
        StubChunk([StubChoice(StubDelta(role="assistant", reasoning_content="deep thought"))]),
        StubChunk([StubChoice(StubDelta(content="done"), finish_reason="stop")]),
    ]
    stream_events: list[StreamChunk] = []
    llm.add_stream_listener(stream_events.append)
    response, streamed_reasoning = await llm._process_stream_manual(_stream_chunks(chunks), model)
    request = _OpenAICompletionRequest(
        params=llm.get_request_params(RequestParams(model=model)),
        model_name=model,
        messages=[{"role": "user", "content": "hi"}],
        arguments={"model": model, "messages": [{"role": "user", "content": "hi"}]},
    )
    turn1_msg = await llm._finalize_openai_completion(
        request,
        _OpenAICompletionResponse(
            response=response,
            streamed_reasoning=streamed_reasoning,
            streamed=True,
        ),
    )
    assert [chunk.text for chunk in stream_events if chunk.is_reasoning] == ["deep thought"]

    provider_msgs = llm._convert_extended_messages_to_provider(
        [Prompt.user("hi"), turn1_msg, Prompt.user("next")]
    )
    assistant_msg = cast("dict[str, Any]", provider_msgs[1])
    assert assistant_msg["reasoning_content"] == "deep thought"


def test_official_openai_and_azure_endpoints_guard_unknown_model_reasoning_replay() -> None:
    from fast_agent.config import AzureSettings, OpenAISettings, Settings
    from fast_agent.llm.provider.openai.llm_azure import AzureOpenAILLM

    assistant_msg = _assistant_with_reasoning("answer", "prior thought")

    official_explicit = OpenAILLM(
        context=Context(
            config=Settings(openai=OpenAISettings(base_url="https://api.openai.com/v1"))
        ),
        model="ft:gpt-4.1-custom",
    )
    official_msgs = official_explicit._convert_extended_messages_to_provider(
        [Prompt.user("q"), assistant_msg]
    )
    assert "reasoning_content" not in cast("dict[str, Any]", official_msgs[1])

    azure_llm = AzureOpenAILLM(
        context=Context(
            config=Settings(
                azure=AzureSettings(
                    api_key="test-key",
                    base_url="https://my-resource.openai.azure.com",
                    azure_deployment="my-custom-deploy",
                )
            )
        ),
        model="my-custom-deploy",
    )
    azure_msgs = azure_llm._convert_extended_messages_to_provider([Prompt.user("q"), assistant_msg])
    assert "reasoning_content" not in cast("dict[str, Any]", azure_msgs[1])


def test_openai_compatible_subclasses_default_to_reasoning_content_replay() -> None:
    from fast_agent.llm.provider.openai.llm_openai_compatible import OpenAICompatibleLLM
    from fast_agent.llm.provider.openai.llm_openrouter import OpenRouterLLM
    from fast_agent.llm.provider.openai.llm_tensorzero_openai import TensorZeroOpenAILLM

    assistant_msg = _assistant_with_reasoning("answer", "subclass thought")
    for llm in (
        OpenAICompatibleLLM(context=Context(), model="unknown-compat-model"),
        OpenRouterLLM(context=Context(), model="unknown/openrouter-model"),
        TensorZeroOpenAILLM(context=Context(), model="tensorzero::function_name::custom"),
    ):
        provider_msgs = llm._convert_extended_messages_to_provider(
            [Prompt.user("q"), assistant_msg]
        )
        assert cast("dict[str, Any]", provider_msgs[1])["reasoning_content"] == "subclass thought"


@pytest.mark.asyncio
async def test_replay_reasoning_query_opt_out_and_opt_in() -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.core.exceptions import ModelConfigError
    from fast_agent.llm.model_factory import ModelFactory

    model = "custom-thinking-model"
    llm_off = ModelFactory.create_factory(f"generic.{model}?replay_reasoning=false")(
        agent=LlmAgent(AgentConfig(name="replay-off")),
        context=Context(),
    )
    assert isinstance(llm_off, GenericLLM)

    # Turn 1 streaming display still works when replay_reasoning=false
    chunks = [
        StubChunk([StubChoice(StubDelta(role="assistant", reasoning_content="turn1 thought"))]),
        StubChunk([StubChoice(StubDelta(content="reply"), finish_reason="stop")]),
    ]
    turn1_msg, stream_events = await _finalize_streamed_turn(llm_off, model, chunks)
    assert [chunk.text for chunk in stream_events if chunk.is_reasoning] == ["turn1 thought"]

    # Turn 2+ omits assistant.reasoning_content
    provider_msgs = llm_off._convert_extended_messages_to_provider(
        [Prompt.user("hi"), turn1_msg, Prompt.user("follow up")]
    )
    assert "reasoning_content" not in cast("dict[str, Any]", provider_msgs[1])

    # Explicit opt-in via ?replay_reasoning=on on official OpenAI LLM replays reasoning_content
    llm_on = ModelFactory.create_factory("openai.ft:gpt-4.1-custom?replay_reasoning=on")(
        agent=LlmAgent(AgentConfig(name="replay-on")),
        context=Context(),
    )
    assert isinstance(llm_on, OpenAILLM)
    assistant_msg = _assistant_with_reasoning("answer", "forced thought")
    on_msgs = llm_on._convert_extended_messages_to_provider([Prompt.user("q"), assistant_msg])
    assert cast("dict[str, Any]", on_msgs[1])["reasoning_content"] == "forced thought"

    with pytest.raises(ModelConfigError, match="replay_reasoning"):
        ModelFactory.resolve_model_spec(f"generic.{model}?replay_reasoning=maybe")


def test_overlay_metadata_reasoning_override_and_provider_defaults(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.llm.model_factory import ModelFactory

    overlays_dir = tmp_path / ".fast-agent" / "model-overlays"
    overlays_dir.mkdir(parents=True)

    (overlays_dir / "strict_generic.yaml").write_text(
        """name: strict_generic
provider: generic
model: custom-strict-server
metadata:
  context_window: 32768
  max_output_tokens: 4096
  reasoning: "off"
""",
        encoding="utf-8",
    )
    (overlays_dir / "openrouter_unprofiled.yaml").write_text(
        """name: openrouter_unprofiled
provider: openrouter
model: vendor/unlisted-model
metadata:
  context_window: 65536
  max_output_tokens: 8192
""",
        encoding="utf-8",
    )
    (overlays_dir / "openai_custom_url.yaml").write_text(
        """name: openai_custom_url
provider: openai
model: local/unlisted-model
connection:
  base_url: https://vllm.example.com/v1
metadata:
  context_window: 65536
  max_output_tokens: 8192
""",
        encoding="utf-8",
    )
    (overlays_dir / "openai_official_unprofiled.yaml").write_text(
        """name: openai_official_unprofiled
provider: openai
model: ft:gpt-4.1-unlisted
metadata:
  context_window: 65536
  max_output_tokens: 8192
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / ".fast-agent"))
    monkeypatch.chdir(tmp_path)
    assistant_msg = _assistant_with_reasoning("answer", "thought")

    strict_resolved = ModelFactory.resolve_model_spec("strict_generic")
    assert strict_resolved.model_params is not None
    assert strict_resolved.model_params.reasoning is None
    strict_llm = ModelFactory.create_factory("strict_generic")(
        agent=LlmAgent(AgentConfig(name="strict")),
        context=Context(),
    )
    assert isinstance(strict_llm, GenericLLM)
    strict_msgs = strict_llm._convert_extended_messages_to_provider(
        [Prompt.user("q"), assistant_msg]
    )
    assert "reasoning_content" not in cast("dict[str, Any]", strict_msgs[1])

    or_resolved = ModelFactory.resolve_model_spec("openrouter_unprofiled")
    assert or_resolved.model_params is not None
    assert or_resolved.model_params.reasoning == "reasoning_content"

    custom_oai_resolved = ModelFactory.resolve_model_spec("openai_custom_url")
    assert custom_oai_resolved.model_params is not None
    assert custom_oai_resolved.model_params.reasoning == "reasoning_content"

    official_oai_resolved = ModelFactory.resolve_model_spec("openai_official_unprofiled")
    assert official_oai_resolved.model_params is not None
    assert official_oai_resolved.model_params.reasoning is None
