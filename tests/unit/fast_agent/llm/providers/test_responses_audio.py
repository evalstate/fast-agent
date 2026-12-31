import json

import httpx2
import pytest
from mcp_types import AudioContent, CallToolResult, ResourceLink, TextContent
from openai import AsyncOpenAI

from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.provider.copilot.broker import CopilotEndpoint
from fast_agent.llm.provider.copilot.responses import CopilotResponsesLLM
from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.tools.attach_media import build_attach_media_from_bytes

MODEL = "gpt-6.3-astra"


@pytest.mark.asyncio
@pytest.mark.parametrize("llm_type", [ResponsesLLM, CodexResponsesLLM, CopilotResponsesLLM])
@pytest.mark.parametrize("kind", ["function", "custom"])
async def test_responses_sdk_sends_message_and_tool_audio_inline(
    llm_type: type[ResponsesLLM],
    kind: str,
) -> None:
    llm = llm_type(model=MODEL)
    if isinstance(llm, CopilotResponsesLLM):
        llm._copilot_endpoint.set(
            CopilotEndpoint(MODEL, "responses", "sse", "https://example.invalid/v1", {})
        )
    attached = build_attach_media_from_bytes(
        source="clip.wav", data=b"RIFF", model_info=llm.model_info
    )
    message = PromptMessageExtended(
        role="user",
        content=[
            AudioContent(type="audio", data="SUQz", mime_type="audio/mpeg"),
            TextContent(type="text", text="Compare the recordings."),
            attached.block,
        ],
    )

    llm._tool_kind_map["call_clip"] = kind
    result_message = PromptMessageExtended(
        role="user",
        tool_results={
            "call_clip": CallToolResult(
                content=[
                    TextContent(type="text", text="Recording:"),
                    AudioContent(type="audio", data="SUQz", mime_type="audio/mpeg"),
                    attached.block,
                ]
            )
        },
    )

    async def handle(request: httpx2.Request) -> httpx2.Response:
        # No duplicate /files upload or chat-style nested input_audio object.
        assert request.url.path == "/v1/responses"
        assert json.loads(await request.aread())["input"] == [
            {
                "role": "user",
                "type": "message",
                "content": [
                    {"type": "input_audio", "audio_url": "data:audio/mpeg;base64,SUQz"},
                    {"type": "input_text", "text": "Compare the recordings."},
                    {"type": "input_audio", "audio_url": "data:audio/wav;base64,UklGRg=="},
                ],
            },
            {
                "type": "custom_tool_call_output" if kind == "custom" else "function_call_output",
                "call_id": "call_clip",
                "output": [
                    {"type": "input_text", "text": "Recording:"},
                    {"type": "input_audio", "audio_url": "data:audio/mpeg;base64,SUQz"},
                    {"type": "input_audio", "audio_url": "data:audio/wav;base64,UklGRg=="},
                ],
            },
        ]
        return httpx2.Response(200, json={"id": "resp_audio", "output": []})

    async with AsyncOpenAI(
        api_key="test",
        base_url="https://example.invalid/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        max_retries=0,
    ) as client:
        items = llm._convert_extended_messages_to_provider([message, result_message])
        normalized = await llm._normalize_input_files(client, items)
        arguments = llm._build_response_args(normalized, RequestParams(model=MODEL), None)
        result = await client.responses.create(**arguments)
    assert result.id == "resp_audio"


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        (Provider.CODEX_RESPONSES, "gpt-6.2-astra"),
        (Provider.COPILOT, "gpt-6.2-astra"),
        (Provider.RESPONSES, "gpt-6.2-astra"),
    ],
)
def test_native_audio_not_sent_on_other_routes(provider: Provider, model: str) -> None:
    llm = ResponsesLLM(provider=provider, model=model)
    audio = AudioContent(type="audio", mime_type="audio/mpeg", data="SUQz")
    (item,) = llm._convert_extended_messages_to_provider(
        [PromptMessageExtended(role="user", content=[audio])]
    )
    assert item["content"][0]["type"] == "input_text"


@pytest.mark.parametrize(
    ("provider", "model"),
    [(Provider.RESPONSES, "gpt-6.2-astra"), (Provider.OPENRESPONSES, MODEL)],
)
def test_tool_audio_requires_a_supported_route_and_model(provider: Provider, model: str) -> None:
    llm = ResponsesLLM(provider=provider, model=model)
    result = CallToolResult(
        content=[AudioContent(type="audio", mime_type="audio/wav", data="UklGRg==")]
    )
    (item,) = llm._convert_extended_messages_to_provider(
        [PromptMessageExtended(role="user", tool_results={"call_clip": result})]
    )
    assert item["output"] == "[Unsupported content: AudioContent]"


@pytest.mark.parametrize(
    ("block", "reason"),
    [
        (AudioContent(type="audio", mime_type="audio/pcm", data="AAAA"), "audio/pcm"),
        (
            ResourceLink(
                type="resource_link",
                uri="https://example.com/clip.ogg",
                name="clip.ogg",
                mime_type="audio/ogg",
            ),
            "embedded audio",
        ),
    ],
)
def test_unrepresentable_responses_audio_is_not_sent_as_a_generic_file(block, reason: str) -> None:
    llm = ResponsesLLM(model=MODEL)
    with pytest.raises(ModelConfigError, match=reason):
        llm._convert_extended_messages_to_provider(
            [PromptMessageExtended(role="user", content=[block])]
        )
    with pytest.raises(ModelConfigError, match=reason):
        llm._convert_extended_messages_to_provider(
            [
                PromptMessageExtended(
                    role="user", tool_results={"call_clip": CallToolResult(content=[block])}
                )
            ]
        )
