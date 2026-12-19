"""Native adapters observe cumulative usage before the next stream read."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import httpx2
import pytest
from anthropic import AsyncAnthropic
from botocore.exceptions import ClientError
from google.genai import types
from mcp import Tool

from fast_agent.llm.provider.anthropic.llm_anthropic import AnthropicLLM
from fast_agent.llm.provider.bedrock.llm_bedrock import BedrockLLM
from fast_agent.llm.provider.google.llm_google_native import GoogleNativeLLM
from fast_agent.mcp.prompt import Prompt

if TYPE_CHECKING:
    from google import genai

    from fast_agent.llm.fastagent_llm import FastAgentLLM
    from fast_agent.llm.usage_tracking import TurnUsage


def _observe(monkeypatch: pytest.MonkeyPatch, llm: FastAgentLLM):
    observations: list[tuple[TurnUsage, bool]] = []

    def observe(usage: TurnUsage, *, partial: bool = False) -> None:
        observations.append((usage, partial))

    monkeypatch.setattr(llm, "_observe_stream_usage", observe)
    return observations


@pytest.mark.asyncio
async def test_anthropic_preserves_start_and_cumulative_delta_before_message_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "claude-sonnet-4-6"
    llm = AnthropicLLM(model=model)
    observations = _observe(monkeypatch, llm)

    def sse(event: str, **fields: object) -> bytes:
        return f"event: {event}\ndata: {json.dumps({'type': event, **fields})}\n\n".encode()

    class Stream(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield sse(
                "message_start",
                message={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "usage": {
                        "input_tokens": 71,
                        "cache_creation_input_tokens": 2,
                        "cache_read_input_tokens": 4,
                        "output_tokens": 1,
                    },
                },
            )
            ((start, partial),) = observations
            assert (start.prompt.total, start.completion.total, partial) == (77, 1, True)

            yield sse("message_delta", delta={}, usage={"output_tokens": 2})
            yield sse(
                "message_delta",
                delta={"stop_reason": "end_turn"},
                usage={"output_tokens": 3},
            )
            assert [(item.completion.total, partial) for item, partial in observations] == [
                (1, True),
                (2, True),
                (3, False),
            ]
            final, _ = observations[-1]
            assert (final.prompt.total, final.prompt.cache_read, final.prompt.cache_write) == (
                77,
                4,
                2,
            )
            raise httpx2.ReadTimeout("missing message_stop")

    def respond(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream())

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    async with AsyncAnthropic(api_key="test", http_client=http_client) as client:
        async with client.beta.messages.stream(
            model=model, max_tokens=128, messages=[{"role": "user", "content": "hi"}]
        ) as stream:
            with pytest.raises(httpx2.ReadTimeout, match="missing message_stop"):
                await llm._process_stream(stream, model)


@pytest.mark.asyncio
async def test_google_observes_progress_and_metadata_after_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "gemini-3-flash-preview"
    llm = GoogleNativeLLM(model=model)
    observations = _observe(monkeypatch, llm)

    async def stream():
        yield types.GenerateContentResponse(
            usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=77),
        )
        ((progress, partial),) = observations
        assert (progress.prompt.total, progress.completion.total, partial) == (77, None, True)

        yield types.GenerateContentResponse(
            candidates=[types.Candidate(finish_reason=types.FinishReason.STOP)],
        )
        yield types.GenerateContentResponse(
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=77,
                candidates_token_count=3,
                total_token_count=80,
                traffic_type=types.TrafficType.ON_DEMAND_FLEX,
            ),
        )
        final, partial = observations[-1]
        assert (final.prompt.total, final.completion.total, partial) == (77, 3, False)
        assert final.requested_service_tier == final.service_tier == "flex"
        raise TimeoutError("stream stalled after metadata")

    with pytest.raises(TimeoutError, match="after metadata"):
        await llm._consume_google_stream(stream(), model=model, requested_service_tier="flex")


@pytest.mark.asyncio
async def test_google_observes_nonstream_usage_before_client_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "gemini-3-flash-preview"
    llm = GoogleNativeLLM(model=model)
    observations = _observe(monkeypatch, llm)

    class Aio:
        def __init__(self) -> None:
            self.models = self

        async def generate_content(self, **_kwargs: object) -> types.GenerateContentResponse:
            return types.GenerateContentResponse(
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=11, candidates_token_count=3, total_token_count=14
                ),
            )

        async def __aenter__(self) -> Aio:
            return self

        async def __aexit__(self, *_args: object) -> None:
            ((usage, partial),) = observations
            assert (usage.prompt.total, usage.completion.total, partial) == (11, 3, False)
            raise TimeoutError("client teardown stalled")

    with pytest.raises(TimeoutError, match="teardown"):
        await llm._call_google_generate_content(
            client=cast("genai.Client", SimpleNamespace(aio=Aio())),
            model_name=model,
            conversation_history=[],
            generate_content_config=types.GenerateContentConfig(),
            response_mime_type="application/json",
            response_schema=None,
            streaming_timeout=None,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement_reports_usage", [True, False])
async def test_bedrock_reports_stream_usage_before_local_fallback(
    monkeypatch: pytest.MonkeyPatch,
    replacement_reports_usage: bool,
) -> None:
    llm = BedrockLLM(model=f"test.model-replacement-{replacement_reports_usage}")
    llm.retry_count = 0

    class Client:
        def converse_stream(self, **_kwargs: object) -> dict[str, object]:
            def stream():
                yield {"messageStop": {"stopReason": "end_turn"}}
                yield {"metadata": {"usage": {"inputTokens": 77, "outputTokens": 0}}}
                raise ClientError(
                    {"Error": {"Code": "InternalServerException", "Message": "stream stalled"}},
                    "ConverseStream",
                )

            return {"stream": stream()}

        def converse(self, **_kwargs: object) -> dict[str, object]:
            (stream_turn,) = llm.usage_accumulator.turns
            assert (stream_turn.prompt.total, stream_turn.completion.total) == (77, 0)
            response: dict[str, object] = {
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
            }
            if replacement_reports_usage:
                response["usage"] = {"inputTokens": 11, "outputTokens": 3}
            return response

    monkeypatch.setattr(llm, "_get_bedrock_runtime_client", Client)
    await llm.generate(
        [Prompt.user("hello")],
        tools=[Tool(name="lookup", input_schema={"type": "object"})],
    )
    expected = [(77, 0), (11, 3)] if replacement_reports_usage else [(77, 0)]
    assert [(turn.prompt.total, turn.completion.total) for turn in llm.usage_accumulator.turns] == (
        expected
    )


@pytest.mark.asyncio
async def test_bedrock_missing_usage_does_not_finalize_a_zero_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = BedrockLLM(model="test.model")

    class Client:
        def converse_stream(self, **_kwargs: object) -> dict[str, object]:
            return {"stream": [{"messageStop": {"stopReason": "end_turn"}}]}

    monkeypatch.setattr(llm, "_get_bedrock_runtime_client", Client)
    await llm.generate([Prompt.user("hello")])
    assert not llm.usage_accumulator.turns
