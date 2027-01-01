"""Audio and video filtering follows the resolved input capability and source."""

from __future__ import annotations

import pytest
from mcp_types import AudioContent, BlobResourceContents, EmbeddedResource, ResourceLink

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_decorator import LlmDecorator
from fast_agent.constants import FAST_AGENT_ALERT_CHANNEL, FAST_AGENT_ERROR_CHANNEL
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.model_info import ModelInfo
from fast_agent.llm.provider_types import Provider
from fast_agent.types import PromptMessageExtended, text_content


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tokenizes", "retained", "removed"),
    [
        (["application/pdf"], [0, 5], {"audio": 5, "video": 1}),
        (["audio/wav", "video/mp4"], [0, 1, 2, 3], {"audio": 3, "document": 1}),
    ],
)
async def test_only_explicit_audio_video_routes_are_preserved(
    monkeypatch: pytest.MonkeyPatch,
    tokenizes: list[str],
    retained: list[int],
    removed: dict[str, int],
) -> None:
    model_info = ModelInfo(
        name="local-test",
        provider=Provider.RESPONSES,
        context_window=None,
        max_output_tokens=None,
        tokenizes=["text/plain", *tokenizes],
        json_mode=None,
        reasoning=None,
        fallback_to_model_database=False,
    )
    monkeypatch.setattr(PassthroughLLM, "model_info", property(lambda self: model_info))
    agent = LlmDecorator(AgentConfig("test", model="passthrough"))
    await agent.attach_llm(lambda agent, **kwargs: PassthroughLLM(name=agent.name, **kwargs))

    message = PromptMessageExtended(
        role="user",
        content=[
            text_content("keep"),
            AudioContent(type="audio", mime_type="audio/wav", data="YQ=="),
            _embedded("audio/wav"),
            _embedded("video/mp4"),
            AudioContent(type="audio", mime_type="application/pdf", data="YQ=="),
            _embedded("application/pdf"),
            ResourceLink(name="audio", mime_type="audio/wav", uri="https://example.test/audio.wav"),
            AudioContent(type="audio", mime_type="audio/*", data="YQ=="),
        ],
    )

    (prepared,), summary = agent._sanitize_messages_for_llm([message])

    assert prepared.content == [message.content[index] for index in retained]
    assert len(message.content) == 8
    assert summary is not None
    assert summary.counts == removed
    # The UI continues to use the existing TDV alert vocabulary.
    assert summary.alert_flags == {"D"}
    assert prepared.channels is not None
    assert FAST_AGENT_ERROR_CHANNEL in prepared.channels
    assert FAST_AGENT_ALERT_CHANNEL in prepared.channels


def _embedded(mime_type: str) -> EmbeddedResource:
    return EmbeddedResource(
        type="resource",
        resource=BlobResourceContents(uri="file:///unused", mime_type=mime_type, blob="YQ=="),
    )
