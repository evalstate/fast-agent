from __future__ import annotations

import base64

from mcp_types import (
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    PromptMessage,
    TextContent,
    TextResourceContents,
)

from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.helpers.content_helpers import (
    audio_link,
    canonicalize_tool_result_content_for_llm,
    ensure_multipart_messages,
    image_link,
    normalize_to_extended_list,
    resource_link,
    text_content,
    tool_result_text_for_llm,
    video_link,
)
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompts.prompt_helpers import MessageContent


class _LoggerSpy:
    def __init__(self) -> None:
        self.warning_calls: list[tuple[str, dict[str, object]]] = []

    def warning(self, message: str, **data: object) -> None:
        self.warning_calls.append((message, data))


def test_canonicalize_tool_result_content_preserves_original_content_without_structured_content() -> (
    None
):
    image_data = base64.b64encode(b"fake-image").decode("utf-8")
    text_block = TextContent(type="text", text="hello")
    image_block = ImageContent(type="image", data=image_data, mime_type="image/jpeg")
    result = CallToolResult(content=[text_block, image_block], is_error=False)

    canonical = canonicalize_tool_result_content_for_llm(result)

    assert canonical is not result.content
    assert canonical[0] is text_block
    assert canonical[1] is image_block


def test_canonicalize_tool_result_content_prefers_structured_content_and_preserves_non_text() -> (
    None
):
    image_data = base64.b64encode(b"fake-image").decode("utf-8")
    image_block = ImageContent(type="image", data=image_data, mime_type="image/jpeg")
    result = CallToolResult(
        content=[TextContent(type="text", text="stale summary"), image_block],
        is_error=False,
    )
    result.structured_content = {"z": 3, "a": 1}

    canonical = canonicalize_tool_result_content_for_llm(result)

    assert len(canonical) == 2
    assert isinstance(canonical[0], TextContent)
    assert canonical[0].text == '{"a":1,"z":3}'
    assert canonical[1] is image_block


def test_canonicalize_tool_result_content_warns_for_multiple_text_blocks() -> None:
    logger = _LoggerSpy()
    result = CallToolResult(
        content=[
            TextContent(type="text", text="first"),
            TextContent(type="text", text="second"),
        ],
        is_error=False,
    )
    result.structured_content = {"fresh": True}

    canonicalize_tool_result_content_for_llm(result, logger=logger, source="test.helper")

    assert len(logger.warning_calls) == 1
    message, data = logger.warning_calls[0]
    assert "structuredContent" in message
    assert data == {"text_block_count": 2, "source": "test.helper"}


def test_tool_result_text_for_llm_uses_structured_content_json() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="stale summary")],
        is_error=False,
    )
    result.structured_content = {"b": 2, "a": 1}

    text = tool_result_text_for_llm(result)

    assert text == '{"a":1,"b":2}'


def test_typed_resource_links_use_default_mime_for_unknown_urls() -> None:
    assert image_link("https://example.com/image").mime_type == "image/jpeg"
    assert video_link("https://example.com/video").mime_type == "video/mp4"
    assert audio_link("https://example.com/audio").mime_type == "audio/mpeg"


def test_typed_links_prefer_explicit_mime_and_only_infer_the_requested_media_kind() -> None:
    url = "https://example.com/cover.png"
    assert image_link(url).mime_type == "image/png"
    assert video_link(url).mime_type == "video/mp4"
    assert video_link(url, mime_type="video/webm").mime_type == "video/webm"


def test_resource_link_mime_inference_preserves_query_value_case() -> None:
    link = resource_link("https://example.com/download?format=image%2FPNG")

    assert link.mime_type == "image/png"


def test_canonicalize_tool_result_accepts_runtime_logger() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="first"), TextContent(type="text", text="second")],
        structured_content={"fresh": True},
    )

    canonical = canonicalize_tool_result_content_for_llm(
        result, logger=get_logger(__name__), source="test.helper"
    )

    assert len(canonical) == 1
    assert isinstance(canonical[0], TextContent)
    assert canonical[0].text == '{"fresh":true}'


def test_message_text_views_preserve_empty_text_and_skip_non_text_blocks() -> None:
    image = ImageContent(type="image", data="YQ==", mime_type="image/png")
    message = PromptMessageExtended(role="user", content=[image])
    assert MessageContent.get_first_text(message) is None
    assert message.first_text() == "<no text>"
    assert message.last_text() is None
    assert message.all_text() == ""

    resource = EmbeddedResource(
        type="resource", resource=TextResourceContents(uri="file:///notes.txt", text="notes")
    )
    link = resource_link("https://example.org/x.txt", mime_type="text/plain", description="info")
    message.content.extend([text_content(""), resource, link, image])
    assert MessageContent.get_first_text(message) == message.first_text() == ""
    link_text = "[ResourceLink: x.txt (text/plain)]\nURI: https://example.org/x.txt\ninfo"
    assert message.last_text() == link_text
    assert message.all_text() == f"\nnotes\n{link_text}"


def test_message_normalization_preserves_boundaries_and_existing_metadata() -> None:
    one = PromptMessage(role="assistant", content=text_content("a"))
    two = PromptMessage(role="assistant", content=text_content("b"))
    existing = PromptMessageExtended(role="assistant", channels={"extra": [text_content("x")]})

    messages = normalize_to_extended_list(("ask", one, two, existing))
    assert [m.role for m in messages] == ["user", "assistant", "assistant", "assistant"]
    assert [m.all_text() for m in messages] == ["ask", "a", "b", ""]
    assert messages[-1] is existing
    assert normalize_to_extended_list(existing)[0] is existing
    assert normalize_to_extended_list(one) == [messages[1]]
    assert normalize_to_extended_list("") == [
        PromptMessageExtended(role="user", content=[text_content("")])
    ]
    assert normalize_to_extended_list([]) == []
    assert normalize_to_extended_list(None) == []
    assert ensure_multipart_messages([]) == []
    assert ensure_multipart_messages(None) == []
    assert ensure_multipart_messages([one, two, existing]) == messages[1:]
    assert [m.all_text() for m in PromptMessageExtended.to_extended([one, two])] == ["a\nb"]
