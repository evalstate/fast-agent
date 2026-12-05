import base64
import unittest
from collections.abc import Iterable, Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar, cast

import pytest
from mcp_types import (
    Annotations,
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    Role,
    TextContent,
    TextResourceContents,
)
from openai import AsyncOpenAI

from fast_agent.llm.provider.openai import llm_openai
from fast_agent.llm.provider.openai.multipart_converter_openai import (
    OpenAIConverter,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

if TYPE_CHECKING:
    from openai.types.chat import (
        ChatCompletionMessageParam,
        ChatCompletionToolMessageParam,
        ChatCompletionUserMessageParam,
    )


def content_parts(message: Mapping[str, object]) -> list[dict[str, object]]:
    content = message.get("content", [])
    if isinstance(content, str):
        return []
    if not isinstance(content, Iterable):
        return []
    filtered = [part for part in content if isinstance(part, dict)]
    return cast("list[dict[str, object]]", filtered)


def text_part(message: Mapping[str, object], index: int = 0) -> str:
    part = content_parts(message)[index]
    text = part.get("text")
    assert isinstance(text, str)
    return text


def file_part(message: Mapping[str, object], index: int = 0) -> dict[str, object]:
    part = content_parts(message)[index]
    file_obj = part.get("file")
    assert isinstance(file_obj, dict)
    return cast("dict[str, object]", file_obj)


@pytest.mark.parametrize(
    ("header_value", "expected_content_type"),
    [
        (" application/pdf; charset=utf-8", "application/pdf"),
        ("   ", None),
    ],
)
@pytest.mark.asyncio
async def test_download_remote_file_normalizes_content_type(
    monkeypatch: pytest.MonkeyPatch,
    header_value: str,
    expected_content_type: str | None,
) -> None:
    class _Response:
        headers: ClassVar[dict[str, str]] = {"content-type": header_value}
        content = b"remote data"

        def raise_for_status(self) -> None:
            return None

    class _Client:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        async def __aenter__(self) -> "_Client":
            return self

        async def __aexit__(self, *args: object) -> None:
            del args

        async def get(self, file_url: str) -> _Response:
            assert file_url == "https://example.com/file"
            return _Response()

    monkeypatch.setattr(llm_openai.httpx, "AsyncClient", _Client)
    llm = llm_openai.OpenAILLM(Provider.OPENAI, model="gpt-4.1")

    data, content_type = await llm._download_remote_file("https://example.com/file")

    assert data == b"remote data"
    assert content_type == expected_content_type


IMAGE_BASE64 = base64.b64encode(b"fake_image_data").decode("utf-8")
VIDEO_BASE64 = base64.b64encode(b"fake_video_data").decode("utf-8")
PDF_BASE64 = base64.b64encode(b"fake_pdf_data").decode("utf-8")


def jpeg(annotations: Annotations | None = None) -> ImageContent:
    return ImageContent(
        type="image", data=IMAGE_BASE64, mime_type="image/jpeg", annotations=annotations
    )


def embedded_blob(uri: str, mime_type: str, blob: str) -> EmbeddedResource:
    return EmbeddedResource(
        type="resource",
        resource=BlobResourceContents(
            uri=uri,
            mime_type=mime_type,
            blob=blob,
        ),
    )


def resource_link(filename: str, mime_type: str) -> ResourceLink:
    return ResourceLink(
        type="resource_link",
        uri=f"https://example.com/{filename}",
        name=filename,
        mime_type=mime_type,
    )


def single_message(role: Role, content: list[ContentBlock]) -> Mapping[str, object]:
    [message] = OpenAIConverter.convert_to_openai(PromptMessageExtended(role=role, content=content))
    assert message["role"] == role
    return message


def single_user_part(item: ContentBlock) -> dict[str, object]:
    message = single_message("user", [item])
    assert isinstance(message["content"], list)
    [part] = content_parts(message)
    return part


@pytest.mark.parametrize(
    ("role", "content", "expected"),
    [
        ("user", [], ""),
        ("assistant", [], ""),
        ("user", [TextContent(type="text", text="User message")], "User message"),
        (
            "user",
            [TextContent(type="text", text="This is a test message")],
            "This is a test message",
        ),
        (
            "assistant",
            [TextContent(type="text", text="This is a response from the assistant")],
            "This is a response from the assistant",
        ),
        (
            "assistant",
            [TextContent(type="text", text="Assistant summary"), jpeg()],
            "Assistant summary",
        ),
        ("assistant", [jpeg()], "[Complex content converted to text]"),
        (
            "assistant",
            [AudioContent(type="audio", data="ZmFrZV9hdWRpbw==", mime_type="audio/wav")],
            "[Unsupported audio content: audio/wav]",
        ),
    ],
    ids=[
        "empty-user",
        "empty-assistant",
        "user-text",
        "user-sample-text",
        "assistant-text",
        "assistant-text-and-image",
        "assistant-image-only",
        "assistant-audio",
    ],
)
def test_message_with_string_content(role: Role, content: list[ContentBlock], expected: str):
    message = single_message(role, content)
    assert message["content"] == expected
    assert content_parts(message) == []


@pytest.mark.parametrize(
    ("item", "expected_url"),
    [
        (jpeg(), f"data:image/jpeg;base64,{IMAGE_BASE64}"),
        (
            jpeg(Annotations(audience=["user"], priority=0.5)),
            f"data:image/jpeg;base64,{IMAGE_BASE64}",
        ),
        (
            embedded_blob("https://example.com/image.jpg", "image/jpeg", IMAGE_BASE64),
            "https://example.com/image.jpg",
        ),
        (resource_link("image.jpg", "image/jpeg"), "https://example.com/image.jpg"),
    ],
    ids=["jpeg", "annotated-jpeg-without-detail", "embedded-image-url", "linked-image"],
)
def test_user_image_part(item: ContentBlock, expected_url: str):
    assert single_user_part(item) == {"type": "image_url", "image_url": {"url": expected_url}}


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        (
            embedded_blob("test://example.com/document.pdf", "application/pdf", PDF_BASE64),
            {
                "type": "file",
                "file": {
                    "filename": "document.pdf",
                    "file_data": f"data:application/pdf;base64,{PDF_BASE64}",
                },
            },
        ),
        (
            resource_link("report.pdf", "application/pdf"),
            {
                "type": "file",
                "file": {"filename": "report.pdf", "file_url": "https://example.com/report.pdf"},
            },
        ),
        (
            embedded_blob("file:///tmp/clip.mp4", "video/mp4", VIDEO_BASE64),
            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{VIDEO_BASE64}"}},
        ),
    ],
    ids=["embedded-pdf", "linked-pdf", "embedded-video"],
)
def test_user_file_or_video_part(item: ContentBlock, expected: dict[str, object]):
    assert single_user_part(item) == expected


@pytest.mark.parametrize(
    ("filename", "mime_type", "text"),
    [
        ("document.txt", "text/plain", "This is a test message"),
        ("document.txt", "text/plain", "This is a text resource"),
        (
            "image.svg",
            "image/svg+xml",
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"></svg>',
        ),
        ("example.py", "text/x-python", "def hello_world():\n    print('Hello, world!')"),
    ],
    ids=["plain-text", "plain-text-resource", "svg", "python"],
)
def test_user_text_resource_file_tags(filename: str, mime_type: str, text: str):
    item = EmbeddedResource(
        type="resource",
        resource=TextResourceContents(
            uri=f"test://example.com/{filename}",
            mime_type=mime_type,
            text=text,
        ),
    )
    part = single_user_part(item)
    assert part["type"] == "text"
    tagged = part["text"]
    assert isinstance(tagged, str)
    assert "<fastagent:file" in tagged
    assert f'title="{filename}"' in tagged
    assert f'mimetype="{mime_type}"' in tagged
    assert text in tagged
    assert "</fastagent:file>" in tagged


class TestOpenAIUserConverter(unittest.TestCase):
    """Test cases for conversion from user role MCP message types to OpenAI API."""

    def test_unsupported_video_mime_remains_a_binary_placeholder(self):
        embedded_resource = embedded_blob("file:///tmp/clip.custom", "video/x-custom", VIDEO_BASE64)
        multipart = PromptMessageExtended(role="user", content=[embedded_resource])

        openai_msg = OpenAIConverter.convert_to_openai(multipart)[0]

        self.assertEqual(content_parts(openai_msg)[0]["type"], "text")
        self.assertIn("Binary resource", text_part(openai_msg))

    def test_linked_resource_conversion(self):
        """Test conversion of text-based EmbeddedResource to OpenAI text content with fastagent:file tags."""
        # Create a text resource
        resource_link = ResourceLink(
            uri="test://example.com/document.txt",
            type="resource_link",
            mime_type="text/plain",
            description="Some description",
            name="some name",
        )
        multipart = PromptMessageExtended(role="user", content=[resource_link])

        # Convert to OpenAI format
        openai_msgs = OpenAIConverter.convert_to_openai(multipart)
        self.assertEqual(len(openai_msgs), 1)
        openai_msg = openai_msgs[0]

        # Assertions
        self.assertEqual(openai_msg["role"], "user")
        self.assertEqual(len(content_parts(openai_msg)), 1)
        self.assertEqual(content_parts(openai_msg)[0]["type"], "text")
        self.assertIn("Some description", text_part(openai_msg))
        self.assertIn("some name", text_part(openai_msg))
        self.assertIn("text/plain", text_part(openai_msg))
        self.assertIn("test://example.com/document.txt", text_part(openai_msg))

    def test_multiple_content_blocks(self):
        """Test conversion of messages with multiple content blocks."""
        # Create multiple content blocks
        text_content1 = TextContent(type="text", text="First text")
        image_content = ImageContent(type="image", data=IMAGE_BASE64, mime_type="image/jpeg")
        text_content2 = TextContent(type="text", text="Second text")

        multipart = PromptMessageExtended(
            role="user", content=[text_content1, image_content, text_content2]
        )

        # Convert to OpenAI format
        openai_msgs = OpenAIConverter.convert_to_openai(multipart)
        self.assertEqual(len(openai_msgs), 1)
        openai_msg = openai_msgs[0]

        # Assertions
        self.assertEqual(openai_msg["role"], "user")
        self.assertEqual(len(content_parts(openai_msg)), 3)
        self.assertEqual(content_parts(openai_msg)[0]["type"], "text")
        self.assertEqual(text_part(openai_msg), "First text")
        self.assertEqual(content_parts(openai_msg)[1]["type"], "image_url")
        self.assertEqual(content_parts(openai_msg)[2]["type"], "text")
        self.assertEqual(text_part(openai_msg, 2), "Second text")

    def test_audio_content_conversion_gets_explicit_text_fallback(self):
        audio_content = AudioContent(type="audio", data="ZmFrZV9hdWRpbw==", mime_type="audio/wav")
        multipart = PromptMessageExtended(role="user", content=[audio_content])

        openai_msgs = OpenAIConverter.convert_to_openai(multipart)

        self.assertEqual(len(openai_msgs), 1)
        openai_msg = openai_msgs[0]
        self.assertEqual(openai_msg["role"], "user")
        self.assertEqual(len(content_parts(openai_msg)), 1)
        self.assertEqual(content_parts(openai_msg)[0]["type"], "text")
        self.assertEqual(text_part(openai_msg), "[Unsupported audio content: audio/wav]")


class TestOpenAIAssistantConverter(unittest.TestCase):
    """Test cases for conversion from assistant role MCP message types to OpenAI API."""

    def test_assistant_tool_calls_preserve_text_content(self):
        """Assistant messages can carry text alongside OpenAI tool calls."""
        tool_call = CallToolRequest(
            method="tools/call",
            params=CallToolRequestParams(
                name="lookup",
                arguments={"query": "weather"},
            ),
        )
        multipart = PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="I will check that.")],
            tool_calls={"call_1": tool_call},
        )

        openai_msgs = OpenAIConverter.convert_to_openai(multipart)

        self.assertEqual(len(openai_msgs), 1)
        openai_msg = openai_msgs[0]
        self.assertEqual(openai_msg["role"], "assistant")
        self.assertEqual(openai_msg["content"], "I will check that.")
        tool_calls = cast("Mapping[str, object]", openai_msg).get("tool_calls")
        self.assertIsInstance(tool_calls, list)
        tool_call = cast("list[Mapping[str, object]]", tool_calls)[0]
        function = tool_call["function"]
        self.assertIsInstance(function, dict)
        function = cast("dict[str, object]", function)
        self.assertEqual(tool_call["id"], "call_1")
        self.assertEqual(function["name"], "lookup")
        self.assertEqual(function["arguments"], '{"query": "weather"}')


class TestOpenAIToolConverter(unittest.TestCase):
    """Test cases for conversion of tool results to OpenAI tool messages."""

    def setUp(self):
        """Set up test data."""
        self.sample_text = "This is a tool result"

    def test_tool_result_conversion(self):
        """Test conversion of CallToolResult to OpenAI tool message."""
        # Create a tool result with text content
        text_content = TextContent(type="text", text=self.sample_text)
        tool_result = CallToolResult(content=[text_content], is_error=False)

        # Create a tool call ID
        tool_call_id = "call_abc123"

        # Convert directly to OpenAI tool message
        tool_message = OpenAIConverter.convert_tool_result_to_openai(
            tool_result=tool_result, tool_call_id=tool_call_id
        )
        assert not isinstance(tool_message, tuple)
        tool_message = cast("ChatCompletionToolMessageParam", tool_message)

        # Assertions
        self.assertEqual(tool_message["role"], "tool")
        self.assertEqual(tool_message["tool_call_id"], tool_call_id)
        self.assertEqual(tool_message["content"], self.sample_text)

    def test_multiple_tool_results_with_mixed_content(self):
        """Test conversion of multiple tool results with different content types."""
        # Create first tool result with text only
        text_result = CallToolResult(
            content=[TextContent(type="text", text="Text-only result")], is_error=False
        )

        # Create second tool result with image
        image_base64 = base64.b64encode(b"fake_image_data").decode("utf-8")
        image_content = ImageContent(type="image", data=image_base64, mime_type="image/jpeg")
        image_result = CallToolResult(
            content=[TextContent(type="text", text="Here's the image:"), image_content],
            is_error=False,
        )

        # Create tool call IDs
        tool_call_id1 = "call_text_only"
        tool_call_id2 = "call_with_image"

        # Create a dict of tool_call_id -> result
        results = {tool_call_id1: text_result, tool_call_id2: image_result}

        # Convert to OpenAI tool messages
        tool_messages = OpenAIConverter.convert_function_results_to_openai(results)

        # Assertions
        self.assertEqual(len(tool_messages), 3)

        # Check first tool message (text only)
        tool_msg0 = cast("ChatCompletionToolMessageParam", tool_messages[0])
        self.assertEqual(tool_msg0["role"], "tool")
        self.assertEqual(tool_msg0["tool_call_id"], tool_call_id1)
        self.assertEqual(tool_msg0["content"], "Text-only result")

        # Check second tool message (with image)
        tool_msg1 = cast("ChatCompletionToolMessageParam", tool_messages[1])
        self.assertEqual(tool_msg1["role"], "tool")
        self.assertEqual(tool_msg1["tool_call_id"], tool_call_id2)
        self.assertEqual(tool_msg1["content"], "Here's the image:")
        user_msg = cast("ChatCompletionUserMessageParam", tool_messages[2])
        self.assertEqual(user_msg["role"], "user")
        self.assertEqual(content_parts(user_msg)[0]["type"], "image_url")

    def test_tool_result_with_mixed_content(self):
        """Test conversion of tool result with mixed content types."""
        # Create a tool result with text, image, and embedded resource
        text_content = TextContent(type="text", text="Here's the analysis:")

        # Add an image
        image_base64 = base64.b64encode(b"fake_image_data").decode("utf-8")
        image_content = ImageContent(type="image", data=image_base64, mime_type="image/jpeg")

        # Add a PDF file
        pdf_base64 = base64.b64encode(b"fake_pdf_data").decode("utf-8")
        pdf_resource = BlobResourceContents(
            uri="test://example.com/document.pdf",
            mime_type="application/pdf",
            blob=pdf_base64,
        )
        pdf_embedded = EmbeddedResource(type="resource", resource=pdf_resource)

        # Create the tool result with all content types
        tool_result = CallToolResult(
            content=[text_content, image_content, pdf_embedded], is_error=False
        )

        # Create a tool call ID
        tool_call_id = "call_mixed_content"

        # Convert to OpenAI tool message
        tool_message = OpenAIConverter.convert_tool_result_to_openai(
            tool_result=tool_result, tool_call_id=tool_call_id
        )

        assert isinstance(tool_message, tuple)
        tool_msg, user_messages = tool_message
        tool_msg = cast("ChatCompletionToolMessageParam", tool_msg)
        user_msg = cast("ChatCompletionUserMessageParam", user_messages[0])

        self.assertEqual(tool_msg["role"], "tool")
        self.assertEqual(tool_msg["tool_call_id"], tool_call_id)
        self.assertEqual(tool_msg["content"], "Here's the analysis:")

        self.assertEqual(user_msg["role"], "user")
        self.assertEqual(content_parts(user_msg)[0]["type"], "image_url")

        self.assertEqual(content_parts(user_msg)[1]["type"], "file")
        self.assertEqual(
            file_part(user_msg, 1)["file_data"],
            f"data:application/pdf;base64,{pdf_base64}",
        )

    def test_tool_result_prefers_structured_content_for_tool_text(self):
        """Test that structuredContent becomes the canonical tool text payload."""
        image_base64 = base64.b64encode(b"fake_image_data").decode("utf-8")
        image_content = ImageContent(type="image", data=image_base64, mime_type="image/jpeg")
        tool_result = CallToolResult(
            content=[
                TextContent(type="text", text="stale summary"),
                TextContent(type="text", text="ignored detail"),
                image_content,
            ],
            structured_content={"status": "fresh", "value": 3},
            is_error=False,
        )

        converted = OpenAIConverter.convert_tool_result_to_openai(
            tool_result=tool_result,
            tool_call_id="call_structured",
        )

        assert isinstance(converted, tuple)
        tool_msg, user_messages = converted
        tool_msg = cast("ChatCompletionToolMessageParam", tool_msg)
        user_msg = cast("ChatCompletionUserMessageParam", user_messages[0])

        self.assertEqual(tool_msg["content"], '{"status":"fresh","value":3}')
        self.assertEqual(user_msg["role"], "user")
        self.assertEqual(content_parts(user_msg)[0]["type"], "image_url")

    def test_tool_result_resource_link_pdf_becomes_user_file_message(self):
        """PDF ResourceLinks in tool results use OpenAI's internal file_url shape."""
        pdf_link = resource_link("report.pdf", "application/pdf")
        tool_result = CallToolResult(
            content=[TextContent(type="text", text="attached"), pdf_link],
            is_error=False,
        )

        converted = OpenAIConverter.convert_tool_result_to_openai(
            tool_result=tool_result,
            tool_call_id="call_pdf",
        )

        assert isinstance(converted, tuple)
        tool_msg, user_messages = converted
        tool_msg = cast("ChatCompletionToolMessageParam", tool_msg)
        user_msg = cast("ChatCompletionUserMessageParam", user_messages[0])

        self.assertEqual(tool_msg["content"], "attached")
        self.assertEqual(content_parts(user_msg)[0]["type"], "file")
        self.assertEqual(file_part(user_msg)["filename"], "report.pdf")
        self.assertEqual(file_part(user_msg)["file_url"], "https://example.com/report.pdf")

    def test_empty_schema_behavior(self):
        """Test adjustment of parameters for empty schema."""
        input_schema = {
            "type": "object",
        }
        an_llm = llm_openai.OpenAILLM(Provider.OPENAI)
        adjusted = an_llm.adjust_schema(input_schema)
        assert adjusted["properties"] == {}


class TestTextConcatenation(unittest.TestCase):
    """Test cases for concatenating adjacent text blocks."""

    def test_adjacent_text_blocks_concatenation(self):
        """Test that adjacent text blocks are concatenated when requested."""
        # Create multiple adjacent text blocks
        text1 = TextContent(type="text", text="First sentence.")
        text2 = TextContent(type="text", text="Second sentence.")
        text3 = TextContent(type="text", text="Third sentence.")

        multipart = PromptMessageExtended(role="user", content=[text1, text2, text3])

        # Convert with concatenation enabled
        openai_msgs = OpenAIConverter.convert_to_openai(multipart, concatenate_text_blocks=True)
        self.assertEqual(len(openai_msgs), 1)
        openai_msg = openai_msgs[0]

        # Assertions - should have combined all text blocks
        self.assertEqual(openai_msg["role"], "user")
        self.assertEqual(len(content_parts(openai_msg)), 1)
        self.assertEqual(content_parts(openai_msg)[0]["type"], "text")
        self.assertEqual(
            text_part(openai_msg),
            "First sentence. Second sentence. Third sentence.",
        )

    def test_mixed_content_with_concatenation(self):
        """Test concatenation with mixed content types."""
        # Create content with text blocks separated by an image
        text1 = TextContent(type="text", text="Text before image.")

        image_base64 = base64.b64encode(b"fake_image_data").decode("utf-8")
        image = ImageContent(type="image", data=image_base64, mime_type="image/jpeg")

        text2 = TextContent(type="text", text="Text after image.")
        text3 = TextContent(type="text", text="More text after image.")

        multipart = PromptMessageExtended(role="user", content=[text1, image, text2, text3])

        # Convert with concatenation enabled
        openai_msgs = OpenAIConverter.convert_to_openai(multipart, concatenate_text_blocks=True)
        self.assertEqual(len(openai_msgs), 1)
        openai_msg = openai_msgs[0]

        # Assertions - should have concatenated adjacent text blocks but kept them separate from image
        self.assertEqual(openai_msg["role"], "user")
        self.assertEqual(len(content_parts(openai_msg)), 3)

        # First block should be the first text
        self.assertEqual(content_parts(openai_msg)[0]["type"], "text")
        self.assertEqual(text_part(openai_msg), "Text before image.")

        # Second block should be the image
        self.assertEqual(content_parts(openai_msg)[1]["type"], "image_url")

        # Third block should be combined text2 and text3
        self.assertEqual(content_parts(openai_msg)[2]["type"], "text")
        self.assertEqual(text_part(openai_msg, 2), "Text after image. More text after image.")

    def test_tool_result_with_concatenation(self):
        """Test that tool results can use text concatenation."""
        # Create a tool result with multiple text blocks
        text1 = TextContent(type="text", text="First part of result.")
        text2 = TextContent(type="text", text="Second part of result.")

        tool_result = CallToolResult(content=[text1, text2], is_error=False)

        # Convert with concatenation enabled
        tool_message = OpenAIConverter.convert_tool_result_to_openai(
            tool_result=tool_result,
            tool_call_id="call_123",
            concatenate_text_blocks=True,
        )
        assert not isinstance(tool_message, tuple)
        tool_message = cast("ChatCompletionToolMessageParam", tool_message)

        # Assertions - should have concatenated the text blocks
        self.assertEqual(tool_message["role"], "tool")
        self.assertEqual(tool_message["tool_call_id"], "call_123")
        self.assertTrue(isinstance(tool_message["content"], str))
        self.assertEqual(tool_message["content"], "First part of result. Second part of result.")

    def test_convert_unsupported_binary_format(self):
        """Test handling of unsupported binary formats."""
        # Create a binary resource with an unsupported format
        binary_base64 = base64.b64encode(b"fake_binary_data").decode("utf-8")
        binary_resource = BlobResourceContents(
            uri="test://example.com/data.bin",
            mime_type="application/octet-stream",
            blob=binary_base64,
        )
        embedded_resource = EmbeddedResource(type="resource", resource=binary_resource)
        multipart = PromptMessageExtended(role="user", content=[embedded_resource])

        # Convert to OpenAI format
        openai_msgs = OpenAIConverter.convert_to_openai(multipart)
        self.assertEqual(len(openai_msgs), 1)
        openai_msg = openai_msgs[0]

        # Assertions - should create a text message mentioning the resource
        self.assertEqual(openai_msg["role"], "user")
        self.assertEqual(len(content_parts(openai_msg)), 1)
        self.assertEqual(content_parts(openai_msg)[0]["type"], "text")
        self.assertIn("Binary resource", text_part(openai_msg))
        self.assertIn("data.bin", text_part(openai_msg))


@pytest.mark.asyncio
async def test_normalize_chat_completion_files_uploads_remote_document(monkeypatch):
    llm = llm_openai.OpenAILLM(Provider.OPENAI, model="gpt-4.1")
    client = AsyncOpenAI(api_key="test")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "filename": "report.pdf",
                        "file_url": "https://example.com/report.pdf",
                    },
                }
            ],
        }
    ]

    async def fake_download_remote_file(
        file_url: str,
    ) -> tuple[bytes | None, str | None]:
        assert file_url == "https://example.com/report.pdf"
        return b"%PDF-1.4 remote", "application/pdf"

    async def fake_upload_file_bytes(
        _client,
        data: bytes,
        filename: str | None,
        mime_type: str | None,
        *,
        already_counted: bool = False,
    ) -> str:
        assert already_counted
        assert data == b"%PDF-1.4 remote"
        assert filename == "report.pdf"
        assert mime_type == "application/pdf"
        return "file_remote_pdf"

    monkeypatch.setattr(llm, "_download_remote_file", fake_download_remote_file)
    monkeypatch.setattr(llm, "_upload_file_bytes", fake_upload_file_bytes)

    normalized = await llm._normalize_chat_completion_files(
        client,
        cast("list[ChatCompletionMessageParam]", messages),
    )

    assert normalized == [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_id": "file_remote_pdf",
                    },
                }
            ],
        }
    ]


@pytest.mark.asyncio
async def test_normalize_chat_completion_files_reuses_remote_uploads_without_download(
    monkeypatch,
):
    llm = llm_openai.OpenAILLM(Provider.OPENAI, model="gpt-4.1")
    client = AsyncOpenAI(api_key="test")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "filename": "report.pdf",
                        "file_url": "https://example.com/report.pdf",
                    },
                }
            ],
        }
    ]
    downloads: list[str] = []
    uploads: list[bytes] = []
    progress: list[tuple[int, int]] = []

    async def fake_download_remote_file(file_url: str) -> tuple[bytes | None, str | None]:
        downloads.append(file_url)
        return b"%PDF-1.4 remote", "application/pdf"

    async def fake_create(*, file, purpose):
        uploads.append(file[1])
        return SimpleNamespace(id="file_remote_pdf")

    monkeypatch.setattr(llm, "_download_remote_file", fake_download_remote_file)
    monkeypatch.setattr(client.files, "create", fake_create)
    monkeypatch.setattr(
        llm, "_log_upload_progress", lambda n, total, **_: progress.append((n, total))
    )

    for _ in range(2):
        normalized = await llm._normalize_chat_completion_files(
            client, cast("list[ChatCompletionMessageParam]", messages)
        )
        assert normalized[0]["content"] == [
            {"type": "file", "file": {"file_id": "file_remote_pdf"}}
        ]

    # History attachments are fetched once, not on every turn.
    assert downloads == ["https://example.com/report.pdf"]
    assert uploads == [b"%PDF-1.4 remote"]
    assert progress == [(1, 1)]
