import base64
import json
import unittest
from collections.abc import Iterable, Mapping
from typing import cast

import pytest
from mcp_types import (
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

from fast_agent.constants import (
    ANTHROPIC_ASSISTANT_RAW_CONTENT,
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
    ANTHROPIC_THINKING_BLOCKS,
)
from fast_agent.llm.provider.anthropic.multipart_converter_anthropic import (
    ANTHROPIC_FILE_ID_META_KEY,
    AnthropicConverter,
)
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

PDF_BASE64 = base64.b64encode(b"fake_pdf_data").decode("utf-8")


def content_blocks(message: Mapping[str, object]) -> list[dict[str, object]]:
    content = message.get("content", [])
    if isinstance(content, str):
        return []
    if not isinstance(content, Iterable):
        return []
    filtered = [block for block in content if isinstance(block, dict)]
    return cast("list[dict[str, object]]", filtered)


def block_source(block: dict[str, object]) -> dict[str, object]:
    source = block.get("source")
    assert isinstance(source, dict)
    return cast("dict[str, object]", source)


def block_content(block: dict[str, object]) -> list[dict[str, object]]:
    content = block.get("content", [])
    if isinstance(content, str):
        return []
    if not isinstance(content, Iterable):
        return []
    filtered = [item for item in content if isinstance(item, dict)]
    return cast("list[dict[str, object]]", filtered)


IMAGE_BASE64 = base64.b64encode(b"fake_image_data").decode("utf-8")


def embedded_blob(uri: str, mime_type: str, blob: str) -> EmbeddedResource:
    return EmbeddedResource(
        type="resource",
        resource=BlobResourceContents(
            uri=uri,
            mime_type=mime_type,
            blob=blob,
        ),
    )


def create_pdf_resource(pdf_base64: str) -> EmbeddedResource:
    return embedded_blob("test://example.com/document.pdf", "application/pdf", pdf_base64)


def linked_resource(filename: str, mime_type: str) -> ResourceLink:
    return ResourceLink(
        type="resource_link",
        uri=f"https://example.com/{filename}",
        name=filename,
        mime_type=mime_type,
    )


def text_document(text: str) -> EmbeddedResource:
    return EmbeddedResource(
        type="resource",
        resource=TextResourceContents(
            uri="test://example.com/document.txt",
            mime_type="text/plain",
            text=text,
        ),
    )


def jpeg() -> ImageContent:
    return ImageContent(type="image", data=IMAGE_BASE64, mime_type="image/jpeg")


@pytest.mark.parametrize(
    ("item", "block_type", "source"),
    [
        (jpeg(), "image", {"type": "base64", "media_type": "image/jpeg", "data": IMAGE_BASE64}),
        (
            create_pdf_resource(PDF_BASE64),
            "document",
            {"type": "base64", "media_type": "application/pdf", "data": PDF_BASE64},
        ),
        (
            embedded_blob("https://example.com/image.jpg", "image/jpeg", IMAGE_BASE64),
            "image",
            {"type": "url", "url": "https://example.com/image.jpg"},
        ),
        (
            linked_resource("image.jpg", "image/jpeg"),
            "image",
            {"type": "url", "url": "https://example.com/image.jpg"},
        ),
        (
            embedded_blob("https://example.com/document.pdf", "application/pdf", PDF_BASE64),
            "document",
            {"type": "url", "url": "https://example.com/document.pdf"},
        ),
    ],
    ids=[
        "image-data",
        "embedded-pdf-data",
        "embedded-image-url",
        "linked-image",
        "embedded-pdf-url",
    ],
)
def test_user_media_block(item: ContentBlock, block_type: str, source: dict[str, str]):
    message = AnthropicConverter.convert_to_anthropic(
        PromptMessageExtended(role="user", content=[item])
    )
    assert message["role"] == "user"
    [block] = content_blocks(message)
    assert block["type"] == block_type
    assert block_source(block) == source


@pytest.mark.parametrize(
    ("filename", "mime_type", "block_type"),
    [("image.jpg", "image/jpeg", "image"), ("document.pdf", "application/pdf", "document")],
    ids=["linked-image", "linked-pdf"],
)
def test_tool_result_url_block(filename: str, mime_type: str, block_type: str):
    result = CallToolResult(content=[linked_resource(filename, mime_type)], is_error=False)
    message = AnthropicConverter.create_tool_results_message(
        [("toolu_01D7FLrfh4GYq7yT1ULFeyMV", result)]
    )
    [tool_result] = content_blocks(message)
    [block] = block_content(tool_result)
    assert block["type"] == block_type
    assert block_source(block) == {"type": "url", "url": f"https://example.com/{filename}"}


@pytest.mark.parametrize(
    ("role", "text", "extra_content"),
    [
        ("user", "This is a test message", []),
        ("assistant", "This is a response from the assistant", []),
        ("assistant", "This is a test message", [jpeg()]),
        ("assistant", "This is a response from the assistant", [jpeg()]),
        (
            "assistant",
            "This is a response from the assistant",
            [text_document("Some document content")],
        ),
    ],
    ids=[
        "user-text",
        "assistant-text",
        "assistant-text-and-image",
        "assistant-reply-and-image",
        "assistant-text-and-resource",
    ],
)
def test_message_preserves_text(role: Role, text: str, extra_content: list[ContentBlock]):
    message = AnthropicConverter.convert_to_anthropic(
        PromptMessageExtended(
            role=role, content=[TextContent(type="text", text=text), *extra_content]
        )
    )
    assert message["role"] == role
    assert content_blocks(message) == [{"type": "text", "text": text}]


@pytest.mark.parametrize("role", ["user", "assistant"], ids=["empty-user", "empty-assistant"])
def test_empty_message(role: Role):
    message = AnthropicConverter.convert_to_anthropic(PromptMessageExtended(role=role, content=[]))
    assert message["role"] == role
    assert not content_blocks(message)


@pytest.mark.parametrize(
    "text",
    ["This is a test message", "This is a text resource"],
    ids=["sample-text", "resource-text"],
)
def test_plain_text_document(text: str):
    message = AnthropicConverter.convert_to_anthropic(
        PromptMessageExtended(role="user", content=[text_document(text)])
    )
    assert message["role"] == "user"
    [block] = content_blocks(message)
    assert block["type"] == "document"
    assert block["title"] == "document.txt"
    assert block_source(block) == {"type": "text", "media_type": "text/plain", "data": text}


@pytest.mark.parametrize(
    "filename_or_uri", ["example.py", "file:///projects/example.py"], ids=["filename", "file-uri"]
)
def test_code_document_title(filename_or_uri: str):
    code = "def hello_world():\n    print('Hello, world!')"
    resource = create_text_resource(code, filename_or_uri, mime_type="text/x-python")
    message = AnthropicConverter.convert_to_anthropic(
        PromptMessageExtended(
            role="user", content=[EmbeddedResource(type="resource", resource=resource)]
        )
    )
    [block] = content_blocks(message)
    assert block["title"] == "example.py"
    assert block_source(block)["data"] == code
    assert block_source(block)["media_type"] == "text/plain"


class TestAnthropicUserConverter(unittest.TestCase):
    """Test cases for conversion from user role MCP message types to Anthropic API."""

    def setUp(self):
        """Set up test data."""
        self.sample_text = "This is a test message"
        self.sample_image_base64 = IMAGE_BASE64

    def test_embedded_resource_office_document_uses_uploaded_file_source(self):
        """Test office documents use Anthropic file document source when pre-uploaded."""
        resource = BlobResourceContents(
            uri="file:///tmp/report.docx",
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            blob=PDF_BASE64,
        )
        resource.meta = {ANTHROPIC_FILE_ID_META_KEY: "file_abc123"}
        embedded_resource = EmbeddedResource(type="resource", resource=resource)
        multipart = PromptMessageExtended(role="user", content=[embedded_resource])

        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)

        self.assertEqual(anthropic_msg["role"], "user")
        self.assertEqual(len(content_blocks(anthropic_msg)), 1)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "document")
        self.assertEqual(block_source(content_blocks(anthropic_msg)[0])["type"], "file")
        self.assertEqual(block_source(content_blocks(anthropic_msg)[0])["file_id"], "file_abc123")

    def test_multiple_content_blocks(self):
        """Test conversion of messages with multiple content blocks."""
        # Create multiple content blocks
        text_content1 = TextContent(type="text", text="First text")
        image_content = ImageContent(
            type="image", data=self.sample_image_base64, mime_type="image/jpeg"
        )
        text_content2 = TextContent(type="text", text="Second text")

        multipart = PromptMessageExtended(
            role="user", content=[text_content1, image_content, text_content2]
        )

        # Convert to Anthropic format
        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)

        # Assertions - using dictionary access
        self.assertEqual(anthropic_msg["role"], "user")
        self.assertEqual(len(content_blocks(anthropic_msg)), 3)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "text")
        self.assertEqual(content_blocks(anthropic_msg)[0]["text"], "First text")
        self.assertEqual(content_blocks(anthropic_msg)[1]["type"], "image")
        self.assertEqual(content_blocks(anthropic_msg)[2]["type"], "text")
        self.assertEqual(content_blocks(anthropic_msg)[2]["text"], "Second text")

    def test_unsupported_mime_type_handling(self):
        """Test handling of unsupported MIME types."""
        # Create an image with unsupported mime type
        image_content = ImageContent(
            type="image",
            data=self.sample_image_base64,
            mime_type="image/bmp",  # Unsupported in Anthropic API
        )
        text_content = TextContent(type="text", text="This is some text")
        multipart = PromptMessageExtended(role="user", content=[text_content, image_content])

        # Convert to Anthropic format - should convert unsupported image to text fallback
        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)

        # Should have kept the text content and added a fallback text for the image
        self.assertEqual(len(content_blocks(anthropic_msg)), 2)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "text")
        self.assertEqual(content_blocks(anthropic_msg)[0]["text"], "This is some text")
        self.assertEqual(content_blocks(anthropic_msg)[1]["type"], "text")
        fallback_text = content_blocks(anthropic_msg)[1]["text"]
        self.assertIsInstance(fallback_text, str)
        assert isinstance(fallback_text, str)
        self.assertIn("Image with unsupported format 'image/bmp'", fallback_text)

    def test_svg_resource_conversion(self):
        """Test handling of SVG resources - should convert to code block."""
        # Create an embedded SVG resource
        svg_content = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"></svg>'
        svg_resource = TextResourceContents(
            uri="test://example.com/image.svg",
            mime_type="image/svg+xml",
            text=svg_content,
        )
        embedded_resource = EmbeddedResource(type="resource", resource=svg_resource)
        multipart = PromptMessageExtended(role="user", content=[embedded_resource])

        # Convert to Anthropic format - should extract SVG as text
        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)

        # Should be converted to a text block with the SVG code
        self.assertEqual(len(content_blocks(anthropic_msg)), 1)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "text")
        svg_text = content_blocks(anthropic_msg)[0]["text"]
        self.assertIsInstance(svg_text, str)
        assert isinstance(svg_text, str)
        self.assertIn("```xml", svg_text)
        self.assertIn(svg_content, svg_text)

    def test_mixed_content_with_unsupported_formats(self):
        """Test conversion of mixed content where some items are unsupported."""
        # Create mixed content with supported and unsupported items
        text_content = TextContent(type="text", text=self.sample_text)
        unsupported_image = ImageContent(
            type="image",
            data=self.sample_image_base64,
            mime_type="image/bmp",  # Unsupported
        )
        supported_image = ImageContent(
            type="image",
            data=self.sample_image_base64,
            mime_type="image/jpeg",  # Supported
        )

        multipart = PromptMessageExtended(
            role="user", content=[text_content, unsupported_image, supported_image]
        )

        # Convert to Anthropic format
        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)

        # Should have kept the text, created fallback for unsupported, and kept supported image
        self.assertEqual(len(content_blocks(anthropic_msg)), 3)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "text")
        self.assertEqual(content_blocks(anthropic_msg)[0]["text"], self.sample_text)
        self.assertEqual(
            content_blocks(anthropic_msg)[1]["type"], "text"
        )  # Fallback text for unsupported
        self.assertEqual(content_blocks(anthropic_msg)[2]["type"], "image")  # Supported image kept
        self.assertEqual(block_source(content_blocks(anthropic_msg)[2])["media_type"], "image/jpeg")

    def test_multipart_with_tool_results_and_content(self):
        """Test conversion of PromptMessageExtended with both tool_results and content."""
        # Create tool results
        tool_result = CallToolResult(
            content=[TextContent(type="text", text="Tool execution result")], is_error=False
        )

        # Create additional content
        additional_text = TextContent(type="text", text="What should I do next?")

        # Create multipart message with both tool_results and content
        multipart = PromptMessageExtended(
            role="user", content=[additional_text], tool_results={"tool_id_1": tool_result}
        )

        # Convert to Anthropic format
        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)

        # Assertions
        self.assertEqual(anthropic_msg["role"], "user")
        self.assertEqual(len(content_blocks(anthropic_msg)), 2)

        # First block should be tool_result (must come first per Anthropic API)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "tool_result")
        self.assertEqual(content_blocks(anthropic_msg)[0]["tool_use_id"], "tool_id_1")
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[0]["type"], "text")
        self.assertEqual(
            block_content(content_blocks(anthropic_msg)[0])[0]["text"], "Tool execution result"
        )

        # Second block should be the additional content
        self.assertEqual(content_blocks(anthropic_msg)[1]["type"], "text")
        self.assertEqual(content_blocks(anthropic_msg)[1]["text"], "What should I do next?")

    def test_unsupported_binary_resource_conversion(self):
        """Test handling of unsupported binary resource types."""
        # Create an embedded resource with binary data
        binary_data = base64.b64encode(b"This is binary data").decode("utf-8")  # 20 bytes of data
        binary_resource = BlobResourceContents(
            uri="test://example.com/data.bin",
            mime_type="application/octet-stream",
            blob=binary_data,
        )
        embedded_resource = EmbeddedResource(type="resource", resource=binary_resource)
        multipart = PromptMessageExtended(role="user", content=[embedded_resource])

        # Convert to Anthropic format - should create text fallback
        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)

        # Should have a fallback text block
        self.assertEqual(len(content_blocks(anthropic_msg)), 1)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "text")

        # Check that the content describes it as unsupported format
        fallback_text = content_blocks(anthropic_msg)[0]["text"]
        self.assertIsInstance(fallback_text, str)
        assert isinstance(fallback_text, str)
        self.assertIn(
            "Embedded Resource test://example.com/data.bin with unsupported format application/octet-stream (28 characters)",
            fallback_text,
        )


class TestAnthropicToolConverter(unittest.TestCase):
    """Test cases for conversion of tool results to Anthropic API format."""

    def setUp(self):
        """Set up test data."""
        self.sample_text = "This is a tool result"
        self.sample_image_base64 = IMAGE_BASE64
        self.tool_use_id = "toolu_01D7FLrfh4GYq7yT1ULFeyMV"

    def test_pdf_result_conversion(self):
        """Test conversion places PDF inside the tool_result content."""
        # Create a tool result with text and PDF content
        text_content = TextContent(type="text", text=self.sample_text)
        pdf_content = create_pdf_resource(PDF_BASE64)
        tool_result = CallToolResult(content=[text_content, pdf_content], is_error=False)

        # Convert to Anthropic format
        anthropic_msg = AnthropicConverter.create_tool_results_message(
            [(self.tool_use_id, tool_result)]
        )

        # Assertions
        self.assertEqual(anthropic_msg["role"], "user")
        # Now a single tool_result block that contains both text and the document
        self.assertEqual(len(content_blocks(anthropic_msg)), 1)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "tool_result")
        self.assertEqual(content_blocks(anthropic_msg)[0]["tool_use_id"], self.tool_use_id)
        self.assertEqual(len(block_content(content_blocks(anthropic_msg)[0])), 2)
        # First inner block: text
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[0]["type"], "text")
        self.assertEqual(
            block_content(content_blocks(anthropic_msg)[0])[0]["text"], self.sample_text
        )
        # Second inner block: document (PDF)
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[1]["type"], "document")
        self.assertEqual(
            block_source(block_content(content_blocks(anthropic_msg)[0])[1])["type"],
            "base64",
        )
        self.assertEqual(
            block_source(block_content(content_blocks(anthropic_msg)[0])[1])["media_type"],
            "application/pdf",
        )
        self.assertEqual(
            block_source(block_content(content_blocks(anthropic_msg)[0])[1])["data"],
            PDF_BASE64,
        )

    def test_binary_only_tool_result_conversion(self):
        """Binary-only tool result should be a single tool_result with a document inside."""
        # Create a PDF embedded resource with no text content
        pdf_content = create_pdf_resource(PDF_BASE64)
        tool_result = CallToolResult(content=[pdf_content], is_error=False)

        # Test the message creation with this result
        anthropic_msg = AnthropicConverter.create_tool_results_message(
            [(self.tool_use_id, tool_result)]
        )

        # Should have a single tool_result block with the PDF document inside
        self.assertEqual(anthropic_msg["role"], "user")
        self.assertEqual(len(content_blocks(anthropic_msg)), 1)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "tool_result")
        self.assertEqual(len(block_content(content_blocks(anthropic_msg)[0])), 1)
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[0]["type"], "document")

    def test_tool_result_unsupported_resource_link_falls_back_to_text(self):
        """Unsupported ResourceLinks in tool results remain visible as text."""
        resource = ResourceLink(
            type="resource_link",
            uri="https://example.com/archive.zip",
            mime_type="application/zip",
            name="archive.zip",
        )
        tool_result = CallToolResult(content=[resource], is_error=False)

        anthropic_msg = AnthropicConverter.create_tool_results_message(
            [(self.tool_use_id, tool_result)]
        )

        inner = block_content(content_blocks(anthropic_msg)[0])
        self.assertEqual(inner[0]["type"], "text")
        self.assertIn("https://example.com/archive.zip", str(inner[0]["text"]))

    def test_create_tool_results_message(self):
        """Test creation of user message with multiple tool results."""
        # Create two tool results
        text_content = TextContent(type="text", text=self.sample_text)
        image_content = ImageContent(
            type="image", data=self.sample_image_base64, mime_type="image/jpeg"
        )

        tool_result1 = CallToolResult(content=[text_content], is_error=False)

        tool_result2 = CallToolResult(content=[image_content], is_error=False)

        tool_use_id1 = "tool_id_1"
        tool_use_id2 = "tool_id_2"

        # Create tool results list
        tool_results = [(tool_use_id1, tool_result1), (tool_use_id2, tool_result2)]

        # Convert to Anthropic message
        anthropic_msg = AnthropicConverter.create_tool_results_message(tool_results)

        # Assertions
        self.assertEqual(anthropic_msg["role"], "user")
        self.assertEqual(len(content_blocks(anthropic_msg)), 2)

        # Check first tool result
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "tool_result")
        self.assertEqual(content_blocks(anthropic_msg)[0]["tool_use_id"], tool_use_id1)
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[0]["type"], "text")
        self.assertEqual(
            block_content(content_blocks(anthropic_msg)[0])[0]["text"], self.sample_text
        )

        # Check second tool result
        self.assertEqual(content_blocks(anthropic_msg)[1]["type"], "tool_result")
        self.assertEqual(content_blocks(anthropic_msg)[1]["tool_use_id"], tool_use_id2)
        self.assertEqual(block_content(content_blocks(anthropic_msg)[1])[0]["type"], "image")

    def test_create_tool_results_message_with_error(self):
        """Test creation of tool results message with error flag."""
        # Create a tool result with error flag set
        error_content = TextContent(type="text", text="Error: Something went wrong")
        tool_result = CallToolResult(content=[error_content], is_error=True)
        tool_use_id = "tool_error_id"

        # Convert to Anthropic message
        anthropic_msg = AnthropicConverter.create_tool_results_message([(tool_use_id, tool_result)])

        # Assertions
        self.assertEqual(anthropic_msg["role"], "user")
        self.assertEqual(len(content_blocks(anthropic_msg)), 1)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "tool_result")
        self.assertEqual(content_blocks(anthropic_msg)[0]["tool_use_id"], tool_use_id)
        self.assertEqual(content_blocks(anthropic_msg)[0]["is_error"], True)
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[0]["type"], "text")
        self.assertEqual(
            block_content(content_blocks(anthropic_msg)[0])[0]["text"],
            "Error: Something went wrong",
        )

    def test_create_tool_results_message_with_empty_content(self):
        """Test creation of tool results message with empty content."""
        # Create a tool result with no content
        tool_result = CallToolResult(content=[], is_error=False)
        tool_use_id = "tool_empty_id"

        # Convert to Anthropic message
        anthropic_msg = AnthropicConverter.create_tool_results_message([(tool_use_id, tool_result)])

        # Should have a placeholder text block
        self.assertEqual(anthropic_msg["role"], "user")
        self.assertEqual(len(content_blocks(anthropic_msg)), 1)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "tool_result")
        self.assertEqual(content_blocks(anthropic_msg)[0]["tool_use_id"], tool_use_id)
        self.assertEqual(len(block_content(content_blocks(anthropic_msg)[0])), 1)
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[0]["type"], "text")
        self.assertEqual(
            block_content(content_blocks(anthropic_msg)[0])[0]["text"],
            "[No content in tool result]",
        )

    def test_create_tool_results_message_with_unsupported_image(self):
        """Test handling of unsupported image format in tool results message."""
        # Create a tool result with unsupported image format
        unsupported_image = ImageContent(
            type="image",
            data=self.sample_image_base64,
            mime_type="image/bmp",  # Unsupported
        )
        tool_result = CallToolResult(content=[unsupported_image], is_error=False)
        tool_use_id = "tool_unsupported_id"

        # Convert to Anthropic message
        anthropic_msg = AnthropicConverter.create_tool_results_message([(tool_use_id, tool_result)])

        # Unsupported image should be converted to text
        self.assertEqual(anthropic_msg["role"], "user")
        self.assertEqual(len(content_blocks(anthropic_msg)), 1)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "tool_result")
        self.assertEqual(len(block_content(content_blocks(anthropic_msg)[0])), 1)
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[0]["type"], "text")
        unsupported_text = block_content(content_blocks(anthropic_msg)[0])[0]["text"]
        self.assertIsInstance(unsupported_text, str)
        assert isinstance(unsupported_text, str)
        self.assertIn("Image with unsupported format 'image/bmp'", unsupported_text)

    def test_create_tool_results_message_with_mixed_content(self):
        """Test creation of tool results message with mixed text and image content."""
        # Create a tool result with text and image content
        text_content = TextContent(type="text", text=self.sample_text)
        image_content = ImageContent(
            type="image", data=self.sample_image_base64, mime_type="image/jpeg"
        )
        tool_result = CallToolResult(content=[text_content, image_content], is_error=False)
        tool_use_id = "tool_mixed_id"

        # Convert to Anthropic message
        anthropic_msg = AnthropicConverter.create_tool_results_message([(tool_use_id, tool_result)])

        # Assertions
        self.assertEqual(anthropic_msg["role"], "user")
        self.assertEqual(len(content_blocks(anthropic_msg)), 1)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "tool_result")
        self.assertEqual(content_blocks(anthropic_msg)[0]["tool_use_id"], tool_use_id)
        self.assertEqual(len(block_content(content_blocks(anthropic_msg)[0])), 2)
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[0]["type"], "text")
        self.assertEqual(
            block_content(content_blocks(anthropic_msg)[0])[0]["text"], self.sample_text
        )
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[1]["type"], "image")

    def test_create_tool_results_message_with_text_resource(self):
        """Test creation of tool results message with text resource (markdown)."""
        markdown_content = EmbeddedResource(
            type="resource",
            resource=TextResourceContents(
                uri="resource://test/content",
                mime_type="text/markdown",
                text="markdown text",
            ),
        )
        tool_result = CallToolResult(content=[markdown_content], is_error=False)
        tool_use_id = "tool_markdown_id"

        # Convert to Anthropic message
        anthropic_msg = AnthropicConverter.create_tool_results_message([(tool_use_id, tool_result)])

        # Text resources should be included in tool result as text blocks
        self.assertEqual(anthropic_msg["role"], "user")
        self.assertEqual(len(content_blocks(anthropic_msg)), 1)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "tool_result")
        self.assertEqual(content_blocks(anthropic_msg)[0]["tool_use_id"], tool_use_id)
        self.assertEqual(len(block_content(content_blocks(anthropic_msg)[0])), 1)
        self.assertEqual(block_content(content_blocks(anthropic_msg)[0])[0]["type"], "text")
        self.assertEqual(
            block_content(content_blocks(anthropic_msg)[0])[0]["text"], "markdown text"
        )


def create_text_resource(
    text: str, filename_or_uri: str, mime_type: str | None = None
) -> TextResourceContents:
    """
    Helper function to create a TextResourceContents with proper URI handling.

    Args:
        text: The text content
        filename_or_uri: A filename or URI
        mime_type: Optional MIME type

    Returns:
        A properly configured TextResourceContents
    """
    uri = filename_or_uri
    if "://" not in filename_or_uri:
        normalized_path = filename_or_uri.replace("\\", "/")
        uri = (
            f"file://{normalized_path}"
            if normalized_path.startswith("/")
            else f"file:///{normalized_path}"
        )

    return TextResourceContents(uri=uri, mime_type=mime_type, text=text)


class TestAnthropicAssistantConverter(unittest.TestCase):
    """Test cases for conversion from assistant role MCP message types to Anthropic API."""

    def test_assistant_multiple_text_blocks(self):
        """Test conversion of assistant messages with multiple text blocks."""
        # Create multiple text content blocks
        text_content1 = TextContent(type="text", text="First part of response")
        text_content2 = TextContent(type="text", text="Second part of response")

        multipart = PromptMessageExtended(role="assistant", content=[text_content1, text_content2])

        # Convert to Anthropic format
        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)

        # Assertions
        self.assertEqual(anthropic_msg["role"], "assistant")
        self.assertEqual(len(content_blocks(anthropic_msg)), 2)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "text")
        self.assertEqual(content_blocks(anthropic_msg)[0]["text"], "First part of response")
        self.assertEqual(content_blocks(anthropic_msg)[1]["type"], "text")
        self.assertEqual(content_blocks(anthropic_msg)[1]["text"], "Second part of response")

    def test_assistant_thinking_blocks_deserialized_from_channel(self):
        """Ensure thinking channel JSON is converted to Anthropic thinking params."""
        thinking_payload = {
            "type": "thinking",
            "thinking": "Reasoning summary.",
            "signature": "sig123",
        }
        redacted_payload = {"type": "redacted_thinking", "data": "opaque"}
        channels = {
            ANTHROPIC_THINKING_BLOCKS: [
                TextContent(type="text", text=json.dumps(thinking_payload)),
                TextContent(type="text", text=json.dumps(redacted_payload)),
            ]
        }
        tool_calls = {
            "toolu_1": CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(name="test_tool", arguments={"x": 1}),
            )
        }
        multipart = PromptMessageExtended(
            role="assistant", content=[], tool_calls=tool_calls, channels=channels
        )

        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)

        self.assertEqual(anthropic_msg["role"], "assistant")
        self.assertEqual(len(content_blocks(anthropic_msg)), 3)
        self.assertEqual(content_blocks(anthropic_msg)[0]["type"], "thinking")
        self.assertEqual(content_blocks(anthropic_msg)[0]["thinking"], "Reasoning summary.")
        self.assertEqual(content_blocks(anthropic_msg)[0]["signature"], "sig123")
        self.assertEqual(content_blocks(anthropic_msg)[1]["type"], "redacted_thinking")
        self.assertEqual(content_blocks(anthropic_msg)[1]["data"], "opaque")
        self.assertEqual(content_blocks(anthropic_msg)[2]["type"], "tool_use")
        self.assertEqual(content_blocks(anthropic_msg)[2]["name"], "test_tool")

    def test_assistant_raw_content_channel_preserves_provider_order(self):
        """Raw assistant channel should replay content blocks exactly as captured."""
        channels = {
            ANTHROPIC_ASSISTANT_RAW_CONTENT: [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "thinking",
                            "thinking": "First thought",
                            "signature": "sig_1",
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "server_tool_use",
                            "id": "srv_1",
                            "name": "web_search",
                            "input": {"query": "top news"},
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "web_search_tool_result",
                            "tool_use_id": "srv_1",
                            "content": [],
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "thinking",
                            "thinking": "Second thought",
                            "signature": "sig_2",
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "text",
                            "text": "Using those headlines now.",
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "tool_use",
                            "id": "toolu_123",
                            "name": "huggingface-co__dynamic_space",
                            "input": {"operation": "discover"},
                        }
                    ),
                ),
            ]
        }
        multipart = PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="fallback text")],
            tool_calls={
                "toolu_123": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="huggingface-co__dynamic_space",
                        arguments={"operation": "discover"},
                    ),
                )
            },
            channels=channels,
        )

        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)
        blocks = content_blocks(anthropic_msg)

        self.assertEqual(
            [block["type"] for block in blocks],
            [
                "thinking",
                "server_tool_use",
                "web_search_tool_result",
                "thinking",
                "text",
                "tool_use",
            ],
        )
        self.assertEqual(blocks[0]["thinking"], "First thought")
        self.assertEqual(blocks[3]["thinking"], "Second thought")
        self.assertEqual(blocks[4]["text"], "Using those headlines now.")
        self.assertEqual(blocks[5]["name"], "huggingface-co__dynamic_space")

    def test_assistant_raw_content_text_block_strips_output_only_fields(self):
        """Replay should drop output-only text fields like parsed_output."""
        channels = {
            ANTHROPIC_ASSISTANT_RAW_CONTENT: [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "text",
                            "text": "Replay this text",
                            "citations": None,
                            "parsed_output": None,
                        }
                    ),
                )
            ]
        }

        multipart = PromptMessageExtended(role="assistant", content=[], channels=channels)
        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)
        blocks = content_blocks(anthropic_msg)

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["type"], "text")
        self.assertEqual(blocks[0]["text"], "Replay this text")
        self.assertNotIn("parsed_output", blocks[0])

    def test_assistant_unsigned_thinking_replays_as_text(self):
        """A thinking block cut off before its signature must not be replayed as thinking."""
        unsigned = json.dumps({"type": "thinking", "thinking": "I am weighing", "signature": ""})
        channels = {
            ANTHROPIC_ASSISTANT_RAW_CONTENT: [TextContent(type="text", text=unsigned)],
            ANTHROPIC_THINKING_BLOCKS: [TextContent(type="text", text=unsigned)],
        }

        multipart = PromptMessageExtended(role="assistant", content=[], channels=channels)
        blocks = content_blocks(AnthropicConverter.convert_to_anthropic(multipart))

        self.assertEqual(blocks, [{"type": "text", "text": "I am weighing"}])

    def test_assistant_tool_use_fallback_keeps_assistant_text(self):
        """Legacy replay path should preserve assistant text when rebuilding tool_use turns."""
        channels = {
            ANTHROPIC_THINKING_BLOCKS: [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "thinking",
                            "thinking": "Reasoning summary.",
                            "signature": "sig_fallback",
                        }
                    ),
                )
            ]
        }
        multipart = PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="I found the headlines.")],
            tool_calls={
                "toolu_legacy": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="huggingface-co__dynamic_space",
                        arguments={"operation": "discover"},
                    ),
                )
            },
            channels=channels,
        )

        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)
        blocks = content_blocks(anthropic_msg)

        self.assertEqual([block["type"] for block in blocks], ["thinking", "text", "tool_use"])
        self.assertEqual(blocks[1]["text"], "I found the headlines.")
        self.assertEqual(blocks[2]["name"], "huggingface-co__dynamic_space")

    def test_assistant_tool_use_legacy_channels_interleave_server_tools(self):
        """Legacy channels should place server-tool blocks between multiple thinking blocks."""
        channels = {
            ANTHROPIC_THINKING_BLOCKS: [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "thinking",
                            "thinking": "Need data first.",
                            "signature": "sig_1",
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "thinking",
                            "thinking": "Now use the result.",
                            "signature": "sig_2",
                        }
                    ),
                ),
            ],
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "server_tool_use",
                            "id": "srv_1",
                            "name": "web_search",
                            "input": {"query": "top news"},
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "web_search_tool_result",
                            "tool_use_id": "srv_1",
                            "content": [],
                        }
                    ),
                ),
            ],
        }

        multipart = PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Done with search")],
            tool_calls={
                "toolu_legacy": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="execute",
                        arguments={"command": "echo hi"},
                    ),
                )
            },
            channels=channels,
        )

        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)
        blocks = content_blocks(anthropic_msg)

        self.assertEqual(
            [block["type"] for block in blocks],
            [
                "thinking",
                "server_tool_use",
                "web_search_tool_result",
                "thinking",
                "text",
                "tool_use",
            ],
        )

    def test_assistant_legacy_channels_without_tool_calls_include_thinking(self):
        """Assistant turns without MCP tool calls should still replay thinking blocks."""
        channels = {
            ANTHROPIC_THINKING_BLOCKS: [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "thinking",
                            "thinking": "I should summarize this.",
                            "signature": "sig_only",
                        }
                    ),
                )
            ]
        }
        multipart = PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Summary ready.")],
            channels=channels,
        )

        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)
        blocks = content_blocks(anthropic_msg)

        self.assertEqual([block["type"] for block in blocks], ["thinking", "text"])
        self.assertEqual(blocks[1]["text"], "Summary ready.")

    def test_assistant_server_tool_blocks_deserialized_from_channel(self):
        """Server-tool channel payloads should round-trip into Anthropic blocks."""
        channels = {
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "server_tool_use",
                            "id": "srv_1",
                            "name": "web_search",
                            "input": {"query": "status"},
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "web_search_tool_result",
                            "tool_use_id": "srv_1",
                            "content": [],
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "code_execution_tool_result",
                            "tool_use_id": "srv_2",
                            "content": {
                                "type": "encrypted_code_execution_result",
                                "content": [],
                                "encrypted_stdout": "enc",
                                "return_code": 0,
                                "stderr": "",
                            },
                        }
                    ),
                ),
            ]
        }
        multipart = PromptMessageExtended(role="assistant", content=[], channels=channels)

        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)
        blocks = content_blocks(anthropic_msg)
        self.assertEqual(anthropic_msg["role"], "assistant")
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks[0]["type"], "server_tool_use")
        self.assertEqual(blocks[0]["name"], "web_search")
        self.assertEqual(blocks[1]["type"], "web_search_tool_result")
        self.assertEqual(blocks[2]["type"], "code_execution_tool_result")

    def test_assistant_server_tool_blocks_skip_invalid_payloads(self):
        """Malformed server-tool payloads should be ignored instead of crashing conversion."""
        channels = {
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "server_tool_use",
                            "id": "srv_valid",
                            "name": "web_fetch",
                            "input": {"url": "https://example.com"},
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "web_fetch_tool_result",
                            "tool_use_id": "srv_valid",
                            "content": {
                                "type": "web_fetch_result",
                                "url": "https://example.com",
                                "content": {
                                    "type": "document",
                                    "source": {
                                        "type": "text",
                                        "media_type": "text/plain",
                                        "data": None,
                                    },
                                },
                            },
                        }
                    ),
                ),
            ]
        }
        multipart = PromptMessageExtended(role="assistant", content=[], channels=channels)

        anthropic_msg = AnthropicConverter.convert_to_anthropic(multipart)
        blocks = content_blocks(anthropic_msg)

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["type"], "server_tool_use")
