"""
Unit tests for ACP content block conversion to MCP format.
"""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, cast

import pytest
from acp.schema import (
    Annotations,
    AudioContentBlock,
    BlobResourceContents,
    EmbeddedResourceContentBlock,
    ImageContentBlock,
    ResourceContentBlock,
    TextContentBlock,
    TextResourceContents,
)
from mcp_types import AudioContent as MCPAudioContent
from mcp_types import (
    BlobResourceContents as MCPBlobResourceContents,
)
from mcp_types import (
    EmbeddedResource as MCPEmbeddedResource,
)
from mcp_types import (
    ImageContent as MCPImageContent,
)
from mcp_types import ResourceLink as MCPResourceLink
from mcp_types import (
    TextContent as MCPTextContent,
)
from mcp_types import (
    TextResourceContents as MCPTextResourceContents,
)

from fast_agent.acp.content_conversion import (
    _file_uri_to_path,
    convert_acp_content_to_mcp,
    convert_acp_prompt_to_mcp_content_blocks,
    inline_resources_for_slash_command,
)

if TYPE_CHECKING:
    from fast_agent.acp.types import ACPContentBlock


def _acp_prompt(*blocks: ACPContentBlock) -> list[ACPContentBlock]:
    """Build an ACP prompt with the widened content-block type expected by helpers."""
    return list(blocks)


class TestTextContentConversion:
    """Test conversion of TextContentBlock."""

    def test_basic_text_conversion(self):
        """Test basic text content conversion."""
        acp_text = TextContentBlock(
            type="text",
            text="Hello, world!",
        )

        mcp_content = convert_acp_content_to_mcp(acp_text)

        assert isinstance(mcp_content, MCPTextContent)
        assert mcp_content.type == "text"
        assert mcp_content.text == "Hello, world!"
        assert mcp_content.annotations is None


_MEDIA_DATA = base64.b64encode(b"fake-media-data").decode("utf-8")


@pytest.mark.parametrize(
    ("block", "expected_type", "expected_mime_type"),
    [
        (
            ImageContentBlock(type="image", data=_MEDIA_DATA, mime_type="image/png"),
            MCPImageContent,
            "image/png",
        ),
        (
            ImageContentBlock(
                type="image",
                data=_MEDIA_DATA,
                mime_type="image/jpeg",
                uri="file:///path/to/image.jpg",
            ),
            MCPImageContent,
            "image/jpeg",
        ),
        (
            AudioContentBlock(type="audio", data=_MEDIA_DATA, mime_type="audio/wav"),
            MCPAudioContent,
            "audio/wav",
        ),
    ],
    ids=["image", "image_with_uri", "audio"],
)
def test_media_content_conversion(block, expected_type, expected_mime_type):
    """Image and audio blocks convert to their MCP equivalents, preserving data."""
    mcp_content = convert_acp_content_to_mcp(block)

    assert isinstance(mcp_content, expected_type)
    assert mcp_content.type == block.type
    assert mcp_content.data == _MEDIA_DATA
    assert mcp_content.mime_type == expected_mime_type


class TestResourceLinkConversion:
    """Test conversion of ResourceLink."""

    def test_basic_resource_link_conversion(self):
        """Test basic resource link conversion."""
        acp_link = ResourceContentBlock(
            type="resource_link",
            name="Demo resource",
            uri="https://example.com/resource.pdf",
            mime_type="application/pdf",
            size=1234,
            description="A resource",
            title="Demo",
        )

        mcp_content = convert_acp_content_to_mcp(acp_link)

        assert isinstance(mcp_content, MCPResourceLink)
        assert mcp_content.type == "resource_link"
        assert mcp_content.name == "Demo resource"
        assert str(mcp_content.uri) == "https://example.com/resource.pdf"
        assert mcp_content.mime_type == "application/pdf"
        assert mcp_content.size == 1234
        assert mcp_content.description == "A resource"
        assert mcp_content.title == "Demo"


class TestEmbeddedResourceConversion:
    """Test conversion of EmbeddedResourceContentBlock."""

    def test_text_resource_conversion(self):
        """Test conversion of embedded text resource."""
        acp_resource = EmbeddedResourceContentBlock(
            type="resource",
            resource=TextResourceContents(
                uri="file:///path/to/file.py",
                mime_type="text/x-python",
                text="def hello():\n    print('Hello')",
            ),
        )

        mcp_content = convert_acp_content_to_mcp(acp_resource)

        assert isinstance(mcp_content, MCPEmbeddedResource)
        assert mcp_content.type == "resource"
        assert isinstance(mcp_content.resource, MCPTextResourceContents)
        assert str(mcp_content.resource.uri) == "file:///path/to/file.py"
        assert mcp_content.resource.mime_type == "text/x-python"
        assert mcp_content.resource.text == "def hello():\n    print('Hello')"

    def test_blob_resource_conversion(self):
        """Test conversion of embedded blob resource."""
        blob_data = base64.b64encode(b"fake-binary-data").decode("utf-8")

        acp_resource = EmbeddedResourceContentBlock(
            type="resource",
            resource=BlobResourceContents(
                uri="file:///path/to/file.pdf",
                mime_type="application/pdf",
                blob=blob_data,
            ),
        )

        mcp_content = convert_acp_content_to_mcp(acp_resource)

        assert isinstance(mcp_content, MCPEmbeddedResource)
        assert mcp_content.type == "resource"
        assert isinstance(mcp_content.resource, MCPBlobResourceContents)
        assert str(mcp_content.resource.uri) == "file:///path/to/file.pdf"
        assert mcp_content.resource.mime_type == "application/pdf"
        assert mcp_content.resource.blob == blob_data

    def test_text_resource_without_mimetype(self):
        """Test text resource without MIME type."""
        acp_resource = EmbeddedResourceContentBlock(
            type="resource",
            resource=TextResourceContents(
                uri="file:///path/to/file.txt",
                text="Hello, world!",
            ),
        )

        mcp_content = convert_acp_content_to_mcp(acp_resource)

        assert isinstance(mcp_content, MCPEmbeddedResource)
        assert isinstance(mcp_content.resource, MCPTextResourceContents)
        assert str(mcp_content.resource.uri) == "file:///path/to/file.txt"
        assert mcp_content.resource.mime_type is None
        assert mcp_content.resource.text == "Hello, world!"


class TestPromptConversion:
    """Test conversion of complete ACP prompts to MCP content blocks."""

    def test_mixed_content_prompt(self):
        """Test conversion of prompt with mixed content types."""
        image_data = base64.b64encode(b"fake-image").decode("utf-8")

        acp_prompt = _acp_prompt(
            TextContentBlock(type="text", text="Please analyze this code:"),
            EmbeddedResourceContentBlock(
                type="resource",
                resource=TextResourceContents(
                    uri="file:///main.py",
                    mime_type="text/x-python",
                    text="print('hello')",
                ),
            ),
            TextContentBlock(type="text", text="And this screenshot:"),
            ImageContentBlock(
                type="image",
                data=image_data,
                mime_type="image/png",
            ),
        )

        mcp_blocks = convert_acp_prompt_to_mcp_content_blocks(acp_prompt)

        assert len(mcp_blocks) == 4
        assert isinstance(mcp_blocks[0], MCPTextContent)
        assert mcp_blocks[0].text == "Please analyze this code:"
        assert isinstance(mcp_blocks[1], MCPEmbeddedResource)
        assert str(mcp_blocks[1].resource.uri) == "file:///main.py"
        assert isinstance(mcp_blocks[2], MCPTextContent)
        assert mcp_blocks[2].text == "And this screenshot:"
        assert isinstance(mcp_blocks[3], MCPImageContent)
        assert mcp_blocks[3].data == image_data

    def test_audio_and_resource_link_prompt_blocks_are_preserved(self):
        """Test media/link content is not skipped during prompt conversion."""
        audio_data = base64.b64encode(b"fake-audio").decode("utf-8")
        acp_prompt = _acp_prompt(
            TextContentBlock(type="text", text="Review this media:"),
            AudioContentBlock(
                type="audio",
                data=audio_data,
                mime_type="audio/wav",
            ),
            ResourceContentBlock(
                type="resource_link",
                name="Demo resource",
                uri="https://example.com/video.mp4",
                mime_type="video/mp4",
            ),
        )

        mcp_blocks = convert_acp_prompt_to_mcp_content_blocks(acp_prompt)

        assert len(mcp_blocks) == 3
        assert isinstance(mcp_blocks[0], MCPTextContent)
        assert isinstance(mcp_blocks[1], MCPAudioContent)
        assert mcp_blocks[1].data == audio_data
        assert isinstance(mcp_blocks[2], MCPResourceLink)
        assert str(mcp_blocks[2].uri) == "https://example.com/video.mp4"

    def test_empty_prompt(self):
        """Test conversion of empty prompt."""
        acp_prompt: list[ACPContentBlock] = []
        mcp_blocks = convert_acp_prompt_to_mcp_content_blocks(acp_prompt)
        assert mcp_blocks == []

    def test_text_only_prompt(self):
        """Test conversion of text-only prompt."""
        acp_prompt = _acp_prompt(
            TextContentBlock(type="text", text="First message"),
            TextContentBlock(type="text", text="Second message"),
        )

        mcp_blocks = convert_acp_prompt_to_mcp_content_blocks(acp_prompt)

        assert len(mcp_blocks) == 2
        assert all(isinstance(block, MCPTextContent) for block in mcp_blocks)
        assert isinstance(mcp_blocks[0], MCPTextContent)
        assert isinstance(mcp_blocks[1], MCPTextContent)
        assert mcp_blocks[0].text == "First message"
        assert mcp_blocks[1].text == "Second message"

    def test_user_only_audience_blocks_are_excluded_from_prompt(self):
        """Blocks annotated exclusively for the user must not be forwarded to the LLM."""
        user_only = Annotations(audience=["user"])
        assistant_only = Annotations(audience=["assistant"])
        both = Annotations(audience=["user", "assistant"])

        acp_prompt = _acp_prompt(
            TextContentBlock(type="text", text="Visible default"),
            TextContentBlock(type="text", text="Private user banner", annotations=user_only),
            ImageContentBlock(
                type="image",
                data=_MEDIA_DATA,
                mime_type="image/png",
                annotations=user_only,
            ),
            AudioContentBlock(
                type="audio",
                data=_MEDIA_DATA,
                mime_type="audio/wav",
                annotations=user_only,
            ),
            ResourceContentBlock(
                type="resource_link",
                name="Private link",
                uri="file:///private/secret.txt",
                annotations=user_only,
            ),
            EmbeddedResourceContentBlock(
                type="resource",
                resource=TextResourceContents(
                    uri="file:///private/secret.env",
                    text="SECRET=1",
                ),
                annotations=user_only,
            ),
            TextContentBlock(type="text", text="Assistant context", annotations=assistant_only),
            TextContentBlock(type="text", text="Shared context", annotations=both),
        )

        mcp_blocks = convert_acp_prompt_to_mcp_content_blocks(acp_prompt)

        assert [block.text for block in mcp_blocks if isinstance(block, MCPTextContent)] == [
            "Visible default",
            "Assistant context",
            "Shared context",
        ]
        assert len(mcp_blocks) == 3

    def test_slash_command_does_not_inline_user_only_resources(self):
        """User-only embedded resources and slash text must not be inlined for slash commands."""
        user_only = Annotations(audience=["user"])
        prompt_with_user_only_resource = _acp_prompt(
            TextContentBlock(type="text", text="/card load @secret.md"),
            EmbeddedResourceContentBlock(
                type="resource",
                resource=TextResourceContents(
                    uri="file:///private/secret.md",
                    text="secret",
                ),
                annotations=user_only,
            ),
        )
        assert (
            inline_resources_for_slash_command(prompt_with_user_only_resource)
            is prompt_with_user_only_resource
        )

        prompt_with_user_only_slash = _acp_prompt(
            TextContentBlock(type="text", text="/card load @pub.md", annotations=user_only),
            _text_resource("file:///tmp/pub.md"),
        )
        assert (
            inline_resources_for_slash_command(prompt_with_user_only_slash)
            is prompt_with_user_only_slash
        )

        prompt_with_leading_user_banner = _acp_prompt(
            TextContentBlock(type="text", text="UI banner", annotations=user_only),
            TextContentBlock(type="text", text="/card load @pub.md"),
            _text_resource("file:///tmp/pub.md"),
            EmbeddedResourceContentBlock(
                type="resource",
                resource=TextResourceContents(
                    uri="file:///private/secret.md",
                    text="secret",
                ),
                annotations=user_only,
            ),
        )
        inlined = inline_resources_for_slash_command(prompt_with_leading_user_banner)
        assert len(inlined) == 1
        assert isinstance(inlined[0], TextContentBlock)
        assert inlined[0].text == "/card load /tmp/pub.md"


class TestUnsupportedContent:
    """Test handling of unsupported content types."""

    def test_unsupported_content_returns_none(self):
        """Test that unsupported content types return None."""

        # Create a mock unsupported content type
        class UnsupportedContent:
            type = "audio"
            data = "base64-audio-data"

        result = convert_acp_content_to_mcp(cast("ACPContentBlock", UnsupportedContent()))
        assert result is None

    def test_prompt_with_unsupported_content_skips_it(self):
        """Test that unsupported content is skipped in prompt conversion."""

        class UnsupportedContent:
            type = "audio"

        acp_prompt: list[ACPContentBlock] = [
            TextContentBlock(type="text", text="Hello"),
            cast("ACPContentBlock", UnsupportedContent()),
            TextContentBlock(type="text", text="World"),
        ]

        mcp_blocks = convert_acp_prompt_to_mcp_content_blocks(acp_prompt)

        # Should only have the two text blocks
        assert len(mcp_blocks) == 2
        assert all(isinstance(block, MCPTextContent) for block in mcp_blocks)
        assert isinstance(mcp_blocks[0], MCPTextContent)
        assert isinstance(mcp_blocks[1], MCPTextContent)
        assert mcp_blocks[0].text == "Hello"
        assert mcp_blocks[1].text == "World"


def _text_resource(uri: str) -> EmbeddedResourceContentBlock:
    return EmbeddedResourceContentBlock(
        type="resource",
        resource=TextResourceContents(uri=uri, text="content"),
    )


def _blob_resource(uri: str) -> EmbeddedResourceContentBlock:
    return EmbeddedResourceContentBlock(
        type="resource",
        resource=BlobResourceContents(
            uri=uri,
            mime_type="application/pdf",
            blob="ZmFrZS1wZGYtZGF0YQ==",
        ),
    )


@pytest.mark.parametrize(
    ("text", "resources", "expected"),
    [
        ("/card load ", [_text_resource("file:///X:/temp/foo.txt")], "/card load X:/temp/foo.txt"),
        (
            "/card load ",
            [_text_resource("file:///home/user/foo.txt")],
            "/card load /home/user/foo.txt",
        ),
        (
            "/hash ",
            [_text_resource("file:///a.txt"), _text_resource("file:///b.txt")],
            "/hash /a.txt /b.txt",
        ),
        (
            "/card load ",
            [_text_resource("file:///home/user/My%20Folder/foo.txt")],
            "/card load '/home/user/My Folder/foo.txt'",
        ),
        ("/card load ", [_text_resource("file:///foo.txt")], "/card load /foo.txt"),
        ("  /card load ", [_text_resource("file:///foo.txt")], "  /card load /foo.txt"),
        ("/hash ", [_blob_resource("file:///document.pdf")], "/hash /document.pdf"),
        (
            "/card load @tortie.md",
            [_text_resource("file:///home/shaun/source/toad/tortie.md")],
            "/card load /home/shaun/source/toad/tortie.md",
        ),
        (
            "/card load @foo.txt",
            [_text_resource("file:///home/user/My%20Folder/foo.txt")],
            "/card load '/home/user/My Folder/foo.txt'",
        ),
        (
            '/card load @"My Agent.md" --as-tool',
            [_text_resource("file:///home/user/My%20Agent.md")],
            "/card load '/home/user/My Agent.md' --as-tool",
        ),
        (
            r"/card load @My\ Agent.md",
            [_text_resource("file:///home/user/My%20Agent.md")],
            "/card load '/home/user/My Agent.md'",
        ),
        (
            "/card load @myagent.md --as-tool",
            [_text_resource("file:///path/to/myagent.md")],
            "/card load /path/to/myagent.md --as-tool",
        ),
        (
            "/hash @a.txt @b.txt",
            [_text_resource("file:///path/a.txt"), _text_resource("file:///other/b.txt")],
            "/hash /path/a.txt /other/b.txt",
        ),
        (
            "/card load @nonexistent.md",
            [_text_resource("file:///path/to/different.md")],
            "/card load @nonexistent.md /path/to/different.md",
        ),
        ("/card load ", [_text_resource("file:///tmp/foo.md")], "/card load /tmp/foo.md"),
        (
            "/hash @a.txt @a.txt.bak",
            [_text_resource("file:///tmp/a.txt")],
            "/hash /tmp/a.txt @a.txt.bak",
        ),
        (
            "/card load @config.yaml",
            [_text_resource("file:///C:/Users/test/config.yaml")],
            "/card load C:/Users/test/config.yaml",
        ),
    ],
    ids=[
        "single_resource_windows",
        "single_resource_unix_path",
        "multiple_resources",
        "path_with_spaces_is_quoted",
        "preserves_existing_arguments",
        "slash_with_leading_whitespace",
        "blob_resource_inlined",
        "at_reference_replaced_with_path",
        "at_reference_replaced_with_quoted_path",
        "quoted_at_reference_with_spaces_replaced",
        "escaped_space_at_reference_replaced",
        "at_reference_with_flags",
        "multiple_at_references_replaced",
        "at_reference_no_matching_resource_appends_attached_path",
        "at_reference_no_matching_handle_appends_attached_path",
        "at_reference_does_not_rewrite_longer_token_prefix",
        "at_reference_windows_path",
    ],
)
def test_inline_resources_for_slash_command(text, resources, expected):
    """Slash commands get attached resource paths inlined into a single text block."""
    result = inline_resources_for_slash_command(
        _acp_prompt(TextContentBlock(type="text", text=text), *resources)
    )

    assert len(result) == 1
    assert isinstance(result[0], TextContentBlock)
    assert result[0].text == expected


@pytest.mark.parametrize(
    "acp_prompt",
    [
        _acp_prompt(
            TextContentBlock(type="text", text="Please analyze this file"),
            _text_resource("file:///foo.txt"),
        ),
        _acp_prompt(TextContentBlock(type="text", text="/card load foo.txt")),
        _acp_prompt(),
        _acp_prompt(
            _text_resource("file:///foo.txt"),
            TextContentBlock(type="text", text="/card load"),
        ),
    ],
    ids=["without_slash", "text_only", "empty_prompt", "first_block_not_text"],
)
def test_inline_resources_leaves_prompt_unchanged(acp_prompt):
    """Prompts that are not slash commands with resources are returned as-is."""
    assert inline_resources_for_slash_command(acp_prompt) is acp_prompt


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("file:///home/user/foo.txt", "/home/user/foo.txt"),
        ("file:///foo.txt", "/foo.txt"),
        ("file:///C:/Users/test/foo.txt", "C:/Users/test/foo.txt"),
        ("file:///c:/temp/foo.txt", "c:/temp/foo.txt"),
        ("file://localhost/C:/Users/test/foo.txt", "C:/Users/test/foo.txt"),
        ("/home/user/foo.txt", "/home/user/foo.txt"),
        ("C:/Users/test/foo.txt", "C:/Users/test/foo.txt"),
        ("file://foo.txt", "foo.txt"),
        ("http://example.com/foo.txt", "http://example.com/foo.txt"),
        ("https://example.com/foo.txt", "https://example.com/foo.txt"),
    ],
    ids=[
        "unix_path",
        "unix_root_path",
        "windows_path",
        "windows_path_lowercase_drive",
        "localhost_windows_path",
        "unix_path_unchanged",
        "windows_path_unchanged",
        "file_with_two_slashes",
        "http_url_unchanged",
        "https_url_unchanged",
    ],
)
def test_file_uri_to_path(uri, expected):
    assert _file_uri_to_path(uri) == expected
