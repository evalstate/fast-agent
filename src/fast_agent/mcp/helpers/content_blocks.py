"""Read and build MCP content blocks without importing prompt or agent types."""

import re
from collections.abc import Iterable, Iterator
from typing import TypeGuard

from mcp_types import (
    BlobResourceContents,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ReadResourceResult,
    ResourceLink,
    TextContent,
    TextResourceContents,
)


def get_text(content: object) -> str | None:
    """Extract text content from a content object if available."""
    if isinstance(content, (TextContent, TextResourceContents)):
        return content.text

    if isinstance(content, EmbeddedResource) and isinstance(content.resource, TextResourceContents):
        return content.resource.text

    if isinstance(content, ResourceLink):
        name = content.name or "unknown"
        uri_str = str(content.uri)
        mime_type = content.mime_type or "unknown"
        description = content.description or ""

        lines = [
            f"[ResourceLink: {name} ({mime_type})]",
            f"URI: {uri_str}",
        ]
        if description:
            lines.append(description)

        return "\n".join(lines)

    return None


def iter_text(blocks: Iterable[object]) -> Iterator[str]:
    """Yield readable text in block order, including an explicitly empty string."""
    for block in blocks:
        text = get_text(block)
        if text is not None:
            yield text


def get_image_data(content: object) -> str | None:
    """Extract image data from a content object if available."""
    if isinstance(content, ImageContent):
        return content.data

    if isinstance(content, EmbeddedResource) and isinstance(content.resource, BlobResourceContents):
        return content.resource.blob

    return None


def get_resource_uri(content: object) -> str | None:
    """Extract resource URI from an EmbeddedResource if available."""
    if isinstance(content, EmbeddedResource):
        return str(content.resource.uri)
    return None


def is_text_content(content: ContentBlock) -> TypeGuard[TextContent | TextResourceContents]:
    """Check if the content is text content."""
    return isinstance(content, (TextContent, TextResourceContents))


def is_image_content(content: ContentBlock) -> TypeGuard[ImageContent]:
    """Check if the content is image content."""
    return isinstance(content, ImageContent)


def is_resource_content(content: ContentBlock) -> TypeGuard[EmbeddedResource]:
    """Check if the content is an embedded resource."""
    return isinstance(content, EmbeddedResource)


def is_resource_link(content: ContentBlock) -> TypeGuard[ResourceLink]:
    """Check if the content is a resource link."""
    return isinstance(content, ResourceLink)


def get_resource_text(result: ReadResourceResult, index: int = 0) -> str | None:
    """Extract text content from a ReadResourceResult at the specified index."""
    if index >= len(result.contents):
        raise IndexError(
            f"Index {index} out of bounds for contents list of length {len(result.contents)}"
        )
    content = result.contents[index]
    if isinstance(content, TextResourceContents):
        return content.text
    return None


def split_thinking_content(message: str) -> tuple[str | None, str]:
    """Split a message into thinking and content parts."""
    pattern = r"^<think>(.*?)</think>\s*(.*)$"
    match = re.match(pattern, message, re.DOTALL)

    if match:
        thinking_content = match.group(1).strip()
        main_content = match.group(2).strip()
        if main_content.startswith("<think>"):
            nested_thinking, remaining = split_thinking_content(main_content)
            if nested_thinking is not None:
                thinking_content = "\n".join(
                    part for part in [thinking_content, nested_thinking] if part
                )
                main_content = remaining
        return (thinking_content, main_content)
    return (None, message)


def text_content(text: str) -> TextContent:
    """Convenience to create a TextContent block from a string."""
    return TextContent(type="text", text=text)
