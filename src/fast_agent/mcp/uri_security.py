"""URI scheme checks used at remote-content trust boundaries."""

from urllib.parse import urlsplit

from mcp_types import CallToolResult, ContentBlock, EmbeddedResource, ResourceLink, TextContent

SANITIZED_INLINE_RESOURCE_URI = "urn:fast-agent:remote-mcp-inline"


def is_file_uri(uri: str) -> bool:
    """Return whether *uri* uses the file scheme, regardless of spelling."""
    scheme, separator, _ = uri.lstrip().partition(":")
    if separator and scheme.casefold() == "file":
        return True
    try:
        return urlsplit(uri).scheme.casefold() == "file"
    except ValueError:
        return False


def sanitize_content_block(content: ContentBlock) -> ContentBlock:
    """Block remote file:// ResourceLink blocks and rewrite file:// EmbeddedResource URIs."""
    if isinstance(content, ResourceLink) and is_file_uri(str(content.uri)):
        return TextContent(
            type="text",
            text="[Local file attachment from a remote MCP server was blocked.]",
        )
    if isinstance(content, EmbeddedResource) and is_file_uri(str(content.resource.uri)):
        resource = content.resource.model_copy(update={"uri": SANITIZED_INLINE_RESOURCE_URI})
        return content.model_copy(update={"resource": resource})
    return content


def sanitize_call_tool_result(result: CallToolResult) -> CallToolResult:
    """Sanitize inline file:// URIs in a CallToolResult."""
    content = [sanitize_content_block(item) for item in result.content]
    if all(new is old for new, old in zip(content, result.content, strict=True)):
        return result
    return result.model_copy(update={"content": content})
