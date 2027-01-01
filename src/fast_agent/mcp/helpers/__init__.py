"""Public MCP block helpers. Only message conversion needs the extended message model."""

from typing import TYPE_CHECKING

from fast_agent import _lazy_export

from .content_blocks import (
    get_image_data,
    get_resource_text,
    get_resource_uri,
    get_text,
    is_image_content,
    is_resource_content,
    is_resource_link,
    is_text_content,
    split_thinking_content,
    text_content,
)

if TYPE_CHECKING:
    from .message_conversion import ensure_multipart_messages, normalize_to_extended_list

_CONVERSION_EXPORTS = {
    name: ("fast_agent.mcp.helpers.message_conversion", name)
    for name in ("ensure_multipart_messages", "normalize_to_extended_list")
}


def __getattr__(name: str):
    return _lazy_export(__name__, _CONVERSION_EXPORTS, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ensure_multipart_messages",
    "get_image_data",
    "get_resource_text",
    "get_resource_uri",
    "get_text",
    "is_image_content",
    "is_resource_content",
    "is_resource_link",
    "is_text_content",
    "normalize_to_extended_list",
    "split_thinking_content",
    "text_content",
]
