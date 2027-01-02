"""LLM-facing tool result conversion and compatibility exports for MCP helpers."""

import json
from typing import TYPE_CHECKING, Protocol, cast

from mcp_types import ContentBlock

from fast_agent import _lazy_export

from . import _CONVERSION_EXPORTS
from .content_blocks import (
    get_image_data,
    get_resource_text,
    get_resource_uri,
    get_text,
    is_image_content,
    is_resource_content,
    is_resource_link,
    is_text_content,
    iter_text,
    split_thinking_content,
    text_content,
)
from .resource_links import audio_link, image_link, resource_link, video_link

if TYPE_CHECKING:
    from .message_conversion import ensure_multipart_messages, normalize_to_extended_list


def __getattr__(name: str):
    return _lazy_export(__name__, _CONVERSION_EXPORTS, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ToolResultWarningLogger",
    "audio_link",
    "canonicalize_tool_result_content_for_llm",
    "ensure_multipart_messages",
    "get_image_data",
    "get_resource_text",
    "get_resource_uri",
    "get_text",
    "image_link",
    "is_image_content",
    "is_resource_content",
    "is_resource_link",
    "is_text_content",
    "normalize_to_extended_list",
    "resource_link",
    "split_thinking_content",
    "text_content",
    "tool_result_text_for_llm",
    "video_link",
]


class ToolResultWarningLogger(Protocol):
    """Minimal logger interface used for best-effort tool result warnings."""

    def warning(
        self, message: str, *, text_block_count: int, source: str | None = None
    ) -> None: ...


def canonicalize_tool_result_content_for_llm(
    result: object,
    logger: ToolResultWarningLogger | None = None,
    source: str | None = None,
) -> list[ContentBlock]:
    """Return the canonical LLM-facing content view for a tool result.

    MCP intends `content` text and `structuredContent` to agree semantically,
    but that invariant is not enforced in practice. fast-agent therefore
    prefers `structuredContent` for LLM-facing text when it is present so the
    model sees the same canonical payload that the UI preview favors.
    """

    raw_content = getattr(result, "content", None)
    content = cast("list[ContentBlock]", list(raw_content)) if isinstance(raw_content, list) else []

    structured_content = getattr(result, "structured_content", None)
    if structured_content is None:
        return content

    non_text_blocks = [item for item in content if not is_text_content(item)]
    text_block_count = len(content) - len(non_text_blocks)
    if logger is not None and text_block_count > 1:
        logger.warning(
            "Tool result includes multiple text blocks alongside structuredContent; "
            "ignoring those text blocks for LLM serialization and using "
            "structuredContent as the canonical text payload.",
            text_block_count=text_block_count,
            source=source,
        )

    structured_text = json.dumps(
        structured_content,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return [text_content(structured_text), *non_text_blocks]


def tool_result_text_for_llm(
    result: object,
    logger: ToolResultWarningLogger | None = None,
    source: str | None = None,
) -> str:
    """Return the textual LLM-facing view of a tool result."""

    canonical_content = canonicalize_tool_result_content_for_llm(
        result,
        logger=logger,
        source=source,
    )
    return "\n".join(text for text in iter_text(canonical_content) if text)
