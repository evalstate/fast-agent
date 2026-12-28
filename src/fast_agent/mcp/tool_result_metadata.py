"""Typed metadata helpers for tool execution results."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypedDict, TypeGuard, cast, get_args
from weakref import WeakKeyDictionary

from mcp_types import CallToolResult, ContentBlock
from pydantic_core import to_jsonable_python

if TYPE_CHECKING:
    from fast_agent.mcp.url_elicitation_required import (
        URLElicitationRequiredDisplayPayload,
    )

_FATAL_TOOL_ERROR_META_KEY = "fast_agent/fatal_tool_error"
_URL_ELICITATION_META_KEY = "fast_agent/url_elicitation_required"
_MEDIA_PREVIEW_META_KEY = "fast_agent/media_preview_content"
_DISPLAY_META_KEY = "fast_agent/display"


class ProcessPreviewResult(CallToolResult):
    """In-process result of a budgeted preview, including its status and recovery notice.

    Not a wire metadata flag: ordinary MCP results cannot opt out of generic budgeting.
    """


class ToolResultDisplayMetadata(TypedDict, total=False):
    suppress_display: bool
    hide_output: bool
    exit_code: int
    output_line_count: int
    read_text_file_path: str
    read_text_file_line: int
    read_text_file_limit: int
    transport_channel: str


_OBJECT_URL_ELICITATION_METADATA: WeakKeyDictionary[
    object, "URLElicitationRequiredDisplayPayload"
] = WeakKeyDictionary()
_STRONG_URL_ELICITATION_METADATA: dict[
    int, tuple[object, "URLElicitationRequiredDisplayPayload"]
] = {}


def _metadata(result: CallToolResult) -> dict[str, Any]:
    metadata = result.meta
    if metadata is None:
        metadata = {}
        result.meta = metadata
    return metadata


def set_fatal_tool_error(result: CallToolResult, message: str) -> CallToolResult:
    _metadata(result)[_FATAL_TOOL_ERROR_META_KEY] = message
    return result


def fatal_tool_error(result: CallToolResult) -> str | None:
    metadata = result.meta or {}
    value = metadata.get(_FATAL_TOOL_ERROR_META_KEY)
    return value if isinstance(value, str) else None


def set_url_elicitation_required_payload(
    target: object,
    payload: "URLElicitationRequiredDisplayPayload",
) -> None:
    if isinstance(target, CallToolResult):
        _metadata(target)[_URL_ELICITATION_META_KEY] = [payload]
        return
    try:
        _OBJECT_URL_ELICITATION_METADATA[target] = payload
    except TypeError:
        _STRONG_URL_ELICITATION_METADATA[id(target)] = (target, payload)


def add_url_elicitation_required_payloads(
    result: CallToolResult,
    payloads: Sequence["URLElicitationRequiredDisplayPayload"],
) -> None:
    """Attach payloads, e.g. from nested calls, alongside any already on the result."""
    if payloads:
        existing = url_elicitation_required_payloads(result)
        _metadata(result)[_URL_ELICITATION_META_KEY] = [*existing, *payloads]


def url_elicitation_required_payloads(
    result: CallToolResult,
) -> list["URLElicitationRequiredDisplayPayload"]:
    value = (result.meta or {}).get(_URL_ELICITATION_META_KEY)
    if not isinstance(value, list):
        return []
    return [
        payload
        for payload in cast("list[object]", value)
        if _is_url_elicitation_required_payload(payload)
    ]


def url_elicitation_required_payload(
    target: object,
) -> "URLElicitationRequiredDisplayPayload | None":
    if isinstance(target, CallToolResult):
        payloads = url_elicitation_required_payloads(target)
        return payloads[0] if payloads else None

    try:
        payload = _OBJECT_URL_ELICITATION_METADATA.get(target)
    except TypeError:
        item = _STRONG_URL_ELICITATION_METADATA.get(id(target))
        if item is None:
            return None
        stored_target, payload = item
        if stored_target is not target:
            return None
    return payload if _is_url_elicitation_required_payload(payload) else None


def _is_url_elicitation_required_payload(
    payload: object,
) -> TypeGuard["URLElicitationRequiredDisplayPayload"]:
    from fast_agent.mcp.url_elicitation_required import (
        URLElicitationRequiredDisplayPayload,
    )

    return isinstance(payload, URLElicitationRequiredDisplayPayload)


def set_tool_result_media_preview(
    result: CallToolResult,
    content: Sequence["ContentBlock"],
) -> None:
    """Attach media preview blocks without changing provider-facing result content."""
    _metadata(result)[_MEDIA_PREVIEW_META_KEY] = list(content)


def tool_result_media_preview_exclusion() -> dict[str, set[str]]:
    """Pydantic serialization exclusion for display-only media preview payloads."""
    return {"meta": {_MEDIA_PREVIEW_META_KEY}}


def get_tool_result_media_preview(
    result: CallToolResult,
) -> Sequence["ContentBlock"] | None:
    """Return display-only media preview blocks attached to a tool result."""
    value = (result.meta or {}).get(_MEDIA_PREVIEW_META_KEY)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return None
    return cast("Sequence[ContentBlock]", value)


def tool_result_metadata_for_comparison(result: CallToolResult) -> dict[str, Any] | None:
    """Match typed display items to saved history without serializing unrelated metadata."""
    if not result.meta:
        return result.meta

    from fast_agent.mcp.url_elicitation_required import URLElicitationRequiredDisplayPayload

    meta = result.meta.copy()
    for key, types in (
        (_MEDIA_PREVIEW_META_KEY, get_args(ContentBlock)),
        (_URL_ELICITATION_META_KEY, (URLElicitationRequiredDisplayPayload,)),
    ):
        items = meta.get(key)
        if isinstance(items, list):
            meta[key] = [
                to_jsonable_python(item, by_alias=True, exclude_none=True)
                if type(item) in types
                else item
                for item in items
            ]
    return meta


def update_tool_result_display_metadata(
    result: CallToolResult,
    values: ToolResultDisplayMetadata,
) -> None:
    metadata = _metadata(result)
    display = metadata.setdefault(_DISPLAY_META_KEY, {})
    if not isinstance(display, dict):
        display = {}
        metadata[_DISPLAY_META_KEY] = display
    display.update(values)


def tool_result_display_metadata(result: CallToolResult) -> ToolResultDisplayMetadata:
    value = (result.meta or {}).get(_DISPLAY_META_KEY)
    if not isinstance(value, dict):
        return {}
    return cast("ToolResultDisplayMetadata", value)
