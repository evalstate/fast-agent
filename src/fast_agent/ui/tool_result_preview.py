"""Conservative, display-only previews for recognizable JSON tool results."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mcp_types import TextContent
from rich.text import Text

from fast_agent.utils.count_display import format_count

if TYPE_CHECKING:
    from mcp_types import CallToolResult

_COLLECTIONS = {
    "models": "model",
    "datasets": "dataset",
    "spaces": "space",
    "repositories": "repository",
    "items": "item",
    "results": "item",
}
_MAX_JSON_PREVIEW_CHARS = 64_000


def single_line_label(value: str) -> str:
    """Collapse whitespace and strip terminal controls from an inline label."""
    return " ".join("".join(char if char.isprintable() else " " for char in value).split())


@dataclass(frozen=True, slots=True)
class ToolResultPreview:
    status: str
    labels: tuple[str, ...] = ()
    remaining: int = 0
    is_collection: bool = False

    def body(self, width: int, *, prefix: Text | None = None) -> Text | None:
        if not self.labels:
            return None
        lead = prefix if prefix is not None else Text("  ")
        available = width - lead.cell_len
        if available < 1:
            lead = lead.copy()
            lead.truncate(width, overflow="ellipsis")
            return lead

        labels = Text(self.labels[0], "cyan")
        remaining = self.remaining + len(self.labels) - 1
        if len(self.labels) == 2:
            both = Text(" · ", style="dim").join(Text(label, style="cyan") for label in self.labels)
            suffix_width = len(f" · +{self.remaining:,} more") if self.remaining else 0
            if both.cell_len + suffix_width <= available:
                labels, remaining = both, self.remaining

        suffix = f" · +{remaining:,} more" if remaining else ""
        if len(suffix) >= available:
            suffix = ""
        labels.truncate(available - len(suffix), overflow="ellipsis")
        return Text.assemble(lead, labels, (suffix, "dim"), no_wrap=True)


def _label(record: Mapping[object, object], *keys: str) -> str | None:
    for key in keys:
        if isinstance(value := record.get(key), str) and (label := single_line_label(value)):
            return label
    return None


def _list_preview(rows: list[object], noun: str) -> ToolResultPreview:
    labels = tuple(
        label
        for row in rows[:2]
        if isinstance(row, Mapping) and (label := _label(row, "id", "name", "title"))
    )
    plural = "repositories" if noun == "repository" else None
    count = format_count(len(rows), noun, plural)
    return ToolResultPreview(
        f"{count} returned", labels, len(rows) - len(labels), is_collection=True
    )


def _result_data(result: CallToolResult) -> object:
    if result.structured_content is not None:
        return result.structured_content
    if len(result.content) != 1 or not isinstance(block := result.content[0], TextContent):
        return None
    text = block.text
    if len(text) > _MAX_JSON_PREVIEW_CHARS or not text.lstrip().startswith(("{", "[")):
        return None
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def preview_tool_result(result: CallToolResult) -> ToolResultPreview | None:
    """Preview named collections and titled records with a state, not arbitrary JSON."""
    if result.is_error or any(not isinstance(block, TextContent) for block in result.content):
        return None
    data = _result_data(result)
    if isinstance(data, Mapping) and isinstance(nested := data.get("result"), (Mapping, list)):
        data = nested
    if isinstance(data, list):
        return _list_preview(data, "item")
    if not isinstance(data, Mapping):
        return None

    for key, noun in _COLLECTIONS.items():
        if isinstance(rows := data.get(key), list):
            return _list_preview(rows, noun)
    if (title := _label(data, "title", "name")) and (state := _label(data, "state", "status")):
        rendered_state = Text(state)
        rendered_state.truncate(24, overflow="ellipsis")
        return ToolResultPreview(f"state: {rendered_state.plain}", (title,))
    return None
