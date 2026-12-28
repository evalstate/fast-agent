"""Digest-only observations of content removed while preparing a model call."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fast_agent.trace import runtime
from fast_agent.trace.mapping import media_observation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mcp_types import ContentBlock


@dataclass(frozen=True)
class CapabilityRemoval:
    """Zero-based coordinates in the new messages and each original content list."""

    block: ContentBlock
    ordinal: int
    message_index: int
    source: Literal["user", "tool"]
    category: str
    tool_result_index: int | None = None
    tool_error: bool = False
    placeholder: bool = False


def record_capability_removals(removals: Sequence[CapabilityRemoval]) -> None:
    """Record the observed filter decisions without reading private paths or errors."""
    exclude_errors = runtime.exclude_tool_errors()
    counts: Counter[str] = Counter()
    decisions: list[dict[str, object]] = []
    for item in removals:
        if exclude_errors and item.tool_error:
            continue

        counts[item.category] += 1
        decision: dict[str, object] = {
            "ordinal": item.ordinal,
            "message_index": item.message_index,
            "source": item.source,
            "category": item.category,
            "action": "omitted",
            "reason": "unsupported_content",
        }
        if item.tool_result_index is not None:
            decision["tool_result_index"] = item.tool_result_index
        if item.placeholder:
            decision["placeholder"] = 0
        if occurrence_id := runtime.media_occurrence(item.block):
            decision["occurrence_id"] = occurrence_id
        if (media := media_observation(item.block)) is not None:
            decision["before"] = {
                key: media[key]
                for key in ("source_kind", "source", "sha256", "retention")
                if key in media
            }
        decisions.append(decision)

    if decisions:
        runtime.note(
            "model.input_transform",
            stage="capability",
            media_version=1,
            reason="unsupported_content",
            removed_counts=dict(counts),
            decisions=decisions,
        )
