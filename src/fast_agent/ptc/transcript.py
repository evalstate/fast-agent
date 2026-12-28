"""Display-only sandbox results. Never add these to the model or the PTC trace ledger."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mcp_types import CallToolResult
from pydantic import BaseModel, Field, ValidationError, field_validator

from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.mcp.tool_result_metadata import tool_result_display_metadata
from fast_agent.ptc.search import ToolSearchSourceResult  # noqa: TC001

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from pydantic import JsonValue

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

_SESSION_KEY = "fast-agent-sandbox-transcript/v1"
_SECTIONS_KEY = "fast-agent-sandbox-sections/v1"
# Keep complete results or skip them. A partial body would make "copy" misleading.
_MAX_CELL_CHARS = 262_144
_MAX_HISTORY_CHARS = 2_097_152


@dataclass(frozen=True, slots=True)
class ToolSearchSummary:
    """Single-line display fields for a typed ``search_tools`` result."""

    query: str
    server: str
    status: str
    top_match: str | None
    already_shown: int
    sources: tuple[ToolSearchSourceResult, ...]


class ChildSnapshot(BaseModel):
    text: str = Field(min_length=1, max_length=_MAX_CELL_CHARS)
    search: ToolSearchSummary | None = None

    @field_validator("search")
    @classmethod
    def _check_labels(cls, search: ToolSearchSummary | None) -> ToolSearchSummary | None:
        if search is None:
            return None
        labels = [search.query, search.server, search.status, search.top_match or ""]
        for source in search.sources:
            labels.extend((source.source, source.top_match))
        if any(re.search(r"[\x00-\x1f\x7f-\x9f]", label) for label in labels):
            raise ValueError("Invalid control in search label")
        return search


class SandboxResult(CallToolResult):
    """The session saver is the only serializer allowed to include this extra state."""

    transcript: dict[str, ChildSnapshot] = Field(default_factory=dict, exclude=True, repr=False)

    # Section lengths, not copies of output. A script may itself print "Result:".
    section_lengths: tuple[int, ...] = Field(default=(), exclude=True, repr=False)

    def output_sections(self) -> list[str] | None:
        if not self.section_lengths or not self.content:
            return None
        block = self.content[0]
        if block.type != "text":
            return None
        text = block.text
        sections = []
        start = 0
        for length in self.section_lengths:
            end = start + length
            if end > len(text) or (end < len(text) and text[end] != "\n"):
                return None  # The envelope may have been truncated after execution.
            sections.append(text[start:end])
            start = end + 1
        return sections if start == len(text) + 1 else None

    def remember(self, outputs: Iterable[tuple[str, str, ToolSearchSummary | None]]) -> None:
        self.transcript = {}
        if _hidden(self):
            return
        ledger = _ledger(self)
        remaining = _MAX_CELL_CHARS
        for cid, text, search in outputs:
            if cid in ledger and len(text) <= remaining and text.strip():
                self.transcript[cid] = ChildSnapshot(
                    text=text, search=search if ledger[cid] == "search_tools" else None
                )
                remaining -= len(text)


def _hidden(result: CallToolResult) -> bool:
    display = tool_result_display_metadata(result)
    return bool(display.get("hide_output") or display.get("suppress_display"))


def _ledger(result: CallToolResult) -> dict[str, str]:
    rows = (result.meta or {}).get(FAST_AGENT_PTC_CALLS)
    if not isinstance(rows, list):
        return {}
    return {
        row["id"]: row["tool"]
        for row in rows
        if isinstance(row, dict)
        and isinstance(row.get("id"), str)
        and isinstance(row.get("tool"), str)
        and row.get("status") not in ("raised", "cancelled")
    }


def session_transcript_metadata(
    messages: Sequence[PromptMessageExtended],
) -> dict[str, JsonValue] | None:
    """Index by message as well as parent: providers can reuse call IDs in later turns."""
    saved: dict[str, JsonValue] = {}
    layouts: dict[str, JsonValue] = {}
    remaining = _MAX_HISTORY_CHARS
    for index in reversed(range(len(messages))):
        for parent, result in (messages[index].tool_results or {}).items():
            if not isinstance(result, SandboxResult) or _hidden(result):
                continue
            if result.section_lengths:
                layouts[f"{index}:{parent}"] = list(result.section_lengths)
            if not result.transcript:
                continue
            children: dict[str, JsonValue] = {}
            for cid in _ledger(result):
                item = result.transcript.get(cid)
                if item and len(item.text) <= remaining:
                    children[cid] = item.model_dump(mode="json")
                    remaining -= len(item.text)
            if children:
                saved[f"{index}:{parent}"] = children
    metadata: dict[str, JsonValue] = {}
    if saved:
        metadata[_SESSION_KEY] = saved
    if layouts:
        metadata[_SECTIONS_KEY] = layouts
    return metadata or None


def restore_session_transcript(messages: list[PromptMessageExtended], metadata: object) -> None:
    """Missing, foreign or damaged display data must not prevent loading history."""
    if not isinstance(metadata, dict):
        return
    saved = metadata.get(_SESSION_KEY)
    layouts = metadata.get(_SECTIONS_KEY)
    if not isinstance(saved, dict):
        saved = {}
    if not isinstance(layouts, dict):
        layouts = {}
    if not saved and not layouts:
        return
    remaining = _MAX_HISTORY_CHARS
    for index in reversed(range(len(messages))):
        results = messages[index].tool_results
        if not results:
            continue
        for parent, result in results.items():
            key = f"{index}:{parent}"
            lengths = layouts.get(key)
            if not (
                isinstance(lengths, list)
                and len(lengths) <= 8
                and all(type(n) is int and n > 0 for n in lengths)
            ):
                lengths = []
            children = saved.get(key)
            if not isinstance(children, dict):
                if not lengths:
                    continue
                children = {}
            if _hidden(result):
                continue
            transcript: dict[str, ChildSnapshot] = {}
            budget = min(_MAX_CELL_CHARS, remaining)
            for cid, tool in _ledger(result).items():
                if cid not in children:
                    continue
                try:
                    snapshot = ChildSnapshot.model_validate(children[cid])
                except ValidationError:
                    continue
                if len(snapshot.text) > budget or (snapshot.search and tool != "search_tools"):
                    continue
                transcript[cid] = snapshot
                budget -= len(snapshot.text)
                remaining -= len(snapshot.text)
            if transcript or lengths:
                restored = SandboxResult.model_validate(
                    result, from_attributes=True, by_alias=False, by_name=True
                )
                restored.section_lengths = tuple(lengths)
                restored.transcript = transcript
                results[parent] = restored
