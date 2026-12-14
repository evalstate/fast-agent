"""Reconcile what the model has been shown with a single executable PTC snapshot."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from mcp_types import TextContent

from fast_agent.mcp.definition_tags import extract_primitive_tag
from fast_agent.ptc.stubs import tool_ptc_options

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from mcp_types import ContentBlock, Tool

    from fast_agent.ptc.catalog import PtcCatalog

DEFINITION_VERSIONS_META: Final = "fast_agent_ptc_versions"
TOOL_CHANGES_META: Final = "fast_agent_tool_changes"


def definition_version(tool: Tool) -> str:
    """Bind local contract changes and optional per-primitive revisions, never list tags.

    Hash even opaque tags: no server-supplied version strings enter model text or history
    metadata. Keep checking the descriptor if a server forgets to advance its tag.
    """
    descriptor = tool.model_dump(mode="json", exclude={"meta", "icons"}, exclude_none=True)
    payload = [descriptor, tool_ptc_options(tool), extract_primitive_tag(tool.meta)]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def visible_signatures(text: str) -> Iterator[tuple[str, str]]:
    """Only complete signature lines, not the compact ``name(...) -> ...`` search fallback."""
    for line in text.splitlines():
        if line.startswith("async def "):
            signature = line.removeprefix("async def ").removesuffix(":")
            name, _, params = signature.partition("(")
            if name.isidentifier() and ") -> " in params and params != "...) -> ...":
                yield name, signature


def result_versions(
    catalog: PtcCatalog, blocks: Sequence[ContentBlock], searched: set[str]
) -> dict[str, str]:
    """Intersect the actual search matches with what survived printing and truncation."""
    return {
        name: definition_version(catalog.tools[function.tool_name])
        for block in blocks
        if isinstance(block, TextContent)
        for name, signature in visible_signatures(block.text)
        if name in searched
        and (function := catalog.functions.get(name))
        and signature == function.signature()
    }


@dataclass(frozen=True)
class DefinitionChanges:
    current: frozenset[str]
    updated: Mapping[str, str]
    removed: tuple[str, ...]

    def notice(self, catalog: PtcCatalog, tool_name: str) -> TextContent | None:
        if not self.updated and not self.removed:
            return None
        lines = [
            "<fastagent:tool-changes>",
            f"Changes in `{tool_name}` override earlier definitions.",
        ]
        if self.updated:
            stubs = "\n\n".join(catalog.functions[name].stub() for name in self.updated)
            lines.extend(["Updated (available now):", f"```python\n{stubs}\n```"])
        if self.removed:
            lines.append("Removed (no longer callable):")
            lines.extend(f"- `{name}`" for name in self.removed)
        lines.append("</fastagent:tool-changes>")
        return TextContent(
            type="text",
            text="\n".join(lines),
            meta={
                TOOL_CHANGES_META: list(self.removed),
                DEFINITION_VERSIONS_META: dict(self.updated),
            },
        )


def reconcile_definitions(
    catalog: PtcCatalog, shown: Mapping[str, str | None]
) -> DefinitionChanges:
    """Absent key = never exposed; None = removal already announced.

    Walk only exposed names. A restored definition must override a removal even if its
    version didn't change. Old transcripts without versions have just a signature.
    """
    current: set[str] = set()
    updated: dict[str, str] = {}
    removed: list[str] = []
    for name, previous in sorted(shown.items()):
        function = catalog.functions.get(name)
        if function is None:
            if previous is not None and name in catalog.retired:
                removed.append(name)
            continue
        version = definition_version(catalog.tools[function.tool_name])
        if previous == version or previous == function.signature():
            current.add(name)
        else:
            updated[name] = version
    return DefinitionChanges(frozenset(current), updated, tuple(removed))
