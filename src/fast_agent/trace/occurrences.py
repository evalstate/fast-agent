"""Short-lived links from introduced media to prepared model inputs.

Block identity (or a known copy), not content equality, supplies an occurrence.
Use a digest only to reject a changed or reordered projection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from weakref import ReferenceType, ref

from mcp_types import (
    EmbeddedResource,
    ImageContent,
    ResourceLink,
)

from fast_agent.trace.staging import StagedMedia

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mcp_types import CallToolResult, ContentBlock

    from fast_agent.llm.usage_tracking import RequestUsage
    from fast_agent.trace.staging import Link
    from fast_agent.types import PromptMessageExtended

type Owner = "CallToolResult | PromptMessageExtended"


def _images(history: Sequence[PromptMessageExtended]) -> Iterator[tuple[Owner, int, ContentBlock]]:
    for message in history:
        # Chat, Messages and Responses all emit tool results before the
        # trailing user content, even when the decorator merges the turn.
        for owner in (*(message.tool_results or {}).values(), message):
            for index, block in enumerate(owner.content):
                if isinstance(block, ImageContent):
                    yield owner, index, block
                elif isinstance(block, (EmbeddedResource, ResourceLink)):
                    mime = (
                        block.resource.mime_type
                        if isinstance(block, EmbeddedResource)
                        else block.mime_type
                    )
                    if mime and mime.lower().startswith("image/"):
                        yield owner, index, block


class MediaBindings:
    """Weak identity sidecar, private to one capture; no bytes or provider metadata."""

    def __init__(self) -> None:
        self._positions: dict[
            int, tuple[ReferenceType[Any], dict[int, tuple[ReferenceType[Any], Link]]]
        ] = {}
        self.staging = StagedMedia()

    def bind(self, owner: Owner, indexed_media: list[tuple[int, dict[str, Any]]]) -> None:
        """Remember only the source positions accepted by the native projection."""
        if not indexed_media:
            return
        key = id(owner)
        positions: dict[int, tuple[ReferenceType[Any], Link]] = {}
        for index, part in indexed_media:
            block = owner.content[index]
            details = part["extensions"]["ai.fast-agent"]
            if facts := self.staging.native(block):
                details.update(facts)
                if filename := details.pop("filename", None):
                    part["source"]["filename"] = filename
                facts.pop("occurrence_id", None)
            link = (details["occurrence_id"], part["source"]["digest"].removeprefix("urn:sha256:"))
            self.staging.remember(block, link)
            positions[index] = ref(block), link
        self._positions[key] = ref(owner, lambda _: self._positions.pop(key, None)), positions

    def copied(
        self,
        source: PromptMessageExtended,
        target: PromptMessageExtended,
    ) -> None:
        """Propagate only across an exact, freshly made deep copy, before filtering."""
        self._copy_owner(source, target)
        for key, result in (source.tool_results or {}).items():
            self._copy_owner(result, (target.tool_results or {})[key])

    def _copy_owner(self, source: Owner, target: Owner) -> None:
        positions: dict[int, tuple[ReferenceType[Any], Link]] = {}
        for index, (block, copied) in enumerate(zip(source.content, target.content, strict=True)):
            if link := self._position(source, index, block):
                self.staging.remember(copied, link)
                positions[index] = ref(copied), link
        if positions:
            key = id(target)
            self._positions[key] = ref(target, lambda _: self._positions.pop(key, None)), positions

    def _position(self, owner: Owner, index: int, block: object) -> Link | None:
        entry = self._positions.get(id(owner))
        position = entry[1].get(index) if entry and entry[0]() is owner else None
        if position and position[0]() is block:
            return position[1]
        return self.staging.link(block)

    def occurrence(self, block: object) -> str | None:
        link = self.staging.link(block)
        return link[0] if link else None

    def inputs(self, history: Sequence[PromptMessageExtended]) -> tuple[Link | None, ...]:
        return tuple(
            self._position(owner, index, block) for owner, index, block in _images(history)
        )


def link_preparation(request: RequestUsage, fields: dict[str, Any]) -> None:
    """Enrich prepared image decisions only for a verified positional match."""
    if request.withhold_media:
        # A changed image cannot be matched to an excluded original by hash.
        # Keep counts and timing but withhold the request's media descriptors.
        fields.pop("uncorrelated", None)
        fields.update(
            decisions=[],
            coverage="partial",
            occurrence_coverage="partial",
            reason="excluded_tool_error",
        )
        return
    if request.converter_image_losses:
        fields["occurrence_coverage"] = "partial"
        return
    links = request.image_links
    decisions = fields.get("decisions")
    if not isinstance(decisions, list) or not decisions:
        return
    if len(links) != len(decisions) or any(
        decision.get("slot") != index or (link and link[1] != decision.get("sha256"))
        for index, (link, decision) in enumerate(zip(links, decisions, strict=True))
    ):
        fields["occurrence_coverage"] = "unknown"
        return
    # Slots alone cannot verify a URL (or any other digestless projection).
    ids = [link[0] if link and link[1] is not None else None for link in links]
    fields["decisions"] = [
        {**decision, "occurrence_id": occurrence} if occurrence else decision
        for occurrence, decision in zip(ids, decisions, strict=True)
    ]
    fields["occurrence_coverage"] = "complete" if all(ids) else "partial"
