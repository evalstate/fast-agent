"""Capture-local, descriptor-only sidecar for prepared media."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4
from weakref import ReferenceType, ref

if TYPE_CHECKING:
    from mcp_types import ContentBlock


type Link = tuple[str, str | None]


@dataclass(slots=True)
class _Block:
    identity: ReferenceType[ContentBlock]
    staged: dict[str, object] | None = None
    native: dict[str, object] | None = None
    bound: Link | None = None
    ambiguous: bool = False

    def remember(self, link: Link) -> None:
        # Multiple introductions can be resolved by owner + position only.
        if self.bound is not None and self.bound != link:
            self.ambiguous = True
        self.bound = link


class StagedMedia:
    """An identity join from a producing boundary to the trace projection.

    Never retain a block or infer an association from equal content.
    """

    def __init__(self) -> None:
        self._entries: dict[int, _Block] = {}
        self._clipboard_ids: set[str] = set()
        self._next_ordinal: dict[str, int] = {}

    def _find(self, block: object) -> _Block | None:
        entry = self._entries.get(id(block))
        return entry if entry is not None and entry.identity() is block else None

    def _entry(self, block: ContentBlock) -> _Block:
        if (entry := self._find(block)) is None:
            key = id(block)

            def discard(dead: ReferenceType[ContentBlock]) -> None:
                if (entry := self._entries.get(key)) is not None and entry.identity is dead:
                    del self._entries[key]

            self._entries[key] = entry = _Block(ref(block, discard))
        return entry

    def remember(self, block: ContentBlock, link: Link) -> None:
        self._entry(block).remember(link)

    def link(self, block: object) -> Link | None:
        entry = self._find(block)
        return entry.bound if entry is not None and not entry.ambiguous else None

    def record(self, block: ContentBlock, action_id: str, observation: dict[str, object]) -> None:
        ordinal = self._next_ordinal.get(action_id, 0)
        occurrence = uuid4().hex
        fields = {
            **observation,
            "origin": "attach_media",
            "occurrence_id": occurrence,
            "action_id": action_id,
            "ordinal": ordinal,
        }

        entry = self._entry(block)
        entry.staged = fields
        digest = observation.get("sha256")
        entry.remember((occurrence, digest if isinstance(digest, str) else None))
        self._next_ordinal[action_id] = ordinal + 1

    def lookup(self, block: ContentBlock) -> dict[str, object] | None:
        return entry.staged if (entry := self._find(block)) else None

    def register_native(self, block: ContentBlock, facts: dict[str, object]) -> dict[str, object]:
        """Bind trace-safe facts only; neither the facts nor their ID travel on the block."""
        fields = {**facts, "occurrence_id": uuid4().hex}
        self._entry(block).native = fields
        return fields

    def native(self, block: ContentBlock) -> dict[str, object] | None:
        return entry.native if (entry := self._find(block)) else None

    def record_clipboard_png(self, capture_id: str) -> None:
        self._clipboard_ids.add(capture_id)

    def is_clipboard_png(self, capture_id: str) -> bool:
        return capture_id in self._clipboard_ids
