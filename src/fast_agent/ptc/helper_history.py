"""Bounded, per-agent observations of stored declarations. Never an execution registry."""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import TYPE_CHECKING

from fast_agent.ptc.stored_exec import MAX_DEFINITION_BYTES, describe_helper

if TYPE_CHECKING:
    from fast_agent.ptc.stored_exec import HelperDeclaration

# Each source is already limited to 8 KiB. Keep no caller code, arguments or results.
_MAX_CURRENT = 64
_MAX_PREVIOUS = 32
_MAX_EVENTS = 256


@dataclass(frozen=True, slots=True)
class HelperCell:
    number: int
    model: str | None = None


@dataclass(frozen=True, slots=True)
class HelperSummary:
    """Safe to project to the inspector: no source, annotations with literals or defaults."""

    key: str
    name: str
    signature: str
    revision: str
    author: str | None
    saved_in: int | None
    checked: bool = False
    reloads: int = 0

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.revision[:10]}"

    @property
    def status(self) -> str:
        if self.saved_in is None:
            return "restored · source only"
        if not self.checked:
            return "stored · not checked"
        return f"checked · {self.reloads} reload{'s' if self.reloads != 1 else ''}"


@dataclass(frozen=True, slots=True)
class HelperRevision:
    summary: HelperSummary
    source: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class HelperEvent:
    cell: int
    action: str
    model: str | None
    key: str
    ref: str
    revision: str


def _revision(key: str, source: str) -> str:
    # Include the key so two identical declarations in different slots can be addressed.
    return hashlib.sha256(key.encode() + b"\0" + source.encode()).hexdigest()


class HelperHistory:
    """An observer of real writes and checked loads, independent of literal provenance."""

    def __init__(self) -> None:
        self._current: dict[str, HelperRevision] = {}
        self._previous: deque[HelperRevision] = deque(maxlen=_MAX_PREVIOUS)
        self.events: deque[HelperEvent] = deque(maxlen=_MAX_EVENTS)
        self.truncated = False

    def summaries(self) -> tuple[HelperSummary, ...]:
        return tuple(item.summary for item in self._current.values())

    def current(self) -> tuple[HelperRevision, ...]:
        return tuple(self._current.values())

    def previous(self, key: str) -> HelperRevision | None:
        return next((item for item in reversed(self._previous) if item.summary.key == key), None)

    def resolve(self, ref: str) -> HelperRevision:
        """A bare name selects current source. Only explicit pins select old source."""
        name, sep, prefix = ref.partition("@")
        candidates = self.current()
        if sep:
            if not prefix:
                raise ValueError("Specify a revision after @.")
            # A reintroduced revision should resolve to its current metadata.
            candidates = tuple(self._previous) + candidates
        found = {
            item.summary.revision: item
            for item in candidates
            if (not name or item.summary.name == name) and item.summary.revision.startswith(prefix)
        }
        if not found:
            raise ValueError(
                "No matching helper. Use /helpers or /helpers log for saved revisions."
            )
        if len(found) != 1:
            refs = ", ".join(item.summary.ref for item in found.values())
            raise ValueError(f"Ambiguous helper. Choose a unique revision: {refs}")
        return next(iter(found.values()))

    def _record(self, cell: HelperCell, action: str, summary: HelperSummary) -> None:
        self.truncated |= len(self.events) == _MAX_EVENTS
        self.events.append(
            HelperEvent(cell.number, action, cell.model, summary.key, summary.ref, summary.revision)
        )

    def written(self, key: str, declaration: HelperDeclaration | None, cell: HelperCell) -> None:
        old = self._current.pop(key, None)
        if declaration is None:
            if old:
                self._record(cell, "overwritten", old.summary)
            return

        revision = _revision(key, declaration.source)
        summary = HelperSummary(
            key, declaration.name, declaration.signature, revision, cell.model, cell.number
        )
        if old and old.summary.revision == revision:
            if old.summary.saved_in is not None:
                summary = replace(old.summary, saved_in=cell.number)
        elif old:
            self.truncated |= len(self._previous) == _MAX_PREVIOUS
            self._previous.append(old)
        if len(self._current) == _MAX_CURRENT:
            del self._current[next(iter(self._current))]
            self.truncated = True
        self._current[key] = HelperRevision(summary, declaration.source)
        self._record(cell, "stored", summary)

    def checked_load(self, key: str, cell: HelperCell) -> None:
        item = self._current.get(key)
        if item is None:  # The observer can evict an entry without affecting execution.
            return
        later = cell.number != item.summary.saved_in
        summary = replace(item.summary, checked=True, reloads=item.summary.reloads + int(later))
        self._current[key] = HelperRevision(summary, item.source)
        self._record(cell, "checked reload" if later else "initial check", summary)

    def checkpoint(self) -> dict[str, dict[str, str | None]]:
        """Display hints only. The source is already in values; history stays in memory."""
        return {
            item.key: {"revision": item.revision, "author": item.author}
            for item in self.summaries()
        }

    def restore(self, hints: object, values: dict[str, object], auto_keys: set[str]) -> None:
        """Never infer helpers by scanning data or reinstate eligibility for execution."""
        if not isinstance(hints, dict):
            return
        for key, hint in islice(hints.items(), _MAX_CURRENT):
            source = values.get(key)
            if key in auto_keys or not isinstance(hint, dict) or not isinstance(source, str):
                continue
            if len(source) > MAX_DEFINITION_BYTES or hint.get("revision") != _revision(key, source):
                continue
            declaration = describe_helper(source)
            if not declaration:
                continue
            author = hint.get("author")
            if not isinstance(author, str) or len(author) > 120 or not author.isprintable():
                author = None
            summary = HelperSummary(
                key, declaration.name, declaration.signature, hint["revision"], author, None
            )
            self._current[key] = HelperRevision(summary, source)
