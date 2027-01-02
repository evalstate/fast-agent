"""Bounded, per-agent observations of stored and native declarations. Never an execution registry."""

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
    native: bool = False  # For native observations the history key is the function name.
    reason: str | None = None
    previous_revision: str | None = None
    previous_author: str | None = None
    calls: int = 0
    reuse_cells: int = 0
    calls_incomplete: bool = False

    @property
    def usage(self) -> str:
        """Entry counts are per committed revision, not dispatch or reload counts."""
        if self.calls_incomplete and not self.calls:
            return "calls —"
        bound = "≥" if self.calls_incomplete else ""
        plural = "" if self.reuse_cells == 1 else "s"
        return f"calls {bound}{self.calls} · {bound}{self.reuse_cells} later cell{plural}"

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.revision[:10]}"

    @property
    def provenance(self) -> str:
        parts = ["native" if self.native else f"key {self.key!r}"]
        if self.author:
            parts.append(self.author)
        if self.previous_revision:
            author = f"{self.previous_author} " if self.previous_author else ""
            parts.append(f"edited from {author}@{self.previous_revision[:10]}")
        return " · ".join(parts)

    @property
    def status(self) -> str:
        if self.native:
            return self.reason or "callable"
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
    native: bool
    entries: int | None = None
    cell_ok: bool | None = None


def _revision(key: str, source: str) -> str:
    # Include the key so two identical declarations in different slots can be addressed.
    return hashlib.sha256(key.encode() + b"\0" + source.encode()).hexdigest()


class _Observations:
    """Keep separate retention budgets for stored keys and native names."""

    def __init__(self) -> None:
        self.current: dict[str, HelperRevision] = {}
        self.previous: deque[HelperRevision] = deque(maxlen=_MAX_PREVIOUS)
        self.events: deque[HelperEvent] = deque(maxlen=_MAX_EVENTS)
        self.truncated = False

    def record(
        self,
        cell: HelperCell,
        action: str,
        summary: HelperSummary,
        *,
        entries: int | None = None,
        cell_ok: bool | None = None,
    ) -> None:
        self.truncated |= len(self.events) == _MAX_EVENTS
        self.events.append(
            HelperEvent(
                cell.number,
                action,
                cell.model,
                summary.key,
                summary.ref,
                summary.revision,
                summary.native,
                entries,
                cell_ok,
            )
        )

    def archive(self, item: HelperRevision) -> None:
        self.truncated |= len(self.previous) == _MAX_PREVIOUS
        self.previous.append(item)

    def forget(self, cell: HelperCell, key: str) -> None:
        # Keep activity metadata, but no source or diff lineage, even after an overwrite.
        if self.previous:
            self.previous = deque(
                (item for item in self.previous if item.summary.key != key), maxlen=_MAX_PREVIOUS
            )
        if old := self.current.pop(key, None):
            self.record(cell, "forgotten", old.summary)

    def save(self, summary: HelperSummary, source: str) -> None:
        if len(self.current) == _MAX_CURRENT and summary.key not in self.current:
            del self.current[next(iter(self.current))]
            self.truncated = True
        self.current[summary.key] = HelperRevision(summary, source)


class HelperHistory:
    """Inspection and aggregate counts only. Never authorizes a callable definition."""

    def __init__(self) -> None:
        self._stored = _Observations()
        self._native = _Observations()

    @property
    def truncated(self) -> bool:
        return self._stored.truncated or self._native.truncated

    @property
    def events(self) -> tuple[HelperEvent, ...]:
        events = (*self._stored.events, *self._native.events)
        return tuple(sorted(events, key=lambda event: event.cell))

    def summaries(self) -> tuple[HelperSummary, ...]:
        return tuple(item.summary for item in self.current())

    def current(self) -> tuple[HelperRevision, ...]:
        return (*self._stored.current.values(), *self._native.current.values())

    def previous(self, key: str, *, native: bool = False) -> HelperRevision | None:
        history = self._native if native else self._stored
        return next((item for item in reversed(history.previous) if item.summary.key == key), None)

    def resolve(self, ref: str) -> HelperRevision:
        """A bare name selects current source. Only explicit pins select old source."""
        name, sep, prefix = ref.partition("@")
        candidates = self.current()
        if sep:
            if not prefix:
                raise ValueError("Specify a revision after @.")
            # A reintroduced revision should resolve to its current metadata.
            candidates = (*self._stored.previous, *self._native.previous, *candidates)
        found = {
            (item.summary.native, item.summary.revision): item
            for item in candidates
            if (not name or item.summary.name == name) and item.summary.revision.startswith(prefix)
        }
        if not found:
            raise ValueError(
                "No matching helper. Use /helpers or /helpers log for saved revisions."
            )
        if len(found) != 1:
            # Offer longer pins if two short display IDs themselves collide.
            short = {item.summary.ref for item in found.values()}
            width = 10 if len(short) == len(found) else None
            refs = ", ".join(
                f"{item.summary.name}@{item.summary.revision[:width]} "
                f"({'native' if item.summary.native else 'stored'})"
                for item in found.values()
            )
            raise ValueError(f"Ambiguous helper. Choose a unique revision: {refs}")
        return next(iter(found.values()))

    def native_saved(
        self, cell: HelperCell, *, name: str, source: str, signature: str, revision: str
    ) -> None:
        """Observe a committed revision, with the registry's redacted signature."""
        old = self._native.current.get(name)
        if old and old.summary.revision == revision:
            return
        summary = HelperSummary(
            name,
            name,
            signature,
            revision,
            cell.model,
            cell.number,
            native=True,
            previous_revision=old.summary.revision if old else None,
            previous_author=old.summary.author if old else None,
        )
        if old:
            archived = replace(old.summary, reason="previous · source only")
            self._native.archive(HelperRevision(archived, old.source))
        self._native.save(summary, source)
        self._native.record(cell, "replaced" if old else "saved", summary)

    def native_entries(
        self, cell: HelperCell, name: str, revision: str, entries: int | None, *, cell_ok: bool
    ) -> None:
        """Count even if the caller failed, but never charge a staged edit to the old revision."""
        item = self._native.current.get(name)
        if entries == 0 or item is None or item.summary.revision != revision:
            return
        prior = item.summary
        summary = replace(
            prior,
            calls=prior.calls + (entries or 0),
            reuse_cells=prior.reuse_cells
            + int(entries is not None and prior.saved_in != cell.number),
            calls_incomplete=prior.calls_incomplete or entries is None,
        )
        self._native.current[name] = HelperRevision(summary, item.source)
        self._native.record(
            cell,
            "entered" if entries is not None else "unmeasured",
            summary,
            entries=entries,
            cell_ok=cell_ok,
        )

    def native_restored(self, cell: HelperCell, items: list[HelperRevision]) -> None:
        """Resume totals for current revisions; old source and activity logs stay local."""
        for item in items:
            self._native.save(item.summary, item.source)
            self._native.record(cell, "restored", item.summary)

    def native_forgotten(self, cell: HelperCell, name: str) -> None:
        self._native.forget(cell, name)

    def stored_forgotten(self, cell: HelperCell, key: str) -> None:
        self._stored.forget(cell, key)

    def native_status(self, reasons: dict[str, str]) -> None:
        """Refresh readiness, without logging a new save or inferring any calls."""
        for name, item in self._native.current.items():
            reason = reasons.get(name)
            if reason is not None and not reason.startswith(("stale", "blocked")):
                reason = f"blocked: {reason}"
            if reason != item.summary.reason:
                summary = replace(item.summary, reason=reason)
                self._native.current[name] = HelperRevision(summary, item.source)

    def clear_native(self) -> None:
        self._native = _Observations()

    def written(self, key: str, declaration: HelperDeclaration | None, cell: HelperCell) -> None:
        old = self._stored.current.pop(key, None)
        if declaration is None:
            if old:
                self._stored.record(cell, "overwritten", old.summary)
            return

        revision = _revision(key, declaration.source)
        summary = HelperSummary(
            key, declaration.name, declaration.signature, revision, cell.model, cell.number
        )
        if old and old.summary.revision == revision:
            if old.summary.saved_in is not None:
                summary = replace(old.summary, saved_in=cell.number)
        elif old:
            self._stored.archive(old)
        self._stored.save(summary, declaration.source)
        self._stored.record(cell, "stored", summary)

    def checked_load(self, key: str, cell: HelperCell) -> None:
        item = self._stored.current.get(key)
        if item is None:  # The observer can evict an entry without affecting execution.
            return
        later = cell.number != item.summary.saved_in
        summary = replace(item.summary, checked=True, reloads=item.summary.reloads + int(later))
        self._stored.current[key] = HelperRevision(summary, item.source)
        self._stored.record(cell, "checked reload" if later else "initial check", summary)

    def checkpoint(self) -> dict[str, dict[str, str | None]]:
        """Display hints only. The source is already in values; history stays in memory."""
        return {
            key: {"revision": item.summary.revision, "author": item.summary.author}
            for key, item in self._stored.current.items()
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
            self._stored.current[key] = HelperRevision(summary, source)
