"""Live Herdr references. Listing is passive; only an accepted address enters the draft."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.integrations.hc_children import hc_terminal_id

if TYPE_CHECKING:
    from fast_agent.integrations.herdr_terminals import HerdrTerminal

_QUERY = r"[\w./-]*"
_REFERENCE = re.compile(rf"(?<!\S)\^(?:h|herdr):({_QUERY})\Z", re.IGNORECASE)


def herdr_reference_end(buffer: str, cursor: int) -> int:
    """Include the rest of a query when accepting in the middle of a token."""
    suffix = re.match(_QUERY, buffer[cursor:])
    return cursor + suffix.end() if suffix else cursor


@dataclass(frozen=True, slots=True)
class HerdrReference:
    start: int
    query: str


def herdr_reference(before: str) -> HerdrReference | None:
    if "^" not in before or before.lstrip().startswith(("/", "!")):
        return None
    if (match := _REFERENCE.search(before)) and hc_terminal_id():
        return HerdrReference(match.start(), match[1])
    return None


def _match(row: HerdrTerminal, needle: str) -> int | None:
    if not needle:
        return 0
    fields = tuple(
        value.casefold()
        for value in (row.address, row.name, row.where, row.title, row.agent, row.cwd)
        if value
    )
    if needle in (row.address.casefold(), row.name.casefold()):
        return 0
    if any(field.startswith(needle) for field in fields):
        return 1
    if any(needle in field for field in fields):
        return 2
    if len(needle) >= 3:
        for field in fields:
            chars = iter(field)
            if all(char in chars for char in needle):
                return 3
    return None


class HerdrCompletionIndex:
    """Share one short-lived snapshot across keystrokes, including cancelled warmups."""

    def __init__(self) -> None:
        self.rows: tuple[HerdrTerminal, ...] | None = None
        self._expires = 0.0
        self._pending: asyncio.Task[None] | None = None

    def needs_refresh(self) -> bool:
        return time.monotonic() >= self._expires

    async def _refresh(self) -> None:
        from fast_agent.integrations.herdr_terminals import list_herdr_terminals

        self.rows = await list_herdr_terminals()
        self._expires = time.monotonic() + 3

    async def load(self) -> None:
        if self.needs_refresh():
            if self._pending is None or self._pending.done():
                self._pending = asyncio.create_task(self._refresh())
            await asyncio.shield(self._pending)

    def cancel(self) -> None:
        if self._pending is not None:
            self._pending.cancel()

    def search(self, query: str) -> list[HerdrTerminal]:
        needle = query.casefold()
        caller = hc_terminal_id()
        ranked = [
            (rank, row) for row in self.rows or () if (rank := _match(row, needle)) is not None
        ]
        # Only show loose abbreviations if no direct match is available.
        if any(rank < 3 for rank, _ in ranked):
            ranked = [(rank, row) for rank, row in ranked if rank < 3]

        def order(item: tuple[int, HerdrTerminal]) -> tuple[int, bool, bool, bool, int, str]:
            rank, row = item
            return (
                rank,
                row.service,
                row.parent != caller,
                not row.status,
                -row.updated_ms,
                row.address,
            )

        return [row for _, row in sorted(ranked, key=order)]
