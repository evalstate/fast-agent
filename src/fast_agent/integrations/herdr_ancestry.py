"""Resolve a terminal's enclosing pane owner from exact live parent links."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from fast_agent.integrations.herdr_terminals import HerdrTerminal


def window_anchor(
    source: str,
    terminals: Sequence[HerdrTerminal],
    owners: Collection[str],
) -> HerdrTerminal | None:
    """Return the first pane owner reached from source via exact parent links.

    All addresses must already share the caller core's coordinates. Returns None
    if source or any required ancestor is missing from the snapshot, if a cycle
    is encountered before reaching an owner, or if no owner is found.
    """
    if not source or not owners:
        return None
    by_address = {terminal.address: terminal for terminal in terminals}
    seen: set[str] = set()
    current = source
    while current and current not in seen:
        seen.add(current)
        record = by_address.get(current)
        if record is None:
            return None
        if current in owners:
            return record
        current = record.parent
    return None
