"""Shared structured hint constructors for ``SheetFrame.hints``.

Every live sheet and completion menu uses these helpers so key notation,
wording, and narrow-width shedding priorities stay uniform across the UI.

Canonical hint order:
``move`` · ``primary (enter)`` · ``space`` · ``contextual actions`` · ``detail`` · ``scroll`` · ``esc``.
Aim for <= 6 hints in the common state. Never include ``ctrl+c`` or tab-switching
hints (tab strips render their own right-aligned ``⇥ tab`` cue).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from fast_agent.ui.sheet_primitives import SheetHint

if TYPE_CHECKING:
    from collections.abc import Sequence

# Priority tiers (higher survives longer; lowest sheds first on narrow widths).
PRIO_ANCHOR = 5  # commit / cancel anchors (enter, esc, ctrl+s)
PRIO_ACTION = 4  # primary row/form interaction (space, fold, tab in forms)
PRIO_NAV = 3  # cursor movement (↑↓)
PRIO_CHROME = 2  # optional chrome toggle (?, default SheetHint priority)
PRIO_LOW = 1  # detail scroll and contextual one-letter actions (shed first)

type EscStep = Literal["clear", "back", "close", "cancel"]


def move_hint(verb: str = "move", *, priority: int = PRIO_NAV) -> SheetHint:
    """Cursor movement hint: ``↑↓ move``."""
    return SheetHint("↑↓", verb, priority)


def enter_hint(verb: str, *, priority: int = PRIO_ANCHOR) -> SheetHint:
    """Primary action hint: ``enter <verb>``."""
    return SheetHint("enter", verb, priority)


def space_hint(verb: str = "toggle", *, priority: int = PRIO_ACTION) -> SheetHint:
    """Row toggle / mark / fold hint: ``space <verb>``."""
    return SheetHint("space", verb, priority)


def fold_hint(verb: str = "fold", *, priority: int = PRIO_ACTION) -> SheetHint:
    """Tree collapse/expand hint for non-tabbed tree sheets: ``←→ <verb>``."""
    return SheetHint("←→", verb, priority)


def tab_fields_hint(verb: str = "next field", *, priority: int = PRIO_ACTION) -> SheetHint:
    """Field-navigation hint for forms (which never have tabs): ``tab <verb>``."""
    return SheetHint("tab", verb, priority)


def action_hint(key: str, verb: str, *, priority: int = PRIO_LOW) -> SheetHint:
    """Contextual action hint (e.g. ``action_hint("r", "refresh")``).

    Defaults to ``PRIO_LOW`` so contextual shortcuts shed first at narrow widths.
    Use lowercase key names (``ctrl+r``, ``alt+a``, ``f1``); keep single-letter
    shortcuts in their real case (``u``, ``U``, ``F``).
    """
    return SheetHint(key, verb, priority)


def detail_hint(verb: str = "detail", *, priority: int = PRIO_CHROME) -> SheetHint:
    """Detail-pane toggle hint: ``? detail``."""
    return SheetHint("?", verb, priority)


def scroll_hint(
    verb: str = "scroll",
    *,
    full_pane: bool = False,
    priority: int = PRIO_LOW,
) -> SheetHint:
    """Detail-pane scroll hint: ``shift+↑↓ scroll`` (or ``↑↓ scroll`` for full-pane)."""
    return SheetHint("↑↓" if full_pane else "shift+↑↓", verb, priority)


def esc_hint(step: EscStep = "close", *, priority: int = PRIO_ANCHOR) -> SheetHint:
    """Explicit one-step-out Escape hint: ``esc clear|back|close|cancel``."""
    return SheetHint("esc", step, priority)


def esc_step_hint(
    *,
    has_query: bool = False,
    in_subview: bool = False,
    blocking: bool = False,
    priority: int = PRIO_ANCHOR,
) -> SheetHint:
    """Choose the truthful Escape hint for the sheet's current state."""
    if has_query:
        step: EscStep = "clear"
    elif in_subview:
        step = "back"
    elif blocking:
        step = "cancel"
    else:
        step = "close"
    return SheetHint("esc", step, priority)


def list_hints(
    *,
    enter: str | None = None,
    space: SheetHint | str | None = None,
    fold: bool = False,
    actions: Sequence[SheetHint] = (),
    detail: str | bool = False,
    show_scroll: bool = False,
    has_query: bool = False,
    in_subview: bool = False,
    blocking: bool = False,
    esc: EscStep | bool = True,
    move: str | bool = True,
) -> tuple[SheetHint, ...]:
    """Build a canonical list-sheet hint tuple: move · enter · space/fold · actions · detail · scroll · esc."""
    items: list[SheetHint] = []
    if move is True:
        items.append(move_hint())
    elif isinstance(move, str):
        items.append(move_hint(move))
    if enter is not None:
        items.append(enter_hint(enter))
    if isinstance(space, SheetHint):
        items.append(space)
    elif isinstance(space, str):
        items.append(space_hint(space))
    if fold:
        items.append(fold_hint())
    items.extend(actions)
    if detail is True:
        items.append(detail_hint())
    elif isinstance(detail, str):
        items.append(detail_hint(detail))
    if show_scroll:
        items.append(scroll_hint())
    if isinstance(esc, str):
        items.append(esc_hint("clear") if has_query else esc_hint(esc))
    elif esc:
        items.append(esc_step_hint(has_query=has_query, in_subview=in_subview, blocking=blocking))
    elif has_query:
        items.append(esc_hint("clear"))
    return tuple(items)


def format_hints_plain(hints: Sequence[SheetHint], *, sep: str = " · ") -> str:
    """Render ``hints`` as plain text (useful for tests and inspection)."""
    parts = [f"{h.key} {h.verb}" if h.verb else h.key for h in hints if h.key or h.verb]
    return sep.join(parts)


__all__ = [
    "PRIO_ACTION",
    "PRIO_ANCHOR",
    "PRIO_CHROME",
    "PRIO_LOW",
    "PRIO_NAV",
    "EscStep",
    "SheetHint",
    "action_hint",
    "detail_hint",
    "enter_hint",
    "esc_hint",
    "esc_step_hint",
    "fold_hint",
    "format_hints_plain",
    "list_hints",
    "move_hint",
    "scroll_hint",
    "space_hint",
    "tab_fields_hint",
]
