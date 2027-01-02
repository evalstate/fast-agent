"""Toolkit-neutral sheet frame and row primitives shared by prompt completions and live sheets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.text import Text


@dataclass(frozen=True, slots=True)
class SheetRow:
    """One visual row inside a ``SheetFrame``."""

    key: str
    label: str
    meta: str = ""
    badge: str = ""
    badge_slot: str = "muted"
    depth: int = 0
    folded: bool | None = None  # None = leaf (NEVER renders ▸/▾); True = ▸; False = ▾
    marked: bool | None = None  # None = no checkbox; True = ●; False = ○
    state_glyph: str = ""
    state_slot: str = "muted"
    dim: bool = False
    wrap_meta: bool = False  # True on error/notice rows so 72-col text wraps instead of clipping
    meta_slot: str = "muted"
    elide_meta_left: bool = False
    trail: str = ""
    trail_slot: str = "muted"
    section: str = ""  # Optional non-selectable heading before this row.
    square_mark: bool = False
    # (text, style slot) pairs before the right-aligned trail.
    trail_prefix: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class SheetTab:
    """One selectable tab in a ``SheetFrame`` tab strip."""

    label: str
    key: str = ""
    badge: str = ""
    badge_slot: str = "muted"
    label_slot: str = ""


@dataclass(frozen=True, slots=True)
class SheetHint:
    """One structured footer keybinding hint in a ``SheetFrame``.

    Higher ``priority`` items survive narrow widths longer; lowest-priority
    items are shed first while preserving the original order of remaining hints.
    """

    key: str
    verb: str = ""
    priority: int = 2


@dataclass(frozen=True, slots=True)
class SheetDetail:
    """Inspector content for the highlighted row in a ``SheetFrame``."""

    lines: Sequence[Text]
    title: str = ""
    meta: str = ""
    scroll: int = 0
    keep_at_narrow: bool = False
    selectable: bool = True  # Disable for sensitive content such as authorization prompts.


@dataclass(frozen=True, slots=True)
class SheetFrame:
    """Pure visual frame returned by any ``InteractiveSheet`` or completion menu."""

    title: str
    summary: str = ""
    rows: Sequence[SheetRow] = ()
    cursor: int = 0  # -1 means no row highlighted in inverse video
    query: str | None = None
    query_placeholder: str = "type to filter…"
    query_label: str = "filter"
    input_value: tuple[str, int] | None = None
    input_placeholder: str = ""
    preview: Sequence[Text] = ()
    status: str = ""
    status_kind: Literal["info", "warning", "error"] = "info"
    hints: Sequence[SheetHint] = ()
    empty_message: str = "(no matching items)"
    show_header: bool = True
    tabs: Sequence[SheetTab] = ()
    active_tab: int = 0
    detail: SheetDetail | None = None
    echo: str | None = None
    echo_label: str = "→"
    echo_break: str = ""  # Optional separator for a second line when the echo is too wide.
    tall: bool = False
    preview_share: float = 0.33
    min_rows: int = 0
    fill_height: bool = False
    compact_controls: bool = False  # Full-row targets and tappable navigation / action bars
    compact_actions: Sequence[SheetHint] = ()
    enter_inspects: bool = False  # Enter opens the inspector instead of applying a change.
    link_line: Text | None = None  # Terminal hyperlink; unlike a preview, keep on compact screens.
    preview_selectable: bool = True
    query_caret: int | None = None
    # Pinned above scrolling fields, independent of the focused-field preview.
    prompt: str | Text = ""
    prompt_page: int = 0
    fit_rows: bool = False  # Fit the list to its contents without narrowing the footer.
    min_list_rows: int = 0  # Reserve list space above a stacked detail pane when possible.


__all__ = [
    "SheetDetail",
    "SheetFrame",
    "SheetHint",
    "SheetRow",
    "SheetTab",
]
