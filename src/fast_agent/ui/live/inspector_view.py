"""Compact pinned chrome shared by both F4 inspector hosts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text

from fast_agent.ui.live.keymap_spec import INSPECTOR_TAB_KEYS
from fast_agent.ui.live.styles import resolve_style

if TYPE_CHECKING:
    from fast_agent.ui.live.keymap_spec import InspectorTab


def inspector_tab_bar(tab: InspectorTab, cols: int, *, no_color: bool | None = None) -> Text:
    labels = ("Inference", "MCP & PTC", "Tasks & Queue", "Agents")
    compact = ("Stats", "MCP", "Tasks", "Agents")
    focus = resolve_style("focus", no_color=no_color)
    muted = resolve_style("muted", no_color=no_color)
    for names, gap in ((labels, "  "), (compact, "  "), (("",) * 4, " ")):
        bar = Text()
        for (key, name), label in zip(INSPECTOR_TAB_KEYS.items(), names, strict=True):
            if bar:
                bar.append(gap)
            item = f"{key} {label}" if label else key
            bar.append(f"[{item}]" if name == tab else item, focus if name == tab else muted)
        if not names[0]:
            label = compact[tuple(INSPECTOR_TAB_KEYS.values()).index(tab)]
            if len(bar) + len(label) + 3 <= cols:
                bar.append(f" | {label}", focus)
        if len(bar) <= cols or not names[0]:
            return bar
    raise AssertionError("unreachable: the numeric tab bar always fits or truncates")


def inspector_key_hint(cols: int) -> str:
    for hint in (
        "Up/Down · PgUp/PgDn · Home/End · F4/Esc close",
        "PgUp/PgDn · F4/Esc close",
        "PgUp/Dn F4/Esc",
        "PgUp/Dn F4",
    ):
        if len(hint) <= cols:
            return hint
    return "F4"
