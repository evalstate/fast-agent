"""Compact pinned chrome shared by both F4 inspector hosts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text

from fast_agent.ui.live.keymap_spec import INSPECTOR_TAB_KEYS
from fast_agent.ui.live.styles import resolve_style

if TYPE_CHECKING:
    from fast_agent.ui.live.keymap_spec import InspectorTab
    from fast_agent.ui.live.model import SessionActivityStore, TurnRecord


def inspector_tab_bar(tab: InspectorTab, cols: int, *, no_color: bool | None = None) -> Text:
    labels = ("Inference", "Cost", "Tasks & Queue", "Agents", "MCP & PTC")
    compact = ("Stats", "Cost", "Tasks", "Agents", "MCP")
    focus = resolve_style("focus", no_color=no_color)
    muted = resolve_style("muted", no_color=no_color)
    for names, gap in ((labels, "  "), (compact, "  "), (compact, " "), (("",) * len(labels), " ")):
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


def inference_turns(store: SessionActivityStore) -> list[TurnRecord]:
    """Most recent first; commands and notices do not count as inference turns."""
    return [
        t
        for t in reversed(store.turns)
        if not t.is_command_turn and (t.hops or t is store.active_turn)
    ]


def selected_turn_index(store: SessionActivityStore, turns: list[TurnRecord]) -> int:
    if store.inference_turn_id is None:
        return 0
    return next((i for i, t in enumerate(turns) if t.turn_id == store.inference_turn_id), 0)


def step_inference_turn(store: SessionActivityStore, delta: int) -> None:
    turns = inference_turns(store)
    index = min(len(turns) - 1, selected_turn_index(store, turns) + delta)
    store.inference_turn_id = turns[index].turn_id if index > 0 else None


def inspector_key_hint(cols: int, *, inference: bool = False, copy: bool = False) -> str:
    if inference:
        for hint in (
            "[ older  ] newer · PgUp/PgDn · Home latest · F4/Esc close",
            "[ ] turn · PgUp/PgDn · Home latest · F4/Esc",
            "[ ] turn · PgUp/Dn · F4/Esc",
            "[ ] turn  PgUp/Dn  F4",
            "[ ] turn  F4",
        ):
            if len(hint) <= cols:
                extra = "  ·  c copy JSON"
                return hint + extra if copy and len(hint + extra) <= cols else hint
    for hint in (
        "Up/Down · PgUp/PgDn · Home/End · F4/Esc close",
        "PgUp/PgDn · F4/Esc close",
        "PgUp/Dn F4/Esc",
        "PgUp/Dn F4",
    ):
        if len(hint) <= cols:
            return hint
    return "F4"
