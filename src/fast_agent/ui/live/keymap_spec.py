"""Single source of truth for live TUI keybindings, Ctrl+X chords, and reserved/forbidden keys."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fast_agent.types.view_mode import DEFAULT_VIEW_MODE, VIEW_MODE_NAMES, LiveDetailLevel
from fast_agent.ui.terminal_streams import supports_interactive_scrollback

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.binding import Binding

    from fast_agent.ui.live_mode import LiveUIMode


# Keys that MUST NEVER be bound in the live TUI because they conflict with
# herdr-app, herdr-core, tmux, macOS, or terminal TTY control sequences.
FORBIDDEN_TUI_KEYS: frozenset[str] = frozenset(
    {
        # Herdr / window manager function keys
        "f2",
        "shift+f2",
        # Tab switching / tmux / TTY flow & quit
        "ctrl+tab",
        "ctrl+shift+tab",
        "ctrl+q",
        "ctrl+b",
        "ctrl+\\",
        "ctrl+backslash",
        # Herdr tab / zoom / font shortcuts
        "ctrl+0",
        "ctrl+1",
        "ctrl+2",
        "ctrl+3",
        "ctrl+4",
        "ctrl+5",
        "ctrl+6",
        "ctrl+7",
        "ctrl+8",
        "ctrl+9",
        "ctrl+-",
        "ctrl+=",
        "ctrl++",
        "ctrl+,",
        "ctrl+minus",
        "ctrl+equals",
        "ctrl+plus",
        "ctrl+comma",
        "ctrl+pageup",
        "ctrl+pagedown",
        # Herdr pane / agent navigation
        "alt+0",
        "alt+1",
        "alt+2",
        "alt+3",
        "alt+4",
        "alt+5",
        "alt+6",
        "alt+7",
        "alt+8",
        "alt+9",
        "alt+h",
        "alt+j",
        "alt+k",
        "alt+l",
        "alt+shift+h",
        "alt+shift+j",
        "alt+shift+k",
        "alt+shift+l",
        "alt+left",
        "alt+right",
        "alt+up",
        "alt+down",
        "alt+[",
        "alt+]",
        "alt+left_square_bracket",
        "alt+right_square_bracket",
        # Herdr escape hatch
        "ctrl+alt+shift+escape",
    }
)


def is_forbidden_tui_key(key: str) -> bool:
    """Return True if a Textual key name is forbidden for live TUI bindings."""
    low = key.strip().lower()
    if low in FORBIDDEN_TUI_KEYS:
        return True
    if low.startswith("ctrl+shift+"):
        return True
    return False


def is_never_sole_binding_key(key: str) -> bool:
    """Return True if ``key`` must never be the sole binding for an action."""
    low = key.strip().lower()
    if low.startswith("alt+") or low.startswith("ctrl+alt+"):
        return True
    if low in (
        "ctrl+up",
        "ctrl+down",
        "shift+pageup",
        "shift+pagedown",
        "ctrl+space",
        "shift+enter",
        "ctrl+enter",
        "alt+enter",
    ):
        return True
    return False


@dataclass(frozen=True, slots=True)
class KeySpec:
    """Declarative specification for one direct live TUI binding."""

    keys: tuple[str, ...]
    action: str
    description: str
    scope: str = "global"
    priority: bool = True
    card_row: str | None = None
    card_label: str | None = None
    aliases: tuple[str, ...] = ()
    mac_hint: str | None = None


@dataclass(frozen=True, slots=True)
class CtrlXSpec:
    """Declarative specification for one built-in ``Ctrl+X`` chord."""

    key: str
    action: str
    label: str
    description: str = ""
    strip_visible: bool = True
    card_visible: bool = True


# Inspector keys are contextual: digits still type normally in the composer.
type InspectorTab = Literal["inference", "mcp", "tasks", "agents", "cost"]
INSPECTOR_TAB_KEYS: dict[str, InspectorTab] = {
    "1": "inference",
    "2": "cost",
    "3": "tasks",
    "4": "agents",
    "5": "mcp",
}
INSPECTOR_SCROLL_KEYS = frozenset({"up", "down", "pageup", "pagedown", "home", "end"})


# Direct WorkbenchApp bindings.
# Note:
# - ctrl+e, ctrl+y, ctrl+d are intentionally NOT in WorkbenchApp.BINDINGS so
#   TextArea / readline editing (EOL, redo, delete-right) works natively.
# - ctrl+q is explicitly unbound from App.BINDINGS so it never silently kills the app.
# - Every alt+* alias here has a non-Alt primary (either direct or ^x chord).
WORKBENCH_KEY_SPECS: tuple[KeySpec, ...] = (
    KeySpec(
        keys=("f1",),
        action="toggle_shortcuts",
        description="Shortcuts",
        card_row="find",
        card_label="shortcuts",
        mac_hint="F1 (^x 1)",
    ),
    KeySpec(
        keys=("f3",),
        action="toggle_disclosure",
        description="View mode",
        card_row="view",
        card_label="view mode",
        mac_hint="F3 (^x 3)",
    ),
    KeySpec(
        keys=("shift+f3",),
        action="toggle_disclosure(True)",
        description="Previous view mode",
    ),
    KeySpec(
        keys=("f4",),
        action="toggle_inspector",
        description="Inspector",
        card_row="view",
        card_label="inspector",
        mac_hint="F4 (^x 4)",
    ),
    KeySpec(
        keys=("f5",),
        action="open_harness",
        description="Harness",
        card_row="model",
        card_label="harness",
        mac_hint="F5 (^x 5)",
    ),
    KeySpec(
        keys=("ctrl+g",),
        action="cycle_agent",
        description="Cycle agent",
        card_row="model",
        card_label="agent",
    ),
    KeySpec(
        keys=("f6",),
        action="cycle_reasoning",
        description="Reasoning",
        card_row="model",
        card_label="effort",
        mac_hint="F6 (^x 6)",
    ),
    KeySpec(
        keys=("f7",),
        action="cycle_verbosity",
        description="Verbosity",
        card_row="model",
        card_label="verbosity",
        mac_hint="F7 (^x 7)",
    ),
    KeySpec(
        keys=("f8",),
        action="cycle_web_search",
        description="Web search",
        card_row="model",
        card_label="web",
        mac_hint="F8 (^x 8)",
    ),
    KeySpec(
        keys=("f9",),
        action="cycle_web_fetch",
        description="Web fetch",
        card_row="model",
        card_label="web",
        mac_hint="F9 (^x 9)",
    ),
    KeySpec(
        keys=("f11",),
        action="toggle_persistent",
        description="Toggle persistent reasoning",
        card_row="model",
        card_label="persistent",
        mac_hint="F11 (^x l)",
    ),
    KeySpec(
        keys=("ctrl+t",),
        action="toggle_multiline",
        description="Toggle multiline",
        card_row="send",
        card_label="multiline",
    ),
    KeySpec(
        keys=("ctrl+l",),
        action="force_redraw",
        description="Clear screen",
        card_row="view",
        card_label="redraw",
        aliases=("alt+r",),
    ),
    KeySpec(
        keys=("ctrl+p",),
        action="find_file",
        description="Find file",
        card_row="find",
        card_label="find file",
    ),
    KeySpec(
        keys=("ctrl+r",),
        action="search_history",
        description="History search",
        card_row="find",
        card_label="history",
    ),
    KeySpec(
        keys=("ctrl+o",),
        action="handle_ctrl_o",
        description="Return",
        card_row="view",
        card_label="scrollback",
    ),
    # Silent Alt aliases for ^x actions (non-Alt primary lives in CTRL_X_SPECS)
    KeySpec(
        keys=(),
        action="open_copy_picker",
        description="Copy picker",
        aliases=("alt+y",),
    ),
    KeySpec(
        keys=(),
        action="stage_tools",
        description="Stage tools",
        aliases=("alt+t",),
    ),
    KeySpec(
        keys=(),
        action="open_queue_sheet",
        description="Queue",
        aliases=("alt+q",),
    ),
    KeySpec(
        keys=(),
        action="toggle_steering",
        description="Toggle steering",
        aliases=("alt+s",),
    ),
    # Transcript scrolling
    KeySpec(
        keys=("pageup",),
        action="scroll_transcript_page(-1)",
        description="Page up",
        card_row="move",
        card_label="scroll",
        aliases=("shift+pageup",),
    ),
    KeySpec(
        keys=("pagedown",),
        action="scroll_transcript_page(1)",
        description="Page down",
        card_row="move",
        card_label="scroll",
        aliases=("shift+pagedown",),
    ),
    KeySpec(
        keys=(),
        action="scroll_transcript_lines(-4)",
        description="Scroll up",
        aliases=("ctrl+up",),
    ),
    KeySpec(
        keys=(),
        action="scroll_transcript_lines(4)",
        description="Scroll down",
        aliases=("ctrl+down",),
    ),
    KeySpec(
        keys=("ctrl+home",),
        action="scroll_transcript_top",
        description="Top",
    ),
    KeySpec(
        keys=("ctrl+end",),
        action="scroll_to_live",
        description="Live bottom",
    ),
    KeySpec(
        keys=("end",),
        action="scroll_to_live",
        description="Live bottom",
        priority=False,
        card_row="move",
        card_label="live",
    ),
    # Global escape / cancel
    KeySpec(
        keys=("escape",),
        action="handle_escape",
        description="Stop/Close",
        card_row="move",
        card_label="home",
    ),
    KeySpec(
        keys=("ctrl+c",),
        action="handle_ctrl_c",
        description="Cancel/Exit",
        card_row="exit",
        card_label="cancel/clear (×2 quit)",
    ),
)


# Built-in Ctrl+X chord table.
# Second key is accepted with or without Ctrl held (Ctrl+x e == Ctrl+x Ctrl+e).
CTRL_X_SPECS: tuple[CtrlXSpec, ...] = (
    CtrlXSpec("e", "open_external_editor", "editor", "Open $EDITOR"),
    CtrlXSpec("f", "find_file", "files", "Find file"),
    CtrlXSpec("y", "copy_latest", "copy", "Copy latest output"),
    CtrlXSpec("c", "open_copy_picker", "copy…", "Open copy picker"),
    CtrlXSpec("t", "stage_tools", "tools", "Stage tools / MCP"),
    CtrlXSpec("q", "open_queue_sheet", "queue", "Open queue sheet"),
    CtrlXSpec(
        "a",
        "toggle_steering",
        "steer",
        "Toggle automatic steering",
        strip_visible=False,
        card_visible=False,
    ),
    CtrlXSpec("v", "paste_clipboard_image", "image", "Paste clipboard image"),
    CtrlXSpec("m", "open_model_picker", "model", "Switch chat model"),
    CtrlXSpec("i", "insert_model", "insert model", "Insert model into draft"),
    CtrlXSpec("s", "cycle_service_tier", "tier", "Cycle service tier"),
    CtrlXSpec("d", "clear_attachments", "drop att", "Clear draft attachments"),
    CtrlXSpec("?", "toggle_shortcuts", "all", "Show all shortcuts"),
    CtrlXSpec(
        "h",
        "toggle_shortcuts",
        "help",
        "Show all shortcuts",
        strip_visible=False,
        card_visible=False,
    ),
    # F-key parity for macOS / Fn-less keyboards
    CtrlXSpec("1", "toggle_shortcuts", "F1", "Shortcuts", strip_visible=False, card_visible=False),
    CtrlXSpec("3", "toggle_disclosure", "F3", "View mode", strip_visible=False, card_visible=False),
    CtrlXSpec("4", "toggle_inspector", "F4", "Inspector", strip_visible=False, card_visible=False),
    CtrlXSpec("5", "open_harness", "F5", "Harness", strip_visible=False, card_visible=False),
    CtrlXSpec(
        "6", "cycle_reasoning", "F6", "Reasoning effort", strip_visible=False, card_visible=False
    ),
    CtrlXSpec("7", "cycle_verbosity", "F7", "Verbosity", strip_visible=False, card_visible=False),
    CtrlXSpec("8", "cycle_web_search", "F8", "Web search", strip_visible=False, card_visible=False),
    CtrlXSpec("9", "cycle_web_fetch", "F9", "Web fetch", strip_visible=False, card_visible=False),
    CtrlXSpec(
        "0", "clear_attachments", "F10", "Drop attachments", strip_visible=False, card_visible=False
    ),
    CtrlXSpec(
        "l", "toggle_persistent", "F11", "Persistent", strip_visible=False, card_visible=False
    ),
)

_CTRL_X_BY_KEY: dict[str, CtrlXSpec] = {spec.key: spec for spec in CTRL_X_SPECS}

RESERVED_CTRL_X_SECOND_KEYS: frozenset[str] = frozenset(_CTRL_X_BY_KEY.keys())


def _textual_key_to_plugin_key(key: str) -> str:
    return key.strip().lower().replace("+", "_")


def _build_reserved_live_keys() -> frozenset[str]:
    """Generate the reserved single-key set for ``plugin_keymap.py``.

    Note: ``ctrl_x`` is intentionally NOT in ``RESERVED_LIVE_KEYS`` so plugins can
    bind ``c-x <other>`` chords; built-in ``c-x`` second keys are protected by
    ``RESERVED_CTRL_X_SECOND_KEYS`` instead.
    """
    keys: set[str] = {
        # Function keys
        "f1",
        "f3",
        "f4",
        "f5",
        "f6",
        "f7",
        "f8",
        "f9",
        "f10",
        # Readline & composer editing keys
        "ctrl_a",
        "ctrl_c",
        "ctrl_d",
        "ctrl_e",
        "ctrl_g",
        "ctrl_i",
        "ctrl_j",
        "ctrl_k",
        "ctrl_l",
        "ctrl_m",
        "ctrl_o",
        "ctrl_p",
        "ctrl_r",
        "ctrl_t",
        "ctrl_u",
        "ctrl_v",
        "ctrl_w",
        "ctrl_y",
        "ctrl_z",
        "ctrl_space",
        # Composer Alt / Ctrl+Alt editing & image paste aliases
        "alt_b",
        "alt_f",
        "alt_v",
        "ctrl_alt_v",
        # Navigation & editing
        "tab",
        "shift_tab",
        "enter",
        "alt_enter",
        "shift_enter",
        "escape",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "pageup",
        "pagedown",
        "backspace",
        "delete",
    }
    for spec in WORKBENCH_KEY_SPECS:
        for k in (*spec.keys, *spec.aliases):
            keys.add(_textual_key_to_plugin_key(k))
    keys.discard("ctrl_x")
    return frozenset(keys)


RESERVED_LIVE_KEYS: frozenset[str] = _build_reserved_live_keys()


def build_workbench_bindings() -> list[Binding]:
    """Generate Textual ``WorkbenchApp.BINDINGS`` from ``WORKBENCH_KEY_SPECS``."""
    from textual.binding import Binding

    out: list[Binding] = []
    for spec in WORKBENCH_KEY_SPECS:
        for key in (*spec.keys, *spec.aliases):
            out.append(
                Binding(
                    key,
                    spec.action,
                    spec.description,
                    show=False,
                    priority=spec.priority,
                )
            )
    return out


_PUNCT_KEY_NAMES: dict[str, str] = {
    "question_mark": "?",
    "slash": "/",
    "backslash": "\\",
    "left_square_bracket": "[",
    "right_square_bracket": "]",
    "minus": "-",
    "equals_sign": "=",
    "plus": "+",
    "comma": ",",
    "full_stop": ".",
    "period": ".",
    "colon": ":",
    "semicolon": ";",
}


def normalize_ctrl_x_second_key(key: str, character: str | None = None) -> str | None:
    """Normalize the second key of a ``Ctrl+X`` chord.

    Accepts bare keys and ``Ctrl``-held keys identically (``Ctrl+x e`` == ``Ctrl+x Ctrl+e``).
    Returns ``None`` if the key cannot be represented as a single chord token.
    """
    low = key.strip().lower()
    if low in ("escape", "ctrl+g", "ctrl_g"):
        return None
    if low.startswith("ctrl+"):
        low = low[len("ctrl+") :]
    elif low.startswith("ctrl_"):
        low = low[len("ctrl_") :]
    if low in _PUNCT_KEY_NAMES:
        return _PUNCT_KEY_NAMES[low]
    if len(low) == 1 and low.isascii() and low.isprintable() and not low.isspace():
        return low
    if (
        character
        and len(character) == 1
        and character.isascii()
        and character.isprintable()
        and not character.isspace()
    ):
        return character.lower()
    return None


def lookup_ctrl_x_spec(second_key: str) -> CtrlXSpec | None:
    """Return the built-in ``CtrlXSpec`` matching ``second_key``, if any."""
    return _CTRL_X_BY_KEY.get(second_key.strip().lower())


def format_ctrl_x_strip(
    max_cols: int = 100,
    *,
    plugin_items: Sequence[tuple[str, str]] = (),
    ascii_mode: bool = False,
) -> str:
    """Render the live ``^x`` which-key strip for ``#keybar`` within ``max_cols``."""
    arrow = ">" if ascii_mode else "›"
    sep = " . " if ascii_mode else " · "
    head = f"^x {arrow} "
    tail = f"? all{sep}esc"
    cap = max(16, max_cols)

    items: list[str] = []
    for spec in CTRL_X_SPECS:
        if not spec.strip_visible or spec.key == "?":
            continue
        lbl = spec.label.replace("…", "...") if ascii_mode else spec.label
        items.append(f"{spec.key} {lbl}")
    items.append("3-9 F-keys")
    for p_key, p_label in plugin_items:
        items.append(f"{p_key} {p_label}")

    shown: list[str] = []
    for item in items:
        trial = [*shown, item]
        remaining = len(items) - len(trial)
        mid = sep.join(trial)
        suffix = f"{sep}+{remaining}{sep}{tail}" if remaining > 0 else f"{sep}{tail}"
        candidate = f"{head}{mid}{suffix}"
        if len(candidate) <= cap:
            shown.append(item)
        else:
            break

    if shown:
        remaining = len(items) - len(shown)
        mid = sep.join(shown)
        if remaining > 0:
            candidate = f"{head}{mid}{sep}+{remaining}{sep}{tail}"
            if len(candidate) <= cap:
                return candidate
        candidate = f"{head}{mid}{sep}{tail}"
        if len(candidate) <= cap:
            return candidate

    fallback = f"{head}{tail}"
    if len(fallback) <= cap:
        return fallback
    return f"{fallback[: cap - 1]}…" if not ascii_mode else f"{fallback[: cap - 1]}."


def build_shortcuts_card_rows(
    *,
    disclosure: LiveDetailLevel = DEFAULT_VIEW_MODE,
    multiline: bool = False,
    view_mode: LiveUIMode = "fullscreen",
    tier_val: str | None = None,
    effort_val: str | None = None,
    persistent_supported: bool = False,
    verbosity_val: str | None = None,
    is_macos: bool | None = None,
    ascii_mode: bool = False,
) -> list[tuple[str, list[tuple[str, str, str | None]]]]:
    """Build the intent-grouped shortcuts card rows from the single keymap registry."""
    mac = (sys.platform == "darwin") if is_macos is None else is_macos

    def _fk(name: str, digit: str) -> str:
        return f"{name} (^x {digit})" if mac else name

    ctrl_o_desc = "scrollback" if view_mode == "fullscreen" else "fullscreen"
    if view_mode == "fullscreen" and not supports_interactive_scrollback():
        ctrl_o_desc = "scrollback (POSIX only)"
    ellipsis = "..." if ascii_mode else "…"
    up_arrow = "up" if ascii_mode else "↑"
    x2 = "x2" if ascii_mode else "×2"

    ctrl_x_items: list[tuple[str, str, str | None]] = []
    for spec in CTRL_X_SPECS:
        if not spec.card_visible or spec.key == "?":
            continue
        lbl = spec.label.replace("…", "...") if ascii_mode else spec.label
        ctrl_x_items.append((spec.key, lbl, None))
    ctrl_x_items.append(("0-9", "= F-keys", None))

    model_items = [
        (_fk("F5", "5"), "harness", None),
        ("ctrl+g", "agent", None),
        ("shift+tab", "tier", tier_val),
        (_fk("F6", "6"), "effort", effort_val),
        (_fk("F7", "7"), "verbosity", verbosity_val),
        (f"{_fk('F8', '8')}/{_fk('F9', '9')}", "web", None),
    ]
    if persistent_supported:
        model_items.append(("F11/^x l", "toggle persistent", None))

    return [
        (
            "send",
            [
                ("ctrl+j" if multiline else "enter", "send", None),
                ("enter" if multiline else "ctrl+j", "newline", None),
                ("shift/alt+enter", "newline", None),
                ("ctrl+m", "newline if distinct", None),
                ("ctrl+t", "multiline", "on" if multiline else "off"),
                ("^x e", "editor", None),
            ],
        ),
        (
            "edit",
            [
                ("ctrl+a/e", "line", None),
                ("alt+b/f", "word", None),
                ("ctrl+w/u/k", "kill", None),
                ("ctrl+z/y", "undo/redo", None),
                ("ctrl+v", "paste", None),
            ],
        ),
        (
            "find",
            [
                ("/", "commands", None),
                ("@", "agents", None),
                ("#", "files", None),
                ("^m:", "models", None),
                ("^h:", "Herdr", None),
                ("ctrl+p", "find file", None),
                ("ctrl+r", "history", None),
                ("tab", "complete", None),
            ],
        ),
        (
            "move",
            [
                (f"tab/shift+{up_arrow}", "transcript", None),
                ("pgup/pgdn", "scroll", None),
                ("end", "live", None),
                ("esc", "home", None),
            ],
        ),
        (
            "copy",
            [
                ("^x y", "latest", None),
                ("^x c", f"pick{ellipsis}", None),
                ("(nav) c", "card", None),
                ("", "mouse-select copies", None),
            ],
        ),
        ("model", model_items),
        (
            "view",
            [
                (_fk("F3", "3"), "view mode", VIEW_MODE_NAMES[disclosure]),
                ("shift+F3", "previous mode", None),
                (_fk("F4", "4"), "stats & mcp", None),
                ("ctrl+o", ctrl_o_desc, None),
                ("ctrl+l", "redraw", None),
            ],
        ),
        ("^x", ctrl_x_items),
        (
            "exit",
            [
                ("ctrl+c", f"cancel/clear ({x2} quit)", None),
                ("ctrl+d", "quit (empty)", None),
            ],
        ),
    ]
