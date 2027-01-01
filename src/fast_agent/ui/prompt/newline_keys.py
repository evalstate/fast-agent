"""Distinct terminal newline sequences shared by scrollback and classic input."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from prompt_toolkit.key_binding import KeyBindings, KeyPress, KeyPressEvent

# Kitty CSI-u modifiers are one-based. Caps Lock (64) and Num Lock (128)
# do not change these shortcuts. Don't ignore other modifiers or key events.
_CSI_U = (
    (13, 2, "shift_enter"),
    (13, 3, "alt_enter"),
    (109, 5, "ctrl_m"),
    (106, 5, "ctrl_j"),
)
_SHIFT_ENTER = "\x1b[27;2;13~"
MODIFIED_NEWLINE_KEYS = {
    _SHIFT_ENTER: "shift_enter",
    "\x1b[27;3;13~": "alt_enter",
    "\x1b[27;5;109~": "ctrl_m",
    "\x1b[27;5;106~": "ctrl_j",
    **{
        f"\x1b[{code};{modifier + locks}u": key
        for code, modifier, key in _CSI_U
        for locks in (0, 64, 128, 192)
    },
}

# prompt_toolkit decodes xterm Shift+Enter as ControlM with original data.
# Other modified sequences arrive as Escape followed by literal characters.
_SUFFIXES = {seq[1:]: key for seq, key in MODIFIED_NEWLINE_KEYS.items() if seq != _SHIFT_ENTER}
_MAX_SUFFIX = max(map(len, _SUFFIXES))


def bind_newline_keys(
    kb: KeyBindings,
    *,
    enter: Callable[[KeyPressEvent], None],
    ctrl_j: Callable[[KeyPressEvent], None],
    newline: Callable[[KeyPressEvent], None],
) -> None:
    @kb.add("enter")
    def handle_enter(event: KeyPressEvent) -> None:
        if event.data == _SHIFT_ENTER:
            newline(event)
        else:
            enter(event)

    kb.add("c-j")(ctrl_j)
    kb.add("escape", "enter")(newline)
    kb.add("escape", "c-j")(newline)
    for suffix, key in _SUFFIXES.items():
        kb.add("escape", *suffix)(ctrl_j if key == "ctrl_j" else newline)


def normalize_newline_keys(keys: list[KeyPress]) -> Iterator[KeyPress]:
    """Give the turn reader its existing Alt+Enter or Ctrl+J for modified keys.

    VT input buffers numeric CSI prefixes across reads until the reader's
    Escape timeout. Match complete sequences only, never bracketed paste data.
    """
    from prompt_toolkit.key_binding import KeyPress
    from prompt_toolkit.keys import Keys

    i = 0
    while i < len(keys):
        press = keys[i]
        i += 1
        if press.key == Keys.ControlM and press.data == _SHIFT_ENTER:
            yield KeyPress(Keys.Escape, "\x1b")
        elif press.key == Keys.Escape:
            tail = "".join(k.key for k in keys[i : i + _MAX_SUFFIX])
            for suffix, key in _SUFFIXES.items():
                if tail.startswith(suffix):
                    i += len(suffix)
                    if key == "ctrl_j":
                        press = KeyPress(Keys.ControlJ, "\n")
                    else:
                        yield press
                        press = KeyPress(Keys.ControlM, "\r")
                    break
        yield press
