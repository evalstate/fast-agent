"""Live layouts shared by CLI parsing and settings without loading a renderer."""

from typing import Literal

type LiveUIMode = Literal["fullscreen", "scrollback"]


LIVE_MODE_HELP = (
    "Start in fullscreen (default) or scrollback. "
    "Interactive scrollback and Ctrl+O to switch layouts require a POSIX terminal."
)


def normalize_live_mode(value: str) -> LiveUIMode:
    """Resolve CLI and configuration aliases to one of the two terminal layouts."""
    match value.strip().casefold():
        case "fullscreen" | "workbench" | "screen" | "reflow":
            return "fullscreen"
        case "scrollback" | "stream":
            return "scrollback"
        case _:
            raise ValueError(
                "--live-mode must be 'fullscreen' (workbench, screen, reflow) or 'scrollback' (stream)"
            )
