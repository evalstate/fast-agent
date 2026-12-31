"""Public Live View Mode names in cycle order, keyed by stable renderer values."""

from typing import Final, Literal

type LiveDetailLevel = Literal["none", "minimal", "calm", "detail"]

DEFAULT_VIEW_MODE: Final[LiveDetailLevel] = "none"
VIEW_MODE_NAMES: dict[LiveDetailLevel, str] = {
    "none": "Clean",
    "minimal": "Compact",
    "calm": "Standard",
    "detail": "Detailed",
}
VIEW_MODES = {name.lower(): level for level, name in VIEW_MODE_NAMES.items()}
