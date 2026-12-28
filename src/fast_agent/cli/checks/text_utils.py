"""Pure text, path, and duration helpers shared across CLI check modules."""

from collections.abc import Iterable
from pathlib import Path
from typing import Final

from fast_agent.utils.text import strip_to_none

STEP_INTERVAL_UNITS: Final[tuple[tuple[int, str], ...]] = (
    (86_400, "d"),
    (3_600, "h"),
    (60, "m"),
)


def clean_string_values(values: Iterable[object]) -> list[str]:
    return [cleaned for value in values if (cleaned := strip_to_none(str(value))) is not None]


def split_model_specs(raw_models: str) -> list[str]:
    return clean_string_values(raw_models.split(","))


def truncate_summary_text(text: str, length: int = 70) -> str:
    if len(text) <= length:
        return text
    return text[: length - 3] + "..."


def truncate_server_display(value: str) -> str:
    return truncate_summary_text(value, 60)


def relative_summary_path(search_root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(search_root))
    except ValueError:
        return str(path)


def format_step_interval(seconds: int | str) -> str:
    try:
        total = int(seconds)
    except (TypeError, ValueError):
        return str(seconds)

    if total <= 0:
        return "0s"

    for unit_seconds, suffix in STEP_INTERVAL_UNITS:
        if total % unit_seconds == 0:
            return f"{total // unit_seconds}{suffix}"

    minutes, secs = divmod(total, 60)
    return f"{minutes}m{secs:02d}s" if minutes else f"{secs}s"
