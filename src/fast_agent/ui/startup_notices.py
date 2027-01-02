"""Startup messages collected before the interactive host is ready."""

from dataclasses import dataclass
from typing import Literal

from rich.text import Text


@dataclass(frozen=True, slots=True)
class StartupNotice:
    text: str
    title: str | None = None
    kind: Literal["info", "warning"] = "info"


_startup_notices: list[str | Text | StartupNotice] = []


def queue_startup_notice(notice: str | Text) -> None:
    if notice:
        _startup_notices.append(notice)


def queue_startup_warning(text: str) -> None:
    if text:
        _startup_notices.append(StartupNotice(text, kind="warning"))


def queue_startup_markdown_notice(text: str, *, title: str | None = None) -> None:
    if text:
        _startup_notices.append(StartupNotice(text, title))


def drain_startup_notices() -> list[str | Text | StartupNotice]:
    notices = _startup_notices.copy()
    _startup_notices.clear()
    return notices
