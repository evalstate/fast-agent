"""Update fast-agent and offer a one-time GitHub star prompt."""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    class _WindowsConsole(Protocol):
        def kbhit(self) -> bool: ...

        def getwch(self) -> str: ...


app = typer.Typer(help="Update fast-agent to the latest version.", add_completion=False)

UPDATE_COMMAND = ("uv", "tool", "install", "-U", "fast-agent-mcp")
STAR_URL = "https://github.com/evalstate/fast-agent"
STAR_ENDPOINT = "/user/starred/evalstate/fast-agent"
PROMPT = "Give fast-agent.ai a star boost on GitHub? [Y/n]"
PROMPT_SECONDS = 15
STAR_CHECK_TIMEOUT = 3.0
MARKER_KEY = "star_prompt_attempted_at"
_windows_pending_chars: list[str] = []


def _marker_path() -> Path:
    return Path.home() / ".fast-agent" / "state" / "star-prompt.json"


def _prompt_already_attempted(path: Path) -> bool | None:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"Warning: could not read star prompt state ({exc}); skipping prompt.")
        return None
    if isinstance(state, dict) and MARKER_KEY in state:
        return True
    typer.echo("Warning: invalid star prompt state; skipping prompt.")
    return None


def _record_prompt_attempt(path: Path) -> bool:
    descriptor: int | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            state = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                raise ValueError("marker must contain a JSON object") from None
            if MARKER_KEY in state:
                return False
            raise ValueError("marker exists without a completed prompt claim") from None
        with os.fdopen(descriptor, "w", encoding="utf-8") as marker_file:
            descriptor = None
            json.dump({MARKER_KEY: int(time.time())}, marker_file, indent=2)
            marker_file.write("\n")
            marker_file.flush()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"Warning: could not read or write star prompt state ({exc}); skipping prompt.")
        return False
    finally:
        if descriptor is not None:
            with suppress(OSError):
                os.close(descriptor)
    return True


def _read_windows_line(
    timeout: float, msvcrt: _WindowsConsole, clock: Callable[[], float]
) -> str | None:
    """Keep typed Windows characters until Enter completes a line."""
    deadline = clock() + timeout
    while clock() < deadline:
        if msvcrt.kbhit():
            char = msvcrt.getwch()
            if char in ("\r", "\n"):
                answer = "".join(_windows_pending_chars)
                _windows_pending_chars.clear()
                return answer
            if char == "\b":
                if _windows_pending_chars:
                    _windows_pending_chars.pop()
            elif char.isprintable():
                _windows_pending_chars.append(char)
        else:
            time.sleep(min(0.05, max(0, deadline - clock())))
    return None


def _read_line(timeout: float) -> str | None:
    """Read one canonical terminal line, returning None when the interval expires."""
    if os.name == "nt":
        import msvcrt

        return _read_windows_line(timeout, msvcrt, time.monotonic)

    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.readline().rstrip("\r\n") if ready else None


def _ask_to_star(
    *,
    read_line: Callable[[float], str | None] = _read_line,
    emit: Callable[[str], None] = typer.echo,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    deadline = clock() + PROMPT_SECONDS
    while (remaining_time := deadline - clock()) > 0:
        remaining = min(PROMPT_SECONDS, int(remaining_time + 0.999999))
        emit(f"\r{PROMPT} ({remaining}s) ")
        remaining_time = deadline - clock()
        if remaining_time <= 0:
            break
        answer = read_line(min(1.0, remaining_time))
        if answer is not None and clock() < deadline:
            emit("")
            return answer.strip().lower() in ("", "y", "yes")
    emit("")
    return False


def _already_starred() -> bool:
    try:
        result = subprocess.run(
            ["gh", "api", STAR_ENDPOINT],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=STAR_CHECK_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _offer_star() -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return
    marker = _marker_path()
    if _prompt_already_attempted(marker) is not False:
        return
    gh_available = shutil.which("gh") is not None
    if gh_available and _already_starred():
        return
    if not _record_prompt_attempt(marker):
        return
    if not _ask_to_star():
        return
    if not gh_available:
        typer.echo(f"Star fast-agent manually: {STAR_URL}")
        return
    try:
        result = subprocess.run(
            ["gh", "api", "-X", "PUT", STAR_ENDPOINT],
            check=False,
            stdout=subprocess.DEVNULL,
        )
    except OSError:
        typer.echo(f"Could not run GitHub CLI. Star manually: {STAR_URL}")
        return
    if result.returncode != 0:
        typer.echo(f"Could not star fast-agent with GitHub CLI. Star manually: {STAR_URL}")


@app.callback(invoke_without_command=True)
def update() -> None:
    """Upgrade the installed fast-agent tool."""
    try:
        result = subprocess.run(UPDATE_COMMAND, check=False)
    except OSError as exc:
        typer.echo(
            f"Could not start update command ({exc}). Retry manually with: uv tool install -U fast-agent-mcp"
        )
        raise typer.Exit(1) from exc
    if result.returncode != 0:
        typer.echo("Update failed. Retry manually with: uv tool install -U fast-agent-mcp")
        raise typer.Exit(result.returncode)
    _offer_star()
