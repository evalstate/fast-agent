"""Update fast-agent and offer a one-time GitHub star prompt."""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from collections.abc import Callable

app = typer.Typer(help="Update fast-agent to the latest version.", add_completion=False)

UPDATE_COMMAND = ("uv", "tool", "install", "-U", "fast-agent-mcp")
STAR_URL = "https://github.com/evalstate/fast-agent"
STAR_ENDPOINT = "/user/starred/evalstate/fast-agent"
PROMPT = "Give fast-agent.ai a star boost on GitHub? [Y/n]"
PROMPT_SECONDS = 15
MARKER_KEY = "star_prompt_attempted_at"


def _marker_path() -> Path:
    return Path.home() / ".fast-agent" / "state" / "star-prompt.json"


def _record_prompt_attempt(path: Path) -> bool:
    try:
        if path.exists():
            state = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                raise ValueError("marker must contain a JSON object")
            if MARKER_KEY in state:
                return False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({MARKER_KEY: int(time.time())}, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"Warning: could not read or write star prompt state ({exc}); skipping prompt.")
        return False
    return True


def _read_line(timeout: float) -> str | None:
    """Read one canonical terminal line, returning None when the interval expires."""
    if os.name == "nt":
        import msvcrt

        deadline = time.monotonic() + timeout
        chars: list[str] = []
        while time.monotonic() < deadline:
            if msvcrt.kbhit():
                char = msvcrt.getwch()
                if char in ("\r", "\n"):
                    return "".join(chars)
                if char == "\b":
                    chars = chars[:-1]
                elif char.isprintable():
                    chars.append(char)
            else:
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        return None

    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.readline().rstrip("\r\n") if ready else None


def _ask_to_star(
    *,
    read_line: Callable[[float], str | None] = _read_line,
    emit: Callable[[str], None] = typer.echo,
) -> bool:
    for remaining in range(PROMPT_SECONDS, 0, -1):
        emit(f"\r{PROMPT} ({remaining}s) ")
        answer = read_line(1.0)
        if answer is not None:
            emit("")
            return answer.strip().lower() in ("", "y", "yes")
    emit("")
    return False


def _offer_star() -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return
    if not _record_prompt_attempt(_marker_path()):
        return
    if not _ask_to_star():
        return
    if shutil.which("gh") is None:
        typer.echo(f"Star fast-agent manually: {STAR_URL}")
        return
    try:
        result = subprocess.run(["gh", "api", "-X", "PUT", STAR_ENDPOINT], check=False)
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
