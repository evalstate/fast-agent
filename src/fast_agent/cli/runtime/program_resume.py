"""Build OSC 7577 resume commands for interactive CLI runs."""

from __future__ import annotations

import os
import shutil
import sys
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from fast_agent.cli.routing import GO_OPTION_DEFAULTS, option_arities, option_groups, root_prefix
from fast_agent.integrations.program_resume import ProgramResumeCommand

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.cli.runtime.run_request import AgentRunRequest

_CAPTURED_ARGV: tuple[str, ...] | None = None
_CAPTURED_CWD: Path | None = None

# Never put bearer tokens in terminal records. Authenticated model endpoints
# require the user to explicitly supply the endpoint again.
_NON_RESUMABLE_FLAGS = frozenset({"--model-api-key-env", "--model-auth", "--auth"})


def capture_cli_invocation(
    argv: Sequence[str] | None = None,
    *,
    cwd: Path | None = None,
) -> None:
    """Record the original CLI ``argv`` and ``cwd`` before flag normalization."""
    global _CAPTURED_ARGV, _CAPTURED_CWD

    _CAPTURED_ARGV = tuple(sys.argv if argv is None else argv)
    _CAPTURED_CWD = (Path.cwd() if cwd is None else cwd).resolve()


def _resolve_cli_executable(argv0: str) -> tuple[str, ...]:
    """Return an OSC 7577-compliant executable prefix (bare name or absolute path)."""
    if argv0 == "-m" or argv0.endswith("__main__.py"):
        return (os.path.abspath(sys.executable), "-m", "fast_agent.cli")

    resolved: Path | None = None
    if argv0:
        if os.path.isabs(argv0) or os.sep in argv0 or (os.altsep and os.altsep in argv0):
            candidate = Path(argv0).resolve()
            if candidate.exists():
                resolved = candidate
        else:
            found = shutil.which(argv0)
            if found:
                resolved = Path(found).resolve()

    # Prefer bare "fast-agent" when it resolves to the same binary on PATH
    # outside an active virtual environment (so upgrades keep working). Inside
    # a virtualenv / uv run, report the absolute path per OSC 7577 guidance.
    path_binary = shutil.which("fast-agent")
    if (
        resolved is not None
        and path_binary is not None
        and not os.environ.get("VIRTUAL_ENV")
        and Path(path_binary).resolve() == resolved
    ):
        return ("fast-agent",)

    if resolved is not None:
        return (str(resolved),)

    return ("fast-agent",)


@cache
def _replay_options() -> tuple[dict[str, int], dict[str, int]]:
    # Resume records are refreshed on every turn. Build metadata once, and
    # only for interactive sessions, never on the root startup/help path.
    from typer.main import get_command

    from fast_agent.cli.commands.go import app as go_app
    from fast_agent.cli.main import app as root_app

    return option_arities(get_command(root_app)), option_arities(get_command(go_app))


def _replay_args(raw_args: Sequence[str]) -> list[str] | None:
    """Keep root options before `go`, then remove run-specific or unsafe options."""
    args = list(raw_args)
    root, go = _replay_options()
    prefix = root_prefix(args, root)
    if prefix is None:
        return None
    index, _ = prefix
    cleaned = [*args[:index], "go"]
    if args[index : index + 3] == ["session", "journal", "import"]:
        # An import can hand off to go. Replay the journal, not the import.
        return cleaned
    if index < len(args) and args[index] in {"go", "local"}:
        index += 1

    for name, words in option_groups(args[index:], go, optional=GO_OPTION_DEFAULTS):
        if words == ["--"]:
            break
        # Never copy unrecognized arguments or credentials into terminal records.
        if name is None or name in _NON_RESUMABLE_FLAGS:
            return None
        # The snapshot owns the active model/endpoint. Keep fan-out specs,
        # but don't replay the initial selector, a raw URL or a prior resume.
        if name in {
            "--local",
            "--base-url",
            "--model-url",
            "--model-api",
            "--model-profile",
            "--resume",
        }:
            continue
        if name in {"--model", "--models"}:
            value = words[1] if len(words) > 1 else words[0].partition("=")[2]
            if "," not in value:
                continue
        # A v2 bundle is exclusive to one run; a resumed process needs fresh paths.
        if name in {
            "--atif2",
            "--atif2-output",
            "--atif2-exclude-tool-errors",
            "--atif2-with-session",
        }:
            continue
        cleaned.extend(words)
    return cleaned


def build_cli_resume_command(
    request: AgentRunRequest,
    session_id: str | None,
    *,
    raw_argv: Sequence[str] | None = None,
    cwd: Path | None = None,
) -> ProgramResumeCommand | None:
    """Construct the OSC 7577 resume command by replaying the original CLI argv."""
    if (
        not session_id
        or request.mode != "interactive"
        or not request.is_repl
        or not request.allow_sessions
        or request.model_base_url is not None
    ):
        return None

    source_argv = (
        tuple(raw_argv)
        if raw_argv is not None
        else _CAPTURED_ARGV
        if _CAPTURED_ARGV is not None
        else tuple(sys.argv)
    )
    argv0 = source_argv[0] if source_argv else ""
    replayed = _replay_args(source_argv[1:])
    if replayed is None:
        return None

    argv = (*_resolve_cli_executable(argv0), *replayed, "--resume", session_id)
    resolved_cwd = (
        cwd
        if cwd is not None
        else _CAPTURED_CWD
        if _CAPTURED_CWD is not None
        else (request.workspace or Path.cwd())
    ).resolve()
    return ProgramResumeCommand(argv=argv, cwd=str(resolved_cwd))
