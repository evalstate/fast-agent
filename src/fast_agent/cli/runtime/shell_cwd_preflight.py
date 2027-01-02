"""Shell cwd policy preflight for CLI runtime startup."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from .shell_cwd_policy import (
    can_prompt_for_missing_cwd,
    collect_shell_cwd_issues,
    create_missing_shell_cwd_directories,
    effective_missing_shell_cwd_policy,
    format_shell_cwd_issues,
    resolve_missing_shell_cwd_policy,
)

if TYPE_CHECKING:
    from .run_request import AgentRunRequest


def apply_shell_cwd_policy_preflight(fast: Any, request: AgentRunRequest) -> None:
    from fast_agent.config import Settings

    issues = collect_shell_cwd_issues(
        fast.agents,
        shell_runtime_requested=request.shell_runtime,
        no_shell=request.no_shell,
        cwd=Path.cwd(),
    )
    if not issues:
        return

    settings = fast.app.context.config
    configured_policy = (
        settings.shell_execution.missing_cwd_policy if isinstance(settings, Settings) else None
    )
    resolved_policy = resolve_missing_shell_cwd_policy(
        cli_override=request.missing_shell_cwd_policy,
        configured_policy=configured_policy,
    )
    can_prompt = can_prompt_for_missing_cwd(
        mode=request.mode,
        execution_mode=request.execution_mode or "repl",
        stdin_is_tty=sys.stdin.isatty(),
        tty_device_available=False,
    ) and any(issue.kind == "missing" for issue in issues)
    policy = effective_missing_shell_cwd_policy(resolved_policy, can_prompt=can_prompt)
    message = format_shell_cwd_policy_message(policy=policy, lines=format_shell_cwd_issues(issues))

    if policy == "warn":
        emit_startup_notice(request, message, warning=True)
        return
    if policy == "error":
        typer.echo(message, err=True)
        raise typer.Exit(1)
    if policy == "ask" and not _confirm_creation(message):
        return

    creation_result = create_missing_shell_cwd_directories(issues)
    if creation_result.created_paths:
        created_lines = [
            "Created missing shell cwd directories:",
            *[f" - {path}" for path in creation_result.created_paths],
        ]
        emit_startup_notice(request, "\n".join(created_lines))

    if creation_result.errors:
        error_lines = ["Failed to create one or more shell cwd directories:"]
        error_lines.extend(f" - {item.path}: {item.message}" for item in creation_result.errors)
        typer.echo("\n".join(error_lines), err=True)
        raise typer.Exit(1)

    remaining_issues = collect_shell_cwd_issues(
        fast.agents,
        shell_runtime_requested=request.shell_runtime,
        no_shell=request.no_shell,
        cwd=Path.cwd(),
    )
    if remaining_issues:
        typer.echo(
            format_shell_cwd_policy_message(
                policy="error",
                lines=format_shell_cwd_issues(remaining_issues),
            ),
            err=True,
        )
        raise typer.Exit(1)


def _confirm_creation(message: str) -> bool:
    from fast_agent.integrations.herdr_lifecycle import herdr_blocked
    from fast_agent.ui.startup_screen import startup_screen

    # The model picker may still be holding the alternate screen. Ask before
    # the workbench or plain REPL takes ownership of stdin.
    screen = startup_screen.get()
    if screen is not None:
        screen.fallback()
    typer.echo(message, err=True)
    with herdr_blocked(kind="question", activate=True):
        return typer.confirm("Create missing shell directories now?", default=False, err=True)


def emit_startup_notice(request: AgentRunRequest, message: str, *, warning: bool = False) -> None:
    if request.mode == "interactive" and request.is_repl:
        from fast_agent.ui.startup_notices import queue_startup_notice, queue_startup_warning

        enqueue = queue_startup_warning if warning else queue_startup_notice
        enqueue(message)
    else:
        typer.echo(message, err=True)


def format_shell_cwd_policy_message(
    *,
    policy: str,
    lines: list[str],
) -> str:
    title = f"Shell cwd policy ({policy}):"
    return "\n".join([title, *lines])


__all__ = [
    "apply_shell_cwd_policy_preflight",
    "format_shell_cwd_policy_message",
]
