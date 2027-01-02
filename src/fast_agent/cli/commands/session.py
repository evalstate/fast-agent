"""Persisted session maintenance commands."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer

from fast_agent.cli.command_support import ensure_context_object
from fast_agent.cli.commands.journal import _command as _journal_command
from fast_agent.cli.commands.journal import app as journal_app
from fast_agent.cli.home_helpers import resolve_home_option
from fast_agent.session import SessionManager
from fast_agent.session.locking import SessionCheckpointBusyError

app = typer.Typer(
    help="Maintain persisted sessions.",
    add_completion=False,
)
app.add_typer(journal_app, name="journal")


@app.callback()
def session() -> None:
    """Maintain persisted sessions."""


@app.command()
def migrate(
    ctx: typer.Context,
    apply: bool = typer.Option(
        False, "--apply", help="Copy eligible sessions instead of previewing."
    ),
) -> None:
    """Preview copying closed, single-agent v4–8 checkpoints to v9 on POSIX.

    Copies verified history, linked archives, sandbox state and safe display
    metadata, not live connections or runtime configuration. Keeps public IDs
    and leaves originals unchanged. Never overwrites a v9 ID or recreates a
    previously migrated session. Use session journal import for a separate
    copy or to select one agent explicitly.
    """
    from fast_agent.session.journal.bulk import migrate_sessions

    async def run(home: Path, workspace: Path) -> None:
        copied = skipped = 0
        verb = "Copied" if apply else "Would copy"
        typer.echo(
            "Migration keeps supported model and PTC startup hints when available. "
            "It does not restore saved agent instructions, sampling settings (such as temperature), "
            "shell settings, tool permissions, credentials, or endpoint configuration. "
            "Other model query options are omitted."
        )
        async for result in migrate_sessions(home, workspace=workspace, apply=apply):
            if result.skipped:
                skipped += 1
                typer.echo(f"Skipped {result.session_id!r}: {result.skipped}")
            else:
                copied += 1
                typer.echo(f"{verb} {result.session_id}")
        typer.echo(f"{verb} {copied}; skipped {skipped}. Originals unchanged.")
        if not apply:
            typer.echo("Preview only. Run fast-agent session migrate --apply to copy.")

    with _journal_command(ctx) as host:
        asyncio.run(run(host.home, host.workspace))


@app.command()
def prune(
    ctx: typer.Context,
    empty: bool = typer.Option(
        False,
        "--empty",
        help="Remove sessions containing only disposable startup metadata.",
    ),
) -> None:
    """Remove disposable persisted sessions."""
    if not empty:
        typer.echo("Specify what to prune with --empty.", err=True)
        raise typer.Exit(2)

    home_value = ensure_context_object(ctx).get("home")
    home = home_value if isinstance(home_value, Path) else None
    manager = SessionManager(
        home_override=resolve_home_option(ctx, home),
        surface="maintenance",
    )
    try:
        result = manager.prune_empty_sessions_result()
    finally:
        manager.close()
    removed = result.removed
    noun = "session" if removed == 1 else "sessions"
    typer.echo(f"Removed {removed} empty {noun}.")
    if result.busy:
        typer.echo(f"Skipped {len(result.busy)} active sessions.", err=True)


@app.command("fork")
def fork_session(
    ctx: typer.Context,
    session_id: str = typer.Argument(help="Persisted source session ID or list number."),
    title: str | None = typer.Option(None, "--title", help="Title for the forked session."),
) -> None:
    """Fork the latest committed checkpoint of a persisted session."""
    home_value = ensure_context_object(ctx).get("home")
    home = home_value if isinstance(home_value, Path) else None
    manager = SessionManager(
        home_override=resolve_home_option(ctx, home),
        surface="maintenance",
    )
    try:
        forked = manager.fork_session(session_id, title=title)
        if forked is None:
            typer.echo(f"Session not found: {session_id}", err=True)
            raise typer.Exit(1)
        typer.echo(f"Forked session {session_id} as {forked.session_id}.")
    except SessionCheckpointBusyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    finally:
        manager.close()
