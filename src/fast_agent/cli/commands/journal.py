"""Store-scoped v9 journal commands."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from fast_agent.cli.command_support import ensure_context_object
from fast_agent.constants import CONTROL_MESSAGE_SAVE_HISTORY, DEFAULT_HOME_DIR
from fast_agent.session.journal.host import JournalHost

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from fast_agent.session.journal.local import Snapshot
    from fast_agent.session.journal.maintenance import Report, Summary
    from fast_agent.session.journal.runtime import LocalSession

app = typer.Typer(
    help="Local v9 sessions on POSIX storage. Maintenance requires an exact ID.",
    add_completion=False,
    no_args_is_help=True,
)


def _show(text: str, *, err: bool = False) -> None:
    typer.echo("".join(c if c.isprintable() or c in "\n\t" else "�" for c in text), err=err)


@contextmanager
def _command(
    ctx: typer.Context, model: str = "passthrough", *, packed: bool = False
) -> Generator[JournalHost]:
    from pydantic import ValidationError

    from fast_agent.session.journal.retention import Busy
    from fast_agent.session.locking import SessionBusyError, SessionCheckpointBusyError

    options = ensure_context_object(ctx)
    workspace = options.get("workspace") or Path.cwd()
    home = options.get("home") or os.environ.get("FAST_AGENT_HOME") or workspace / DEFAULT_HOME_DIR
    try:
        yield JournalHost(Path(home), workspace, model, packed=packed)
        return
    except typer.Abort:
        raise
    except (SessionBusyError, SessionCheckpointBusyError, Busy):
        reason = "session is busy"
    except FileNotFoundError:
        reason = "session or required file not found"
    except FileExistsError:
        reason = "destination already exists"
    except ValidationError:
        reason = "invalid identifier or document"
    except (ValueError, NotImplementedError) as exc:
        reason = str(exc).replace("data_only=True", "--data-only")
    except Exception as exc:
        # Do not dump provider errors, stored payloads, config or credentials.
        reason = type(exc).__name__
    typer.echo(f"Journal error: {reason}", err=True)
    raise typer.Exit(1)


@app.command("list")
def sessions(ctx: typer.Context) -> None:
    """List dedicated single-agent journals; use export --list for application sessions."""
    with _command(ctx) as host:
        index = host.list_sessions()
        for manifest in index.sessions:
            typer.echo(f"{manifest.session_id}  {manifest.updated.isoformat()}")
        if index.unreadable:
            typer.echo(f"Unreadable manifests: {len(index.unreadable)}", err=True)


@app.command()
def show(
    ctx: typer.Context, session_id: str, branch: str | None = typer.Option(None, "--branch")
) -> None:
    """Show a committed transcript without acquiring its lease or selecting a branch."""
    with _command(ctx) as host:
        target = host.read(session_id)
        messages = target.messages(branch)
        _show(f"Session {target.session_id} · {target.name} · {branch or target.cursor.branch}")
        if title := target.snapshot.view.title:
            _show(title)
        for message in messages:
            _show(f"{message.role}: {message.all_text() or '[non-text]'}")


@app.command()
def branches(ctx: typer.Context, session_id: str) -> None:
    """Preview branches without loading agent state."""
    from fast_agent.session.journal.commands import format_preview

    with _command(ctx) as host:
        for preview in host.read(session_id).branches():
            _show(format_preview(preview))


_Yes = Annotated[bool, typer.Option("--yes", "-y", help="Apply without prompting.")]
_DryRun = Annotated[bool, typer.Option("--dry-run", help="Preview changes without applying them.")]
_Json = Annotated[bool, typer.Option("--json", help="Print a machine-readable report.")]


def _maintenance_snapshot(host: JournalHost, session_id: str) -> Snapshot:
    from fast_agent.session.journal import application

    # The full application also uses human-readable IDs, not only J4 UUIDs.
    sid = application.SESSION_ID.validate_python(session_id, strict=True)
    if sid == "latest":
        raise ValueError("maintenance requires an exact session ID, not latest")
    path = host.home / "sessions-v9" / sid
    if path.resolve(strict=True) != path:
        raise ValueError("expected a canonical journal path")
    return application.read_snapshot(path, workspace=host.workspace)


def _summary_text(summary: Summary) -> str:
    lines = [f"Sequence {summary.sequence} · {summary.retained} retained bytes"]
    for branch in summary.branches:
        lines.append(
            f"  {'*' if branch.selected else ' '} {branch.agent!r} / {branch.branch}: "
            f"{branch.turns} restorable turns · oldest restorable turn ID: {branch.oldest or 'none'}"
        )
    return "\n".join(lines)


def _report_text(report: Report) -> str:
    sweep = report.reclaimed
    action = "Dry run: would reclaim" if report.dry_run else "Reclaimed"
    return (
        f"Before: {_summary_text(report.before)}\nAfter: {_summary_text(report.after)}\n"
        f"{action} {sweep.files} {'file' if sweep.files == 1 else 'files'} ({sweep.bytes} logical bytes)."
    )


@app.command()
def stats(ctx: typer.Context, session_id: str, json_output: _Json = False) -> None:
    """Show retained bytes and each branch's rewind range, even during a live session."""
    from fast_agent.session.journal.maintenance import summarize

    with _command(ctx) as host:
        summary = summarize(_maintenance_snapshot(host, session_id))
        _show(json.dumps(asdict(summary)) if json_output else _summary_text(summary))


def _maintain(
    ctx: typer.Context,
    session_id: str,
    action: str,
    *,
    yes: bool,
    dry_run: bool,
    json_output: bool,
    agent: str | None = None,
    drop_branch: str | None = None,
    keep_turns: int | None = None,
    sweep_only: bool = False,
) -> None:
    from fast_agent.session.journal.maintenance import maintain

    with _command(ctx) as host:
        # Never hold ownership while prompting. Both passes must see this exact manifest.
        run = partial(
            maintain,
            host.home,
            session_id,
            workspace=host.workspace,
            expected=_maintenance_snapshot(host, session_id).manifest,
            agent=agent,
            drop_branch=drop_branch,
            keep_turns=keep_turns,
            gc_only=sweep_only,
        )
        if not yes and not dry_run:
            if not sys.stdin.isatty():
                raise ValueError("non-interactive maintenance requires --yes or --dry-run")
            _show(_report_text(run(dry_run=True)), err=True)
            typer.echo(
                "This is not secure erasure. Separate forks, exports and traces survive.",
                err=True,
            )
            scope = f" for agent {agent!r}" if agent is not None else ""
            if not typer.confirm(
                f"{action}{scope} in session {session_id}?", default=False, err=True
            ):
                raise typer.Abort()
        report = run(dry_run=dry_run)
        _show(json.dumps(asdict(report)) if json_output else _report_text(report))


@app.command()
def repair(
    ctx: typer.Context,
    session_id: str,
    agent: Annotated[str, typer.Option("--agent", help="Exact name of the interrupted agent.")],
    yes: _Yes = False,
) -> None:
    """Close an interrupted turn without re-running the model or tools."""
    from fast_agent.session.journal.repair import repair as close_turn

    with _command(ctx) as host:
        snapshot = _maintenance_snapshot(host, session_id)
        history = snapshot.view.agents.get(agent)
        if history is None or not history.head().in_progress:
            raise ValueError("no interrupted turn for this agent")
        count = len(history.head().pending)
        if not yes:
            if not sys.stdin.isatty():
                raise ValueError("non-interactive repair requires --yes")
            _show(
                f"{count} tool outcome(s) unknown. Check external effects before retrying.",
                err=True,
            )
            if not typer.confirm(
                f"Close interrupted turn for {agent!r} in {session_id}?", default=False, err=True
            ):
                raise typer.Abort()
        close_turn(host.home, host.workspace, snapshot.manifest, agent)
        _show(f"Closed interrupted turn; {count} unknown tool outcome(s). No work was retried.")


@app.command()
def gc(
    ctx: typer.Context,
    session_id: str,
    sweep_only: bool = typer.Option(
        False, "--sweep-only", help="Only collect unreachable files, e.g. after a crash."
    ),
    yes: _Yes = False,
    dry_run: _DryRun = False,
    json_output: _Json = False,
) -> None:
    """Publish a fresh baseline and collect garbage, keeping all branches and rewind history."""
    _maintain(
        ctx,
        session_id,
        "Sweep unreachable files" if sweep_only else "Rebase and collect garbage",
        sweep_only=sweep_only,
        yes=yes,
        dry_run=dry_run,
        json_output=json_output,
    )


@app.command()
def purge(
    ctx: typer.Context,
    session_id: str,
    keep_turns: int = typer.Option(
        0,
        "--keep-turns",
        ge=0,
        help="Keep recent rewind targets per branch. Shared history can retain more.",
    ),
    agent: str | None = typer.Option(None, "--agent", help="Limit the purge to one agent."),
    yes: _Yes = False,
    dry_run: _DryRun = False,
    json_output: _Json = False,
) -> None:
    """Remove older rewind history, not current conversations, forks, exports or traces."""
    _maintain(
        ctx,
        session_id,
        f"Purge rewind history (keep {keep_turns} turns per branch)",
        agent=agent,
        keep_turns=keep_turns,
        yes=yes,
        dry_run=dry_run,
        json_output=json_output,
    )


@app.command("drop-branch")
def drop_branch(
    ctx: typer.Context,
    session_id: str,
    branch: str,
    agent: str | None = typer.Option(None, "--agent", help="Required for multi-agent sessions."),
    yes: _Yes = False,
    dry_run: _DryRun = False,
    json_output: _Json = False,
) -> None:
    """Remove one unselected branch and collect its unshared history."""
    _maintain(
        ctx,
        session_id,
        f"Drop branch {branch!r}",
        agent=agent,
        drop_branch=branch,
        yes=yes,
        dry_run=dry_run,
        json_output=json_output,
    )


@app.command()
def fork(
    ctx: typer.Context,
    session_id: str,
    packed: bool = typer.Option(False, "--pack", help="Create a packed journal (Python 3.14+)."),
) -> None:
    """Copy the last committed selection to an independent new session."""
    with _command(ctx, packed=packed) as host:
        typer.echo(asyncio.run(host.fork(session_id)))


def _import_hint(ctx: typer.Context, host: JournalHost, sid: str) -> str:
    from fast_agent.session.session_manager import SessionManager, display_session_name

    manager = SessionManager(cwd=host.workspace, home_override=host.home, session_format=9)
    label = display_session_name(sid)
    if manager.resolve_session_name(label) != sid:
        label = sid
    options = ensure_context_object(ctx)
    args = ["fast-agent"]
    if options.get("workspace"):
        args.extend(["--workspace", str(host.workspace)])
    if options.get("explicit_home"):
        args.extend(["--home", str(host.home)])
    args.extend(["--resume", label])
    prefix = (
        "FAST_AGENT_SESSION_FORMAT=9 "
        if os.getenv("FAST_AGENT_SESSION_FORMAT", "").strip() == "8"
        else ""
    )
    return f"Imported v9 session {label}. Resume with:\n  {prefix}{shlex.join(args)}"


def _start_import(ctx: typer.Context, host: JournalHost, sid: str, instance: str) -> None:
    """Hand off to the regular go command, pinned to the just-published journal."""
    from fast_agent.cli.commands import go

    command = typer.main.get_command(go.app)
    args = ["--home", str(host.home), "--resume", f"journal-v9/{instance}/{sid}"]
    previous = os.environ.get("FAST_AGENT_SESSION_FORMAT")
    try:
        # A journal import explicitly targets v9 even from a v8 shell.
        os.environ["FAST_AGENT_SESSION_FORMAT"] = "9"
        with command.make_context("go", args, parent=ctx.find_root()) as run:
            command.invoke(run)
    finally:
        if previous is None:
            os.environ.pop("FAST_AGENT_SESSION_FORMAT", None)
        else:
            os.environ["FAST_AGENT_SESSION_FORMAT"] = previous


def _legacy_id(home: Path, selector: str) -> str:
    """Expand a unique v8 display label only for the explicit import command."""
    from fast_agent.session.session_manager import SESSION_ID_LENGTH, SESSION_ID_PATTERN

    if len(selector) != SESSION_ID_LENGTH or not SESSION_ID_PATTERN.fullmatch(selector):
        return selector
    root = home / "sessions"
    if root.is_symlink() or not root.is_dir() or (root / selector).exists(follow_symlinks=False):
        return selector
    matches = [
        path.name
        for path in root.iterdir()
        if path.name.endswith(f"-{selector}") and SESSION_ID_PATTERN.fullmatch(path.name)
    ]
    if len(matches) > 1:
        raise ValueError("ambiguous v8 session label; use the full session ID")
    return matches[0] if matches else selector


@app.command("import")
def import_legacy(
    ctx: typer.Context,
    session_id: str,
    start: bool | None = typer.Option(
        None, "--start/--no-start", help="Start regular chat after import. Prompts in a terminal."
    ),
    source_home: Path | None = typer.Option(None, "--source-home"),
    packed: bool = typer.Option(False, "--pack", help="Create a packed journal (Python 3.14+)."),
    name: str | None = typer.Option(None, "--name", help="Select one agent by exact name."),
    data_only: bool = typer.Option(False, "--data-only", help="Explicitly discard saved helpers."),
    visible_only: bool = typer.Option(
        False, "--visible-only", help="Omit linked compaction archives and their usage."
    ),
) -> None:
    """Copy a closed v4–8 session by ID or short label. The original stays unchanged."""
    from fast_agent.session.journal.migrate import import_checkpoint

    with _command(ctx) as host:
        manifest = asyncio.run(
            import_checkpoint(
                host.home,
                _legacy_id(source_home or host.home, session_id),
                workspace=host.workspace,
                source_home=source_home,
                packed=packed,
                name=name,
                data_only=data_only,
                visible_only=visible_only,
            )
        )
        if visible_only:
            typer.echo("Visible context only; archived history and usage not imported.", err=True)
        if not sys.stdout.isatty() and not start:
            # Preserve the pipe contract: one full ID, no prompts or decoration.
            typer.echo(manifest.session_id)
            return
        _show(_import_hint(ctx, host, manifest.session_id), err=True)

    if start is None and sys.stdin.isatty():
        start = typer.confirm("Start this session now?", default=True, err=True)
    if start:
        _start_import(ctx, host, manifest.session_id, manifest.instance)


@app.command()
def export(
    ctx: typer.Context,
    session_id: str,
    output: Path = typer.Option(..., "--output", "-o"),
    format: str = typer.Option("atif", "--format", help="atif or codex"),
    branch: str | None = typer.Option(None, "--branch"),
) -> None:
    """Export one saved lineage (not a live ATIF v2 recording) to a new file."""
    from fast_agent.session.journal.export import export_saved

    with _command(ctx) as host:
        if format not in ("atif", "codex"):
            raise ValueError("expected atif or codex")
        result = export_saved(host.read(session_id), output, format=format, branch=branch)
        typer.echo(f"Exported {result.record_count} records")


def _check_scripted_turn(live: LocalSession) -> None:
    # The runner can return partial text even after recording a failure.
    # Use the committed outcome rather than reclassifying provider stop reasons.
    cause = live.history.head().cause
    if cause in ("failed", "cancelled"):
        raise ValueError(f"model turn {cause}")


async def _interact(live: LocalSession, messages: list[str]) -> None:
    from fast_agent.llm.internal.passthrough import PassthroughLLM
    from fast_agent.session.journal.commands import dispatch

    llm = live.agent.llm
    assert llm is not None
    # Model specs can carry private endpoint options. Only identify the provider.
    provider = (
        "offline passthrough" if isinstance(llm, PassthroughLLM) else llm.provider.display_name
    )
    _show(f"Session {live.session_id} · journal v9 · {live.cursor.branch} · {provider}")
    if live.history.head().in_progress:
        typer.echo("Interrupted turn: use /repair to close without repeating work.", err=True)
    if not messages and sys.stdin.isatty() and sys.stdout.isatty():
        from fast_agent.ui.live.journal import run_live

        await run_live(live)
        return
    inputs: Iterable[str] = messages or sys.stdin
    for line in inputs:
        if not line.strip():
            continue
        if line.strip().casefold() in {"/exit", "/quit"}:
            break
        reply = await dispatch(live, line.rstrip("\r\n"))
        if reply.response is not None:
            _check_scripted_turn(live)
        _show(reply.text)
        if reply.draft is not None:
            _show(f"Unsent draft: {reply.draft}")


async def _chat(
    host: JournalHost,
    resume: str | None,
    name: str,
    messages: list[str],
    atif: Path | None,
    *,
    hc: bool,
    recover: bool,
) -> None:
    from fast_agent.session.journal import terminal
    from fast_agent.trace.runtime import capture_run

    identity = None
    expected = None
    if recover and resume is not None:
        raise ValueError("choose --resume or --recover")
    if atif is not None and atif.parent.resolve().is_relative_to(host.home / "sessions-v9"):
        raise ValueError("record outside the journal store")
    if hc or recover:
        from fast_agent.integrations.hc_children import hc_environment, read_hc_core_id

        env = hc_environment()
        if env is None or not (core := await asyncio.to_thread(read_hc_core_id)):
            raise ValueError("no current hc terminal")
        identity = core, env.terminal_id
        if recover:
            expected = await asyncio.to_thread(terminal.interrupted, host.home, *identity)
            if expected is None:
                raise ValueError("no interrupted journal for this terminal")
            resume = expected.session_id
    async with (
        capture_run(atif),
        host.session(
            resume, name=name, expected_cursor=expected.cursor if expected else None
        ) as live,
    ):
        with terminal.bind(live, *identity, expected=expected) if identity else nullcontext():
            await _interact(live, messages)


@app.command()
def chat(
    ctx: typer.Context,
    resume: str | None = typer.Option(None, "--resume", help="Exact journal ID or latest."),
    model: str = typer.Option("passthrough", "--model", help="Explicit model; offline by default."),
    name: str = typer.Option("agent", "--name", help="Agent name for new sessions."),
    message: list[str] = typer.Option(None, "--message", "-m", help="Repeat for scripted inputs."),
    atif: Path | None = typer.Option(None, "--atif", help="New live recording: *.atif.jsonl."),
    packed: bool = typer.Option(False, "--pack", help="Create a packed journal (Python 3.14+)."),
    hc: bool = typer.Option(False, "--hc", help="Bind to this hc terminal until clean exit."),
    recover: bool = typer.Option(
        False, "--recover", help="Resume this hc terminal’s interruption."
    ),
) -> None:
    """Start or resume local chat. TTY uses Live; scripts use -m or one line per input.

    A failed or cancelled turn stops the script. Earlier inputs remain committed.
    """
    with _command(ctx, model, packed=packed) as host:
        if packed and (resume is not None or recover):
            raise ValueError("--pack applies to new journals only")
        asyncio.run(_chat(host, resume, name, message, atif, hc=hc, recover=recover))


async def _child(
    host: JournalHost, session_id: str, resume: str | None, message: str, *, park: bool
) -> None:
    from fast_agent.session.journal import children

    async with (
        host.session(session_id) as parent,
        children.child(parent, model=host.model, session_id=resume) as worker,
    ):
        typer.echo(f"Child {worker.session_id}")
        try:
            response = await worker.send(message)
        finally:
            await children.collect(parent, worker.session_id)
        _check_scripted_turn(worker)
        _show(response.all_text() or "[non-text]")
        if park:
            delivery = await children.collect(parent, worker.session_id, completion=worker.cursor)
            typer.echo(f"Parked {delivery}")


@app.command()
def child(
    ctx: typer.Context,
    session_id: str,
    message: str = typer.Option(..., "--message", "-m"),
    resume: str | None = typer.Option(None, "--resume", help="Exact linked child ID."),
    model: str = typer.Option("passthrough", "--model"),
    park: bool = typer.Option(False, "--park", help="Park the completed text reply on its origin."),
) -> None:
    """Run one typed prompt in an independent child and collect its spend."""
    with _command(ctx, model) as host:
        if not message.strip() or message.startswith(CONTROL_MESSAGE_SAVE_HISTORY):
            raise ValueError("expected a typed child prompt")
        asyncio.run(_child(host, session_id, resume, message, park=park))


@app.command()
def collect(ctx: typer.Context, session_id: str, child_id: str) -> None:
    """Reconcile incurred child usage without sending any input."""
    from fast_agent.session.journal import children

    async def reconcile(host: JournalHost) -> None:
        async with host.session(session_id) as parent:
            await children.collect(parent, child_id)

    with _command(ctx) as host:
        asyncio.run(reconcile(host))


@app.command()
def acp(
    ctx: typer.Context,
    exclusive: bool = typer.Option(
        False, "--exclusive-v9", help="Confirm exclusive v9 ID routing."
    ),
    model: str = typer.Option("passthrough", "--model"),
) -> None:
    """Serve ACP over stdio only for an exclusively routed v9 namespace."""
    with _command(ctx, model) as host:
        if not exclusive:
            raise ValueError("requires --exclusive-v9 and exclusive journal-v9/ routing")
        from fast_agent.acp.server.journal import run_server

        asyncio.run(run_server(host, exclusive=exclusive))
