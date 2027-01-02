"""Local terminal inspection of saved PTC declarations. No model or sandbox calls."""

from __future__ import annotations

import asyncio
import difflib
import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from fast_agent.commands.command_catalog import command_usage_lines
from fast_agent.commands.results import CommandOutcome
from fast_agent.utils.text import sanitize_display_text

if TYPE_CHECKING:
    from fast_agent.commands.context import CommandContext
    from fast_agent.ptc.helper_history import (
        HelperEvent,
        HelperHistory,
        HelperRevision,
        HelperSummary,
    )


def _listing(history: HelperHistory, *, session_helpers: bool = False) -> str:
    items = history.summaries()
    if not items:
        if session_helpers:
            return (
                "No session helpers for this agent. "
                "Define one with @persist or save a literal def or async def with store()."
            )
        return "No stored helpers for this agent. Save a literal def or async def with store()."
    lines = [f"Session helpers · {len(items)}"]
    for item in items:
        lines.append(f"  {item.signature}  @{item.revision[:10]}")
        usage = f" · {item.usage}" if item.native else ""
        lines.append(f"    {item.provenance} · {item.status}{usage}")
    if history.truncated:
        lines.append("Some older entries have expired.")
    if any(item.saved_in is None for item in items):
        lines.append("Restored source is inspectable. Store the literal again for checked reloads.")
    if any(not item.native for item in items):
        lines.append("Reloads count checked loads in later cells, not function calls.")
    if any(item.native for item in items):
        lines.append("Native calls count body entries. Later cells exclude the defining cell.")
    lines.extend(
        [
            "/helpers show <name> · log [name] · diff <name> · export [name]",
            "Use name@revision to select a particular version.",
        ]
    )
    return "\n".join(lines)


def format_helper_log(
    history: HelperHistory,
    target: HelperSummary | None = None,
    *,
    pin_revision: bool = False,
) -> str:
    events = history.events
    if target is not None:
        events = tuple(
            event
            for event in events
            if event.native == target.native
            and event.key == target.key
            and (not pin_revision or event.revision == target.revision)
        )
    lines = ["Helper activity · local sandbox cells"]
    if history.truncated:
        lines.append("Some older entries have expired.")
    if not events:
        lines.append("No activity recorded since start or resume.")
    for event in events:
        model = f" · {event.model}" if event.model else ""
        origin = "native" if event.native else f"key {event.key!r}"
        count = f" ×{event.entries}" if event.entries is not None else ""
        outcome = " · cell failed" if event.cell_ok is False else ""
        lines.append(
            f"  #{event.cell} · {event.action}{count} · {event.ref} · {origin}{model}{outcome}"
        )
    return "\n".join(lines)


def _log(history: HelperHistory, ref: str | None) -> str:
    target = history.resolve(ref).summary if ref else None
    return format_helper_log(history, target, pin_revision=bool(ref and "@" in ref))


def format_helper_diff(
    before: HelperRevision,
    after: HelperRevision,
) -> tuple[str, str | None]:
    lines = difflib.unified_diff(
        before.source.splitlines(),
        after.source.splitlines(),
        fromfile=before.summary.ref,
        tofile=after.summary.ref,
        lineterm="",
    )
    diff = "\n".join(lines)
    if (
        before.summary.native
        and after.summary.native
        and before.source == after.source
        and before.summary.revision != after.summary.revision
    ):
        return (f"{before.summary.ref} → {after.summary.ref}: bindings changed; same source.", None)
    if diff:
        return (diff, "diff")
    return ("No source lines changed.", None)


def _diff(history: HelperHistory, refs: list[str]) -> tuple[str, str | None]:
    after = history.resolve(refs[-1])
    if len(refs) == 2:
        before = history.resolve(refs[0])
    else:
        if after not in history.current():
            raise ValueError("Use /helpers diff <name> or /helpers diff <old-ref> <new-ref>.")
        before = history.previous(after.summary.key, native=after.summary.native)
        if before is None:
            raise ValueError("No previous revision retained for this helper.")
    return format_helper_diff(before, after)


def _write_private(path: Path, text: str) -> None:
    with path.open("xb") as stream:
        path.chmod(0o600)
        stream.write(text.encode())


def _export(revisions: tuple[HelperRevision, ...], events: tuple[HelperEvent, ...]) -> Path:
    """Create a private, host-named snapshot. Never interpret keys or names as paths."""
    root = Path(tempfile.mkdtemp(prefix="fast-agent-helpers-"))
    try:
        for item in revisions:
            folder = root / item.summary.revision
            folder.mkdir(mode=0o700)
            _write_private(folder / "source.py.txt", item.source)
            metadata = asdict(item.summary)
            metadata["status"] = item.summary.status
            if item.summary.native:
                # Native revisions have no store key or checked reload counts.
                for key in ("key", "checked", "reloads"):
                    del metadata[key]
            else:
                for key in ("calls", "reuse_cells", "calls_incomplete"):
                    del metadata[key]
            _write_private(folder / "manifest.json", json.dumps(metadata, indent=2) + "\n")
        selected = {(item.summary.native, item.summary.revision) for item in revisions}
        _write_private(
            root / "events.jsonl",
            "".join(
                json.dumps(asdict(e)) + "\n" for e in events if (e.native, e.revision) in selected
            ),
        )
    except OSError:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def session_helpers_enabled(agent: object, ctx: CommandContext) -> bool:
    active = getattr(agent, "ptc_session_helpers_enabled", None)
    if isinstance(active, bool):
        return active
    config = getattr(getattr(agent, "context", None), "config", None) or ctx.settings
    ptc = getattr(config, "ptc", None)
    return getattr(ptc, "function_persistence", "off") == "session"


async def _inspect(
    history: HelperHistory, action: str, refs: list[str], *, session_helpers: bool = False
) -> tuple[str, str | None]:
    if action == "list" and not refs:
        return (_listing(history, session_helpers=session_helpers), None)
    if action == "show" and len(refs) == 1:
        return (history.resolve(refs[0]).source, "python")
    if action == "log" and len(refs) <= 1:
        return (_log(history, refs[0] if refs else None), None)
    if action == "diff" and 1 <= len(refs) <= 2:
        return _diff(history, refs)
    if action == "export" and len(refs) <= 1:
        revisions = (history.resolve(refs[0]),) if refs else history.current()
        if not revisions:
            raise ValueError(
                "No session helpers to export."
                if session_helpers
                else "No stored helpers to export."
            )
        root = await asyncio.to_thread(_export, revisions, history.events)
        noun = "helper" if len(revisions) == 1 else "helpers"
        return (
            f"Exported {len(revisions)} {noun} to {root}\nPrivate snapshot; source may contain secrets.",
            None,
        )
    raise ValueError("\n".join(command_usage_lines("helpers")))


async def handle_helpers(
    ctx: CommandContext, *, agent_name: str, argument: str | None = None
) -> CommandOutcome:
    outcome = CommandOutcome()
    action, *refs = ((argument or "").strip() or "list").split()
    agent = ctx.agent_provider._agent(agent_name)
    store = getattr(agent, "ptc_store", None)
    language: str | None = None
    try:
        if action in {"help", "-h", "--help", "?"}:
            text = "\n".join(command_usage_lines("helpers"))
        elif store is None:
            text = "Code mode is off for this agent. Enable it with --ptc to use helpers."
        else:
            text, language = await _inspect(
                store.helpers,
                action.casefold(),
                refs,
                session_helpers=session_helpers_enabled(agent, ctx),
            )
    except (ValueError, OSError) as exc:
        outcome.add_message(
            sanitize_display_text(str(exc)),
            channel="warning",
            right_info="helpers",
            agent_name=agent_name,
        )
    else:
        outcome.add_message(
            sanitize_display_text(text),
            verbatim=True,
            language=language,
            right_info="helpers",
            agent_name=agent_name,
        )
    return outcome
