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
    from fast_agent.ptc.helper_history import HelperEvent, HelperHistory, HelperRevision


def _listing(history: HelperHistory) -> str:
    items = history.summaries()
    if not items:
        return "No stored helpers for this agent. Save a literal def or async def with store()."
    lines = [f"Session helpers · {len(items)}"]
    for item in items:
        author = f" · {item.author}" if item.author else ""
        lines.append(f"  {item.signature}  @{item.revision[:10]}")
        lines.append(f"    key {item.key!r}{author} · {item.status}")
    if history.truncated:
        lines.append("Some older entries have expired.")
    if any(item.saved_in is None for item in items):
        lines.append("Restored source is inspectable. Store the literal again for checked reloads.")
    lines.extend(
        [
            "Reloads count checked loads in later cells, not function calls.",
            "/helpers show <name> · log [name] · diff <name> · export [name]",
            "Use name@revision to select a particular version.",
        ]
    )
    return "\n".join(lines)


def _log(history: HelperHistory, ref: str | None) -> str:
    events = list(history.events)
    if ref:
        item = history.resolve(ref).summary
        if "@" in ref:
            events = [event for event in events if event.revision == item.revision]
        else:
            events = [event for event in events if event.key == item.key]
    lines = ["Helper activity · local sandbox cells"]
    if history.truncated:
        lines.append("Some older entries have expired.")
    if not events:
        lines.append("No activity recorded since start or resume.")
    for event in events:
        model = f" · {event.model}" if event.model else ""
        lines.append(f"  #{event.cell} · {event.action} · {event.ref} · key {event.key!r}{model}")
    return "\n".join(lines)


def _diff(history: HelperHistory, refs: list[str]) -> str:
    after = history.resolve(refs[-1])
    if len(refs) == 2:
        before = history.resolve(refs[0])
    else:
        if after not in history.current():
            raise ValueError("Use /helpers diff <name> or /helpers diff <old-ref> <new-ref>.")
        before = history.previous(after.summary.key)
        if before is None:
            raise ValueError("No previous revision retained for this helper.")
    lines = difflib.unified_diff(
        before.source.splitlines(),
        after.source.splitlines(),
        fromfile=before.summary.ref,
        tofile=after.summary.ref,
        lineterm="",
    )
    return "\n".join(lines) or "No source lines changed."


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
            _write_private(
                folder / "manifest.json", json.dumps(asdict(item.summary), indent=2) + "\n"
            )
        selected = {item.summary.revision for item in revisions}
        _write_private(
            root / "events.jsonl",
            "".join(json.dumps(asdict(e)) + "\n" for e in events if e.revision in selected),
        )
    except OSError:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


async def _inspect(history: HelperHistory, action: str, refs: list[str]) -> str:
    if action == "list" and not refs:
        return _listing(history)
    if action == "show" and len(refs) == 1:
        return history.resolve(refs[0]).source
    if action == "log" and len(refs) <= 1:
        return _log(history, refs[0] if refs else None)
    if action == "diff" and 1 <= len(refs) <= 2:
        return _diff(history, refs)
    if action == "export" and len(refs) <= 1:
        revisions = (history.resolve(refs[0]),) if refs else history.current()
        if not revisions:
            raise ValueError("No stored helpers to export.")
        root = await asyncio.to_thread(_export, revisions, tuple(history.events))
        noun = "helper" if len(revisions) == 1 else "helpers"
        return f"Exported {len(revisions)} {noun} to {root}\nPrivate snapshot; source may contain secrets."
    raise ValueError("\n".join(command_usage_lines("helpers")))


async def handle_helpers(
    ctx: CommandContext, *, agent_name: str, argument: str | None = None
) -> CommandOutcome:
    outcome = CommandOutcome()
    action, *refs = ((argument or "").strip() or "list").split()
    store = getattr(ctx.agent_provider._agent(agent_name), "ptc_store", None)
    try:
        if action in {"help", "-h", "--help", "?"}:
            text = "\n".join(command_usage_lines("helpers"))
        elif store is None:
            text = "Code mode is off for this agent. Enable it with --ptc to use helpers."
        else:
            text = await _inspect(store.helpers, action.casefold(), refs)
    except (ValueError, OSError) as exc:
        outcome.add_message(
            sanitize_display_text(str(exc)),
            channel="warning",
            right_info="helpers",
            agent_name=agent_name,
        )
    else:
        outcome.add_message(
            sanitize_display_text(text), verbatim=True, right_info="helpers", agent_name=agent_name
        )
    return outcome
