"""Static, single-lineage journal exports. Not a recording or a spend ledger."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from fast_agent.constants import (
    FAST_AGENT_COMPACTION_CHANNEL,
    FAST_AGENT_PROCESS_POLL_FOLD,
    FAST_AGENT_SYNTHETIC_FINAL_CHANNEL,
    FAST_AGENT_USAGE,
)
from fast_agent.history.atif_reconstruction import COMPACTION_BOUNDARY, COPIED_CONTEXT
from fast_agent.session.snapshot import (
    SessionAgentSnapshot,
    SessionContinuationSnapshot,
    SessionSnapshot,
)
from fast_agent.session.trace_export_atif import AtifTraceWriter
from fast_agent.session.trace_export_codex import CodexTraceWriter
from fast_agent.session.trace_export_common import normalize_utc
from fast_agent.session.trace_export_models import ResolvedSessionExport

from . import retention
from .messages import decode_messages, encode_messages
from .records import Ref

if TYPE_CHECKING:
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.session.trace_export_models import ExportFormat, ExportResult

    from .catalog import Pinned


def _matches_repacked_prefix(
    messages: list[PromptMessageExtended], compacted: list[PromptMessageExtended]
) -> bool:
    """A retry may stamp a previously untimed input and repack the last chunk."""
    if len(messages) < len(compacted):
        return False
    prefix = messages[: len(compacted)]
    for index, saved in enumerate(compacted):
        if saved.timestamp is None and prefix[index].timestamp is not None:
            prefix[index] = prefix[index].model_copy(update={"timestamp": None})
    # Compare the full stored messages, including tool order and transcript metadata.
    return encode_messages(prefix, Ref.of) == encode_messages(compacted, Ref.of)


def _dialogue(pinned: Pinned, branch: str | None) -> list[PromptMessageExtended]:
    """Replace compacted context with its actual dialogue, not another model turn."""
    messages = pinned.messages(branch)
    if not any(FAST_AGENT_COMPACTION_CHANNEL in (m.channels or {}) for m in messages):
        return messages

    revision = pinned.history.head(branch)
    chunks = revision.root.messages
    suffixes: list[list[PromptMessageExtended]] = []
    with pinned.snapshot.reader() as read:
        # Never cross an edit, follow the commit log, or infer ancestry from a
        # branch name: a rewind may share revisions made on another branch.
        while revision.parent is not None and revision.cause != "edit":
            parent = pinned.history.revisions[revision.parent]
            if revision.cause == "compact":
                # The entire rewritten context (including retained turns) was
                # already represented by the parent. Keep only later additions.
                rewritten = revision.root.messages
                if not parent.root.messages:
                    break
                repacked = chunks[: len(rewritten)] != rewritten
                compacted = decode_messages(rewritten, read)
                if repacked and not _matches_repacked_prefix(messages, compacted):
                    break
                if not any(FAST_AGENT_COMPACTION_CHANNEL in (m.channels or {}) for m in compacted):
                    break
                suffixes.append(messages[len(compacted) :])
                chunks = parent.root.messages
                messages = decode_messages(chunks, read)
            revision = parent
    for suffix in reversed(suffixes):
        messages.extend(suffix)
    return messages


def _saved_message(message: PromptMessageExtended) -> PromptMessageExtended:
    # Imported and forked baselines may contain a visible summary but no
    # parent revision. Keep its text; never interpret legacy archive pointers,
    # embedded poll histories or prebuilt ATIF markers as journal events.
    channels = dict(message.channels or {})
    if FAST_AGENT_PROCESS_POLL_FOLD in channels:
        # Dropping the audit would report complete usage for just the visible
        # polls. Neither sink can count hidden requests without exporting them.
        raise ValueError("saved journal export cannot account for folded process polls")
    for name in (FAST_AGENT_COMPACTION_CHANNEL, COMPACTION_BOUNDARY, COPIED_CONTEXT):
        channels.pop(name, None)
    if FAST_AGENT_SYNTHETIC_FINAL_CHANNEL in channels:
        channels.pop(FAST_AGENT_USAGE, None)  # Passthrough restates a previous call.
    return message.model_copy(update={"channels": channels or None})


def resolve_saved(pinned: Pinned, branch: str | None = None) -> ResolvedSessionExport:
    """Copy one verified lineage into a path-free envelope for either saved writer."""
    history = [_saved_message(message) for message in _dialogue(pinned, branch)]
    if not history:
        raise ValueError("no journal messages to export")
    # Only the writer's in-memory envelope, never a v8 read. In particular,
    # title, last activity and incurred usage can describe sibling branches.
    created = pinned.snapshot.manifest.created
    snapshot = SessionSnapshot(
        session_id=pinned.session_id,
        created_at=created,
        last_activity=created,
        continuation=SessionContinuationSnapshot(agents={pinned.name: SessionAgentSnapshot()}),
    )
    return ResolvedSessionExport(
        session_id=pinned.session_id,
        agent_name=pinned.name,
        snapshot=snapshot,
        session_dir=None,
        history_path=None,
        history=history,
        message_timestamps=tuple(
            normalize_utc(m.timestamp) if m.timestamp else None for m in history
        ),
    )


def export_saved(
    pinned: Pinned,
    output: Path,
    *,
    format: ExportFormat = "atif",
    branch: str | None = None,
) -> ExportResult:
    """Export an exact saved branch to a new private file without checking it out."""
    if format == "atif":
        writer = AtifTraceWriter()
    elif format == "codex":
        writer = CodexTraceWriter()
    else:
        raise ValueError("expected atif or codex export format")
    folder = output.parent.resolve()
    if folder.is_relative_to(pinned.snapshot.path.parent):
        raise ValueError("export destination must be outside the journal store")
    with retention.reading(pinned.snapshot.path):
        resolved = resolve_saved(pinned, branch)
    # The existing writers replace their destination. Publish their private
    # staged output with POSIX no-replace semantics, even for a symlink or race.
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as stage:
        path = Path(stage) / "trace"
        result = writer.write(resolved, path)
        (folder / output.name).hardlink_to(path)
    return replace(result, output_path=output)
