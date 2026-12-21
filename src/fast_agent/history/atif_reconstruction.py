"""Verified, sequence-based recovery of compacted ATIF history.

Archives are snapshots, not additive event logs. Only a checkpoint's linked
snapshot (or one uniquely verified legacy snapshot) is expanded. Current and
previous session snapshots must never be unioned to recover a trajectory.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from mcp_types import CallToolResult, TextContent

from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL, FAST_AGENT_PROCESS_POLL_FOLD
from fast_agent.history.turns import is_user_prompt
from fast_agent.llm.compaction_support import CompactionStrategy
from fast_agent.mcp.tool_result_metadata import (
    ProcessPreviewResult,
    tool_result_metadata_for_comparison,
)
from fast_agent.ptc.transcript import SandboxResult
from fast_agent.types import PromptMessageExtended

if TYPE_CHECKING:
    from collections.abc import Callable

COMPACTION_BOUNDARY = "fast-agent-atif-compaction-boundary"
COPIED_CONTEXT = "fast-agent-atif-copied-context"
_EXPORT_MARKERS = (COMPACTION_BOUNDARY, COPIED_CONTEXT)


class HistoryReconstructionError(ValueError):
    """A complete audit history cannot be established from the available evidence."""


class HistoryArchiveUnavailableError(HistoryReconstructionError):
    """An unarchived checkpoint can be resumed but not fully reconstructed."""


def _metadata(message: PromptMessageExtended, channel: str) -> dict[str, object] | None:
    blocks = (message.channels or {}).get(channel)
    if blocks is None:
        return None
    if len(blocks) != 1 or not isinstance(blocks[0], TextContent):
        raise HistoryReconstructionError("Malformed compaction metadata")
    try:
        value = json.loads(blocks[0].text)
    except ValueError:
        raise HistoryReconstructionError("Malformed compaction metadata") from None
    if not isinstance(value, dict):
        raise HistoryReconstructionError("Malformed compaction metadata")
    return value


def _count(metadata: dict[str, object], key: str) -> int:
    value = metadata.get(key)
    if type(value) is not int or value < 0:
        raise HistoryReconstructionError("Invalid compaction boundary count")
    return value


def _load_archive(
    path: Path, expected_digest: str | None
) -> tuple[list[PromptMessageExtended], bytes]:
    # The permissive general history loader can silently skip malformed messages.
    # Audit recovery must validate every message instead.
    try:
        if not path.is_file():
            raise HistoryReconstructionError("Compaction archive missing or not a regular file")
        data = path.read_bytes()
        if expected_digest is not None and hashlib.sha256(data).hexdigest() != expected_digest:
            raise HistoryReconstructionError("Compaction archive digest mismatch")
        payload = json.loads(data)
        if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
            raise ValueError
        messages = [PromptMessageExtended.model_validate(item) for item in payload["messages"]]
        return messages, data
    except HistoryReconstructionError:
        raise
    except (OSError, ValueError):
        raise HistoryReconstructionError("Unreadable or malformed compaction archive") from None


def _comparison_result(result: CallToolResult) -> object:
    """Project only the in-process representations lost on a history round trip."""
    if type(result) not in (CallToolResult, SandboxResult, ProcessPreviewResult):
        return result
    # Pydantic iteration keeps nested objects and extra fields, unlike downcasting
    # or serializing the whole result. Only the sandbox display state is excluded.
    fields = dict(result)
    if type(result) is SandboxResult:
        fields.pop("transcript")
        fields.pop("section_lengths")
    fields["meta"] = tool_result_metadata_for_comparison(result)
    return fields


def _same_message(left: PromptMessageExtended, right: PromptMessageExtended) -> bool:
    a, b = left.tool_results, right.tool_results
    if not a or not b:
        return left == right
    # Hold tool_results constant for normal message equality; verify each result below.
    return (
        a.keys() == b.keys()
        and left.model_copy(update={"tool_results": b}) == right
        and all(_comparison_result(a[key]) == _comparison_result(b[key]) for key in a)
    )


def _same_sequence(left: list[PromptMessageExtended], right: list[PromptMessageExtended]) -> bool:
    return len(left) == len(right) and all(
        _same_message(a, b) for a, b in zip(left, right, strict=True)
    )


def has_context_step(message: PromptMessageExtended) -> bool:
    """Results attach to requests, but sibling message content has its own step."""
    return not message.tool_results or bool(message.content)


def reconstruct_history(
    history: list[PromptMessageExtended],
    session_dir: Path | None,
    agent_name: str,
    *,
    on_verified_archive: Callable[[str, bytes], None] | None = None,
    _lineage: frozenset[Path] = frozenset(),
) -> list[PromptMessageExtended]:
    """Restore originals once, followed by an explicit model-context boundary.

    A retained tail has already executed when compaction occurs: it stays in its
    original position, before the boundary, not replayed after the summary.
    A fork may stage the exact verified bytes of each selected archive as we
    descend; the chain is only complete when reconstruction succeeds.
    """
    checkpoints = [
        (index, metadata)
        for index, message in enumerate(history)
        if (metadata := _metadata(message, FAST_AGENT_COMPACTION_CHANNEL)) is not None
    ]
    if not checkpoints:
        return list(history)
    if len(checkpoints) != 1:
        raise HistoryReconstructionError("Ambiguous compaction checkpoints")
    index, metadata = checkpoints[0]
    if not all(message.is_template for message in history[:index]):
        raise HistoryReconstructionError("Compaction checkpoint has a non-template prefix")
    if session_dir is None:
        raise HistoryReconstructionError("Full export requires compaction archives")
    compacted = _count(metadata, "messages_compacted")
    if compacted == 0:
        raise HistoryReconstructionError("Empty compaction boundary")
    archive_name = metadata.get("archive_file")
    linked = "archive_file" in metadata
    if linked:
        if archive_name is None and metadata.get("archive_sha256") is None:
            raise HistoryArchiveUnavailableError("Compaction archive unavailable or invalid")
        if not isinstance(archive_name, str) or Path(archive_name).name != archive_name:
            raise HistoryReconstructionError("Compaction archive unavailable or invalid")
        candidates = [session_dir / archive_name]
    else:
        safe_agent = "".join(c if c.isalnum() or c in "-_" else "_" for c in agent_name)
        candidates = sorted(session_dir.glob(f"compacted_*_{safe_agent}.json"))

    # A mid-turn tail also keeps that turn's prompt, which stays in the compacted region too.
    prompt_count = (
        _count(metadata, "retained_prompt_messages")
        if "retained_prompt_messages" in metadata
        else 0
    )
    prompt_index = _count(metadata, "retained_prompt_index") if prompt_count else 0

    prompt_indices = range(prompt_index, prompt_index + prompt_count)
    tail_start = index + compacted
    if prompt_count and (prompt_index < index or prompt_indices.stop > tail_start):
        raise HistoryReconstructionError("Compaction retained prompt outside compacted region")

    match: tuple[Path, list[PromptMessageExtended], list[int], bytes] | None = None
    for path in candidates:
        if path.is_symlink() or path.resolve().parent != session_dir.resolve():
            raise HistoryReconstructionError("Compaction archive escapes session directory")
        digest = metadata.get("archive_sha256") if linked else None
        if linked and (not isinstance(digest, str) or not digest):
            raise HistoryReconstructionError("Compaction archive digest unavailable")
        archived, data = _load_archive(path, digest if isinstance(digest, str) else None)
        if linked:
            if _count(metadata, "template_messages") != index:
                raise HistoryReconstructionError("Compaction template boundary mismatch")
        tail_count = len(archived) - tail_start
        if tail_count < 0:
            continue
        retained_indices = [*prompt_indices, *range(tail_start, len(archived))]
        retained = [archived[i] for i in retained_indices]
        if linked and _count(metadata, "retained_messages") != len(retained):
            raise HistoryReconstructionError("Compaction retained boundary mismatch")
        if not _same_sequence(archived[:index], history[:index]):
            continue
        if not _same_sequence(retained, history[index + 1 : index + 1 + len(retained)]):
            continue
        if not linked:
            # Legacy archives have no identity. Require positive sequence evidence,
            # timestamped originals, and proximity to the checkpoint's archive time.
            # Summary-only legacy histories cannot establish this contract.
            try:
                stamp = datetime.strptime(path.name[10:25], "%Y%m%d-%H%M%S")
                checkpoint_time = datetime.fromisoformat(str(metadata["compacted_at"]))
                delta = (_utc(checkpoint_time) - stamp.replace(tzinfo=timezone.utc)).total_seconds()
            except (KeyError, ValueError):
                continue
            if not tail_count or not 0 <= delta < 5:
                continue
            if any(
                message.timestamp is None
                and FAST_AGENT_COMPACTION_CHANNEL not in (message.channels or {})
                for message in archived
            ):
                continue
            if any(
                message.timestamp is not None and _utc(message.timestamp) > _utc(checkpoint_time)
                for message in archived
            ):
                continue
        if match is not None:
            raise HistoryReconstructionError("Conflicting or ambiguous compaction archive")
        match = (path, archived, retained_indices, data)
    if match is None:
        if not linked:
            raise HistoryArchiveUnavailableError("No matching legacy compaction archive")
        raise HistoryReconstructionError("Compaction archive does not match checkpoint")
    path, archived, retained_indices, data = match
    if not all(is_user_prompt(archived[i]) for i in prompt_indices):
        raise HistoryReconstructionError("Compaction retained prompt is not user input")
    retained_count = len(retained_indices)
    resolved_path = path.resolve()
    if resolved_path in _lineage:
        raise HistoryReconstructionError("Cyclic compaction archive lineage")
    if on_verified_archive is not None:
        on_verified_archive(path.name, data)
    del match, data  # Don't retain the raw bytes down the entire recursive chain.
    original = reconstruct_history(
        archived,
        session_dir,
        agent_name,
        on_verified_archive=on_verified_archive,
        _lineage=_lineage | {resolved_path},
    )
    boundary = history[index].model_copy(deep=True)
    try:
        compacted_at = datetime.fromisoformat(str(metadata["compacted_at"]))
    except (KeyError, ValueError):
        raise HistoryReconstructionError("Invalid compaction timestamp") from None
    boundary.timestamp = compacted_at
    summary_call = {
        key: metadata[key] for key in ("summary_request", "summary_response") if key in metadata
    }
    # "summary" is fast-agent's own summary; others are provider-native checkpoints.
    strategy = metadata.get("strategy", CompactionStrategy.SUMMARY.value)
    if not isinstance(strategy, str) or not strategy:
        raise HistoryReconstructionError("Malformed compaction metadata")
    trigger = metadata.get("trigger")
    if trigger is not None and not isinstance(trigger, str):
        raise HistoryReconstructionError("Malformed compaction metadata")
    # Project verified archive positions into the previous model context. The
    # summary sees the entire prefix, including any prompt also kept verbatim.
    step_indices: dict[int, int] = {}
    for i, message in enumerate(archived):
        if has_context_step(message):
            step_indices[i] = len(step_indices)
    retained_step_indices = [
        step_indices[i] for i in [*range(index), *retained_indices] if i in step_indices
    ]
    boundary.channels = {
        COMPACTION_BOUNDARY: [
            TextContent(
                type="text",
                text=json.dumps(
                    {
                        "type": "compaction",
                        "strategy": strategy,
                        "boundary": "replace",
                        "scope": "previous_model_context",
                        "template_messages": index,
                        "compacted_messages": compacted,
                        "retained_messages": retained_count,
                        "retained_step_indices": retained_step_indices,
                        "summary_input_step_count": sum(i < tail_start for i in step_indices),
                        "replacement_order": [
                            "system_prompt",
                            "templates",
                            "summary",
                            "retained_tail",
                        ],
                        "archive_verified": True,
                        "summary_usage": "recorded" if summary_call else "unavailable",
                        **({"trigger": trigger} if trigger else {}),
                        **({"summary_call": summary_call} if summary_call else {}),
                    }
                ),
            )
        ]
    }
    retained = history[index + 1 : index + 1 + retained_count]
    # Under an ATIF "replace" boundary only later steps are model-visible, so the
    # context that survives compaction is re-emitted as copied context.
    copies = [
        *(_copied_context(message, "template", compacted_at) for message in history[:index]),
        *(_copied_context(message, "retained_tail", compacted_at) for message in retained),
    ]
    return original + [boundary, *copies] + history[index + 1 + retained_count :]


def _copied_context(
    message: PromptMessageExtended, role: str, timestamp: datetime
) -> PromptMessageExtended:
    copy = message.model_copy(deep=True)
    channels = {
        name: blocks
        for name, blocks in (copy.channels or {}).items()
        # The copy is the model-visible form: a nested summary is plain user text,
        # and a poll fold is its folded prompt rather than another audit expansion.
        if name not in (FAST_AGENT_COMPACTION_CHANNEL, FAST_AGENT_PROCESS_POLL_FOLD)
    }
    channels[COPIED_CONTEXT] = [TextContent(type="text", text=json.dumps({"role": role}))]
    copy.channels = channels
    copy.timestamp = timestamp
    return copy


def is_export_marker(message: PromptMessageExtended) -> bool:
    """Whether a message is a reconstruction artifact rather than an original."""
    channels = message.channels or {}
    return any(marker in channels for marker in _EXPORT_MARKERS)


def reconcile_transient(
    history: list[PromptMessageExtended],
    transient: list[PromptMessageExtended],
    *,
    overlap_history: list[PromptMessageExtended] | None = None,
    allow_missing_input_timestamps: bool = False,
) -> list[PromptMessageExtended]:
    """Join a final turn using a unique sequence alignment, never a set union.

    Live raw user inputs (including tool results) may lack the timestamps attached
    to their persisted copies. All other fields and every known timestamp must agree.
    """
    if not history:
        return list(transient)
    if not transient:
        return list(history)
    originals = [
        message
        for message in (history if overlap_history is None else overlap_history)
        if not is_export_marker(message)
    ]

    def matches_transient(
        original: PromptMessageExtended, candidate: PromptMessageExtended
    ) -> bool:
        if (
            allow_missing_input_timestamps
            and candidate.role == "user"
            and candidate.timestamp is None
        ):
            candidate = candidate.model_copy(update={"timestamp": original.timestamp})
        return _same_message(original, candidate)

    # Include containment: a persisted final turn needs no second copy.
    matches = [
        start
        for start in range(len(originals))
        if all(
            matches_transient(original, candidate)
            for original, candidate in zip(
                originals[start : start + len(transient)], transient, strict=False
            )
        )
    ]
    if len(matches) != 1:
        raise HistoryReconstructionError("Transient turn has no unique history overlap")
    overlap = min(len(transient), len(originals) - matches[0])
    additions = transient[overlap:]
    if not additions:
        return list(history)
    # A transient turn can retain evidence completed before a post-turn summary
    # that the persisted archive did not capture. Keep trailing context boundaries
    # (and their copied context) at their observed times instead of moving that
    # evidence after compaction.
    split = len(history)
    while split and is_export_marker(history[split - 1]):
        split -= 1
    trailing = history[split:]
    result = list(history[:split])
    for message in additions:
        if trailing:
            if message.timestamp is None:
                raise HistoryReconstructionError("Transient boundary placement lacks a timestamp")
            while trailing:
                boundary = trailing[0]
                if boundary.timestamp is None:
                    raise HistoryReconstructionError("Compaction boundary lacks a timestamp")
                if _utc(message.timestamp) < _utc(boundary.timestamp):
                    break
                result.append(trailing.pop(0))
        result.append(message)
    return result + trailing


def _utc(timestamp: datetime) -> datetime:
    return timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp
