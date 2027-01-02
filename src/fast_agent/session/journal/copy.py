"""Independent baselines. No new session ever borrows another directory's objects."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from uuid import uuid4

from . import retention, wire
from .conversation import Objects, observed, started
from .messages import encode_messages, pending_calls
from .projection import Projection
from .records import Batch, Initialized, SnapshotSource
from .runtime import MAX_CHUNKS, MAX_ENTRIES, fence, owned
from .sandbox import SandboxScope, decode_sandbox, encode_sandbox

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    from .catalog import Pinned
    from .legacy import Baseline
    from .records import AttemptObserved, SnapshotBootstrap
    from .runtime import LocalSession
    from .sandbox import SandboxImage


def _initial(
    target: wire.Manifest,
    init: Initialized,
    objects: Objects,
    attempts: tuple[AttemptObserved, ...] = (),
) -> tuple[Batch, tuple[bytes, ...]]:
    root = init.root
    if len(root.values) > MAX_ENTRIES or len(root.messages) + len(root.archives) + 8 > MAX_CHUNKS:
        raise ValueError("snapshot exceeds the local index limit")
    batch = Batch(instance=target.instance, events=(init, *attempts))
    # Check the exact envelope, including imported usage, before creating a session.
    wire.encode(target, uuid4().hex, batch)
    return batch, tuple(objects.data.values())


def _scope(home: Path, target: wire.Manifest, workspace: Path, name: str) -> SandboxScope:
    path = home.resolve() / "sessions-v9" / target.session_id
    return SandboxScope(workspace, path, name, target.instance, uuid4().hex)


def _usage_history(
    messages: list[PromptMessageExtended],
) -> Iterator[PromptMessageExtended]:
    """Meter removed polls in place, without installing or exporting their messages."""
    from mcp_types import TextContent

    from fast_agent.constants import FAST_AGENT_PROCESS_POLL_FOLD
    from fast_agent.history.process_poll_fold_audit import ProcessPollFoldAudit
    from fast_agent.history.process_poll_folding import fold_managed_process_poll_history

    from .legacy import _document

    def without_audit(message: PromptMessageExtended) -> PromptMessageExtended:
        channels = dict(message.channels or {})
        del channels[FAST_AGENT_PROCESS_POLL_FOLD]
        return message.model_copy(update={"channels": channels or None})

    start = 0
    for index, message in enumerate(messages):
        blocks = (message.channels or {}).get(FAST_AGENT_PROCESS_POLL_FOLD)
        if blocks is None:
            continue
        if len(blocks) != 1 or not isinstance(blocks[0], TextContent):
            raise ValueError("invalid process poll fold")
        metadata = _document(blocks[0].text.encode())
        if "audit" not in metadata:
            continue  # An old aggregate is not a source of individual attempts.
        audit = ProcessPollFoldAudit.model_validate(metadata["audit"], extra="forbid")
        rows = [m for pair in audit.exchanges for m in (pair.request, pair.result)]
        if any(FAST_AGENT_PROCESS_POLL_FOLD in (m.channels or {}) for m in rows):
            raise ValueError("nested process poll fold")

        # A matching call ID is insufficient. Re-fold the inert pairs and require
        # the exact visible suffix, including the summary but not rewrite metadata
        # (a cumulative fold can have gone through several intermediate rewrites).
        folded = fold_managed_process_poll_history(rows[:-1], rows[-1])
        # Older writers could stamp the retained tool observation *after*
        # freezing its audit. Fill only an absent timestamp; a conflict fails.
        if folded is not None and message.timestamp is not None:
            folded.tool_message.ensure_timestamp(at=message.timestamp)
        first = index + 1 - 2 * len(audit.retained_exchanges)
        if (
            folded is None
            or first < start
            or folded.metadata["polls_folded"] != len(audit.removed_exchanges)
            or folded.metadata["polls_retained"] != len(audit.retained_exchanges)
            or folded.history != messages[first:index]
            or without_audit(folded.tool_message) != without_audit(message)
        ):
            raise ValueError("process poll audit does not match the saved history")
        yield from messages[start:first]
        for pair in audit.removed_exchanges:
            yield pair.request
        yield from messages[first : index + 1]
        start = index + 1
    yield from messages[start:]


def _prepare_observed(
    target: wire.Manifest,
    scope: SandboxScope,
    baseline: Baseline,
    usage_messages: list[PromptMessageExtended],
    *,
    source_id: str | None = None,
    bootstrap: SnapshotBootstrap | None = None,
) -> tuple[SandboxImage, tuple[Batch, tuple[bytes, ...]]]:
    """Preflight a data-only copy or an already authenticated, locked source."""
    from fast_agent.constants import FAST_AGENT_SYNTHETIC_FINAL_CHANNEL
    from fast_agent.mcp.prompts.prompt_load import usage_reports_from_message

    objects = Objects()
    if (
        source_id is None
        and baseline.store is not None
        and baseline.store.function_state is not None
    ):
        raise ValueError("cannot authorize helpers from a snapshot copy")
    sandbox = encode_sandbox(baseline.store, baseline.bindings, scope, objects.put)
    image = decode_sandbox(
        sandbox, scope, objects.data.__getitem__, output_index=sandbox.output_index
    )
    messages = encode_messages(baseline.messages, objects.put)
    archives = tuple(
        ref for history in baseline.archives for ref in encode_messages(history, objects.put)
    )
    init = Initialized(
        agent=scope.agent,
        revision=scope.revision,
        root=sandbox.model_copy(update={"messages": messages, "archives": archives}),
        source=SnapshotSource(
            version=baseline.version,
            stripped_helpers=baseline.stripped,
            session_id=source_id,
            bootstrap=bootstrap,
            visible_only=baseline.visible_only,
        ),
        pending=pending_calls(baseline.messages),
    )
    view = Projection(target.instance).apply(Batch(instance=target.instance, events=(init,)))
    known = (
        turn
        for message in _usage_history(usage_messages)
        if FAST_AGENT_SYNTHETIC_FINAL_CHANNEL not in (message.channels or {})
        for report in usage_reports_from_message(message)
        for turn in report.provider_attempts
    )
    attempts = observed(started(view.cursor(scope.agent)), known, objects)
    return image, _initial(target, init, objects, attempts)


async def prepare(
    home: Path, target: wire.Manifest, workspace: Path, agent: McpAgent, baseline: Baseline | None
) -> tuple[Batch, tuple[bytes, ...]]:
    scope = _scope(home, target, workspace, agent.name)
    if baseline is None:
        objects = Objects()
        root = encode_sandbox(agent.ptc_store, agent.ptc_bindings, scope, objects.put)
        return _initial(
            target, Initialized(agent=agent.name, revision=scope.revision, root=root), objects
        )

    image, request = await asyncio.to_thread(
        _prepare_observed, target, scope, baseline, baseline.messages
    )
    image.check_policy(agent)
    return request


async def fork(
    pinned: Pinned,
    home: Path,
    *,
    workspace: Path,
    live: LocalSession | None = None,
    packed: bool = False,
) -> str:
    """Copy only the pinned selection, even if its owner is currently advancing."""
    source = pinned.cursor
    snapshot = pinned.snapshot
    head = pinned.history.head()
    root = head.root
    floor = pinned.history.output_index
    target = wire.Manifest.empty(uuid4().hex, workspace=workspace, packed=packed)
    scope = _scope(home, target, workspace, pinned.name)
    original = SandboxScope(workspace, snapshot.path, pinned.name, source.instance, source.tip)

    def copy_objects():
        # An external snapshot wasn't necessarily installed by this process.
        if live is None:
            pinned.messages()
        objects = Objects()
        with snapshot.reader() as read:
            image = decode_sandbox(root, original, read, output_index=floor)
            for ref in set(root.messages + root.archives):
                objects.put(read(ref))
        sandbox = encode_sandbox(image.store, image.bindings, scope, objects.put)
        if sandbox.registry == "unavailable":
            raise ValueError("cannot seal a fork of these helpers")
        init = Initialized(
            agent=scope.agent,
            revision=scope.revision,
            source=source,
            interrupted=head.in_progress,
            pending=head.pending,
            root=sandbox.model_copy(update={"messages": root.messages, "archives": root.archives}),
        )
        return image, _initial(target, init, objects)

    # A pinned prefix may span several object groups. Release the source
    # before taking the destination lease, even if the live owner appends.
    def pinned_copy():
        with retention.reading(snapshot.path):
            return copy_objects()

    image, request = await asyncio.to_thread(pinned_copy)
    if live is not None:
        image.check_policy(live.agent)

    async def publish() -> str:
        async with owned(home, target) as child:
            # Even a lost acknowledgement can leave a published child. Give
            # the caller a lookup key before crossing that boundary.
            if live is not None:
                live.last_fork_id = child.session_id
            await child.commit(*request)
            return child.session_id

    return await fence(publish())
