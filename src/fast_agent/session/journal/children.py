"""Independent local children. Only verified ledger observations cross into the parent."""

from __future__ import annotations

import asyncio
import os
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING
from uuid import uuid4

from mcp_types import TextContent

from fast_agent.types import LlmStopReason

from . import inbox, local, wire
from .conversation import Objects, decode_usage
from .host import JournalHost
from .projection import Conflict
from .records import AttemptObserved, Batch, ChildAttempt, ChildObserved, Origin

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from .records import Cursor, Record
    from .runtime import LocalSession


def _home(parent: LocalSession, *, create: bool = False) -> Path:
    path = parent.snapshot.path
    with local.directory(path) as folder:
        if create:
            try:
                os.mkdir("children", mode=0o700, dir_fd=folder)
            except FileExistsError:
                pass
            os.fsync(folder)
        with local.directory("children", parent=folder):
            return path / "children"


def _link(parent: LocalSession, session_id: str) -> ChildObserved:
    link = parent.view.children.get(session_id)
    if link is None:
        raise Conflict("unknown child session")
    return link


def _verify(snapshot: local.Snapshot, link: ChildObserved) -> None:
    if (
        snapshot.manifest.instance != link.instance
        or len(snapshot.chain) < link.through_seq
        or snapshot.chain[link.through_seq - 1].segment.digest != link.segment
    ):
        raise Conflict("child prefix changed")


@asynccontextmanager
async def child(
    parent: LocalSession, *, model: str, session_id: str | None = None, name: str = "agent"
) -> AsyncGenerator[LocalSession]:
    """Register a launch *before* allowing work. A child can outlive the selection."""
    async with AsyncExitStack() as resources:
        with parent._operation():
            link = _link(parent, session_id) if session_id is not None else None
            home = await asyncio.to_thread(_home, parent, create=link is None)
            host = JournalHost(
                home, parent.workspace, model, packed=parent.snapshot.manifest.layout is not None
            )
            live = await resources.enter_async_context(
                host.session(
                    session_id,
                    name=name,
                    expected_instance=link.instance if link else None,
                    _config_home=parent._config_home,
                )
            )
            if link is not None:
                _verify(live.snapshot, link)
            else:
                link = ChildObserved(
                    origin=Origin.at(parent.cursor, uuid4().hex),
                    session_id=live.session_id,
                    instance=live.view.instance,
                    through_seq=live.view.sequence,
                    segment=live.snapshot.chain[-1].segment.digest,
                )
                await parent.publish((link,), Objects())
        live._config_home = parent._config_home
        live._launch = link.origin
        yield live


def _prepare(
    parent: LocalSession, link: ChildObserved, completion: Cursor | None
) -> tuple[tuple[Record, ...], Objects, str | None]:
    target = JournalHost(_home(parent), parent.workspace, "passthrough").read(link.session_id)
    snapshot = target.snapshot
    _verify(snapshot, link)
    events: list[Record] = []
    objects = Objects()
    if snapshot.view.sequence > link.through_seq:
        events.append(
            link.model_copy(
                update={
                    "through_seq": snapshot.view.sequence,
                    "segment": snapshot.chain[-1].segment.digest,
                }
            )
        )
        # The folded ledger includes displaced branches, corrections to earlier
        # attempts, and in-flight admissions of unknown cost. It never shrinks.
        with snapshot.reader() as read:
            for item in snapshot.view.attempts.values():
                source = ChildAttempt(session_id=link.session_id, attempt=item.attempt)
                key = source.key(link.instance)
                event = AttemptObserved(
                    attempt=key,
                    origin=link.origin,
                    child=source,
                    observation=item.observation,
                    usage=item.usage,
                )
                if previous := parent.view.attempts.get(key):
                    if event == previous:
                        continue
                    if (
                        previous.child != source
                        or previous.observation >= item.observation
                        or previous.usage is not None
                        and item.usage is None
                    ):
                        raise Conflict("child receipt changed")
                events.append(event)
                if item.usage is not None:
                    if item.usage not in objects.data:
                        data = read(item.usage)
                        decode_usage(data)
                        objects.put(data)

    delivery = None
    if completion is not None:
        tip = completion.tip
        if completion != target.cursor:
            raise Conflict("expected the current completed child turn")
        # Resealing never changes the messages or creates another completion.
        event = target.history.head()
        while event.cause == "reseal" and event.parent is not None:
            tip = event.parent
            event = target.history.revisions[tip]
        if event.cause != "completed" or target.history.head().root.registry == "unavailable":
            raise Conflict("expected the current completed child turn")
        messages = target.messages()
        if (
            not messages
            or messages[-1].role != "assistant"
            or messages[-1].stop_reason not in (LlmStopReason.END_TURN, LlmStopReason.STOP_SEQUENCE)
            or not all(isinstance(c, TextContent) for c in messages[-1].content)
            or not messages[-1].all_text().strip()
        ):
            raise Conflict("expected a complete text-only child reply")
        delivery = f"{link.session_id}:{tip}"
        if parked := inbox.prepare(parent, link.origin, delivery, messages[-1].all_text(), objects):
            events.append(parked)
    # Reject an unrepresentable observation before handing it to the retry queue.
    if events:
        wire.encode(
            parent.snapshot.manifest,
            uuid4().hex,
            Batch(instance=parent.view.instance, events=tuple(events)),
        )
    return tuple(events), objects, delivery


async def collect(
    parent: LocalSession, session_id: str, *, completion: Cursor | None = None
) -> str | None:
    """Charge a pinned prefix once, optionally parking its exact completed text reply."""
    with parent._operation():
        link = _link(parent, session_id)
        events, objects, delivery = await asyncio.to_thread(_prepare, parent, link, completion)
        if events:
            await parent.publish(events, objects)
        return delivery
