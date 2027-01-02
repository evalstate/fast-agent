"""Compaction on a regular, leased v9 session, including nested tool-loop summaries."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from fast_agent.core.turn_scope import managed_turn
from fast_agent.session.locking import SessionClosedError
from fast_agent.session.snapshot import PtcBindingsProvider, PtcStoreProvider, SessionAgentSnapshot
from fast_agent.trace import runtime as trace

from . import application
from .attempts import Attempts
from .conversation import Objects, started
from .messages import decode_messages, encode_messages, pending_calls
from .pressure import is_disk_pressure
from .projection import Conflict
from .records import AttemptObserved, Batch, Initialized, Ref, Revised
from .runtime import MAX_CHUNKS, MAX_ENTRIES, fence
from .sandbox import SandboxScope, capture_sandbox

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

    from fast_agent.history.compaction import CompactableAgent
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.session.session_manager import Session

    from .records import Record, Root


class Summary:
    """Admit the side call separately. Only a successful replacement can move the tip."""

    def __init__(
        self, session: Session, agent: CompactableAgent, before: list[PromptMessageExtended]
    ) -> None:
        journal = session.journal
        if journal is None or session.manager.get_owned_session(session) is not session:
            raise Conflict("compaction requires an owned journal")
        self.session = session
        self.journal = journal
        self.agent = agent
        self.name = agent.name
        self.before = before
        view = journal.view
        self.cursor = view.cursor(self.name) if self.name in view.agents else None
        self.objects = Objects()
        self.sandbox = capture_sandbox(
            agent.ptc_store if isinstance(agent, PtcStoreProvider) else None,
            agent.ptc_bindings if isinstance(agent, PtcBindingsProvider) else None,
            self.objects.put,
        )
        self.messages = encode_messages(before, self.objects.put)
        self.attempts = Attempts(self)

    def _root(
        self, revision: str, messages: tuple[Ref, ...], archives: tuple[Ref, ...], objects: Objects
    ) -> Root:
        scope = SandboxScope(
            self.session.manager.workspace_dir,
            self.session.directory,
            self.name,
            self.journal.view.instance,
            revision,
        )
        root = self.sandbox.bind(scope, objects.put)
        if root.registry == "unavailable":
            raise ValueError("cannot authenticate session helpers")
        return root.model_copy(update={"messages": messages, "archives": archives})

    async def publish(
        self,
        events: tuple[Record, ...],
        objects: Objects,
        *,
        install: Callable[[], None] | None = None,
    ) -> None:
        """Fence cancellation across the acknowledgement and matching live install."""
        session, journal = self.session, self.journal
        before = self.cursor
        operation = uuid4().hex

        def commit() -> None:
            from fast_agent.session.session_manager import _first_user_preview, _last_user_prompt

            with session._commit_lock:
                if not session._gate.can_commit():
                    raise SessionClosedError(session.session_id)
                if before is not None and journal.view.cursor(self.name) != before:
                    raise Conflict("conversation changed during compaction")
                saved = application.profile(journal.snapshot)
                saved.continuation.agents.setdefault(
                    self.name, SessionAgentSnapshot()
                ).journal = True
                saved.continuation.active_agent = self.name
                if before is None:
                    saved.metadata.first_user_preview = (
                        saved.metadata.first_user_preview or _first_user_preview(self.before)
                    )
                    saved.metadata.last_user_prompt = _last_user_prompt(self.before)
                saved.last_activity = datetime.now(UTC)
                application.publish(
                    journal,
                    saved,
                    events,
                    objects,
                    operation=operation,
                )
                session._snapshot = saved
                session._last_save_prompt = saved.metadata.last_user_prompt
                self.cursor = journal.view.cursor(self.name)

        async def apply() -> None:
            await asyncio.to_thread(commit)
            if install is not None:
                try:
                    install()
                except BaseException:
                    session.abort()
                    raise
            if capture := trace.journal_capture(compacted=install is not None):
                assert self.cursor is not None
                trace.journal_commit(
                    before or self.cursor,
                    self.cursor,
                    operation=operation,
                    capture=capture,
                    attempts=tuple(
                        e for e in events if isinstance(e, AttemptObserved) and e.observation == 1
                    ),
                )

        await fence(apply())

    async def admit(self) -> None:
        view = self.journal.view
        events: list[Record] = []
        objects = Objects()
        cursor = self.cursor
        if cursor is None:
            revision = uuid4().hex
            objects.data.update(self.objects.data)
            root = self._root(revision, self.messages, (), objects)
            initial = Initialized(
                agent=self.name, revision=revision, root=root, pending=pending_calls(self.before)
            )
            events.append(initial)
            cursor = view.apply(Batch(instance=view.instance, events=(initial,))).cursor(self.name)
        else:
            root = view.root(self.name)
            if root.registry == "unavailable":
                raise Conflict("cannot compact without verified helpers")
        if (
            len(root.archives) + 2 * max(len(root.messages), len(self.messages)) + 8 > MAX_CHUNKS
            or len(self.sandbox.root.values) > MAX_ENTRIES
        ):
            raise ValueError("compacted revision exceeds the local index limit")
        events.append(self.attempts.begin(started(cursor)))
        await self.publish(tuple(events), objects)

    async def observe(self) -> None:
        """A failed or cancelled side call can incur spend even without a context edit."""
        request = self.attempts.request
        if request is not None and request.attempt in self.journal.view.attempts:
            objects = Objects()
            if events := self.attempts.finish(objects):
                await self.publish(events, objects)

    async def compact(
        self,
        after: list[PromptMessageExtended],
        *,
        reactive: bool,
        install: Callable[[], None],
    ) -> None:
        # Record spend before attempting a replacement that might be rejected.
        await self.observe()
        cursor = self.cursor
        assert cursor is not None
        if encode_messages(self.agent.message_history, Ref.of) != self.messages:
            raise Conflict("live history changed during compaction")
        snapshot = self.journal.snapshot
        head = snapshot.view.agents[self.name].revisions[cursor.tip]
        parent = head.root
        events: list[Record] = []
        objects = Objects()
        # Preserve sandbox payloads across new revision-specific helper seals.
        for ref in self.sandbox.root.references():
            objects.data[ref] = self.objects.data[ref]
        if parent.messages != self.messages:
            # Typed roots can have different chunk boundaries. A reactive retry
            # can also have a durable input not yet appended by the decorator.
            def archived() -> list[PromptMessageExtended]:
                with snapshot.reader() as read:
                    return decode_messages(head.root.messages, read)

            saved = await asyncio.to_thread(archived)
            count = len(self.before)
            same_prefix = encode_messages(saved[:count], Ref.of) == self.messages
            if head.in_progress and reactive:
                if not same_prefix:
                    raise Conflict("reactive compaction cannot identify the admitted input")
                after = after + saved[count:]
            elif not same_prefix or len(saved) != count:
                if head.pending or pending_calls(self.before):
                    raise Conflict("compaction would lose a pending tool batch")
                # Capture unsaved context edits as the exact archive parent,
                # in the same publication as their successful replacement.
                objects.data.update(self.objects.data)
                revision = uuid4().hex
                parent = self._root(revision, self.messages, parent.archives, objects)
                events.append(
                    Revised(
                        cursor=cursor,
                        revision=revision,
                        turn=head.turn,
                        cause="checkpoint" if head.in_progress else "edit",
                        root=parent,
                    )
                )
                cursor = cursor.model_copy(update={"tip": revision})
        if pending_calls(after) != head.pending:
            raise Conflict("compaction would change a pending tool batch")
        revision = uuid4().hex
        root = self._root(
            revision,
            encode_messages(after, objects.put),
            parent.archives + parent.messages,
            objects,
        )
        events.append(
            Revised(
                cursor=cursor,
                revision=revision,
                turn=head.turn,
                cause="compact",
                pending=head.pending,
                root=root,
            )
        )
        await self.publish(tuple(events), objects, install=install)


@asynccontextmanager
async def summarize(
    session: Session, agent: CompactableAgent, before: list[PromptMessageExtended]
) -> AsyncGenerator[Summary]:
    turn = managed_turn(agent)
    if session._journal_moving or (turn is None and agent.name in session._journal_turns):
        raise Conflict("conversation is busy")
    if turn is not None and turn.live.snapshot.path != session.directory:
        raise Conflict("conversation belongs to another session")
    summary = Summary(session, agent, before)
    if turn is None:
        if (
            summary.cursor is not None
            and summary.journal.view.agents[agent.name].head().in_progress
        ):
            raise Conflict("interrupted conversation requires repair before compaction")
        session.enter_auxiliary_write()
        session._journal_turns.add(agent.name)
    try:
        # Join the save FIFO before dispatch. The admitted operation's auxiliary
        # lease lets observations and publication finish even during clean drain.
        if not await session._gate.enter_save():
            raise SessionClosedError(session.session_id)
        try:
            await summary.admit()
        finally:
            session._gate.exit_save()
        with summary.attempts.capture():
            try:
                yield summary
            except BaseException as exc:
                if not is_disk_pressure(exc):
                    await summary.observe()
                raise
            else:
                await summary.observe()
    finally:
        if turn is None:
            session._journal_turns.remove(agent.name)
            session.exit_auxiliary_write()
