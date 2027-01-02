"""Admit a normal host invocation and fence every journaled dispatch."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, nullcontext
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.core.logging.logger import get_logger
from fast_agent.history.turns import is_hc_prompt, is_mcp_events_prompt, is_user_prompt
from fast_agent.session.locking import SessionClosedError
from fast_agent.session.snapshot import capture_context_state, capture_usage_summary
from fast_agent.trace import runtime as trace

from . import application
from .projection import Conflict
from .records import AttemptObserved, Ref
from .runtime import MAX_CHUNKS, MAX_ENTRIES, fence
from .sandbox import SandboxScope, capture_sandbox
from .storage import Paused
from .turn import Turn

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from mcp_types import CallToolResult

    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.session.session_manager import Session, SessionManager

    from .conversation import Objects
    from .local import Snapshot
    from .messages import Stamp
    from .projection import Agent
    from .records import Cursor, Record, Root


class Managed:
    """A turn borrows an existing lease. The owning session controls shutdown."""

    def __init__(self, session: Session, agent: LlmAgent) -> None:
        self.session = session
        self.journal = session.journal
        self.agent = agent
        self.name = agent.name
        self.paused = False
        self.closed = False

    def remember_history(self, captured: Stamp | None = None) -> None:
        # During initial admission use the same capture as the staged baseline.
        history = self.agent.message_history
        self.length = len(history)
        self.digest = (
            captured if captured is not None else self.session._message_checks.capture(history)
        )
        self.sandbox = self._sandbox_stamp()

    def remember_append(self) -> None:
        """Only valid in the same synchronous span as a successful matches_prefix."""
        self.remember_history(
            self.session._message_checks.extend(
                self.digest, self.length, self.agent.message_history
            )
        )

    def matches_prefix(self, history: list[PromptMessageExtended]) -> bool:
        return self.length <= len(history) and self.session._message_checks.matches(
            self.digest, history[: self.length]
        )

    def _sandbox_stamp(self) -> object:
        if isinstance(self.agent, McpAgent):
            store = self.agent.ptc_store
            return store, store.revision if store else None, self.agent.ptc_bindings
        return None

    def changed(self) -> bool:
        history = self.agent.message_history
        return (
            len(history) != self.length
            or not self.matches_prefix(history)
            or self._sandbox_stamp() != self.sandbox
        )

    @property
    def snapshot(self) -> Snapshot:
        return self.journal.snapshot

    @property
    def history(self) -> Agent:
        return self.journal.view.agents[self.name]

    @property
    def cursor(self) -> Cursor:
        return self.journal.view.cursor(self.name)

    def capture(
        self,
        revision: str,
        messages: tuple[Ref, ...],
        objects: Objects,
        *,
        archives: tuple[Ref, ...] | None = None,
    ) -> Root:
        scope = SandboxScope(
            self.session.manager.workspace_dir,
            self.session.directory,
            self.name,
            self.cursor.instance,
            revision,
        )
        capture = capture_sandbox(
            self.agent.ptc_store if isinstance(self.agent, McpAgent) else None,
            self.agent.ptc_bindings if isinstance(self.agent, McpAgent) else None,
            objects.put,
        )
        sandbox = capture.bind(scope, objects.put)
        if sandbox.registry == "unavailable":
            assert capture.functions is not None
            self.session._journal_unsealed[self.name] = (revision, capture.functions)
        if archives is None:
            archives = self.history.head().root.archives
        return sandbox.model_copy(update={"messages": messages, "archives": archives})

    def check_dispatch(self) -> None:
        from fast_agent.session.session_manager import HandleState

        if self.closed or self.session.state is not HandleState.OPEN:
            raise SessionClosedError(self.session.session_id)
        self.journal.check_dispatch()

    def check_revision(self) -> None:
        self.check_dispatch()
        head = self.history.head().root
        if (
            len(head.messages) + len(head.archives) + 8 > MAX_CHUNKS
            or len(head.values) > MAX_ENTRIES
        ):
            raise ValueError("journal revision exceeds the local index limit")

    async def publish(
        self,
        events: tuple[Record, ...],
        objects: Objects,
        *,
        prompt: PromptMessageExtended | None = None,
    ) -> None:
        session, journal = self.session, self.journal
        before = self.cursor
        operation = uuid4().hex
        capture = trace.journal_capture(compacted=False)
        # Publish the display summary with the receipt. Otherwise every metered
        # tool-loop step gets a second, profile-only commit from the save hook.
        # Capture on the agent task, never in the writer thread.
        analysis = None
        if any(isinstance(e, AttemptObserved) and e.usage is not None for e in events):
            try:
                registry = self.agent.agent_registry
                analysis = (
                    capture_usage_summary(self.agent, agent_registry=registry),
                    capture_context_state(self.agent, agent_registry=registry),
                )
            except Exception:
                # Advisory metadata must never prevent an actual receipt being saved.
                get_logger(__name__).warning("Could not refresh the session usage preview")

        def commit() -> None:
            from fast_agent.session.session_manager import _first_user_preview, _last_user_prompt

            with session._commit_lock:
                if not session._gate.can_commit():
                    raise SessionClosedError(session.session_id)
                if self.cursor != before:
                    raise Conflict("conversation changed before dispatch")
                saved = application.profile(journal.snapshot)
                saved.continuation.active_agent = self.name
                if analysis is not None:
                    saved.analysis.usage_summary, saved.analysis.context_state = analysis
                if prompt is not None:
                    saved.metadata.first_user_preview = (
                        saved.metadata.first_user_preview or _first_user_preview([prompt])
                    )
                    saved.metadata.last_user_prompt = _last_user_prompt([prompt])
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

        async def apply() -> None:
            self.paused = True
            await asyncio.to_thread(commit)
            if self.history.head().root.registry == "unavailable":
                raise Paused(
                    "helper sealing failed; restore key access and run /history fix before closing"
                )
            self.paused = False
            if capture is not None:
                trace.journal_commit(
                    before,
                    self.cursor,
                    operation=operation,
                    capture=capture,
                    prompt=prompt,
                    attempts=tuple(
                        event
                        for event in events
                        if isinstance(event, AttemptObserved)
                        and event.observation == 1
                        and event.child is None
                    ),
                )

        await fence(apply())


@asynccontextmanager
async def admitted(
    agent: LlmAgent,
    manager: SessionManager,
    messages: list[PromptMessageExtended],
    completed: dict[str, CallToolResult],
    *,
    direct: bool,
) -> AsyncGenerator[Turn]:
    """Keep ordinary hooks, tool routing, queued input and cancellation semantics."""
    acp = agent.context.acp if agent.context else None
    if acp is not None:
        if not acp.session_id:
            raise Conflict("ACP conversation does not own a session")
        session = manager.get_owned_session(acp.session_id)
        if session is None:
            # A standalone ACP adapter can bind a fresh manager before the
            # first prompt. Never fall back to another tab or replace a root.
            session = manager.create_session_with_id(
                acp.session_id,
                metadata={"agent_name": agent.name, "cwd": acp.session_cwd},
                activate=not manager.retain_multiple or manager.current_session is None,
                require_new=True,
            )
    else:
        session = manager.current_session or manager.create_session(
            metadata={"agent_name": agent.name}
        )
    if session._journal_moving or agent.name in session._journal_turns:
        raise Conflict("conversation is busy")
    session.enter_auxiliary_write()
    session._journal_turns.add(agent.name)
    live = None
    try:
        live = Managed(session, agent)
        if agent.name in live.journal.view.agents:
            previous = live.history.head()
            if previous.in_progress or previous.root.registry == "unavailable":
                raise Conflict("run /history fix before continuing this interrupted turn")
        if not await session.save_history(agent, checkpoint=True, _journal_base=live):
            raise SessionClosedError(session.session_id)
        head = live.history.head()
        if head.in_progress:
            raise Conflict("repair the interrupted turn before continuing")
        root = head.parent is None and live.history.source is None and not head.root.messages
        turn = Turn(live, completed)
        turn.background = not any(
            is_user_prompt(m) and not (is_hc_prompt(m) or is_mcp_events_prompt(m)) for m in messages
        )
        store = agent.ptc_store if isinstance(agent, McpAgent) else None
        with (
            trace.journal_invocation(live.cursor, root=root),
            turn.attempts.capture(),
            store.limit_entries(MAX_ENTRIES) if store is not None else nullcontext(),
        ):
            try:
                if direct:
                    await turn.before(None, messages)
                yield turn
                if direct:
                    history = agent.message_history
                    if not history:
                        raise ValueError("inference did not append to the admitted history")
                    await turn.response(None, history[-1])
            except (Exception, asyncio.CancelledError, KeyboardInterrupt) as exc:
                if not live.paused and live.history.head().in_progress:
                    cancelled = isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
                    await fence(turn.interrupt("cancelled" if cancelled else "failed"))
                raise
            if live.history.head().in_progress:
                await fence(turn.interrupt("failed"))
            elif live.changed():
                # Hooks may trim or replace history after the final response.
                # Preserve that edit without inventing a new prompt or charge.
                if not await session.save_history(agent, checkpoint=True, _journal_base=live):
                    raise SessionClosedError(session.session_id)
    finally:
        if live is not None:
            live.closed = True
        session._journal_turns.remove(agent.name)
        session.exit_auxiliary_write()
