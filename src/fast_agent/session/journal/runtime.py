"""Opt-in local journal owner. The normal session manager continues to use v8.

Use a fresh, dedicated McpAgent with session_history=False. Do not drive the
agent separately. The owner is the only route to turn, selection and copy work.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.core.turn_scope import isolated_turn
from fast_agent.session.locking import SessionClosedError
from fast_agent.trace import runtime as trace

from . import local, wire
from .conversation import Conversation, Objects, Preview, preview, read_revision, read_spend
from .messages import decode_messages
from .projection import Conflict
from .records import AttemptObserved, Batch, BranchSelected, Revised, Rewind, Titled
from .sandbox import SandboxScope, encode_sandbox
from .storage import Journal, Paused, Stopped

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Coroutine, Generator
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path
    from typing import Any

    from mcp_types import CallToolResult

    from fast_agent.history.compaction import CompactionResult
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    from .legacy import Baseline
    from .projection import Agent, Projection
    from .records import Cursor, Origin, Record, Ref, Root

    type ResumeAgent = Callable[[local.Snapshot], AbstractAsyncContextManager[McpAgent]]


async def fence[T](work: Coroutine[Any, Any, T]) -> T:
    """Delay caller cancellation across admission, acknowledgement and installation."""
    task = asyncio.create_task(work)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except Exception as exc:
            if cancelled is not None:
                raise cancelled from exc
            raise
    if cancelled is not None:
        if not task.cancelled():
            raise cancelled from task.exception()
        raise cancelled
    return task.result()


@asynccontextmanager
async def owned(home: Path, target: str | wire.Manifest) -> AsyncGenerator[Journal]:
    journal = None

    async def acquire() -> None:
        nonlocal journal
        if isinstance(target, str):
            journal = await asyncio.to_thread(Journal.open, home, target)
        else:
            await asyncio.to_thread(home.mkdir, mode=0o700, parents=True, exist_ok=True)
            journal = await asyncio.to_thread(Journal._create_new, home, target)

    try:
        await fence(acquire())
        assert journal is not None
        yield journal
    except BaseException as exc:
        if journal is not None:
            await fence(journal.__aexit__(type(exc), exc, exc.__traceback__))
        raise
    else:
        await fence(journal.aclose())


def _check_local(agent: McpAgent) -> None:
    config = agent.config
    context = agent.context
    if (
        type(agent) is not McpAgent
        or agent.llm is None
        or not config.use_history
        or not agent.llm.get_request_params(None).use_history
        or context is None
        or context.config is None
        or context.config.session_history
        or agent.session_history_persistence_enabled
        or context.acp is not None
        or agent.tool_runner_hooks is not None
        or config.servers
        or config.mcp_connect
        or config.skills
        or config.skill_manifests
        or config.shell
        or config.function_tools
        or config.tool_hooks
        or config.lifecycle_hooks
        or config.human_input
        or config.subagents
        or config.herdr
        or config.image_gen
        or config.harness_tools
        or config.save_trajectory
        or config.trim_tool_history
    ):
        raise ValueError("expected a dedicated local agent with managed session history disabled")
    agg = agent.aggregator
    sources = agent.background_wake.sources
    if (
        agg.server_names
        or agg.provider_server_keys
        or agg.has_tracked_tasks()
        or agg.list_active_event_subscriptions()
        or agg.active_wake_subscriptions()
        or len(sources) != 1
        or sources[0].has_wake_ready()
        or agent.shell_runtime_enabled
        or agent._filesystem_runtime is not None
        or agent._external_runtime is not None
        or agent._execution_tools
        or agent._owned_plugin_tools
    ):
        raise Conflict("active resources are not supported by the local journal")


# Keep the inline revision index well under MAX_SEGMENT even with JSON-escaped
# 200-character keys. Enforce before effects, not while saving a completed cell.
MAX_ENTRIES = 2048
MAX_CHUNKS = 12288


def inspect_session(home: Path, session_id: str) -> tuple[Preview, ...]:
    """Inspect even a helper-blocked tip without authorizing code or opening a lease."""
    view = local.read_session(home, session_id).view
    return tuple(
        preview(view, name, branch) for name, agent in view.agents.items() for branch in agent.tips
    )


# The agent, unlike the directory, lives on one event loop.
_bound: set[int] = set()


@contextmanager
def _claim(agent: McpAgent) -> Generator[None]:
    _check_local(agent)
    store = agent.ptc_store
    usage = agent.usage_accumulator
    bindings = agent.ptc_bindings
    if (
        id(agent) in _bound
        or agent.message_history
        or (store is not None and store.has_state)
        or (usage is not None and usage.turns)
        or bindings.functions
        or bindings.listed
        or bindings.helper_names
    ):
        raise Conflict("a fresh, unowned agent is required")
    _bound.add(id(agent))
    try:
        yield
    finally:
        _bound.remove(id(agent))


class LocalSession:
    def __init__(self, journal: Journal, workspace: Path, agent: McpAgent) -> None:
        self._journal = journal
        self.workspace = workspace
        self._config_home = journal.snapshot.path.parent.parent
        self.agent = agent
        self.name = agent.name
        self._idle = asyncio.Event()
        self._idle.set()
        self._closed = False
        self._blocked: Literal["write", "install", "seal", "stopped"] | None = None
        self.last_fork_id: str | None = None
        self._launch: Origin | None = None
        self._tracing: (
            tuple[Cursor, int, Batch, PromptMessageExtended | None, trace.JournalCapture] | None
        ) = None
        self._stamp = self._state()

    def _state(self) -> tuple[int, ...]:
        store = self.agent.ptc_store
        messages = self.agent.message_history
        usage = self.agent.usage_accumulator
        return (
            id(self.agent.llm),
            id(messages),
            len(messages),
            self.agent._history_commit_count,
            len(usage.turns) if usage is not None else 0,
            id(store),
            store.revision if store is not None else 0,
        )

    @classmethod
    @asynccontextmanager
    async def create(
        cls,
        home: Path,
        agent: McpAgent,
        *,
        workspace: Path,
        baseline: Baseline | None = None,
        packed: bool = False,
    ) -> AsyncGenerator[LocalSession]:
        """Create an empty session, or import a copied data-only snapshot at its restore floor."""
        async with cls._bind(home, None, agent, workspace, baseline, packed=packed) as live:
            yield live

    @classmethod
    @asynccontextmanager
    async def open(
        cls, home: Path, session_id: str, agent: McpAgent | ResumeAgent, *, workspace: Path
    ) -> AsyncGenerator[LocalSession]:
        async with cls._bind(home, session_id, agent, workspace, None) as live:
            yield live

    @classmethod
    @asynccontextmanager
    async def _bind(
        cls,
        home: Path,
        sid: str | None,
        agent: McpAgent | ResumeAgent,
        workspace: Path,
        baseline: Baseline | None,
        *,
        packed: bool = False,
    ) -> AsyncGenerator[LocalSession]:
        from .copy import prepare

        workspace = workspace.resolve(strict=True)
        live = None
        async with AsyncExitStack() as resources:
            if isinstance(agent, McpAgent):
                resources.enter_context(_claim(agent))
            target = (
                sid
                if sid is not None
                else wire.Manifest.empty(uuid4().hex, workspace=workspace, packed=packed)
            )
            initial = None
            if isinstance(target, wire.Manifest):
                assert isinstance(agent, McpAgent)
                if baseline is not None and baseline.agent != agent.name:
                    raise Conflict("snapshot belongs to another agent")
                initial = await prepare(home, target, workspace, agent, baseline)
            try:
                async with owned(home, target) as journal:
                    scope = journal.snapshot.manifest.workspace
                    if scope is not None and scope != wire.workspace_id(workspace):
                        raise Conflict("session belongs to another workspace")
                    if not isinstance(agent, McpAgent):
                        # Resolve name and identity inside the lease, from *one* verified
                        # read. Never initialize an agent for an unverified resume ID.
                        agent = await resources.enter_async_context(agent(journal.snapshot))
                        resources.enter_context(_claim(agent))
                    _check_local(agent)
                    if initial is not None:
                        await fence(journal.commit(*initial))
                    live = cls(journal, workspace, agent)
                    if set(live.view.agents) != {agent.name}:
                        raise Conflict("not a single-agent local session")
                    if sid is not None or baseline is not None:
                        await live._restore()
                    live._stamp = live._state()
                    try:
                        yield live
                    finally:
                        live._closed = True
                        await fence(live._idle.wait())
            finally:
                # Close can drain an admitted write after its waiter failed.
                if live is not None:
                    live._trace_acknowledged()

    @property
    def view(self) -> Projection:
        return self._journal.view

    @property
    def session_id(self) -> str:
        return self._journal.session_id

    @property
    def owner_token(self) -> str:
        return self._journal.owner_token

    @property
    def cursor(self) -> Cursor:
        return self.view.cursor(self.name)

    @property
    def history(self) -> Agent:
        return self.view.agents[self.name]

    @property
    def snapshot(self) -> local.Snapshot:
        return self._journal.snapshot

    @property
    def paused(self) -> bool:
        return self._blocked is not None

    @contextmanager
    def _operation(self, *, recover: bool = False) -> Generator[dict[str, CallToolResult]]:
        if self._closed:
            raise Stopped("local session is closed")
        if not self._idle.is_set():
            raise Conflict("local session is busy")
        if self._blocked == "stopped":
            raise Stopped("operation rejected; abort or reopen the local session")
        if not recover:
            if self.paused:
                raise Paused("retry or reopen the local session")
            if self.history.head().in_progress:
                raise Conflict("repair the interrupted turn first")
        _check_local(self.agent)
        if self.name != self.agent.name or self._stamp != self._state():
            raise Conflict("agent state changed outside the local owner")
        self._idle.clear()
        try:
            store = self.agent.ptc_store
            with (
                isolated_turn(self.agent) as completed,
                store.limit_entries(MAX_ENTRIES) if store is not None else nullcontext(),
            ):
                yield completed
        finally:
            self._stamp = self._state()
            self._idle.set()

    def scope(self, revision: str) -> SandboxScope:
        return SandboxScope(
            self.workspace, self.snapshot.path, self.name, self.view.instance, revision
        )

    def capture(
        self,
        revision: str,
        messages: tuple[Ref, ...],
        objects: Objects,
        *,
        archives: tuple[Ref, ...] | None = None,
    ) -> Root:
        sandbox = encode_sandbox(
            self.agent.ptc_store, self.agent.ptc_bindings, self.scope(revision), objects.put
        )
        if archives is None:
            archives = self.history.head().root.archives
        return sandbox.model_copy(update={"messages": messages, "archives": archives})

    def check_revision(self) -> None:
        head = self.history.head().root
        if (
            len(head.messages) + len(head.archives) + 8 > MAX_CHUNKS
            or len(head.values) > MAX_ENTRIES
        ):
            raise ValueError("journal revision exceeds the local index limit")

    async def _write(self, work: Coroutine[Any, Any, int]) -> None:
        self._blocked = "write"
        try:
            await work
        except (Conflict, Stopped, SessionClosedError, local.CorruptJournal):
            # A rejected request isn't on the committer's retry queue. Never
            # certify the speculative live state as the acknowledged revision.
            self._blocked = "stopped"
            raise
        self._blocked = "install"
        self._trace_acknowledged()

    def _trace_acknowledged(self) -> None:
        if self._tracing is None:
            return
        before, sequence, batch, prompt, capture = self._tracing
        self._tracing = None
        if sequence == self.view.sequence:
            return  # aborted, failed or no-op
        first = batch.events[0]
        reason: Literal["rewind", "switch"] | None = None
        if isinstance(first, Rewind):
            reason = "rewind"
        elif isinstance(first, BranchSelected):
            reason = "switch"
        trace.journal_commit(
            before,
            self.cursor,
            operation=batch.operation,
            capture=capture,
            reason=reason,
            prompt=prompt,
            attempts=tuple(
                event
                for event in batch.events
                if isinstance(event, AttemptObserved)
                and event.observation == 1
                and event.child is None
            ),
        )

    async def publish(
        self,
        events: tuple[Record, ...],
        objects: Objects,
        *,
        install: Conversation | None = None,
        prompt: PromptMessageExtended | None = None,
    ) -> None:
        batch = Batch(instance=self.view.instance, events=events)

        async def apply() -> None:
            # A failed prerequisite blocks all further work. Retry the exact
            # immutable journal request, never the inference or tool call.
            first = events[0]
            if capture := trace.journal_capture(
                compacted=isinstance(first, Revised) and first.cause == "compact"
            ):
                self._tracing = self.cursor, self.view.sequence, batch, prompt, capture
            await self._write(self._journal.commit(batch, tuple(objects.data.values())))
            if self.history.head().root.registry == "unavailable":
                self._blocked = "seal"
                raise Paused("helper sealing failed: retry from the live store")
            if install is not None:
                await install.install(self.agent)
            elif any(isinstance(e, AttemptObserved) and e.child is not None for e in events):
                ledger = await asyncio.to_thread(read_spend, self.snapshot)
                ledger.install(self.agent)
            self._blocked = None

        await fence(apply())

    async def _read(self, revision: str) -> Conversation:
        return await asyncio.to_thread(
            read_revision, self.snapshot, self.workspace, self.name, revision
        )

    async def _restore(self) -> None:
        self._blocked = "install"
        conversation = await self._read(self.cursor.tip)
        await fence(conversation.install(self.agent))
        self._blocked = None

    async def retry(self) -> None:
        """Resolve a blocked write or failed install and rehydrate the acknowledged tip."""
        with self._operation(recover=True):
            if not self.paused:
                raise Conflict("nothing to retry")
            await fence(self._retry())

    async def _retry(self) -> None:
        if self._blocked == "write":
            await self._write(self._journal.retry())
        head = self.history.head()
        if head.root.registry == "unavailable":
            self._blocked = "seal"
            objects = Objects()
            revision = uuid4().hex
            root = self.capture(revision, head.root.messages, objects)
            if root.registry in (None, "unavailable"):
                raise Paused("cannot seal the live helpers")
            await self.publish(
                (
                    Revised(
                        cursor=self.cursor,
                        revision=revision,
                        root=root,
                        cause="reseal",
                        turn=head.turn,
                        pending=head.pending,
                    ),
                ),
                objects,
            )
        await self._restore()

    async def abort(self) -> None:
        """End the lease explicitly, discarding any still-unpublished write."""
        if not self._idle.is_set():
            raise Conflict("local session is busy")
        self._closed = True
        await fence(self._journal.aclose(abort=True))

    async def title(self, value: str | None) -> None:
        with self._operation():
            if self.view.title != value:
                await self.publish((Titled(title=value),), Objects())

    def pending(self) -> tuple[str, ...]:
        return self.view.pending(self.name)

    async def park(self, origin: Origin, delivery: str, text: str) -> None:
        """ACK only on durable receipt. Busy producers must keep the item and retry."""
        from .inbox import prepare

        with self._operation():
            objects = Objects()
            if item := prepare(self, origin, delivery, text, objects):
                await self.publish((item,), objects)

    async def deliver(self, delivery: str, *, expected: Cursor) -> PromptMessageExtended:
        """Explicitly accept one pending item on its originating branch."""
        from .inbox import body
        from .turn import Turn

        with self._operation() as completed:
            if expected != self.cursor or delivery not in self.pending():
                raise Conflict("stale claim or delivery not pending on this branch")
            if self.history.head().turn is None:
                raise Conflict("a wake requires a preceding typed turn")
            text = await asyncio.to_thread(body, self, delivery)
            with self._invocation():
                return await Turn(self, completed).send(text, delivery=delivery)

    def branches(self) -> tuple[Preview, ...]:
        return tuple(self.show(branch) for branch in self.history.tips)

    def show(self, branch: str) -> Preview:
        return preview(self.view, self.name, branch)

    async def switch(self, branch: str | Preview) -> None:
        with self._operation():
            target = self.show(branch) if isinstance(branch, str) else branch
            operation = target.selection
            if (
                operation.cursor != self.cursor
                or self.history.tips.get(operation.branch) != operation.tip
            ):
                raise Conflict("stale picker")
            if operation.branch != self.cursor.branch:
                await self._navigate(operation, operation.tip)

    async def _navigate(self, operation: Rewind | BranchSelected, revision: str) -> None:
        # Verify the destination before publishing a changed selection.
        conversation = await self._read(revision)
        _check_local(self.agent)
        conversation.sandbox.check_policy(self.agent)
        await self.publish((operation,), Objects(), install=conversation)

    async def rewind(self, number: int, *, expected: Cursor | None = None) -> str:
        """Create a branch before the Nth typed input and return the unsent draft."""
        with self._operation():
            if expected is not None and expected != self.cursor:
                raise Conflict("stale picker")
            turns = self.history.turns()
            if not 1 <= number <= len(turns):
                raise ValueError("turn is outside the restorable history")
            turn = turns[number - 1]
            operation = self.view.rewind(self.name, turn)
            prompt = next(
                item
                for item in self.history.revisions.values()
                if item.turn == turn and item.cause == "prompt"
            )
            draft = await asyncio.to_thread(
                decode_messages, prompt.root.messages[-1:], self.snapshot.read
            )
            await self._navigate(operation, operation.base)
            return draft[-1].first_text()

    async def fork(self, home: Path | None = None) -> str:
        from .catalog import pin
        from .copy import fork

        with self._operation():
            target = home or self.snapshot.path.parent.parent
            self.last_fork_id = None
            return await fork(
                pin(self.snapshot),
                target,
                workspace=self.workspace,
                live=self,
                packed=self.snapshot.manifest.layout is not None,
            )

    def _invocation(self):
        head = self.history.head()
        root = head.parent is None and self.history.source is None and not head.root.messages
        return trace.journal_invocation(self.cursor, root=root, launch=self._launch)

    async def send(self, text: str) -> PromptMessageExtended:
        from .turn import Turn

        with (
            self._operation() as completed,
            self._invocation(),
        ):
            return await Turn(self, completed).send(text)

    async def compact(self, *, keep_turns: int | None = None) -> CompactionResult:
        from .turn import compact

        with self._operation(), self._invocation():
            return await compact(self, keep_turns)

    async def repair(self) -> None:
        """Explicitly close an interrupted turn without repeating any work."""
        from .turn import Turn

        with self._operation(recover=True) as completed:
            if self.paused:
                raise Paused("retry first")
            if not self.history.head().in_progress:
                raise Conflict("no interrupted turn")
            await fence(Turn(self, completed).interrupt("cancelled"))
