"""Full-host journal saves and navigation. No calls to the legacy history writer."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from fast_agent.session.locking import SessionClosedError
from fast_agent.session.snapshot import merge_save_stage3_snapshot, session_receipt_watermark

from . import application, local
from .catalog import Pinned, message_previews
from .conversation import Conversation, Objects, read_revision, read_spend, tail_context_report
from .messages import Stamp, decode_messages, encode_messages, pending_calls
from .projection import Conflict
from .records import BranchStarted, Initialized, Ref, Revised, Rewind, Root
from .sandbox import (
    CapturedSandbox,
    SandboxScope,
    _verify,
    capture_sandbox,
    decode_sandbox,
    encode_sandbox,
)
from .saved_usage import SavedUsage

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.llm.usage_tracking import UsageAccumulator
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.ptc.store import SandboxStore
    from fast_agent.session.session_manager import Session
    from fast_agent.session.snapshot import (
        CapturedSaveStage1,
        SessionGitSnapshot,
        SessionReasoningChoice,
    )

    from .records import BranchSelected, Cursor, Record


@dataclass(slots=True)
class Save:
    """An explicit application save is a baseline or edit, never an inferred prompt."""

    stage: CapturedSaveStage1
    generation: int | None
    messages: Stamp
    pending: tuple[str, ...]
    baseline: bool
    objects: Objects
    sandbox: CapturedSandbox | None
    usage: SavedUsage | None

    @classmethod
    def freeze(
        cls,
        session: Session,
        stage: CapturedSaveStage1,
        messages: list[PromptMessageExtended],
        store: SandboxStore | None,
        *,
        usage: UsageAccumulator | None,
        baseline: bool = False,
    ) -> Save:
        journal = session.journal
        assert journal is not None
        if session._journal_moving:
            raise Conflict("cannot save a conversation during checkout")
        name = stage.saved_agent_name
        history = journal.view.agents.get(name)
        objects = Objects()
        # During a managed turn the runner owns the request and receipt roots.
        # Best-effort hooks may update application metadata, not replace those roots.
        sandbox = (
            None
            if name in session._journal_turns and not baseline
            else capture_sandbox(store, stage.saved_agent_snapshot.ptc_bindings, objects.put)
        )
        spend = (
            None
            if baseline or name in session._journal_turns
            else SavedUsage.capture(session, name, usage)
        )
        # The only history crossing the first await is immutable. The admission
        # and receipt records, not metadata hooks, own a running turn's messages.
        stamp = Stamp()
        pending = ()
        if sandbox is not None:
            stamp = session._message_checks.capture(messages, objects.put)
            pending = pending_calls(messages)
        return cls(
            stage,
            history.generation if history else None,
            stamp,
            pending,
            baseline,
            objects,
            sandbox,
            spend,
        )

    def _unchanged(self, session: Session, current: Root, candidate: Root) -> bool:
        # The incremental writer preserves chunk boundaries and each seal is
        # revision-specific. Re-saving an identical history must not turn
        # compaction into an edit or sever the selected archive lineage.
        if current == candidate:
            return True
        journal = session.journal
        assert journal is not None and self.sandbox is not None
        if (
            current.model_copy(update={"messages": (), "registry": None, "archives": ()})
            != self.sandbox.root
        ):
            return False
        if bool(current.registry) != bool(candidate.registry):
            return False
        with journal.snapshot.reader() as read:
            if isinstance(current.registry, Ref):
                name = self.stage.saved_agent_name
                cursor = journal.view.cursor(name)
                scope = SandboxScope(
                    session.manager.workspace_dir,
                    session.directory,
                    name,
                    cursor.instance,
                    cursor.tip,
                )
                if _verify(scope, read(current.registry)) != self.sandbox.functions:
                    return False
            # Only the final partial chunk normally changes on append.
            offset = 0
            for left, right in zip(current.messages, candidate.messages, strict=False):
                if left != right:
                    break
                offset += 1
            left_tail, right_tail = current.messages[offset:], candidate.messages[offset:]
            if not left_tail or not right_tail:
                return not left_tail and not right_tail
            return session._message_checks.same(
                left_tail, read, right_tail, self.objects.data.__getitem__
            )

    def commit(
        self,
        session: Session,
        git: SessionGitSnapshot | None,
        first_preview: str | None,
        last_prompt: str | None,
        previous_choice: SessionReasoningChoice | None,
        *,
        checkpoint: bool,
    ) -> str | None:
        journal = session.journal
        assert journal is not None
        name = self.stage.saved_agent_name
        revision = uuid4().hex
        root = None
        if self.sandbox is not None:
            scope = SandboxScope(
                session.manager.workspace_dir,
                session.directory,
                name,
                journal.view.instance,
                revision,
            )
            sandbox = self.sandbox.bind(scope, self.objects.put)
            if sandbox.registry == "unavailable":
                raise ValueError("cannot authenticate session helpers")
            root = sandbox.model_copy(update={"messages": self.messages.refs})

        with session._commit_lock:
            if not session._gate.can_commit():
                return None
            history = journal.view.agents.get(name)
            if history and history.generation != (self.generation or 1):
                raise Conflict("branch changed while preparing a save")
            events: list[Record] = []
            if root is not None:
                pending = self.pending
                if history is None:
                    events.append(
                        Initialized(agent=name, revision=revision, root=root, pending=pending)
                    )
                else:
                    head = history.head()
                    root = root.model_copy(update={"archives": head.root.archives})
                    if not self._unchanged(session, head.root, root):
                        if head.in_progress or pending:
                            raise Conflict("cannot replace an open turn with an application save")
                        events.append(
                            Revised(
                                cursor=journal.view.cursor(name),
                                revision=revision,
                                cause="edit",
                                turn=head.turn,
                                root=root,
                            )
                        )
            # On a receipt-only save, the unchanged root's staged objects are
            # deliberately absent from the batch. Never publish unrelated bytes.
            objects = self.objects if events else Objects()
            seed = None
            if self.usage is not None:
                receipts, seed = self.usage.observations(
                    session, name, tuple(events), self.messages.refs, objects
                )
                events.extend(receipts)
            existing = application.profile(journal.snapshot)
            merged = merge_save_stage3_snapshot(
                existing_snapshot=existing,
                stage1=self.stage,
                staged_git=git,
                committed_at=datetime.now(UTC),
                history_filename=None,
                ptc_store_file=None,
                first_user_preview=first_preview,
                last_user_prompt=last_prompt,
                prev_handle_last_user_prompt=session._last_save_prompt,
                checkpoint=checkpoint,
                live_receipt_watermark=session_receipt_watermark(session),
            )
            saved = merged.continuation.agents[name]
            saved.journal = history is not None or bool(events)
            saved.ptc_bindings = None  # selected root only
            choice = session._reasoning_choices.get(name)
            if choice is not None and choice is not previous_choice:
                choice.apply(saved)
            # The runner already stamps admissions and receipts. A managed
            # baseline or hook must not create a timestamp-only commit beside
            # them. publish still compares the exact profile bytes and dirty bit.
            if (self.baseline or self.sandbox is None) and not events:
                now = merged.last_activity
                merged.last_activity = existing.last_activity
                if merged != existing:
                    merged.last_activity = now
            application.publish(journal, merged, events, objects)
            if seed is not None:
                session._journal_usage_seed[name] = seed
            session._snapshot = merged
            session._last_save_prompt = merged.metadata.last_user_prompt
            return str(session.directory / "session.json")


def _check_idle(session: Session, agent: AgentProtocol) -> McpAgent:
    from fast_agent.agents.mcp_agent import McpAgent

    if not isinstance(agent, McpAgent):
        raise Conflict("branch navigation requires a restorable conversation agent")
    agg = agent.aggregator
    if (
        session._journal_turns
        or session.manager.running_native_workers
        or agg.has_tracked_tasks()
        or agg.list_active_event_subscriptions()
        or agg.active_wake_subscriptions()
        or any(source.has_wake_ready() for source in agent.background_wake.sources)
    ):
        raise Conflict("finish active tasks and queued deliveries before changing branches")
    return agent


@asynccontextmanager
async def checkout(session: Session, agent: AgentProtocol) -> AsyncGenerator[McpAgent]:
    """Serialize with saves and never release another attachment's installation fence."""
    if not await session._gate.enter_save():
        raise SessionClosedError(session.session_id)
    try:
        if session._journal_moving:
            raise Conflict("another session change is in progress")
        target = _check_idle(session, agent)
        session._journal_moving = True
        try:
            yield target
        finally:
            session._journal_moving = False
    finally:
        session._gate.exit_save()


@dataclass(slots=True)
class Replacement:
    cursor: Cursor
    messages: list[PromptMessageExtended]
    fresh: bool

    def prepare(
        self, before: local.Snapshot, session: Session, objects: Objects
    ) -> tuple[BranchStarted | Revised, Conversation]:
        name = self.cursor.agent
        history = before.view.agents[name]
        head = history.head()
        if head.in_progress or head.root.registry == "unavailable":
            raise Conflict("repair the interrupted turn before editing history")
        if pending_calls(self.messages):
            raise Conflict("cannot leave a tool request without a result")
        refs = encode_messages(self.messages, objects.put)
        messages = decode_messages(refs, objects.data.__getitem__)
        revision = uuid4().hex
        workspace = session.manager.workspace_dir
        scope = SandboxScope(workspace, session.directory, name, self.cursor.instance, revision)
        event: BranchStarted | Revised
        if self.fresh:
            event = BranchStarted(
                cursor=self.cursor,
                revision=revision,
                branch=f"b{history.next_branch}",
                messages=refs,
            )
            root = Root(messages=refs)
        else:
            # Preserve the verified sandbox, not helper text from the edited transcript.
            source = read_revision(before, workspace, name, self.cursor.tip).sandbox
            state = encode_sandbox(source.store, source.bindings, scope, objects.put)
            if head.root.registry is not None and not isinstance(state.registry, Ref):
                raise Conflict("cannot reseal helpers for the new revision")
            root = state.model_copy(update={"messages": refs, "archives": head.root.archives})
            event = Revised(
                cursor=self.cursor, revision=revision, turn=head.turn, cause="edit", root=root
            )
        image = decode_sandbox(
            root, scope, objects.data.__getitem__, output_index=history.output_index
        )
        report = tail_context_report(messages)
        return event, Conversation(messages, image, read_spend(before, agent=name), report)


async def navigate(
    session: Session, agent: AgentProtocol, move: Rewind | BranchSelected | Replacement
) -> None:
    from fast_agent.core.logging.logger import get_logger
    from fast_agent.session.subagent_runs import restore_subagent_usage
    from fast_agent.trace import runtime as trace

    journal = session.journal
    if journal is None or agent.name != move.cursor.agent:
        raise Conflict("wrong session or agent for navigation")
    async with checkout(session, agent) as target_agent:
        before = journal.snapshot
        if move.cursor != before.view.cursor(agent.name):
            raise Conflict("stale conversation cursor")
        history = before.view.agents[agent.name]
        objects = Objects()
        event: BranchStarted | Revised | Rewind | BranchSelected
        if isinstance(move, Replacement):
            event, conversation = await asyncio.to_thread(move.prepare, before, session, objects)
            previews = message_previews(conversation.messages)
        else:
            target = history.navigate(move)
            if target is history:
                return
            event = move
            tip = target.tips[target.selected]
            conversation = await asyncio.to_thread(
                read_revision, before, session.manager.workspace_dir, agent.name, tip
            )
            previews = await asyncio.to_thread(
                Pinned(before, agent.name).prompt_previews, tip, conversation.messages
            )
        conversation.sandbox.check_policy(target_agent)
        _check_idle(session, agent)
        capture = trace.journal_capture(compacted=False)
        operation = uuid4().hex

        def publish() -> None:
            with session._commit_lock:
                if not session._gate.can_commit():
                    raise SessionClosedError(session.session_id)
                saved = application.profile(journal.snapshot)
                saved.continuation.active_agent = agent.name
                saved.metadata.first_user_preview, saved.metadata.last_user_prompt = previews
                saved.analysis.context_state.pop(agent.name, None)
                saved.last_activity = datetime.now(UTC)
                application.publish(journal, saved, (event,), objects, operation=operation)
                session._snapshot = saved
                session._last_save_prompt = saved.metadata.last_user_prompt

        await asyncio.to_thread(publish)
        try:
            if capture is not None:
                reason = None
                if not isinstance(event, Revised):
                    reason = "rewind" if isinstance(event, Rewind) else "switch"
                trace.journal_commit(
                    move.cursor,
                    journal.view.cursor(agent.name),
                    operation=operation,
                    capture=capture,
                    reason=reason,
                )
            await conversation.install(target_agent)
            try:
                await restore_subagent_usage(session, {agent.name: target_agent})
            except OSError as exc:
                get_logger(__name__).warning(f"Failed to restore subagent usage: {exc}")
        except BaseException:
            # Never use the old live state on the newly published branch.
            session.abort()
            raise
