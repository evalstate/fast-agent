"""Opt-in live execution capture, independent of CLI, sessions and history.

Hooks never raise a recording error into provider retry or tool error handling.
The first failure stops recording and is reported by the owner at exit. A row
is serialized and flushed before its producer resumes; there is no event queue.
"""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from fast_agent.trace.propagation import TraceContext, new_context

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator, Mapping, Sequence
    from pathlib import Path

    from mcp_types import CallToolResult

    from fast_agent.history.compaction import CompactionPlan
    from fast_agent.llm.usage_tracking import InferenceTiming, TurnUsage
    from fast_agent.session.journal.records import AttemptObserved, Cursor, Origin
    from fast_agent.trace.mapping import RejectionReason
    from fast_agent.trace.staging import StagedMedia
    from fast_agent.trace.writer import Journal
    from fast_agent.types import PromptMessageExtended


class TraceError(RuntimeError):
    """An explicitly requested recording could not be written or published."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _failure(exc: BaseException) -> str:
    return "cancelled" if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)) else "failed"


@dataclass
class _Trajectory:
    name: str
    uid: str = field(default_factory=lambda: uuid4().hex)
    started: bool = False
    seen_model_request: bool = False
    busy: bool = False
    incomplete_usage: bool = False
    input_event_id: str | None = None
    status: str | None = None
    # ATIF derives failure from a terminal max_tokens, not an intermediate one.
    # Keep this separate from explicit outcomes (e.g. cancellation).
    last_model_stop: str | None = None
    error_code: str | None = None
    # Correlation IDs can repeat on the next inference. Each dispatch takes
    # its own native ID before yielding; receipts never look up a reused ID.
    declarations: dict[str, str] = field(default_factory=dict)

    def inferred_status(self) -> str:
        return "failed" if self.last_model_stop == "max_tokens" else "completed"

    def final_status(self, failure: BaseException | None = None) -> dict[str, object]:
        status = self.status or (_failure(failure) if failure else self.inferred_status())
        if self.error_code and status == "failed":
            return {"status": status, "error": {"code": self.error_code}}
        return {"status": status}


@dataclass(frozen=True, slots=True)
class _Replacement:
    summary_id: str
    step: dict[str, object]


@dataclass
class _JournalRoot(_Trajectory):
    """One wire route. An absent revision is unknown; a present None is the root."""

    cursor: Cursor = field(kw_only=True)
    anchors: dict[str, str | None] = field(default_factory=dict)
    outcomes: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)
    head: str | None = None
    replacement: _Replacement | None = None

    def advance(self, after: Cursor) -> None:
        # A control-only commit can share an anchor, but cannot certify an
        # unrecorded prefix as an empty conversation.
        if after.tip != self.cursor.tip and (
            self.head is not None or self.cursor.tip in self.anchors
        ):
            self.anchors[after.tip] = self.head
            # A retry or reseal can advance an already finished invocation.
            if self.status is not None:
                self.outcomes[after.tip] = self.status, self.error_code
        self.cursor = after

    def navigate(self, run: Capture, after: Cursor) -> None:
        target = self.anchors[after.tip]
        if target != self.head:
            branch = {"reason": "rewind"}
            if target is not None:
                branch["after_event_id"] = target
            run.event(self, branch=branch)
            self.head = target
            self.input_event_id = None
            self.declarations.clear()
        # The final wire status describes the selected path, not the last send.
        self.status, self.error_code = self.outcomes.get(after.tip, (None, None))
        self.last_model_stop = None
        self.cursor = after


@dataclass
class _Scope:
    run: Capture
    trajectory: _Trajectory
    invoking: bool = False
    inherit_input: bool = False
    action_id: str | None = None
    native_action_id: str | None = None
    canonical: dict[str, Any] = field(default_factory=dict)
    task_id: str | None = None
    repeated_operation: bool = False
    closed: bool = False
    parent: _Scope | None = None

    def take_declaration(self, call_id: str) -> str | None:
        # Nested calls must not claim a pending sibling with the same provider ID.
        if self.action_id:
            return None
        return self.trajectory.declarations.pop(call_id, None)

    def active(self) -> bool:
        scope: _Scope | None = self
        while scope is not None:
            if scope.closed:
                return False
            scope = scope.parent
        return self.run.active


_current: ContextVar[_Scope | None] = ContextVar("fast_agent_capture", default=None)


def _active() -> _Scope | None:
    scope = _current.get()
    return scope if scope is not None and scope.active() else None


def enabled() -> bool:
    return _active() is not None


def current_capture() -> Capture | None:
    """Return the capture owned by this scope, if it is active."""
    scope = _active()
    return scope.run if scope is not None else None


def exclude_tool_errors() -> bool:
    scope = _active()
    return bool(scope and scope.run.exclude_tool_errors)


def copy_for_inference(message: PromptMessageExtended) -> PromptMessageExtended:
    """Copy model history without embedding trace identifiers in provider inputs."""
    copied = message.model_copy(deep=True)
    if scope := _active():
        # Copying template or restored history must not open a trajectory.
        with scope.run.lock:
            try:
                scope.run.media.copied(message, copied)
            except Exception as exc:
                scope.run.error = scope.run.error or exc
    return copied


def media_occurrence(block: object) -> str | None:
    """Resolve only a known block identity, never look up an image by digest."""
    if not (scope := _active()):
        return None
    return scope.run.media.occurrence(block)


def current_action_id() -> str | None:
    """Scoped ATIF dispatch ID, including nested programmatic calls."""
    scope = _active()
    return scope.action_id if scope else None


def current_staging() -> StagedMedia | None:
    """Private, capture-local attachment bookkeeping; never part of a prompt."""
    scope = _active()
    return scope.run.media.staging if scope else None


class Capture:
    """A single file owner shared by a tree of context-local producers."""

    def __init__(
        self,
        journal: Journal,
        session_id: str | None,
        *,
        exclude_tool_errors: bool = False,
        parent: TraceContext | None = None,
    ) -> None:
        from fast_agent.session.trace_export_common import resolve_package_version
        from fast_agent.trace.occurrences import MediaBindings

        self.media = MediaBindings()
        self.agent_version = resolve_package_version()
        self.journal = journal
        self.exclude_tool_errors = exclude_tool_errors
        self.session_id = session_id or uuid4().hex
        self.lock = threading.RLock()
        self.sealed = False
        self.error: Exception | None = None
        self.last_event_id: str | None = None
        self.changed: dict[tuple[str, str], dict[str, object]] = {}
        self.roots: list[_Trajectory] = []
        # Park routes at their exact owner/selection between invocations. A
        # checked-out route belongs to its context; retired ones only finalize.
        self.idle_journals: dict[Cursor, _JournalRoot] = {}
        self.context = new_context(journal.output, parent)
        self._capture_start = time.perf_counter()
        self._session_extension: dict[str, object] = {
            "version": 1,
            "media_version": 1,
            "producer": {
                "name": "fast-agent",
                "version": self.agent_version,
                "capture_mode": "direct",
                "event_producer": True,
            },
            "run_id": self.context.run_id,
            "root_run_id": self.context.root_run_id,
        }
        if parent:
            self._session_extension["parent_run_id"] = parent.run_id
        self.session(tags=["fast-agent"])

    @property
    def active(self) -> bool:
        """Whether this run is accepting events, independent of the caller's scope."""
        return not self.sealed and self.error is None

    def journal_root(self, cursor: Cursor) -> _JournalRoot:
        root = _JournalRoot(cursor.agent, cursor=cursor)
        self.roots.append(root)
        return root

    def session(self, **fields: object) -> None:
        self.event(
            None, session={**fields, "extensions": {"ai.fast-agent": self._session_extension}}
        )

    def incomplete_usage(self, trajectory: _Trajectory) -> None:
        # ATIF replaces each extension namespace as a unit. Keep the lineage
        # when marking session totals as lower bounds.
        trajectory.incomplete_usage = True
        patch = {
            "version": 1,
            "provider_usage_complete": False,
            "token_totals": "observed_lower_bounds",
        }
        self.event(trajectory, trajectory={"extensions": {"ai.fast-agent": patch}})
        self._session_extension.update(patch)
        self.session()

    def event(self, trajectory: _Trajectory | str | None, /, **fields: object) -> None:
        if self.error is not None or self.sealed:
            return
        event_id = uuid4().hex
        record: dict[str, Any] = {
            "type": "event",
            "session_id": self.session_id,
            "event": {"event_id": event_id, "timestamp": _now(), **fields},
        }
        if trajectory is not None:
            record["trajectory_id"] = trajectory if isinstance(trajectory, str) else trajectory.uid
        self.journal.write(record)
        self.last_event_id = event_id
        # Native action updates (including receipts) also advance the ATIF
        # execution path. Metadata, children and standalone branches do not.
        if isinstance(trajectory, _JournalRoot) and ("step" in fields or "action" in fields):
            trajectory.head = event_id

    def user_input(self, trajectory: _Trajectory, message: PromptMessageExtended | str) -> None:
        from fast_agent.trace.mapping import user_step

        self.event(trajectory, step=user_step(message, media=self.media))
        trajectory.input_event_id = self.last_event_id

    def start(self, trajectory: _Trajectory, **edges: str) -> None:
        if not trajectory.started:
            self.event(
                trajectory,
                trajectory={
                    "agent": {
                        "name": "fast-agent",
                        "version": self.agent_version,
                        "role": trajectory.name,
                    },
                    "status": "running",
                    **edges,
                },
            )
            trajectory.started = True

    def extension(self, scope: _Scope, kind: str, data: Mapping[str, object]) -> None:
        if self.sealed or self.error is not None:
            return
        fields = {
            **data,
            "kind": kind,
            "version": 1,
            "timestamp": _now(),
            "session_id": self.session_id,
            "trajectory_id": scope.trajectory.uid,
        }
        if kind == "model.input_transform" and data.get("stage") == "provider":
            from fast_agent.llm.usage_tracking import current_inference
            from fast_agent.trace.occurrences import link_preparation

            if request := current_inference():
                link_preparation(request, fields)
        if scope.action_id:
            key = "parent_action_id" if kind == "action.rejected" else "action_id"
            fields[key] = scope.action_id
        self.journal.write(
            {"type": "extension", "extension": {"namespace": "ai.fast-agent", "data": fields}}
        )

    def seal(self, default: _Trajectory, failure: BaseException | None) -> None:
        with self.lock:
            try:
                # Session timing includes idle time and interrupted waits. ATIF's
                # native duration is derived from the trajectories, not this clock.
                self._session_extension["capture_duration_ms"] = round(
                    (time.perf_counter() - self._capture_start) * 1000, 2
                )
                self.session()
                if not self.roots:
                    self.roots.append(default)
                for root in self.roots:
                    self.start(root)
                    self.event(root, trajectory=root.final_status(failure))
            except Exception as exc:
                self.error = self.error or exc
            finally:
                self.sealed = True

    def finish(self) -> None:
        try:
            if self.error is not None:
                try:
                    self.journal.close()
                except Exception as exc:
                    self.error.add_note(f"Journal close failed: {type(exc).__name__}")
                raise self.error
            self.journal.finish()
        except Exception as exc:
            raise TraceError(
                f"ATIF v2 capture failed ({type(exc).__name__}); "
                f"last confirmed event: {self.last_event_id or 'none'}"
            ) from exc


@contextmanager
def _record(scope: _Scope, **edges: str) -> Generator[None, None, None]:
    """Serialize only trace construction and I/O, never the agent's work."""
    run = scope.run
    with run.lock:
        try:
            if scope.parent is None and scope.trajectory not in run.roots:
                run.roots.append(scope.trajectory)
            run.start(scope.trajectory, **edges)
        except Exception as exc:
            # An error opening a trajectory must not prevent the context
            # manager from yielding (and thereby escape into tool handling).
            run.error = exc
        try:
            yield
        except Exception as exc:
            run.error = run.error or exc


@asynccontextmanager
async def capture_run(
    output: Path | None,
    *,
    agent_name: str = "fast-agent",
    session_id: str | None = None,
    exclude_tool_errors: bool = False,
    parent: TraceContext | None = None,
) -> AsyncGenerator[Capture | None, None]:
    """Capture one run. None is a no-op and preserves an enclosing SDK capture.

    Tool error output and rejection messages can contain sensitive diagnostics. Set
    exclude_tool_errors to omit them. Raised exceptions never become receipts.
    """
    if output is None:
        yield None
        return
    from fast_agent.trace.writer import Journal

    try:
        journal = Journal(output)
        try:
            run = Capture(
                journal, session_id, exclude_tool_errors=exclude_tool_errors, parent=parent
            )
        except BaseException:
            journal.close()
            raise
    except Exception as exc:
        raise TraceError(f"Cannot open ATIF v2 capture: {exc}") from exc
    root = _Trajectory(agent_name)
    token = _current.set(_Scope(run, root))
    failure = None
    try:
        yield run
    except BaseException as exc:
        failure = exc
        raise
    finally:
        _current.reset(token)
        run.seal(root, failure)
        try:
            await _finalize(run)
        except (Exception, asyncio.CancelledError) as exc:
            if failure is None:
                raise
            failure.add_note(f"Secondary ATIF v2 failure: {exc}")


async def _finalize(run: Capture) -> None:
    # Cancellation cannot stop a thread that already owns the file. Allow a
    # bounded drain without dropping a late failure or masking cancellation.
    task = asyncio.create_task(asyncio.to_thread(run.finish))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError as cancelled:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5
        while not task.done() and loop.time() < deadline:
            try:
                await asyncio.wait({task}, timeout=deadline - loop.time())
            except asyncio.CancelledError:
                continue
        if not task.done():
            cancelled.add_note("ATIF v2 finalizer still running after cancellation")
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        elif not task.cancelled() and (exc := task.exception()):
            cancelled.add_note(f"Secondary ATIF v2 failure: {exc}")
        raise


@contextmanager
def _bind(scope: _Scope) -> Generator[None, None, None]:
    token = _current.set(scope)
    try:
        yield
    finally:
        scope.closed = True
        _current.reset(token)


@contextmanager
def background() -> Generator[None, None, None]:
    """Spawn a run-owned observer without inheriting a temporary action binding."""
    scope = _active()
    if scope is None:
        yield
        return
    while scope.parent is not None and scope.trajectory not in scope.run.roots:
        scope = scope.parent
    token = _current.set(_Scope(scope.run, scope.trajectory))
    try:
        yield
    finally:
        _current.reset(token)


@contextmanager
def invocation(
    agent_name: str, messages: Sequence[PromptMessageExtended | str]
) -> Generator[None, None, None]:
    """Record fresh user occurrences once, not the prompt on every inference."""
    parent = _active()
    if parent is None or (parent.invoking and parent.trajectory.name == agent_name):
        yield
        return

    if parent.invoking:
        # Router/chain control prompts and forwarded inputs are not new intents.
        # Explicit child scopes (e.g. a delegated user task) set their own policy.
        with child(agent_name, reason="other", inherit_input=True):
            with invocation(agent_name, ()):
                yield
        return

    run = parent.run
    trajectory = parent.trajectory
    if parent.parent is None:
        # Independent parallel routes (including overlapping calls to the same
        # agent) cannot share a declaration index. Reuse sequentially only.
        with run.lock:
            available = (
                t
                for t in run.roots
                if not isinstance(t, _JournalRoot) and t.name == agent_name and not t.busy
            )
            root = next(available, None)
            if root is None:
                if not run.roots and not trajectory.started:
                    root = trajectory
                    root.name = agent_name
                else:
                    root = _Trajectory(agent_name)
                run.roots.append(root)
            trajectory = root
            trajectory.busy = True
    with _invoke(parent, trajectory, messages):
        yield


@contextmanager
def _invoke(
    parent: _Scope, trajectory: _Trajectory, messages: Sequence[PromptMessageExtended | str]
) -> Generator[None, None, None]:
    scope = _Scope(parent.run, trajectory, invoking=True, parent=parent)
    with _bind(scope):
        # A reused interactive route reports its latest turn, while retaining
        # the previous abnormal outcome as evidence.
        if trajectory.status not in (None, "completed"):
            note("turn.resumed", previous_status=trajectory.status)
        trajectory.status = None
        trajectory.last_model_stop = None
        trajectory.error_code = None
        trajectory.input_event_id = None
        try:
            if not parent.inherit_input:
                for message in messages:
                    input_message(message)
            yield
        except BaseException as exc:
            trajectory.status = _failure(exc)
            raise
        finally:
            trajectory.status = trajectory.status or trajectory.inferred_status()
            trajectory.busy = False


def _journal_child(run: Capture, route: _JournalRoot, launch: Origin) -> None:
    """Link to a recorded launch, never the parent's current selection."""
    owner = _Scope(run, route)
    edges = {}
    for source in reversed(run.roots):
        if (
            isinstance(source, _JournalRoot)
            and source.cursor.instance == launch.instance
            and source.cursor.agent == launch.agent
            and (event := source.anchors.get(launch.revision))
        ):
            edges = {
                "parent_trajectory_id": source.uid,
                "parent_reason": "subagent",
                "parent_event_id": event,
            }
            break
    with _record(owner, **edges):
        run.extension(
            owner,
            "session.child",
            {
                "origin_action_id": launch.action,
                "origin_branch_id": launch.branch,
                "origin_revision_id": launch.revision,
                "gap": not edges,
                **edges,
            },
        )


@contextmanager
def journal_invocation(
    cursor: Cursor, *, root: bool, launch: Origin | None = None
) -> Generator[None, None, None]:
    """Bind execution before the first admission. Only an ACK may record input."""
    parent = _active()
    if parent is None:
        yield
        return
    run = parent.run
    with run.lock:
        route = run.idle_journals.pop(cursor, None)
        if route is None:
            # Work outside this capture (e.g. a nested SDK capture) can
            # advance the same owner without delivering a navigation ACK.
            old = next(
                (
                    c
                    for c in run.idle_journals
                    if c.instance == cursor.instance and c.agent == cursor.agent
                ),
                None,
            )
            route = run.journal_root(cursor)
            if launch is not None:
                _journal_child(run, route, launch)
            if old is not None:
                prior = run.idle_journals.pop(old)
                owner = _Scope(run, route)
                with _record(owner):
                    run.extension(
                        owner,
                        "session.continuation",
                        {
                            "gap": True,
                            "origin_trajectory_id": prior.uid,
                            "origin_revision_id": old.tip,
                            "target_revision_id": cursor.tip,
                        },
                    )
        if root:
            route.anchors.setdefault(cursor.tip, None)
    try:
        with _invoke(parent, route, ()):
            yield
    finally:
        with run.lock:
            # _invoke resolves explicit outcomes, exceptions and inferred stops
            # after the final ACK. Failed admission must not rewrite the old tip.
            if route.cursor.tip != cursor.tip:
                route.outcomes[route.cursor.tip] = route.status, route.error_code
            run.idle_journals[route.cursor] = route


@dataclass(frozen=True, slots=True)
class JournalCapture:
    run_id: str
    replacement: _Replacement | None
    outcome: tuple[str, str | None] | None


def journal_capture(*, compacted: bool) -> JournalCapture | None:
    """Bind a future acknowledgement to this run, not the eventual retry caller."""
    scope = _active()
    if scope is None:
        return None
    replacement = None
    outcome = None
    route = scope.trajectory
    if isinstance(route, _JournalRoot):
        if compacted:
            replacement = route.replacement
        route.replacement = None
        # Preserve the provider outcome before a storage error can overwrite it.
        if compacted or route.status is not None or route.last_model_stop is not None:
            outcome = route.status or route.inferred_status(), route.error_code
    return JournalCapture(scope.run.context.run_id, replacement, outcome)


def journal_commit(
    before: Cursor,
    after: Cursor,
    *,
    operation: str,
    reason: Literal["rewind", "switch"] | None = None,
    attempts: tuple[AttemptObserved, ...] = (),
    prompt: PromptMessageExtended | None = None,
    capture: JournalCapture | None = None,
) -> None:
    """Project a durable ACK, never a speculative history mutation."""
    scope = _active()
    if scope is None:
        return
    run = scope.run
    if capture is not None and capture.run_id != run.context.run_id:
        return
    with run.lock:
        if reason is not None:
            _journal_navigation(run, before, after, operation, reason)
            return

        route = scope.trajectory
        if not isinstance(route, _JournalRoot) or route.cursor != before:
            # A retry can acknowledge a paused invocation after its scope closed.
            route = run.idle_journals.pop(before, None)
            if route is None:
                if not attempts and prompt is None:
                    return
                route = run.journal_root(before)
            if capture is not None and capture.outcome is not None:
                route.status, route.error_code = capture.outcome
            run.idle_journals[after] = route

        owner = _Scope(run, route, parent=scope)
        with _record(owner):
            # The journal admits only typed prompts here. Do not infer a
            # background delivery from their text, even on a delayed ACK.
            if prompt is not None:
                run.user_input(route, prompt)
            if capture is not None and capture.replacement is not None:
                replacement = capture.replacement
                run.event(route, step=replacement.step)
                # A summary starts on the pre-edit head. A successful one
                # belongs to the replacement, even if that head is shared
                # with a branch that never compacted.
                run.event(replacement.summary_id, trajectory={"parent_event_id": route.head})
            route.advance(after)
            for attempt in attempts:
                link = {
                    "operation_id": operation,
                    "attempt_id": attempt.attempt,
                    "origin_action_id": attempt.origin.action,
                    "origin_branch_id": attempt.origin.branch,
                    "origin_revision_id": attempt.origin.revision,
                    "phase": "admitted" if attempt.usage is None else "observed",
                }
                if event := route.anchors.get(attempt.origin.revision):
                    link["origin_event_id"] = event
                run.extension(owner, "session.attempt", link)


def _journal_navigation(
    run: Capture, before: Cursor, after: Cursor, operation: str, reason: str
) -> None:
    origin = run.idle_journals.pop(before, None)
    if (
        origin is None
        or before.instance != after.instance
        or before.agent != after.agent
        or after.tip not in origin.anchors
    ):
        route = run.journal_root(after)
    else:
        route = origin
    run.idle_journals[after] = route
    owner = _Scope(run, route)
    with _record(owner):
        if route is origin:
            route.navigate(run, after)
        link: dict[str, object] = {
            "operation_id": operation,
            "origin_branch_id": before.branch,
            "origin_revision_id": before.tip,
            "target_branch_id": after.branch,
            "target_revision_id": after.tip,
            "reason": reason,
            "gap": route is not origin,
        }
        if origin is not None:
            link["origin_trajectory_id"] = origin.uid
        run.extension(owner, "session.navigation", link)


def input_message(message: PromptMessageExtended | str) -> None:
    scope = _active()
    if scope is None:
        return
    from fast_agent.constants import (
        FAST_AGENT_TOOL_MEDIA_MESSAGE,
        MCP_EVENTS_BLOCK_META,
        MCP_TASKS_BLOCK_META,
    )
    from fast_agent.integrations.hc_children import is_hc_message
    from fast_agent.mcp.background_wake import is_mcp_wake_message

    if not isinstance(message, str) and (
        message.role != "user"
        or message.is_template
        or message.tool_results
        or FAST_AGENT_TOOL_MEDIA_MESSAGE in (message.channels or {})
    ):
        return
    with _record(scope):
        # Wakeups are external lifecycle events, not additional human instructions.
        if not isinstance(message, str) and is_mcp_wake_message(message):
            blocks = [
                block
                for block in message.content
                if MCP_EVENTS_BLOCK_META not in (block.meta or {})
                and MCP_TASKS_BLOCK_META not in (block.meta or {})
            ]
            if not blocks:
                return
            message = message.model_copy(update={"content": blocks})
        if is_hc_message(message if isinstance(message, str) else message.first_text() or ""):
            scope.run.extension(scope, "hc.message", {})
            return
        scope.run.user_input(scope.trajectory, message)


def model_request(
    *,
    system_instructions: str | None,
    history: Sequence[PromptMessageExtended] = (),
    **data: object,
) -> None:
    """Snapshot initial instructions once, even when a route spans many turns."""
    scope = _active()
    if scope is None:
        return
    with _record(scope):
        from fast_agent.llm.usage_tracking import current_inference

        if request := current_inference():
            request.withhold_media = scope.run.exclude_tool_errors and any(
                result.is_error for msg in history for result in (msg.tool_results or {}).values()
            )
            if not request.withhold_media:
                request.image_links = scope.run.media.inputs(history)
        trajectory = scope.trajectory
        if not trajectory.seen_model_request:
            trajectory.seen_model_request = True
            if system_instructions:
                # User input or a delegation edge may already have opened the trajectory.
                scope.run.event(
                    trajectory, trajectory={"agent": {"system_instructions": system_instructions}}
                )
        scope.run.extension(scope, "model.request", data)


def timestamp() -> str | None:
    """Sample the journal clock at a provider boundary, before deferred serialization."""
    return _now() if enabled() else None


def model_started(response_id: str, *, model: str | None, dispatch: bool) -> str | None:
    """Time even a local inference, without declaring a dispatch for a possible replay."""
    start_time = timestamp()
    if dispatch and start_time is not None:
        model_progress(response_id, model=model, start_time=start_time)
    return start_time


def model_progress(
    response_id: str,
    *,
    model: str | None,
    usage: TurnUsage | None = None,
    partial: bool = False,
    start_time: str | None = None,
) -> None:
    """Write a recoverable step before dispatch and on each provider receipt.

    ATIF R5 merges by response_id even across overlapping calls. Keep an identity
    in metrics from the outset: an unfinished request must not imply zero cost.
    """
    scope = _active()
    if scope is None:
        return
    with _record(scope):
        from fast_agent.trace.mapping import progress_step

        step = progress_step(response_id, model, usage, partial=partial)
        if start_time is not None:
            step["start_time"] = start_time
        scope.run.event(scope.trajectory, response_id=response_id, step=step)


def model_returned(
    message: PromptMessageExtended,
    *,
    model: str | None = None,
    response_id: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    attempt_timing: InferenceTiming | None = None,
    request_duration_ms: float | None = None,
    failure: BaseException | None = None,
    input_images: dict[str, int] | None = None,
    usage: TurnUsage | None = None,
    partial: bool = False,
    repetition_guard: dict[str, object] | None = None,
) -> None:
    scope = _active()
    if scope is None:
        return
    with _record(scope):
        from fast_agent.constants import FAST_AGENT_SYNTHETIC_FINAL_CHANNEL
        from fast_agent.trace.mapping import agent_step

        if FAST_AGENT_SYNTHETIC_FINAL_CHANNEL in (message.channels or {}):
            return
        inference_id = response_id or uuid4().hex
        declarations = {
            call_id: f"{inference_id}:{i}" for i, call_id in enumerate(message.tool_calls or {})
        }
        step = agent_step(
            message,
            declarations,
            model,
            media=scope.run.media,
            live=response_id is not None,
            attempt_timing=attempt_timing,
            request_duration_ms=request_duration_ms,
            turn=usage,
            partial=partial,
            failure=failure,
            repetition_guard=repetition_guard,
        )
        scope.trajectory.last_model_stop = step["stop_reason"]
        if input_images is not None:
            step["extensions"]["ai.fast-agent"]["input_images"] = input_images
        # ATIF derives elapsed time from step bounds, not metrics.duration_ms.
        if start_time is not None:
            step.update(start_time=start_time, end_time=end_time or _now())
        elif end_time is not None:
            # Additional receipts without a dispatch are point observations.
            step.update(start_time=end_time, end_time=end_time)
        scope.trajectory.declarations = declarations if step.get("actions") else {}
        scope.run.event(scope.trajectory, response_id=inference_id, step=step)
        if (
            not scope.trajectory.incomplete_usage
            and step["extensions"]["ai.fast-agent"]["usage_status"] != "reported"
        ):
            # Native ATIF rollups sum known tokens, even when some are missing.
            # Mark that fact at both scopes without replacing the SDK's sums.
            scope.run.incomplete_usage(scope.trajectory)


def outcome(status: str, *, error_code: str | None = None) -> None:
    scope = _active()
    if scope is not None:
        scope.trajectory.status = "failed" if status == "error" else status
        scope.trajectory.error_code = error_code


def worker_output() -> Path | None:
    """Prepare an independent writer without turning a trace failure into a tool error."""
    scope = _active()
    if scope is not None:
        with _record(scope):
            from fast_agent.trace.writer import child_output

            return child_output(scope.run.context.output)
    return None


def note(kind: str, **data: object) -> None:
    """Record allowlisted metadata, never arbitrary provider objects or exceptions."""
    scope = _active()
    if scope is not None:
        with _record(scope):
            scope.run.extension(scope, kind, data)


def note_changed(kind: str, *, key: str, **data: object) -> None:
    """Suppress unchanged snapshots from a polled lifecycle source."""
    scope = _active()
    if scope is not None:
        with _record(scope):
            if scope.run.changed.get((kind, key)) != data:
                scope.run.extension(scope, kind, data)
                scope.run.changed[kind, key] = data


def observation_snapshot(message: PromptMessageExtended) -> dict[str, object] | None:
    """The observable subset a hook can change, detached from the live result."""
    scope = _active()
    if scope is None:
        return
    with _record(scope):
        from fast_agent.trace.mapping import (
            is_error_response,
            observation_action_result,
            observation_content_parts,
        )

        data: dict[str, object] = {}
        if not is_error_response(message):
            data["content"] = observation_content_parts(message.content)
        if message.tool_results:
            data["results"] = {
                k: observation_action_result(v, exclude_tool_errors=scope.run.exclude_tool_errors)
                for k, v in message.tool_results.items()
            }
        return data
    return None


def observation(kind: str, message: PromptMessageExtended) -> None:
    """A model-facing observation is not another inference or execution receipt."""
    data = observation_snapshot(message)
    if data is not None:
        note(kind, **data)


@contextmanager
def child(
    agent_name: str,
    *,
    reason: str = "subagent",
    prompt: str | None = None,
    call_id: str | None = None,
    inherit_input: bool = False,
) -> Generator[str | None, None, None]:
    parent = _active()
    if parent is None:
        yield None
        return
    trajectory = _Trajectory(agent_name)
    run = parent.run
    with _record(parent):
        edges = {"parent_trajectory_id": parent.trajectory.uid, "parent_reason": reason}
        # Extension-only dispatches cannot be resolved by a native ATIF reader.
        # Link to the nearest declaration; keep the exact inner edge below.
        action_id = parent.native_action_id
        if parent.action_id is None:
            action_id = parent.trajectory.declarations.get(call_id or "")
        if action_id:
            edges["parent_action_id"] = action_id
        if inherit_input and parent.trajectory.input_event_id:
            edges["parent_event_id"] = parent.trajectory.input_event_id
        elif (
            not action_id and isinstance(parent.trajectory, _JournalRoot) and parent.trajectory.head
        ):
            # Summary work starts before the replacement step and can fail.
            # Tie the attempt to the spawning event even if it is displaced.
            edges["parent_event_id"] = parent.trajectory.head
        run.start(trajectory, **edges)
        linked = reason == "subagent" and _canonical(
            "subagent",
            {"trajectory_id": trajectory.uid, "agent_name": agent_name, "prompt": prompt},
            update=False,
        )
        if parent.action_id and parent.action_id != action_id and not linked:
            # Another child or a different operation already occupies this action.
            run.extension(parent, "action.child", {"child_trajectory_id": trajectory.uid})
    with _bind(_Scope(run, trajectory, inherit_input=inherit_input, parent=parent)):
        try:
            yield trajectory.uid
        except BaseException as exc:
            trajectory.status = _failure(exc)
            raise
        finally:
            with _record(parent):
                run.event(trajectory, trajectory=trajectory.final_status())


def canonical(kind: str, **fields: object) -> None:
    """Describe an operation at dispatch."""
    _canonical(kind, fields, update=False)


def canonical_update(kind: str, **fields: object) -> None:
    """Complete an already-dispatched operation with observed results."""
    _canonical(kind, fields, update=True)


def worker_launched(terminal_id: str, name: str, prompt: str, uri: str | None) -> None:
    """Correlate the worker at launch, even if the initial message later fails."""
    linked = _canonical(
        "subagent",
        {"agent_name": name, "prompt": prompt, "uri": uri},
        update=False,
        task_id=terminal_id,
    )
    if not linked:
        # A host launch or another launch inside the same call has no free action.
        note("hc.launch", terminal_id=terminal_id, uri=uri)


def _canonical(
    kind: str, fields: dict[str, object], *, update: bool, task_id: str | None = None
) -> bool:
    """Add facts from a resolved implementation, never from the requested tool name.

    Emit a snapshot on each change so even a partial journal preserves dispatch
    evidence. MCP provenance can accompany one semantic variant. Nested Code
    Mode calls use their own extension ID, never the enclosing native action.
    """
    scope = _active()
    if scope is None or scope.action_id is None:
        return False
    with _record(scope):
        current = scope.canonical
        variant = current.get("type", "mcp_tool")
        if kind == "mcp_tool":
            key = "mcp"
            if key in current:
                return False
        else:
            # One declaration, one semantic operation. Never merge two child
            # launches, or attach a second command's exit to the first.
            if update:
                if kind != variant or scope.repeated_operation:
                    return False
            elif variant != "mcp_tool":
                if variant == kind:
                    scope.repeated_operation = True
                return False
            key = variant = kind
        details = {k: v for k, v in fields.items() if v is not None}
        updated = {**current, "type": variant, key: {**current.get(key, {}), **details}}
        if updated == current:
            return False
        scope.canonical = updated
        patch: dict[str, object] = {"canonical": updated}
        if task_id is not None:
            scope.task_id = task_id
        if scope.task_id is not None:
            patch["task_id"] = scope.task_id
        if scope.native_action_id == scope.action_id:
            scope.run.event(scope.trajectory, action={"action_id": scope.action_id, **patch})
        else:
            scope.run.extension(scope, "action.canonical", patch)
        return True
    return False


def _ignore_result(result: CallToolResult) -> None:
    pass


def reject_action(
    call_id: str, name: str, result: CallToolResult, *, reason: RejectionReason
) -> None:
    """Resolve a declaration without dispatching or attributing a nested rejection to its parent."""
    scope = _active()
    if scope is None:
        return
    run = scope.run
    with _record(scope):
        if native := scope.take_declaration(call_id):
            from fast_agent.trace.mapping import action_rejection

            fields = action_rejection(
                call_id,
                reason,
                result,
                exclude_tool_errors=run.exclude_tool_errors,
                media=run.media,
            )
            run.event(scope.trajectory, action={"action_id": native, **fields})
        else:
            run.extension(
                scope, "action.rejected", {"call_id": call_id, "name": name, "reason": reason}
            )


@contextmanager
def action(
    call_id: str,
    name: str,
    *,
    arguments: dict[str, Any] | None = None,
    local: bool = False,
) -> Generator[Callable[[CallToolResult], None], None, None]:
    """Bind a dispatch to its declaration before yielding to the execution task."""
    parent = _active()
    if parent is None:
        yield _ignore_result
        return
    run, trajectory = parent.run, parent.trajectory
    native = parent.take_declaration(call_id)
    uid = native or uuid4().hex
    scope = _Scope(
        run,
        trajectory,
        invoking=True,
        action_id=uid,
        native_action_id=native or parent.native_action_id,
        parent=parent,
    )
    with _record(parent):
        if native:
            run.event(trajectory, action={"action_id": uid, "start_time": _now()})
        else:
            # ATIF #42: a new standalone action after an outer update opens
            # a spurious agent step even when parent_action_id is supplied.
            data: dict[str, object] = {"name": name, "provider_call_id": call_id}
            if arguments is not None:
                from fast_agent.trace.mapping import tool_json

                data["arguments"] = tool_json(arguments)
            if parent.action_id:
                data["parent_action_id"] = parent.action_id
            run.extension(scope, "action.dispatched", data)

    received = False

    def receipt(result: CallToolResult) -> None:
        nonlocal received
        if received or not scope.active():
            return
        with _record(scope):
            from fast_agent.trace.mapping import action_result

            received = True
            fields = action_result(
                result,
                exclude_tool_errors=run.exclude_tool_errors,
                origin="local_tool" if local else "mcp",
                media=run.media,
            )
            if native:
                run.event(trajectory, action={"action_id": uid, "end_time": _now(), **fields})
            else:
                run.extension(scope, "action.received", {"media_version": 1, **fields})

    with _bind(scope):
        try:
            yield receipt
        except BaseException as exc:
            if not received:
                # A local executor raised; R2 can close the action without a
                # fabricated result. A cancelled or remote wait proves no such end.
                if native and local and isinstance(exc, Exception):
                    with _record(scope):
                        run.event(
                            trajectory,
                            action={
                                "action_id": uid,
                                "end_time": _now(),
                                "error": {"code": "tool_exception"},
                            },
                        )
                else:
                    note("action.interrupted", status=_failure(exc))
            raise


def compacted(
    summary_id: str,
    *,
    plan: CompactionPlan,
    trigger: str | None,
    strategy: str,
    summary: str | None,
    tokens_before: int | None,
    tokens_after_estimate: int,
) -> None:
    """A committed model-context replacement; the child owns all summary usage."""
    scope = _active()
    if scope is None:
        return
    with _record(scope):
        # These offsets index the pre-replacement *history*, not event/step IDs.
        # A run can start with an already hydrated prefix.
        details = {
            "version": 1,
            "strategy": strategy,
            "template_messages": len(plan.templates),
            "compacted_messages": len(plan.compact_region),
            "retained_prompt_index": plan.retained_prompt_index,
            "retained_prompt_messages": len(plan.retained_prompt),
            "tail_messages": len(plan.retained_tail),
            "tokens_after_estimate": tokens_after_estimate,
        }
        info = {
            "trigger": trigger,
            "boundary": "replace",
            "compaction_trajectory_id": summary_id,
            "summary": summary,
            "tokens_before": tokens_before,
            "extensions": {"ai.fast-agent": details},
        }
        step: dict[str, object] = {
            "source": "system",
            "compaction": {k: v for k, v in info.items() if v is not None},
        }
        # The summary inference happened, whether or not the replacement
        # survives. Only the journal's durable edit may announce replacement.
        if isinstance(scope.trajectory, _JournalRoot):
            scope.trajectory.replacement = _Replacement(summary_id, step)
        else:
            scope.run.event(scope.trajectory, step=step)
