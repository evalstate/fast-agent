"""Close an interrupted turn without ever repeating a model or tool request."""

from __future__ import annotations

import asyncio
from contextlib import closing
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from mcp_types import CallToolResult

from fast_agent.agents.tool_result_channels import build_tool_result_message
from fast_agent.mcp.helpers.content_helpers import text_content

from . import application
from .conversation import Objects, read_revision
from .messages import encode_messages
from .projection import Conflict
from .records import Batch, Receipt, Ref, Revised
from .sandbox import CapturedSandbox, SandboxScope, decode_sandbox, encode_sandbox

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session.session_manager import Session

    from .storage import Journal
    from .wire import Manifest


def repair(home: Path, workspace: Path, expected: Manifest, name: str) -> None:
    """Require the reviewed generation under a fresh, exclusive writer lease."""
    from fast_agent.session.session_manager import SessionManager

    with closing(SessionManager(cwd=workspace, home_override=home, session_format=9)) as manager:
        session = manager.load_session(
            expected.session_id, activate=False, expected_instance=expected.instance
        )
        if (
            session is None
            or session.journal is None
            or session.journal.snapshot.manifest != expected
        ):
            raise Conflict("session changed; review the interrupted turn again")
        journal = session.journal
        _close_turn(journal, workspace, name)


def _close_turn(journal: Journal, workspace: Path, name: str) -> None:
    view = journal.view
    if name not in view.agents:
        raise Conflict("no such agent in this journal")
    history = view.agents[name]
    head = history.head()
    if not head.in_progress:
        raise Conflict("no interrupted turn for this agent")

    cursor = view.cursor(name)
    image = read_revision(journal.snapshot, workspace, name, cursor.tip).sandbox
    revision = uuid4().hex
    scope = SandboxScope(workspace, journal.snapshot.path, name, view.instance, revision)
    objects = Objects()
    sandbox = encode_sandbox(image.store, image.bindings, scope, objects.put)
    if head.root.registry is not None:
        if not isinstance(sandbox.registry, Ref):
            raise Conflict("could not reseal helpers")
        decode_sandbox(sandbox, scope, objects.data.__getitem__, output_index=history.output_index)

    messages = head.root.messages
    if head.pending:
        note = "Interrupted before a receipt was saved. Outcome unknown; check effects before retrying."
        result = build_tool_result_message(
            {
                key: CallToolResult(content=[text_content(note)], is_error=True)
                for key in head.pending
            }
        )
        messages += encode_messages([result], objects.put)
    event = Revised(
        cursor=cursor,
        revision=revision,
        turn=head.turn,
        cause="cancelled",
        root=sandbox.model_copy(update={"messages": messages, "archives": head.root.archives}),
        receipts=tuple(Receipt(call=key, outcome="unknown") for key in head.pending),
    )
    # A dedicated journal must remain usable by the dedicated host.
    if view.profile is None:
        journal.commit_sync(
            Batch(instance=view.instance, events=(event,)), tuple(objects.data.values())
        )
    else:
        profile = application.profile(journal.snapshot)
        profile.last_activity = datetime.now(UTC)
        application.publish(journal, profile, (event,), objects)


def _reseal(session: Session, journal: Journal, name: str) -> None:
    """The source is memory bound to this lease and tip, never saved helper text."""
    cursor = journal.view.cursor(name)
    head = journal.view.agents[name].head()
    trusted = session._journal_unsealed.get(name)
    if trusted is None or trusted[0] != cursor.tip:
        raise Conflict("cannot recover unavailable helpers without the original live session")
    revision = uuid4().hex
    scope = SandboxScope(
        session.manager.workspace_dir, session.directory, name, cursor.instance, revision
    )
    objects = Objects()
    root = CapturedSandbox(head.root, trusted[1]).bind(scope, objects.put)
    if not isinstance(root.registry, Ref):
        raise Conflict("cannot seal live helpers; restore key access and retry")
    with journal.snapshot.reader() as read:
        decode_sandbox(
            root,
            scope,
            lambda ref: objects.data[ref] if ref in objects.data else read(ref),
            output_index=journal.view.agents[name].output_index,
        )
    event = Revised(
        cursor=cursor,
        revision=revision,
        turn=head.turn,
        root=root,
        cause="reseal",
        pending=head.pending,
    )
    application.publish(journal, application.profile(journal.snapshot), (event,), objects)
    del session._journal_unsealed[name]


async def recover_live(session: Session, agent: AgentProtocol) -> None:
    """Fence the same writer as checkout, retry storage only and install the verified tip."""
    from fast_agent.session.locking import SessionClosedError

    from .managed import checkout

    journal = session.journal
    assert journal is not None
    async with checkout(session, agent) as target:
        name = agent.name
        workspace = session.manager.workspace_dir

        def commit() -> None:
            with session._commit_lock:
                if not session._gate.can_commit():
                    raise SessionClosedError(session.session_id)
                journal.retry_pending_sync()
                history = journal.view.agents[name]
                if history.head().root.registry == "unavailable":
                    _reseal(session, journal, name)
                if history.head().in_progress:
                    _close_turn(journal, workspace, name)
                session._snapshot = application.profile(journal.snapshot)
                session._last_save_prompt = session.snapshot.metadata.last_user_prompt

        await asyncio.to_thread(commit)
        try:
            image = await asyncio.to_thread(
                read_revision, journal.snapshot, workspace, name, journal.view.cursor(name).tip
            )
            await image.install(target)
        except BaseException:
            session.abort()
            raise
