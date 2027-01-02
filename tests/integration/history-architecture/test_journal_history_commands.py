"""The ordinary Live command path navigates the leased journal, not visible rows."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import closing
from io import StringIO
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from fast_agent.commands.context import StaticAgentProvider
from fast_agent.session.journal.runtime import LocalSession
from fast_agent.session.session_manager import SessionManager
from fast_agent.ui.live.command_io import LiveCommandIO
from fast_agent.ui.live.controller import LiveFrontendView, LiveSessionController
from fast_agent.ui.live.model import QueuedInputMessage, SessionActivityStore
from fast_agent.ui.live.plain import run_plain_input
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.prompt.completer import CompletionEngine
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.session.journal.storage import Journal

    type Chat = tuple[LiveSessionController, McpAgent, Journal, SessionManager]

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="journal requires POSIX storage"),
]


@pytest_asyncio.fixture
async def chat(workspace: Path) -> AsyncGenerator[Chat]:
    home = workspace / ".fast-agent"
    async with scripted_agent(None, 'await store("later", 7)', None, None) as (agent, llm):
        async with LocalSession.create(home, agent, workspace=workspace) as live:
            await live.send("first question")
            await live.send("second question")
            await live.compact(keep_turns=1)
            sid = live.session_id
        # Exercise the normal CLI's manager and command dispatch over the same store.
        with closing(
            SessionManager(
                cwd=workspace, home_override=home, session_format=9, retain_multiple=True
            )
        ) as manager:
            session = manager.load_session(sid)
            assert session is not None and session.journal is not None
            assert agent.context is not None
            agent.context.session_manager = manager
            store = SessionActivityStore()
            send = AsyncMock()
            controller = LiveSessionController(
                store=store,
                reducer=ActivityReducer(store),
                prompt_provider=StaticAgentProvider({agent.name: agent}),
                current_agent=agent.name,
                session_manager=manager,
                send_func=send,
            )
            yield controller, agent, session.journal, manager
            send.assert_not_awaited()
            assert llm.calls == 4


async def test_live_rewind_and_switch_across_compaction(chat: Chat) -> None:
    controller, agent, journal, manager = chat
    editor = Mock(spec=LiveFrontendView)
    editor.get_buffer.return_value = ""
    controller.attach_view(editor)
    messages: list[str] = []
    approvals: list[str] = []

    async def approve(
        prompt: str, options: Sequence[str], allow_cancel: bool, default: str | None
    ) -> str:
        assert default == "Cancel" and allow_cancel
        approvals.append(prompt)
        return options[-1]

    io = LiveCommandIO(
        agent_name=agent.name,
        store=controller.store,
        live_mode="scrollback",
        emit_callback=lambda m: messages.append(m.plain_text()),
        prompt_selection_callback=approve,
    )
    completer = CompletionEngine([agent.name], current_agent=agent.name, session_manager=manager)
    assert [c.text for c in completer.complete("/history rewind ")] == ["2", "1"]
    await controller.execute_turn("/history", command_io=io)
    assert "1. first question\n2. second question" in "\n".join(messages)
    controller.last_response = "old answer"
    await controller.execute_turn("/history rewind 2", command_io=io)
    assert journal.view.cursor(agent.name).branch == "b2"
    assert [m.first_text() for m in agent.message_history] == ["first question", "done"]
    assert agent.ptc_store is not None and not agent.ptc_store.keys()
    assert controller.last_response == ""
    assert controller.store.world.total_cost_usd == pytest.approx(0.04)
    assert len(controller.store.turns) == 1
    editor.set_buffer.assert_called_once_with("second question")
    assert [c.text for c in completer.complete("/history branch switch ")] == ["b1", "b2"]

    messages.clear()
    before = journal.view.sequence
    await controller.execute_turn("/history branches", command_io=io)
    await controller.execute_turn("/history branch show b1", command_io=io)
    assert journal.view.sequence == before
    assert "* b2" in messages[0] and "b1" in messages[1]
    assert "second question" not in "\n".join(messages)
    await controller.execute_turn("/history branch switch b1", command_io=io)
    assert journal.view.cursor(agent.name).branch == "b1"
    assert "later" in agent.ptc_store.keys()
    assert controller.store.world.total_cost_usd == pytest.approx(0.04)
    after = journal.view.sequence
    await controller.execute_turn("/history branch switch b1", command_io=io)
    assert journal.view.sequence == after
    assert len(approvals) == 2
    assert editor.set_buffer.call_count == 1


async def test_navigation_rejects_cancel_stale_picker_and_queued_wake(chat: Chat) -> None:
    controller, agent, journal, manager = chat
    session = manager.current_session
    assert session is not None
    initial = journal.view.cursor(agent.name)
    messages: list[str] = []
    choice = "cancel"

    async def confirm(
        prompt: str, options: Sequence[str], allow_cancel: bool, default: str | None
    ) -> str | None:
        if choice == "cancel":
            return default
        if choice == "wake":
            controller.store.queued_inputs.append(QueuedInputMessage("q", "mcp_wake", None, "data"))
        else:
            # The same tip is active again, but the picker no longer authorizes a move.
            from fast_agent.session.journal.conversation import preview

            await session.navigate(
                agent, journal.view.rewind(agent.name, journal.view.turns(agent.name)[0])
            )
            await session.navigate(agent, preview(journal.view, agent.name, "b1").selection)
        return options[-1]

    io = LiveCommandIO(
        agent_name=agent.name,
        store=controller.store,
        live_mode="fullscreen",
        emit_callback=lambda m: messages.append(m.plain_text()),
        prompt_selection_callback=confirm,
    )
    for text in ("/history branch switch", "/history branch switch missing", "/history rewind 2"):
        await controller.execute_turn(text, command_io=io)
        assert journal.view.cursor(agent.name) == initial
    assert "unchanged" in messages[-1]
    choice = "stale"
    await controller.execute_turn("/history rewind 1", command_io=io)
    assert journal.view.cursor(agent.name).branch == "b1"
    assert "stale" in messages[-1].lower()
    before = journal.view.sequence
    choice = "wake"
    await controller.execute_turn("/history branch switch b2", command_io=io)
    assert "queue" in messages[-1].lower()
    assert journal.view.sequence == before
    assert controller.store.queued_inputs[0].text == "data"


async def test_newer_draft_survives_rewind_to_empty_branch(chat: Chat) -> None:
    controller, agent, journal, _ = chat
    editor = Mock(spec=LiveFrontendView)
    editor.get_buffer.return_value = ""
    controller.attach_view(editor)

    async def confirm(
        prompt: str, options: Sequence[str], allow_cancel: bool, default: str | None
    ) -> str:
        editor.get_buffer.return_value = "newer draft"
        return options[-1]

    io = LiveCommandIO(live_mode="fullscreen", prompt_selection_callback=confirm)
    await controller.execute_turn("/history rewind 1", command_io=io)
    assert journal.view.cursor(agent.name).branch == "b2"
    assert not agent.message_history
    editor.set_buffer.assert_not_called()
    editor.set_toast.assert_called_once_with("Kept your newer draft.")


async def test_cancelling_during_install_refreshes_the_committed_branch(
    chat: Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.session.journal.conversation import Conversation

    controller, agent, journal, _ = chat
    controller.last_response = "old answer"
    installing, release = asyncio.Event(), asyncio.Event()
    install = Conversation.install

    async def delayed(self: Conversation, target: McpAgent) -> None:
        installing.set()
        await release.wait()
        await install(self, target)

    monkeypatch.setattr(Conversation, "install", delayed)
    command = asyncio.create_task(
        controller.execute_turn("/history rewind 2", command_io=LiveCommandIO())
    )
    try:
        await asyncio.wait_for(installing.wait(), timeout=5)
        command.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await command
    assert journal.view.cursor(agent.name).branch == "b2"
    assert len(controller.store.turns) == 1
    assert controller.last_response == ""


async def test_plain_rewind_prints_draft_without_consuming_following_command(
    chat: Chat, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    controller, agent, journal, _ = chat
    assert agent.context is not None and agent.context.config is not None
    commands = "/history rewind 1\n/history branches\n/history branch switch b1\n/exit\n"
    monkeypatch.setattr(sys, "stdin", StringIO(commands))
    await run_plain_input(controller, "", agent.context.config)
    output = capsys.readouterr().out
    assert "Unsent draft: first question" in output
    assert "* b2" in output and "Selected b1" in output
    assert journal.view.cursor(agent.name).branch == "b1"


async def test_shared_manager_targets_only_the_calling_attachment(chat: Chat) -> None:
    from fast_agent.commands.context import CommandContext, NonInteractiveCommandIOBase
    from fast_agent.commands.handlers.history import handle_history_rewind

    _, agent, journal, manager = chat
    owned = manager.current_session
    assert owned is not None
    sibling = manager.create_session()
    assert sibling.journal is not None
    before = sibling.journal.view.sequence
    ctx = CommandContext(
        agent_provider=StaticAgentProvider({agent.name: agent}),
        current_agent_name=agent.name,
        session_manager=manager,
        acp_session_id=journal.session_id,
        io=NonInteractiveCommandIOBase(),
    )
    outcome = await handle_history_rewind(ctx, agent_name=agent.name, turn_index=2)
    assert outcome.buffer_prefill == "second question"
    assert journal.view.cursor(agent.name).branch == "b2"
    assert manager.current_session is sibling
    assert sibling.journal.view.sequence == before

    manager.set_current_session(owned)
    ctx.acp_session_id = "missing"
    outcome = await handle_history_rewind(ctx, agent_name=agent.name, turn_index=1)
    assert outcome.buffer_prefill is None
    assert journal.view.cursor(agent.name).branch == "b2"


async def test_resume_menu_shortens_the_label_but_inserts_full_id(workspace: Path) -> None:
    from fast_agent.ui.prompt.completion_adapter import (
        CompletionAdapter,
        CompletionQuery,
        completion_frame,
    )

    with closing(
        SessionManager(cwd=workspace, home_override=workspace / ".fast-agent", session_format=9)
    ) as manager:
        title = "Comparing the context and sandbox across the two conversations"
        sid = manager.create_session(metadata={"title": title}).session_id
        manager.create_session()
        adapter = CompletionAdapter(agents=["coder"], session_manager=manager)
        prefix = "/session resume "
        choices, _ = adapter.query(CompletionQuery(prefix))
        (narrow,) = completion_frame(choices, cols=80).rows
        (wide,) = completion_frame(choices, cols=160).rows
        # The compact label must itself be a usable selector, not an ellipsis.
        assert narrow.label == wide.label and len(narrow.label) < len(sid)
        assert manager.resolve_session_name(narrow.label) == sid
        assert title in narrow.meta
        edit, _ = adapter.apply_candidate(prefix, len(prefix), choices, 0)
        assert edit.rstrip() == prefix + sid


async def test_clear_refuses_a_competing_install_without_discarding_live_rows(chat: Chat) -> None:
    controller, agent, journal, manager = chat
    messages: list[str] = []
    io = LiveCommandIO(
        agent_name=agent.name,
        store=controller.store,
        live_mode="scrollback",
        emit_callback=lambda m: messages.append(m.plain_text()),
    )
    session = manager.current_session
    assert session is not None
    before = journal.view.cursor(agent.name)
    original = list(agent.message_history)
    # The agent is being rebound by an attachment, not by this command.
    session._journal_moving = True
    try:
        await controller.execute_turn("/history clear", command_io=io)
        assert session._journal_moving
        assert "in progress" in "\n".join(messages)
        assert journal.view.cursor(agent.name) == before
        assert agent.message_history == original
    finally:
        session._journal_moving = False
    await controller.execute_turn("/history clear", command_io=io)
    assert not agent.message_history and journal.view.cursor(agent.name).branch == "b2"
    assert "remains on b1" in "\n".join(messages)
