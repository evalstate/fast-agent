"""The regular runner must journal the context its hooks actually leave behind."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.constants import FAST_AGENT_PROCESS_POLL_FOLD
from fast_agent.core.direct_factory import _apply_tool_hooks
from fast_agent.core.turn_scope import record_tool_completion
from fast_agent.history.process_poll_fold_audit import restore_process_poll_history
from fast_agent.mcp.prompt import Prompt
from fast_agent.session import SessionHydrationPolicy, SessionHydrator, SessionManager
from fast_agent.session.journal.catalog import Pinned
from tests.support.journal import scripted_agent
from tests.unit.fast_agent.history.test_process_poll_folding import _poll_request, _poll_result

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.session import Session

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="private POSIX journal"),
]


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Session]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(
        "fast_agent.integrations.herdr_session.report_session", lambda *_a, **_k: None
    )
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent", session_format=9)
    try:
        yield manager.create_session()
    finally:
        manager.close()


def _configure(agent: McpAgent, session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    context = agent.context
    assert context is not None and context.config is not None
    monkeypatch.setattr("fast_agent.hooks.session_history.get_current_context", lambda: context)
    context.session_manager = session.manager
    context.config.session_history = True
    context.config.compaction.auto = False
    agent.set_session_history_persistence_enabled(True)
    agent.load_message_history(
        [Prompt.user("A"), Prompt.assistant("one"), Prompt.user("B"), Prompt.assistant("two")]
    )
    _apply_tool_hooks(agent, agent.config, enable_session_history=True)


async def test_metered_replies_publish_usage_without_an_extra_save(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.session.journal import application

    async with scripted_agent(None, "1 + 1", None) as (agent, llm):
        _configure(agent, session, monkeypatch)
        await agent.send("warm up")
        assert session.journal is not None
        start = session.journal.view.sequence
        await agent.send("calculate")
        # Two model calls: each admission and reply must remain separate.
        # The stock hooks have no further changes to publish here.
        assert session.journal.view.sequence - start == 4
        saved = application.read_profile(session.directory)
        assert saved.analysis.usage_summary is not None
        assert saved.analysis.usage_summary.provider_attempts == llm.calls == 3
        assert saved.analysis.context_state[agent.name].context_tokens == 12
        assert len(application.read_snapshot(session.directory).view.attempts) == 3


async def test_usage_preview_failure_does_not_block_receipt(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.session.journal import application, managed_turn

    def unavailable(*args: object, **kwargs: object) -> None:
        raise ValueError("no preview")

    monkeypatch.setattr(managed_turn, "capture_usage_summary", unavailable)
    async with scripted_agent(None, enabled=False) as (agent, _):
        _configure(agent, session, monkeypatch)
        assert await agent.send("C") == "done"
        [attempt] = application.read_snapshot(session.directory).view.attempts.values()
        assert attempt.usage is not None


async def _check_restart(session: Session, agent: McpAgent, calls: int) -> None:
    """No extra save: the next invocation must not be needed to repair the selected tip."""
    assert session.journal is not None
    pinned = Pinned(session.journal.snapshot, agent.name)
    [turn] = pinned.history.turns()
    assert pinned.prompts() == ["C"]
    assert pinned.history.head().turn == turn
    assert not pinned.history.head().in_progress
    assert not pinned.history.head().pending
    await session.close_cleanly()
    reopened = session.manager.load_session(session.session_id)
    assert reopened is not None and reopened.journal is not None
    restored = Pinned(reopened.journal.snapshot, agent.name)
    assert restored.history.turns() == (turn,)
    async with scripted_agent(enabled=False) as (target, llm):
        target.load_message_history([Prompt.user("stale")])
        await SessionHydrator().hydrate_session(
            session=reopened,
            agents={target.name: target},
            fallback_agent_name=target.name,
            policy=SessionHydrationPolicy.for_refresh(),
        )
        assert llm.calls == 0
        assert target.usage_accumulator is not None
        assert [t.cost_usd for t in target.usage_accumulator.turns] == [0.01] * calls
        assert (
            target.message_history
            == restored.messages()
            == pinned.messages()
            == agent.message_history
        )


@pytest.mark.parametrize("stage", ["before", "after", "shorten", "complete"])
async def test_context_replacement_keeps_one_typed_turn(
    session: Session, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    async with scripted_agent(None, enabled=False) as (agent, llm):

        async def replace(_runner: object, _messages: object) -> None:
            history = agent.message_history
            if stage == "before":
                agent.load_message_history([Prompt.user("edited"), Prompt.assistant("ack")])
            elif stage == "after":
                agent.load_message_history([Prompt.user("edited"), *history[1:]])
            else:
                agent.load_message_history(history[-2:])

        agent.tool_runner_hooks = ToolRunnerHooks(
            before_llm_call=replace if stage == "before" else None,
            after_llm_call=replace if stage in ("after", "shorten") else None,
            after_turn_complete=replace if stage == "complete" else None,
        )
        _configure(agent, session, monkeypatch)
        assert (await agent.generate("C")).first_text() == "done"
        prefix = []
        if stage == "before":
            prefix = ["edited", "ack"]
        elif stage == "after":
            prefix = ["edited", "one", "B", "two"]
        assert [m.first_text() for m in agent.message_history] == [*prefix, "C", "done"]
        assert llm.calls == 1
        await _check_restart(session, agent, llm.calls)


@pytest.mark.parametrize(("count", "rewrite"), [(1, None), (9, None), (9, "replace"), (9, "empty")])
async def test_appended_deliveries_are_not_rewind_prompts(
    session: Session, monkeypatch: pytest.MonkeyPatch, count: int, rewrite: str | None
) -> None:
    from fast_agent.commands.context import (
        CommandContext,
        NonInteractiveCommandIOBase,
        StaticAgentProvider,
    )
    from fast_agent.commands.handlers.history import handle_history_rewind

    async with scripted_agent(None, enabled=False) as (agent, llm):
        if rewrite:

            async def replace(_runner: object, _messages: object) -> None:
                agent.load_message_history([Prompt.user("edited"), Prompt.assistant("ack")])

            agent.tool_runner_hooks = ToolRunnerHooks(before_llm_call=replace)
        _configure(agent, session, monkeypatch)
        if rewrite == "empty":
            agent.load_message_history([])
        # ToolRunner drains wakes into the very first request. More than eight
        # messages place the final background delivery in a separate chunk.
        wakes = [Prompt.user(f"<hc>delivery {i}</hc>") for i in range(count)]
        monkeypatch.setattr(agent.background_wake, "take_wake_messages", lambda: wakes)
        await agent.generate("typed question")
        assert session.journal is not None
        pinned = Pinned(session.journal.snapshot, agent.name)
        assert pinned.messages()[-2].first_text() == wakes[-1].first_text()
        assert pinned.prompts() == ["typed question"]

        ctx = CommandContext(
            agent_provider=StaticAgentProvider({agent.name: agent}),
            current_agent_name=agent.name,
            session_manager=session.manager,
            io=NonInteractiveCommandIOBase(),
        )
        outcome = await handle_history_rewind(ctx, agent_name=agent.name, turn_index=1)
        assert outcome.buffer_prefill == "typed question"
        assert llm.calls == 1


@pytest.mark.parametrize("fold", [False, True], ids=["trim_tool_history", "poll_folding"])
async def test_tool_history_rewrite_retains_pairs_and_receipts(
    session: Session, monkeypatch: pytest.MonkeyPatch, fold: bool
) -> None:
    count = 5 if fold else 2
    requests = [_poll_request(i) for i in range(1, count + 1)]
    async with scripted_agent(*requests, None, enabled=False) as (agent, llm):

        async def poll(request: PromptMessageExtended, **_kwargs: object) -> PromptMessageExtended:
            [call] = request.tool_calls or {}
            i = int(call.removeprefix("call-"))
            status = "completed" if i == count else "running"
            result = _poll_result(i, status=status, output_line_count=0)
            assert result.tool_results
            record_tool_completion(agent, call, result.tool_results[call])
            return result

        monkeypatch.setattr(agent, "run_tools", poll)
        agent.config.trim_tool_history = not fold
        _configure(agent, session, monkeypatch)
        assert agent.context is not None and agent.context.config is not None
        shell = agent.context.config.shell_execution
        shell.managed_process_poll_history_folding = "on" if fold else "off"
        assert (await agent.generate("C")).first_text() == "done"
        assert llm.calls == count + 1
        history = agent.message_history
        assert len(history) == 8
        assert list(history[-3].tool_calls or {}) == [f"call-{count}"]
        assert list(history[-2].tool_results or {}) == [f"call-{count}"]
        assert (FAST_AGENT_PROCESS_POLL_FOLD in (history[-2].channels or {})) == fold
        ids = [f"call-{i}" for i in range(1, count + 1)]
        if fold:
            expanded = restore_process_poll_history(history)
            assert [k for m in expanded for k in m.tool_calls or {}] == ids
            assert [k for m in expanded for k in m.tool_results or {}] == ids
        assert session.journal is not None
        revisions = session.journal.view.agents[agent.name].revisions.values()
        receipts = [r for rev in revisions for r in rev.receipts]
        assert sorted(r.call for r in receipts) == ids
        assert all(r.outcome == "completed" for r in receipts)
        await _check_restart(session, agent, llm.calls)
