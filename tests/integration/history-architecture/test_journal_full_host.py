"""The default application manager and ordinary McpAgent runner share one durable turn."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager, closing
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest

from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.commands.context import (
    CommandContext,
    NonInteractiveCommandIOBase,
    StaticAgentProvider,
)
from fast_agent.commands.handlers.history import (
    handle_history_clear_all,
    handle_history_clear_last,
    handle_history_fix,
    handle_history_load,
)
from fast_agent.hooks import session_history
from fast_agent.hooks.hook_context import HookContext
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc.store import SandboxStore
from fast_agent.session.hydrator import SessionHydrator
from fast_agent.session.journal import application, catalog, local
from fast_agent.session.journal.conversation import preview, read_revision, read_spend
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import Batch, ChildAttempt, ChildObserved, Origin
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.snapshot import SessionChildLinkSnapshot
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_inspector_lines
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.agents.tool_runner import ToolRunner
    from fast_agent.session.session_manager import Session
    from fast_agent.types import PromptMessageExtended
    from tests.support.journal import Reply, Scripted


pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="the local POSIX default is journal v9"),
]

_WRITE = 'await store("answer", 42)\nawait load("answer")'


@pytest.fixture(autouse=True)
def default_format(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_AGENT_SESSION_FORMAT", raising=False)


@asynccontextmanager
async def _host(
    workspace: Path, *replies: Reply, sid: str | None = None
) -> AsyncGenerator[tuple[Session, McpAgent, Scripted]]:
    home = workspace / ".fast-agent"
    with closing(SessionManager(cwd=workspace, home_override=home)) as manager:
        async with scripted_agent(*replies) as (agent, llm):
            context = agent.context
            assert context is not None and context.config is not None
            context.session_manager = manager
            context.config.session_history = True
            agent.set_session_history_persistence_enabled(True)
            # The ordinary save hook consults the application's context for its settings.
            with patch.object(session_history, "get_current_context", return_value=context):
                session = manager.create_session() if sid is None else manager.load_session(sid)
                assert session is not None and session.journal is not None
                assert session.directory == home / "sessions-v9" / session.session_id
                if sid is not None:
                    result = await SessionHydrator().hydrate_session(
                        session=session, agents={agent.name: agent}, fallback_agent_name=agent.name
                    )
                    assert not result.warnings
                    assert result.loaded_agents[agent.name] == session.directory / "session.json"
                    assert llm.calls == 0
                yield session, agent, llm


def _cold(session: Session) -> catalog.Pinned:
    return catalog.pin(local.recover(session.directory, use_checkpoint=False))


def _replay(session: Session, agent: McpAgent, attempts: int) -> catalog.Pinned:
    saved = _cold(session)
    assert session.journal is not None and session.journal.snapshot == saved.snapshot
    assert [m.model_dump(mode="json") for m in saved.messages()] == [
        m.model_dump(mode="json") for m in agent.message_history
    ]
    assert len(saved.snapshot.view.attempts) == attempts
    assert [t.cost_usd for t in read_spend(saved.snapshot).turns] == [0.01] * attempts
    usage = agent.usage_accumulator
    assert usage is not None and usage.summary.provider_attempts == attempts
    assert usage.summary.total == 12 * attempts

    profile = application.profile(saved.snapshot)
    saved_agent = profile.continuation.agents[agent.name]
    assert profile.schema_version == 9 and saved_agent.journal
    assert saved_agent.history_file is None and saved_agent.ptc_store_file is None
    assert not any(session.directory.glob("history_*.json"))
    assert not any(session.directory.glob("ptc_store_*.json"))
    assert not (session.manager.home_dir / "sessions").exists()
    return saved


@pytest.mark.parametrize("passthrough", [True, False])
async def test_terminal_tool_batch_does_not_add_an_attempt(
    workspace: Path, passthrough: bool
) -> None:
    from fast_agent.llm.request_params import RequestParams

    async with _host(workspace, _WRITE) as (session, agent, llm):
        sid = session.session_id
        params = (
            RequestParams(tool_result_mode="passthrough")
            if passthrough
            else RequestParams(max_iterations=0)
        )
        await agent.generate("terminal tools", params)
        saved = _replay(session, agent, 1)
        head = saved.history.head()
        assert head.cause == ("completed" if passthrough else "failed")
        assert not head.pending and not head.in_progress
        assert [r.outcome for r in head.receipts] == ["completed"]
        assert llm.calls == 1
        assert len(agent.message_history) == (4 if passthrough else 3)
    async with _host(workspace, sid=sid) as (session, agent, llm):
        assert _replay(session, agent, 1).history.head() == head
        assert llm.calls == 0


async def test_failed_continuation_keeps_consumed_queue(workspace: Path) -> None:
    from fast_agent.core.queued_input import queued_input_source

    async with _host(workspace, _WRITE) as (session, agent, llm):
        sid = session.session_id

        async def fail(runner: ToolRunner, _msgs: object) -> None:
            if runner.iteration:
                raise RuntimeError("stop after queue consumption")

        agent.tool_runner_hooks = ToolRunnerHooks(before_llm_call=fail)
        with queued_input_source(agent, lambda: ["again", "again"]):
            with pytest.raises(RuntimeError, match="stop after queue consumption"):
                await agent.generate("first")
        saved = _replay(session, agent, 1)
        assert saved.history.head().cause == "failed"
        assert saved.messages()[-3].tool_results
        assert [m.first_text() for m in saved.messages()[-2:]] == ["again", "again"]
        assert llm.calls == 1
    async with _host(workspace, None, sid=sid) as (session, agent, llm):
        await agent.generate("next")
        history = _replay(session, agent, 2).messages()
        assert sum(bool(m.tool_results) for m in history) == 1
        assert sum(m.first_text() == "again" for m in history) == 2
        assert llm.calls == 1


@pytest.mark.parametrize("replace", [True, False])
@pytest.mark.parametrize("phase", ["after_llm_call", "before_tool_call"])
async def test_late_hook_cannot_resurrect_or_cross_sessions(
    workspace: Path, replace: bool, phase: str
) -> None:
    async with _host(workspace, _WRITE, None) as (session, agent, llm):
        manager = session.manager
        arrived, proceed = asyncio.Event(), asyncio.Event()

        async def hold(_runner: ToolRunner, _reply: PromptMessageExtended) -> None:
            arrived.set()
            await proceed.wait()

        agent.tool_runner_hooks = (
            ToolRunnerHooks(after_llm_call=hold)
            if phase == "after_llm_call"
            else ToolRunnerHooks(before_tool_call=hold)
        )
        task = asyncio.create_task(agent.send("private to original"))
        await asyncio.wait_for(arrived.wait(), timeout=5)
        if replace:
            target = manager.create_session()
        else:
            manager.close()
            target = None
        proceed.set()
        from fast_agent.session.locking import SessionClosedError

        with pytest.raises(SessionClosedError):
            await task
        assert llm.calls == 1
        assert manager.current_session is target
        assert len(manager.list_sessions(include_empty=True)) == (2 if replace else 1)
        if target is not None:
            cold = local.recover(target.directory, use_checkpoint=False)
            assert not cold.view.agents
            assert not cold.view.attempts


async def test_committed_prompt_request_and_receipt_precede_their_effects(workspace: Path) -> None:
    async with _host(workspace, _WRITE, None) as (session, agent, llm):
        inferences: list[catalog.Pinned] = []
        dispatches: list[catalog.Pinned] = []
        completed: list[catalog.Pinned] = []
        answer = llm._apply_prompt_provider_specific

        async def infer(*args: Any, **kwargs: Any) -> PromptMessageExtended:
            inferences.append(_cold(session))
            return await answer(*args, **kwargs)

        async def before_tool(runner: ToolRunner, message: PromptMessageExtended) -> None:
            dispatches.append(_cold(session))

        async def after_turn(runner: ToolRunner, message: PromptMessageExtended) -> None:
            completed.append(_cold(session))
            # Usage is already durable with the reply. Give the hook an actual
            # metadata change to save, independent of the transcript.
            agent.set_instruction("Updated by the completion hook")
            await session_history.save_session_history(
                HookContext(runner, agent, message, hook_type="after_turn_complete")
            )

        agent.tool_runner_hooks = ToolRunnerHooks(
            before_tool_call=before_tool, after_turn_complete=after_turn
        )
        with patch.object(llm, "_apply_prompt_provider_specific", infer):
            reply = await agent.generate(Prompt.user("write"))
        assert reply.first_text() == "done" and llm.calls == 2
        first, followup = inferences
        (request,) = dispatches
        (closed,) = completed
        assert first.prompts() == ["write"] and first.history.head().in_progress
        (attempt,) = first.snapshot.view.attempts.values()
        assert attempt.usage is None and attempt.origin.revision == first.cursor.tip
        assert request.history.head().pending == ("call",)
        assert request.messages()[-1].tool_calls
        assert request.snapshot.view.attempts[attempt.attempt].usage is not None

        result = followup.history.head()
        assert result.in_progress and not result.pending
        assert [(r.call, r.outcome) for r in result.receipts] == [("call", "completed")]
        assert followup.messages()[-1].tool_results
        _, next_attempt = followup.snapshot.view.attempts.values()
        assert next_attempt.usage is None and next_attempt.origin.revision == followup.cursor.tip
        restored = read_revision(followup.snapshot, workspace, agent.name, followup.cursor.tip)
        store = restored.sandbox.store
        assert store is not None and await store.functions()["load"]("answer") == 42

        # The stock save hook can update the profile, not turn the reply into an edit.
        saved = _replay(session, agent, 2)
        assert saved.snapshot.view.sequence > closed.snapshot.view.sequence
        profile = application.profile(saved.snapshot)
        assert profile.continuation.agents[agent.name].resolved_prompt == agent.instruction
        closed_summary = application.profile(closed.snapshot).analysis.usage_summary
        assert closed_summary is not None and closed_summary.provider_attempts == 2
        assert saved.history == closed.history and saved.history.head().cause == "completed"
        assert saved.history.turns() == first.history.turns()
        assert saved.prompts() == ["write"]


async def test_resume_restores_reply_context_not_transcript_size_or_latest_spend(
    workspace: Path,
) -> None:
    async with _host(workspace, None, None) as (session, agent, llm):
        sid = session.session_id
        journal = session.journal
        assert journal is not None
        respond = llm._apply_prompt_provider_specific

        async def metered(*args: Any, **kwargs: Any) -> PromptMessageExtended:
            reply = await respond(*args, **kwargs)
            llm.usage_accumulator.turns[-1].context_tokens = llm.calls * 100
            return reply

        with patch.object(llm, "_apply_prompt_provider_specific", metered):
            await agent.send("long serialized history " * 500)
            await agent.send("next")
        assert llm.usage_accumulator.current_context_tokens == 200
        before_second = journal.view.agents[agent.name].turns()[-1]
        await session.navigate(agent, journal.view.rewind(agent.name, before_second))
        assert llm.usage_accumulator.current_context_tokens == 100

    async with _host(workspace, sid=sid) as (session, agent, llm):
        usage = llm.usage_accumulator
        usage.set_context_window_size(1000)
        assert usage.context_usage_percentage == 10
        assert len(usage.turns) == 2
        assert session.journal is not None
        await session.navigate(agent, preview(session.journal.view, agent.name, "b1").selection)
        assert usage.current_context_tokens == 200
        assert not llm.calls


async def test_rewind_restart_and_switch_restore_helpers_without_repeating_work(
    workspace: Path,
) -> None:
    define = '@persist\ndef twice(n: int): return n * 2\nawait store("seed", 21)'
    change = 'await forget_helper("twice")\nawait store("seed", 99)'
    use = 'await store("answer", twice(await load("seed")))'
    async with _host(workspace, define, None, change, None) as (session, agent, llm):
        sid = session.session_id
        journal = session.journal
        assert journal is not None
        assert await agent.send("A") == "done"
        a = _replay(session, agent, 2)
        assert await agent.send("B") == "done"
        b = _replay(session, agent, 4)
        assert b.prompts() == ["A", "B"]
        assert agent.ptc_store is not None and agent.ptc_store.function_state is None
        before_b = b.history.turns()[-1]
        await session.navigate(agent, journal.view.rewind(agent.name, before_b))
        rewound = _replay(session, agent, 4)
        assert rewound.cursor.branch == "b2" and rewound.cursor.tip == a.cursor.tip
        assert rewound.prompts() == ["A"] and llm.calls == 4

    # No explicit save on exit. The selected helper and *all* spend must survive.
    async with _host(workspace, use, None, None, sid=sid) as (session, agent, llm):
        journal = session.journal
        assert journal is not None
        assert _replay(session, agent, 4).cursor == rewound.cursor
        store = agent.ptc_store
        assert store is not None and await store.functions()["load"]("seed") == 21
        assert store.function_state is not None
        hook = AsyncMock()
        agent.tool_runner_hooks = ToolRunnerHooks(after_turn_complete=hook)
        with patch.object(agent, "run_tools", wraps=agent.run_tools) as dispatch:
            assert await agent.send("C") == "done"
            c = _replay(session, agent, 6)
            assert await store.functions()["load"]("answer") == 42
            await session.navigate(agent, preview(journal.view, agent.name, "b1").selection)
            assert _replay(session, agent, 6).cursor.tip == b.cursor.tip
            assert store.keys() == ("seed",) and await store.functions()["load"]("seed") == 99
            assert store.function_state is None

            stale = preview(journal.view, agent.name, "b2").selection
            assert await agent.send("D") == "done"
            with pytest.raises(Conflict):
                await session.navigate(agent, stale)
            assert journal.view.cursor(agent.name).branch == "b1"
            await session.navigate(agent, preview(journal.view, agent.name, "b2").selection)
            selected = _replay(session, agent, 7)
            assert selected.cursor.tip == c.cursor.tip
            assert selected.prompts() == ["A", "C"]
            assert selected.prompts("b1") == ["A", "B", "D"]
            assert await store.functions()["load"]("answer") == 42
            origins = [a.origin.branch for a in selected.snapshot.view.attempts.values()]
            assert origins == ["b1"] * 4 + ["b2"] * 2 + ["b1"]
            assert (llm.calls, dispatch.await_count, hook.await_count) == (3, 1, 2)


def _cost_inspector(session: Session, agent: McpAgent) -> tuple[str, SessionActivityStore]:
    store = SessionActivityStore()
    ActivityReducer(store).rehydrate_from_agent(
        StaticAgentProvider({agent.name: agent}), agent.name, session_manager=session.manager
    )
    header = render_inspector_lines(store, cols=90, tab="cost")[1].plain
    return header, store


async def test_builtin_subagent_spend_survives_rewind_checkout_and_reopen(workspace: Path) -> None:
    def assert_spend(session: Session, agent: McpAgent) -> None:
        header, store = _cost_inspector(session, agent)
        assert header.split()[-1] == "$0.2000"
        assert store.world.total_cost_status == "priced"
        assert store.world.unpriced_calls == 0
        (worker,) = store.world.worker_totals
        assert worker.calls == 2 and worker.cost_usd == pytest.approx(0.19)

    async with _host(workspace, None) as (session, agent, _):
        sid = session.session_id
        await agent.send("delegate")
        journal = session.journal
        assert journal is not None
        for name, cost in [("mirrored", 0.07), ("independent", 0.12)]:
            child = session.manager.create_child_session(
                session,
                SessionChildLinkSnapshot(
                    parent_session_id=sid,
                    parent_agent_name=agent.name,
                    parent_tool_call_id=name,
                    tool_name="subagent",
                ),
                alias_slug=name,
            )
            async with scripted_agent(None, name=name) as (helper, llm):
                await helper.send("job")
                llm.usage_accumulator.turns[0].cost_usd = cost
                await child.save_history(helper)
                agent.merge_subagent_usage_from(helper)

            if name == "mirrored":
                # This child's receipt is already in the parent ledger.
                assert child.journal is not None
                snapshot = child.journal.snapshot
                (receipt,) = snapshot.view.attempts.values()
                source = ChildAttempt(session_id=child.session_id, attempt=receipt.attempt)
                launch = ChildObserved(
                    origin=Origin.at(journal.view.cursor(agent.name), name),
                    session_id=source.session_id,
                    instance=snapshot.view.instance,
                    through_seq=snapshot.view.sequence,
                    segment=snapshot.chain[-1].segment.digest,
                )
                mirrored = receipt.model_copy(
                    update={
                        "origin": launch.origin,
                        "attempt": source.key(launch.instance),
                        "child": source,
                    }
                )
                assert receipt.usage is not None
                with snapshot.reader() as read:
                    payload = read(receipt.usage)
                await journal.commit(
                    Batch(instance=journal.view.instance, events=(launch, mirrored)), (payload,)
                )
        assert_spend(session, agent)

        turn = journal.view.agents[agent.name].turns()[0]
        await session.navigate(agent, journal.view.rewind(agent.name, turn))
        assert not agent.message_history
        assert_spend(session, agent)
        await session.navigate(agent, preview(journal.view, agent.name, "b1").selection)
        assert agent.message_history
        assert_spend(session, agent)
        await session.navigate(agent, preview(journal.view, agent.name, "b2").selection)
        assert not agent.message_history
        assert_spend(session, agent)

    async with _host(workspace, sid=sid) as (session, agent, _):
        assert not agent.message_history
        assert_spend(session, agent)


@pytest.mark.parametrize("retry_cost", [0.03, 0.0])
async def test_cost_inspector_counts_admitted_attempt_without_receipt(
    workspace: Path, retry_cost: float
) -> None:
    def assert_spend(session: Session, agent: McpAgent) -> None:
        header, store = _cost_inspector(session, agent)
        assert "1 unpriced" in header
        assert store.world.unpriced_calls == 1
        assert store.world.total_cost_status == ("partial" if retry_cost else "unpriced")
        assert store.world.total_cost_usd == retry_cost
        assert (store.world.total_input_tokens, store.world.total_output_tokens) == (20, 4)

    async with _host(workspace, TimeoutError("billed retry"), None) as (session, agent, llm):
        sid = session.session_id
        llm.retry_count = 1
        llm.retry_backoff_seconds = 0
        respond = llm._apply_prompt_provider_specific

        async def metered(*args: Any, **kwargs: Any) -> PromptMessageExtended:
            try:
                return await respond(*args, **kwargs)
            finally:
                llm.usage_accumulator.turns[-1].cost_usd = retry_cost if llm.calls == 1 else 0.0

        with patch.object(llm, "_apply_prompt_provider_specific", metered):
            await agent.send("retry and recover")
        _, store = _cost_inspector(session, agent)
        assert store.world.total_cost_status == ("priced" if retry_cost else "free")
        assert store.world.unpriced_calls == 0

        llm.retry_count = 0
        with (
            patch.object(
                llm, "_apply_prompt_provider_specific", side_effect=RuntimeError("no receipt")
            ),
            pytest.raises(RuntimeError, match="no receipt"),
        ):
            await agent.send("unknown")
        assert_spend(session, agent)
        async with scripted_agent(name="other") as (other, _):
            _, store = _cost_inspector(session, other)
            assert store.world.unpriced_calls == 0
            assert store.world.total_cost_usd == 0.0

        journal = session.journal
        assert journal is not None
        turn = journal.view.agents[agent.name].turns()[0]
        await session.navigate(agent, journal.view.rewind(agent.name, turn))
        assert_spend(session, agent)

    async with _host(workspace, sid=sid) as (session, agent, _):
        assert_spend(session, agent)


@pytest.mark.parametrize("tool_error", [False, True])
async def test_failed_followup_preserves_actual_tool_receipt_and_store_on_restart(
    workspace: Path, tool_error: bool
) -> None:
    code = _WRITE + ("\n1 / 0" if tool_error else "")
    async with _host(workspace, code, RuntimeError("followup failed")) as (session, agent, llm):
        sid = session.session_id
        with pytest.raises(RuntimeError, match="followup failed"):
            await agent.send("write")
        saved = _replay(session, agent, 2)
        head = saved.history.head()
        assert head.cause == "failed" and not head.pending and not head.in_progress
        (receipt,) = [r for rev in saved.history.revisions.values() for r in rev.receipts]
        assert receipt.call == "call" and receipt.outcome == (
            "error" if tool_error else "completed"
        )
        (results,) = [m.tool_results for m in saved.messages() if m.tool_results]
        assert results["call"].is_error == tool_error and llm.calls == 2

    async with _host(workspace, None, sid=sid) as (session, agent, llm):
        assert _replay(session, agent, 2).history.head() == head
        store = agent.ptc_store
        assert store is not None and await store.functions()["load"]("answer") == 42
        with patch.object(agent, "run_tools", wraps=agent.run_tools) as dispatch:
            assert await agent.send("fresh") == "done"
        dispatch.assert_not_called()
        assert llm.calls == 1 and _replay(session, agent, 3).prompts() == ["write", "fresh"]


@pytest.mark.parametrize("veto", [True, False])
async def test_synthetic_tool_error_is_not_a_completion_receipt(
    workspace: Path, veto: bool
) -> None:
    async with _host(workspace, _WRITE) as (session, agent, llm):
        if veto:
            agent.tool_runner_hooks = ToolRunnerHooks(
                before_tool_call=AsyncMock(side_effect=ValueError("hook veto"))
            )
        with patch.object(agent, "run_tools", side_effect=RuntimeError("lost reply")) as invoke:
            await agent.send("try")
        assert invoke.await_count == (0 if veto else 1) and llm.calls == 1
        saved = _replay(session, agent, 1)
        head = saved.history.head()
        assert head.cause == "failed" and not head.pending
        (receipt,) = head.receipts
        assert receipt.call == "call" and receipt.outcome == ("skipped" if veto else "unknown")
        results = saved.messages()[-1].tool_results
        assert results and results["call"].is_error


@pytest.mark.parametrize(
    ("stage", "outcome"), [("before", "skipped"), ("inside", "unknown"), ("after", "completed")]
)
async def test_task_cancellation_distinguishes_dispatch_from_return(
    workspace: Path, stage: str, outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reached = asyncio.Event()

    async def park(*args: object, **kwargs: object) -> None:
        reached.set()
        await asyncio.Event().wait()

    async with _host(workspace, _WRITE) as (session, agent, llm):
        sid = session.session_id
        with monkeypatch.context() as m:
            if stage == "inside":
                # The cell has already written the value, but has not returned a receipt.
                m.setattr(SandboxStore, "_load", park)
            else:
                agent.tool_runner_hooks = ToolRunnerHooks(
                    before_tool_call=park if stage == "before" else None,
                    after_tool_call=park if stage == "after" else None,
                )
            async with asyncio.timeout(15), asyncio.TaskGroup() as group:
                task = group.create_task(agent.send("interrupt"))
                await reached.wait()
                pending = _cold(session)
                assert pending.history.head().pending == ("call",)
                move = pending.snapshot.view.rewind(agent.name, pending.history.turns()[0])
                with pytest.raises(Conflict):
                    await session.navigate(agent, move)
                task.cancel()
        assert task.cancelled() and agent.last_turn_cancelled and llm.calls == 1
        closed = _replay(session, agent, 1)
        head = closed.history.head()
        assert head.cause == "cancelled" and not head.in_progress and not head.pending
        assert [(r.call, r.outcome) for r in head.receipts] == [("call", outcome)]
        results = closed.messages()[-1].tool_results
        assert results and results["call"].is_error == (stage != "after")

    async with _host(workspace, sid=sid) as (session, agent, llm):
        restored = _replay(session, agent, 1)
        assert restored.history == closed.history and restored.prompts() == ["interrupt"]
        store = agent.ptc_store
        assert store is not None
        if stage == "before":
            assert not store.keys()
        else:
            assert await store.functions()["load"]("answer") == 42
        assert head.turn is not None
        await session.navigate(agent, restored.snapshot.view.rewind(agent.name, head.turn))
        assert not store.keys() and not agent.message_history and llm.calls == 0
        assert not _replay(session, agent, 1).prompts()


def _commands(session: Session, agent: McpAgent) -> CommandContext:
    return CommandContext(
        agent_provider=StaticAgentProvider({agent.name: agent}),
        current_agent_name=agent.name,
        session_manager=session.manager,
        io=NonInteractiveCommandIOBase(),
    )


async def test_history_clear_and_load_are_independent_durable_baselines(workspace: Path) -> None:
    from fast_agent.history.history_exporter import HistoryExporter
    from fast_agent.session.journal.maintenance import maintain

    define = '@persist\ndef twice(n: int): return n * 2\nawait store("seed", 21)'
    async with _host(workspace, define, None) as (session, agent, llm):
        sid = session.session_id
        await agent.send("first")
        ctx = _commands(session, agent)
        store = agent.ptc_store
        assert store is not None and store.function_state and store.keys()
        filename = await HistoryExporter.save(agent, str(workspace / "log.json"))
        cleared = await handle_history_clear_all(ctx, agent_name=agent.name)
        assert cleared.requires_refresh, cleared.messages
        assert "b1" in cleared.messages[0].text
        empty = _replay(session, agent, 2)
        assert empty.cursor.branch == "b2" and not empty.messages() and not empty.prompts()
        assert not store.keys() and store.function_state is None
        assert not agent.last_turn_messages
        assert llm.calls == 2

    async with _host(workspace, sid=sid) as (session, agent, llm):
        assert not agent.message_history
        ctx = _commands(session, agent)
        loaded = await handle_history_load(ctx, agent_name=agent.name, filename=filename)
        assert loaded.requires_refresh, loaded.messages
        restored = _replay(session, agent, 2)
        assert restored.cursor.branch == "b3" and not restored.prompts()
        assert restored.messages()[0].first_text() == "first"
        assert agent.ptc_store is not None and not agent.ptc_store.keys()
        assert agent.ptc_store.function_state is None
        removed = await handle_history_clear_last(ctx, agent_name=agent.name)
        assert removed.requires_refresh, removed.messages
        edited = _replay(session, agent, 2)
        assert edited.cursor.branch == "b3" and edited.messages() == restored.messages()[:-1]
        expected = edited.messages()
        assert edited.history.head().cause == "edit"
        refused = await handle_history_clear_last(ctx, agent_name=agent.name)
        assert not refused.requires_refresh
        assert _cold(session).cursor == edited.cursor
        assert llm.calls == 0

    maintain(workspace / ".fast-agent", sid, workspace=workspace, expected=edited.snapshot.manifest)
    async with _host(workspace, sid=sid) as (session, agent, llm):
        assert _replay(session, agent, 2).messages() == expected
        with pytest.raises(Conflict, match="refresh"):
            edited.messages()
        selected = _cold(session)
        await session.navigate(agent, preview(selected.snapshot.view, agent.name, "b1").selection)
        assert _replay(session, agent, 2).prompts() == ["first"]
        assert agent.ptc_store is not None and agent.ptc_store.function_state
        assert agent.ptc_store.keys() == ("seed",)
        assert llm.calls == 0


async def test_fix_reseals_only_the_original_live_capture(workspace: Path) -> None:
    from fast_agent.session.journal.maintenance import maintain
    from fast_agent.session.journal.storage import Paused
    from fast_agent.session.ptc_checkpoint import HelperScope

    define = '@persist\ndef twice(n: int): return n * 2\nawait store("seed", 21)'
    async with _host(workspace, define) as (session, agent, llm):
        sid = session.session_id
        ctx = _commands(session, agent)
        with patch.object(HelperScope, "seal", return_value=None):
            with pytest.raises(Paused, match="history fix"):
                await agent.send("define")
            saved = _cold(session)
            interrupted = saved.history.head()
            assert interrupted.root.registry == "unavailable"
            assert interrupted.receipts[0].outcome == "completed"
            with pytest.raises(Conflict, match="history fix"):
                await agent.send("not admitted")
            failed = await handle_history_fix(ctx, agent_name=agent.name)
            assert failed.messages[0].channel == "error"
            assert _cold(session).cursor == saved.cursor

        # A live edit after the failed save is not authoritative, even under the same lease.
        agent.clear()
        outcome = await handle_history_fix(ctx, agent_name=agent.name)
        assert outcome.messages[0].channel == "info", outcome.messages
        fixed = _cold(session)
        assert not fixed.history.head().in_progress
        assert fixed.messages() == saved.messages()
        assert sum(len(rev.receipts) for rev in fixed.history.revisions.values()) == 1
        assert agent.ptc_store is not None and agent.ptc_store.function_state
        assert agent.ptc_store.keys() == ("seed",)
        assert llm.calls == 1

    maintain(workspace / ".fast-agent", sid, workspace=workspace, expected=fixed.snapshot.manifest)
    async with _host(workspace, sid=sid) as (session, agent, llm):
        assert agent.ptc_store is not None and agent.ptc_store.function_state
        assert agent.ptc_store.keys() == ("seed",)
        assert llm.calls == 0


async def test_unrelated_request_settings_do_not_enable_history(workspace: Path) -> None:
    from fast_agent.types import RequestParams

    async with _host(workspace, None) as (session, agent, llm):
        agent.restore_request_params(RequestParams(use_history=False))
        await agent.generate("stateless", request_params=RequestParams(max_tokens=50))
        assert llm.calls == 1
        assert not local.recover(session.directory, use_checkpoint=False).view.agents
