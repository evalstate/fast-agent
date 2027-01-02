"""Real resource failures and independent journal writers on a full host."""

from __future__ import annotations

import asyncio
import errno
import os
from typing import TYPE_CHECKING

import pytest

from fast_agent.config import CompactionSettings
from fast_agent.history.compaction import compact_conversation, is_compaction_message
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session import SessionManager
from fast_agent.session.journal import local, storage
from fast_agent.session.journal.catalog import Pinned
from fast_agent.session.journal.conversation import read_revision, read_spend
from fast_agent.session.journal.export import resolve_saved
from fast_agent.session.journal.records import Batch, Revised
from fast_agent.session.journal.repair import recover_live, repair
from fast_agent.session.journal.storage import Paused
from fast_agent.types import LlmStopReason
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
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
    monkeypatch.setattr("fast_agent.session.git_metadata.capture_git_metadata", lambda *_a: None)
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent", session_format=9)
    try:
        yield manager.create_session()
    finally:
        manager.close()


def _bind(agent: McpAgent, session: Session) -> None:
    context = agent.context
    assert context is not None and context.config is not None
    context.config.session_history = True
    context.config.compaction.auto = False
    agent.set_session_history_persistence_enabled(True)
    context.session_manager = session.manager
    agent.load_message_history(
        [Prompt.user("A"), Prompt.assistant("one"), Prompt.user("B"), Prompt.assistant("two")]
    )


async def test_summary_can_settle_alongside_metadata_patch(session: Session) -> None:
    journal = session.journal
    assert journal is not None
    async with scripted_agent(None, enabled=False) as (agent, llm):
        _bind(agent, session)
        await session.save_history(agent, checkpoint=True)

        def on_start() -> None:
            session.set_title("updated during compaction")

        await compact_conversation(
            agent, settings=CompactionSettings(keep_turns=1), on_start=on_start
        )
        assert llm.calls == 1
        assert len(read_spend(journal.snapshot).turns) == 1
        assert is_compaction_message(agent.message_history[0])
        assert journal.view.title == "updated during compaction"


async def test_simultaneous_agents_admit_independently(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = session.journal
    assert journal is not None
    async with (
        scripted_agent(None, name="first", enabled=False) as (first, provider),
        scripted_agent(None, name="other", enabled=False) as (other, sibling),
    ):
        _bind(first, session)
        _bind(other, session)
        generate = provider.generate
        entered = asyncio.Event()
        release = asyncio.Event()

        async def wait_for_sibling(*args, **kwargs):
            entered.set()
            await release.wait()
            return await generate(*args, **kwargs)

        monkeypatch.setattr(provider, "generate", wait_for_sibling)
        active = asyncio.create_task(first.generate("one"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            assert (await other.generate("two")).first_text() == "done"
            assert sibling.calls == 1
        finally:
            release.set()
            await active
        assert not journal.view.agents[first.name].head().in_progress
        assert len(read_spend(journal.snapshot).turns) == 2


async def test_tool_effect_is_not_replayed_when_its_receipt_cannot_be_written(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pydantic_monty")
    journal = session.journal
    assert journal is not None
    async with scripted_agent('await store("answer", 42)', None) as (agent, llm):
        _bind(agent, session)
        monkeypatch.setattr(
            "fast_agent.hooks.session_history.get_current_context", lambda: agent.context
        )
        stage = storage._stage_commit
        writes = 0

        def fail_after_tool(*args, **kwargs):
            store = agent.ptc_store
            assert store is not None
            if "answer" in store.keys():
                raise OSError(errno.EDQUOT, "quota exhausted")
            return stage(*args, **kwargs)

        assert agent.ptc_store is not None
        store = agent.ptc_store
        save = store._write

        def count_write(*args, **kwargs):
            nonlocal writes
            writes += 1
            return save(*args, **kwargs)

        monkeypatch.setattr(store, "_write", count_write)
        with monkeypatch.context() as fail:
            fail.setattr(storage, "_stage_commit", fail_after_tool)
            with pytest.raises(OSError, match="quota exhausted"):
                await agent.generate("next")
        assert journal.view.agents[agent.name].head().pending == ("call",)
        await recover_live(session, agent)
        assert writes == 1
        head = journal.view.agents[agent.name].head()
        assert not head.in_progress and not head.pending
        image = read_revision(
            journal.snapshot,
            session.manager.workspace_dir,
            agent.name,
            journal.view.cursor(agent.name).tip,
        )
        assert image.sandbox.store is not None
        assert await image.sandbox.store.functions()["load"]("answer") == 42
        assert llm.calls == 1


async def test_mid_turn_summary_fits_once_ptc_tool_returns(
    session: Session,
) -> None:
    pytest.importorskip("pydantic_monty")
    summary = Prompt.assistant("Summary of A and B", stop_reason=LlmStopReason.END_TURN)
    async with scripted_agent('await store("answer", 42)', summary, None) as (agent, llm):
        _bind(agent, session)
        assert agent.context is not None and agent.context.config is not None
        agent.context.config.compaction = CompactionSettings(
            auto=True, threshold=0.0001, keep_turns=1
        )
        llm.usage_accumulator.set_context_window_size(65_536)
        reply = await agent.send("C")
        await session.close_cleanly()

        snapshot = local.recover(session.directory, use_checkpoint=False)
        saved = Pinned(snapshot, agent.name)
        assert sum(rev.cause == "compact" for rev in saved.history.revisions.values()) == 1
        assert saved.prompts() == ["C"]
        assert saved.history.head().cause == "completed"
        assert not saved.history.head().pending
        messages = saved.messages()
        assert is_compaction_message(messages[0])
        assert "Summary of A and B" in messages[0].all_text()
        assert reply == messages[-1].first_text() == "done"
        dialogue = resolve_saved(saved).history
        assert [m.first_text() for m in dialogue[:5]] == ["A", "one", "B", "two", "C"]
        assert len(dialogue) == 8
        assert (
            list(dialogue[5].tool_calls or {}) == list(dialogue[6].tool_results or {}) == ["call"]
        )
        assert dialogue[-1].first_text() == "done"
        restored = read_revision(
            snapshot, session.manager.workspace_dir, agent.name, saved.cursor.tip
        )
        store = restored.sandbox.store
        assert store is not None
        assert await store.functions()["load"]("answer") == 42
        assert llm.calls == len(snapshot.view.attempts) == 3
        assert [(turn.total, turn.cost_usd) for turn in read_spend(snapshot).turns] == [
            (12, 0.01),
            (12, 0.01),
            (12, 0.01),
        ]


async def test_auto_summary_reports_real_pressure_without_repeating_it(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pydantic_monty")
    from fast_agent.core.direct_factory import _apply_auto_compaction_hook
    from fast_agent.hooks import compaction

    assert session.journal is not None
    summary = Prompt.assistant("Summary after C", stop_reason=LlmStopReason.END_TURN)
    async with scripted_agent('await store("answer", 42)', None, summary) as (agent, llm):
        _bind(agent, session)
        assert agent.context is not None and agent.context.config is not None
        agent.context.config.compaction = CompactionSettings(
            auto=True, threshold=0.0001, keep_turns=1
        )
        llm.usage_accumulator.set_context_window_size(65_536)
        _apply_auto_compaction_hook(agent)
        compact = compaction.compact_conversation
        failures = 0
        stage = storage._stage_commit

        def disk_full(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "disk is full")

        async def fail_compaction_storage(*args, **kwargs):
            nonlocal failures
            try:
                with monkeypatch.context() as fail:
                    fail.setattr(storage, "_stage_commit", disk_full)
                    return await compact(*args, **kwargs)
            except OSError:
                failures += 1
                raise

        monkeypatch.setattr(compaction, "compact_conversation", fail_compaction_storage)
        with pytest.raises(Paused):
            await agent.send("C")
        assert failures == 1 and llm.calls == 1
        assert storage._stage_commit is stage
        await recover_live(session, agent)
        await session.close_cleanly()

        snapshot = local.recover(session.directory, use_checkpoint=False)
        saved = Pinned(snapshot, agent.name)
        revisions = saved.history.revisions
        assert all(rev.cause != "compact" for rev in revisions.values())
        assert saved.prompts() == ["C"]
        assert not saved.history.head().in_progress and not saved.history.head().pending
        (receipt,) = [receipt for rev in revisions.values() for receipt in rev.receipts]
        assert (receipt.call, receipt.outcome) == ("call", "unknown")
        restored = read_revision(
            snapshot, session.manager.workspace_dir, agent.name, saved.cursor.tip
        )
        # Effects that were not acknowledged are never repeated to fill the gap.
        assert restored.sandbox.store is None or not restored.sandbox.store.keys()
        assert llm.calls == 1


async def test_live_reseal_and_closure_follow_an_independent_metadata_update(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pydantic_monty")
    from fast_agent.session.ptc_checkpoint import HelperScope

    journal = session.journal
    assert journal is not None
    async with scripted_agent('await store("not_run", 42)') as (agent, llm):
        _bind(agent, session)
        monkeypatch.setattr(
            "fast_agent.hooks.session_history.get_current_context", lambda: agent.context
        )
        result = await agent.call_tool(
            PTC_TOOL_NAME, {"code": "@persist\ndef increment(n): return n + 1"}
        )
        assert not result.is_error
        await session.save_history(agent, checkpoint=True)
        seal = HelperScope.seal

        def fail_after_dispatch(scope: HelperScope, values: str, state: str) -> str | None:
            return None if llm.calls else seal(scope, values, state)

        with monkeypatch.context() as failure:
            failure.setattr(HelperScope, "seal", fail_after_dispatch)
            with pytest.raises(Paused, match="helper sealing failed"):
                await agent.generate("next")

        head = journal.view.agents[agent.name].head()
        assert head.in_progress and head.pending and head.root.registry == "unavailable"
        session.set_title("after interrupted turn")
        await recover_live(session, agent)
        head = journal.view.agents[agent.name].head()
        assert not head.in_progress and not head.pending
        assert head.root.registry not in (None, "unavailable")
        assert llm.calls == 1
        assert len(read_spend(journal.snapshot).turns) == 1


async def test_full_disk_during_terminal_detach_can_retry_clean_close(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.session.snapshot import SessionTerminalAttachmentSnapshot

    assert session.journal is not None
    session.set_terminal_attachment(SessionTerminalAttachmentSnapshot(terminal_id="synthetic"))
    session.set_title("acknowledged")
    before = session.journal.snapshot
    with monkeypatch.context() as failure:

        def full(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "full")

        failure.setattr(storage, "_stage_commit", full)
        with pytest.raises(OSError, match="full"):
            await session.close_cleanly()
        assert local.recover(session.directory) == before
    await session.close_cleanly()
    saved = session.manager.read_session(session.session_id)
    assert saved is not None and saved.snapshot.metadata.title == "acknowledged"
    attachment = saved.snapshot.execution.terminal_attachment
    assert attachment is not None and not attachment.active


async def test_interrupted_head_repairs_across_reopen_and_independent_metadata_update(
    session: Session,
) -> None:
    manager, journal = session.manager, session.journal
    assert journal is not None
    async with scripted_agent(enabled=False) as (agent, _):
        _bind(agent, session)
        await session.save_history(agent, checkpoint=True)
        prompt = Revised(
            cursor=journal.view.cursor(agent.name),
            revision="interrupted",
            cause="prompt",
            turn="pending",
            root=journal.view.root(agent.name),
        )
        journal.commit_sync(Batch(instance=journal.view.instance, events=(prompt,)))
        await session.close_cleanly()
        reopened = manager.load_session(session.session_id)
        assert reopened is not None and reopened.journal is not None
        reopened.set_title("updated after interruption")
        expected = reopened.journal.snapshot.manifest
        await reopened.close_cleanly()
        repair(manager.home_dir, manager.workspace_dir, expected, agent.name)
        restored = local.recover(session.directory)
        assert not restored.view.agents[agent.name].head().in_progress
