"""A full-host summary is an admitted side request and one durable context edit."""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING

import pytest
from mcp_types import TextContent

from fast_agent.config import CompactionSettings
from fast_agent.constants import OPENAI_COMPACTION_ITEMS
from fast_agent.core.direct_factory import _apply_auto_compaction_hook
from fast_agent.history.compaction import (
    CompactionError,
    compact_conversation,
    is_compaction_message,
)
from fast_agent.llm.compaction_support import (
    CompactionStrategy,
    CompactionSupport,
    NativeCompaction,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session import SessionManager
from fast_agent.session.journal.catalog import Pinned
from fast_agent.session.journal.conversation import read_revision, read_spend
from fast_agent.session.journal.export import resolve_saved
from fast_agent.session.journal.records import Batch, Revised
from fast_agent.types import LlmStopReason
from tests.support.journal import scripted_agent, scripted_session

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.types import PromptMessageExtended
    from tests.support.journal import Reply, Scripted

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="private POSIX journal"),
]


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SessionManager]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent", session_format=9)
    try:
        yield manager
    finally:
        manager.close()


def _configure(agent: McpAgent, manager: SessionManager) -> None:
    context = agent.context
    assert context is not None and context.config is not None
    context.config.session_history = True
    agent.set_session_history_persistence_enabled(True)
    context.session_manager = manager
    agent.load_message_history(
        [Prompt.user("A"), Prompt.assistant("one"), Prompt.user("B"), Prompt.assistant("two")]
    )


async def test_summary_admitted_before_dispatch_and_archived_without_files(
    manager: SessionManager,
) -> None:
    async with scripted_agent(None, None, enabled=False) as (agent, llm):
        _configure(agent, manager)
        before = agent.message_history

        def dispatch() -> None:
            session = manager.current_session
            assert session is not None and session.journal is not None
            assert llm.calls == 0
            [attempt] = session.journal.view.attempts.values()
            assert attempt.usage is None
            assert Pinned(session.journal.snapshot, agent.name).messages() == before
            session.set_title("Changed while summarizing")

        result = await compact_conversation(
            agent, settings=CompactionSettings(keep_turns=1), on_start=dispatch
        )
        session = manager.current_session
        assert session is not None and session.journal is not None
        assert result.archive_file is None
        assert is_compaction_message(agent.message_history[0])
        assert session.snapshot.metadata.title == "Changed while summarizing"
        journal = session.journal
        first = journal.view.root(agent.name)
        await compact_conversation(agent, settings=CompactionSettings(keep_turns=0))
        # Manual and Harness callers also save the profile after compact_conversation.
        await session.save_history(agent)
        assert not list(session.directory.glob("compacted_*"))
        assert not list(session.directory.glob("history_*"))
        assert journal.view.root(agent.name).archives == first.archives + first.messages
        assert [t.cost_usd for t in read_spend(journal.snapshot).turns] == [0.01, 0.01]
        await session.close_cleanly()
        reopened = manager.load_session(session.session_id)
        assert reopened is not None and reopened.journal is not None
        pinned = Pinned(reopened.journal.snapshot, agent.name)
        assert pinned.messages() == agent.message_history
        assert resolve_saved(pinned).history == before


@pytest.mark.parametrize("native", [False, True], ids=["summary", "native"])
async def test_compacted_occupancy_is_unchanged_after_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    async with scripted_session(tmp_path, None, None, None) as (live, llm):
        sid = live.session_id
        await live.send("original prompt")
        await live.send("retained prompt")
        assert llm.usage_accumulator.current_context_tokens == 12

        if native:

            async def checkpoint(
                self: Scripted, messages: list[PromptMessageExtended]
            ) -> NativeCompaction:
                response = await self.generate(messages)
                return NativeCompaction(
                    strategy=CompactionStrategy.OPENAI_COMPACTION,
                    request="compact",
                    response=response,
                    checkpoint_channels={
                        OPENAI_COMPACTION_ITEMS: [TextContent(type="text", text="x" * 40_000)]
                    },
                    description="opaque checkpoint",
                    opaque_bytes=40_000,
                )

            monkeypatch.setattr(type(llm), "compaction_support", CompactionSupport.ON_DEMAND)
            monkeypatch.setattr(type(llm), "native_compaction", checkpoint)

        result = await live.compact(keep_turns=1)
        assert result.is_native is native
        history = live.agent.message_history.copy()
        after = llm.usage_accumulator.current_context_tokens
        # The previous reply and the metered side request each report 12, not the
        # context of the replacement. The opaque checkpoint is 40k encoded chars.
        assert after == result.tokens_after_estimate
        assert 12 < after < 1_000

    async with scripted_session(tmp_path, None, sid=sid) as (live, llm):
        assert live.agent.message_history == history
        assert llm.usage_accumulator.current_context_tokens == after
        await live.send("new prompt")

    async with scripted_session(tmp_path, sid=sid) as (_, llm):
        assert llm.usage_accumulator.current_context_tokens == 12


async def test_preimage_includes_unsaved_edits_and_reseals_helpers(manager: SessionManager) -> None:
    pytest.importorskip("pydantic_monty")
    session = manager.create_session()
    journal = session.journal
    assert journal is not None
    async with scripted_agent(None) as (agent, _):
        _configure(agent, manager)
        result = await agent.call_tool(
            PTC_TOOL_NAME,
            {"code": '@persist\ndef increment(n: int): return n + 1\nawait store("n", 8)'},
        )
        assert not result.is_error
        await session.save_history(agent)
        agent.append_history([Prompt.user("C"), Prompt.assistant("three")])
        before = list(agent.message_history)
        await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
        cursor = journal.view.cursor(agent.name)
        restored = read_revision(journal.snapshot, manager.workspace_dir, agent.name, cursor.tip)
        assert restored.sandbox.store is not None and restored.sandbox.store.function_state
        assert await restored.sandbox.store.functions()["load"]("n") == 8
        await session.save_history(agent)
        assert journal.view.cursor(agent.name) == cursor
        assert resolve_saved(Pinned(journal.snapshot, agent.name)).history == before


@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_summary_records_spend_without_moving_the_tip(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    session = manager.create_session()
    journal = session.journal
    assert journal is not None
    async with scripted_agent(
        Prompt.assistant("unusable", stop_reason=LlmStopReason.ERROR), None, enabled=False
    ) as (agent, llm):
        _configure(agent, manager)
        await session.save_history(agent)
        cursor = journal.view.cursor(agent.name)
        before = list(agent.message_history)
        generate = llm.generate

        async def cancelled(*args, **kwargs):
            await generate(*args, **kwargs)
            raise asyncio.CancelledError

        with monkeypatch.context() as scoped:
            if cancel:
                scoped.setattr(llm, "generate", cancelled)
            with pytest.raises(asyncio.CancelledError if cancel else CompactionError):
                await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
        assert journal.view.cursor(agent.name) == cursor
        assert agent.message_history == before
        assert [t.cost_usd for t in read_spend(journal.snapshot).turns] == [0.01]
        # The failed admission released the turn guard; this is a separate attempt.
        await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
        assert llm.calls == 2
        assert [t.cost_usd for t in read_spend(journal.snapshot).turns] == [0.01, 0.01]


class _Overflow(Exception):
    status_code = 400


@pytest.mark.parametrize("mid_turn", [False, True])
@pytest.mark.parametrize("reactive", [False, True])
async def test_managed_tool_loop_preserves_one_turn_and_one_copy_of_the_input(
    manager: SessionManager, reactive: bool, mid_turn: bool
) -> None:
    session = manager.create_session()
    journal = session.journal
    assert journal is not None
    replies: list[Reply] = []
    if mid_turn:
        pytest.importorskip("pydantic_monty")
        replies.append('await store("answer", 42)')
    if reactive:
        replies.append(_Overflow("maximum context length is 65536 tokens"))
    replies.extend([None, None])  # Summary + final answer, or answer + after-turn summary.
    async with scripted_agent(*replies, enabled=mid_turn) as (agent, llm):
        _configure(agent, manager)
        assert agent.context is not None and agent.context.config is not None
        llm.usage_accumulator.set_context_window_size(65_536)
        # A low trigger reaches auto-compaction even on a 12-token scripted turn.
        agent.context.config.compaction = CompactionSettings(
            auto=True, threshold=0.8 if reactive else 0.0001, keep_turns=1
        )
        if not reactive and not mid_turn:
            _apply_auto_compaction_hook(agent)

        result = await agent.generate("C")
        assert result.first_text() == "done"
        await session.save_history(agent)
        pinned = Pinned(journal.snapshot, agent.name)
        [turn] = pinned.history.turns()
        assert not pinned.history.head().in_progress
        assert pinned.messages() == agent.message_history
        assert is_compaction_message(agent.message_history[0])
        [boundary] = [r for r in pinned.history.revisions.values() if r.cause == "compact"]
        assert boundary.turn == turn
        assert boundary.pending == (("call",) if mid_turn and not reactive else ())
        assert llm.calls == len(replies) == len(journal.view.attempts)
        assert [t.cost_usd for t in read_spend(journal.snapshot).turns] == [0.01] * llm.calls
        dialogue = resolve_saved(pinned).history
        assert [m.first_text() for m in dialogue[:5]] == ["A", "one", "B", "two", "C"]
        assert dialogue[-1].first_text() == "done"
        if mid_turn:
            assert len(dialogue) == 8
            assert (
                list(dialogue[5].tool_calls or {})
                == list(dialogue[6].tool_results or {})
                == ["call"]
            )
            assert agent.ptc_store is not None
            assert await agent.ptc_store.functions()["load"]("answer") == 42
        else:
            assert len(dialogue) == 6


async def test_rejected_replacement_does_not_activate_or_discard_spend(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = manager.create_session()
    journal = session.journal
    assert journal is not None
    async with scripted_agent(None, enabled=False) as (agent, llm):
        _configure(agent, manager)
        before = agent.message_history
        await session.save_history(agent)
        cursor = journal.view.cursor(agent.name)
        commit = journal.commit_sync

        def reject_edit(batch: Batch, objects: tuple[bytes, ...] = (), **kwargs) -> int:
            if any(isinstance(e, Revised) and e.cause == "compact" for e in batch.events):
                raise OSError("no space for replacement")
            return commit(batch, objects, **kwargs)

        monkeypatch.setattr(journal, "commit_sync", reject_edit)
        with pytest.raises(OSError, match="no space"):
            await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
        assert journal.view.cursor(agent.name) == cursor
        assert agent.message_history == before
        assert llm.calls == 1
        assert [t.cost_usd for t in read_spend(journal.snapshot).turns] == [0.01]


async def test_direct_llm_fallback_does_not_double_charge_a_nested_summary(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = manager.create_session()
    journal = session.journal
    assert journal is not None
    async with scripted_agent(
        _Overflow("maximum context length is 65536 tokens"), None, None, enabled=False
    ) as (agent, llm):
        _configure(agent, manager)
        # Like a custom LLM that reports usage without FastAgentLLM's request scope.
        monkeypatch.setattr(llm, "generate", llm._apply_prompt_provider_specific)
        assert (await agent.generate("C")).first_text() == "done"
        assert llm.calls == 3
        assert [t.cost_usd for t in read_spend(journal.snapshot).turns] == [0.01] * 3


async def test_cancellation_after_publication_installs_the_acknowledged_replacement(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = manager.create_session()
    journal = session.journal
    assert journal is not None
    async with scripted_agent(None, enabled=False) as (agent, llm):
        _configure(agent, manager)
        loop = asyncio.get_running_loop()
        commit = journal.commit_sync

        def cancel_on_ack(batch: Batch, objects: tuple[bytes, ...] = (), **kwargs) -> int:
            ack = commit(batch, objects, **kwargs)
            if any(isinstance(e, Revised) and e.cause == "compact" for e in batch.events):
                loop.call_soon_threadsafe(task.cancel)
            return ack

        monkeypatch.setattr(journal, "commit_sync", cancel_on_ack)
        task = asyncio.create_task(
            compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
        )
        with pytest.raises(asyncio.CancelledError):
            await task
        assert is_compaction_message(agent.message_history[0])
        assert Pinned(journal.snapshot, agent.name).messages() == agent.message_history
        assert llm.calls == 1
        assert len(read_spend(journal.snapshot).turns) == 1


async def test_isolated_child_cannot_archive_in_shared_parent_context(
    manager: SessionManager,
) -> None:
    parent = manager.create_session()
    journal = parent.journal
    assert journal is not None
    async with scripted_agent(None, enabled=False) as (agent, _):
        _configure(agent, manager)
        agent.set_session_history_persistence_enabled(False)
        await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
        assert is_compaction_message(agent.message_history[0])
        assert not journal.view.agents
        assert not journal.view.attempts
