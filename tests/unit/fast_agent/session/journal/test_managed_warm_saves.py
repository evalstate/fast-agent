"""Warm saves must preserve the same history as cold replay."""

from __future__ import annotations

import asyncio
import os
from contextlib import closing
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent

from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.core.direct_factory import _apply_session_history_hook
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc.transcript import SandboxResult
from fast_agent.session import SessionManager
from fast_agent.session.journal import local
from fast_agent.session.journal.catalog import Pinned
from fast_agent.session.journal.conversation import read_revision
from fast_agent.types import LlmStopReason, PromptMessageExtended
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
    monkeypatch.setattr(
        "fast_agent.integrations.herdr_session.report_session", lambda *_args, **_kwargs: None
    )
    with closing(
        SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent", session_format=9)
    ) as manager:
        yield manager.create_session()


def _seed(agent: McpAgent, value: str | bool | None) -> None:
    # A historical lookup. Neither the test nor the scripted model executes it.
    agent.load_message_history(
        [
            Prompt.user("seed question"),
            Prompt.assistant(
                "lookup",
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={"id": CallToolRequest(params=CallToolRequestParams(name="lookup"))},
            ),
            PromptMessageExtended(
                role="user",
                tool_results={
                    "id": CallToolResult(
                        content=[], structured_content={"nested": {"value": value}}
                    )
                },
            ),
            Prompt.assistant("seed answer"),
        ]
    )


def _nested(messages: list[PromptMessageExtended]) -> dict[str, object]:
    results = messages[2].tool_results
    assert results is not None
    content = results["id"].structured_content
    assert isinstance(content, dict)
    nested = content["nested"]
    assert isinstance(nested, dict)
    return nested


def _cold(session: Session, agent: McpAgent) -> Pinned:
    return Pinned(local.recover(session.directory, use_checkpoint=False), agent.name)


def _managed(session: Session, agent: McpAgent) -> None:
    context = agent.context
    assert context is not None and context.config is not None
    context.session_manager = session.manager
    context.config.session_history = True
    context.config.compaction.auto = False
    agent.set_session_history_persistence_enabled(True)
    _apply_session_history_hook(agent)


async def test_warm_explicit_save_rejects_lossy_in_place_edit(session: Session) -> None:
    async with scripted_agent(enabled=False) as (agent, _):
        _seed(agent, None)
        assert await session.manager.save_current_session(agent, checkpoint=True)
        assert await session.manager.save_current_session(agent, checkpoint=True)
        before = _cold(session, agent)

        # JSON dumping can map this mutation back to the already published null.
        _nested(agent.message_history)["value"] = float("nan")
        with pytest.raises(ValueError):
            await session.manager.save_current_session(agent, checkpoint=True)

        unchanged = _cold(session, agent)
        assert unchanged.snapshot.manifest == before.snapshot.manifest
        assert _nested(unchanged.messages())["value"] is None
        _nested(agent.message_history)["value"] = "valid"
        assert await session.manager.save_current_session(agent, checkpoint=True)
        await session.close_cleanly()
        saved = _cold(session, agent)
        assert saved.cursor != before.cursor
        assert saved.history.head().cause == "edit"
        assert saved.prompts() == []
        assert _nested(saved.messages())["value"] == "valid"


async def test_repacked_warm_save_preserves_boolean_to_integer_edit(session: Session) -> None:
    async with scripted_agent(None, enabled=False) as (agent, _):
        _seed(agent, True)
        _managed(session, agent)
        assert await agent.send("first") == "done"
        before = _cold(session, agent)
        assert _nested(before.messages())["value"] is True

        # The runner appends its suffix as a separate chunk. A whole-history
        # save can repack the same messages without creating an edit.
        assert len(before.history.head().root.messages) > 1
        assert await session.save_history(agent, checkpoint=True)
        assert _cold(session, agent).cursor == before.cursor

        _nested(agent.message_history)["value"] = 1
        assert await session.save_history(agent, checkpoint=True)
        await session.close_cleanly()
        saved = _cold(session, agent)
        value = _nested(saved.messages())["value"]
        assert type(value) is int and value == 1
        assert saved.history.head().cause == "edit"
        assert saved.prompts() == ["first"]


@pytest.mark.parametrize("edit", ["transcript", "layout"])
async def test_repacked_warm_save_preserves_private_sandbox_edit(
    session: Session, edit: str
) -> None:
    def sandbox(messages: list[PromptMessageExtended]) -> SandboxResult:
        assert (results := messages[2].tool_results) is not None
        result = results["id"]
        assert isinstance(result, SandboxResult)
        return result

    async with scripted_agent(None, enabled=False) as (agent, _):
        _seed(agent, None)
        assert (results := agent.message_history[2].tool_results) is not None
        result = SandboxResult(
            content=[TextContent(text="aa\nbb\ncc")],
            section_lengths=(2, 5),
            meta={FAST_AGENT_PTC_CALLS: [{"id": "child", "tool": "lookup"}]},
        )
        result.remember([("child", "original child", None)])
        results["id"] = result
        _managed(session, agent)
        assert await agent.send("first") == "done"
        before = _cold(session, agent)
        old = sandbox(before.messages())
        assert old.output_sections() == ["aa", "bb\ncc"]
        assert old.transcript["child"].text == "original child"
        assert len(before.history.head().root.messages) > 1
        assert await session.save_history(agent, checkpoint=True)
        assert _cold(session, agent).cursor == before.cursor

        live = sandbox(agent.message_history)
        if edit == "transcript":
            live.remember([("child", "modified child", None)])
        else:
            live.section_lengths = (5, 2)
        assert live.model_dump_json() == old.model_dump_json()

        assert await session.save_history(agent, checkpoint=True)
        await session.close_cleanly()
        saved = _cold(session, agent)
        assert saved.history.head().cause == "edit"
        assert saved.prompts() == ["first"]
        restored = sandbox(saved.messages())
        assert restored.transcript["child"].text == (
            "modified child" if edit == "transcript" else "original child"
        )
        assert restored.output_sections() == (
            ["aa\nbb", "cc"] if edit == "layout" else ["aa", "bb\ncc"]
        )


async def test_managed_baseline_only_adds_a_commit_for_a_real_metadata_change(
    session: Session,
) -> None:
    async with scripted_agent(None, None, None, enabled=False) as (agent, llm):
        _managed(session, agent)
        await agent.send("first")
        first = _cold(session, agent).snapshot
        await agent.send("repeat")
        repeat = _cold(session, agent).snapshot
        llm.default_request_params.max_tokens = 1234
        await agent.send("changed")
        await session.close_cleanly()
        changed = _cold(session, agent).snapshot
        assert (
            changed.view.sequence - repeat.view.sequence
            == repeat.view.sequence - first.view.sequence + 1
        )
        saved = session.snapshot.continuation.agents[agent.name]
        assert saved.capability_mode is not None
        assert saved.request_settings is not None and saved.request_settings.max_tokens == 1234


async def test_provider_cannot_mutate_pending_input_or_history(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with scripted_agent(None, None, enabled=False) as (agent, llm):
        _managed(session, agent)
        generate = llm.generate

        async def mutate(history: list[PromptMessageExtended], *args: Any) -> PromptMessageExtended:
            # The first call has only a pending input. The second also has a
            # committed prefix. A provider may rewrite either one for the wire.
            for message in history:
                message.content.clear()
                message.add_text("provider-only")
            return await generate(history, *args)

        monkeypatch.setattr(llm, "generate", mutate)
        await agent.send("first")
        await agent.send("second")
        await session.close_cleanly()
        saved = _cold(session, agent)
        assert saved.prompts() == ["first", "second"]
        assert [m.first_text() for m in saved.messages()] == ["first", "done", "second", "done"]


async def test_managed_hook_cannot_hide_lossy_prefix_edit(session: Session) -> None:
    async with scripted_agent(None, None, enabled=False) as (agent, llm):
        _seed(agent, None)
        _managed(session, agent)
        assert await agent.send("first") == "done"
        before = _cold(session, agent)

        async def make_lossy(_runner: object, _messages: object) -> None:
            _nested(agent.message_history)["value"] = float("nan")

        agent.tool_runner_hooks = ToolRunnerHooks(before_llm_call=make_lossy)
        _apply_session_history_hook(agent)
        with pytest.raises(ValueError):
            await agent.send("must not dispatch")

        assert llm.calls == 1
        await session.close_cleanly()
        saved = _cold(session, agent)
        assert saved.cursor == before.cursor
        assert saved.prompts() == ["first"]
        assert len(saved.snapshot.view.attempts) == 1
        assert _nested(saved.messages())["value"] is None


async def test_warm_managed_turn_preserves_nested_edits_at_each_boundary(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with scripted_agent(None, None, enabled=False) as (agent, llm):
        _seed(agent, "seed")
        _managed(session, agent)
        assert await agent.send("first") == "done"
        before = _cold(session, agent)
        _nested(agent.message_history)["value"] = "idle"

        async def before_llm(_runner: object, _messages: object) -> None:
            _nested(agent.message_history)["value"] = "sent"

        generate = llm.generate

        async def inspect_admission(*args: Any, **kwargs: Any) -> PromptMessageExtended:
            admitted = _cold(session, agent)
            head = admitted.history.head()
            assert head.in_progress and head.cause == "prompt" and head.parent is not None
            assert admitted.prompts() == ["first", "second"]
            assert _nested(admitted.messages())["value"] == "sent"
            baseline = read_revision(
                admitted.snapshot, session.manager.workspace_dir, agent.name, head.parent
            )
            assert _nested(baseline.messages)["value"] == "idle"
            return await generate(*args, **kwargs)

        async def after_llm(_runner: object, _reply: object) -> None:
            _nested(agent.message_history)["value"] = "recv"

        async def on_complete(_runner: object, _reply: object) -> None:
            completed = _cold(session, agent)
            assert completed.history.head().cause == "completed"
            assert _nested(completed.messages())["value"] == "recv"
            _nested(agent.message_history)["value"] = "tail"

        agent.tool_runner_hooks = ToolRunnerHooks(
            before_llm_call=before_llm, after_llm_call=after_llm, after_turn_complete=on_complete
        )
        _apply_session_history_hook(agent)
        monkeypatch.setattr(llm, "generate", inspect_admission)
        assert await agent.send("second") == "done"
        assert llm.calls == 2
        await session.close_cleanly()

        saved = _cold(session, agent)
        assert saved.history.head().cause == "edit"
        assert not saved.history.head().in_progress
        assert saved.prompts() == ["first", "second"]
        assert saved.history.turns()[:1] == before.history.turns()
        assert len(saved.snapshot.view.attempts) == 2
        assert _nested(saved.messages())["value"] == "tail"
        assert _nested(before.messages())["value"] == "seed"


async def test_queued_warm_save_owns_its_payload_before_awaiting_gate(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with scripted_agent(enabled=False) as (agent, _):
        _seed(agent, "seed")
        assert await session.save_history(agent, checkpoint=True)
        _nested(agent.message_history)["value"] = "held"

        # Hold the real FIFO slot and signal when the next save tries to enter it.
        gate = session._gate
        enter = gate.enter_save
        assert await enter()
        entered = asyncio.Event()

        async def signal_entry() -> bool:
            entered.set()
            return await enter()

        monkeypatch.setattr(gate, "enter_save", signal_entry)
        async with asyncio.TaskGroup() as tasks:
            save = tasks.create_task(session.save_history(agent, checkpoint=True))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                _nested(agent.message_history)["value"] = "late"
            finally:
                gate.exit_save()

        assert save.result()
        frozen = _cold(session, agent)
        assert _nested(frozen.messages())["value"] == "held"
        assert _nested(agent.message_history)["value"] == "late"

        assert await session.save_history(agent, checkpoint=True)
        await session.close_cleanly()
        saved = _cold(session, agent)
        assert saved.cursor != frozen.cursor
        assert _nested(saved.messages())["value"] == "late"
        assert _nested(frozen.messages())["value"] == "held"
