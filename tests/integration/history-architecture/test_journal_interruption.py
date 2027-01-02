"""Interruption at real model/tool boundaries in an isolated local session."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Never
from unittest.mock import patch

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.tool_runner import ToolRunner
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.mcp.helpers.content_helpers import tool_result_text_for_llm
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.ptc.store import SandboxStore
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.runtime import LocalSession
from fast_agent.session.journal.storage import read_session
from fast_agent.types import LlmStopReason as Stop

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal and POSIX process death"),
]

_CODE = 'await store("answer", 42)\nawait load("answer")'


class _Offline(PassthroughLLM):
    def __init__(self, context: Context, steps: tuple[str, ...]) -> None:
        super().__init__(context=context)
        self.steps = iter(steps)
        self.calls = 0
        self.reached = asyncio.Event()

    async def pause(self, *args: Any, **kwargs: Any) -> Never:
        self.reached.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def _apply_prompt_provider_specific(
        self, *args: Any, **kwargs: Any
    ) -> PromptMessageExtended:
        self.calls += 1
        step = next(self.steps)
        self.usage_accumulator.add_turn(
            TurnUsage(
                provider=self.provider,
                usage_schema=UsageSchema.OPENAI_CHAT,
                model="offline",
                prompt=PromptTokenUsage(total=10 + len(self.usage_accumulator.turns)),
                completion=CompletionTokenUsage(total=2),
            )
        )
        if step == "inference":
            await self.pause()
        if step == "exception":
            raise RuntimeError("provider failed")
        if step != Stop.TOOL_USE:
            return Prompt.assistant("reply", stop_reason=Stop(step))
        return Prompt.assistant(
            "write",
            stop_reason=Stop.TOOL_USE,
            tool_calls={
                "call": CallToolRequest(
                    params=CallToolRequestParams(name=PTC_TOOL_NAME, arguments={"code": _CODE})
                )
            },
        )


@asynccontextmanager
async def _agent(*steps: str) -> AsyncGenerator[tuple[McpAgent, _Offline]]:
    context = Context(
        config=Settings(
            session_history=False, llm_retries=0, ptc=ProgrammaticToolCallingSettings(enabled=True)
        )
    )
    agent = McpAgent(AgentConfig("coder", servers=[], shell=False, skills=[]), context=context)
    agent.set_session_history_persistence_enabled(False)
    try:
        llm = _Offline(context, steps)
        agent._llm = llm
        await agent.list_tools()
        yield agent, llm
    finally:
        await agent.shutdown()


def _spend(live: LocalSession, attempts: int, tools: int, *, unknown: int = 0) -> None:
    usage = live.agent.usage_accumulator
    assert usage is not None
    assert [t.total for t in usage.turns] == list(range(12, 12 + attempts))
    assert usage.summary.tool_calls == tools
    assert [a.usage is not None for a in live.view.attempts.values()] == (
        [True] * attempts + [False] * unknown
    )


def _paired(agent: McpAgent, *, interrupted: bool) -> None:
    history = agent.message_history
    (index,) = [i for i, m in enumerate(history) if m.tool_calls]
    assert [i for i, m in enumerate(history) if m.tool_results] == [index + 1]
    request, result = history[index : index + 2]
    assert request.stop_reason == Stop.TOOL_USE
    assert request.tool_calls and list(request.tool_calls) == ["call"]
    assert result.role == "user" and result.tool_results and list(result.tool_results) == ["call"]
    assert result.tool_results["call"].is_error is interrupted
    text = tool_result_text_for_llm(result.tool_results["call"])
    if interrupted:
        assert text == result.first_text() == "**The user interrupted this tool call**"
        assert agent.last_turn_history_state is not None
        assert agent.last_turn_history_state.status == "appended_interrupted_tool_result"
    else:
        assert text.rstrip().endswith("42")


async def _exercise(
    stage: str, agent: McpAgent, llm: _Offline, live: LocalSession | None = None
) -> None:
    work = (
        live.send("write")
        if live
        else ToolRunner(agent=agent, messages=[Prompt.user("write")]).until_done()
    )
    if stage == "exception":
        with pytest.raises(RuntimeError, match="provider failed"):
            await work
    elif isinstance(stage, Stop):
        assert (await work).stop_reason == stage
    else:
        step = agent._tool_runner_llm_step

        async def before_step(messages: list[PromptMessageExtended], **kwargs: Any):
            if stage == "receipt" and messages[-1].tool_results:
                await llm.pause()
            return await step(messages, **kwargs)

        # Block inside the Monty load after the write, or at the next model boundary.
        load = patch.object(SandboxStore, "_load", llm.pause) if stage == "tool" else nullcontext()
        with load, patch.object(agent, "_tool_runner_llm_step", before_step):
            async with asyncio.timeout(15), asyncio.TaskGroup() as group:
                task = group.create_task(work)
                await llm.reached.wait()
                if live and stage == "receipt":
                    disk = read_session(live.workspace / ".fast-agent", live.session_id)
                    head = disk.view.agents["coder"].head()
                    assert [(r.call, r.outcome) for r in head.receipts] == [("call", "completed")]
                    assert [v.key for v in head.root.values] == ["answer"]
                task.cancel()
            assert task.cancelled()


@pytest.mark.parametrize(
    "stage",
    [
        "inference",
        "tool",
        "receipt",
        "exception",
        Stop.CANCELLED,
        Stop.ERROR,
        Stop.TIMEOUT,
        Stop.MAX_ITERATIONS,
    ],
)
async def test_interrupted_turn_matches_tool_runner_and_reopens(
    workspace: Path, stage: str
) -> None:
    home = workspace / ".fast-agent"
    cancelling = stage in ("inference", "tool", "receipt")
    steps = (stage,) if stage == "inference" else (Stop.TOOL_USE, stage)
    async with _agent(*steps) as (v8, provider):
        await _exercise(stage, v8, provider)
        cancelled = v8.last_turn_cancelled
        assert cancelled == (cancelling or stage == Stop.CANCELLED)
        if stage != "inference":
            _paired(v8, interrupted=stage == "tool")
        expected = [(m.role, m.stop_reason, m.tool_calls) for m in v8.message_history]

    async with (
        _agent(*steps) as (agent, llm),
        LocalSession.create(home, agent, workspace=workspace) as live,
    ):
        sid, base = live.session_id, live.cursor.tip
        await _exercise(stage, agent, llm, live)
        head = live.history.head()
        assert head.cause == ("cancelled" if cancelled else "failed")
        assert not head.in_progress and not head.pending
        assert head.turn and live.history.bases[head.turn] == base
        assert agent.message_history[0].first_text() == "write"
        if stage == "inference":
            assert len(agent.message_history) == 1
        else:
            _paired(agent, interrupted=stage == "tool")
            assert [
                (m.role, m.stop_reason, m.tool_calls) for m in agent.message_history
            ] == expected
        receipts = [r for rev in live.history.revisions.values() for r in rev.receipts]
        outcomes = [] if stage == "inference" else ["unknown" if stage == "tool" else "completed"]
        assert [r.outcome for r in receipts] == outcomes
        attempts = 1 if cancelling else 2
        assert llm.calls == attempts
        _spend(live, attempts, len(outcomes), unknown=int(stage == "receipt"))
        saved = [m.model_dump(mode="json") for m in agent.message_history]
        assert agent.last_turn_cancelled == cancelled
        if cancelled:
            assert agent.last_turn_cancel_reason == "cancelled"
            assert agent.last_turn_history_state is not None

    async with (
        _agent() as (agent, llm),
        LocalSession.open(home, sid, agent, workspace=workspace) as live,
    ):
        assert [m.model_dump(mode="json") for m in agent.message_history] == saved
        assert live.history.head() == head
        assert agent.ptc_store is not None
        if stage != "inference":
            assert await agent.ptc_store.functions()["load"]("answer") == 42
        assert await live.rewind(1) == "write"
        assert live.cursor.tip == base and not agent.message_history
        assert not agent.ptc_store.keys() and llm.calls == 0
        _spend(live, attempts, len(outcomes), unknown=int(stage == "receipt"))


async def _child(sid: str) -> None:
    async def before_dispatch(*args: Any, **kwargs: Any) -> None:
        os.kill(os.getpid(), signal.SIGKILL)

    workspace = Path.cwd()
    async with (
        _agent(Stop.TOOL_USE) as (agent, _),
        LocalSession.open(workspace / ".fast-agent", sid, agent, workspace=workspace) as live,
    ):
        with patch.object(agent, "run_tools", before_dispatch):
            await live.send("interrupted")
        raise AssertionError("dispatch boundary not reached")


async def test_death_before_dispatch_requires_explicit_repair(workspace: Path) -> None:
    home = workspace / ".fast-agent"
    async with (
        _agent(Stop.END_TURN, Stop.END_TURN) as (agent, _),
        LocalSession.create(home, agent, workspace=workspace) as live,
    ):
        sid, other = live.session_id, live.cursor.branch
        await live.send("base")
        base = live.cursor.tip
        await live.send("other")
        await live.rewind(2)

    child = await asyncio.create_subprocess_exec(
        sys.executable, str(Path(__file__).resolve()), sid, stderr=asyncio.subprocess.PIPE
    )
    try:
        _, err = await asyncio.wait_for(child.communicate(), timeout=30)
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    assert child.returncode == -signal.SIGKILL, err.decode()

    with patch.object(McpAgent, "run_tools", autospec=True) as dispatch:
        async with (
            _agent(Stop.END_TURN) as (agent, llm),
            LocalSession.open(home, sid, agent, workspace=workspace) as live,
        ):
            pending = live.history.head()
            assert pending.in_progress and pending.pending == ("call",)
            calls = agent.message_history[-1].tool_calls
            assert calls and calls["call"].params.arguments == {"code": _CODE}
            assert pending.turn and live.history.bases[pending.turn] == base
            with pytest.raises(Conflict, match="repair"):
                await live.send("no")
            with pytest.raises(Conflict, match="repair"):
                await live.rewind(2)
            with pytest.raises(Conflict, match="repair"):
                await live.switch(other)
            assert live.history.head() == pending
            await live.repair()
            closed = live.history.head()
            assert closed.turn == pending.turn and closed.cause == "cancelled"
            assert not closed.in_progress and not closed.pending
            assert [(r.call, r.outcome) for r in closed.receipts] == [("call", "unknown")]
            _paired(agent, interrupted=True)
            assert llm.calls == 0 and agent.ptc_store is not None and not agent.ptc_store.keys()
            _spend(live, 3, 1)
            with pytest.raises(Conflict):
                await live.repair()
        async with (
            _agent(Stop.END_TURN) as (agent, llm),
            LocalSession.open(home, sid, agent, workspace=workspace) as live,
        ):
            assert live.history.head() == closed
            assert await live.rewind(2) == "interrupted"
            assert live.cursor.tip == base
            assert (await live.send("continue")).stop_reason == Stop.END_TURN
            _spend(live, 4, 1)
            assert llm.calls == 1
            dispatch.assert_not_called()


if __name__ == "__main__":
    asyncio.run(_child(sys.argv[1]))
