"""Exercise the experimental fold with a real tool loop, not production persistence."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio
from mcp_types import CallToolRequest, CallToolRequestParams

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.tool_runner import ToolRunner, ToolRunnerHooks
from fast_agent.config import CompactionSettings, ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.history.compaction import compact_conversation, is_compaction_message
from fast_agent.history.turns import typed_turn_starts
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.ptc.store import SandboxStore
from fast_agent.session.journal.projection import Projection, replay
from fast_agent.session.journal.records import (
    Batch,
    BranchSelected,
    Initialized,
    Record,
    Ref,
    Revised,
    Root,
    Value,
)
from fast_agent.session.journal.storage import Journal, read_session
from fast_agent.session.ptc_checkpoint import HelperScope
from fast_agent.types import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path


class _Scripted(PassthroughLLM):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.replies = iter(
            [
                '@persist\ndef twice(n: int): return n * 2\nawait store("a", (1, b"tagged"))',
                None,
                'await forget("a")\nawait store("b", 2)\nraise ValueError("failed after writing")',
                None,
                None,  # wake
                None,  # compaction
            ]
        )

    async def _apply_prompt_provider_specific(
        self, *args: Any, **kwargs: Any
    ) -> PromptMessageExtended:
        self.calls += 1
        if (code := next(self.replies)) is None:
            return Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN)
        return Prompt.assistant(
            "use tool",
            stop_reason=LlmStopReason.TOOL_USE,
            tool_calls={
                # Provider IDs need not be unique across turns.
                "call": CallToolRequest(
                    params=CallToolRequestParams(name=PTC_TOOL_NAME, arguments={"code": code})
                )
            },
        )


@pytest_asyncio.fixture
async def writer(tmp_path: Path) -> AsyncGenerator[Journal]:
    async with Journal.create(tmp_path) as opened:
        yield opened


@pytest.mark.skipif(os.name != "posix", reason="local helper verification")
@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_sandbox_and_compaction_trace_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: Journal
) -> None:
    pytest.importorskip("pydantic_monty")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    scope = HelperScope(tmp_path, tmp_path / "sessions-v9" / writer.session_id, "coder")
    monkeypatch.setattr(
        "fast_agent.history.compaction._session_persistence_enabled", lambda _: False
    )
    monkeypatch.setattr("fast_agent.history.compaction._archive_history", lambda *_: None)
    agent = McpAgent(
        AgentConfig("coder", servers=[], shell=False, skills=[]),
        context=Context(
            config=Settings(
                session_history=False,
                ptc=ProgrammaticToolCallingSettings(enabled=True, function_persistence="session"),
            )
        ),
    )
    llm = _Scripted()
    agent._llm = llm
    objects: dict[Ref, bytes] = {}
    log: list[Batch] = []
    view = Projection(writer.view.instance)

    def save(value: bytes) -> Ref:
        reference = Ref.of(value)
        objects[reference] = value
        return reference

    def capture(delta: tuple[PromptMessageExtended, ...] = ()) -> Root:
        # Fixture codec only. No execution/permission state imported.
        assert agent.ptc_store is not None
        state = json.loads(agent.ptc_store.to_state())
        sealed = None
        if functions := agent.ptc_store.function_state:
            sealed = scope.seal('{"version":1}', functions)
            assert sealed
        return Root(
            messages=tuple(
                save(m.model_dump_json().encode()) for m in (*agent.message_history, *delta)
            ),
            values=tuple(
                Value(
                    key=k,
                    data=save(json.dumps(v).encode()),
                    automatic=k in state.get("auto_keys", []),
                )
                for k, v in state["values"].items()
            ),
            output_index=state.get("last_output_index", 0),
            helper_index=save(json.dumps(state["helper_index"]).encode())
            if "helper_index" in state
            else None,
            registry=save(sealed.encode()) if sealed else None,
        )

    async def accept(event: Record) -> None:
        nonlocal view
        batch = Batch(instance=view.instance, events=(event,))
        view = view.apply(batch)
        log.append(Batch.model_validate_json(batch.model_dump_json()))
        await writer.commit(batch, tuple(objects[r] for r in set(batch.references())))
        assert replay(view.instance, log) == view == writer.view
        assert read_session(tmp_path, writer.session_id).view == view

    try:
        await agent.list_tools()
        await accept(Initialized(agent="coder", revision="base", root=capture()))

        async def before_inference(_runner: ToolRunner, delta: list[PromptMessageExtended]) -> None:
            receipt = bool(delta[-1].tool_results)
            turn = "A" if llm.calls < 2 else "B"
            if receipt:
                assert agent.ptc_store is not None
                assert agent.ptc_store.retain_output(turn, max_entries=1)
            await accept(
                Revised(
                    cursor=view.cursor("coder"),
                    turn=turn,
                    revision=turn + ("-result" if receipt else "-in"),
                    cause="checkpoint" if receipt else "prompt",
                    root=capture(tuple(delta)),
                )
            )

        for turn in ("A", "B"):
            runner = ToolRunner(
                agent=agent,
                messages=[Prompt.user(turn)],
                hooks=ToolRunnerHooks(before_llm_call=before_inference),
            )
            async for reply in runner:
                pending = reply.stop_reason == LlmStopReason.TOOL_USE
                await accept(
                    Revised(
                        cursor=view.cursor("coder"),
                        turn=turn,
                        revision=turn + "-pending" if pending else turn,
                        cause="checkpoint" if pending else "completed",
                        root=capture(),
                    )
                )
        history = agent.message_history
        assert [history[i].first_text() for i in typed_turn_starts(history)] == ["A", "B"]
        assert history[-2].tool_results and history[-2].tool_results["call"].is_error
        a_result = view.agents["coder"].revisions["A-result"].root
        assert a_result.values == view.agents["coder"].revisions["A"].root.values
        assert [v.key for v in a_result.values] == ["a", "truncated_output_1"]
        assert isinstance(a_result.registry, Ref)
        wake = Prompt.user("<hc>completed</hc>")
        await accept(
            Revised(
                cursor=view.cursor("coder"),
                turn="B",
                revision="wake",
                cause="wake",
                root=capture((wake,)),
            )
        )
        async for _ in ToolRunner(agent=agent, messages=[wake]):
            pass
        assert len(typed_turn_starts(agent.message_history)) == 2
        await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
        assert any(is_compaction_message(m) for m in agent.message_history)
        compacted = capture()
        await accept(
            Revised(
                cursor=view.cursor("coder"),
                turn="B",
                revision="sum",
                cause="compact",
                root=compacted,
            )
        )
        await accept(
            Revised(
                cursor=view.cursor("coder"),
                turn="B",
                revision="finished",
                cause="completed",
                root=compacted,
            )
        )
    finally:
        await agent.shutdown()

    # With the original runtime gone, the exact pre-input state must still be available.
    await accept(view.rewind("coder", "B"))
    await writer.aclose()
    objects.clear()
    snapshot = read_session(tmp_path, writer.session_id)
    restored = snapshot.view.root("coder")
    old = [PromptMessageExtended.model_validate_json(snapshot.read(r)) for r in restored.messages]
    assert old[0].first_text() == "A"
    assert old[-2].tool_results and not old[-2].tool_results["call"].is_error
    store = SandboxStore()
    store.restore_values(
        {
            "version": 1,
            "values": {v.key: json.loads(snapshot.read(v.data)) for v in restored.values},
            "auto_keys": [v.key for v in restored.values if v.automatic],
            "last_output_index": view.agents["coder"].output_index,
        }
    )
    assert store.keys() == ("a", "truncated_output_1")
    assert store.retain_output("new", max_entries=1) == "truncated_output_3"
    assert store.keys() == ("a", "truncated_output_3")
    assert isinstance(restored.registry, Ref)
    assert "twice" in scope.verify(json.loads(snapshot.read(restored.registry)))
    assert await store.functions()["load"]("a") == (1, b"tagged")
    async with Journal.open(tmp_path, writer.session_id) as resumed:
        assert resumed.view == view
        switch = BranchSelected(cursor=resumed.view.cursor("coder"), branch="b1", tip="finished")
        await resumed.commit(Batch(instance=view.instance, events=(switch,)))
        assert resumed.view.root("coder") == compacted
        assert [v.key for v in compacted.values] == ["b", "truncated_output_2"]
        assert resumed.view.turns("coder") == ("A", "B")
    assert llm.calls == 6
