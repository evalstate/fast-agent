"""Native sandbox calls remain data across history, trace and policy changes."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import TYPE_CHECKING, Literal
from unittest.mock import DEFAULT, AsyncMock

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.internal.playback import PlaybackLLM
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import from_json, to_json
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session.journal.conversation import Objects
from fast_agent.session.journal.messages import decode_messages, encode_messages
from fast_agent.session.journal.sandbox import SandboxScope, decode_sandbox, encode_sandbox
from fast_agent.trace.writer import journal_path
from fast_agent.types import LlmStopReason, RequestParams
from fast_agent.ui.live.history_formatters import format_history_turn_markdown
from tests.unit.fast_agent.history.test_atif_reconstruction import _trajectory
from tests.unit.fast_agent.trace.test_actions import _request, _turn

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit
pytest.importorskip("pydantic_monty")


def test_duplicate_key_in_replayable_prompt_is_not_silently_overwritten() -> None:
    request = _request(cell=PTC_TOOL_NAME)
    request.stop_reason = LlmStopReason.TOOL_USE
    assert request.tool_calls
    request.tool_calls["cell"].params.arguments = {"code": "pass", "literals": {"src": "a"}}
    raw = to_json([request], indent=None).replace('"src":"a"', '"src":"a","src":"b"')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        from_json(raw)


def _agent(policy: Literal["auto", "on", "off"], *, helpers: bool = False) -> McpAgent:
    return McpAgent(
        AgentConfig("ptc-history", model="passthrough", servers=[], skills=[], shell=False),
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(
                    enabled=True,
                    literal_blocks=policy,
                    function_persistence="session" if helpers else "off",
                )
            )
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["input", "code"])
async def test_literal_history_and_atif_keep_one_native_payload(tmp_path: Path, form: str) -> None:
    payload = "UNIQUE_BODY 🐾\r\n\\# %% literal:escaped\n```\u2028tail  "
    program = "pass\r\n"
    args = (
        {"input": program + "# %% literal:src\r\n" + payload}
        if form == "input"
        else {"code": program, "literals": {"src": payload, "empty": ""}}
    )
    request = _request(cell=PTC_TOOL_NAME)
    assert request.tool_calls
    request.tool_calls["cell"].params.arguments = deepcopy(args)
    output = tmp_path / "cell.atif.jsonl"
    agent = _agent("on")
    async with _turn(agent, request, output):
        result = await agent.run_tools(request)
    assert result.tool_results and not result.tool_results["cell"].is_error

    native = to_json([request, result])
    objects = Objects()
    refs = encode_messages(from_json(native), objects.put)
    restored = decode_messages(refs, objects.data.__getitem__)
    assert restored[0].tool_calls == request.tool_calls
    [step] = _trajectory(restored, tmp_path).steps
    assert step.tool_calls and step.tool_calls[0].arguments == args
    rows = [json.loads(line) for line in output.read_bytes().splitlines()]
    [action] = [a for r in rows if r["type"] == "step" for a in r["step"]["actions"]]
    assert action["arguments"] == args
    assert action["canonical"] == {
        "type": "script_exec",
        "script_exec": {"language": "python", "source": program},
    }
    for document in (
        native,
        step.model_dump_json(),
        output.read_text(),
        journal_path(output).read_text(),
    ):
        assert document.count("UNIQUE_BODY") == 1


@pytest.mark.asyncio
async def test_replay_never_reinterprets_data_as_legacy_python() -> None:
    args = {"input": "pass\n# %% literal:src\nprint('legacy')"}
    request = _request(cell=PTC_TOOL_NAME, mapped=PTC_TOOL_NAME, sibling=PTC_TOOL_NAME)
    request.stop_reason = LlmStopReason.TOOL_USE
    assert request.tool_calls
    request.tool_calls["cell"].params.arguments = args
    request.tool_calls["mapped"].params.arguments = {
        "code": "print('legacy')",
        "literals": {"src": "text"},
    }
    request.tool_calls["sibling"].params.arguments = {"code": "print('safe sibling')"}
    [restored] = from_json(to_json([request]))
    agent = _agent("off")
    agent._llm = PassthroughLLM()
    try:
        replay = await agent.generate([restored])
        assert replay.all_text().count("Cannot replay") == 2
        assert "safe sibling" in replay.all_text()
        assert "legacy" not in replay.all_text()
        assert restored.tool_calls == request.tool_calls

        fresh = await agent.generate(f"***CALL_TOOL {PTC_TOOL_NAME} {json.dumps(args)}")
        assert "legacy" in fresh.all_text()
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_playback_answering_a_new_user_turn_is_not_fresh() -> None:
    request = _request(cell=PTC_TOOL_NAME)
    request.stop_reason = LlmStopReason.TOOL_USE
    assert request.tool_calls
    request.tool_calls["cell"].params.arguments = {
        "input": "pass\n# %% literal:src\nawait store('unexpected', 1)"
    }
    agent = _agent("off")
    agent._llm = PlaybackLLM()
    try:
        await agent.generate([Prompt.user("recorded"), request])
        await agent.generate("next")
        assert agent.ptc_store is not None and not agent.ptc_store.keys()
        assert any(
            "Cannot replay" in str(msg.tool_results)
            for msg in agent.message_history
            if msg.tool_results
        )
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["on", "off"])
async def test_saved_display_never_relabels_replayed_data_as_python(
    policy: Literal["on", "off"],
) -> None:
    request = _request(cell=PTC_TOOL_NAME)
    assert request.tool_calls
    request.tool_calls["cell"].params.arguments = {"input": "pass\n# %% literal:x\nprint(12345)"}
    agent = _agent(policy)
    try:
        result = await agent.run_tools(request)
        assert result.tool_results
        assert bool(result.tool_results["cell"].is_error) == (policy == "off")
        history = from_json(to_json([Prompt.user("go"), request, result]))
        inspector, _ = format_history_turn_markdown(history)
        assert "print(12345)" not in inspector
        assert "literal x · 1 line · 12 bytes" in inspector
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_rejected_legacy_call_cannot_be_replayed_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _agent("off")
    agent._llm = PassthroughLLM()
    args = {"input": "pass\n# %% literal:src\nprint('legacy')"}
    review = AsyncMock(side_effect=lambda request, calls: {calls[0].correlation_id: "denied"})
    try:
        with monkeypatch.context() as patch:
            patch.setattr(agent, "_review_tool_calls", review)
            denied = await agent.generate(f"***CALL_TOOL {PTC_TOOL_NAME} {json.dumps(args)}")
            assert "denied" in denied.all_text()
        assert review.await_args is not None
        request = review.await_args.args[0]
        replay = await agent.run_tools(request)
        assert replay.tool_results
        [result] = replay.tool_results.values()
        assert result.is_error
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_history", [True, False])
async def test_legacy_cell_after_continuation_is_fresh(
    monkeypatch: pytest.MonkeyPatch, use_history: bool
) -> None:
    agent = _agent("off")
    llm = agent._llm = PassthroughLLM()
    request = _request(cell=PTC_TOOL_NAME)
    request.stop_reason = LlmStopReason.TOOL_USE
    assert request.tool_calls
    request.tool_calls["cell"].params.arguments = {
        "input": "pass\n# %% literal:src\nprint('legacy')"
    }
    continuation = Prompt.assistant("more", stop_reason=LlmStopReason.CONTINUE)
    monkeypatch.setattr(
        llm,
        "_apply_prompt_provider_specific",
        AsyncMock(
            wraps=llm._apply_prompt_provider_specific, side_effect=[continuation, request, DEFAULT]
        ),
    )
    try:
        result = await agent.generate("go", RequestParams(use_history=use_history))
        assert "legacy" in result.all_text()
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("helpers", [True, False])
async def test_branch_keeps_explicit_store_but_not_call_inputs(
    tmp_path: Path, helpers: bool
) -> None:
    objects = Objects()
    scope = SandboxScope(tmp_path, tmp_path / "dir", "ptc-history", "instance", "revision")
    source = _agent("on", helpers=helpers)
    try:
        await source.list_tools()
        result = await source.call_tool(
            PTC_TOOL_NAME,
            {"input": "await store('saved', len(literals['x']))\n# %% literal:x\nCALL_LOCAL"},
        )
        assert not result.is_error
        root = encode_sandbox(source.ptc_store, source.ptc_bindings, scope, objects.put)
        assert all(b"CALL_LOCAL" not in value for value in objects.data.values())
    finally:
        await source.shutdown()

    branch = _agent("auto", helpers=helpers)
    try:
        image = decode_sandbox(root, scope, objects.data.__getitem__, output_index=0)
        await image.install(branch)
        result = await branch.call_tool(
            PTC_TOOL_NAME, {"code": "assert not literals\nassert await load('saved') == 10"}
        )
        assert not result.is_error
        missing = await branch.call_tool(PTC_TOOL_NAME, {"input": "literals['x']"})
        assert missing.is_error and "KeyError" in str(missing.content)
    finally:
        await branch.shutdown()


@pytest.mark.asyncio
async def test_legacy_helper_conflict_is_handled_before_installing_a_branch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    objects = Objects()
    scope = SandboxScope(tmp_path, tmp_path / "dir", "ptc-history", "instance", "revision")
    legacy = _agent("off", helpers=True)
    try:
        await legacy.list_tools()
        result = await legacy.call_tool(
            PTC_TOOL_NAME, {"code": "@persist\ndef literal(): return 23"}
        )
        assert not result.is_error
        root = encode_sandbox(legacy.ptc_store, None, scope, objects.put)
    finally:
        await legacy.shutdown()
    image = decode_sandbox(root, scope, objects.data.__getitem__, output_index=0)
    resumed = _agent("auto", helpers=True)
    forced = _agent("on", helpers=True)
    try:
        await image.install(resumed)
        run = await resumed.call_tool(PTC_TOOL_NAME, {"code": "literal()"})
        assert not run.is_error and "23" in str(run.content)
        await forced.list_tools()
        await forced.call_tool(PTC_TOOL_NAME, {"code": "await store('keep', 1)"})
        with pytest.raises(ValueError, match="already assigned"):
            await image.install(forced)
        assert forced.ptc_store and forced.ptc_store.keys() == ("keep",)
    finally:
        await forced.shutdown()
        await resumed.shutdown()
