from __future__ import annotations

import errno
from types import SimpleNamespace
from typing import Any, cast

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.config import CompactionSettings, Settings
from fast_agent.context import Context
from fast_agent.core.direct_factory import _auto_compaction_after_turn_hook
from fast_agent.history.compaction import MID_TURN_RECENT_TOOL_EXCHANGES, CompactionResult
from fast_agent.hooks.compaction import auto_compact_history, auto_compact_history_mid_turn
from fast_agent.hooks.hook_context import HookContext
from fast_agent.llm.compaction_support import CompactAt, CompactionSupport
from fast_agent.llm.provider.copilot.messages import CopilotMessagesLLM
from fast_agent.llm.request_params import RequestParams
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.types import PromptMessageExtended
from fast_agent.types.llm_stop_reason import LlmStopReason


class _Agent:
    def __init__(self, name: str) -> None:
        self.name = name
        self.config = AgentConfig(name=name, tool_only=False, use_history=True)
        self.context = Context(config=Settings(compaction=CompactionSettings(threshold=0.5)))
        self.message_history: list[PromptMessageExtended] = []
        self.usage_accumulator = UsageAccumulator()
        self.usage_accumulator.set_context_window_size(100)
        self.usage_accumulator.set_context_estimate(90)
        self.agent_registry = None
        self.llm: Any = None

    def load_message_history(self, messages: list[PromptMessageExtended] | None) -> None:
        self.message_history = list(messages or [])

    def get_agent(self, name: str) -> None:
        del name
        return None


class _Runner:
    def __init__(self, agent: _Agent, request_params: RequestParams | None = None) -> None:
        self.agent = agent
        self.iteration = 0
        self.request_params = request_params
        self.delta_messages: list[PromptMessageExtended] = []


def _result(agent_name: str, *, tokens_before: int = 90) -> CompactionResult:
    return CompactionResult(
        agent_name=agent_name,
        summary_text="checkpoint",
        messages_before=4,
        messages_after=2,
        tokens_before=tokens_before,
        tokens_after_estimate=10,
        context_window=100,
        archive_file=None,
    )


def _complete_message() -> PromptMessageExtended:
    return PromptMessageExtended(role="assistant", content=[], stop_reason=LlmStopReason.END_TURN)


def _tool_use_message() -> PromptMessageExtended:
    return PromptMessageExtended(role="assistant", content=[], stop_reason=LlmStopReason.TOOL_USE)


@pytest.mark.asyncio
async def test_auto_compaction_skips_no_history_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _Agent("source")
    runner = _Runner(agent, RequestParams(use_history=False))

    async def fail_compact(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("no-history turns must not auto-compact")

    monkeypatch.setattr("fast_agent.hooks.compaction.compact_conversation", fail_compact)

    await auto_compact_history(
        HookContext(
            runner=runner,
            agent=agent,
            message=_complete_message(),
            hook_type="after_turn_complete",
        )
    )


@pytest.mark.asyncio
async def test_copied_auto_compaction_hook_uses_runner_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _Agent("source")
    clone = _Agent("clone")
    compacted_agents: list[object] = []

    async def fake_compact(agent: object, **_kwargs: object) -> object:
        compacted_agents.append(agent)
        return _result("clone")

    monkeypatch.setattr("fast_agent.hooks.compaction.compact_conversation", fake_compact)

    hook = _auto_compaction_after_turn_hook(cast("Any", source), None)
    await hook(_Runner(clone), _complete_message())

    assert compacted_agents == [clone]


@pytest.mark.asyncio
@pytest.mark.parametrize("mid_turn,suppress", [(True, False), (False, False), (False, True)])
async def test_auto_summary_reuses_advertised_glimmer_schemas_without_relisting(
    monkeypatch: pytest.MonkeyPatch, mid_turn: bool, suppress: bool
) -> None:
    from unittest.mock import AsyncMock

    from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, Tool

    from fast_agent.agents.tool_agent import ToolAgent
    from fast_agent.agents.tool_runner import ToolRunner, ToolRunnerHooks
    from fast_agent.history.compaction import is_compaction_message
    from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
    from fast_agent.mcp.prompt import Prompt

    ctx = Context(
        config=Settings(session_history=False, compaction=CompactionSettings(threshold=0.5))
    )
    llm = HuggingFaceLLM(context=ctx, model="meta-models/Muse-Glimmer-30B:together")
    agent = ToolAgent(AgentConfig("glimmer"), context=ctx)
    agent._llm = llm
    agent.load_message_history([Prompt.user("old"), Prompt.assistant("reply")])
    llm.usage_accumulator.set_context_window_size(10_000)
    llm.usage_accumulator.set_context_estimate(9000)
    tools = [
        Tool(name=name, description="caller supplied", input_schema={"type": "object"})
        for name in ("search", "lookup")
    ]
    run_tools = AsyncMock(
        return_value=PromptMessageExtended(
            role="user", content=[], tool_results={"id": CallToolResult(content=[])}
        )
    )
    monkeypatch.setattr(agent, "run_tools", run_tools)
    list_tools = AsyncMock()
    monkeypatch.setattr(agent, "list_tools", list_tools)
    if suppress:
        monkeypatch.setattr(agent, "should_suppress_tools_for_structured_turn", lambda *_: True)

    first = Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN)
    if mid_turn:
        first = _tool_use_message()
        first.tool_calls = {
            "id": CallToolRequest(method="tools/call", params=CallToolRequestParams(name="search"))
        }
    replies = iter([first, Prompt.assistant("checkpoint"), Prompt.assistant("done")])
    requests = []

    async def generate(messages, request_params=None, tools=None):
        requests.append(llm._openai_completion_request([], request_params, tools).arguments)
        return next(replies)

    monkeypatch.setattr(llm, "generate", generate)
    runner = ToolRunner(
        agent=agent,
        tools=tools,
        messages=[Prompt.user("current")],
        hooks=ToolRunnerHooks(after_turn_complete=_auto_compaction_after_turn_hook(agent, None)),
    )
    await runner.until_done()

    list_tools.assert_not_awaited()
    assert run_tools.await_count == int(mid_turn)
    assert any(is_compaction_message(m) for m in agent.message_history)
    assert len(requests) == (3 if mid_turn else 2)
    if suppress:
        assert not requests[1].get("tools")
        assert "tool_choice" not in requests[1]
    else:
        assert requests[1]["tools"] == requests[0]["tools"]
        assert [t["function"]["name"] for t in requests[1]["tools"]] == ["search", "lookup"]
        assert requests[1]["tool_choice"] == "none"
        assert requests[0].get("tool_choice") != "none"
        if mid_turn:
            assert requests[2].get("tool_choice") != "none"


@pytest.mark.asyncio
async def test_mid_turn_auto_compaction_preserves_active_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _Agent("source")
    kwargs_seen: list[dict[str, Any]] = []

    async def fake_compact(_agent: object, **kwargs: Any) -> object:
        kwargs_seen.append(kwargs)
        return _result("source")

    monkeypatch.setattr("fast_agent.hooks.compaction.compact_conversation", fake_compact)

    await auto_compact_history_mid_turn(
        HookContext(
            runner=_Runner(agent),
            agent=agent,
            message=_tool_use_message(),
            hook_type="after_tool_loop_iteration",
        )
    )

    assert kwargs_seen
    assert kwargs_seen[0]["recent_tool_exchanges"] == MID_TURN_RECENT_TOOL_EXCHANGES
    assert kwargs_seen[0]["pending_context_tokens"] == 0


@pytest.mark.asyncio
async def test_mid_turn_auto_compaction_accounts_for_pending_tool_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _Agent("source")
    agent.usage_accumulator.set_context_estimate(40)
    runner = _Runner(agent)
    runner.delta_messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="x" * 80)],
        )
    ]
    compacted = False
    pending_context_tokens: int | None = None

    async def fake_compact(_agent: object, **kwargs: Any) -> object:
        nonlocal compacted, pending_context_tokens
        compacted = True
        pending_context_tokens = kwargs["pending_context_tokens"]
        return _result("source", tokens_before=40)

    monkeypatch.setattr("fast_agent.hooks.compaction.compact_conversation", fake_compact)

    await auto_compact_history_mid_turn(
        HookContext(
            runner=runner,
            agent=agent,
            message=_tool_use_message(),
            hook_type="before_followup_llm_call",
        )
    )

    assert compacted
    assert pending_context_tokens == 20


@pytest.mark.asyncio
@pytest.mark.parametrize("mid_turn", [False, True])
async def test_in_request_provider_compaction_suppresses_auto_compaction(
    monkeypatch: pytest.MonkeyPatch,
    mid_turn: bool,
) -> None:
    agent = _Agent("source")
    agent.llm = SimpleNamespace(
        compaction_support=CompactionSupport.IN_REQUEST,
        usage_accumulator=agent.usage_accumulator,
        compact_at_override=None,
        default_compact_at=None,
    )

    async def fail_compact(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("provider in-request compaction must replace harness auto-compaction")

    monkeypatch.setattr("fast_agent.hooks.compaction.compact_conversation", fail_compact)

    hook = auto_compact_history_mid_turn if mid_turn else auto_compact_history
    await hook(
        HookContext(
            runner=_Runner(agent),
            agent=agent,
            message=_tool_use_message() if mid_turn else _complete_message(),
            hook_type="before_followup_llm_call" if mid_turn else "after_turn_complete",
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", ["client", "custom_prompt", "unknown_window"])
async def test_inactive_provider_compaction_keeps_harness_auto_compaction(
    monkeypatch: pytest.MonkeyPatch,
    fallback: str,
) -> None:
    agent = _Agent("source")
    settings = CompactionSettings(threshold=0.5)
    if fallback == "client":
        settings.strategy = "client"
    elif fallback == "custom_prompt":
        settings.prompt = "Preserve all file paths."
    agent.context = Context(config=Settings(compaction=settings))
    agent.llm = CopilotMessagesLLM(context=agent.context, model="claude-sonnet-5.5")
    if fallback == "unknown_window":
        # The provider cannot send a trigger; harness-observed usage is still eligible.
        agent.llm.usage_accumulator.model = None
        agent.llm.usage_accumulator.set_context_window_size(None)
    assert agent.llm._in_request_compaction_edit() is None
    compacted: list[object] = []

    async def fake_compact(compacted_agent: object, **_kwargs: object) -> object:
        compacted.append(compacted_agent)
        return _result("source")

    monkeypatch.setattr("fast_agent.hooks.compaction.compact_conversation", fake_compact)

    await auto_compact_history(
        HookContext(
            runner=_Runner(agent),
            agent=agent,
            message=_complete_message(),
            hook_type="after_turn_complete",
        )
    )

    assert compacted == [agent]


class _SummaryLLM:
    verb: str | None = None
    compaction_support = CompactionSupport.CLIENT
    compact_at_override: CompactAt | None = None
    default_compact_at: CompactAt | None = None
    usage_accumulator = None

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, messages, request_params=None, tools=None):
        self.calls += 1
        return PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="checkpoint")],
            stop_reason=LlmStopReason.END_TURN,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [4, 200_000])
@pytest.mark.parametrize("current, compacted", [(2000, False), (4000, True)])
async def test_pending_image_compaction_uses_fixed_estimate(
    size: int,
    current: int,
    compacted: bool,
) -> None:
    from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, ImageContent

    from fast_agent.history.compaction import (
        estimate_restored_context,
        estimate_tokens,
        is_compaction_message,
    )

    class SummaryAgent(_Agent):
        def __init__(self) -> None:
            super().__init__("images")
            self.llm = _SummaryLLM()
            self.context = Context(
                config=Settings(
                    session_history=False,
                    compaction=CompactionSettings(threshold=0.5),
                )
            )

    agent = SummaryAgent()
    agent.usage_accumulator.set_context_window_size(10_000)
    agent.usage_accumulator.set_context_estimate(current)
    history = [
        PromptMessageExtended(role=role, content=[TextContent(type="text", text="old turn")])
        for _ in range(6)
        for role in ("user", "assistant")
    ]
    pending_call = _tool_use_message()
    pending_call.tool_calls = {
        "image": CallToolRequest(
            method="tools/call",
            params=CallToolRequestParams(name="image", arguments={}),
        )
    }
    history.append(pending_call)
    agent.load_message_history(history)
    runner = _Runner(agent)
    runner.delta_messages = [
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "image": CallToolResult(
                    content=[ImageContent(type="image", data="AAAA" * size, mime_type="image/png")]
                )
            },
        )
    ]

    await auto_compact_history_mid_turn(
        HookContext(
            runner=runner,
            agent=agent,
            message=_tool_use_message(),
            hook_type="before_followup_llm_call",
        )
    )

    assert agent.llm.calls == int(compacted)
    assert any(is_compaction_message(msg) for msg in agent.message_history) == compacted
    if compacted:
        assert agent.usage_accumulator.current_context_tokens == (
            estimate_restored_context(agent.message_history)
            + estimate_tokens(runner.delta_messages)
        )
    else:
        assert agent.message_history == history
        assert agent.usage_accumulator.current_context_tokens == current


@pytest.mark.asyncio
@pytest.mark.parametrize("proceeds", [False, True])
async def test_compaction_is_announced_only_once_it_starts(
    monkeypatch: pytest.MonkeyPatch, proceeds: bool
) -> None:
    from fast_agent.history.compaction import CompactionSkipped

    agent = _Agent("source")
    shown: list[str] = []

    async def fake_compact(_agent: object, *, on_start: Any, **_kwargs: object) -> object:
        if not proceeds:
            raise CompactionSkipped("Not enough conversation history to compact.")
        on_start()
        return _result("source")

    def record(_ctx: object, message: object, **_kwargs: object) -> None:
        shown.append(str(message))

    monkeypatch.setattr("fast_agent.hooks.compaction.compact_conversation", fake_compact)
    monkeypatch.setattr("fast_agent.hooks.compaction.show_hook_message", record)

    await auto_compact_history_mid_turn(
        HookContext(
            runner=_Runner(agent),
            agent=agent,
            message=_tool_use_message(),
            hook_type="before_followup_llm_call",
        )
    )

    announcements = [line for line in shown if "compacting history" in line]
    assert announcements == (["context at 90% — compacting history mid-turn"] if proceeds else [])


@pytest.mark.asyncio
async def test_mid_turn_disk_pressure_warns_once_per_turn_and_does_not_mask_other_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _Agent("source")
    messages: list[tuple[str, str | None]] = []
    failures: list[Exception | None] = []
    attempts = 0
    outcome: list[Exception | CompactionResult] = [OSError(errno.EDQUOT, "Disk quota exceeded")]
    active_turn = [SimpleNamespace(compaction_deferred=False)]

    async def fake_compact(_agent: object, **_kwargs: object) -> CompactionResult:
        nonlocal attempts
        attempts += 1
        current = outcome[0]
        if isinstance(current, Exception):
            raise current
        return current

    def record_message(
        _ctx: object, message: object, *, style: str | None = None, **_kw: object
    ) -> None:
        messages.append((str(message), style))

    def record_failure(_ctx: object, *, error: Exception | None = None, **_kw: object) -> None:
        failures.append(error)

    monkeypatch.setattr("fast_agent.hooks.compaction.managed_turn", lambda _agent: active_turn[0])
    monkeypatch.setattr("fast_agent.hooks.compaction.compact_conversation", fake_compact)
    monkeypatch.setattr("fast_agent.hooks.compaction.show_hook_message", record_message)
    monkeypatch.setattr("fast_agent.hooks.compaction.show_hook_failure", record_failure)

    # Turn 1: repeated disk pressure across mid-turn iterations and turn completion warns once.
    turn1 = _Runner(agent)
    for turn1.iteration in range(3):
        await auto_compact_history_mid_turn(
            HookContext(
                runner=turn1,
                agent=agent,
                message=_tool_use_message(),
                hook_type="before_followup_llm_call",
            )
        )
    assert attempts == 1 and len(messages) == 1
    await auto_compact_history(
        HookContext(
            runner=turn1,
            agent=agent,
            message=_complete_message(),
            hook_type="after_turn_complete",
        )
    )

    assert attempts == 1
    assert failures == []
    assert len(messages) == 1
    assert messages[0][0].startswith("Could not save journal compaction")

    # Turn 2: compaction works normally on a subsequent managed turn.
    messages.clear()
    active_turn[0] = SimpleNamespace(compaction_deferred=False)
    outcome[0] = _result("source")
    await auto_compact_history(
        HookContext(
            runner=_Runner(agent),
            agent=agent,
            message=_complete_message(),
            hook_type="after_turn_complete",
        )
    )
    assert attempts == 2
    assert failures == []
    assert len(messages) == 1

    # Turn 3: other errors are still surfaced through show_hook_failure (not masked).
    active_turn[0] = SimpleNamespace(compaction_deferred=False)
    boom = RuntimeError("provider unavailable")
    outcome[0] = boom
    await auto_compact_history_mid_turn(
        HookContext(
            runner=_Runner(agent),
            agent=agent,
            message=_tool_use_message(),
            hook_type="before_followup_llm_call",
        )
    )
    assert failures == [boom]
