from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import CompactionSettings, Settings
from fast_agent.constants import FAST_AGENT_REASONING_PRUNE_CHANNEL, REASONING
from fast_agent.context import Context
from fast_agent.history.compaction import (
    DEFAULT_PRUNE_REASONING_KEEP_TURNS,
    is_compaction_message,
    prune_reasoning_history,
)
from fast_agent.hooks.compaction import auto_compact_history, auto_compact_history_mid_turn
from fast_agent.hooks.hook_context import HookContext
from fast_agent.llm.compaction_support import (
    CompactAt,
    CompactionStrategy,
    CompactionSupport,
    is_context_length_overflow_error,
)
from fast_agent.llm.request_params import RequestParams
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.trace_export_atif import AtifRunSource, build_atif_trajectory
from fast_agent.types import PromptMessageExtended
from fast_agent.types.llm_stop_reason import LlmStopReason


class _FakeHttpError(Exception):
    def __init__(self, status_code: int, message: str, *, body: dict[str, Any] | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


@dataclass
class _FakeLLM:
    responses: list[PromptMessageExtended | Exception] = field(default_factory=list)
    context_window: int = 262_144
    current_context_tokens: int = 225_000
    compact_at_override: CompactAt | None = None
    default_compact_at: CompactAt | None = None
    compaction_support: CompactionSupport = CompactionSupport.CLIENT
    _compaction_mode: str | None = "client"
    verb: Any = None
    _stream_listeners_muted: bool = False
    _context_window_override: int | None = None
    resolved_model: Any = None
    model_name: str = "fake-qwen"
    provider: Any = None
    model_info: Any = None
    default_max_tokens: int | None = None
    calls: list[list[PromptMessageExtended]] = field(default_factory=list)
    usage_accumulator: UsageAccumulator = field(init=False)

    def __post_init__(self) -> None:
        self.usage_accumulator = UsageAccumulator()
        self.usage_accumulator.set_context_window_size(self.context_window)
        self.usage_accumulator.set_context_estimate(self.current_context_tokens)

    @property
    def default_request_params(self) -> RequestParams:
        return RequestParams(model="fake-qwen", use_history=True)

    def get_request_params(self, request_params: RequestParams | None = None) -> RequestParams:
        return request_params or self.default_request_params

    async def generate(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: Any = None,
    ) -> PromptMessageExtended:
        self.calls.append(list(messages))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _make_agent(llm: _FakeLLM, *, auto: bool = True) -> LlmAgent:
    settings = Settings(
        compaction=CompactionSettings(auto=auto, keep_turns=1),
        session_history=False,
    )
    settings._fast_agent_no_home = True
    ctx = Context(config=settings)
    agent = LlmAgent(AgentConfig(name="prune-agent"), context=ctx)
    agent._llm = cast("Any", llm)
    return agent


def _assistant_tool_turn(
    idx: int,
    *,
    reasoning_chars: int,
    text: str | None = None,
) -> tuple[PromptMessageExtended, PromptMessageExtended]:
    call_id = f"call_{idx}"
    assistant = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text=text or f"running step {idx}")],
        stop_reason=LlmStopReason.TOOL_USE,
        tool_calls={
            call_id: CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(name="shell", arguments={"cmd": f"echo {idx}"}),
            )
        },
        channels=(
            {REASONING: [TextContent(type="text", text=f"think-{idx}-" + ("x" * reasoning_chars))]}
            if reasoning_chars > 0
            else None
        ),
    )
    tool_result = PromptMessageExtended(
        role="user",
        content=[],
        tool_results={
            call_id: CallToolResult(
                content=[TextContent(type="text", text=f"output-{idx}")],
                isError=False,
            )
        },
    )
    return assistant, tool_result


def _build_tool_history(num_assistant_turns: int, *, reasoning_chars: int) -> list[PromptMessageExtended]:
    history: list[PromptMessageExtended] = [Prompt.user("Solve the task")]
    for i in range(num_assistant_turns):
        assistant, tool_res = _assistant_tool_turn(i, reasoning_chars=reasoning_chars)
        history.append(assistant)
        history.append(tool_res)
    return history


class TestTier1PruneReasoning:
    def test_prunes_older_reasoning_preserves_last_k_and_all_tool_state_verbatim(self) -> None:
        # 8 assistant turns; each older reasoning block is ~40k chars (~10k tokens).
        # Pruning 4 older turns frees ~40k tokens (> 10% of 262k window).
        llm = _FakeLLM(context_window=262_144, current_context_tokens=225_000)
        agent = _make_agent(llm)
        history = _build_tool_history(8, reasoning_chars=40_000)
        agent.load_message_history(history)

        settings = CompactionSettings(auto=True, keep_turns=1)
        result = prune_reasoning_history(agent, settings=settings, trigger="auto")

        assert result is not None
        assert result.strategy == CompactionStrategy.PRUNE_REASONING
        assert not result.is_native
        assert result.turns_pruned == 8 - DEFAULT_PRUNE_REASONING_KEEP_TURNS
        assert result.tokens_freed_est >= 39_000
        assert result.messages_before == len(history)
        assert result.messages_after == len(history)
        assert result.tokens_after_estimate < 190_000

        new_history = agent.message_history
        assistant_msgs = [m for m in new_history if m.role == "assistant"]
        assert len(assistant_msgs) == 8

        # Older 4 assistant turns: reasoning stripped, text & tool_calls verbatim.
        for i, msg in enumerate(assistant_msgs[:4]):
            assert not (msg.channels and REASONING in msg.channels)
            assert msg.last_text() == f"running step {i}"
            assert msg.tool_calls is not None and f"call_{i}" in msg.tool_calls

        # Last 4 assistant turns: reasoning preserved verbatim.
        for i, msg in enumerate(assistant_msgs[4:], start=4):
            assert msg.channels and REASONING in msg.channels
            assert f"think-{i}-" in msg.channels[REASONING][0].text
            assert msg.last_text() == f"running step {i}"

        # All user prompts & tool results preserved verbatim.
        assert new_history[0].last_text() == "Solve the task"
        tool_result_msgs = [m for m in new_history if m.tool_results]
        assert len(tool_result_msgs) == 8
        for i, msg in enumerate(tool_result_msgs):
            assert msg.tool_results is not None
            assert msg.tool_results[f"call_{i}"].content[0].text == f"output-{i}"

        # Last message carries ATIF metadata channel; ATIF export emits context_management step.
        assert FAST_AGENT_REASONING_PRUNE_CHANNEL in (new_history[-1].channels or {})
        traj = build_atif_trajectory(
            AtifRunSource(
                session_id="test-session",
                agent_name="prune-agent",
                model_name="fake-qwen",
                provider="generic",
                history=new_history,
                message_timestamps=tuple(m.timestamp for m in new_history),
            )
        )
        cm_steps = [
            s for s in traj.steps if s.extra and "context_management" in s.extra
        ]
        assert len(cm_steps) == 1
        cm = cm_steps[0].extra["context_management"]
        assert cm["strategy"] == "prune_reasoning"
        assert cm["turns_pruned"] == 4
        assert cm["tokens_freed_est"] == result.tokens_freed_est
        assert traj.final_metrics is not None
        assert traj.final_metrics.extra["reasoning_prune_compactions"] == 1

    @pytest.mark.asyncio
    async def test_proactive_hook_uses_tier1_then_falls_through_to_tier2(self) -> None:
        class _StubRunner:
            iteration = 1
            request_params = None
            delta_messages = []

        # First trigger: Tier-1 frees ~40k tokens and skips Tier-2 LLM call.
        llm = _FakeLLM(
            responses=[Prompt.assistant("Tier-2 summary checkpoint.")],
            context_window=262_144,
            current_context_tokens=226_000,
        )
        agent = _make_agent(llm)
        history = _build_tool_history(8, reasoning_chars=40_000)
        history.append(PromptMessageExtended(role="assistant", content=[TextContent(type="text", text="final answer for turn 1")], stop_reason=LlmStopReason.END_TURN))
        agent.load_message_history(history)

        ctx = HookContext(
            runner=_StubRunner(),
            agent=cast("Any", agent),
            message=history[-1],
            hook_type="after_turn_complete",
        )
        await auto_compact_history(ctx)
        assert len(llm.calls) == 0  # Tier-2 summary was NOT called
        assert not any(is_compaction_message(m) for m in agent.message_history)
        assert llm.usage_accumulator.current_context_tokens < 190_000

        # Second trigger: old reasoning already pruned -> Tier-1 declines -> Tier-2 runs.
        llm.usage_accumulator.set_context_estimate(226_000)
        await auto_compact_history(ctx)
        assert len(llm.calls) == 1  # Tier-2 summary WAS called
        assert any(is_compaction_message(m) for m in agent.message_history)

    @pytest.mark.asyncio
    async def test_reactive_overflow_uses_tier1_first_and_falls_through_when_insufficient(self) -> None:
        # Verify 413 and 422 overflow detection as well as 400.
        assert is_context_length_overflow_error(
            _FakeHttpError(413, "prompt is too long: maximum context length is 262144 tokens")
        )
        assert is_context_length_overflow_error(
            _FakeHttpError(422, "input is too long: exceeds the model's context")
        )

        # Case 1: Sufficient old reasoning -> Tier-1 recovers without Tier-2 summary call.
        overflow = _FakeHttpError(
            400,
            "This model's maximum context length is 262144 tokens. Requested 265000 tokens.",
            body={"error": {"code": "context_length_exceeded"}},
        )
        llm = _FakeLLM(
            responses=[overflow, Prompt.assistant("Recovered after Tier-1 prune.")],
            context_window=262_144,
            current_context_tokens=260_000,
        )
        agent = _make_agent(llm)
        # 8 turns * 40k chars = 160k chars (~40k tokens) in older 4 turns -> drops 260k to ~220k <= 222.8k
        # Use 60k chars per older turn (~60k tokens freed) so headroom is clearly safe.
        agent.load_message_history(_build_tool_history(8, reasoning_chars=60_000))

        recovered = await agent._try_reactive_compaction(overflow, [Prompt.user("continue")])
        assert recovered is True
        assert len(llm.calls) == 0  # No Tier-2 summary LLM call made
        assert not any(is_compaction_message(m) for m in agent.message_history)
        assert any(
            FAST_AGENT_REASONING_PRUNE_CHANNEL in (m.channels or {})
            for m in agent.message_history
        )

        # Case 2: Old reasoning already pruned -> Tier-1 declines -> Tier-2 summary runs.
        llm2 = _FakeLLM(
            responses=[Prompt.assistant("Tier-2 reactive summary.")],
            context_window=262_144,
            current_context_tokens=260_000,
        )
        agent2 = _make_agent(llm2)
        agent2.load_message_history(_build_tool_history(8, reasoning_chars=0))

        recovered2 = await agent2._try_reactive_compaction(overflow, [Prompt.user("continue")])
        assert recovered2 is True
        assert len(llm2.calls) == 1  # Tier-2 summary WAS called
        assert any(is_compaction_message(m) for m in agent2.message_history)
