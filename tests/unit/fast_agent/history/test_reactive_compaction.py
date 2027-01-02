from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent, Tool
from openai import BadRequestError as OpenAIBadRequestError

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import CompactionSettings, Settings
from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL
from fast_agent.context import Context
from fast_agent.core.queued_input import QueuedSteer, active_steering, queued_input_source
from fast_agent.history.atif_reconstruction import COMPACTION_BOUNDARY, reconstruct_history
from fast_agent.history.compaction import is_compaction_message
from fast_agent.llm.compaction_support import (
    CompactAt,
    CompactionSupport,
    extract_context_limit_from_error,
    is_context_length_overflow_error,
    read_compaction_metadata,
)
from fast_agent.llm.provider.openai.responses_websocket import ResponsesWebSocketError
from fast_agent.llm.request_params import RequestParams
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.mcp.prompt import Prompt
from fast_agent.types import PromptMessageExtended
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from pathlib import Path


def _openai_400(message: str, body: dict[str, Any] | None = None) -> OpenAIBadRequestError:
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    response = httpx.Response(400, request=request, json=body or {"error": {"message": message}})
    return OpenAIBadRequestError(message=message, response=cast("Any", response), body=body)


class TestContextLengthOverflowDetector:
    def test_detects_vllm_and_openai_overflow_400s(self) -> None:
        vllm_err = _openai_400(
            "This model's maximum context length is 262144 tokens. "
            "However, you requested 265000 tokens.",
            body={
                "error": {"code": "context_length_exceeded", "message": "maximum context length"}
            },
        )
        assert is_context_length_overflow_error(vllm_err)
        assert extract_context_limit_from_error(vllm_err) == 262_144

    def test_detects_exact_llamacpp_b13004_400_payload_and_extracts_n_ctx(self) -> None:
        payload = {
            "error": {
                "code": 400,
                "message": "request (66013 tokens) exceeds the available context size (65536 tokens), try increasing it",
                "type": "exceed_context_size_error",
                "n_prompt_tokens": 66013,
                "n_ctx": 65536,
            }
        }
        err = _openai_400(payload["error"]["message"], body=payload)
        assert is_context_length_overflow_error(err)
        assert extract_context_limit_from_error(err) == 65_536

    def test_detects_responses_websocket_400_overflow(self) -> None:
        ws_err = ResponsesWebSocketError(
            "Input exceeds the model's context window",
            status=400,
            error_code="context_length_exceeded",
        )
        assert is_context_length_overflow_error(ws_err)

    def test_rejects_unrelated_400s_and_max_completion_tokens_400(self) -> None:
        assert not is_context_length_overflow_error(
            _openai_400("Invalid schema for tool foo: missing required field 'bar'")
        )
        assert not is_context_length_overflow_error(
            _openai_400("Unsupported value: reasoning_effort='banana'")
        )
        assert not is_context_length_overflow_error(
            _openai_400("max_completion_tokens=300000 cannot be greater than max_model_len=262144")
        )
        assert not is_context_length_overflow_error(RuntimeError("maximum context length"))


@dataclass
class _ReactiveFakeLLM:
    responses: list[PromptMessageExtended | Exception]
    context_window: int | None = 1_048_576
    current_context_tokens: int | None = 260_000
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
    supports_compaction_tool_schemas: bool = False
    call_tools: list[list[Tool] | None] = field(default_factory=list)
    calls: list[list[PromptMessageExtended]] = field(default_factory=list)
    call_params: list[RequestParams | None] = field(default_factory=list)
    stream_listeners: list[Any] = field(default_factory=list)
    usage_accumulator: UsageAccumulator = field(init=False)

    def __post_init__(self) -> None:
        self.usage_accumulator = UsageAccumulator()
        if self.context_window is not None:
            self.usage_accumulator.set_context_window_size(self.context_window)
        if self.current_context_tokens is not None:
            self.usage_accumulator.set_context_estimate(self.current_context_tokens)

    @property
    def default_request_params(self) -> RequestParams:
        return RequestParams(
            model="fake-qwen", use_history=True, max_tokens=self.default_max_tokens
        )

    def get_request_params(self, request_params: RequestParams | None = None) -> RequestParams:
        return request_params or self.default_request_params

    def add_stream_listener(self, listener: Any):
        self.stream_listeners.append(listener)
        return lambda: (
            self.stream_listeners.remove(listener) if listener in self.stream_listeners else None
        )

    def add_tool_stream_listener(self, listener: Any):
        return lambda: None

    async def generate(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: Any = None,
    ) -> PromptMessageExtended:
        self.calls.append(list(messages))
        self.call_params.append(request_params)
        self.call_tools.append(tools)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        # Simulate streaming chunks during generation (including during _client_summary!)
        if not self._stream_listeners_muted:
            text = item.last_text() or ""
            for listener in list(self.stream_listeners):
                listener(StreamChunk(text=text, is_reasoning=False))
        return item


def _make_agent(llm: _ReactiveFakeLLM, *, auto: bool = True, no_home: bool = True) -> LlmAgent:
    settings = Settings(
        compaction=CompactionSettings(auto=auto, keep_turns=1),
        session_history=not no_home,
    )
    settings._fast_agent_no_home = no_home
    ctx = Context(config=settings)
    agent = LlmAgent(AgentConfig(name="reactive-agent"), context=ctx)
    agent._llm = cast("Any", llm)
    return agent


class TestReactiveCompactionEndToEnd:
    @pytest.mark.asyncio
    async def test_cancel_during_summary_keeps_applied_input_for_resume(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        llm = _ReactiveFakeLLM(responses=[])
        agent = _make_agent(llm)
        delegate = _make_agent(llm)
        agent.load_message_history(
            [
                Prompt.user("old"),
                Prompt.assistant("old answer"),
                Prompt.user("recent"),
                Prompt.assistant("recent answer"),
            ]
        )
        queue = ["Do not deploy", "Still queued"]

        async def reserve() -> QueuedSteer:
            return QueuedSteer(queue[0], lambda: queue.pop(0), lambda: None)

        async def generate(
            messages: list[PromptMessageExtended], *args: Any, **kwargs: Any
        ) -> PromptMessageExtended:
            steering = active_steering(llm)
            if messages[-1].first_text() == "Start":
                assert steering is not None
                item = await steering.reserve()
                steering.messages.extend([Prompt.assistant("Working"), Prompt.user(item.text)])
                item.delivered()
                raise _openai_400("maximum context length is 65536 tokens")

            # A client-side summary and a delegated agent use the same provider.
            assert steering is None
            if messages[-1].first_text() == "Delegate":
                return Prompt.assistant("Done")
            raise asyncio.CancelledError

        monkeypatch.setattr(llm, "generate", generate)
        with queued_input_source(agent, lambda: [], reserve_steer=reserve):
            await delegate.generate("Delegate")
            with pytest.raises(asyncio.CancelledError):
                await agent.generate("Start")

        assert [m.first_text() for m in agent.message_history][-3:] == [
            "Start",
            "Working",
            "Do not deploy",
        ]
        assert queue == ["Still queued"]

    @pytest.mark.asyncio
    async def test_turn_start_overflow_compacts_once_retries_and_ratchets_window(self) -> None:
        overflow = _openai_400(
            "This model's maximum context length is 262144 tokens. Requested 265000 tokens.",
            body={"error": {"code": "context_length_exceeded"}},
        )
        llm = _ReactiveFakeLLM(
            responses=[
                overflow,  # 1st attempt overflows
                Prompt.assistant("Compacted summary of earlier turns."),  # _client_summary
                Prompt.assistant("Recovered answer after compaction."),  # single retry
            ],
            context_window=1_048_576,
            current_context_tokens=260_000,
        )
        agent = _make_agent(llm)
        agent.load_message_history(
            [
                Prompt.user("turn 1 question " + "a" * 200),
                Prompt.assistant("turn 1 answer " + "b" * 200),
                Prompt.user("turn 2 question " + "c" * 200),
                Prompt.assistant("turn 2 answer " + "d" * 200),
                Prompt.user("turn 3 question " + "e" * 200),
                Prompt.assistant("turn 3 answer " + "f" * 200),
            ]
        )

        # Register a stream listener to verify summary chunks never leak
        streamed_texts: list[str] = []
        llm.add_stream_listener(lambda chunk: streamed_texts.append(chunk.text))

        result = await agent.generate([Prompt.user("turn 4 final question")])
        assert result.last_text() == "Recovered answer after compaction."
        assert len(llm.calls) == 3  # failed attempt + summary + retry

        # Window ratcheted to 262,144 from server 400 error
        assert llm._context_window_override == 262_144
        assert llm.usage_accumulator.context_window_size == 262_144

        # Summary chunk did NOT leak to stream listeners; retry chunk DID
        assert "Compacted summary of earlier turns." not in streamed_texts
        assert "Recovered answer after compaction." in streamed_texts

        # Compaction marker recorded trigger="reactive_overflow"
        compaction_msgs = [m for m in agent.message_history if is_compaction_message(m)]
        assert len(compaction_msgs) == 1
        meta = read_compaction_metadata(compaction_msgs[0])
        assert meta is not None
        assert meta.trigger == "reactive_overflow"

    @pytest.mark.asyncio
    async def test_mid_turn_tool_result_overflow_preserves_tool_pairing(self) -> None:
        llamacpp_payload = {
            "error": {
                "code": 400,
                "message": "request (66013 tokens) exceeds the available context size (65536 tokens), try increasing it",
                "type": "exceed_context_size_error",
                "n_prompt_tokens": 66013,
                "n_ctx": 65536,
            }
        }
        overflow = _openai_400(llamacpp_payload["error"]["message"], body=llamacpp_payload)
        llm = _ReactiveFakeLLM(
            responses=[
                overflow,
                Prompt.assistant("Mid-turn compacted summary."),
                Prompt.assistant("Final response using tool result."),
            ],
            context_window=1_048_576,
            current_context_tokens=60_000,
        )
        agent = _make_agent(llm)

        assistant_with_call = Prompt.assistant("Running tool", stop_reason=LlmStopReason.TOOL_USE)
        assistant_with_call.tool_calls = {
            "call_1": CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(name="read_file", arguments={"path": "a.py"}),
            )
        }
        agent.load_message_history(
            [
                Prompt.user("turn 1 prompt " + "x" * 200),
                Prompt.assistant("turn 1 reply " + "y" * 200),
                Prompt.user("turn 2 prompt " + "z" * 200),
                assistant_with_call,
            ]
        )

        tool_result_msg = PromptMessageExtended(
            role="user",
            tool_results={
                "call_1": CallToolResult(
                    content=[TextContent(type="text", text="large tool output " + "w" * 200)],
                    is_error=False,
                )
            },
        )
        result = await agent.generate([tool_result_msg])
        assert result.last_text() == "Final response using tool result."

        # Ratcheted directly from llama.cpp structured error.n_ctx
        assert llm._context_window_override == 65_536
        assert llm.usage_accumulator.context_window_size == 65_536

        # On the retry call (llm.calls[2]), the trailing assistant(tool_calls) immediately precedes user(tool_results)
        retry_messages = llm.calls[2]
        assert retry_messages[-1].tool_results is not None
        assert "call_1" in retry_messages[-1].tool_results
        assert retry_messages[-2].role == "assistant"
        assert retry_messages[-2].tool_calls is not None
        assert "call_1" in retry_messages[-2].tool_calls

    @pytest.mark.asyncio
    async def test_retry_once_cap_surfaces_400_on_second_overflow(self) -> None:
        overflow1 = _openai_400("maximum context length is 65536 tokens")
        overflow2 = _openai_400("maximum context length is 65536 tokens")
        llm = _ReactiveFakeLLM(
            responses=[
                overflow1,
                Prompt.assistant("Compacted summary."),
                overflow2,
            ],
            context_window=65_536,
            current_context_tokens=65_000,
        )
        agent = _make_agent(llm)
        agent.load_message_history(
            [
                Prompt.user("turn 1"),
                Prompt.assistant("reply 1"),
                Prompt.user("turn 2"),
                Prompt.assistant("reply 2"),
            ]
        )

        with pytest.raises(OpenAIBadRequestError):
            await agent.generate([Prompt.user("turn 3")])
        assert len(llm.calls) == 3  # Strictly 1 compaction + 1 retry

    @pytest.mark.asyncio
    async def test_unrelated_400_passes_through_without_compaction(self) -> None:
        bad_schema = _openai_400("Invalid schema for parameter 'x'")
        llm = _ReactiveFakeLLM(responses=[bad_schema])
        agent = _make_agent(llm)
        agent.load_message_history(
            [
                Prompt.user("turn 1"),
                Prompt.assistant("reply 1"),
                Prompt.user("turn 2"),
                Prompt.assistant("reply 2"),
            ]
        )

        with pytest.raises(OpenAIBadRequestError, match="Invalid schema"):
            await agent.generate([Prompt.user("turn 3")])
        assert len(llm.calls) == 1

    @pytest.mark.asyncio
    async def test_atif_reconstruction_preserves_reactive_overflow_trigger(
        self, tmp_path: Path
    ) -> None:
        from fast_agent.history.compaction import compact_conversation
        from fast_agent.session.session_manager import SessionManager

        manager = SessionManager(cwd=tmp_path, session_format=8)
        session = manager.create_session()

        llm = _ReactiveFakeLLM(
            responses=[Prompt.assistant("Summary for ATIF test.")],
            context_window=65_536,
            current_context_tokens=60_000,
        )
        settings = Settings(
            compaction=CompactionSettings(auto=True, keep_turns=1),
            session_history=True,
        )
        ctx = Context(config=settings)
        agent = LlmAgent(AgentConfig(name="atif-agent"), context=ctx)
        agent._llm = cast("Any", llm)
        agent.load_message_history(
            [
                Prompt.user("turn 1"),
                Prompt.assistant("reply 1"),
                Prompt.user("turn 2"),
                Prompt.assistant("reply 2"),
            ]
        )

        # Monkeypatch get_session_manager for archiving into tmp session dir
        from unittest.mock import patch

        with patch("fast_agent.session.get_session_manager", return_value=manager):
            await compact_conversation(
                agent,
                settings=CompactionSettings(keep_turns=1),
                trigger="reactive_overflow",
            )

        restored = reconstruct_history(agent.message_history, session.directory, agent.name)
        boundaries = [m for m in restored if COMPACTION_BOUNDARY in (m.channels or {})]
        assert len(boundaries) == 1
        channels = boundaries[0].channels
        assert channels is not None
        blocks = channels[COMPACTION_BOUNDARY]
        assert isinstance(blocks[0], TextContent)
        payload = json.loads(blocks[0].text)
        assert payload["trigger"] == "reactive_overflow"
        assert FAST_AGENT_COMPACTION_CHANNEL not in (boundaries[0].channels or {})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop_reason", (LlmStopReason.ERROR, LlmStopReason.CANCELLED))
    async def test_error_or_cancelled_summary_response_leaves_history_untouched_and_raises_overflow(
        self, stop_reason: LlmStopReason
    ) -> None:
        overflow = _openai_400(
            "This model's maximum context length is 65536 tokens. Requested 70000 tokens.",
            body={"error": {"code": "context_length_exceeded"}},
        )
        llm = _ReactiveFakeLLM(
            responses=[
                overflow,
                Prompt.assistant("Provider 503 service unavailable", stop_reason=stop_reason),
            ],
            context_window=128_000,
            current_context_tokens=60_000,
        )
        agent = _make_agent(llm)
        initial_history = [
            Prompt.user("turn 1 question"),
            Prompt.assistant("turn 1 answer"),
            Prompt.user("turn 2 question"),
            Prompt.assistant("turn 2 answer"),
        ]
        agent.load_message_history(initial_history)

        with pytest.raises(OpenAIBadRequestError, match="maximum context length"):
            await agent.generate([Prompt.user("turn 3 question")])

        assert len(llm.calls) == 2
        assert [m.last_text() for m in agent.message_history] == [
            m.last_text() for m in initial_history
        ]
        assert not any(is_compaction_message(m) for m in agent.message_history)

    @pytest.mark.asyncio
    async def test_client_summary_caps_max_tokens_to_model_and_default_ceilings(self) -> None:
        from types import SimpleNamespace

        from fast_agent.history.compaction import _client_summary

        source = [Prompt.user("hello"), Prompt.assistant("world")]

        llm_model_cap = _ReactiveFakeLLM(
            responses=[Prompt.assistant("summary 1")],
            context_window=128_000,
            model_info=SimpleNamespace(max_output_tokens=4_096),
        )
        await _client_summary(
            cast("Any", llm_model_cap),
            source,
            "Summarize",
            "Summarize",
            context_window=128_000,
        )
        assert llm_model_cap.call_params[-1] is not None
        assert llm_model_cap.call_params[-1].max_tokens == 4_096

        llm_param_cap = _ReactiveFakeLLM(
            responses=[Prompt.assistant("summary 2")],
            context_window=128_000,
            model_info=SimpleNamespace(max_output_tokens=16_384),
            default_max_tokens=2_048,
        )
        await _client_summary(
            cast("Any", llm_param_cap),
            source,
            "Summarize",
            "Summarize",
            context_window=128_000,
        )
        assert llm_param_cap.call_params[-1] is not None
        assert llm_param_cap.call_params[-1].max_tokens == 2_048

    def test_trim_summary_source_trims_reasoning_channel_without_mutating_original(self) -> None:
        from fast_agent.constants import REASONING
        from fast_agent.history.compaction import (
            _trim_summary_source_for_budget,
            estimate_tokens,
        )

        huge_reasoning = "r" * 40_000
        assistant_msg = Prompt.assistant("concise answer")
        assistant_msg.channels = {REASONING: [TextContent(type="text", text=huge_reasoning)]}
        summary_source = [Prompt.user("question"), assistant_msg]

        trimmed = _trim_summary_source_for_budget(
            summary_source,
            "Summarize this conversation.",
            context_window=8_192,
            summary_max_tokens=1_024,
        )
        budget = max(int(8_192 * 0.5), 8_192 - 1_024 - 2_048)
        request_tokens = estimate_tokens([Prompt.user("Summarize this conversation.")])
        assert estimate_tokens(trimmed) + request_tokens <= budget

        # Original pre-compaction message must remain untouched.
        assert assistant_msg.channels is not None
        orig_block = assistant_msg.channels[REASONING][0]
        assert isinstance(orig_block, TextContent)
        assert orig_block.text == huge_reasoning

    def test_trim_summary_source_drops_oldest_messages_preserving_tool_pairs(self) -> None:
        from fast_agent.history.compaction import (
            _trim_summary_source_for_budget,
            estimate_tokens,
        )

        tool_call_msg = Prompt.assistant("calling tool", stop_reason=LlmStopReason.TOOL_USE)
        tool_call_msg.tool_calls = {
            "call_1": CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(name="read_file", arguments={"path": "x.py"}),
            )
        }
        tool_res_msg = PromptMessageExtended(
            role="user",
            tool_results={
                "call_1": CallToolResult(
                    content=[TextContent(type="text", text="ok")],
                    is_error=False,
                )
            },
        )
        # Build many messages so even after text truncation Pass 4 must drop oldest messages.
        summary_source = [
            tool_call_msg,
            tool_res_msg,
            *[Prompt.user("u " + "a" * 450) for _ in range(30)],
            Prompt.assistant("final kept reply"),
        ]

        trimmed = _trim_summary_source_for_budget(
            summary_source,
            "Summarize",
            context_window=2_048,
            summary_max_tokens=512,
        )
        budget = max(int(2_048 * 0.5), 2_048 - 512 - 2_048)
        request_tokens = estimate_tokens([Prompt.user("Summarize")])
        assert estimate_tokens(trimmed) + request_tokens <= budget
        # Head message must never be an orphaned tool_results message.
        if trimmed:
            assert not trimmed[0].tool_results

    @pytest.mark.asyncio
    async def test_structured_impl_recovers_from_overflow_via_reactive_compaction(self) -> None:
        from pydantic import BaseModel

        class _Answer(BaseModel):
            value: str

        overflow = _openai_400(
            "This model's maximum context length is 65536 tokens. Requested 70000 tokens.",
            body={"error": {"code": "context_length_exceeded"}},
        )

        class _StructuredReactiveLLM(_ReactiveFakeLLM):
            async def structured(
                self,
                messages: list[PromptMessageExtended],
                model: type[Any],
                request_params: RequestParams | None = None,
            ) -> tuple[Any, PromptMessageExtended]:
                self.calls.append(list(messages))
                item = self.responses.pop(0)
                if isinstance(item, Exception):
                    raise item
                return model(value="recovered"), item

        llm = _StructuredReactiveLLM(
            responses=[
                overflow,
                Prompt.assistant("Compacted summary for structured call."),
                Prompt.assistant('{"value": "recovered"}'),
            ],
            context_window=128_000,
            current_context_tokens=60_000,
        )
        agent = _make_agent(llm)
        agent.load_message_history(
            [
                Prompt.user("turn 1"),
                Prompt.assistant("reply 1"),
                Prompt.user("turn 2"),
                Prompt.assistant("reply 2"),
            ]
        )

        parsed, message = await agent.structured([Prompt.user("extract")], _Answer)
        assert parsed == _Answer(value="recovered")
        assert message.last_text() == '{"value": "recovered"}'
        assert len(llm.calls) == 3
        assert any(is_compaction_message(m) for m in agent.message_history)

    @pytest.mark.asyncio
    async def test_ratchet_preserves_authoritative_window_when_reported_limit_equals_window(
        self,
    ) -> None:
        # Regression: when `/v1/models` already set `context_window_size = 262_144` and vLLM
        # 400s with `maximum context length is 262144 tokens` (or `262,144 tokens`), the
        # ratchet must NOT fall through to the smaller `chars // 4` heuristic estimate.
        overflow = _openai_400(
            "This model's maximum context length is 262,144 tokens. "
            "However, your messages resulted in 270000 tokens.",
            body={"error": {"code": "context_length_exceeded"}},
        )
        assert extract_context_limit_from_error(overflow) == 262_144

        llm = _ReactiveFakeLLM(
            responses=[
                overflow,
                Prompt.assistant("Compacted summary."),
                Prompt.assistant("Recovered turn."),
            ],
            context_window=262_144,
            current_context_tokens=180_000,
        )
        agent = _make_agent(llm)
        agent.load_message_history(
            [
                Prompt.user("turn 1 " + ("x" * 20_000)),
                Prompt.assistant("reply 1"),
                Prompt.user("turn 2"),
                Prompt.assistant("reply 2"),
            ]
        )

        reply = await agent.generate([Prompt.user("continue")])
        assert reply.last_text() == "Recovered turn."
        assert llm.usage_accumulator.context_window_size == 262_144
        assert llm._context_window_override is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("supports_schemas", [True, False])
    async def test_client_summary_retries_once_with_tighter_budget_when_summary_overflows(
        self,
        supports_schemas: bool,
    ) -> None:
        from fast_agent.history.compaction import _client_summary, estimate_tokens

        summary_overflow = _openai_400(
            "This model's maximum context length is 32768 tokens. "
            "However, you requested 35000 tokens.",
            body={"error": {"code": "context_length_exceeded"}},
        )
        llm = _ReactiveFakeLLM(
            responses=[
                summary_overflow,
                Prompt.assistant("Tighter retried checkpoint summary."),
            ],
            context_window=65_536,
            current_context_tokens=50_000,
            supports_compaction_tool_schemas=supports_schemas,
        )
        tools = [Tool(name="search", input_schema={"type": "object"})]
        dense_code = [Prompt.user("def f():\n" + ("    x = 1 + 2\n" * 1_500)) for _ in range(12)]

        checkpoint = await _client_summary(
            cast("Any", llm),
            dense_code,
            "Summarize conversation.",
            "Summarize conversation.",
            context_window=65_536,
            tools=tools,
        )
        assert llm.call_tools == ([tools, tools] if supports_schemas else [None, None])
        for params in llm.call_params:
            assert params is not None
            assert params.sampling_tool_choice == ("none" if supports_schemas else None)
        assert checkpoint.text == "Tighter retried checkpoint summary."
        assert len(llm.calls) == 2
        assert estimate_tokens(llm.calls[1]) < estimate_tokens(llm.calls[0])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [413, 422, 500, 502])
    async def test_overflow_recovery_handles_413_422_and_proxy_5xx_without_false_positives(
        self, status_code: int
    ) -> None:
        from openai import APIStatusError

        from fast_agent.llm.fastagent_llm import FastAgentLLM

        request = httpx.Request("POST", "http://localhost:8000/v1/chat/completions")
        overflow_body = {
            "error": {
                "code": "context_length_exceeded",
                "message": "This model's maximum context length is 131072 tokens.",
            }
        }
        overflow_err = APIStatusError(
            "This model's maximum context length is 131072 tokens.",
            response=cast("Any", httpx.Response(status_code, request=request, json=overflow_body)),
            body=overflow_body,
        )
        assert is_context_length_overflow_error(overflow_err)
        assert extract_context_limit_from_error(overflow_err) == 131_072
        assert FastAgentLLM._is_fatal_retry_error(overflow_err) is True

        generic_err = APIStatusError(
            "Request Entity Too Large" if status_code == 413 else "Upstream failure",
            response=cast("Any", httpx.Response(status_code, request=request)),
            body=None,
        )
        assert not is_context_length_overflow_error(generic_err)
        if status_code in {413, 500, 502}:
            assert FastAgentLLM._is_fatal_retry_error(generic_err) is False

        llm = _ReactiveFakeLLM(
            responses=[
                overflow_err,
                Prompt.assistant("Summary after proxy overflow."),
                Prompt.assistant("Recovered after proxy overflow."),
            ],
            context_window=262_144,
            current_context_tokens=140_000,
        )
        agent = _make_agent(llm)
        agent.load_message_history(
            [
                Prompt.user("turn 1"),
                Prompt.assistant("reply 1"),
                Prompt.user("turn 2"),
                Prompt.assistant("reply 2"),
            ]
        )
        reply = await agent.generate([Prompt.user("next")])
        assert reply.last_text() == "Recovered after proxy overflow."
        assert llm.usage_accumulator.context_window_size == 131_072
