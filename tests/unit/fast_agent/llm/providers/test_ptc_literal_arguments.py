"""Wire contracts for the two PTC literal transports. No provider calls."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from anthropic.types.beta import (
    BetaInputJSONDelta,
    BetaMessage,
    BetaRawContentBlockDeltaEvent,
    BetaRawContentBlockStartEvent,
    BetaRawContentBlockStopEvent,
    BetaToolUseBlock,
)
from mcp_types import Tool

from fast_agent.agents.tool_call_planning import plan_tool_calls
from fast_agent.config import OpenAISettings, ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.provider.anthropic.llm_anthropic import AnthropicLLM
from fast_agent.llm.provider.bedrock.llm_bedrock import BedrockLLM
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.ptc_arguments import literal_tool_match
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt_serialization import to_json_bytes
from fast_agent.ptc import PTC_TOOL_NAME, ProgrammaticToolRuntime
from fast_agent.ptc.literals import decode_literals

BODY = '"""λ"""\r\n```\r\n\\tail  '
RAW = "pass\r\n# %% literal:src\r\n" + BODY
MAPPED = {"code": "pass", "literals": {"src": BODY}}
DUPLICATE = r'{"code":"pass","literals":{"src":"hidden","\u0073rc":"last"}}'


def _tool(*, freeform: bool = False, off: bool = False) -> Tool:
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, literal_blocks="off" if off else "on")
    )
    runtime.model_tools([], tool_format="freeform" if freeform else "json")
    return runtime.tool()


def _responses(model: str) -> ResponsesLLM:
    return ResponsesLLM(
        context=Context(config=Settings(responses=OpenAISettings(api_key="test"))), model=model
    )


@pytest.mark.parametrize("model", ["gpt-6.3-astra", "gpt-6.2-sol"])
def test_responses_mixed_transport_and_history(model: str) -> None:
    llm = _responses(model)
    params = RequestParams(model=model)
    raw = _tool(freeform=True)
    custom = llm._build_response_args([], params, [raw])["tools"][0]
    assert custom["type"] == "custom"
    assert custom["format"]["syntax"] == "lark"
    assert "# %% literal:" in custom["description"]
    assert "parameters" not in custom

    mapped = _tool()
    function = llm._build_response_args([], params, [mapped])["tools"][0]
    assert function["strict"] is False
    assert function["parameters"]["required"] == ["code"]
    assert function["parameters"]["additionalProperties"] is False
    assert function["parameters"]["properties"]["literals"]["additionalProperties"] == {
        "type": "string"
    }
    assert "literals[" in function["description"]

    response = SimpleNamespace(
        output=[
            SimpleNamespace(type="custom_tool_call", name=raw.name, call_id="call_a", input=RAW),
            SimpleNamespace(
                type="function_call",
                name=raw.name,
                call_id="call_b",
                arguments=json.dumps({"input": RAW}),
            ),
            SimpleNamespace(
                type="function_call", name=raw.name, call_id="call_c", arguments=json.dumps(MAPPED)
            ),
        ]
    )
    assistant = llm._finalize_response(
        response, [], llm._responses_completion_context(params, [raw])
    )
    assert assistant.tool_calls
    for call in assistant.tool_calls.values():
        assert decode_literals(call.params.arguments or {})[1] == {"src": BODY}
    fresh = _responses(model)
    replay = fresh._convert_extended_messages_to_provider([assistant])
    assert [item["type"] for item in replay] == [
        "custom_tool_call",
        "function_call",
        "function_call",
    ]
    assert replay[0]["input"] == RAW
    assert json.loads(replay[1]["arguments"]) == {"input": RAW}
    assert json.loads(replay[2]["arguments"]) == MAPPED


def test_responses_duplicate_json_and_truncated_custom_are_not_programs() -> None:
    llm = _responses("gpt-6.3-astra")
    tool = _tool()
    ctx = llm._responses_completion_context(llm.default_request_params, [tool])
    response = SimpleNamespace(
        output=[
            SimpleNamespace(type="function_call", name=tool.name, call_id="a", arguments=DUPLICATE),
            SimpleNamespace(
                type="custom_tool_call", name=tool.name, call_id="b", input=RAW, status="incomplete"
            ),
            SimpleNamespace(type="function_call", name="other", call_id="c", arguments=DUPLICATE),
            SimpleNamespace(
                type="custom_tool_call",
                name=tool.name.upper(),
                call_id="d",
                input=RAW,
                arguments=json.dumps(MAPPED),
            ),
            SimpleNamespace(
                type="function_call",
                name=tool.name,
                call_id="e",
                input=RAW,
                arguments=json.dumps(MAPPED),
            ),
        ]
    )
    calls = llm._finalize_response(response, [], ctx).tool_calls
    assert calls
    assert calls["a"].params.arguments == calls["b"].params.arguments == {}
    assert calls["c"].params.arguments == json.loads(DUPLICATE)
    assert calls["d"].params.arguments == calls["e"].params.arguments == {}


def test_invalid_unicode_is_rejected_before_serializing_assistant_history() -> None:
    llm = _responses("gpt-6.3-astra")
    tool = _tool()
    ctx = llm._responses_completion_context(llm.default_request_params, [tool])

    def function(call_id: str, raw: str) -> SimpleNamespace:
        return SimpleNamespace(type="function_call", name=tool.name, call_id=call_id, arguments=raw)

    response = SimpleNamespace(
        output=[
            function("value", r'{"code":"pass","literals":{"src":"\ud800"}}'),
            function("key", r'{"code":"pass","literals":{"\udfff":"text"}}'),
            function("nested", r'{"code":"pass","extra":["\ud800"]}'),
            SimpleNamespace(
                type="custom_tool_call", name=tool.name, call_id="raw", input=RAW + "\ud800"
            ),
            function("pair", r'{"code":"pass","literals":{"src":"\ud83d\ude00"}}'),
        ]
    )
    assistant = llm._finalize_response(response, [], ctx)
    assert assistant.tool_calls
    for call_id in ("value", "key", "nested", "raw"):
        assert assistant.tool_calls[call_id].params.arguments == {}
    assert assistant.tool_calls["pair"].params.arguments == {
        "code": "pass",
        "literals": {"src": "😀"},
    }
    assert json.loads(to_json_bytes([assistant]))["messages"][0]["role"] == "assistant"


@pytest.mark.parametrize("freeform", [True, False])
def test_hf_fallback_and_request_local_decode(freeform: bool) -> None:
    llm = HuggingFaceLLM(context=Context(config=Settings()), model="moonshotai/Kimi-K2.5")
    tool = _tool(freeform=freeform)
    request = llm._openai_completion_request([], None, [tool])
    schema = request.arguments["tools"][0]["function"]["parameters"]
    assert schema == tool.input_schema
    assert set(schema["properties"]) == ({"input"} if freeform else {"code", "literals"})
    legacy = llm._openai_completion_request([], None, [_tool(off=True)])
    args = {"input": RAW} if freeform else MAPPED

    def decode(raw: str, *, enabled: bool = True) -> Any:
        fn = SimpleNamespace(name=tool.name, arguments=raw)
        calls = llm._openai_requested_tool_calls(
            [SimpleNamespace(id="c", function=fn)],
            literal_tool=(request if enabled else legacy).literal_tool,
        )
        return calls["c"].params.arguments

    assert decode(json.dumps(args)) == args
    assert decode(DUPLICATE) == {}
    assert decode(r'{"input":"pass\n# %% literal:src\n\ud800"}') == {}
    assert decode('{"code":"pass","code":"pass"}') == {}
    assert decode('{"code":"pass","literals":') == {}
    assert decode(DUPLICATE, enabled=False) == json.loads(DUPLICATE)


def test_hf_partial_json_cannot_run_after_case_correction() -> None:
    llm = HuggingFaceLLM(context=Context(config=Settings()), model="moonshotai/Kimi-K2.5")
    tool = _tool()
    distinct = Tool(name=tool.name.upper(), input_schema=tool.input_schema)

    def planned(tools: list[Tool]) -> Any:
        request = llm._openai_completion_request([], None, tools)
        fn = SimpleNamespace(name=distinct.name, arguments='{"code":"pass","literals":')
        calls = llm._openai_requested_tool_calls(
            [SimpleNamespace(id="c", function=fn)], literal_tool=request.literal_tool
        )
        names = {tool.name for tool in tools}
        return plan_tool_calls(
            list(calls.items()), known_tool_names=names, case_insensitive_tool_names=names
        ).planned_calls[0]

    corrected = planned([tool])
    assert corrected.name == tool.name
    assert corrected.arguments == {}
    other = planned([tool, distinct])
    assert other.name == distinct.name
    assert other.arguments == {"code": "pass"}


@pytest.mark.asyncio
async def test_anthropic_checks_raw_deltas_before_accepting_sdk_snapshot() -> None:
    llm = AnthropicLLM(context=Context(config=Settings()), model="claude-test")
    tool = _tool()
    wire = await llm._prepare_tools("claude-test", tools=[tool])
    assert wire[0]["input_schema"] == tool.input_schema
    block = BetaToolUseBlock(type="tool_use", name=tool.name.upper(), id="call", input={})
    stream = MagicMock()
    stream.__aiter__.return_value = [
        BetaRawContentBlockStartEvent(type="content_block_start", index=0, content_block=block),
        BetaRawContentBlockDeltaEvent(
            type="content_block_delta",
            index=0,
            delta=BetaInputJSONDelta(type="input_json_delta", partial_json=DUPLICATE),
        ),
        BetaRawContentBlockStopEvent(type="content_block_stop", index=0),
    ]
    snapshot = block.model_copy(update={"input": json.loads(DUPLICATE)})
    stream.get_final_message = AsyncMock(
        return_value=BetaMessage.model_construct(
            content=[snapshot], stop_reason="tool_use", usage=None
        )
    )
    message, _, _ = await llm._process_stream(
        stream, "claude-test", literal_tool=literal_tool_match([tool])
    )
    assert isinstance(message.content[0], BetaToolUseBlock)
    assert message.content[0].input == {}


def test_google_native_keeps_the_json_schema() -> None:
    pytest.importorskip("google.genai")
    from fast_agent.llm.provider.google.google_converter import GoogleConverter

    tool = _tool()
    wire = GoogleConverter().convert_to_google_tools([tool])
    assert wire[0].function_declarations
    assert wire[0].function_declarations[0].parameters_json_schema == tool.input_schema


@pytest.mark.asyncio
async def test_bedrock_rejects_only_enabled_ptc_before_opening_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = BedrockLLM(model="test.model")
    client = MagicMock(side_effect=AssertionError("client requested"))
    monkeypatch.setattr(llm, "_get_bedrock_runtime_client", client)
    for tool in [_tool(), _tool(freeform=True)]:
        with pytest.raises(ValueError, match="ptc.literal_blocks"):
            await llm._bedrock_completion({}, tools=[tool])
    client.assert_not_called()
    unrelated = Tool(name=PTC_TOOL_NAME, input_schema=_tool().input_schema)
    for tool in [_tool(off=True), unrelated]:
        with pytest.raises(AssertionError, match="client requested"):
            await llm._bedrock_completion({}, tools=[tool])
