import pytest
from mcp.types import CallToolResult, TextContent
from openai.types.responses import Response

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider.openai.openresponses import OpenResponsesLLM
from fast_agent.llm.provider.openai.responses import _ResponsesCompletionResult
from fast_agent.types import LlmStopReason


@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_nano_stateless_tool_round_trip(status: str) -> None:
    model = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    llm = ModelFactory.create_factory(f"openresponses.{model}")(LlmAgent(AgentConfig("nano")))
    assert isinstance(llm, OpenResponsesLLM)
    reasoning = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": "  Inspect ticket.\n"}],
    }
    response = Response.model_validate(
        {
            "id": "resp_1",
            "created_at": 0,
            "object": "response",
            "model": model,
            "status": status,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "incomplete_details": {"reason": "max_output_tokens"}
            if status == "incomplete"
            else None,
            "output": [
                reasoning,
                {
                    "type": "function_call",
                    "name": "read_ticket",
                    "arguments": '{"id":1}',
                    "id": "fc_1",
                    "call_id": "call_1",
                    "status": "completed",
                },
            ],
        }
    )
    message = llm._finalize_responses_completion(
        result=_ResponsesCompletionResult(response, [], []),
        context=llm._responses_completion_context(llm.default_request_params),
    )
    if status == "incomplete":
        assert message.stop_reason == LlmStopReason.MAX_TOKENS
        assert not message.tool_calls
        return

    assert message.stop_reason == LlmStopReason.TOOL_USE
    assert message.tool_calls and list(message.tool_calls) == ["call_1"]
    items = llm._convert_message_to_items(message)
    items.extend(
        llm._convert_tool_results(
            {"call_1": CallToolResult(content=[TextContent(type="text", text="done")])}
        )
    )
    args = llm._build_response_args(items, llm.default_request_params, None)
    assert "previous_response_id" not in args
    assert args["input"][0] == reasoning
    call, result = args["input"][1:]
    assert call["type"] == "function_call"
    assert result["type"] == "function_call_output"
    assert call["call_id"] == result["call_id"] == "call_1"
