"""Wire contracts for explicit Responses custom tools and their Chat fallback."""

import json
from unittest.mock import AsyncMock

import httpx2
import pytest
from mcp_types import Tool
from openai import AsyncOpenAI

from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.openai.responses_websocket import send_response_request
from fast_agent.llm.request_params import RequestParams
from fast_agent.tools.apply_patch_tool import OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY


def _sandbox(fmt: dict[str, str]) -> Tool:
    return Tool(
        name="exec_sandbox",
        description="Run Python source.",
        input_schema={
            "type": "object",
            "properties": {"input": {"type": "string"}},
            "required": ["input"],
        },
        _meta={OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY: {"type": "custom", "format": fmt}},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gpt-6.3-astra", "gpt-6.2-sol"])
@pytest.mark.parametrize(
    "fmt",
    [
        {"type": "text"},
        {
            "type": "grammar",
            "syntax": "lark",
            "definition": "\nstart: SOURCE\nSOURCE: /[\\s\\S]+/\n",
        },
    ],
    ids=["text", "lark"],
)
async def test_responses_custom_tool_on_http_and_websocket(model: str, fmt: dict[str, str]) -> None:
    llm = ResponsesLLM(model=model, api_key="test")
    params = RequestParams(model=model)
    search = Tool(
        name="search",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        _meta={"other": True},
    )
    tools = [_sandbox(fmt.copy()), search]
    expected = [
        {
            "type": "custom",
            "name": "exec_sandbox",
            "description": "Run Python source.",
            "format": fmt,
        },
        {
            "type": "function",
            "name": "search",
            "description": "",
            "parameters": search.input_schema,
            "strict": False,
        },
    ]

    sent: list[httpx2.Request] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"})

    async with AsyncOpenAI(
        api_key="test",
        base_url="https://example.invalid/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        max_retries=0,
    ) as client:
        args = llm._build_response_args([], params, tools)
        async with llm._response_sse_stream(client=client, arguments=args):
            (request,) = sent
            assert request.url.path == "/v1/responses"
            assert json.loads(await request.aread())["tools"] == expected

    context = await llm._responses_ws_context(
        input_items=[], request_params=params, tools=tools, model_name=model
    )
    socket = AsyncMock()
    await send_response_request(socket, llm._new_ws_request_planner().plan(context.arguments))
    frame = json.loads(socket.send_str.await_args.args[0])
    assert frame["type"] == "response.create"
    assert frame["tools"] == expected


def test_responses_rejects_incomplete_grammar_before_sending() -> None:
    model = "gpt-6.3-astra"
    llm = ResponsesLLM(model=model)
    tool = _sandbox({"type": "grammar", "syntax": "lark"})
    with pytest.raises(ValueError, match="exec_sandbox.*definition"):
        llm._build_response_args([], RequestParams(model=model), [tool])


def test_chat_keeps_responses_custom_tool_as_nested_function() -> None:
    model = "gpt-5-mini"
    llm = OpenAILLM(model=model)
    tool = _sandbox({"type": "text"})
    assert llm._openai_completion_tools([tool], model) == [
        {
            "type": "function",
            "function": {
                "name": "exec_sandbox",
                "description": "Run Python source.",
                "parameters": tool.input_schema,
            },
        }
    ]
