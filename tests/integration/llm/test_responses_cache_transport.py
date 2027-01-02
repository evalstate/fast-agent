"""Real SDK requests to a local Responses simulator. No provider credentials."""

import base64
import json
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import pytest_asyncio
from aiohttp import WSMsgType, web
from mcp_types import CallToolResult, ImageContent, TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.agents.tool_runner import ToolRunner, ToolRunnerHooks
from fast_agent.config import CodexResponsesSettings, OpenAISettings, Settings
from fast_agent.constants import FAST_AGENT_PENDING_MEDIA_ATTACHMENTS
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.core.queued_input import queued_input_source
from fast_agent.history.turns import tool_loop_message
from fast_agent.interfaces import AgentProtocol
from fast_agent.llm.provider.openai import codex_persistent
from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import from_json, to_json

pytestmark = [pytest.mark.integration, pytest.mark.simulated_endpoints, pytest.mark.asyncio]


@pytest_asyncio.fixture
async def simulator(unused_tcp_port: int) -> AsyncIterator[tuple[str, list[dict[str, Any]]]]:
    requests: list[dict[str, Any]] = []

    def events(payload: dict[str, Any]) -> list[dict[str, Any]]:
        requests.append(payload)
        number = len(requests)
        response = {
            "id": f"resp_{number}",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": payload["model"],
            # Deliberately report the baseline, NOT the effective effort.
            "reasoning": payload.get("reasoning"),
            "output": [
                {
                    "type": "message",
                    "id": f"msg_{number}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "OK", "annotations": []}],
                }
            ],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        }
        if number == 1 and any(
            block.get("text") == "Call tool"
            for item in payload["input"]
            for block in item.get("content", [])
        ):
            tool_call = {
                "type": "function_call",
                "id": "fc_test",
                "call_id": "call_test",
                "name": "test_tool",
                "arguments": "{}",
                "status": "completed",
            }
            response["output"] = [tool_call]
            return [
                {"type": "response.created", "response": {**response, "output": []}},
                {"type": "response.output_item.added", "output_index": 0, "item": tool_call},
                {"type": "response.output_item.done", "output_index": 0, "item": tool_call},
                {"type": "response.completed", "response": response},
            ]
        return [
            {"type": "response.created", "response": {**response, "output": []}},
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**response["output"][0], "content": []},
            },
            {
                "type": "response.content_part.added",
                "output_index": 0,
                "content_index": 0,
                "item_id": f"msg_{number}",
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
            {
                "type": "response.output_text.delta",
                "delta": "OK",
                "output_index": 0,
                "content_index": 0,
                "item_id": f"msg_{number}",
            },
            {"type": "response.output_item.done", "output_index": 0, "item": response["output"][0]},
            {"type": "response.completed", "response": response},
        ]

    async def sse(request: web.Request) -> web.Response:
        payload = await request.json()
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events(payload))
        return web.Response(text=body, content_type="text/event-stream")

    async def websocket(request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        async for message in socket:
            if message.type == WSMsgType.TEXT:
                for event in events(json.loads(message.data)):
                    await socket.send_json(event)
        return socket

    app = web.Application()
    app.router.add_post("/v1/responses", sse)
    app.router.add_get("/v1/responses", websocket)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
    try:
        yield f"http://127.0.0.1:{unused_tcp_port}/v1", requests
    finally:
        await runner.cleanup()


async def make_agent(
    url: str,
    *,
    codex: bool,
    transport: str,
    model: str = "gpt-6-astra",
    lite: bool = False,
    tools: Sequence[Callable[..., Any]] | None = None,
) -> tuple[LlmAgent, ResponsesLLM]:
    claim = {"https://api.openai.com/auth": {"chatgpt_account_id": "local-test"}}
    token = "test." + base64.urlsafe_b64encode(json.dumps(claim).encode()).decode() + ".test"
    context = Context(
        config=Settings(
            responses=OpenAISettings(api_key="local-test", base_url=url),
            codexresponses=CodexResponsesSettings(api_key=token, base_url=url),
        )
    )
    config = AgentConfig(name="cache-test", model=model)
    agent = (
        ToolAgent(config, tools, context=context)
        if tools is not None
        else LlmAgent(config, context=context)
    )

    def factory(agent: AgentProtocol, **kwargs: Any) -> ResponsesLLM:
        if codex:
            return CodexResponsesLLM(agent=agent, lite=lite, **kwargs)
        return ResponsesLLM(agent=agent, **kwargs)

    llm = await agent.attach_llm(
        factory,
        model=model,
        transport=transport,
        reasoning_effort="low",
    )
    assert isinstance(llm, ResponsesLLM)
    return agent, llm


def updates(payload: dict[str, Any]) -> list[str]:
    return [
        item["reasoning"]["effort"]
        for item in payload["input"]
        if item["type"] == "configuration_update"
    ]


@pytest.mark.parametrize(("codex", "lite"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("transport", ["sse", "websocket"])
async def test_effort_history_resume_and_clear(
    simulator, codex: bool, lite: bool, transport: str
) -> None:
    url, requests = simulator
    agent, llm = await make_agent(url, codex=codex, transport=transport, lite=lite)
    try:
        for effort in ("low", "high", "high", "low"):
            llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value=effort))
            await agent.generate([Prompt.user(f"Work at {effort}")])
        key = requests[0]["prompt_cache_key"]
        assert all(request["prompt_cache_key"] == key for request in requests)
        assert all(request["reasoning"]["effort"] == "low" for request in requests)
        if transport == "sse":
            assert [updates(request) for request in requests] == [
                [],
                ["high"],
                ["high"],
                ["high", "low"],
            ]
        else:
            assert [updates(request) for request in requests] == [[], ["high"], [], ["low"]]
            assert all("previous_response_id" in request for request in requests[1:])
        # Only the opt-in Codex Lite contract pins reasoning context.
        assert all(
            request["reasoning"].get("context") == ("all_turns" if lite else None)
            for request in requests
        )
        for request in requests:
            for index, item in enumerate(request["input"]):
                if item["type"] == "configuration_update":
                    assert request["input"][index + 1]["role"] == "user"
        saved = to_json(agent.message_history)
    finally:
        await llm.close()

    resumed, llm = await make_agent(url, codex=codex, transport=transport, lite=lite)
    try:
        resumed.load_message_history(from_json(saved))
        await resumed.generate([Prompt.user("Resume")])
        replay = requests[-1]
        assert replay["prompt_cache_key"] == key
        assert replay["reasoning"]["effort"] == "low"
        assert updates(replay) == ["high", "low"]
        # Full replay must retain the original positions, not move updates to the end.
        user_efforts = []
        effective = replay["reasoning"]["effort"]
        for item in replay["input"]:
            if item["type"] == "configuration_update":
                effective = item["reasoning"]["effort"]
            elif item.get("role") == "user":
                user_efforts.append(effective)
        assert user_efforts == ["low", "high", "high", "low", "low"]

        # Summary compaction replaces the prefix and retains a tail. A surviving
        # high-effort turn establishes a fresh baseline, without stale indices.
        history = from_json(saved)
        resumed.load_message_history([Prompt.user("Summary"), *history[4:]])
        llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value="high"))
        await resumed.generate([Prompt.user("After compaction")])
        assert requests[-1]["reasoning"]["effort"] == "high"
        assert updates(requests[-1]) == ["low", "high"]

        resumed.clear(clear_prompts=True)
        await resumed.generate([Prompt.user("Fresh")])
        assert requests[-1]["reasoning"]["effort"] == "high"
        assert updates(requests[-1]) == []
        assert requests[-1]["prompt_cache_key"] != key
    finally:
        await llm.close()


@pytest.mark.parametrize("codex", [False, True])
async def test_unsupported_model_and_explicit_overrides(simulator, codex: bool) -> None:
    url, requests = simulator
    agent, llm = await make_agent(url, codex=codex, transport="sse", model="gpt-5.4")
    try:
        for effort in ("low", "high"):
            await agent.generate(
                [Prompt.user("Work")],
                RequestParams(
                    metadata={
                        "prompt_cache_key": "explicit-key",
                        "reasoning": {"effort": effort},
                    }
                ),
            )
        assert [request["reasoning"]["effort"] for request in requests] == ["low", "high"]
        assert all(not updates(request) for request in requests)
        assert all(request["prompt_cache_key"] == "explicit-key" for request in requests)
    finally:
        await llm.close()


async def test_astra_explicit_effort_override(simulator) -> None:
    url, requests = simulator
    agent, llm = await make_agent(url, codex=False, transport="sse")
    try:
        for effort in ("low", "high"):
            await agent.generate(
                [Prompt.user("Work")],
                RequestParams(
                    metadata={
                        "prompt_cache_key": "explicit-key",
                        "reasoning": {"effort": effort},
                    }
                ),
            )
        assert requests[-1]["reasoning"]["effort"] == "low"
        assert requests[-1]["prompt_cache_key"] == "explicit-key"
        assert updates(requests[-1]) == ["high"]
    finally:
        await llm.close()


@pytest.mark.parametrize("codex", [False, True])
@pytest.mark.parametrize("transport", ["sse", "websocket"])
async def test_latest_explicit_key_survives_next_turn_and_resume(
    simulator, codex: bool, transport: str
) -> None:
    url, requests = simulator
    agent, llm = await make_agent(url, codex=codex, transport=transport)
    try:
        for key, effort in (("key-A", "low"), ("key-B", "high"), (None, "high")):
            llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value=effort))
            await agent.generate(
                [Prompt.user("Work")],
                RequestParams(metadata={"prompt_cache_key": key} if key else {}),
            )
        assert [request["prompt_cache_key"] for request in requests] == ["key-A", "key-B", "key-B"]
        saved = to_json(agent.message_history)
    finally:
        await llm.close()

    resumed, llm = await make_agent(url, codex=codex, transport=transport)
    try:
        resumed.load_message_history(from_json(saved))
        llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value="high"))
        await resumed.generate([Prompt.user("Resume")])
        assert requests[-1]["prompt_cache_key"] == "key-B"
        assert all(request["reasoning"]["effort"] == "low" for request in requests)
        assert updates(requests[-1]) == ["high"]
    finally:
        await llm.close()


@pytest.mark.parametrize("codex", [False, True])
@pytest.mark.parametrize("transport", ["sse", "websocket"])
@pytest.mark.parametrize(
    ("model", "override"),
    [("gpt-5.4", "gpt-6-astra"), ("gpt-6-astra", "gpt-5.4")],
)
async def test_extra_body_cannot_cross_astra_boundary(
    simulator, codex: bool, transport: str, model: str, override: str
) -> None:
    url, requests = simulator
    agent, llm = await make_agent(url, codex=codex, transport=transport, model=model)
    try:
        with pytest.raises(ModelConfigError, match="directly in metadata"):
            await agent.generate(
                [Prompt.user("Work")],
                RequestParams(metadata={"extra_body": {"model": override, "truncation": "auto"}}),
            )
        assert requests == []
    finally:
        await llm.close()


async def test_non_astra_extra_body_model_override_is_unchanged(simulator) -> None:
    url, requests = simulator
    agent, llm = await make_agent(url, codex=False, transport="sse", model="gpt-5.4")
    try:
        await agent.generate(
            [Prompt.user("Work")],
            RequestParams(metadata={"extra_body": {"model": "gpt-5.2"}}),
        )
        assert requests[-1]["model"] == "gpt-5.2"
        assert not updates(requests[-1])
    finally:
        await llm.close()


@pytest.mark.parametrize("codex", [False, True])
@pytest.mark.parametrize("transport", ["sse", "websocket"])
@pytest.mark.parametrize("pending_media", [False, True])
async def test_tool_error_and_staged_media_wait_for_genuine_turn(
    simulator, codex: bool, transport: str, pending_media: bool
) -> None:
    url, requests = simulator
    _, llm = await make_agent(url, codex=codex, transport=transport)
    history = [Prompt.user("Call tool")]
    try:
        response = await llm._apply_prompt_provider_specific(history)
        assert response.tool_calls and "call_test" in response.tool_calls
        history.append(response)
        runner = ToolRunner(agent=ToolAgent(AgentConfig("staging"), []), messages=[])
        runner._stage_tool_response(
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="Tool execution failed")],
                tool_results={
                    "call_test": CallToolResult(
                        content=[TextContent(type="text", text="Error")], is_error=True
                    )
                },
                channels={
                    FAST_AGENT_PENDING_MEDIA_ATTACHMENTS: [
                        ImageContent(type="image", data="abcd", mime_type="image/png")
                    ]
                }
                if pending_media
                else None,
            )
        )
        history.extend(runner.delta_messages)
        history = from_json(to_json(history))
        llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value="high"))
        history.append(await llm._apply_prompt_provider_specific(history))
        assert not updates(requests[-1])
        history.append(Prompt.user("Next task"))
        await llm._apply_prompt_provider_specific(history)
        assert updates(requests[-1]) == ["high"]
        assert all(request["reasoning"]["effort"] == "low" for request in requests)
        items = requests[-1]["input"]
        index = next(i for i, item in enumerate(items) if item["type"] == "configuration_update")
        assert items[index + 1]["content"] == [{"type": "input_text", "text": "Next task"}]
    finally:
        await llm.close()


def format_updates(payload: dict[str, Any]) -> list[str]:
    return [
        item["text"]["format"]["type"]
        for item in payload["input"]
        if item["type"] == "configuration_update" and "text" in item
    ]


@pytest.mark.parametrize(("codex", "lite"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("transport", ["sse", "websocket"])
async def test_gpt62_history_is_append_only_across_system_prompt_and_format_changes(
    simulator, codex: bool, lite: bool, transport: str
) -> None:
    url, requests = simulator
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "count",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"total": {"type": "integer"}},
                "required": ["total"],
                "additionalProperties": False,
            },
        },
    }
    turns = [
        RequestParams(),
        RequestParams(response_format=response_format),
        RequestParams(),
    ]

    async def run(agent: LlmAgent) -> None:
        for params in turns:
            await agent.generate([Prompt.user("Work")], params)

    agent, llm = await make_agent(
        url, codex=codex, transport=transport, model="gpt-6.2-sol", lite=lite
    )
    agent.set_instruction("Stable system prompt")
    try:
        await run(agent)
        saved = to_json(agent.message_history)
    finally:
        await llm.close()

    for request in requests:
        # Turn-scoped on GPT-6.2: the system prompt must lead the input instead.
        assert "instructions" not in request
        assert "format" not in request.get("text", {})
    if transport == "sse":
        assert [format_updates(request) for request in requests] == [
            [],
            ["json_schema"],
            ["json_schema", "text"],
        ]
        # Every request extends the previous one, so cached reasoning stays valid.
        for before, after in zip(requests, requests[1:], strict=False):
            assert after["input"][: len(before["input"])] == before["input"]
    else:
        assert [format_updates(request) for request in requests] == [[], ["json_schema"], ["text"]]

    resumed, llm = await make_agent(
        url, codex=codex, transport="sse", model="gpt-6.2-sol", lite=lite
    )
    resumed.set_instruction("Stable system prompt")
    try:
        resumed.load_message_history(from_json(saved))
        await resumed.generate([Prompt.user("Resume")])
        replay = requests[-1]["input"]
        developer = [
            item for item in replay if item["type"] == "message" and item["role"] == "developer"
        ]
        assert developer == [
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "Stable system prompt"}],
            }
        ]
        assert format_updates(requests[-1]) == ["json_schema", "text"]
        if transport == "sse":
            assert replay[: len(requests[2]["input"])] == requests[2]["input"]
    finally:
        await llm.close()


@pytest_asyncio.fixture
async def turn_state_simulator(
    unused_tcp_port: int,
) -> AsyncIterator[tuple[str, list[dict[str, Any]]]]:
    """Codex-like server issuing a fresh ``x-codex-turn-state`` per response.

    Each recorded request has its payload and the turn state it carried (HTTP header
    over SSE, client metadata over WebSockets).
    """
    seen: list[dict[str, Any]] = []

    def respond(payload: dict[str, Any], turn_state: str | None) -> tuple[str, list[dict]]:
        seen.append({"payload": payload, "turn_state": turn_state})
        number = len(seen)
        if number == 1:
            output = {
                "type": "function_call",
                "id": f"fc_{number}",
                "call_id": f"call_{number}",
                "name": "test_tool",
                "arguments": "{}",
                "status": "completed",
            }
        else:
            output = {
                "type": "message",
                "id": f"msg_{number}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "OK", "annotations": []}],
            }
        response = {
            "id": f"resp_{number}",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": payload["model"],
            "output": [output],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        }
        return f"state-{number}", [
            {"type": "response.created", "response": {**response, "output": []}},
            {"type": "response.output_item.added", "output_index": 0, "item": output},
            {"type": "response.output_item.done", "output_index": 0, "item": output},
            {"type": "response.completed", "response": response},
        ]

    async def sse(request: web.Request) -> web.Response:
        state, events = respond(await request.json(), request.headers.get("x-codex-turn-state"))
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return web.Response(
            text=body, content_type="text/event-stream", headers={"x-codex-turn-state": state}
        )

    async def websocket(request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        async for message in socket:
            if message.type == WSMsgType.TEXT:
                payload = json.loads(message.data)
                metadata = payload.get("client_metadata") or {}
                state, events = respond(payload, metadata.get("x-codex-turn-state"))
                await socket.send_json(
                    {"type": "codex.response.metadata", "headers": {"x-codex-turn-state": state}}
                )
                for event in events:
                    await socket.send_json(event)
        return socket

    app = web.Application()
    app.router.add_post("/v1/responses", sse)
    app.router.add_get("/v1/responses", websocket)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
    try:
        yield f"http://127.0.0.1:{unused_tcp_port}/v1", seen
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("transport", ["sse", "websocket"])
@pytest.mark.parametrize(
    ("model", "effort"), [("gpt-6.2-sol", "low"), ("gpt-6.3-astra", "persistent")]
)
@pytest.mark.parametrize("queued_input", [False, True])
async def test_codex_turn_state_is_replayed_within_a_turn_only(
    turn_state_simulator, transport: str, model: str, effort: str, queued_input: bool
) -> None:
    url, seen = turn_state_simulator
    _, llm = await make_agent(url, codex=True, transport=transport, model=model)
    if effort == "persistent":
        llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value="persistent"))
    history = [Prompt.user("Call tool")]
    try:
        history.append(await llm._apply_prompt_provider_specific(history))
        assert history[-1].tool_calls and "call_1" in history[-1].tool_calls
        history.append(
            PromptMessageExtended(
                role="user",
                tool_results={
                    "call_1": CallToolResult(content=[TextContent(type="text", text="result")])
                },
            )
        )
        if queued_input:
            history.append(tool_loop_message(Prompt.user("Check the docs too")))
        if effort == "low":
            llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value="high"))
        history.append(await llm._apply_prompt_provider_specific(history))
        history.append(Prompt.user("Next task"))
        await llm._apply_prompt_provider_specific(history)
    finally:
        await llm.close()

    # The tool continuation keeps the turn's routing; the next user turn starts fresh.
    assert [request["turn_state"] for request in seen] == [None, "state-1", None]
    if queued_input:
        assert "Check the docs too" in json.dumps(seen[1]["payload"]["input"])
    if effort == "low":
        assert not updates(seen[1]["payload"])
        assert updates(seen[2]["payload"]) == ["high"]
    else:
        assert all(request["payload"]["reasoning"]["effort"] == "disabled" for request in seen)
        original = seen[0]["payload"]["input"]
        assert "The task deadline is" in json.dumps(original)
        continuation = seen[1]["payload"]["input"]
        if transport == "sse":
            assert continuation[: len(original)] == original
            continuation = continuation[len(original) :]
        assert "The task deadline is" not in json.dumps(continuation)
    if transport == "websocket":
        # Routing metadata must not defeat incremental continuation.
        assert "previous_response_id" in seen[1]["payload"]


@pytest.mark.parametrize("transport", ["sse", "websocket"])
@pytest.mark.parametrize("interrupted", [False, True], ids=["hook", "interrupted"])
@pytest.mark.parametrize("persistent", [False, True], ids=["fixed", "persistent"])
async def test_new_prompt_resets_routing_and_applies_current_effort(
    turn_state_simulator,
    transport: str,
    interrupted: bool,
    persistent: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the runner and its history folding, not just the provider."""
    now = datetime(2026, 12, 30, 0, 0, tzinfo=UTC)

    class Clock:
        @staticmethod
        def now(tz: object) -> datetime:
            return now

    def test_tool() -> str:
        return "Tool result"

    async def interrupt(runner: ToolRunner, messages: list[PromptMessageExtended]) -> None:
        if runner.iteration:
            raise RuntimeError("interrupted after tool")

    async def annotate(runner: ToolRunner, messages: list[PromptMessageExtended]) -> None:
        runner.append_messages("Notice from hook")

    monkeypatch.setattr(codex_persistent, "datetime", Clock)
    url, seen = turn_state_simulator
    agent, llm = await make_agent(
        url, codex=True, transport=transport, model="gpt-6.3-astra", tools=[test_tool]
    )
    try:
        if persistent:
            llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value="persistent"))
        if interrupted:
            agent.tool_runner_hooks = ToolRunnerHooks(before_llm_call=interrupt)
            with pytest.raises(RuntimeError, match="interrupted after tool"):
                await agent.generate("Call tool")
            assert agent.message_history[-1].tool_results
            agent.tool_runner_hooks = None
        else:
            # Input merged with a tool result stays in-turn, unlike the same
            # kind of input appended to the next prompt by a hook.
            with queued_input_source(agent, lambda: ["Also check the docs"]):
                await agent.generate("Call tool")
            assert seen[1]["turn_state"] == "state-1"
            assert "Also check the docs" in json.dumps(seen[1]["payload"]["input"])
            agent.tool_runner_hooks = ToolRunnerHooks(before_llm_call=annotate)

        now += timedelta(hours=6)
        if not persistent:
            llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value="high"))
        await agent.generate("Next task")
    finally:
        await llm.close()

    payload = seen[-1]["payload"]
    sent = json.dumps(payload["input"])
    assert "Next task" in sent
    assert ("Tool result" if interrupted else "Notice from hook") in sent
    assert seen[-1]["turn_state"] is None
    if persistent:
        assert "deadline is 2026-12-31 06:00:00 UTC" in sent
    else:
        assert updates(payload) == ["high"]
