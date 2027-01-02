"""Public Persistent requests, using the normal API key route against local transports."""

from __future__ import annotations

import asyncio
import json
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from aiohttp import web
from mcp_types import CallToolResult, TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.config import OpenAISettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.history.compaction import build_summary_message
from fast_agent.history.turns import tool_loop_message
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.reasoning_effort import parse_reasoning_setting
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import from_json, to_json
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui.live.command_io import LiveCommandIO
from fast_agent.ui.live.controller import LiveSessionController
from fast_agent.ui.live.model import QueuedInputMessage, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from tests.integration.cli.terminal import cli as _cli  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.simulated_endpoints, pytest.mark.asyncio]

MODEL = "gpt-6.3-astra"
DEADLINE = {
    "type": "reasoning_deadline",
    "id": "rd_1",
    "deadline": "2026-12-08T14:00:00Z",
    "reason": "activated",
}
CLOCK = [
    {"type": "current_time_reminder", "id": "ctr_1", "current_time": "2026-12-07T14:00:00Z"},
    {"type": "clock_call", "id": "cc_1", "call_id": "time_1"},
    {
        "type": "clock_call_output",
        "id": "co_1",
        "call_id": "time_1",
        "output": "2026-12-07T14:20:00Z",
    },
]


def message(text: str, phase: str = "final_answer") -> dict[str, Any]:
    return {
        "type": "message",
        "id": f"msg_{text}",
        "role": "assistant",
        "phase": phase,
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def call(number: int) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{number}",
        "call_id": f"call_{number}",
        "name": "ping",
        "arguments": "{}",
        "status": "completed",
    }


FIRST = [
    DEADLINE,
    CLOCK[0],
    message("Checking", "commentary"),
    {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque", "summary": []},
    *CLOCK[1:],
    {
        "type": "web_search_call",
        "id": "ws_1",
        "action": {"type": "search", "query": "xyz"},
        "status": "completed",
    },
    call(1),
]


@pytest_asyncio.fixture
async def endpoint(unused_tcp_port: int):
    seen = []
    script = []

    def events(body: dict[str, Any]) -> list[dict[str, Any]]:
        seen.append(body)
        step = script.pop(0)
        if step == "reject":
            return [
                {
                    "type": "error",
                    "status": 400,
                    "error": {"code": "reasoning_deadline_exceeded", "message": "expired"},
                }
            ]
        if step == "fallback":
            return [
                {
                    "type": "response.created",
                    "response": {"id": "before_fallback", "status": "in_progress"},
                },
                {"type": "error", "error": {"code": "websocket_unavailable", "message": "use SSE"}},
            ]
        if step == "reconnect":
            return [
                {
                    "type": "error",
                    "error": {"code": "previous_response_not_found", "message": "lost"},
                }
            ]
        expired = step == "expired"
        response = {
            "id": f"resp_{len(seen)}",
            "object": "response",
            "model": MODEL,
            "status": "completed",
            "created_at": 1,
            "output": [] if expired else step,
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        }
        frames = [
            {
                "type": "response.created",
                "response": {**response, "output": [], "status": "in_progress"},
            }
        ]
        for i, item in enumerate(response["output"]):
            for event in ("added", "done"):
                frames.append(
                    {"type": f"response.output_item.{event}", "output_index": i, "item": item}
                )
                if item["type"] == "message" and event == "added":
                    frames.append(
                        {
                            "type": "response.output_text.delta",
                            "item_id": item["id"],
                            "output_index": i,
                            "content_index": 0,
                            "delta": item["content"][0]["text"],
                        }
                    )
        if expired:
            response.update(
                status="incomplete", incomplete_details={"reason": "reasoning_deadline_exceeded"}
            )
        frames.append({"type": "response." + response["status"], "response": response})
        return frames

    async def handle(request: web.Request) -> web.StreamResponse:
        assert request.headers["Authorization"] == "Bearer local-api-key"
        if request.method == "POST":
            frames = events(await request.json())
            if frames[0]["type"] == "error":
                return web.json_response({"error": frames[0]["error"]}, status=400)
            body = "".join(f"data: {json.dumps(e)}\n\n" for e in frames)
            return web.Response(text=body, content_type="text/event-stream")
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        async for frame in socket:
            for event in events(frame.json()):
                await socket.send_json(event)
        return socket

    app = web.Application()
    app.router.add_route("*", "/v1/responses", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
    config = Settings(
        responses=OpenAISettings(
            api_key="local-api-key", base_url=f"http://127.0.0.1:{unused_tcp_port}/v1"
        )
    )
    try:
        yield config, seen, script
    finally:
        await runner.cleanup()


async def public_agent(config: Settings, transport: str, calls: list[str]):
    def ping() -> str:
        calls.append("ping")
        return "PONG"

    agent = ToolAgent(AgentConfig(name="test"), [ping], context=Context(config=config))
    llm = await agent.attach_llm(
        ModelFactory.create_factory(f"responses.{MODEL}?reasoning=persistent&transport={transport}")
    )
    assert isinstance(llm, ResponsesLLM)
    return agent, llm


def assert_persistent(request: dict[str, Any]) -> None:
    assert request["reasoning"]["experimental"] == {"persistent": {"deadline": "24h"}}
    assert "effort" not in request["reasoning"]
    assert request["store"] is False
    assert "reasoning.encrypted_content" in request["include"]
    assert [t for t in request["tools"] if t["type"] == "clock"] == [{"type": "clock"}]
    assert "<persistent_mode>" not in str(request)
    assert not any(
        "reasoning" in item for item in request["input"] if item["type"] == "configuration_update"
    )


async def test_go_public_persistent_uses_openai_api_key(endpoint, cli) -> None:
    config, seen, script = endpoint
    script.append([DEADLINE, message("API-ready")])
    url = config.responses.base_url
    (cli.cwd / "fastagent.config.yaml").write_text(f"responses:\n  base_url: {url}\n")
    result = await asyncio.to_thread(
        subprocess.run,
        cli.argv(
            "go",
            "--model",
            "responses.gpt-6.3-astra?reasoning=persistent",
            "-m",
            "Hello",
            pick_model=True,
        ),
        cwd=cli.cwd,
        env={**cli.env, "OPENAI_API_KEY": "local-api-key", "OPENAI_BASE_URL": url},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == b"API-ready"
    assert len(seen) == 1 and seen[0]["model"] == MODEL
    assert_persistent(seen[0])


async def test_live_f6_changes_first_request_after_cli_resume(endpoint, cli) -> None:
    config, seen, script = endpoint
    script.extend([[message("first-answer")], [DEADLINE, message("resumed-answer")]])
    url = config.responses.base_url
    cli.env.update(OPENAI_API_KEY="local-api-key", OPENAI_BASE_URL=url)
    (cli.cwd / "fastagent.config.yaml").write_text(f"responses:\n  base_url: {url}\n")
    home = cli.cwd / ".fast-agent"

    def run_turn(*args: str, change_effort: bool) -> None:
        with cli.terminal("go", *args, pick_model=True, session_home=home) as tty:
            ready = b"\x1b]7501;state=idle"
            tty.expect(ready)
            start = len(tty.output)
            tty.send(b"Hello\r")
            tty.expect(b"\x1b]7501;state=working", start=start)
            tty.expect(ready, start=start)
            if change_effort:
                start = len(tty.output)
                tty.send(b"\x1b[17~")  # F6: max -> persistent, then exit without sending.
                tty.expect(b"persistent", start=start)
            tty.send(b"/exit\r")
            tty.finish()

    await asyncio.to_thread(
        run_turn, "--model", f"responses.{MODEL}?reasoning=max&transport=sse", change_effort=True
    )
    assert seen[0]["reasoning"]["effort"] == "max"
    (snapshot,) = (home / "sessions-v9").glob("*/session.json")
    await asyncio.to_thread(run_turn, "--resume", snapshot.parent.name, change_effort=False)
    assert len(seen) == 2
    assert_persistent(seen[1])


@pytest.mark.parametrize("transport", ["sse", "websocket"])
async def test_clock_and_local_tool_replay_and_resume(endpoint, transport: str) -> None:
    config, seen, script = endpoint
    calls = []
    agent, llm = await public_agent(config, transport, calls)
    script.append(FIRST)
    if transport == "websocket":
        script.append("reconnect")
    script.append([message("Done")])
    try:
        answer = await agent.generate("Check")
        assert answer.last_text() == "Done"
        assert calls == ["ping"]
        for request in seen:
            assert_persistent(request)
            assert any(t.get("name") == "ping" for t in request["tools"])
        if transport == "websocket":
            assert seen[1]["previous_response_id"] == "resp_1"
            assert [item["type"] for item in seen[1]["input"]] == ["function_call_output"]
        assert "previous_response_id" not in seen[-1]
        items = seen[-1]["input"]
        assert items[:-1] == [*seen[0]["input"], *FIRST]
        assert items[-1]["type"] == "function_call_output"
        assert items[-1]["call_id"] == "call_1"
        assert "PONG" in str(items[-1])
        saved = to_json(agent.message_history)
    finally:
        await llm.close()

    agent, llm = await public_agent(config, transport, calls)
    agent.load_message_history(from_json(saved))
    renewed = {**DEADLINE, "id": "rd_2", "deadline": "2026-12-09T21:00:00Z", "reason": "turn_start"}
    script.extend([[renewed, message("Two")], [message("Fixed")], [message("Again")]])
    try:
        await agent.generate("New turn")
        assert_persistent(seen[-1])
        assert seen[-1]["input"][:-1] == [*items, message("Done")]
        llm.set_reasoning_effort(parse_reasoning_setting("high"))
        await agent.generate("Quick question")
        fixed = seen[-1]
        assert fixed["reasoning"]["effort"] == "high"
        assert "experimental" not in fixed["reasoning"]
        assert "clock" not in str(fixed["tools"])
        assert not any(
            item["type"] in {"reasoning_deadline", "clock_call"} for item in fixed["input"]
        )
        llm.set_reasoning_effort(parse_reasoning_setting("persistent"))
        await agent.generate("Start again")
        assert_persistent(seen[-1])
        assert DEADLINE not in seen[-1]["input"] and renewed not in seen[-1]["input"]
        assert calls == ["ping"]
    finally:
        await llm.close()


@pytest.mark.parametrize("transport", ["sse", "websocket"])
async def test_deadline_expiry_is_not_an_empty_completion_or_a_retry(
    endpoint, transport: str
) -> None:
    config, seen, script = endpoint
    agent, llm = await public_agent(config, transport, [])
    script.extend(["expired", [message("Unexpected_retry")]])
    try:
        reply = await agent.generate("Start")
        assert len(seen) == 1
        assert reply.stop_reason == LlmStopReason.TIMEOUT
        assert "deadline" in reply.all_text().lower()
    finally:
        await llm.close()


def result(number: int) -> PromptMessageExtended:
    return PromptMessageExtended(
        role="user",
        tool_results={
            f"call_{number}": CallToolResult(content=[TextContent(type="text", text="PONG")])
        },
    )


@pytest.mark.parametrize("transport", ["sse", "websocket"])
async def test_deadline_survives_compaction_and_resuming_an_open_call(
    endpoint, transport: str
) -> None:
    config, seen, script = endpoint
    _, llm = await public_agent(config, transport, [])
    compact = {"type": "compaction", "id": "cmp_1", "encrypted_content": "checkpoint"}
    script.extend([FIRST, [call(2)], [compact], [message("Resumed")], [message("Resumed_again")]])
    try:
        start = Prompt.user("Begin")
        first = await llm.generate([start])
        prefix = [start, first, result(1)]
        second = await llm.generate(prefix)
        # Neither the second step nor the opaque checkpoint returned a new cutoff.
        native = await llm.native_compaction(prefix)
        assert_persistent(seen[-1])
        assert seen[-1]["input"][-1]["type"] == "compaction_trigger"
        checkpoint = build_summary_message(
            native.description,
            strategy=native.strategy,
            provider_channels=native.checkpoint_channels,
            prompt_text=None,
            instructions=None,
            messages_compacted=3,
            tokens_before=None,
            context_window=None,
            model=MODEL,
        )
        followup = tool_loop_message(Prompt.user("Also check the output"))
        for retained in ([checkpoint, start, second], [checkpoint, second]):
            history = from_json(to_json([*retained, result(2), followup]))
            answer = await llm.generate(history)
            assert answer.last_text().startswith("Resumed")
            request = seen[-1]
            assert_persistent(request)
            items = request["input"]
            assert items.count(DEADLINE) == 1
            assert items.index(compact) < items.index(DEADLINE) < items.index(call(2))
            assert items[-2]["call_id"] == "call_2"
            assert items[-1]["role"] == "user"
    finally:
        await llm.close()


@pytest.mark.parametrize("transport", ["sse", "websocket"])
@pytest.mark.parametrize("expiry", ["reject", "expired"])
async def test_expired_tool_result_requires_a_fresh_prompt(
    endpoint, transport: str, expiry: str
) -> None:
    config, seen, script = endpoint
    calls = []
    agent, llm = await public_agent(config, transport, calls)
    script.extend([FIRST, expiry, [message("Recovered")]])
    try:
        reply = await agent.generate("Work")
        assert reply.stop_reason == LlmStopReason.TIMEOUT
        assert "deadline" in reply.all_text().lower()
        assert len(seen) == 2 and calls == ["ping"]
        assert_persistent(seen[-1])
        await agent.generate("Please continue")
        replay = seen[-1]["input"]
        updates = [item for item in replay if item["type"] == "configuration_update"]
        assert updates == [
            {
                "type": "configuration_update",
                "reasoning": {"experimental": {"persistent": {"deadline": "24h"}}},
            }
        ]
        assert replay[-3]["type"] == "function_call_output"
        assert replay[-2] == updates[0]
        assert replay[-1]["role"] == "user"
        assert reply.all_text() not in str(replay)
        assert calls == ["ping"]
    finally:
        await llm.close()


@pytest.mark.parametrize(
    "metadata",
    [
        {"reasoning": {"effort": "low"}},
        {"reasoning": {"experimental": {"persistent": {"deadline": "48h"}}}},
        {"extra_body": {"reasoning": {"effort": "disabled"}}},
        {"store": True},
        {"extra_body": {"store": True}},
        {"conversation": "another"},
        {"truncation": "disabled"},
        {"multi_agent": {"enabled": True}},
        {"background": True},
        {"tools": [{"type": "clock"}]},
        {"extra_body": {"tools": []}},
        {"model": "gpt-6.2-sol"},
    ],
)
async def test_conflicting_overrides_are_rejected_before_dispatch(endpoint, metadata) -> None:
    config, seen, _ = endpoint
    _, llm = await public_agent(config, "websocket", [])
    try:
        with pytest.raises(ModelConfigError, match="Persistent|Astra|extra_body"):
            await llm.generate([Prompt.user("Work")], RequestParams(metadata=metadata))
        assert not seen
    finally:
        await llm.close()


@pytest.mark.parametrize("transport", ["sse", "auto"])
async def test_sse_steers_at_tool_boundary_even_after_websocket_fallback(
    endpoint, transport: str
) -> None:
    config, seen, script = endpoint
    calls = []
    agent, llm = await public_agent(config, transport, calls)
    if transport == "auto":
        script.append("fallback")
    script.extend([FIRST, [message("Done")]])
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    observations = []

    async def send(text):
        return (await agent.generate(text)).last_text()

    controller = LiveSessionController(
        store=store,
        reducer=reducer,
        current_agent="test",
        prompt_provider=SimpleNamespace(agents={"test": agent}),
        send_func=send,
    )

    def submit_during_sse(chunk):
        if chunk.text == "Checking":
            observations.append(store.steering_choice)
            controller.enqueue_input(QueuedInputMessage("draft", "user", None, "Wait for ping"))
            reducer.toggle_steering()
            observations.append(store.steering_choice)
            controller.enqueue_input(QueuedInputMessage("next", "user", None, "New task"))

    llm.add_stream_listener(submit_during_sse)
    try:
        io = LiveCommandIO(live_mode="scrollback", store=store, reducer=reducer)
        assert await controller.execute_turn("Start", command_io=io) == 0
        assert controller.last_response == "Done"
        assert observations == ["steer", "queue"]
        assert calls == ["ping"]
        assert controller.pop_next_queued_text() == "New task"
        assert not store.queued_inputs
        assert "New task" not in json.dumps(seen)
        assert len(seen) == (3 if transport == "auto" else 2)
        if transport == "auto":
            assert seen[0]["type"] == "response.create"
        assert seen[-2].get("type") is None
        for request in seen:
            assert_persistent(request)
            assert request.get("type") != "response.steer"
        replay = seen[-1]["input"]
        assert replay[-2]["type"] == "function_call_output"
        assert replay[-1]["content"][0]["text"] == "Wait for ping"
        assert json.dumps(replay).count("Wait for ping") == 1
    finally:
        await llm.close()


@pytest.mark.parametrize("transport", ["sse", "websocket"])
async def test_switch_to_fixed_and_back_at_tool_boundaries(endpoint, transport: str) -> None:
    config, seen, script = endpoint
    _, llm = await public_agent(config, transport, [])
    script.extend([FIRST, [call(2)], [message("Done")]])
    try:
        history = [Prompt.user("Check")]
        history.extend([await llm.generate(history), result(1)])
        llm.set_reasoning_effort(parse_reasoning_setting("high"))
        history.extend([await llm.generate(history), result(2)])
        assert seen[-1]["reasoning"]["effort"] == "high"
        assert "experimental" not in seen[-1]["reasoning"]
        assert all(item["type"] != "clock" for item in seen[-1].get("tools", []))
        assert "reasoning_deadline" not in str(seen[-1]["input"])
        assert seen[-1]["input"][-1]["call_id"] == "call_1"
        llm.set_reasoning_effort(parse_reasoning_setting("persistent"))
        await llm.generate(history)
        assert_persistent(seen[-1])
        assert "previous_response_id" not in seen[-1]
        assert DEADLINE not in seen[-1]["input"]
        assert [
            item["call_id"] for item in seen[-1]["input"] if item["type"] == "function_call_output"
        ] == ["call_1", "call_2"]
    finally:
        await llm.close()
