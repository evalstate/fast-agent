"""Exercise the Responses WebSocket transport against loopback servers."""

from __future__ import annotations

import asyncio
import io
import json
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import create_autospec

import pytest
import pytest_asyncio
from aiohttp import WSMsgType, web
from mcp_types import TextContent
from textual import events
from textual.widgets import TextArea

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.config import OpenAISettings, Settings
from fast_agent.constants import MCP_EVENTS_BLOCK_META, MCP_TASKS_BLOCK_META
from fast_agent.context import Context
from fast_agent.core.queued_input import capture_steering, queued_input_source
from fast_agent.history.turns import user_turn_starts
from fast_agent.llm.pricing import normalized_service_tier
from fast_agent.llm.provider.copilot.broker import CopilotEndpoint
from fast_agent.llm.provider.copilot.responses import CopilotResponsesLLM
from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM
from fast_agent.llm.provider.openai.responses import RESPONSES_DIAGNOSTICS_CHANNEL, ResponsesLLM
from fast_agent.llm.provider.openai.responses_websocket import (
    PlannedWsRequest,
    ResponsesWebSocketError,
    ResponsesWebSocketKeepaliveOptions,
    WebSocketResponsesStream,
    close_websocket_connection,
    connect_websocket,
    send_response_request,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.background_wake import BackgroundWake, WakeSource
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.types import LlmStopReason
from fast_agent.ui.live.command_io import LiveCommandIO
from fast_agent.ui.live.controller import LiveSessionController
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import (
    AssistantProseItem,
    BoundWakePayload,
    QueuedInputMessage,
    SessionActivityStore,
    UserPromptItem,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.widgets import LiveComposer
from fast_agent.ui.live.workbench_app import WorkbenchApp

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from fast_agent.ui.live.model import TurnRecord


pytestmark = [pytest.mark.integration, pytest.mark.simulated_endpoints, pytest.mark.asyncio]


class _FakeResponsesClient:
    async def __aenter__(self) -> _FakeResponsesClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb


class _LocalWsCodexResponsesLLM(CodexResponsesLLM):
    def __init__(self, base_url: str, model: str = "gpt-5.3-codex", **kwargs: Any) -> None:
        super().__init__(
            provider=Provider.CODEX_RESPONSES, model=model, transport="websocket", **kwargs
        )
        self._local_base_url = base_url

    def _base_url(self) -> str | None:
        return self._local_base_url

    def _build_websocket_headers(self) -> dict[str, str]:
        return {}

    def _responses_client(self) -> Any:
        return _FakeResponsesClient()

    async def _normalize_input_files(
        self,
        client: Any,
        input_items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        del client
        return input_items


@dataclass
class _LocalWebSocketState:
    socket: web.WebSocketResponse | None = None
    handshake_count: int = 0
    received_request_types: list[str] = field(default_factory=list)
    received_payloads: list[dict[str, Any]] = field(default_factory=list)
    scripted_responses: list[dict[str, Any]] = field(default_factory=list)
    scripted_events: list[list[dict[str, Any]]] = field(default_factory=list)
    disconnect_after: str | None = None
    steer_received: asyncio.Event = field(default_factory=asyncio.Event)


@pytest_asyncio.fixture
async def local_responses_ws_server(
    unused_tcp_port: int,
) -> AsyncGenerator[tuple[str, _LocalWebSocketState], None]:
    state = _LocalWebSocketState()

    async def _handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(autoping=True)
        await ws.prepare(request)
        state.socket = ws
        state.handshake_count += 1

        async for message in ws:
            if message.type != WSMsgType.TEXT:
                continue
            payload = json.loads(str(message.data))
            state.received_payloads.append(payload)
            request_type = payload.get("type")
            if isinstance(request_type, str):
                state.received_request_types.append(request_type)
            if request_type == "response.steer":
                state.steer_received.set()

            response_index = len(state.received_request_types) - 1
            if response_index < len(state.scripted_events):
                for event in state.scripted_events[response_index]:
                    await ws.send_json(event)
                if request_type == state.disconnect_after:
                    await ws.close()
                continue
            if response_index < len(state.scripted_responses):
                response_payload = dict(state.scripted_responses[response_index])
                response_payload.setdefault("id", f"resp_{len(state.received_request_types)}")
            else:
                response_text = f"turn-{len(state.received_request_types)}"
                response_payload = {
                    "id": f"resp_{len(state.received_request_types)}",
                    "status": "completed",
                    "output_text": response_text,
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": response_text}],
                        }
                    ],
                    "usage": None,
                }

            output_text = response_payload.get("output_text")
            if isinstance(output_text, str) and output_text:
                await ws.send_json({"type": "response.output_text.delta", "delta": output_text})

            await ws.send_json(
                {
                    "type": "response.completed",
                    "response": response_payload,
                }
            )

        return ws

    app = web.Application()
    app.router.add_get("/v1/responses", _handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", unused_tcp_port)
    await site.start()

    base_url = f"http://127.0.0.1:{unused_tcp_port}/v1"
    try:
        yield base_url, state
    finally:
        await runner.cleanup()


def _input_message(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    }


async def test_sdk_websocket_handshake_timeout(unused_tcp_port: int) -> None:
    async def _handler(request: web.Request) -> web.WebSocketResponse:
        await asyncio.sleep(0.05)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        return ws

    app = web.Application()
    app.router.add_get("/v1/responses", _handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", unused_tcp_port)
    await site.start()

    try:
        with pytest.raises(TimeoutError):
            await connect_websocket(
                url=f"ws://127.0.0.1:{unused_tcp_port}/v1/responses",
                headers={"Authorization": "Bearer test"},
                timeout_seconds=0.01,
            )
    finally:
        await runner.cleanup()


async def test_sdk_websocket_handshake_preserves_http_status(unused_tcp_port: int) -> None:
    async def _handler(request: web.Request) -> web.Response:
        del request
        return web.json_response(
            status=403,
            data={"error": {"message": "Inference blocked by spending limit."}},
        )

    app = web.Application()
    app.router.add_get("/v1/responses", _handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", unused_tcp_port)
    await site.start()

    try:
        with pytest.raises(ResponsesWebSocketError) as exc_info:
            await connect_websocket(
                url=f"ws://127.0.0.1:{unused_tcp_port}/v1/responses",
                headers={"Authorization": "Bearer expired"},
                timeout_seconds=1.0,
            )
        assert exc_info.value.status == 403
        assert str(exc_info.value).endswith("Inference blocked by spending limit.")
    finally:
        await runner.cleanup()


async def test_sdk_websocket_accepts_previous_four_megabyte_message_limit(
    unused_tcp_port: int,
) -> None:
    # The JSON frame (including its envelope) should fit just below 4 MiB.
    response_text = "x" * (4 * 1024 * 1024 - 1024)

    async def _handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive()
        await ws.send_json(
            {
                "type": "response.output_text.delta",
                "delta": response_text,
            }
        )
        return ws

    app = web.Application()
    app.router.add_get("/v1/responses", _handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", unused_tcp_port)
    await site.start()

    connection = None
    try:
        connection = await connect_websocket(
            url=f"ws://127.0.0.1:{unused_tcp_port}/v1/responses",
            headers={"Authorization": "Bearer test"},
            timeout_seconds=1.0,
        )
        await send_response_request(
            connection.websocket,
            PlannedWsRequest(
                event_type="response.create",
                arguments={"model": "test", "input": [], "store": False},
            ),
        )
        event = await WebSocketResponsesStream(connection.websocket).__anext__()
        assert event.delta == response_text
    finally:
        if connection is not None:
            await close_websocket_connection(connection)
        await runner.cleanup()


async def test_sdk_websocket_can_disable_client_pings_for_non_pong_server(
    unused_tcp_port: int,
) -> None:
    ping_counts: list[int] = []

    async def _handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(autoping=False)
        await ws.prepare(request)
        connection_index = len(ping_counts)
        ping_counts.append(0)
        producer: asyncio.Task[None] | None = None

        async def _send_response() -> None:
            try:
                for sequence_number in range(25):
                    await ws.send_json(
                        {
                            "type": "response.output_text.delta",
                            "sequence_number": sequence_number,
                            "delta": "x",
                        }
                    )
                    await asyncio.sleep(0.01)
                await ws.send_json(
                    {
                        "type": "response.completed",
                        "sequence_number": 25,
                        "response": {
                            "id": f"resp_{connection_index}",
                            "status": "completed",
                            "output": [],
                            "usage": None,
                        },
                    }
                )
            except (ConnectionResetError, RuntimeError):
                pass

        try:
            async for message in ws:
                if message.type == WSMsgType.TEXT and producer is None:
                    producer = asyncio.create_task(_send_response())
                elif message.type == WSMsgType.PING:
                    ping_counts[connection_index] += 1
        finally:
            if producer is not None and not producer.done():
                producer.cancel()
                with suppress(asyncio.CancelledError):
                    await producer
        return ws

    async def _consume(
        keepalive_options: ResponsesWebSocketKeepaliveOptions,
    ) -> tuple[list[Any], ResponsesWebSocketError | None, Any | None]:
        connection = await connect_websocket(
            url=f"ws://127.0.0.1:{unused_tcp_port}/v1/responses",
            headers={"Authorization": "Bearer test"},
            timeout_seconds=1.0,
            keepalive_options=keepalive_options,
        )
        stream = WebSocketResponsesStream(connection.websocket)
        events: list[Any] = []
        error: ResponsesWebSocketError | None = None
        final_response: Any | None = None
        try:
            await send_response_request(
                connection.websocket,
                PlannedWsRequest(
                    event_type="response.create",
                    arguments={"model": "test", "input": [], "store": False},
                ),
            )
            try:
                async for event in stream:
                    events.append(event)
                final_response = await stream.get_final_response()
            except ResponsesWebSocketError as exc:
                error = exc
        finally:
            await close_websocket_connection(connection)
        return events, error, final_response

    app = web.Application()
    app.router.add_get("/v1/responses", _handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", unused_tcp_port)
    await site.start()

    try:
        active_events, active_error, _ = await _consume(
            {"ping_interval": 0.05, "ping_timeout": 0.05}
        )
        disabled_events, disabled_error, disabled_response = await _consume({"ping_interval": None})
    finally:
        await runner.cleanup()

    assert active_events
    assert active_error is not None
    assert active_error.stream_started
    assert "received_close_code" not in str(active_error)
    assert "sent_close_code=1011" in str(active_error)
    assert "sent_close_reason=keepalive ping timeout" in str(active_error)
    assert ping_counts[0] >= 1

    assert disabled_error is None
    assert len(disabled_events) == 26
    assert getattr(disabled_response, "status", None) == "completed"
    assert ping_counts[1] == 0


async def test_local_websocket_reuses_connection_and_continues_with_previous_response_id(
    local_responses_ws_server: tuple[str, _LocalWebSocketState],
) -> None:
    base_url, state = local_responses_ws_server
    llm = _LocalWsCodexResponsesLLM(base_url)
    params = RequestParams(model="gpt-5.3-codex")

    try:
        first_response, _, _ = await llm._responses_completion_ws(
            input_items=[_input_message("first")],
            request_params=params,
            tools=None,
            model_name="gpt-5.3-codex",
        )
        second_response, _, _ = await llm._responses_completion_ws(
            input_items=[_input_message("first"), _input_message("second")],
            request_params=params,
            tools=None,
            model_name="gpt-5.3-codex",
        )
    finally:
        await llm._ws_connections.close()

    assert getattr(first_response, "output_text", None) == "turn-1"
    assert getattr(second_response, "output_text", None) == "turn-2"
    assert state.handshake_count == 1
    assert state.received_request_types == ["response.create", "response.create"]
    assert state.received_payloads[0]["input"] == [_input_message("first")]
    assert "previous_response_id" not in state.received_payloads[0]
    assert state.received_payloads[1]["previous_response_id"] == "resp_1"
    assert state.received_payloads[1]["input"] == [_input_message("second")]


async def test_local_websocket_continuation_dedupes_duplicate_tool_calls(
    local_responses_ws_server: tuple[str, _LocalWebSocketState],
) -> None:
    base_url, state = local_responses_ws_server
    state.scripted_responses = [
        {
            "status": "completed",
            "output_text": "",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": "{}",
                }
            ],
            "usage": None,
        },
        {
            "status": "completed",
            "output_text": "",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": "{}",
                },
                {
                    "type": "function_call",
                    "id": "fc_2",
                    "call_id": "call_2",
                    "name": "lookup",
                    "arguments": "{}",
                },
            ],
            "usage": None,
        },
    ]

    llm = _LocalWsCodexResponsesLLM(base_url)
    params = RequestParams(model="gpt-5.3-codex")

    try:
        first = await llm._responses_completion(
            input_items=[_input_message("first")],
            request_params=params,
            tools=None,
        )
        second = await llm._responses_completion(
            input_items=[_input_message("first"), _input_message("second")],
            request_params=params,
            tools=None,
        )
    finally:
        await llm._ws_connections.close()

    assert first.stop_reason is LlmStopReason.TOOL_USE
    assert first.tool_calls is not None
    assert list(first.tool_calls.keys()) == ["call_1"]

    assert second.stop_reason is LlmStopReason.TOOL_USE
    assert second.tool_calls is not None
    assert list(second.tool_calls.keys()) == ["call_2"]

    diagnostics_channel = (second.channels or {}).get(RESPONSES_DIAGNOSTICS_CHANNEL)
    assert diagnostics_channel is not None
    diagnostics_block = diagnostics_channel[0]
    assert isinstance(diagnostics_block, TextContent)
    diagnostics = json.loads(diagnostics_block.text)
    assert diagnostics["kind"] == "duplicate_tool_calls_filtered"
    assert diagnostics["transport"] == "websocket"
    assert diagnostics["websocket_request_type"] == "response.create"
    assert diagnostics["raw_function_call_count"] == 2
    assert diagnostics["new_function_call_count"] == 1
    assert diagnostics["duplicate_count"] == 1

    assert state.handshake_count == 1
    assert state.received_request_types == ["response.create", "response.create"]
    assert state.received_payloads[0]["input"] == [_input_message("first")]
    assert "previous_response_id" not in state.received_payloads[0]
    assert state.received_payloads[1]["previous_response_id"] == "resp_1"
    assert state.received_payloads[1]["input"] == [_input_message("second")]


def _live_messages(turn: TurnRecord) -> list[str]:
    return [
        item.text if isinstance(item, UserPromptItem) else item.markdown_text
        for item in turn.items
        if isinstance(item, (UserPromptItem, AssistantProseItem))
    ]


def _delta(text: str) -> dict[str, str]:
    return {"type": "response.output_text.delta", "delta": text}


_DEADLINE = {
    "type": "reasoning_deadline",
    "id": "rd_1",
    "deadline": "2026-12-29T11:30:00Z",
    "reason": "activated",
}


def _created(response_id: str) -> dict[str, Any]:
    return {"type": "response.created", "response": {"id": response_id, "status": "in_progress"}}


def _acknowledged(response_id: str) -> dict[str, Any]:
    return {
        "type": "response.steer.accepted",
        "steer": {"previous_response_id": response_id, "id": "s1"},
    }


def _completed(response_id: str, text: str) -> dict[str, Any]:
    return {
        "type": "response.completed",
        "response": {
            "id": response_id,
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
        },
    }


def _steer_llm(
    url: str, route: str, model: str, effort: str, *, settings: Settings | None = None
) -> ResponsesLLM:
    config = settings or Settings()
    if route == "codexresponses":
        return _LocalWsCodexResponsesLLM(
            url, model, reasoning_effort=effort, context=Context(config=config)
        )
    config.responses = OpenAISettings(api_key="test-key", base_url=url)
    return ResponsesLLM(
        model=model, transport="websocket", reasoning_effort=effort, context=Context(config=config)
    )


@pytest.mark.parametrize(
    "route,model,effort",
    [
        ("codexresponses", "gpt-6.3-astra", "persistent"),
        ("codexresponses", "gpt-6.3-astra", "high"),
        ("codexresponses", "gpt-6.2-sol", "high"),
        ("responses", "gpt-6.3-astra", "persistent"),
        ("responses", "gpt-6.3-astra", "low"),
        ("responses", "gpt-6.2-sol", "high"),
        ("responses", "gpt-6-astra", "medium"),
        ("responses", "gpt-6.1-terra", "none"),
    ],
)
@pytest.mark.parametrize("interrupted", [True, False])
@pytest.mark.parametrize("stream_successor", [True, False])
async def test_live_steering_and_history(
    local_responses_ws_server: tuple[str, _LocalWebSocketState],
    route: str,
    model: str,
    effort: str,
    interrupted: bool,
    stream_successor: bool,
) -> None:
    base_url, state = local_responses_ws_server
    first = _completed("original", "Starting")
    hosted = route == "responses" and effort == "persistent"
    if hosted:
        first["response"]["output"].insert(0, _DEADLINE)
    if interrupted:
        first["type"] = "response.incomplete"
        first["response"].update(status="incomplete", incomplete_details={"reason": "steered"})
    state.scripted_events = [
        [_created("original"), _delta("Starting")],
        [
            _acknowledged("original"),
            first,
            _created("updated"),
            *([_delta("Revised")] if stream_successor else []),
            _completed("updated", "Revised"),
        ],
    ]
    llm = _steer_llm(base_url, route, model, effort)
    agent = ToolAgent(AgentConfig(name="coder"))
    await agent.attach_llm(lambda agent, **kwargs: llm)
    reducer = ActivityReducer(SessionActivityStore())
    turn = reducer.begin_turn("Start", agent_name="coder")
    prompts_at_output: list[str] = []

    def observe(chunk: Any) -> None:
        if chunk.text == "Revised":
            prompts_at_output.extend(
                item.text for item in turn.items if isinstance(item, UserPromptItem)
            )

    agent.display = LiveDisplay(reducer.store, reducer)
    llm.add_stream_listener(observe)
    reducer.enqueue_input(QueuedInputMessage("m", "user", None, "Change direction"))
    try:
        async with asyncio.timeout(8):
            with queued_input_source(
                agent, reducer.take_mid_turn_messages, reserve_steer=reducer.reserve_steer
            ):
                reply = await agent.generate(
                    Prompt.user("Start"), RequestParams(service_tier="fast")
                )
            assert reply.all_text() == "Revised"
            if stream_successor:
                assert prompts_at_output == ["Start", "Change direction"]
            assert state.received_request_types == ["response.create", "response.steer"]
            assert state.received_payloads[1] == {
                "type": "response.steer",
                "previous_response_id": "original",
                "input": "Change direction",
            }
            assert not reducer.store.queued_inputs
            expected = [
                "Start",
                "Starting",
                "Change direction",
                "Revised",
            ]
            assert [msg.first_text() for msg in agent.message_history][-4:] == expected
            assert [msg.first_text() for msg in agent.last_turn_messages] == expected
            assert user_turn_starts(agent.message_history) == [0]
            assert _live_messages(turn) == expected
            assert state.received_payloads[0]["service_tier"] == "priority"
            assert [normalized_service_tier(t) for t in llm.usage_accumulator.turns] == [
                "fast",
                "fast",
            ]
            await agent.generate(Prompt.user("Next"))
            assert state.handshake_count == 2
            replay = state.received_payloads[-1]["input"]
            assert json.dumps(replay).count("Change direction") == 1
            assert json.dumps(replay).count("<persistent_mode>") == int(
                route == "codexresponses" and effort == "persistent"
            )
            assert json.dumps(replay).count("reasoning_deadline") == int(hosted)
            request = state.received_payloads[0]
            if hosted:
                assert "effort" not in request["reasoning"]
                assert {"type": "clock"} in request["tools"]
            else:
                expected_effort = "disabled" if effort == "persistent" else effort
                assert request["reasoning"]["effort"] == expected_effort
                assert {"type": "clock"} not in request.get("tools", [])
    finally:
        await llm.close()


@pytest.mark.parametrize("route", ["codexresponses", "responses"])
@pytest.mark.parametrize("effort", ["persistent", "high"])
@pytest.mark.parametrize(
    "outcome", ["tool", "failed", "late_failure", "disconnect", "incomplete", "cancel"]
)
async def test_unapplied_steer_returns_to_queue(
    local_responses_ws_server: tuple[str, _LocalWebSocketState],
    outcome: str,
    route: str,
    effort: str,
) -> None:
    base_url, state = local_responses_ws_server
    final = _completed("original", "Original answer")
    events = [_acknowledged("original")]
    failed = {"type": "response.steer.failed", "error": {"message": "too late"}}
    if outcome == "tool":
        final["response"]["output"] = [
            {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"}
        ]
        events.append(final)
    elif outcome == "failed":
        events = [failed, final]
    elif outcome == "disconnect":
        events.append(final)
        state.disconnect_after = "response.steer"
    elif outcome in {"late_failure", "incomplete"}:
        if outcome == "incomplete":
            final["type"] = "response.incomplete"
            final["response"].update(status="incomplete", incomplete_details={"reason": "steered"})
        events.extend([final, failed])
    state.scripted_events = [[_created("original")], events]
    llm = _steer_llm(base_url, route, "gpt-6.3-astra", effort)
    if outcome == "incomplete":
        llm.retry_count = 0
    reducer = ActivityReducer(SessionActivityStore())
    agent = object()
    for text in ("Change direction", "Then verify"):
        reducer.enqueue_input(QueuedInputMessage(text, "user", None, text))
    try:
        async with asyncio.timeout(8):
            with (
                queued_input_source(
                    agent, reducer.take_mid_turn_messages, reserve_steer=reducer.reserve_steer
                ),
                capture_steering(agent, llm) as steered,
            ):
                call = asyncio.create_task(llm.generate([Prompt.user("Begin")]))
                await state.steer_received.wait()
                if outcome == "cancel":
                    call.cancel()
                    assert (await call).stop_reason == LlmStopReason.CANCELLED
                else:
                    response = await call
                    if outcome == "tool":
                        assert response.tool_calls and "call_1" in response.tool_calls
                    elif outcome == "incomplete":
                        assert response.stop_reason == LlmStopReason.ERROR
                    else:
                        assert response.all_text() == "Original answer"
                assert not steered
                assert len(llm.usage_accumulator.turns) == int(outcome != "cancel")
                assert reducer.take_mid_turn_messages() == ["Change direction", "Then verify"]
                assert not reducer.store.queued_inputs
            await llm.generate([Prompt.user("Next")])
            assert state.handshake_count == 2
            assert state.received_request_types == [
                "response.create",
                "response.steer",
                "response.create",
            ]
    finally:
        await llm.close()


@pytest.mark.parametrize("route", ["codexresponses", "responses"])
@pytest.mark.parametrize("effort", ["persistent", "high"])
async def test_chained_steers_survive_transport_retry(
    route: str,
    effort: str,
    local_responses_ws_server: tuple[str, _LocalWebSocketState],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url, state = local_responses_ws_server
    state.scripted_events = [
        [_created("one"), _delta("A")],
        [_acknowledged("one"), _completed("one", "A"), _created("two")],
        [
            _acknowledged("two"),
            _completed("two", "B"),
            _created("three"),
            _delta("discard on retry"),
            {"type": "error", "error": {"message": "Temporary failure", "code": "server_error"}},
        ],
        [_created("retry"), _completed("retry", "C")],
    ]
    llm = _steer_llm(base_url, route, "gpt-6.3-astra", effort)
    if route == "responses" and effort == "persistent":
        state.scripted_events[1][1]["response"]["output"].insert(0, _DEADLINE)
    llm.retry_count = 1
    monkeypatch.setattr(llm, "_retry_wait_seconds", lambda attempt: 0)
    agent = LlmAgent(AgentConfig(name="coder"))
    await agent.attach_llm(lambda agent, **kwargs: llm)
    reducer = ActivityReducer(SessionActivityStore())
    turn = reducer.begin_turn("Start", agent_name="coder")
    agent.display = LiveDisplay(reducer.store, reducer)
    for text in ("Go left", "Then right"):
        reducer.enqueue_input(QueuedInputMessage(text, "user", None, text))
    try:
        async with asyncio.timeout(8):
            with queued_input_source(
                agent, reducer.take_mid_turn_messages, reserve_steer=reducer.reserve_steer
            ):
                reply = await agent.generate(Prompt.user("Start"))
        assert reply.all_text() == "C"
        expected = ["Start", "A", "Go left", "B", "Then right", "C"]
        assert [msg.first_text() for msg in agent.message_history][-6:] == expected
        assert _live_messages(turn) == expected
        assert state.handshake_count == 2
        original, first, second, retry = state.received_payloads
        assert first["previous_response_id"] == "one"
        assert second["previous_response_id"] == "two"
        assert retry["type"] == "response.create" and "previous_response_id" not in retry
        replay = retry["input"]
        assert replay[: len(original["input"])] == original["input"]
        assert json.dumps(replay).count("Go left") == 1
        assert json.dumps(replay).count("Then right") == 1
        assert len(llm.usage_accumulator.turns) == 3
        if route == "responses" and effort == "persistent":
            assert json.dumps(replay).count("reasoning_deadline") == 1
            assert "configuration_update" not in str(replay)
            assert (
                retry["reasoning"] == original["reasoning"] and retry["tools"] == original["tools"]
            )
        assert not reducer.store.queued_inputs
    finally:
        await llm.close()


@pytest.mark.parametrize("retry_succeeds", [True, False])
@pytest.mark.parametrize("route", ["codexresponses", "responses"])
async def test_applied_steer_survives_native_compaction(
    route: str, local_responses_ws_server: tuple[str, _LocalWebSocketState], retry_succeeds: bool
) -> None:
    """An overflow is a fresh generation after compaction, not a transport retry."""
    url, state = local_responses_ws_server
    overflow = {
        "type": "error",
        "status": 400,
        "error": {"code": "context_length_exceeded", "message": "context length exceeded"},
    }
    compacted = _completed("summary", "")
    compacted["response"]["output"] = [
        {"type": "compaction", "id": "cmp_1", "encrypted_content": "checkpoint"}
    ]
    state.scripted_events = [
        [_created("old")],
        [
            _acknowledged("old"),
            _completed("old", "Working"),
            _created("new"),
            _delta("Discard before compaction"),
            overflow,
        ],
        [_created("summary"), compacted],
        [
            _created("retry"),
            _delta("Retrying"),
            _completed("retry", "Done") if retry_succeeds else overflow,
        ],
    ]
    settings = Settings(session_history=False)
    settings._fast_agent_no_home = True
    ctx = Context(config=settings)
    if route == "responses":
        state.scripted_events[1][1]["response"]["output"].insert(0, _DEADLINE)
    llm = _steer_llm(url, route, "gpt-6.3-astra", "persistent", settings=settings)
    llm.retry_count = 0
    agent = ToolAgent(AgentConfig(name="coder"), context=ctx)
    await agent.attach_llm(lambda agent, **kwargs: llm)
    agent.load_message_history(
        [
            message
            for n in range(6)
            for message in (Prompt.user(f"earlier {n}"), Prompt.assistant(f"reply {n}"))
        ]
    )
    reducer = ActivityReducer(SessionActivityStore())
    agent.display = LiveDisplay(reducer.store, reducer)
    turn = reducer.begin_turn("Perform change", agent_name="coder")
    reducer.enqueue_input(QueuedInputMessage("m", "user", None, "Do not deploy"))
    expected = ["Perform change", "Working", "Do not deploy"]
    try:
        async with asyncio.timeout(8):
            with queued_input_source(
                agent, reducer.take_mid_turn_messages, reserve_steer=reducer.reserve_steer
            ):
                if retry_succeeds:
                    assert (await agent.generate("Perform change")).first_text() == "Done"
                    expected.append("Done")
                else:
                    with pytest.raises(ResponsesWebSocketError):
                        await agent.generate("Perform change")

            assert _live_messages(turn) == expected
            assert not reducer.store.queued_inputs
            assert [msg.first_text() for msg in agent.last_turn_messages] == expected
            history = [msg.first_text() for msg in agent.message_history]
            assert history[-len(expected) :] == expected
            assert history.count("Do not deploy") == 1
            _, _, summary, retry = state.received_payloads
            assert "Do not deploy" not in json.dumps(summary)
            replay = json.dumps(retry["input"])
            assert "checkpoint" in replay
            if route == "responses":
                assert replay.count("reasoning_deadline") == 1
                assert "configuration_update" not in replay
            assert replay.count("Working") == replay.count("Do not deploy") == 1
            if not retry_succeeds:
                await agent.generate("Next")
                assert json.dumps(state.received_payloads[-1]["input"]).count("Do not deploy") == 1
    finally:
        await llm.close()


async def _until(predicate) -> None:
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.01)


@asynccontextmanager
async def _live_layout(controller: LiveSessionController, layout: str):
    """Real Enter and Herdr paste events, using Textual or the scrollback input loop."""
    shortcuts = {"\x1b": ("escape",), "\x1bs": ("alt+s",), "\x18a": ("ctrl+x", "a")}
    if layout == "fullscreen":
        app = WorkbenchApp(controller=controller)
        async with app.run_test(size=(100, 32)) as pilot:
            composer = app.query_one(LiveComposer)
            area = app.query_one("#composer-input", TextArea)

            async def submit(text: str, *, paste: bool = False, draft: bool = False) -> None:
                if text in shortcuts:
                    await pilot.press(*shortcuts[text])
                    return
                if paste:
                    area.post_message(events.Paste(text))
                    await pilot.pause()
                elif text:
                    composer.set_text(text)
                if not draft:
                    await pilot.press("enter")

            yield submit, app.dispatch_wake_payload, lambda: area.placeholder
        return

    keys: asyncio.Queue[bytes | None] = asyncio.Queue()
    command_io = LiveCommandIO(live_mode="scrollback", store=controller.store)

    async def run_turn(payload: Any) -> int:
        return await controller.execute_turn(payload, command_io=command_io)

    async def immediate(command: str) -> None:
        await controller.dispatch_mid_turn_slash(command, command_io=command_io)

    session = StreamSession(
        controller.store,
        reducer=controller.reducer,
        submit_turn=run_turn,
        input_queue=keys,
        output_stream=io.StringIO(),
        cols=100,
        rows=32,
        immediate_slash_handler=immediate,
    )
    controller.attach_view(session)

    async def send_keys(text: str, *, paste: bool = False, draft: bool = False) -> None:
        raw = f"\x1b[200~{text}\x1b[201~" if paste else text
        keys.put_nowait((raw if draft or raw in shortcuts else raw + "\r").encode())

    runner = asyncio.create_task(session.run())
    try:
        yield (
            send_keys,
            session.dispatch_wake_payload,
            lambda: session._build_composer_lines()[0][0],
        )
    finally:
        session.cancel_active_turn()
        keys.put_nowait(None)
        await asyncio.wait_for(runner, 3)


@asynccontextmanager
async def _live_response(
    local_server, layout: str, route: str, effort: str, *, release_tool: asyncio.Event | None = None
):
    url, state = local_server
    # Hold the server before response.created, and again after response.steer.accepted.
    state.scripted_events = [[], [_acknowledged("initial")]]
    llm = _steer_llm(url, route, "gpt-6.3-astra", effort)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    deliveries = []
    tools = []

    async def ping() -> str:
        tools.append("ping")
        if release_tool is not None:
            await release_tool.wait()
        return "pong"

    agent = ToolAgent(AgentConfig(name="coder"), [ping])
    await agent.attach_llm(lambda agent, **kwargs: llm)
    agent.display = LiveDisplay(store, reducer)

    async def send(payload: Any, target: str) -> None:
        deliveries.append((payload, target))
        if target == "coder":
            await agent.generate(payload)

    controller = LiveSessionController(
        store=store,
        reducer=reducer,
        send_func=send,
        current_agent="coder",
        prompt_provider=SimpleNamespace(agents={"coder": agent, "other": object()}),
    )
    try:
        async with _live_layout(controller, layout) as (submit, wake, hint):
            await submit("Start")
            await _until(lambda: state.received_request_types == ["response.create"])
            await _until(lambda: "type to steer" in hint())
            assert "Alt+S to queue" in hint()
            assert state.socket
            await state.socket.send_json(_created("initial"))
            yield submit, wake, hint, agent, reducer, deliveries, tools
    finally:
        await llm.close()


@pytest.mark.parametrize("layout", ["scrollback", "fullscreen"])
@pytest.mark.parametrize("route", ["responses", "codexresponses"])
@pytest.mark.parametrize("effort", ["persistent", "high"])
async def test_live_enter_hint_tracks_the_turn_not_the_response(
    local_responses_ws_server, layout: str, route: str, effort: str
) -> None:
    _, state = local_responses_ws_server
    async with _live_response(local_responses_ws_server, layout, route, effort) as live:
        submit, _, hint, agent, reducer, deliveries, _ = live
        store = reducer.store
        for blocked in ("/model", "Inspect ^attachment.png"):
            reducer.enqueue_input(QueuedInputMessage("blocked", "user", None, blocked))
            await _until(lambda: "type to queue…" in hint())
            assert "Alt+S" not in hint()
            reducer.remove_queued_input(0)
            await _until(lambda: "type to steer…" in hint())

        await submit("Change direction")
        await _until(state.steer_received.is_set)
        assert "type to steer…" in hint() and "Alt+S to queue" in hint()
        assert [m.text for m in store.queued_inputs] == ["Change direction"]
        assert not agent.message_history
        assert state.socket
        await state.socket.send_json(_completed("initial", "Working"))
        await state.socket.send_json(_created("next"))
        await _until(lambda: not store.queued_inputs)
        assert "type to steer…" in hint()
        await state.socket.send_json(_completed("next", "Updated"))
        await _until(lambda: store.active_turn is None and "type to" not in hint())
        assert deliveries == [("Start", "coder")]
        assert state.received_request_types == ["response.create", "response.steer"]
        assert [m.first_text() for m in agent.message_history] == [
            "Start",
            "Working",
            "Change direction",
            "Updated",
        ]
        assert user_turn_starts(agent.message_history) == [0]
        assert not store.can_steer


@pytest.mark.parametrize("layout", ["scrollback", "fullscreen"])
@pytest.mark.parametrize("route", ["responses", "codexresponses"])
@pytest.mark.parametrize(("effort", "reenable"), [("persistent", "\x1bs"), ("high", "\x18a")])
async def test_live_toggle_steering_on_a_websocket(
    local_responses_ws_server, layout, route, effort, reenable
):
    _, state = local_responses_ws_server
    async with _live_response(local_responses_ws_server, layout, route, effort) as live:
        submit, _, hint, agent, reducer, deliveries, _ = live
        assert "Alt+S to queue" in hint()
        await submit("\x1bs")
        await _until(lambda: "type to queue…" in hint() and "Alt+S to steer" in hint())
        state.scripted_events[1] = [_created("second")]
        state.scripted_events.append([_acknowledged("second")])
        await submit("Later")
        await _until(lambda: len(reducer.store.queued_inputs) == 1 and "Alt+S" not in hint())
        # A blocked queue can't be toggled into steering already-submitted text.
        await submit("\x1bs")
        assert state.socket
        await state.socket.send_json(_completed("initial", "First"))
        await _until(lambda: len(state.received_request_types) == 2 and "Alt+S to steer" in hint())
        assert deliveries == [("Start", "coder"), ("Later", "coder")]
        assert state.received_request_types == ["response.create", "response.create"]
        await submit(reenable)
        await _until(lambda: "type to steer…" in hint() and "Alt+S to queue" in hint())
        await submit("Now")
        await _until(state.steer_received.is_set)
        await state.socket.send_json(_completed("second", "Working"))
        await state.socket.send_json(_created("third"))
        await state.socket.send_json(_completed("third", "Done"))
        await _until(lambda: reducer.store.active_turn is None and "type to" not in hint())
        assert "Alt+S" not in hint()
        assert state.received_request_types == [
            "response.create",
            "response.create",
            "response.steer",
        ]
        assert [m.first_text() for m in agent.message_history] == [
            "Start",
            "First",
            "Later",
            "Working",
            "Now",
            "Done",
        ]
        assert user_turn_starts(agent.message_history) == [0, 2]


@pytest.mark.parametrize("layout", ["scrollback", "fullscreen"])
@pytest.mark.parametrize("route", ["responses", "codexresponses"])
@pytest.mark.parametrize("source", ["hc_peer", "hc_notice", "event", "task"])
async def test_live_background_input_never_steers(
    local_responses_ws_server, layout: str, route: str, source: str
) -> None:
    _, state = local_responses_ws_server
    async with _live_response(local_responses_ws_server, layout, route, "persistent") as live:
        submit, wake, hint, agent, reducer, deliveries, tools = live
        store = reducer.store
        state.scripted_events[1] = [_created("followup"), _completed("followup", "Done")]
        original = _completed("initial", "Finished")
        if source.startswith("hc_"):
            report = (
                '<hc from="worker">ready</hc>' if source == "hc_peer" else "<hc>worker stopped</hc>"
            )
            await submit(report, paste=True)
            original["response"]["output"] = [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "ping",
                    "arguments": "{}",
                }
            ]
        else:
            meta = MCP_TASKS_BLOCK_META if source == "task" else MCP_EVENTS_BLOCK_META
            payload = PromptMessageExtended(
                role="user",
                content=[
                    TextContent(
                        type="text",
                        text="ordinary looking text",
                        meta={
                            meta: {
                                "items": [
                                    {
                                        "server": "demo",
                                        "tool": "ping",
                                        "name": "update",
                                        "taskId": "t1",
                                    }
                                ]
                            }
                        },
                    )
                ],
            )
            wake(BoundWakePayload(payload, target_agent="other"))
        await _until(lambda: len(store.queued_inputs) == 1)
        if source.startswith("hc_"):
            # Reports can be drained with human input after the tool result.
            assert "type to steer…" in hint()
        else:
            await _until(lambda: "type to queue…" in hint())
        if source == "hc_peer":
            await submit("Behind the report")
            await _until(lambda: len(store.queued_inputs) == 2)
            assert "type to steer…" in hint()
        assert state.socket
        await state.socket.send_json(original)
        await _until(lambda: not store.queued_inputs and store.active_turn is None)
        assert "response.steer" not in state.received_request_types
        if source.startswith("hc_"):
            assert deliveries == [("Start", "coder")]
            assert tools == ["ping"]
            items = state.received_payloads[1]["input"]
            assert items[0]["type"] == "function_call_output"
            expected = [report] + (["Behind the report"] if source == "hc_peer" else [])
            assert [
                item["content"][0]["text"] for item in items[1:] if item.get("role") == "user"
            ] == expected
            assert user_turn_starts(agent.message_history) == [0]
        else:
            assert deliveries == [("Start", "coder"), (payload, "other")]
            assert deliveries[1][0] is payload


@pytest.mark.parametrize("route", ["responses", "codexresponses"])
@pytest.mark.parametrize("effort", ["persistent", "high"])
async def test_local_tool_beats_an_accepted_steer(local_responses_ws_server, route, effort):
    _, state = local_responses_ws_server
    async with _live_response(local_responses_ws_server, "scrollback", route, effort) as live:
        submit, _, hint, agent, reducer, deliveries, tools = live
        await submit("Update")
        await _until(state.steer_received.is_set)
        assert "type to steer…" in hint()
        tool = _completed("initial", "")
        tool["response"]["output"] = [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "ping",
                "arguments": "{}",
            }
        ]
        state.scripted_events.append([_created("after_tool"), _completed("after_tool", "Answer")])
        assert state.socket
        await state.socket.send_json(tool)
        await _until(lambda: reducer.store.active_turn is None)
        assert tools == ["ping"]
        assert deliveries == [("Start", "coder")]
        assert state.received_request_types == [
            "response.create",
            "response.steer",
            "response.create",
        ]
        assert state.handshake_count == 2
        replay = state.received_payloads[-1]["input"]
        assert "previous_response_id" not in state.received_payloads[-1]
        assert [item["content"][0]["text"] for item in replay if item.get("role") == "user"] == [
            "Start",
            "Update",
        ]
        result = next(i for i, item in enumerate(replay) if item["type"] == "function_call_output")
        assert replay[result + 1]["content"][0]["text"] == "Update"
        assert user_turn_starts(agent.message_history) == [0]
        assert len(agent.llm.usage_accumulator.turns) == 2


@pytest.mark.parametrize(
    "route,model",
    [
        ("responses", "gpt-5.6"),
        ("codexresponses", "gpt-6.2-astra"),
        ("copilot", "gpt-6.3-astra"),
    ],
)
async def test_ineligible_socket_does_not_reserve_or_steer(
    local_responses_ws_server, route, model, monkeypatch
):
    url, state = local_responses_ws_server
    if route == "copilot":
        llm = CopilotResponsesLLM(model=model, transport="websocket", reasoning_effort="high")

        async def local_endpoint(*args):
            return CopilotEndpoint(
                model, "responses", "websocket", url, {"Authorization": "Bearer test"}
            )

        # Copilot's production connector always passes TLS settings. This listener is ws://.
        async def local_connection(url, headers, timeout_seconds):
            return await connect_websocket(
                url=url, headers=headers, timeout_seconds=timeout_seconds
            )

        monkeypatch.setattr(llm, "_resolve_copilot_endpoint", local_endpoint)
        monkeypatch.setattr(llm, "_create_websocket_connection", local_connection)
    else:
        llm = _steer_llm(url, route, model, "high")

    agent = LlmAgent(AgentConfig(name="coder"))
    await agent.attach_llm(lambda agent, **kwargs: llm)
    state.scripted_events = [[_created("active"), _delta("Receiving")]]
    response_started = asyncio.Event()
    llm.add_stream_listener(lambda chunk: response_started.set() if chunk.text else None)
    reducer = ActivityReducer(SessionActivityStore())
    try:
        async with asyncio.timeout(6):
            with queued_input_source(
                agent, reducer.take_mid_turn_messages, reserve_steer=reducer.reserve_steer
            ):
                response = asyncio.create_task(agent.generate("Start"))
                await response_started.wait()
                assert not reducer.store.can_steer
                reducer.enqueue_input(QueuedInputMessage("draft", "user", None, "Later"))
                assert state.socket
                await state.socket.send_json(_completed("active", "Done"))
                assert (await response).last_text() == "Done"
                assert reducer.pop_next_queued_text() == "Later"
                assert state.received_request_types == ["response.create"]
    finally:
        await llm.close()


async def test_persistent_state_is_scoped_to_the_billing_route(local_responses_ws_server):
    url, state = local_responses_ws_server
    public = _steer_llm(url, "responses", "gpt-6.3-astra", "persistent")
    codex = _steer_llm(url, "codexresponses", "gpt-6.3-astra", "persistent")
    history = []
    for route in ("public", "codex", "public_again"):
        response = _completed(route, f"Done on {route}")
        output = response["response"]["output"]
        output.insert(
            0,
            {
                "type": "reasoning",
                "id": f"rs_{route}",
                "summary": [],
                "encrypted_content": f"private_{route}",
            },
        )
        if route == "public":
            output.insert(0, _DEADLINE)
        state.scripted_events.append([_created(route), response])
    try:
        for llm in (public, codex, public):
            history.append(Prompt.user("Continue"))
            history.append(await llm.generate(history))
        first, subscription, last = state.received_payloads
        assert first["prompt_cache_key"] != subscription["prompt_cache_key"]
        assert "experimental" in first["reasoning"] and first["reasoning"] == last["reasoning"]
        assert subscription["reasoning"]["effort"] == "disabled"
        assert "<persistent_mode>" in str(subscription["input"])
        assert "Done on public" in str(subscription["input"])
        assert "reasoning_deadline" not in str(subscription)
        assert "private_public" not in str(subscription)
        assert "Done on codex" in str(last["input"])
        for value in ("<persistent_mode>", "disabled", "reasoning_deadline", "private_codex"):
            assert value not in str(last)
    finally:
        await public.close()
        await codex.close()


@pytest.mark.parametrize("layout", ["scrollback", "fullscreen"])
@pytest.mark.parametrize("stop", ["\x1b", "/stop"])
async def test_ascii_hints_and_stop_on_a_live_response(
    local_responses_ws_server, layout, stop, monkeypatch
):
    monkeypatch.setenv("TERM", "vt100")
    _, state = local_responses_ws_server
    async with _live_response(local_responses_ws_server, layout, "responses", "persistent") as live:
        submit, _, hint, _, reducer, deliveries, _ = live
        assert "type to steer...  Alt+S to queue" in hint()
        reducer.set_active_agent("other")
        await _until(lambda: "type to queue..." in hint())
        assert "Alt+S" not in hint()
        reducer.set_active_agent("coder")
        await _until(lambda: "type to steer..." in hint())
        await submit(stop)
        await _until(lambda: reducer.store.active_turn is None and "type to" not in hint())
        assert reducer.store.steering_choice is None
        assert not reducer.store.queued_inputs
        assert state.received_request_types == ["response.create"]
        assert deliveries == [("Start", "coder")]


@pytest.mark.parametrize("layout", ["scrollback", "fullscreen"])
@pytest.mark.parametrize("route", ["responses", "codexresponses"])
async def test_steer_during_a_tool_is_same_turn_but_queue_waits_for_end_turn(
    local_responses_ws_server, layout, route, monkeypatch
):
    _, state = local_responses_ws_server
    release = asyncio.Event()
    async with _live_response(
        local_responses_ws_server, layout, route, "persistent", release_tool=release
    ) as live:
        submit, _, hint, agent, reducer, deliveries, tools = live
        # A real wake coordinator can also supply structured input directly
        # to the tool loop, without passing through the idle Live wake pump.
        blocks = [
            TextContent(type="text", text=text, meta={meta: {"items": [{"server": "demo"}]}})
            for text, meta in (
                ("new MCP event", MCP_EVENTS_BLOCK_META),
                ("MCP task done", MCP_TASKS_BLOCK_META),
            )
        ]
        updates = [PromptMessageExtended(role="user", content=[block]) for block in blocks]
        wake = BackgroundWake()

        source = create_autospec(WakeSource, instance=True)
        source.take_wake_messages.side_effect = [updates, []]
        wake.register_source(source)
        monkeypatch.setattr(agent, "background_wake", wake, raising=False)
        assert state.socket
        call = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "ping",
            "arguments": "{}",
        }
        await state.socket.send_json(
            {"type": "response.output_item.added", "output_index": 0, "item": call}
        )
        initial_hint = hint()
        await submit("After ping", draft=True)
        original = _completed("initial", "")
        original["response"]["output"] = [call]
        await state.socket.send_json(
            {"type": "response.output_item.done", "output_index": 0, "item": call}
        )
        await state.socket.send_json(original)
        await _until(lambda: tools == ["ping"])
        await submit("")  # Submit the draft started before the tool ran.
        await _until(lambda: len(reducer.store.queued_inputs) == 1)
        assert "type to steer…" in hint() and hint() == initial_hint
        await submit("After final", draft=True)
        await submit("\x1bs")
        await _until(lambda: reducer.store.steering_choice == "queue")
        await submit("")
        await _until(lambda: len(reducer.store.queued_inputs) == 2)
        state.scripted_events[1] = [_created("continuation")]
        state.scripted_events.append([_created("followup"), _completed("followup", "Next")])
        release.set()
        await _until(lambda: len(state.received_payloads) == 2)
        assert deliveries == [("Start", "coder")]
        assert [m.text for m in reducer.store.queued_inputs] == ["After final"]
        assert state.received_request_types == ["response.create", "response.create"]
        items = state.received_payloads[1]["input"]
        assert items[0]["type"] == "function_call_output"
        replay = json.dumps(items)
        assert replay.count("After ping") == 1
        assert "After final" not in replay
        await state.socket.send_json(_completed("continuation", "Done"))
        await _until(lambda: len(deliveries) == 2 and reducer.store.active_turn is None)
        assert deliveries == [("Start", "coder"), ("After final", "coder")]
        assert tools == ["ping"]
        assert state.received_request_types == ["response.create"] * 3
        assert json.dumps(state.received_payloads[2]["input"]).count("After final") == 1
        for block in blocks:
            assert replay.count(block.text) == 1
            assert sum(block in msg.content for msg in agent.message_history) == 1
        starts = user_turn_starts(agent.message_history)
        assert [agent.message_history[i].first_text() for i in starts] == ["Start", "After final"]
