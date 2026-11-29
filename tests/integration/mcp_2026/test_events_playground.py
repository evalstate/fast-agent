"""Integration tests for the standalone MCP Events (SEP-3415) playground server."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp_types import Implementation

from fast_agent.config import MCPServerSettings
from fast_agent.mcp.events_extension import (
    EVENTS_EXTENSION,
    EVENTS_UNSUPPORTED,
    PollEventsRequest,
    PollEventsRequestParams,
    PollEventsResult,
    StreamEventsRequest,
    StreamEventsRequestParams,
    StreamEventsResult,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

REPO_ROOT = Path(__file__).resolve().parents[3]
PLAYGROUND_APP = REPO_ROOT / "examples" / "mcp" / "events" / "playground" / "app.py"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_health(client: httpx.Client, base_url: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = client.get(f"{base_url}/health")
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise TimeoutError(f"Playground server at {base_url} did not become healthy within {timeout}s")


@pytest.fixture(scope="module")
def playground_url() -> Iterator[str]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, str(PLAYGROUND_APP), "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        with httpx.Client(timeout=5.0) as client:
            _wait_for_health(client, base_url)
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


async def _wait_until(
    predicate: Any,
    *,
    timeout: float = 10.0,
    interval: float = 0.05,
    description: str = "condition",
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        result = predicate()
        if asyncio.iscoroutine(result):
            result = await result
        if result:
            return
        await asyncio.sleep(interval)
    pytest.fail(f"Timed out waiting for {description}")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_default_push_subscription_and_client_identity(
    fast_agent: Any, playground_url: str
) -> None:
    room = "test-room-01"
    room_api = f"{playground_url}/r/{room}"
    mcp_url = f"{room_api}/mcp?client=alpha"

    sse_messages: list[dict[str, Any]] = []
    sse_connected = asyncio.Event()

    async def read_browser_sse() -> None:
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("GET", f"{room_api}/stream") as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = json.loads(line[len("data: ") :])
                    assert isinstance(payload, dict)
                    if payload.get("kind") == "connected":
                        sse_connected.set()
                    else:
                        sse_messages.append(payload)

    sse_task = asyncio.create_task(read_browser_sse())
    try:
        await asyncio.wait_for(sse_connected.wait(), timeout=5.0)

        @fast_agent.agent(name="probe", model="passthrough")
        async def run_probe() -> None:
            async with fast_agent.run() as app:
                await app.attach_mcp_server(
                    "probe",
                    "playground",
                    MCPServerSettings(
                        transport="http",
                        url=mcp_url,
                        protocol_mode="modern",
                        implementation=Implementation(name="alpha-watcher", version="1.2.3"),
                    ),
                )
                manager = app.probe.aggregator.events
                event_types = await manager.list_event_types("playground")
                by_name = {ev.name: ev for ev in event_types}
                assert by_name["job.status_changed"].delivery == ["poll", "push"]
                assert by_name["system.heartbeat"].delivery == ["poll", "push"]
                assert by_name["webhook.only_alert"].delivery == ["webhook"]

                subscription = await manager.subscribe("playground", "system.heartbeat")
                assert subscription.delivery == "push"

                async with httpx.AsyncClient(timeout=5.0) as http:
                    stats = (await http.get(f"{room_api}/stats")).json()
                    assert stats["push_enabled"] is True
                    assert len(stats["open_streams"]) == 1
                    stream_info = stats["open_streams"][0]
                    assert stream_info["client_name"] == "alpha-watcher"
                    assert stream_info["client_version"] == "1.2.3"
                    assert stream_info["client_label"] == "alpha"
                    assert stream_info["client"] == "alpha (alpha-watcher 1.2.3)"
                    assert stream_info["name"] == "system.heartbeat"
                    assert stream_info["cursor"] == "0"
                    assert stream_info["delivered"] == 0
                    assert "pending_gap" not in stream_info
                    assert "close_reason" not in stream_info

                    emit_resp = await http.post(
                        f"{room_api}/emit",
                        json={
                            "event_name": "system.heartbeat",
                            "filter_key": "*",
                            "data": {"seq": 1, "note": "hello-push"},
                        },
                    )
                    assert emit_resp.status_code == 200

                    await _wait_until(
                        lambda: subscription.delivered == 1,
                        description="push event delivery",
                    )

                    stats_after = (await http.get(f"{room_api}/stats")).json()
                    assert stats_after["push_delivered_count"] == 1
                    assert stats_after["open_streams"][0]["delivered"] == 1
                    assert stats_after["open_streams"][0]["cursor"] == "1"

                    await _wait_until(
                        lambda: (
                            any(m.get("kind") == "emit" for m in sse_messages)
                            and any(m.get("kind") == "push" for m in sse_messages)
                        ),
                        description="browser SSE emit and push pulses",
                    )
                    kinds = [m.get("kind") for m in sse_messages]
                    assert "emit" in kinds
                    assert "push" in kinds
                    assert "poll" not in kinds

                assert await manager.unsubscribe(subscription.key)

        await run_probe()
    finally:
        sse_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sse_task


@pytest.mark.integration
@pytest.mark.asyncio
async def test_push_toggle_disables_streams_and_falls_back_to_poll(
    fast_agent: Any, playground_url: str
) -> None:
    room = "test-room-02"
    room_api = f"{playground_url}/r/{room}"
    mcp_url = f"{room_api}/mcp"

    @fast_agent.agent(name="probe", model="passthrough")
    async def run_probe() -> None:
        async with fast_agent.run() as app:
            await app.attach_mcp_server(
                "probe",
                "playground",
                MCPServerSettings(
                    transport="http",
                    url=mcp_url,
                    protocol_mode="modern",
                ),
            )
            manager = app.probe.aggregator.events
            push_sub = await manager.subscribe("playground", "system.heartbeat")
            assert push_sub.delivery == "push"

            async with httpx.AsyncClient(timeout=5.0) as http:
                cfg_off = await http.post(f"{room_api}/config", json={"push_enabled": False})
                assert cfg_off.status_code == 200
                assert cfg_off.json()["push_enabled"] is False

                async def streams_closed() -> bool:
                    stats = (await http.get(f"{room_api}/stats")).json()
                    return stats["push_enabled"] is False and stats["open_streams"] == []

                await _wait_until(streams_closed, description="open push streams to close")

                # Active push subscription retries, receives -32026, rediscovers events/list,
                # and terminates cleanly.
                await _wait_until(
                    lambda: push_sub.status == "terminated",
                    timeout=12.0,
                    description="active push subscription to terminate after rediscovery",
                )

                # Cached/refreshed events/list no longer advertises push.
                descriptors = await manager.list_descriptors("playground", refresh=True)
                by_name = {ev.name: ev for ev in descriptors}
                assert by_name["job.status_changed"].delivery == ["poll"]
                assert by_name["system.heartbeat"].delivery == ["poll"]

                # Direct events/stream call while disabled must raise -32026 with SEP-3415 data.
                # Also verify webhook.only_alert returns -32026 for poll delivery.
                async with streamable_http_client(mcp_url) as (read_stream, write_stream):
                    async with ClientSession(
                        read_stream,
                        write_stream,
                        extensions={EVENTS_EXTENSION: {}},
                    ) as session:
                        await session.initialize()
                        with pytest.raises(MCPError) as exc_info:
                            await session.send_request(
                                StreamEventsRequest(
                                    params=StreamEventsRequestParams(
                                        name="system.heartbeat",
                                        arguments={},
                                    )
                                ),
                                StreamEventsResult,
                            )
                        assert exc_info.value.code == EVENTS_UNSUPPORTED
                        assert exc_info.value.error.data == {
                            "feature": "deliveryMode",
                            "value": "push",
                        }

                        with pytest.raises(MCPError) as webhook_exc:
                            await session.send_request(
                                PollEventsRequest(
                                    params=PollEventsRequestParams(
                                        name="webhook.only_alert",
                                        arguments={},
                                    )
                                ),
                                PollEventsResult,
                            )
                        assert webhook_exc.value.code == EVENTS_UNSUPPORTED
                        assert webhook_exc.value.error.data == {
                            "feature": "deliveryMode",
                            "value": "poll",
                        }

                # A new auto-negotiated subscription (delivery=None) selects poll while disabled.
                poll_sub = await manager.subscribe("playground", "system.heartbeat", delivery=None)
                assert poll_sub.delivery == "poll"
                await manager.unsubscribe(poll_sub.key)

                # Re-enabling push restores ["poll", "push"] and allows push again.
                cfg_on = await http.post(f"{room_api}/config", json={"push_enabled": True})
                assert cfg_on.status_code == 200
                assert cfg_on.json()["push_enabled"] is True

                refreshed = await manager.list_descriptors("playground", refresh=True)
                refreshed_by_name = {ev.name: ev for ev in refreshed}
                assert refreshed_by_name["system.heartbeat"].delivery == ["poll", "push"]

                push_again = await manager.subscribe(
                    "playground", "system.heartbeat", delivery=None
                )
                assert push_again.delivery == "push"
                await manager.unsubscribe(push_again.key)

    await run_probe()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_drop_push_streams_reconnects_from_cursor(
    fast_agent: Any, playground_url: str
) -> None:
    room = "test-room-03"
    room_api = f"{playground_url}/r/{room}"
    mcp_url = f"{room_api}/mcp"

    @fast_agent.agent(name="probe", model="passthrough")
    async def run_probe() -> None:
        async with fast_agent.run() as app:
            await app.attach_mcp_server(
                "probe",
                "playground",
                MCPServerSettings(
                    transport="http",
                    url=mcp_url,
                    protocol_mode="modern",
                ),
            )
            manager = app.probe.aggregator.events
            subscription = await manager.subscribe(
                "playground",
                "job.status_changed",
                {"job_id": "job-drop"},
                wake=True,
            )
            assert subscription.delivery == "push"

            async with httpx.AsyncClient(timeout=5.0) as http:
                r1 = await http.post(
                    f"{room_api}/emit",
                    json={
                        "event_name": "job.status_changed",
                        "job_id": "job-drop",
                        "stage": "queued",
                        "detail": "before drop",
                    },
                )
                assert r1.status_code == 200

                await _wait_until(
                    lambda: subscription.delivered == 1 and subscription.cursor == "1",
                    description="first event delivered before drop",
                )

                stats_before = (await http.get(f"{room_api}/stats")).json()
                assert len(stats_before["open_streams"]) == 1
                first_stream_id = stats_before["open_streams"][0]["stream"]

                drop_resp = await http.post(f"{room_api}/drop-streams", json={})
                assert drop_resp.status_code == 200
                assert drop_resp.json()["dropped"] == 1

                # Emit event #2 immediately while client is reconnecting.
                r2 = await http.post(
                    f"{room_api}/emit",
                    json={
                        "event_name": "job.status_changed",
                        "job_id": "job-drop",
                        "stage": "done",
                        "detail": "after drop",
                    },
                )
                assert r2.status_code == 200

                await _wait_until(
                    lambda: subscription.delivered == 2 and subscription.cursor == "2",
                    timeout=12.0,
                    description="second event delivered after cursor-resumed reconnect",
                )

                stats_after = (await http.get(f"{room_api}/stats")).json()
                assert len(stats_after["open_streams"]) == 1
                assert stats_after["open_streams"][0]["stream"] > first_stream_id
                assert any(
                    d.get("mode") == "stream"
                    and d.get("note") == "opened events/stream"
                    and d.get("cursor_in") == "1"
                    for d in stats_after["recent_deliveries"]
                )

                [text] = app.probe.take_event_messages()
                assert text.count("<mcp-event ") == 2
                assert '"stage": "queued"' in text
                assert '"stage": "done"' in text
                assert "truncated" not in text

                assert await manager.unsubscribe(subscription.key)

    await run_probe()
