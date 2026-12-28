"""Real Streamable HTTP notifications. Observe outgoing POSTs without probing via tools."""

import asyncio
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import httpx2
import pytest
import pytest_asyncio

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

INITIAL = "ui://component/initial"
DYNAMIC = "ui://component/dynamic"


@pytest_asyncio.fixture
async def requests(monkeypatch: pytest.MonkeyPatch, mcp_test_ports, wait_for_port):
    port = mcp_test_ports["http"]
    target_url = f"http://127.0.0.1:{port}/mcp"
    recorded: list[dict[str, Any]] = []
    send = httpx2.AsyncHTTPTransport.handle_async_request

    async def record(
        transport: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        if request.method == "POST" and str(request.url) == target_url:
            recorded.append(json.loads(await request.aread()))
        return await send(transport, request)

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", record)
    with subprocess.Popen(
        [sys.executable, "subscription_server.py"], cwd=Path(__file__).parent
    ) as process:
        try:
            await wait_for_port("127.0.0.1", port, process=process)
            yield recorded
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


async def _open_listener(agent, *, after_requests: int = 0):
    # Don't include startup discovery or the initial URI negotiation in an event budget.
    async with asyncio.timeout(5):
        while True:
            status = (await agent.get_server_status())["modern_http"]
            channels = status.transport_channels
            if (
                status.subscription_state == "open"
                and channels
                and channels.listen
                and channels.listen.request_count > after_requests
            ):
                assert channels.listen.state == "open"
                assert status.protocol_era == "modern"
                return channels.listen
            await asyncio.sleep(0.02)


def _assert_refresh_budget(requests, *, tool: str, reads: list[str], rotate: bool = False) -> None:
    # Reopening the subscription with a new URI set requires one extra authoritative scan.
    scans = 2 if rotate else 1
    assert Counter(r["method"] for r in requests) == Counter(
        {
            "tools/call": 1,
            "tools/list": scans,
            "prompts/list": scans,
            "resources/list": scans,
            "resources/read": len(reads) * scans,
            "subscriptions/listen": int(rotate),
        }
    )
    assert [r["params"]["name"] for r in requests if r["method"] == "tools/call"] == [tool]
    assert Counter(
        r["params"]["uri"] for r in requests if r["method"] == "resources/read"
    ) == Counter(reads * scans)


async def _add_dynamic_tool_and_wait(agent) -> None:
    await agent.call_tool("add_dynamic_tool", {})
    async with asyncio.timeout(5):
        while "dynamic_echo" not in agent.aggregator.tool_catalog().server_tool_names(
            "modern_http"
        ):
            await asyncio.sleep(0.02)
    listener = await _open_listener(agent)
    assert listener.notification_count >= 1


async def test_modern_tool_subscription_refreshes_cache(fast_agent, requests) -> None:
    @fast_agent.agent(name="probe", model="passthrough", servers=["modern_http"])
    async def run_probe() -> None:
        async with fast_agent.run() as app:
            await _open_listener(app.probe)
            aggregator = app.probe.aggregator
            manager = aggregator._persistent_connection_manager
            assert manager is not None
            client = manager.running_servers["modern_http"].client
            assert client is not None
            requests.clear()

            # Both the SDK and the model-facing listing should be local hits.
            await client.list_tools()
            await client.list_tools()
            before = await app.probe.list_tools()
            assert "modern_http__dynamic_echo" not in {tool.name for tool in before.tools}
            assert requests == []

            await _add_dynamic_tool_and_wait(app.probe)
            _assert_refresh_budget(requests, tool="add_dynamic_tool", reads=[INITIAL])

    await run_probe()


@pytest.mark.skipif(os.name != "posix", reason="PTC requires POSIX")
async def test_notification_updates_only_previously_disclosed_tools(fast_agent, requests) -> None:
    @fast_agent.agent(name="probe", model="passthrough?ptc=on", servers=["modern_http"])
    async def run_probe() -> None:
        async with fast_agent.run() as app:
            agent = app.probe
            agent.context.ptc_search_forced = True
            await _open_listener(agent)
            code = "print(await search_tools(query='echo', limit=1))"
            original = await agent.send("***CALL_TOOL exec_sandbox " + json.dumps({"code": code}))
            assert "async def modern_http__echo(" in original and "copies" not in original
            requests.clear()

            await _add_dynamic_tool_and_wait(agent)

            # No manual refresh, inspection or search between the notification and delivery.
            reply = await agent.send("continue")
            assert reply.count("<fastagent:tool-changes>") == 1
            assert reply.count("async def modern_http__echo(") == 1
            assert "copies: int" in reply and "modern_http__dynamic_echo" not in reply
            assert "tool-changes" not in await agent.send("again")
            _assert_refresh_budget(requests, tool="add_dynamic_tool", reads=[INITIAL])

    await run_probe()


async def test_modern_resource_subscription_rotates_and_refreshes_updates(
    fast_agent, requests
) -> None:
    @fast_agent.agent(name="probe", model="passthrough", servers=["modern_http"])
    async def run_probe() -> None:
        async with fast_agent.run() as app:
            initial = await _open_listener(app.probe)
            aggregator = app.probe.aggregator
            assert aggregator.selected_materialized_resource_uris("modern_http") == (INITIAL,)
            requests.clear()

            await app.probe.call_tool("add_dynamic_app", {})
            await _open_listener(app.probe, after_requests=initial.request_count)
            assert aggregator.selected_materialized_resource_uris("modern_http") == (
                DYNAMIC,
                INITIAL,
            )
            _assert_refresh_budget(
                requests, tool="add_dynamic_app", reads=[INITIAL, DYNAMIC], rotate=True
            )
            (listen,) = (r for r in requests if r["method"] == "subscriptions/listen")
            assert listen["params"]["notifications"]["resourceSubscriptions"] == [DYNAMIC, INITIAL]

            requests.clear()
            previous = await aggregator.get_app_integration_config("modern_http")
            await app.probe.call_tool("update_dynamic_app", {})
            async with asyncio.timeout(5):
                while await aggregator.get_app_integration_config("modern_http") is previous:
                    await asyncio.sleep(0.02)
            await _open_listener(app.probe)
            _assert_refresh_budget(requests, tool="update_dynamic_app", reads=[INITIAL, DYNAMIC])

    await run_probe()
