"""Check the demo's cached trigger, callback guards, and persistent MCP state."""

import asyncio
import json

import httpx
from demo import CALLBACK, TOKEN_HEADER, demo_app

HOST = "http://127.0.0.1:8765"
SANDBOX = "http://127.0.0.1:8766"


async def smoke() -> None:
    async with demo_app(HOST, SANDBOX, label="Smoke", initial_value=5) as app:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as client:
            host = await client.get(HOST)
            assert host.status_code == 200
            assert (await client.get(SANDBOX)).status_code == 403
            proxy = await client.get(f"{SANDBOX}/sandbox.html")
            assert proxy.status_code == 200
            assert "connect-src 'none'" in proxy.headers["content-security-policy"]
            assert "access-control-allow-origin" not in proxy.headers

            payload = host.text.split('id="mcp-app-bootstrap" type="application/json">', 1)[1]
            initial = json.loads(payload.split("</script>", 1)[0])
            assert initial["toolInput"] == {"label": "Smoke", "initial_value": 5}
            assert "<!doctype html>" in initial["appHtml"].lower()
            first = initial["toolResult"]["structuredContent"]
            assert first["count"] == 5
            assert first["trigger_calls"] == 1

            url = f"{HOST}/api/tool-call"
            call = {"name": CALLBACK, "arguments": {"step": 1}}
            headers = {TOKEN_HEADER: initial["token"], "Origin": HOST}
            assert (await client.post(url, json=call, headers={"Origin": HOST})).status_code == 403
            assert (
                await client.post(url, json=call, headers={**headers, "Origin": SANDBOX})
            ).status_code == 403
            assert (
                await client.post(url, json={**call, "name": "show_counter"}, headers=headers)
            ).status_code == 403

            for count in (6, 7):
                response = await client.post(url, json=call, headers=headers)
                assert response.status_code == 200
                state = response.json()["structuredContent"]
                assert state["count"] == count
                assert state["trigger_calls"] == 1
                assert state["session_id"] == first["session_id"]
                assert (await client.get(HOST)).text == host.text  # Loading never re-runs the tool.

    print("PASS: callback guards and same-session state after reloading")


if __name__ == "__main__":
    asyncio.run(smoke())
