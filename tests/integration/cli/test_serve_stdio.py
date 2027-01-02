"""Exercise both protocol streams through the installed CLI in an isolated workspace."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest

from tests.integration.cli.terminal import TIMEOUT
from tests.integration.cli.terminal import cli as _cli  # noqa: F401

if TYPE_CHECKING:
    from tests.integration.cli.terminal import _Cli


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["stdio", "acp"])
async def test_serve_no_home_writes_only_protocol_to_stdout(cli: _Cli, transport: str) -> None:
    original = set(cli.cwd.rglob("*"))
    proc = await asyncio.create_subprocess_exec(
        *cli.argv("serve", "--transport", transport),
        cwd=cli.cwd,
        env={**cli.env, "PYTHONDONTWRITEBYTECODE": "1"},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdin, stdout, stderr = proc.stdin, proc.stdout, proc.stderr
    assert stdin and stdout and stderr

    async def request(request_id: int, method: str, **params: object) -> dict[str, Any]:
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        stdin.write(json.dumps(payload).encode() + b"\n")
        await stdin.drain()
        while line := await stdout.readline():
            message = json.loads(line)
            assert message["jsonrpc"] == "2.0"
            if "id" in message:
                assert message["id"] == request_id and "result" in message, message
                return message["result"]
            assert message["method"] == "session/update"
        pytest.fail((await stderr.read()).decode(errors="replace"))

    try:
        async with asyncio.timeout(TIMEOUT):
            if transport == "stdio":
                await request(
                    1,
                    "initialize",
                    protocolVersion="2025-06-18",
                    capabilities={},
                    clientInfo={"name": "test", "version": "1"},
                )
                stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
                listing = await request(2, "tools/list")
                assert any(tool["name"] == "agent" for tool in listing["tools"])
                reply = await request(3, "tools/call", name="agent", arguments={"message": "hello"})
                assert reply["content"][0]["text"] == "hello"
            else:
                init = await request(1, "initialize", protocolVersion=1, clientCapabilities={})
                capabilities = init["agentCapabilities"]
                assert not capabilities.get("loadSession")
                assert not {"list", "resume"}.intersection(
                    capabilities.get("sessionCapabilities", {})
                )
                session = await request(2, "session/new", cwd=str(cli.cwd), mcpServers=[])
                answer = await request(
                    3,
                    "session/prompt",
                    sessionId=session["sessionId"],
                    prompt=[{"type": "text", "text": "hello"}],
                )
                assert answer["stopReason"] == "end_turn"
            stdin.close()
            assert await proc.wait() == 0, await stderr.read()
            assert not await stdout.read()
            # A second startup banner triggers a version lookup even in a fresh home.
            assert b"gofastmcp.com" not in await stderr.read()
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    assert set(cli.cwd.rglob("*")) == original
