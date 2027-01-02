"""Real Windows subprocess pipes: sockets are not Windows CRT file descriptors."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.session.journal.host import JournalHost

if TYPE_CHECKING:
    from pathlib import Path

_SERVER = """
import asyncio, os
from pathlib import Path
from fast_agent.acp.server.journal import run_server
from fast_agent.session.journal.host import JournalHost
from fast_agent.llm.internal.passthrough import PassthroughLLM
orig = PassthroughLLM.generate
async def noisy(*args, **kwargs):
    print("python-diagnostic", flush=True)
    os.write(1, b"fd-diagnostic\\n")
    return await orig(*args, **kwargs)
PassthroughLLM.generate = noisy
asyncio.run(run_server(JournalHost(Path("store"), Path.cwd(), "passthrough"), exclusive=True))
"""


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "win32", reason="Windows ACP pipe transport")
async def test_protocol_isolated_and_lease_released_at_eof(workspace: Path) -> None:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _SERVER,
        cwd=workspace,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    reader, writer = proc.stdout, proc.stdin

    async def request(index: int, method: str, **params: Any) -> Any:
        writer.write(
            json.dumps(dict(jsonrpc="2.0", id=index, method=method, params=params)).encode() + b"\n"
        )
        await writer.drain()
        while line := await reader.readline():
            frame = json.loads(line)
            if frame.get("id") == index:
                assert "error" not in frame, frame
                return frame["result"]
        pytest.fail("early end of ACP stream")

    try:
        async with asyncio.timeout(30):
            await request(1, "initialize", protocolVersion=1, clientCapabilities={})
            session = await request(2, "session/new", cwd=str(workspace), mcpServers=[])
            address = session["sessionId"]
            result = await request(
                3, "session/prompt", sessionId=address, prompt=[{"type": "text", "text": "hello"}]
            )
            assert result["stopReason"] == "end_turn"
            writer.close()
            assert await proc.wait() == 0
            diagnostics = await proc.stderr.read()
            assert b"python-diagnostic" in diagnostics and b"fd-diagnostic" in diagnostics
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    host = JournalHost(workspace / "store", workspace, "passthrough")
    async with host.session(address.split("/")[-2]) as reopened:
        assert reopened.session_id in address
