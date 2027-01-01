"""Integration tests for the MCP stderr handler's file-like interface."""

import asyncio
import os
import sys

import pytest
from mcp.client.stdio import StdioServerParameters

from fast_agent.mcp.logger_textio import LoggerTextIO, get_stderr_handler
from fast_agent.mcp.stdio_tracking_simple import tracking_stdio_client


@pytest.mark.integration
def test_logger_textio_fileno():
    with LoggerTextIO("test-server") as logger_io:
        message = b"Test message\n"
        assert os.write(logger_io.fileno(), message) == len(message)


@pytest.mark.integration
def test_get_stderr_handler():
    delivered: list[str] = []
    with get_stderr_handler("test-handler", on_line=delivered.append) as handler:
        assert isinstance(handler, LoggerTextIO)
        assert handler.server_name == "test-handler"

        handler.write("Test message\n")
        assert delivered == ["Test message"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stdio_stderr_drains_while_running_and_flushes_at_shutdown() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            r"""
import os, sys
os.write(2, b"starting\r\n")
for _ in range(256):
    os.write(2, b"x" * 8192)
os.write(2, b"\nready\n")
sys.stdin.buffer.read()
os.write(2, b"exiting \xff")
""",
        ],
    )
    ready = asyncio.Event()
    delivered: list[str] = []

    def record(line: str) -> None:
        delivered.append(line)
        if line == "ready":
            ready.set()

    errlog = get_stderr_handler("demo", on_line=record)
    async with asyncio.timeout(15):
        async with tracking_stdio_client(params, errlog=errlog):
            await ready.wait()
            assert delivered[0] == "starting"
            assert len(delivered[1]) < 10_000
            assert delivered[2:] == ["ready"]

    assert errlog.closed
    assert delivered[3:] == ["exiting \ufffd"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stdio_stderr_child_exit_flushes_partial_before_transport_close() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", "import os; os.write(2, b'failed to start'); raise SystemExit(2)"],
    )
    delivered: list[str] = []
    failed = asyncio.Event()

    def record(line: str) -> None:
        delivered.append(line)
        failed.set()

    errlog = get_stderr_handler("demo", on_line=record)
    async with asyncio.timeout(5):
        async with tracking_stdio_client(params, errlog=errlog):
            await failed.wait()
            assert delivered == ["failed to start"]
    assert delivered == ["failed to start"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stdio_stderr_cancel_still_captures_shutdown_diagnostics() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            r"""
import os, sys
os.write(2, b"started\npartial \xe2")
sys.stdin.buffer.read()
os.write(2, b"\x82\xac")
""",
        ],
    )
    ready = asyncio.Event()
    delivered: list[str] = []

    def record(line: str) -> None:
        delivered.append(line)
        ready.set()

    errlog = get_stderr_handler("demo", on_line=record)

    async def run() -> None:
        async with tracking_stdio_client(params, errlog=errlog):
            await asyncio.Future()

    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        task = group.create_task(run())
        await ready.wait()
        task.cancel()

    assert task.cancelled()
    assert errlog.closed
    assert delivered == ["started", "partial €"]
