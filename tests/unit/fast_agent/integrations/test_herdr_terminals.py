"""Exercise terminal discovery through a direct JSON-RPC socket stand-in."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import suppress
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio

from fast_agent.integrations import herdr_terminals
from fast_agent.integrations.herdr_terminals import (
    HerdrTerminal,
    _is_windows_pipe,
    list_herdr_terminals,
)

if TYPE_CHECKING:
    from pathlib import Path


def _reply(*rows: object) -> str:
    return json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"terminals": rows}}) + "\n"


@dataclass
class _SocketServer:
    requests: list[dict[str, object]]
    closed: asyncio.Event


@pytest_asyncio.fixture
async def unix_core(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if not hasattr(asyncio, "start_unix_server"):
        pytest.skip("AF_UNIX servers require POSIX")
    trap = tmp_path / "hc"
    calls = tmp_path / "hc-calls"
    trap.write_text(f"""#!{sys.executable}
from pathlib import Path
Path({str(calls)!r}).write_text("launched")
raise SystemExit(99)
""")
    trap.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HC_TERMINAL_ID", "t3dz")
    monkeypatch.setenv("HC_SOCKET", str(tmp_path / "other.sock"))

    servers: list[asyncio.AbstractServer] = []
    sockets = TemporaryDirectory()  # AF_UNIX paths have a short length limit
    client_tasks: list[asyncio.Task[None]] = []

    async def start(
        reply: str,
        *,
        stall: bool = False,
    ) -> _SocketServer:
        requests: list[dict[str, object]] = []
        closed = asyncio.Event()
        payload = reply.encode("utf-8")

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                raw = await reader.readline()
                assert raw.endswith(b"\n")
                requests.append(json.loads(raw))
                if stall:
                    # Wait for the client to close its side without sending a reply.
                    assert await reader.read(1) == b""
                else:
                    writer.write(payload)
                    await writer.drain()
            finally:
                closed.set()
                writer.close()
                with suppress(OSError):
                    await writer.wait_closed()

        address = f"{sockets.name}/core-{len(servers)}.sock"
        server = await asyncio.start_unix_server(lambda r, w: _track(handle(r, w)), path=address)

        def _track(coro: Any) -> asyncio.Task[None]:
            task = asyncio.create_task(coro)
            client_tasks.append(task)
            return task

        servers.append(server)
        monkeypatch.setenv("HC_TERMINAL_SOCKET", address)
        return _SocketServer(requests=requests, closed=closed)

    yield start, calls

    for task in client_tasks:
        if not task.done():
            task.cancel()
    if client_tasks:
        await asyncio.gather(*client_tasks, return_exceptions=True)
    for server in servers:
        server.close()
        with suppress(OSError):
            await server.wait_closed()
    sockets.cleanup()
    assert not calls.exists(), "hc executable must never be launched"


@pytest.mark.asyncio
async def test_child_events_subscribe_to_only_this_parent(unix_core) -> None:
    start, _ = unix_core
    child = {"address": "t4", "parent": "t3dz", "pid": 123, "argv": ["claude"], "state": "live"}
    event = {
        "method": "event",
        "params": {"terminal": "t4", "type": "finished", "data": {"exit_code": 0}},
    }
    server = await start(_reply(child, dict(child, state="finished")) + json.dumps(event) + "\n")
    events = [
        e async for e in herdr_terminals.child_events("t3dz", os.environ["HC_TERMINAL_SOCKET"])
    ]
    assert events == [("created", "t4", child), ("finished", "t4", {"exit_code": 0})]
    [request] = server.requests
    assert request["method"] == "events.subscribe"
    assert request["params"] == {"children_of": "t3dz"}


@pytest.mark.asyncio
async def test_child_events_reconcile_a_finish_lost_during_a_gap(unix_core) -> None:
    start, _ = unix_core
    worker = {"address": "t4", "parent": "t3dz", "state": "live"}
    missed = json.dumps({"method": "missed", "params": {"seq": 8, "terminals": []}}) + "\n"
    stale = {"seq": 7, "terminal": "t4", "type": "created", "data": worker}
    replay = json.dumps({"method": "event", "params": stale}) + "\n"
    await start(_reply(worker) + missed + replay + missed)
    events = [
        e async for e in herdr_terminals.child_events("t3dz", os.environ["HC_TERMINAL_SOCKET"])
    ]
    assert events == [("created", "t4", worker), ("finished", "t4", {})]


@pytest.mark.asyncio
async def test_passive_snapshot_keeps_remote_self_id_and_omits_prompt_data(
    unix_core,
    caplog: pytest.LogCaptureFixture,
) -> None:
    start, _ = unix_core
    secret = "private prompt " * 10000
    server = await start(
        _reply(
            {
                "address": "t3dz",
                "state": "live",
                "labels": {"herdr.space": "sp-1", "herdr.tab": "tab-1"},
            },
            {"address": "t2", "state": "finished"},
            {
                "address": "t3dw",
                "state": "live",
                "name": "worker",
                "parent": "t3dz",
                "argv": ["fast-agent", "-p", secret],
                "foreground": {"argv": [secret], "cwd": "/active"},
                "cwd": "/start",
                "title": "shell",
                "status": {"app": "fast-agent", "title": "Review", "state": "idle", "msg": secret},
                "status_ms": 1234567890123,
                "labels": {
                    "where": "main",
                    "role": "service",
                    "herdr.space": "sp-1",
                    "herdr.tab": "tab-2",
                },
            },
            {
                "address": "dev-1.box/t3dz",
                "state": "live",
                "parent": "dev-1.box/t1",
                "title": "remote shell",
                "status": None,
                "cwd": "/remote",
                "labels": {"herdr.space": 123, "herdr.tab": None},
            },
        )
    )
    assert await list_herdr_terminals() == (
        HerdrTerminal(
            address="t3dw",
            name="worker",
            agent="fast-agent",
            title="Review",
            where="main",
            cwd="/active",
            status="idle",
            parent="t3dz",
            service=True,
            updated_ms=1234567890123,
            space_id="sp-1",
            tab_id="tab-2",
        ),
        HerdrTerminal("dev-1.box/t3dz", parent="dev-1.box/t1", title="remote shell", cwd="/remote"),
    )
    assert server.requests == [{"jsonrpc": "2.0", "id": 1, "method": "terminal.list", "params": {}}]
    assert "private prompt" not in caplog.text


@pytest.mark.asyncio
async def test_include_self_retains_caller_only_when_true(unix_core) -> None:
    start, _ = unix_core
    await start(
        _reply(
            {
                "address": "t3dz",
                "state": "live",
                "name": "self",
                "labels": {"herdr.space": "sp-a", "herdr.tab": "tab-a"},
            },
            {"address": "t3dw", "state": "live", "name": "peer"},
        )
    )
    without_self = await list_herdr_terminals()
    assert without_self == (HerdrTerminal(address="t3dw", name="peer"),)

    with_self = await list_herdr_terminals(include_self=True)
    assert with_self == (
        HerdrTerminal(address="t3dz", name="self", space_id="sp-a", tab_id="tab-a"),
        HerdrTerminal(address="t3dw", name="peer"),
    )


@pytest.mark.asyncio
async def test_untrusted_fields_addresses_and_opaque_ids(unix_core) -> None:
    start, _ = unix_core
    invalid = [
        "user",
        " t1",
        "t2\n",
        "t1;rm",
        "-x/t1",
        "../t2",
        "a/b/t1",
        "box/t1 ",
        "t" + "1" * 99,
    ]
    await start(
        _reply(
            None,
            *({"address": address, "state": "live"} for address in invalid),
            {"address": "t1", "state": "unknown"},
            {
                "address": "t4",
                "state": "live",
                "parent": "bad\nparent",
                "status": {"title": "\t", "app": 34, "state": "idle\x00"},
                "name": "\x1bworker\n",
                "labels": {
                    "where": "a\u202eb",
                    "herdr.space": " raw\tspace ",
                    "herdr.tab": "tab\x00id",
                },
                "foreground": [],
                "cwd": "/repo\r",
                "title": "文" * 10000,
                "status_ms": True,
            },
        )
    )
    snapshot = await list_herdr_terminals()
    assert snapshot is not None
    (terminal,) = snapshot
    assert terminal.name == "worker"
    assert terminal.status == "idle"
    assert terminal.parent == terminal.agent == ""
    assert terminal.where.isprintable() and terminal.cwd == "/repo"
    assert terminal.title.startswith("文") and len(terminal.title) < 1000
    assert terminal.updated_ms == 0
    assert terminal.space_id == " raw\tspace "
    assert terminal.tab_id == "tab\x00id"


@pytest.mark.asyncio
async def test_no_core_absent_socket_and_no_hc_executable(
    unix_core,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start, calls = unix_core
    monkeypatch.delenv("HC_TERMINAL_SOCKET", raising=False)
    assert await list_herdr_terminals() is None
    assert not calls.exists()

    monkeypatch.setenv("HC_TERMINAL_SOCKET", str(tmp_path / "missing.sock"))
    assert await list_herdr_terminals() is None
    assert not calls.exists()

    await start(_reply())
    monkeypatch.setenv("PATH", "")
    assert await list_herdr_terminals() == ()
    assert not calls.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "",
        "not json\n",
        _reply().rstrip(),
        '{"jsonrpc":"2.0","id":1,"error":{"code":-32000}}\n',
        '{"jsonrpc":"2.0","id":1,"result":{"terminals":{}}}\n',
        '{"jsonrpc":"2.0","id":2,"result":{"terminals":[]}}\n',
    ],
)
async def test_failed_snapshot(unix_core, reply: str) -> None:
    start, _ = unix_core
    await start(reply)
    assert await list_herdr_terminals() is None


@pytest.mark.asyncio
async def test_oversize_reply_returns_none_and_closes(
    unix_core,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start, _ = unix_core
    monkeypatch.setattr(herdr_terminals, "_RESPONSE_LIMIT", 1024)
    server = await start(_reply({"argv": ["x" * 200000]}))
    assert await list_herdr_terminals() is None
    async with asyncio.timeout(2):
        await server.closed.wait()


@pytest.mark.asyncio
async def test_timeout_returns_none_and_closes(
    unix_core,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start, _ = unix_core
    server = await start(_reply(), stall=True)
    monkeypatch.setattr(herdr_terminals, "_TIMEOUT_SECONDS", 0.2)
    assert await list_herdr_terminals() is None
    async with asyncio.timeout(2):
        await server.closed.wait()


@pytest.mark.asyncio
async def test_cancellation_propagates_and_closes(unix_core) -> None:
    start, _ = unix_core
    server = await start(_reply(), stall=True)
    task = asyncio.create_task(list_herdr_terminals())
    async with asyncio.timeout(2):
        while not server.requests:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await server.closed.wait()


def test_windows_pipe_paths() -> None:
    assert _is_windows_pipe(r"\\.\pipe\herdr-core-me-default.sock")
    assert _is_windows_pipe(r"\\?\pipe\herdr-core-me-default.sock")
    assert not _is_windows_pipe("/run/own.sock")
    assert not _is_windows_pipe(r"C:\Users\me\core.sock")
