"""Passive snapshot of live terminals visible to the caller's herdr-core."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.utils.type_narrowing import is_str_object_dict

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

# Core can spend up to three seconds collecting replies from remote machines.
_TIMEOUT_SECONDS = 4.0
_RESPONSE_LIMIT = 8 * 1024 * 1024
_REQUEST = b'{"jsonrpc":"2.0","id":1,"method":"terminal.list","params":{}}\n'

# hc ids count in base 30 after the first digit. Machine names cannot be ids.
_ID = re.compile(r"t[1-9][0-9bcdfghjkmnpqrstvwxyz]*")
_MACHINE = re.compile(r"[a-z0-9][a-z0-9_.-]{0,31}")


@dataclass(frozen=True, slots=True)
class HerdrTerminal:
    address: str
    name: str = ""
    agent: str = ""
    title: str = ""
    where: str = ""
    cwd: str = ""
    status: str = ""
    parent: str = ""
    service: bool = False
    updated_ms: int = 0
    space_id: str = ""
    tab_id: str = ""


def _address(value: object) -> str:
    if not isinstance(value, str):
        return ""
    machine, slash, local = value.rpartition("/")
    if slash and (not _MACHINE.fullmatch(machine) or _ID.fullmatch(machine)):
        return ""
    # A u32 terminal counter fits in seven digits plus the "t".
    return value if len(local) <= 8 and _ID.fullmatch(local) else ""


def _text(value: object, limit: int = 128) -> str:
    if not isinstance(value, str):
        return ""
    return "".join(c if c.isprintable() else " " for c in value[:limit]).strip()


def _opaque_id(value: object) -> str:
    return value if isinstance(value, str) else ""


def _object(value: object) -> dict[str, object]:
    return value if is_str_object_dict(value) else {}


def _terminal(
    row: dict[str, object],
    caller: str,
    *,
    include_self: bool = False,
) -> HerdrTerminal | None:
    address = _address(row.get("address"))
    if not address or (not include_self and address == caller) or row.get("state") != "live":
        return None

    status = _object(row.get("status"))
    labels = _object(row.get("labels"))
    foreground = _object(row.get("foreground"))
    updated = row.get("status_ms")
    return HerdrTerminal(
        address=address,
        name=_text(row.get("name")),
        agent=_text(status.get("app")) or _text(foreground.get("name")),
        title=_text(status.get("title"), 256) or _text(row.get("title"), 256),
        where=_text(labels.get("where")),
        cwd=_text(foreground.get("cwd"), 512) or _text(row.get("cwd"), 512),
        status=_text(status.get("state")),
        parent=_address(row.get("parent")),
        service=labels.get("role") == "service",
        updated_ms=updated if type(updated) is int and 0 <= updated < 2**64 else 0,
        space_id=_opaque_id(labels.get("herdr.space")),
        tab_id=_opaque_id(labels.get("herdr.tab")),
    )


def _is_windows_pipe(socket_path: str) -> bool:
    return socket_path.startswith(("\\\\.\\pipe\\", "\\\\?\\pipe\\"))


async def _open_endpoint(socket_path: str) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    if sys.platform != "win32":
        return await asyncio.open_unix_connection(socket_path, limit=_RESPONSE_LIMIT)

    # Use cancellable overlapped IO on the Windows Proactor loop. A blocking
    # pipe read in a thread would survive the timeout and stall shutdown.
    loop = asyncio.get_running_loop()
    connect = getattr(loop, "create_pipe_connection", None)
    if connect is None or not _is_windows_pipe(socket_path):
        raise OSError("No Herdr named pipe available")
    reader = asyncio.StreamReader(limit=_RESPONSE_LIMIT)
    protocol = asyncio.StreamReaderProtocol(reader)
    transport, _ = await connect(lambda: protocol, socket_path)
    return reader, asyncio.StreamWriter(transport, protocol, reader, loop)


async def _query_socket(socket_path: str) -> bytes:
    async with asyncio.timeout(_TIMEOUT_SECONDS):
        reader, writer = await _open_endpoint(socket_path)
        try:
            writer.write(_REQUEST)
            await writer.drain()
            return await reader.readline()
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()


async def list_herdr_terminals(*, include_self: bool = False) -> tuple[HerdrTerminal, ...] | None:
    """List live terminals via HC_TERMINAL_SOCKET, or return None if unavailable."""
    caller = os.environ.get("HC_TERMINAL_ID", "").strip()
    socket_path = os.environ.get("HC_TERMINAL_SOCKET", "").strip()
    if not caller or not socket_path:
        return None

    try:
        line = await _query_socket(socket_path)
        if not line.endswith(b"\n"):
            return None
        reply = _object(json.loads(line))
    except (OSError, ValueError, RecursionError):
        return None

    if reply.get("jsonrpc") != "2.0" or "error" in reply:
        return None
    request_id = reply.get("id")
    if type(request_id) is not int or request_id != 1:
        return None
    rows = _object(reply.get("result")).get("terminals")
    if not isinstance(rows, list):
        return None
    return tuple(
        t for row in rows if (t := _terminal(_object(row), caller, include_self=include_self))
    )


async def child_events(
    caller: str, socket_path: str
) -> AsyncIterator[tuple[str, str, dict[str, object]]]:
    """Passive scoped feed. Unlike a terminal listing this catches short one-shot CLIs."""
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "events.subscribe",
        "params": {"children_of": caller},
    }
    reader, writer = await _open_endpoint(socket_path)
    try:
        writer.write(json.dumps(request).encode() + b"\n")
        await writer.drain()
        live: set[str] = set()
        snapshot_seq = -1
        while line := await reader.readline():
            message = _object(json.loads(line))
            if "error" in message:
                return
            if "result" in message or message.get("method") == "missed":
                snapshot = _object(message.get("result", message.get("params")))
                rows = snapshot.get("terminals")
                if not isinstance(rows, list):
                    continue
                if type(seq := snapshot.get("seq")) is int:
                    snapshot_seq = seq
                # A missed finish (including a removed terminal) must still
                # release its reader and trigger the last usage read.
                current: set[str] = set()
                for row in rows:
                    data = _object(row)
                    address = _address(data.get("address"))
                    if address and data.get("state") == "live":
                        current.add(address)
                        yield "created", address, data
                for address in live - current:
                    yield "finished", address, {}
                live = current
            elif message.get("method") == "event":
                event = _object(message.get("params"))
                if type(seq := event.get("seq")) is int and seq <= snapshot_seq:
                    continue  # Already covered by the snapshot after a gap.
                kind = _text(event.get("type"))
                address = _address(event.get("terminal"))
                if kind == "created":
                    live.add(address)
                elif kind in ("finished", "removed", "lost"):
                    live.discard(address)
                yield kind, address, _object(event.get("data"))
    finally:
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()
