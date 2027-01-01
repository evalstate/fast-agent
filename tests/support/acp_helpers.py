from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from acp.client.connection import ClientSideConnection
    from acp.schema import ClientCapabilities, Implementation, InitializeResponse


class _HasSessionId(Protocol):
    session_id: str


def get_session_id(response: _HasSessionId) -> str:
    return response.session_id


def get_stop_reason(response: object) -> Any:
    return getattr(response, "stop_reason", None) or getattr(response, "stopReason", None)


def get_session_update_type(update: Any) -> str | None:
    for attr in ("session_update", "sessionUpdate"):
        val = getattr(update, attr, None)
        if val is not None:
            return str(val)
    if isinstance(update, dict):
        val = update.get("session_update") or update.get("sessionUpdate")
        return str(val) if val is not None else None
    return None


async def wait_for_notifications(
    client: Any,
    count: int = 1,
    timeout: float = 2.0,
    *,
    require: bool = False,
) -> None:
    """Wait for the ACP client to receive at least ``count`` notifications."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if len(client.notifications) >= count:
            return
        await asyncio.sleep(0.05)
    if require:
        raise AssertionError("Expected streamed session updates")


async def require_notifications(client: Any, timeout: float = 2.0) -> None:
    """Wait for at least one ACP notification, raising AssertionError on timeout."""
    await wait_for_notifications(client, count=1, timeout=timeout, require=True)


async def _read_stream(stream: asyncio.StreamReader | None, *, limit: int = 2000) -> str:
    if stream is None:
        return ""
    try:
        data = await asyncio.wait_for(stream.read(), timeout=0.2)
    except Exception:
        return ""
    return data.decode("utf-8", errors="replace")[:limit]


async def initialize_agent(
    connection: ClientSideConnection,
    process: asyncio.subprocess.Process,
    *,
    protocol_version: int,
    client_capabilities: ClientCapabilities,
    client_info: Implementation,
    timeout: float = 10.0,
) -> InitializeResponse:
    try:
        return await asyncio.wait_for(
            connection.initialize(
                protocol_version=protocol_version,
                client_capabilities=client_capabilities,
                client_info=client_info,
            ),
            timeout=timeout,
        )
    except Exception as exc:
        process_exited = process.returncode is not None
        if not process_exited:
            try:
                await asyncio.wait_for(process.wait(), timeout=0.1)
            except asyncio.TimeoutError:
                process_exited = False
            else:
                process_exited = True

        stdout = await _read_stream(process.stdout)
        stderr = await _read_stream(process.stderr)
        if process_exited:
            raise AssertionError(
                "ACP agent process exited before initialization completed. "
                f"returncode={process.returncode} stdout={stdout!r} stderr={stderr!r}"
            ) from exc
        raise AssertionError(
            f"Timed out waiting for ACP agent initialization. stdout={stdout!r} stderr={stderr!r}"
        ) from exc
