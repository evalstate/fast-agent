from __future__ import annotations

import asyncio
from typing import Any, Protocol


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
