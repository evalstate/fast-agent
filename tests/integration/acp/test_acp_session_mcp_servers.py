from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from acp.schema import McpServerStdio, TextContentBlock

from fast_agent.mcp.common import create_namespaced_name
from tests.support.acp_helpers import (
    get_session_update_type as _get_session_update_type,
)
from tests.support.acp_helpers import (
    get_stop_reason as _get_stop_reason,
)

TEST_DIR = Path(__file__).parent
PROGRESS_SERVER_PATH = (TEST_DIR.parent / "api" / "mcp_progress_server.py").resolve()

if TYPE_CHECKING:
    from acp.client.connection import ClientSideConnection
    from acp.schema import InitializeResponse, StopReason
    from test_client import TestClient

pytestmark = pytest.mark.asyncio(loop_scope="module")

END_TURN: StopReason = "end_turn"


async def _wait_for_agent_message(
    client: TestClient,
    session_id: str,
    *,
    timeout: float = 4.0,
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if any(
            notification
            for notification in client.notifications
            if notification["session_id"] == session_id
            and _get_session_update_type(notification["update"]) == "agent_message_chunk"
        ):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("Expected an ACP agent_message_chunk update")


@pytest.mark.integration
async def test_acp_session_new_attaches_client_supplied_mcp_servers(
    acp_permissions_no_perms: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> None:
    connection, client, _init_response = acp_permissions_no_perms

    server_name = "session_progress"
    session_response = await connection.new_session(
        cwd=str(TEST_DIR),
        mcp_servers=[
            McpServerStdio(
                name=server_name,
                command=sys.executable,
                args=[str(PROGRESS_SERVER_PATH)],
                env=[],
            )
        ],
    )
    session_id = session_response.session_id

    tool_name = create_namespaced_name(server_name, "progress_task")
    prompt_response = await connection.prompt(
        session_id=session_id,
        prompt=[TextContentBlock(text=f'***CALL_TOOL {tool_name} {{"steps": 1}}')],
    )

    assert _get_stop_reason(prompt_response) == END_TURN

    await _wait_for_agent_message(client, session_id)

    tool_updates = [
        notification["update"]
        for notification in client.notifications
        if notification["session_id"] == session_id
        and _get_session_update_type(notification["update"]) in {"tool_call", "tool_call_update"}
    ]

    assert tool_updates
    assert any(server_name in str(getattr(update, "title", "")) for update in tool_updates)
    assert tool_updates[-1].status == "completed"
    assert str(getattr(tool_updates[-1], "raw_output", "")).startswith(
        "Successfully completed 1 steps"
    )


@pytest.mark.integration
async def test_detached_session_server_remains_available_to_mcp_commands(
    acp_permissions_no_perms: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> None:
    connection, client, _ = acp_permissions_no_perms
    server = McpServerStdio(
        name="sessiononly", command=sys.executable, args=[str(PROGRESS_SERVER_PATH)], env=[]
    )
    session = await connection.new_session(cwd=str(TEST_DIR), mcp_servers=[server])

    async def command(text: str, *, session_id: str = session.session_id) -> str:
        client.notifications.clear()
        reply = await connection.prompt(session_id=session_id, prompt=[TextContentBlock(text=text)])
        assert _get_stop_reason(reply) == END_TURN
        await _wait_for_agent_message(client, session_id)
        return "".join(
            note["update"].content.text
            for note in client.notifications
            if note["session_id"] == session_id
            and _get_session_update_type(note["update"]) == "agent_message_chunk"
        )

    other = await connection.new_session(cwd=str(TEST_DIR), mcp_servers=[])
    assert "sessiononly" not in await command("/mcp list", session_id=other.session_id)
    await command("/mcp attach sessiononly", session_id=other.session_id)
    assert "sessiononly" not in await command("/mcp list", session_id=other.session_id)
    assert "Disconnected MCP server" in await command("/mcp disconnect sessiononly")
    assert "Configured but detached: sessiononly" in await command("/mcp list")
    assert "/mcp attach sessiononly" in await command("/mcp reconnect sessiononly")
    assert "sessiononly attached" in await command("/mcp attach sessiononly")
    listed = await command("/mcp list")
    assert "sessiononly" in next(line for line in listed.splitlines() if "Attached MCP" in line)
