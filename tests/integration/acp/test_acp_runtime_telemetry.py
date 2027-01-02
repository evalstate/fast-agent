"""
Integration tests for ACP runtime telemetry.

Tests that ACP runtime operations (execute, read_text_file, write_text_file)
trigger tool call notifications via the Tool Calling and Workflow Telemetry system.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from acp.schema import TextContentBlock, ToolCallProgress, ToolCallStart

from tests.support.acp_helpers import (
    get_session_id as _get_session_id,
)
from tests.support.acp_helpers import (
    get_stop_reason as _get_stop_reason,
)

TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.append(str(TEST_DIR))


if TYPE_CHECKING:
    from acp.client.connection import ClientSideConnection
    from acp.schema import InitializeResponse
    from test_client import TestClient

pytestmark = pytest.mark.asyncio(loop_scope="module")


def _assert_tool_lifecycle(
    client: TestClient,
    tool_name: str,
    *,
    expected_status: str,
    index: int = 0,
    executed: bool = True,
) -> str:
    updates = [n["update"] for n in client.notifications]
    starts = [update for update in updates if isinstance(update, ToolCallStart)]
    assert len(starts) == len(client.permission_requests) == index + 1
    start = starts[index]
    permission = client.permission_requests[index]
    call_id = start.tool_call_id
    assert tool_name in start.title and tool_name in (permission.title or "")
    assert call_id and call_id != "pending"
    assert permission.tool_call_id == call_id
    assert permission.status == start.status == "pending"

    call_updates = [
        update
        for update in updates
        if isinstance(update, ToolCallProgress) and update.tool_call_id == call_id
    ]
    assert call_updates[-1].status == expected_status
    assert [update.status for update in call_updates if update.status is not None] == (
        ["in_progress", expected_status] if executed else [expected_status]
    )
    assert {update.tool_call_id for update in updates if isinstance(update, ToolCallProgress)} == {
        start.tool_call_id for start in starts
    }
    return call_id


async def _call_tool(
    connection: ClientSideConnection, session_id: str, name: str, payload: dict[str, str]
) -> None:
    response = await connection.prompt(
        session_id=session_id,
        prompt=[TextContentBlock(text=f"***CALL_TOOL {name} {json.dumps(payload)}")],
    )
    # The terminal update must be delivered before the turn reply.
    assert _get_stop_reason(response) == "end_turn"


@pytest.mark.integration
async def test_acp_terminal_runtime_telemetry(
    acp_runtime_telemetry_shell: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> None:
    connection, client, init_response = acp_runtime_telemetry_shell
    assert init_response.protocol_version == 1
    session_id = _get_session_id(await connection.new_session(mcp_servers=[], cwd=str(TEST_DIR)))

    ids = set()
    for index, command in enumerate(("echo first", "echo second")):
        client.queue_permission_selected("allow_once")
        await _call_tool(connection, session_id, "execute", {"command": command})
        ids.add(_assert_tool_lifecycle(client, "execute", expected_status="completed", index=index))
        assert (client.permission_requests[index].raw_input or {}).get("command") == command
    assert len(ids) == 2


@pytest.mark.integration
@pytest.mark.parametrize("read_fails", [False, True])
async def test_acp_filesystem_read_runtime_telemetry(
    acp_runtime_telemetry: tuple[ClientSideConnection, TestClient, InitializeResponse],
    read_fails: bool,
) -> None:
    connection, client, _ = acp_runtime_telemetry
    session_id = _get_session_id(await connection.new_session(mcp_servers=[], cwd=str(TEST_DIR)))
    test_path = "/test/sample.txt"
    client.files[test_path] = "Hello from test file!"
    client.queue_permission_selected("allow_once")

    if read_fails:
        client.file_read_errors.add(test_path)

    await _call_tool(connection, session_id, "read_text_file", {"path": test_path})

    status = "failed" if read_fails else "completed"
    _assert_tool_lifecycle(client, "read_text_file", expected_status=status)
    assert client.file_reads == [test_path]
    assert [location.path for location in client.permission_requests[0].locations or []] == [
        test_path
    ]


@pytest.mark.integration
@pytest.mark.parametrize("decision", ["allow_once", "reject_once", "cancelled"])
async def test_acp_filesystem_write_runtime_telemetry(
    acp_runtime_telemetry: tuple[ClientSideConnection, TestClient, InitializeResponse],
    decision: str,
) -> None:
    connection, client, _ = acp_runtime_telemetry
    session_id = _get_session_id(await connection.new_session(mcp_servers=[], cwd=str(TEST_DIR)))
    test_path = "/test/output.txt"
    test_content = "Test content from tool call"
    if decision == "cancelled":
        client.queue_permission_cancelled()
    else:
        client.queue_permission_selected(decision)

    await _call_tool(
        connection, session_id, "write_text_file", {"path": test_path, "content": test_content}
    )

    if decision == "allow_once":
        _assert_tool_lifecycle(client, "write_text_file", expected_status="completed")
        assert client.file_writes == [(test_path, test_content)]
    else:
        _assert_tool_lifecycle(client, "write_text_file", expected_status="failed", executed=False)
        assert client.file_writes == client.file_reads == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("command", "expected_status"), [("printf acp-stream", "completed"), ("exit 7", "failed")]
)
async def test_acp_streaming_native_shell_telemetry(
    acp_streaming_native_shell: tuple[ClientSideConnection, TestClient, InitializeResponse],
    tmp_path: Path,
    command: str,
    expected_status: str,
) -> None:
    connection, client, _ = acp_streaming_native_shell
    session_id = _get_session_id(await connection.new_session(mcp_servers=[], cwd=str(tmp_path)))
    client.queue_permission_selected("allow_once")

    await _call_tool(connection, session_id, "bash", {"command": command})

    _assert_tool_lifecycle(client, "bash", expected_status=expected_status)
    assert (client.permission_requests[0].raw_input or {}).get("command") == command
