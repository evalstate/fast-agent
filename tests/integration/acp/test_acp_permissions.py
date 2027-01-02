"""
Integration tests for ACP tool call permissions.

Tests that permission requests are sent and handled correctly
according to the ACP protocol.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from acp.schema import AgentMessageChunk, McpServerStdio, TextContentBlock
from acp.stdio import spawn_agent_process

from fast_agent.mcp.common import create_namespaced_name
from tests.support.acp_helpers import (
    get_session_id as _get_session_id,
)
from tests.support.acp_helpers import (
    get_stop_reason as _get_stop_reason,
)
from tests.support.acp_helpers import (
    wait_for_notifications as _wait_for_notifications,
)

TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.append(str(TEST_DIR))


from test_client import TestClient  # noqa: E402

if TYPE_CHECKING:
    from acp.client.connection import ClientSideConnection
    from acp.schema import InitializeResponse, StopReason

pytestmark = pytest.mark.asyncio(loop_scope="module")

END_TURN: StopReason = "end_turn"


def _tool_executed_successfully(client: TestClient) -> bool:
    """Check if tool executed successfully by examining notifications.

    Look for a tool_call_update notification with status 'completed'.
    """
    for n in client.notifications:
        update = n["update"]
        if hasattr(update, "sessionUpdate") and update.sessionUpdate == "tool_call_update":
            if hasattr(update, "status") and update.status == "completed":
                return True
    return False


@pytest.mark.integration
async def test_permission_request_sent_when_tool_called(
    acp_permissions: tuple[ClientSideConnection, TestClient, InitializeResponse, Path],
) -> None:
    """Test that a permission request is sent when a tool is called."""
    connection, client, _init_response, _home = acp_permissions
    # Queue a rejection so the tool doesn't actually execute
    client.queue_permission_cancelled()

    # Create session
    session_response = await connection.new_session(mcp_servers=[], cwd=str(TEST_DIR))
    session_id = _get_session_id(session_response)

    # Send a prompt that will trigger a tool call
    tool_name = create_namespaced_name("progress_test", "progress_task")
    prompt_text = f'***CALL_TOOL {tool_name} {{"steps": 1}}'
    prompt_response = await connection.prompt(
        session_id=session_id, prompt=[TextContentBlock(text=prompt_text)]
    )

    # The tool should have been denied (permission cancelled)
    assert _get_stop_reason(prompt_response) == END_TURN

    # Wait for notifications to be received
    await _wait_for_notifications(client, count=2, timeout=3.0)

    # Tool should not have executed successfully (permission was cancelled)
    assert not _tool_executed_successfully(client), (
        "Tool should not have executed when permission cancelled"
    )


@pytest.mark.integration
async def test_allow_once_permits_execution_without_persistence(
    acp_permissions: tuple[ClientSideConnection, TestClient, InitializeResponse, Path],
) -> None:
    """Test that allow_once permits execution but doesn't persist."""
    connection, client, _init_response, home = acp_permissions
    # Queue allow_once
    client.queue_permission_selected("allow_once")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create session with temp dir as cwd
        session_response = await connection.new_session(mcp_servers=[], cwd=tmpdir)
        session_id = _get_session_id(session_response)

        # Send a prompt that will trigger a tool call
        tool_name = create_namespaced_name("progress_test", "progress_task")
        prompt_text = f'***CALL_TOOL {tool_name} {{"steps": 1}}'
        prompt_response = await connection.prompt(
            session_id=session_id, prompt=[TextContentBlock(text=prompt_text)]
        )

        # The tool should have executed successfully
        assert _get_stop_reason(prompt_response) == END_TURN

        # Wait for notifications
        await _wait_for_notifications(client, count=3, timeout=3.0)

        # Tool should have executed successfully
        assert _tool_executed_successfully(client), "Tool should have executed with allow_once"

        # No auths.md file should exist (allow_once doesn't persist)
        auths_file = home / "auths.md"
        assert not auths_file.exists()


@pytest.mark.integration
async def test_allow_always_persists(
    acp_permissions: tuple[ClientSideConnection, TestClient, InitializeResponse, Path],
) -> None:
    """Test that allow_always permits execution and persists."""
    connection, client, _init_response, home = acp_permissions
    # Queue allow_always
    client.queue_permission_selected("allow_always")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create session with temp dir as cwd
        session_response = await connection.new_session(mcp_servers=[], cwd=tmpdir)
        session_id = _get_session_id(session_response)

        # Send a prompt that will trigger a tool call
        tool_name = create_namespaced_name("progress_test", "progress_task")
        prompt_text = f'***CALL_TOOL {tool_name} {{"steps": 1}}'
        prompt_response = await connection.prompt(
            session_id=session_id, prompt=[TextContentBlock(text=prompt_text)]
        )

        # The tool should have executed successfully
        assert _get_stop_reason(prompt_response) == END_TURN

        # Wait for notifications
        await _wait_for_notifications(client, count=3, timeout=3.0)

        # Tool should have executed successfully
        assert _tool_executed_successfully(client), "Tool should have executed with allow_always"

        # auths.md file should exist with allow_always
        auths_file = home / "auths.md"
        assert auths_file.exists()
        content = auths_file.read_text()
        assert "allow_always" in content
        assert "progress_task" in content
        assert not (Path(tmpdir) / ".fast-agent" / "auths.md").exists()

        # The same live session must ask again after the configured home is reset.
        await connection.prompt(
            session_id=session_id, prompt=[TextContentBlock(text="/status authreset")]
        )
        assert not auths_file.exists()
        client.reset()
        client.queue_permission_selected("reject_once")
        await connection.prompt(session_id=session_id, prompt=[TextContentBlock(text=prompt_text)])
        assert not client.permission_outcomes
        assert not _tool_executed_successfully(client)


@pytest.mark.integration
async def test_reject_once_blocks_without_persistence(
    acp_permissions: tuple[ClientSideConnection, TestClient, InitializeResponse, Path],
) -> None:
    """Test that reject_once blocks execution but doesn't persist."""
    connection, client, _init_response, home = acp_permissions
    # Queue reject_once
    client.queue_permission_selected("reject_once")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create session with temp dir as cwd
        session_response = await connection.new_session(mcp_servers=[], cwd=tmpdir)
        session_id = _get_session_id(session_response)

        # Send a prompt that will trigger a tool call
        tool_name = create_namespaced_name("progress_test", "progress_task")
        prompt_text = f'***CALL_TOOL {tool_name} {{"steps": 1}}'
        prompt_response = await connection.prompt(
            session_id=session_id, prompt=[TextContentBlock(text=prompt_text)]
        )

        # The tool should have been rejected
        assert _get_stop_reason(prompt_response) == END_TURN

        # Wait for notifications
        await _wait_for_notifications(client, count=2, timeout=3.0)

        # Tool should not have executed successfully
        assert not _tool_executed_successfully(client), (
            "Tool should not have executed with reject_once"
        )

        # No auths.md file should exist (reject_once doesn't persist)
        auths_file = home / "auths.md"
        assert not auths_file.exists()


@pytest.mark.integration
async def test_reject_always_blocks_and_persists(
    acp_permissions: tuple[ClientSideConnection, TestClient, InitializeResponse, Path],
) -> None:
    """Test that reject_always blocks execution and persists."""
    connection, client, _init_response, home = acp_permissions
    # Queue reject_always
    client.queue_permission_selected("reject_always")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create session with temp dir as cwd
        session_response = await connection.new_session(mcp_servers=[], cwd=tmpdir)
        session_id = _get_session_id(session_response)

        # Send a prompt that will trigger a tool call
        tool_name = create_namespaced_name("progress_test", "progress_task")
        prompt_text = f'***CALL_TOOL {tool_name} {{"steps": 1}}'
        prompt_response = await connection.prompt(
            session_id=session_id, prompt=[TextContentBlock(text=prompt_text)]
        )

        # The tool should have been rejected
        assert _get_stop_reason(prompt_response) == END_TURN

        # Wait for notifications
        await _wait_for_notifications(client, count=2, timeout=3.0)

        # Tool should not have executed successfully
        assert not _tool_executed_successfully(client), (
            "Tool should not have executed with reject_always"
        )

        # auths.md file should exist with reject_always
        auths_file = home / "auths.md"
        assert auths_file.exists()
        content = auths_file.read_text()
        assert "reject_always" in content
        assert "progress_task" in content


@pytest.mark.integration
async def test_no_permissions_flag_disables_checks(
    acp_permissions_no_perms: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> None:
    """Test that --no-permissions flag allows all tool executions."""
    connection, client, _init_response = acp_permissions_no_perms
    # Don't queue any permission response - should not be needed

    # Create session
    session_response = await connection.new_session(mcp_servers=[], cwd=str(TEST_DIR))
    session_id = _get_session_id(session_response)

    # Send a prompt that will trigger a tool call
    tool_name = create_namespaced_name("progress_test", "progress_task")
    prompt_text = f'***CALL_TOOL {tool_name} {{"steps": 1}}'
    prompt_response = await connection.prompt(
        session_id=session_id, prompt=[TextContentBlock(text=prompt_text)]
    )

    # The tool should have executed without permission request
    assert _get_stop_reason(prompt_response) == END_TURN

    # Wait for notifications
    await _wait_for_notifications(client, count=3, timeout=3.0)

    # Tool should have executed successfully without needing permission
    assert _tool_executed_successfully(client), (
        "Tool should have executed with --no-permissions flag"
    )


@pytest.mark.integration
@pytest.mark.parametrize("launcher", ["serve", "fast-agent-acp"])
@pytest.mark.parametrize("no_permissions", [False, True])
async def test_no_home_uses_ephemeral_approvals_unless_explicitly_disabled(
    launcher: str,
    no_permissions: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.chdir(workspace)

    # A preexisting workspace grant must not bypass a no-home permission request.
    auths = workspace / ".fast-agent" / "auths.md"
    auths.parent.mkdir()
    saved_grant = (
        "| Server | Tool | Permission |\n"
        "|--------|------|------------|\n"
        "| progress_test | progress_task | allow_always |\n"
    )
    auths.write_text(saved_grant)
    command = (
        ("-m", "fast_agent.cli", "serve", "--transport", "acp")
        if launcher == "serve"
        else ("-c", "from fast_agent.cli.commands.acp import main; main()")
    )
    args = (sys.executable, *command, "--model", "passthrough", "--no-home")
    if no_permissions:
        args += ("--no-permissions",)

    client = TestClient()
    async with spawn_agent_process(lambda _: client, *args) as (connection, _):
        init = await connection.initialize(protocol_version=1)
        assert not init.agent_capabilities or not init.agent_capabilities.load_session
        response = await connection.new_session(
            cwd=str(workspace),
            mcp_servers=[
                McpServerStdio(
                    name="progress_test",
                    command=sys.executable,
                    args=[str(TEST_DIR.parent / "api" / "mcp_progress_server.py")],
                    env=[],
                )
            ],
        )
        session_id = response.session_id

        for status in ("auth", "authreset"):
            client.reset()
            await connection.prompt(
                session_id=session_id, prompt=[TextContentBlock(text=f"/status {status}")]
            )
            status_text = "".join(
                update.content.text
                for note in client.notifications
                if isinstance(update := note["update"], AgentMessageChunk)
                and isinstance(update.content, TextContentBlock)
            )
            expected = "requests are disabled" if no_permissions else "one-time only"
            assert expected in status_text

        tool_name = create_namespaced_name("progress_test", "progress_task")
        tool_prompt = TextContentBlock(text=f'***CALL_TOOL {tool_name} {{"steps": 1}}')
        if no_permissions:
            client.reset()
            await connection.prompt(session_id=session_id, prompt=[tool_prompt])
            assert not client.permission_options
            assert _tool_executed_successfully(client)
        else:
            # Unsupported "Always", legitimate one-time approval, then ask again.
            for option, should_execute in (
                ("allow_always", False),
                ("allow_once", True),
                ("reject_once", False),
            ):
                client.reset()
                client.queue_permission_selected(option)
                await connection.prompt(session_id=session_id, prompt=[tool_prompt])
                assert [
                    [option.option_id for option in options]
                    for options in client.permission_options
                ] == [["allow_once", "reject_once"]]
                assert _tool_executed_successfully(client) is should_execute

    assert auths.read_text() == saved_grant
    assert not list(home.rglob("auths.md"))
    assert not (workspace / ".fast-agent" / "sessions-v9").exists()
