from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from acp.schema import ClientCapabilities, FileSystemCapabilities, Implementation, TextContentBlock
from acp.stdio import spawn_agent_process

from fast_agent.session.journal import application, local
from tests.support.acp_helpers import (
    get_session_update_type as _get_session_update_type,
)
from tests.support.acp_helpers import (
    get_stop_reason as _get_stop_reason,
)

TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.append(str(TEST_DIR))

from test_client import TestClient  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from acp.client.connection import ClientSideConnection

CONFIG_PATH = TEST_DIR / "fastagent.config.yaml"

pytestmark = pytest.mark.asyncio(loop_scope="module")


def _write_card(path: Path, instruction: str) -> None:
    content = f"name: reload-test\ndefault: true\ninstruction: |\n  {instruction}\n"
    path.write_text(content, encoding="utf-8")


def _get_update_text(update: Any) -> str | None:
    if hasattr(update, "content"):
        content = update.content
    elif isinstance(update, dict):
        content = update.get("content")
    else:
        content = None
    if not content:
        return None
    return getattr(content, "text", None)


async def _wait_for_message_text(
    client: TestClient,
    session_id: str,
    needle: str,
    *,
    start_index: int = 0,
    timeout: float = 2.0,
) -> str:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        for notification in client.notifications[start_index:]:
            if notification["session_id"] != session_id:
                continue
            update = notification["update"]
            if _get_session_update_type(update) != "agent_message_chunk":
                continue
            text = _get_update_text(update)
            if text and needle in text:
                return text
        await asyncio.sleep(0.05)
    raise AssertionError(f"Expected message containing {needle!r}")


async def _expect_response(
    connection: ClientSideConnection,
    client: TestClient,
    session_id: str,
    command: str,
    expected: str,
) -> None:
    start_index = len(client.notifications)
    response = await connection.prompt(
        session_id=session_id, prompt=[TextContentBlock(text=command)]
    )
    assert _get_stop_reason(response) == "end_turn"
    await _wait_for_message_text(client, session_id, expected, start_index=start_index)


@pytest.fixture
def card_path(tmp_path: Path) -> Path:
    path = tmp_path / "cards" / "reload_agent.yaml"
    path.parent.mkdir()
    _write_card(path, "You are a helpful assistant.")
    return path


@asynccontextmanager
async def _serve_cards(
    tmp_path: Path, card_path: Path, *, reload: bool = True
) -> AsyncGenerator[tuple[ClientSideConnection, TestClient]]:
    client = TestClient()
    cmd = [
        sys.executable,
        "-m",
        "fast_agent.cli",
        "serve",
        "--config-path",
        str(CONFIG_PATH),
        "--transport",
        "acp",
        "--model",
        "passthrough",
        "--name",
        "fast-agent-acp-reload-test",
        "--card",
        str(card_path.parent),
        "--home",
        str(tmp_path / "home"),
    ]

    if reload:
        cmd.append("--reload")

    async with spawn_agent_process(lambda _: client, *cmd, cwd=tmp_path) as (
        connection,
        _process,
    ):
        await connection.initialize(
            protocol_version=1,
            client_capabilities=ClientCapabilities(
                fs=FileSystemCapabilities(read_text_file=True, write_text_file=True),
                terminal=False,
            ),
            client_info=Implementation(name="pytest-client", version="0.0.1"),
        )

        yield connection, client


def _transcript_object(tmp_path: Path, address: str) -> Path:
    session_id = address.split("/")[2]
    journal = local.read_session(tmp_path / "home", session_id)
    ref = journal.view.agents["reload-test"].head().root.messages[0]
    return journal.path / "objects" / ref.digest


@pytest.mark.integration
@pytest.mark.parametrize("corrupt_history", [False, True])
async def test_acp_reload_agent_cards(
    tmp_path: Path, card_path: Path, corrupt_history: bool
) -> None:
    async with _serve_cards(tmp_path, card_path) as (connection, client):
        session_id = (await connection.new_session(mcp_servers=[], cwd=str(tmp_path))).session_id
        await _expect_response(
            connection, client, session_id, "/reload", "No AgentCard changes detected."
        )

        original = "A turn to keep across reload"
        await connection.prompt(session_id=session_id, prompt=[TextContentBlock(text=original)])
        if corrupt_history:
            transcript = _transcript_object(tmp_path, session_id)
            saved_transcript = transcript.read_bytes()
            transcript.write_bytes(b"damaged transcript")

        _write_card(card_path, "You are a reloaded assistant.")
        await _expect_response(
            connection,
            client,
            session_id,
            "/reload",
            "Reload failed:" if corrupt_history else "AgentCards reloaded.",
        )

        if corrupt_history:
            await _expect_response(
                connection, client, session_id, "/status system", "You are a helpful assistant."
            )
            # Repair only the checkpoint: the first attempt already consumed the card edit.
            transcript.write_bytes(saved_transcript)
            await _expect_response(
                connection, client, session_id, "/reload", "AgentCards reloaded."
            )

        await _expect_response(
            connection, client, session_id, "/status system", "You are a reloaded assistant."
        )
        await _expect_response(
            connection, client, session_id, "/reload", "No AgentCard changes detected."
        )

        after_reload = "Another turn after reload"
        await connection.prompt(session_id=session_id, prompt=[TextContentBlock(text=after_reload)])

    session_dir = tmp_path / "home" / "sessions-v9" / session_id.split("/")[2]
    turns = [m.first_text() for m in application.read_messages(session_dir, "reload-test")]
    assert original in turns and after_reload in turns


@pytest.mark.integration
async def test_acp_reload_catches_up_each_live_session(tmp_path: Path, card_path: Path) -> None:
    async with _serve_cards(tmp_path, card_path) as (connection, client):
        first = (await connection.new_session(mcp_servers=[], cwd=str(tmp_path))).session_id
        second = (await connection.new_session(mcp_servers=[], cwd=str(tmp_path))).session_id
        _write_card(card_path, "You are a reloaded assistant.")

        await _expect_response(connection, client, first, "/reload", "AgentCards reloaded.")
        await _expect_response(
            connection, client, second, "/status system", "You are a helpful assistant."
        )
        await _expect_response(connection, client, second, "/reload", "AgentCards reloaded.")

        for session_id in (first, second):
            await _expect_response(
                connection, client, session_id, "/status system", "You are a reloaded assistant."
            )
            await _expect_response(
                connection, client, session_id, "/reload", "No AgentCard changes detected."
            )


@pytest.mark.integration
async def test_acp_agent_tool_changes_retry_after_failed_replacement(
    tmp_path: Path, card_path: Path
) -> None:
    (card_path.parent / "tool.yaml").write_text(
        "name: helper\ninstruction: Help the parent agent.\n", encoding="utf-8"
    )
    async with _serve_cards(tmp_path, card_path, reload=False) as (connection, client):
        session_id = (await connection.new_session(mcp_servers=[], cwd=str(tmp_path))).session_id
        await connection.prompt(
            session_id=session_id, prompt=[TextContentBlock(text="Save a checkpoint")]
        )
        transcript = _transcript_object(tmp_path, session_id)
        saved_transcript = transcript.read_bytes()
        tools_query = "/tools agent__helper"
        absent = "Tool not found: agent__helper"
        present = "in retained history."

        for action, failure, no_change, old_state, new_state in (
            ("add", "attach", "attached", absent, present),
            ("remove", "detach", "detached", present, absent),
        ):
            command = f"/agent tool {action} helper"
            transcript.write_bytes(b"damaged transcript")
            await _expect_response(
                connection, client, session_id, command, f"Agent tool {failure} failed:"
            )
            await _expect_response(connection, client, session_id, tools_query, old_state)

            transcript.write_bytes(saved_transcript)
            # The mutation is already in the registry; the retry still has to apply it locally.
            await _expect_response(
                connection, client, session_id, command, f"No agent tools {no_change}."
            )
            await _expect_response(connection, client, session_id, tools_query, new_state)
