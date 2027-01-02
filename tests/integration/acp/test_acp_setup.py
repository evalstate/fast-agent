"""First launch in an editor with no configured model."""

from __future__ import annotations

import asyncio
import shlex
import sys
from typing import TYPE_CHECKING

import pytest
from acp.exceptions import RequestError
from acp.schema import AgentMessageChunk, McpServerStdio, SystemPrompt, TextContentBlock
from acp.stdio import spawn_agent_process
from test_client import TestClient

if TYPE_CHECKING:
    from pathlib import Path

LAUNCH = (sys.executable, "-c", "from fast_agent.cli.commands.acp import main; main()")


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("model_env", [{}, {"FAST_AGENT_MODEL": "  "}], ids=["unset", "blank"])
async def test_unconfigured_acp_is_local_and_tool_free_until_reconnect(
    tmp_path: Path, model_env: dict[str, str]
) -> None:
    client = TestClient()
    client.queue_permission_selected("allow_once")
    home = tmp_path / ".fast-agent"
    env = {"HOME": str(tmp_path), "FAST_AGENT_HOME": str(home), **model_env}
    # Even an editor that enables shell and supplies an MCP server must not run
    # tools, persist the first draft or start a server in setup mode.
    supplied = McpServerStdio(
        name="canary",
        command=sys.executable,
        args=["-c", "from pathlib import Path; Path('started').touch()"],
        env=[],
    )
    async with spawn_agent_process(
        lambda _: client,
        *LAUNCH,
        "-x",
        "--stdio",
        shlex.join([sys.executable, *supplied.args]),
        cwd=tmp_path,
        env=env,
    ) as (connection, _):
        init = await asyncio.wait_for(connection.initialize(protocol_version=2), timeout=15)
        assert init.protocol_version == 1
        assert not init.auth_methods
        assert init.agent_capabilities and not init.agent_capabilities.load_session
        with pytest.raises(RequestError) as invalid:
            await connection.new_session(
                cwd=str(tmp_path),
                system_prompt=SystemPrompt(mode="append", content=[TextContentBlock(text="test")]),
            )
        assert invalid.value.code == -32602
        session = await connection.new_session(cwd=str(tmp_path), mcp_servers=[supplied])
        draft = '***CALL_TOOL write_text_file {"path":"draft","content":"DUMMY_CONTENT"}'
        result = await connection.prompt(
            session_id=session.session_id, prompt=[TextContentBlock(text=draft)]
        )
        assert result.stop_reason == "end_turn"
        messages = [
            entry["update"].content.text
            for entry in client.notifications
            if isinstance(entry["update"], AgentMessageChunk)
        ]
        assert len(messages) == 1
        assert "No model configured" in messages[0]
        assert "FAST_AGENT_MODEL" in messages[0]
        assert "auth provider login codex" in messages[0]
        assert "DUMMY_CONTENT" not in messages[0]
        assert client.permission_outcomes
        await connection.cancel(session_id=session.session_id)
        with pytest.raises(RequestError) as unsupported:
            await connection.load_session(cwd=str(tmp_path), session_id=session.session_id)
        assert unsupported.value.code == -32601

    assert not (tmp_path / "started").exists()
    assert not (tmp_path / "draft").exists()
    assert not (home / "sessions-v9").exists()

    # Reconnect with a deliberate model choice. Setup must not consume the draft.
    client.reset()
    async with spawn_agent_process(
        lambda _: client, *LAUNCH, cwd=tmp_path, env={**env, "FAST_AGENT_MODEL": "passthrough"}
    ) as (connection, _):
        await connection.initialize(protocol_version=1)
        session = await connection.new_session(cwd=str(tmp_path))
        await connection.prompt(
            session_id=session.session_id, prompt=[TextContentBlock(text="configured")]
        )
        assert any(
            isinstance(entry["update"], AgentMessageChunk)
            and entry["update"].content.text == "configured"
            for entry in client.notifications
        )
