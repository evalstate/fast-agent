from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.constants import FAST_AGENT_USAGE
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageReport,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.session.session_manager import SessionManager


def _exchange(
    input_tokens: int, output_tokens: int, cached_tokens: int, *, reused: bool = False
) -> list[PromptMessageExtended]:
    usage = UsageReport(
        provider_attempts=[
            TurnUsage(
                provider=Provider.OPENAI,
                usage_schema=UsageSchema.OPENAI_RESPONSES,
                model="synthetic",
                prompt=PromptTokenUsage(total=input_tokens, cache_read=cached_tokens),
                completion=CompletionTokenUsage(total=output_tokens),
            )
        ]
    )
    diagnostics = {
        "transport": "websocket",
        "websocket_request_mode": "continuation" if reused else "create",
        "websocket_turn_outcome": "reused" if reused else "fresh",
    }
    return [
        Prompt.user("hi"),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="ok")],
            channels={
                FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(usage.to_payload()))],
                "fast-agent-provider-diagnostics": [
                    TextContent(type="text", text=json.dumps(diagnostics))
                ],
            },
        ),
    ]


@pytest.mark.asyncio
async def test_session_usage_bounce_script_summarizes_recent_sessions(tmp_path: Path) -> None:
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".cdx")
    try:
        first = manager.create_session()
        agent = LlmAgent(AgentConfig("agent", model="passthrough"))
        agent.load_message_history(
            _exchange(2000, 300, 0) + _exchange(18000, 80, 17200, reused=True)
        )
        assert await first.save_history(agent)
        await first.close_cleanly()

        second = manager.create_session()
        agent.load_message_history(_exchange(2500, 450, 0))
        assert await second.save_history(agent)
        await second.close_cleanly()
    finally:
        manager.close()

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/session_usage_bounce.py",
            str(manager.base_dir),
            "--last",
            "2",
            "--top-fields",
            "2",
        ],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
        capture_output=True,
        text=True,
    )

    stdout = completed.stdout
    assert "Session overview" in stdout
    assert "Fresh vs reused websocket effect (averages)" in stdout
    assert "Accounting consistency checks" in stdout
    assert second.session_id in stdout
    assert first.session_id in stdout
    assert stdout.index(second.session_id) < stdout.index(first.session_id)
    assert "reused_cache_hit" in stdout
    assert "0/2" in stdout
    assert "output_tokens" in stdout or "effective_input_tokens" in stdout
