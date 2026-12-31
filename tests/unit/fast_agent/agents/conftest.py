"""Offline tool result fixtures: real tool planning, spool reads and model-facing results."""

from __future__ import annotations

import os
import time
import wave
from base64 import b64encode
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
)
from PIL import Image

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import Settings, ShellSettings
from fast_agent.context import Context
from fast_agent.types import PromptMessageExtended

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mcp_types import CallToolResult

    from fast_agent.agents.mcp_tool_planning import PlannedMcpToolCall
    from fast_agent.interfaces import FastAgentLLMProtocol


@pytest.fixture
def media_blocks() -> list[ContentBlock]:
    """Distinct, valid payloads, generated locally without external files."""

    def render(fmt: str, color: str) -> str:
        buf = BytesIO()
        Image.new("RGB", (16, 16), color).save(buf, format=fmt)
        return b64encode(buf.getvalue()).decode("ascii")

    audio = BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(8000)
        wav.writeframes(bytes(range(256)) * 4)

    return [
        ImageContent(type="image", mime_type="image/png", data=render("PNG", "blue")),
        ImageContent(type="image", mime_type="image/jpeg", data=render("JPEG", "orange")),
        EmbeddedResource(
            type="resource",
            resource=BlobResourceContents(
                uri="file:///chart.pdf", mime_type="application/pdf", blob=render("PDF", "green")
            ),
        ),
        AudioContent(
            type="audio", mime_type="audio/wav", data=b64encode(audio.getvalue()).decode("ascii")
        ),
    ]


class ProcessAgent(McpAgent):
    """Substitute only the process supervisor and record attempted generic retention."""

    budget = 16_000
    retain_calls = 0
    _seq = 0
    _pid: str = ""

    def _model_tool_output_byte_limit(self, llm: FastAgentLLMProtocol | None = None) -> int:
        return self.budget

    async def _retain_full_tool_result(
        self, call: PlannedMcpToolCall, result: CallToolResult
    ) -> str | None:
        self.retain_calls += 1
        return None

    def seed(
        self, blob: bytes, launch: int = 16_000, budget: int = 16_000, running: bool = False
    ) -> str:
        runtime = self.shell_runtime
        assert runtime is not None
        self.budget = budget
        runtime.set_output_byte_limit(budget)
        bridge = runtime._durable_bridge
        store = bridge.store
        assert store is not None
        base = store.create(
            command="synthetic", shell=Path("/bin/sh"), cwd=store.root, output_byte_limit=launch
        )
        self._pid = base.spec.process_id
        (store.directory(self._pid) / "output.log").write_bytes(blob)
        now = time.time()
        snapshot = replace(
            base,
            status=replace(
                base.status,
                state="running" if running else "exited",
                exit_code=None if running else 0,
                started_at=now - 1,
                updated_at=now,
            ),
            stdout_bytes=len(blob),
            output_bytes=len(blob),
            stdout_total_bytes=len(blob),
            output_total_bytes=len(blob),
        )
        self.patch.setattr(store, "get", lambda process_id: snapshot)
        bridge.register(snapshot)
        return self._pid

    patch: pytest.MonkeyPatch

    async def call(self, action: str, **kwargs: object) -> CallToolResult:
        self._seq += 1
        key = f"process-test-{self._seq}"
        if action != "list":
            kwargs.setdefault("process_id", self._pid)
        request = CallToolRequest(
            params=CallToolRequestParams(name="process", arguments={"action": action, **kwargs})
        )
        response = await self.run_tools(
            PromptMessageExtended(role="assistant", content=[], tool_calls={key: request})
        )
        assert response.tool_results is not None
        return response.tool_results[key]


@pytest_asyncio.fixture
async def process_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[ProcessAgent]:
    if os.name != "posix":
        pytest.skip("durable process storage requires POSIX")
    settings = Settings(
        home=str(tmp_path / "home"),
        shell_execution=ShellSettings(
            tool_profile="minimal_process",
            show_bash=False,
        ),
    )
    agent = ProcessAgent(
        config=AgentConfig(name="probe", instruction="test", servers=[], shell=True, cwd=tmp_path),
        context=Context(config=settings, ptc_enabled=False),
    )
    agent.patch = monkeypatch
    try:
        yield agent
    finally:
        await agent.shutdown()
