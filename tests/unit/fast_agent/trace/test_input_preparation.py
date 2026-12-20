"""ATIF records model-facing transformations separately from execution receipts."""

from __future__ import annotations

import json
from base64 import b64encode
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import atif
import pytest
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ImageContent,
    ResourceLink,
    TextContent,
)

from fast_agent import trace
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_decorator import LlmDecorator
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import Settings, ShellSettings
from fast_agent.context import Context
from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.tool_result_metadata import ProcessPreviewResult
from fast_agent.tools.local_shell_executor import LocalEnvironment
from fast_agent.trace.writer import journal_path
from fast_agent.types import PromptMessageExtended, text_content

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_BYTE_LIMIT = 200


def _agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> McpAgent:
    agent = McpAgent(
        AgentConfig("tools", servers=[], skills=[], shell=True, cwd=tmp_path),
        context=Context(
            config=Settings(
                home=str(tmp_path / "home"),
                shell_execution=ShellSettings(tool_profile="minimal_process"),
            )
        ),
        shell_environment=LocalEnvironment(logger=get_logger(__name__), working_directory=tmp_path),
        **kwargs,
    )
    monkeypatch.setattr(agent, "_model_tool_output_byte_limit", lambda: _BYTE_LIMIT)
    return agent


async def _run_tool(
    agent: McpAgent, output: Path, name: str, arguments: dict[str, Any] | None = None
) -> CallToolResult:
    request = PromptMessageExtended(
        role="assistant",
        content=[],
        tool_calls={
            "call-1": CallToolRequest(
                params=CallToolRequestParams(name=name, arguments=arguments or {})
            )
        },
    )
    try:
        async with trace.capture_run(output):
            trace.model_returned(request)
            response = await agent.run_tools(request)
    finally:
        await agent.shutdown()
    assert response.tool_results is not None
    return response.tool_results["call-1"]


def _records(output: Path) -> list[dict[str, Any]]:
    events = journal_path(output)
    assert not atif.validate(events, format="v2_events")
    assert not atif.validate(output, format="v2_trajectories")
    return [json.loads(line) for line in events.read_bytes().splitlines()]


def _transforms(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    envelope = {"kind", "version", "timestamp", "session_id", "trajectory_id"}
    return [
        {key: value for key, value in data.items() if key not in envelope}
        for row in records
        if row["type"] == "extension"
        and (data := row["extension"]["data"])["kind"] == "model.input_transform"
    ]


async def test_generic_truncation_counts_canonical_text_not_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def lookup() -> str:
        return "unused: substitute the tool result at the dispatch boundary"

    payload = {"payload": "é" * 150 + "original-only" + "界" * 150}
    image = ImageContent(type="image", mime_type="image/png", data=b64encode(b"media").decode())
    link = ResourceLink(
        name="linked image", uri="https://example.test/private.png", mime_type="image/png"
    )
    original = CallToolResult(
        content=[text_content("not canonical"), image, link], structured_content=payload
    )
    agent = _agent(tmp_path, monkeypatch, tools=[lookup])
    monkeypatch.setattr(agent, "call_tool", AsyncMock(return_value=original))
    output = tmp_path / "run.atif.jsonl"

    prepared = await _run_tool(agent, output, "lookup")

    preview, *media = prepared.content
    assert isinstance(preview, TextContent)
    assert "original-only" not in preview.text
    assert media == [image, link]
    records = _records(output)
    assert _transforms(records) == [
        {
            "stage": "tool_result",
            "call_id": "call-1",
            "reason": "text_truncation",
            "before_bytes": len(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            ),
            "after_bytes": len(preview.text.encode()),
            "recovery_kind": "retained_result",
        },
    ]
    receipt = next(
        action["output"]
        for row in records
        if (action := row.get("event", {}).get("action")) and "output" in action
    )
    assert {"type": "data", "data": payload} in receipt


async def test_file_paging_reports_line_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = "é" * 30 + "\n"
    raw *= 12
    (tmp_path / "file.txt").write_text(raw, encoding="utf-8")
    output = tmp_path / "run.atif.jsonl"

    prepared = await _run_tool(
        _agent(tmp_path, monkeypatch), output, "read_text_file", {"path": "file.txt"}
    )

    (preview,) = prepared.content
    assert isinstance(preview, TextContent)
    assert "Continue with line=4" in preview.text
    assert _transforms(_records(output)) == [
        {
            "stage": "tool_result",
            "call_id": "call-1",
            "reason": "file_paging",
            "before_bytes": len(raw.encode()),
            "after_bytes": len(preview.text.encode()),
            "recovery_kind": "file_line",
        },
    ]


async def test_already_budgeted_process_is_not_generic_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = ProcessPreviewResult(content=[text_content("x" * (_BYTE_LIMIT + 1))])
    agent = _agent(tmp_path, monkeypatch)
    monkeypatch.setattr(agent, "call_tool", AsyncMock(return_value=original))
    output = tmp_path / "run.atif.jsonl"

    prepared = await _run_tool(agent, output, "process", {"action": "list"})

    assert prepared.content == original.content
    assert not _transforms(_records(output))


async def test_capability_removal_is_not_noted_during_speculative_sanitization(
    tmp_path: Path,
) -> None:
    agent = LlmDecorator(AgentConfig("text-only", model="passthrough"))
    await agent.attach_llm(lambda agent, **kwargs: PassthroughLLM(name=agent.name, **kwargs))
    message = PromptMessageExtended(
        role="user",
        content=[
            text_content("keep"),
            ImageContent(type="image", mime_type="image/png", data="bWVkaWE="),
            ResourceLink(name="private", uri="file:///private.pdf", mime_type="application/pdf"),
        ],
    )
    output = tmp_path / "run.atif.jsonl"

    async with trace.capture_run(output):
        _, summary = agent._sanitize_messages_for_llm([message])
        assert summary is not None
        response = await agent.generate(message)

    assert response.first_text() == "keep"
    assert _transforms(_records(output)) == [
        {
            "stage": "capability",
            "reason": "unsupported_content",
            "removed_counts": {"vision": 1, "document": 1},
        },
    ]
