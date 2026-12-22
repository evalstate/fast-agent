"""ATIF records model-facing transformations separately from execution receipts."""

from __future__ import annotations

import json
from base64 import b64encode
from hashlib import sha256
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import atif
import pytest
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
)

from fast_agent import trace
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_decorator import LlmDecorator
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import Settings, ShellSettings
from fast_agent.constants import FAST_AGENT_TOOL_MEDIA_MESSAGE
from fast_agent.context import Context
from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.mcp.prompt import Prompt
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
    records = _records(output)
    (transform,) = _transforms(records)
    assert transform["stage"] == "capability"
    assert transform["media_version"] == 1
    assert transform["reason"] == "unsupported_content"
    assert transform["removed_counts"] == {"vision": 1, "document": 1}
    image, link = transform["decisions"]
    assert (image["ordinal"], link["ordinal"]) == (1, 2)
    assert image["source"] == link["source"] == "user"
    assert image["action"] == link["action"] == "omitted"
    assert image["reason"] == link["reason"] == "unsupported_content"
    assert image["before"] == _inline_before("image/png", b"media")
    assert link["before"] == {"source_kind": "url"}
    (user_step,) = [
        step
        for row in records
        if (step := row.get("event", {}).get("step")) and step["source"] == "user"
    ]
    native_image = user_step["content"][1]
    assert image["occurrence_id"] == native_image["extensions"]["ai.fast-agent"]["occurrence_id"]
    assert native_image["source"]["digest"] == image["before"]["source"]["digest"]
    assert "file:///private.pdf" not in json.dumps(transform)
    assert "bWVkaWE=" not in json.dumps(transform)
    assert len(message.content) == 3


def _inline_before(media_type: str, payload: bytes) -> dict[str, object]:
    digest = sha256(payload).hexdigest()
    return {
        "source_kind": "inline",
        "source": {
            "media_type": media_type,
            "digest": f"urn:sha256:{digest}",
            "size_bytes": len(payload),
        },
        "sha256": digest,
        "retention": "digest_only",
    }


async def test_capability_decisions_do_not_describe_excluded_tool_errors(tmp_path: Path) -> None:
    agent = LlmDecorator(AgentConfig("text-only", model="passthrough"))
    await agent.attach_llm(lambda agent, **kwargs: PassthroughLLM(name=agent.name, **kwargs))
    excluded = b"private tool diagnostic"
    audio = b"recorded audio"
    message = PromptMessageExtended(
        role="user",
        content=[],
        tool_results={
            "private-call-id": CallToolResult(
                is_error=True,
                content=[
                    ImageContent(
                        type="image", mime_type="image/png", data=b64encode(excluded).decode()
                    ),
                ],
            ),
            "public-call-id": CallToolResult(
                content=[
                    AudioContent(
                        type="audio",
                        mime_type="audio/wav;rate=16000",
                        data=b64encode(audio).decode(),
                    ),
                    EmbeddedResource(
                        type="resource",
                        resource=BlobResourceContents(
                            uri="file:///private-video.mp4",
                            mime_type="video/mp4",
                            blob="malformed!",
                        ),
                    ),
                ],
            ),
        },
    )
    output = tmp_path / "run.atif.jsonl"

    staged = PromptMessageExtended(
        role="user",
        content=[ImageContent(data=b64encode(excluded).decode(), mime_type="image/png")],
        channels={FAST_AGENT_TOOL_MEDIA_MESSAGE: [text_content("Tool continuation")]},
    )
    async with trace.capture_run(output, exclude_tool_errors=True):
        await agent.generate([message, staged])

    (transform,) = _transforms(_records(output))
    assert transform["removed_counts"] == {"audio": 1, "video": 1}
    audio_decision, video_decision = transform["decisions"]
    assert (audio_decision["ordinal"], video_decision["ordinal"]) == (0, 1)
    assert audio_decision["source"] == video_decision["source"] == "tool"
    assert audio_decision["tool_result_index"] == video_decision["tool_result_index"] == 1
    assert audio_decision["placeholder"] == 0
    assert "placeholder" not in video_decision
    assert audio_decision["before"] == _inline_before("audio/wav", audio)
    assert video_decision["before"] == {"source_kind": "inline"}
    serialized = json.dumps(transform)
    assert "private-video.mp4" not in serialized
    assert "malformed!" not in serialized
    assert "private-call-id" not in serialized
    assert sha256(excluded).hexdigest() not in serialized


@pytest.mark.parametrize("shared", [True, False])
async def test_filtered_message_cannot_reuse_stale_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared: bool
) -> None:
    agent = LlmDecorator(AgentConfig("image-only", model="passthrough"))
    monkeypatch.setattr(
        agent, "_block_supported", lambda block, *_: isinstance(block, ImageContent)
    )
    raw = b"image"
    image = ImageContent(data=b64encode(raw).decode(), mime_type="image/png")
    message = Prompt.user(
        AudioContent(data="YWJj", mime_type="audio/wav"),
        image,
        image if shared else image.model_copy(),
    )
    output = tmp_path / "filtered.atif.jsonl"
    async with trace.capture_run(output):
        trace.input_message(message)
        filtered, _ = agent._sanitize_message_for_llm(message)
        assert len(filtered.content) == 2
        with UsageAccumulator().capture_request("mock") as request:
            trace.model_request(system_instructions=None, history=[filtered])
            request.begin_attempt()
            trace.note(
                "model.input_transform",
                stage="provider",
                decisions=[{"slot": i, "sha256": sha256(raw).hexdigest()} for i in range(2)],
            )
            trace.model_returned(Prompt.assistant("OK"), response_id=request.response_id)

    records = _records(output)
    step = next(row["event"]["step"] for row in records if "step" in row.get("event", {}))
    images = [p["extensions"]["ai.fast-agent"]["occurrence_id"] for p in step["content"][1:]]
    assert images[0] != images[1]
    (note,) = _transforms(records)
    ids = [decision.get("occurrence_id") for decision in note["decisions"]]
    assert ids == ([None, None] if shared else images)
    assert note["occurrence_coverage"] == ("partial" if shared else "complete")
