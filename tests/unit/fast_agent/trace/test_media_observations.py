"""Native ATIF distinguishes private media observations from returned content."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import TYPE_CHECKING, Any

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
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.constants import FAST_AGENT_TOOL_MEDIA_MESSAGE
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.model_info import ModelInfo
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.prompt import Prompt
from fast_agent.trace import mapping
from fast_agent.trace.writer import journal_path
from fast_agent.types import LlmStopReason, PromptMessageExtended

if TYPE_CHECKING:
    from pathlib import Path

    from mcp_types import ContentBlock, Tool

    from fast_agent.types import RequestParams

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_PRIVATE_URL = "https://example.invalid/private-image?token=URL_CANARY"
_PRIVATE_PATH = "file:///private/PATH_CANARY"
_PRIVATE_NAME = "FILENAME_CANARY"


def _link() -> ResourceLink:
    return ResourceLink(uri=_PRIVATE_URL, name=_PRIVATE_NAME, mime_type="image/png", size=42)


def _documents(output: Path, *private: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    events = journal_path(output)
    assert not atif.validate(events, format="v2_events")
    assert not atif.validate(output, format="v2_trajectories")

    def read(path: Path) -> list[dict[str, Any]]:
        data = path.read_text()
        for canary in (_PRIVATE_URL, _PRIVATE_PATH, _PRIVATE_NAME, *private):
            assert canary not in data
        return [json.loads(line) for line in data.splitlines()]

    return read(events), read(output)


async def test_omitted_media_is_recorded_on_owning_content_and_output(tmp_path: Path) -> None:
    output = tmp_path / "redactions.atif.jsonl"
    image = ImageContent(
        data="YWJj", mime_type=f"Image/PNG; name={_PRIVATE_NAME}", meta={"display": _PRIVATE_PATH}
    )
    link = _link()
    malformed = AudioContent(data="B64_CANARY", mime_type="audio/wav")
    hidden = b"PRIVATE_BYTES_CANARY"
    bad_mime = ImageContent(
        data=base64.b64encode(hidden).decode(), mime_type=f"image/pn:g; name={_PRIVATE_NAME}"
    )
    async with trace.capture_run(output):
        trace.input_message(
            PromptMessageExtended(
                role="user", content=[TextContent(text="question"), link, image, link, malformed]
            )
        )
        trace.model_returned(
            PromptMessageExtended(
                role="assistant",
                content=[image, link, TextContent(text="checking"), bad_mime],
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={"call": CallToolRequest(params=CallToolRequestParams(name="look"))},
            )
        )
        with trace.action("call", "look") as receive:
            receive(
                CallToolResult(
                    content=[image, link, TextContent(text="receipt"), link, malformed, bad_mime]
                )
            )

    events, consolidated = _documents(
        output, malformed.data, bad_mime.data, hashlib.sha256(hidden).hexdigest()
    )
    event_steps = [row["event"]["step"] for row in events if "step" in row.get("event", {})]
    (event_receipt,) = [
        row["event"]["action"]
        for row in events
        if "output" in row.get("event", {}).get("action", {})
    ]
    steps = [row["step"] for row in consolidated if row["type"] == "step"]
    (action,) = steps[-1]["actions"]
    for (user, assistant), receipt in ((event_steps, event_receipt), (steps, action)):
        assert [part["type"] for part in user["content"]] == ["text", "image"]
        assert [part["type"] for part in assistant["content"]] == ["image", "text", "action"]
        assert [part["type"] for part in receipt["output"]] == ["image", "text"]
        for owner, field, withheld, malformed_count in (
            (user, "content", 2, 1),
            (assistant, "content", 1, 1),
            (receipt, "output", 2, 2),
        ):
            assert owner["modified_fields"] == {
                field: {
                    "redactions": [
                        {"strategy": "omitted", "reason": "policy", "count": withheld},
                        {
                            "strategy": "omitted",
                            "reason": "other",
                            "code": "malformed_media",
                            "count": malformed_count,
                        },
                    ]
                }
            }
            part = next(part for part in owner[field] if part["type"] == "image")
            assert part["source"]["media_type"] == "image/png"
            assert part["source"]["digest"] == f"urn:sha256:{hashlib.sha256(b'abc').hexdigest()}"
            assert part["source"]["size_bytes"] == 3


async def test_hook_snapshot_is_stable_and_descriptor_only(tmp_path: Path) -> None:
    output = tmp_path / "hook.atif.jsonl"
    image_bytes = b"unretained snapshot content"
    private_bytes = b"omitted error content"
    image = ImageContent(
        data=base64.b64encode(image_bytes).decode(),
        mime_type="image/png",
        meta={"path": _PRIVATE_PATH},
    )
    private = ImageContent(data=base64.b64encode(private_bytes).decode(), mime_type="image/png")
    message = PromptMessageExtended(
        role="user",
        content=[_link(), image],
        tool_results={
            "success": CallToolResult(content=[TextContent(text="result"), image]),
            "failure": CallToolResult(is_error=True, content=[private]),
        },
    )
    assert trace.observation_snapshot(message) is None

    async with trace.capture_run(output, exclude_tool_errors=True):
        trace.input_message("Look at a picture")
        before = trace.observation_snapshot(message)
        assert before is not None and before == trace.observation_snapshot(
            message.model_copy(deep=True)
        )
        trace.observation("tool_observation", message)

    assert not (tmp_path / "blobs").exists()
    events, consolidated = _documents(
        output, image.data, private.data, hashlib.sha256(private_bytes).hexdigest()
    )
    for rows in (events, consolidated):
        (snapshot,) = [
            row["extension"]["data"]
            for row in rows
            if row["type"] == "extension" and row["extension"]["data"]["kind"] == "tool_observation"
        ]
        (part,) = snapshot["content"]
        assert part == {
            "type": "image",
            "source": {
                "media_type": "image/png",
                "digest": f"urn:sha256:{hashlib.sha256(image_bytes).hexdigest()}",
                "size_bytes": len(image_bytes),
            },
            "extensions": {
                "ai.fast-agent": {"version": 1, "media_version": 1, "retention": "digest_only"}
            },
        }
        assert snapshot["results"]["success"]["output"] == [
            {"type": "text", "text": "result"},
            part,
        ]
        assert "output" not in snapshot["results"]["failure"]


class _StagingAgent(ToolAgent):
    pending_media: list[ContentBlock]

    def _consume_pending_media_attachments(self) -> list[ContentBlock]:
        pending, self.pending_media = self.pending_media, []
        return pending


class _MediaLLM(PassthroughLLM):
    @property
    def model_info(self) -> ModelInfo:
        return ModelInfo(
            name="media-test",
            provider=Provider.GENERIC,
            context_window=None,
            max_output_tokens=None,
            tokenizes=["text/plain", "image/png", "application/pdf"],
            json_mode=None,
            reasoning=None,
        )

    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        if FAST_AGENT_TOOL_MEDIA_MESSAGE in (multipart_messages[-1].channels or {}):
            self.history.extend(multipart_messages, is_prompt=is_template)
            return Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN)
        return await super()._apply_prompt_provider_specific(
            multipart_messages, request_params, tools, is_template
        )


def _stage() -> str:
    return "staging receipt"


@pytest.mark.parametrize("capture", [True, False])
async def test_staged_media_is_an_ordered_observation_not_native_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture: bool
) -> None:
    image_bytes = b"private image bytes"
    pdf_bytes = b"private PDF bytes"
    image_data = base64.b64encode(image_bytes).decode()
    pdf_data = base64.b64encode(pdf_bytes).decode()
    image = ImageContent(data=image_data, mime_type="image/png", meta={"display": _PRIVATE_PATH})
    pdf = EmbeddedResource(
        resource=BlobResourceContents(uri=_PRIVATE_PATH, blob=pdf_data, mime_type="application/pdf")
    )
    blocks: list[ContentBlock] = [image, _link(), image, pdf]
    agent = _StagingAgent(AgentConfig("media"), [_stage])
    agent.pending_media = list(blocks)
    await agent.attach_llm(lambda agent, **kwargs: _MediaLLM(name=agent.name, **kwargs))
    output = tmp_path / "staged.atif.jsonl"

    if not capture:

        def unexpected(_: object) -> None:
            pytest.fail("disabled tracing should not inspect staged media")

        monkeypatch.setattr(mapping, "media_observation", unexpected)

    try:
        async with trace.capture_run(output if capture else None):
            await agent.generate("***CALL_TOOL _stage {}")

        (continuation,) = [
            message
            for message in agent.message_history
            if FAST_AGENT_TOOL_MEDIA_MESSAGE in (message.channels or {})
        ]
        assert continuation.content == blocks
    finally:
        await agent.shutdown()

    if not capture:
        return

    events, consolidated = _documents(
        output, image_data, pdf_data, image_bytes.decode(), pdf_bytes.decode()
    )
    event_steps = [row["event"]["step"] for row in events if "step" in row.get("event", {})]
    assert sum(step["source"] == "user" for step in event_steps) == 1
    steps = [row["step"] for row in consolidated if row["type"] == "step"]
    assert [step["source"] for step in steps] == ["user", "agent", "agent"]
    (action,) = [action for step in steps for action in step.get("actions", [])]
    assert action["output"] == [{"text": "staging receipt", "type": "text"}]
    (event_receipt,) = [
        row["event"]["action"]
        for row in events
        if "output" in row.get("event", {}).get("action", {})
    ]
    assert event_receipt["action_id"] == action["action_id"]

    for rows in (events, consolidated):
        (note,) = [
            row["extension"]["data"]
            for row in rows
            if row["type"] == "extension" and row["extension"]["data"]["kind"] == "tool_media"
        ]
        assert note["count"] == 4
        assert note["call_ids"] == [action["extensions"]["ai.fast-agent"]["provider_call_id"]]
        inline = {
            "source_kind": "inline",
            "mime_type": "image/png",
            "sha256": hashlib.sha256(image_bytes).hexdigest(),
            "size_bytes": len(image_bytes),
            "source": {
                "media_type": "image/png",
                "size_bytes": len(image_bytes),
                "digest": f"urn:sha256:{hashlib.sha256(image_bytes).hexdigest()}",
            },
            "retention": "digest_only",
        }
        assert note["media"] == [
            {"index": 0, **inline},
            {"index": 1, "source_kind": "url", "mime_type": "image/png", "size_bytes": 42},
            {"index": 2, **inline},
            {
                "index": 3,
                "source_kind": "inline",
                "mime_type": "application/pdf",
                "sha256": hashlib.sha256(pdf_bytes).hexdigest(),
                "size_bytes": len(pdf_bytes),
                "source": {
                    "media_type": "application/pdf",
                    "size_bytes": len(pdf_bytes),
                    "digest": f"urn:sha256:{hashlib.sha256(pdf_bytes).hexdigest()}",
                },
                "retention": "digest_only",
            },
        ]
