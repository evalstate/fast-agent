"""Converter decisions describe local preparation, not provider receipt."""

from __future__ import annotations

import base64
import hashlib
from typing import TYPE_CHECKING, Any

import atif
import pytest
from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
)

from fast_agent import trace
from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.provider import converter_media
from fast_agent.llm.provider.anthropic.multipart_converter_anthropic import AnthropicConverter
from fast_agent.llm.provider.google.google_converter import GoogleConverter
from fast_agent.llm.provider.openai.multipart_converter_openai import OpenAIConverter
from fast_agent.llm.provider.openai.responses_content import ResponsesContentMixin
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.mcp.prompt import Prompt
from fast_agent.trace.writer import journal_path
from fast_agent.types import PromptMessageExtended

if TYPE_CHECKING:
    from pathlib import Path

    from mcp_types import ContentBlock

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_URI = "https://example.invalid/document.pdf?token=PRIVATE_URL"
_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_AUDIO = b"RIFF audio payload"
_DOCUMENT = b"PK document payload"
_IMAGE = b"synthetic image payload"


class _Responses(ResponsesContentMixin):
    def __init__(self) -> None:
        self.logger = get_logger("test.responses.converter_media")
        self._tool_call_id_map = {}
        self._tool_name_map = {}
        self._tool_kind_map = {}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _embedded(data: bytes, mime: str) -> EmbeddedResource:
    return EmbeddedResource(
        resource=BlobResourceContents(uri="file:///PRIVATE_PATH", mime_type=mime, blob=_b64(data))
    )


def _convert(provider: str, content: list[ContentBlock], *, tool: bool = False) -> Any:
    result = CallToolResult(content=content)
    message = (
        PromptMessageExtended(role="user", content=[], tool_results={"call": result})
        if tool
        else PromptMessageExtended(role="user", content=content)
    )
    if provider == "openai.chat":
        return OpenAIConverter.convert_to_openai(message)
    if provider == "anthropic":
        return AnthropicConverter.convert_to_anthropic(message)
    if provider == "google":
        converter = GoogleConverter()
        return (
            converter.convert_function_results_to_google([("lookup", "call", result)])
            if tool
            else converter.convert_to_google_content([message])
        )
    return _Responses()._convert_message_to_items(message, native_audio=provider == "native-audio")


def _notes(output: Path) -> list[dict[str, Any]]:
    result = []
    for path, format in ((journal_path(output), "v2_events"), (output, "v2_trajectories")):
        assert not atif.validate(path, format=format)
        text = path.read_text()
        for private in (
            "PRIVATE_URL",
            "PRIVATE_PATH",
            "PRIVATE_NAME",
            _b64(_AUDIO),
            _b64(_DOCUMENT),
            _b64(_IMAGE),
        ):
            assert private not in text
        document = atif.load(path)
        assert isinstance(document, (AtifEventsDocument, AtifTrajectoriesDocument))
        result.append(
            [
                row.extension.data
                for row in document.extensions
                if row.extension.namespace == "ai.fast-agent"
                and row.extension.data.get("kind") == "model.input_transform"
                and row.extension.data.get("stage") == "converter"
            ]
        )
    events, consolidated = result
    assert consolidated == events
    return consolidated


@pytest.mark.parametrize("tool", [False, True], ids=["prompt", "tool-result"])
@pytest.mark.parametrize(
    ("provider", "audio_action", "document_placeholder"),
    [
        ("openai.chat", "placeholder", True),
        ("openai.responses", "placeholder", False),
        ("google", "omitted", True),
        ("anthropic", "omitted", True),
    ],
)
async def test_converter_reports_actual_transformations_without_changing_output(
    tmp_path: Path, provider: str, audio_action: str, document_placeholder: bool, tool: bool
) -> None:
    audio = AudioContent(data=_b64(_AUDIO), mime_type="audio/wav")
    content: list[ContentBlock] = [audio, _embedded(_DOCUMENT, _DOCX), audio]
    expected = _convert(provider, content, tool=tool)
    output = tmp_path / "converter.atif.jsonl"
    async with trace.capture_run(output):
        trace.input_message("Run the offline converter.")
        with UsageAccumulator().capture_request("mock-model") as request:
            request.begin_attempt()
            assert _convert(provider, content, tool=tool) == expected
            assert not request.withhold_media
            trace.model_returned(Prompt.assistant("OK"), response_id=request.response_id)

    notes = _notes(output)
    assert all(
        note["converter"] == provider
        and note["version"] == 1
        and note["media_version"] == 1
        and note["phase"] == "prepared"
        and note["coverage"] == "partial"
        and note["request_id"] == request.request_id
        and note["attempt"] == request.attempt
        and note["response_id"] == request.response_id
        for note in notes
    )
    expected_actions = [(0, "audio_content", audio_action, "audio/wav", _AUDIO)]
    if document_placeholder:
        expected_actions.append((1, "embedded_resource", "placeholder", _DOCX, _DOCUMENT))
    expected_actions.append((2, "audio_content", audio_action, "audio/wav", _AUDIO))

    decisions = [decision for note in notes for decision in note["decisions"]]
    for decision, (slot, kind, action, mime, payload) in zip(
        decisions, expected_actions, strict=True
    ):
        assert (decision["slot"], decision["input_kind"], decision["action"]) == (
            slot,
            kind,
            action,
        )
        assert decision["before"]["source"] == {
            "media_type": mime,
            "digest": f"urn:sha256:{hashlib.sha256(payload).hexdigest()}",
            "size_bytes": len(payload),
        }
        assert decision["before"]["retention"] == "digest_only"
        assert "wire_slot" not in decision and "after" not in decision

    if not tool and provider == "openai.chat":
        assert [decision["placeholder_slot"] for decision in decisions] == [0, 1, 2]
    if not tool and provider in ("google", "anthropic"):
        assert decisions[1]["placeholder_slot"] == 0


async def test_embedded_audio_and_pdf_are_distinct_from_direct_audio_and_urls(
    tmp_path: Path,
) -> None:
    link = ResourceLink(name="PRIVATE_NAME", uri=_URI, mime_type="application/pdf")
    embedded = _embedded(_AUDIO, "audio/wav")
    audio = AudioContent(data=_b64(_AUDIO), mime_type="audio/wav")
    pdf = _embedded(b"%PDF synthetic bytes", "application/pdf")
    output = tmp_path / "supported.atif.jsonl"
    async with trace.capture_run(output):
        trace.input_message("Convert supported media and a private link.")
        with UsageAccumulator().capture_request("mock-model") as request:
            request.begin_attempt()
            [google] = _convert("google", [embedded, pdf, link])
            [embedded_part, pdf_part, link_part] = google.parts
            assert embedded_part.inline_data.data == _AUDIO
            assert pdf_part.inline_data.mime_type == "application/pdf"
            assert _URI in link_part.text
            [responses] = _convert("native-audio", [audio, embedded, pdf])
            assert [part["type"] for part in responses["content"]] == [
                "input_audio",
                "input_audio",
                "input_file",
            ]
            trace.model_returned(Prompt.assistant("OK"), response_id=request.response_id)

    [note] = _notes(output)
    [decision] = note["decisions"]
    assert decision["action"] == "placeholder"
    assert decision["input_kind"] == "resource_link"
    assert decision["before"] == {"source_kind": "url", "media_type": "application/pdf"}


async def test_no_converter_descriptors_for_inactive_or_withheld_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = AudioContent(data="MALFORMED_BASE64_CANARY", mime_type="audio/wav")
    output = tmp_path / "inactive.atif.jsonl"
    usage = UsageAccumulator()
    original = converter_media.media_observation
    observed: list[object] = []

    def observe(block: object) -> dict[str, object] | None:
        observed.append(block)
        return original(block)

    monkeypatch.setattr(converter_media, "media_observation", observe)

    with usage.capture_request("mock-model") as request:
        request.begin_attempt()
        _convert("openai.chat", [audio])  # No trace.
    async with trace.capture_run(output):
        trace.input_message("No speculative reports.")
        _convert("openai.chat", [audio])  # A trace alone is not a request.
        with usage.capture_request("mock-model") as request:
            _convert("openai.chat", [audio])  # No active attempt.
            request.begin_attempt()
            request.withhold_media = True
            _convert("openai.chat", [audio])
            assert observed == []
            request.withhold_media = False
            _convert("openai.chat", [audio])
            trace.model_returned(Prompt.assistant("OK"), response_id=request.response_id)

    assert observed == [audio]
    [note] = _notes(output)
    [decision] = note["decisions"]
    assert decision["before"] == {"source_kind": "inline", "media_type": "audio/wav"}
    assert audio.data not in output.read_text()


@pytest.mark.parametrize("provider", ["openai.chat", "anthropic"])
@pytest.mark.parametrize("withhold", [False, True], ids=["recorded", "withheld"])
async def test_assistant_image_drop_is_counted_only_when_observable(
    tmp_path: Path, provider: str, withhold: bool
) -> None:
    image = ImageContent(data=_b64(_IMAGE), mime_type="image/png")
    convert = (
        OpenAIConverter.convert_to_openai
        if provider == "openai.chat"
        else AnthropicConverter.convert_to_anthropic
    )
    output = tmp_path / "assistant-image.atif.jsonl"
    async with trace.capture_run(output):
        trace.input_message("Convert assistant history.")
        with UsageAccumulator().capture_request("mock-model") as request:
            request.begin_attempt()
            request.withhold_media = withhold
            # User image is still retained and does not count as a converter loss.
            assert convert(Prompt.user("Look", image)) != convert(Prompt.user("Look"))
            assert request.converter_image_losses == 0
            assert convert(Prompt.assistant("Saw", image)) == convert(Prompt.assistant("Saw"))
            assert request.converter_image_losses == (0 if withhold else 1)
            trace.model_returned(Prompt.assistant("OK"), response_id=request.response_id)

    notes = _notes(output)
    if withhold:
        assert notes == []
        return
    [note] = notes
    [decision] = note["decisions"]
    assert note["converter"] == provider
    assert note["coverage"] == "partial"
    assert decision["slot"] == 1
    assert decision["input_kind"] == "image_content"
    assert decision["action"] == "omitted"
    assert decision["reason"] == "assistant_text_only"
    assert decision["before"]["source"] == {
        "media_type": "image/png",
        "digest": f"urn:sha256:{hashlib.sha256(_IMAGE).hexdigest()}",
        "size_bytes": len(_IMAGE),
    }
