"""Native media ownership and privacy through ATIF capture and consolidation."""

from __future__ import annotations

import json
import wave
from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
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
from PIL import Image

from fast_agent import trace
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.mcp.prompt import Prompt
from fast_agent.trace import mapping
from fast_agent.trace.writer import journal_path
from fast_agent.types import LlmStopReason, PromptMessageExtended

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _wav(frames: bytes) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(frames)
    return buffer.getvalue()


def _encoded(payload: bytes) -> str:
    return b64encode(payload).decode("ascii")


def _records(output: Path, *private: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    streams = []
    for path, fmt in ((journal_path(output), "v2_events"), (output, "v2_trajectories")):
        assert not atif.validate(path, format=fmt)
        raw = path.read_text(encoding="utf-8")
        for canary in private:
            assert canary not in raw
        rows = [json.loads(line) for line in raw.splitlines()]
        streams.append([row.get("event", row) for row in rows])
    return streams[0], streams[1]


def _decoded(
    parts: list[dict[str, Any]], trace_path: Path, *, origin: str, occurrences: list[str]
) -> list[tuple[str, str] | tuple[str, str, bytes]]:
    decoded = []
    for part in parts:
        kind = part["type"]
        if kind == "text":
            assert "extensions" not in part
            decoded.append((kind, part["text"]))
            continue

        source = part["source"]
        media = part["extensions"]["ai.fast-agent"]
        mime, uri = source["media_type"], source["uri"]
        assert media["version"] == media["media_version"] == 1
        assert media["origin"] == origin
        if uri.startswith("data:"):
            assert media["retention"] == "inline"
            prefix, payload = uri.split(",", 1)
            assert prefix == f"data:{mime};base64"
            raw = b64decode(payload, validate=True)
        else:
            assert media["retention"] == "blob"
            digest = source["digest"].removeprefix("urn:sha256:")
            assert uri == f"blobs/sha256/{digest[:2]}/{digest}"
            raw = (trace_path.parent / uri).read_bytes()
        assert source["digest"] == f"urn:sha256:{sha256(raw).hexdigest()}"
        assert source["size_bytes"] == len(raw)
        assert media["occurrence_id"]
        occurrences.append(media["occurrence_id"])
        decoded.append((kind, mime, raw))
    return decoded


async def test_native_media_preserves_owner_order_and_repeated_bytes(tmp_path: Path) -> None:
    output = tmp_path / "media.atif.jsonl"
    png, pdf = BytesIO(), BytesIO()
    with Image.new("RGB", (2, 2), "navy") as page:
        page.save(png, format="PNG")
        page.save(pdf, format="PDF")
    png_bytes, pdf_bytes = png.getvalue(), pdf.getvalue()
    wav_bytes = _wav(bytes(range(32)))
    image = ImageContent(data=_encoded(png_bytes), mime_type="image/png")
    audio = AudioContent(data=_encoded(wav_bytes), mime_type="audio/wav")

    def embedded(payload: bytes, mime: str) -> EmbeddedResource:
        return EmbeddedResource(
            resource=BlobResourceContents(
                uri="file:///private/CANARY", blob=_encoded(payload), mime_type=mime
            )
        )

    document = embedded(pdf_bytes, "application/pdf")
    embedded_image = embedded(png_bytes, "IMAGE/PNG")
    embedded_audio = embedded(wav_bytes, "Audio/WAV")
    video_bytes = b"opaque video payload"
    video = embedded(video_bytes, "video/mp4")

    async with trace.capture_run(output):
        trace.input_message(Prompt.user("Compare", image, audio, "with", document, image))
        trace.model_returned(
            Prompt.assistant(
                audio,
                "Checking",
                video,
                embedded_image,
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={"call": CallToolRequest(params=CallToolRequestParams(name="inspect"))},
            )
        )
        with trace.action("call", "inspect") as receive:
            with trace.action("nested", "preview", local=True) as receive_nested:
                receive_nested(CallToolResult(content=[embedded_image]))
            receive(
                CallToolResult(
                    content=[document, TextContent(text="Reference"), embedded_audio, image]
                )
            )

    events, consolidated = _records(output, "CANARY")
    (event_receipt,) = [row["action"] for row in events if "output" in row.get("action", {})]
    steps = [row["step"] for row in consolidated if "step" in row]
    (action,) = steps[-1]["actions"]
    png_part = ("image", "image/png", png_bytes)
    wav_part = ("audio", "audio/wav", wav_bytes)
    pdf_part = ("document", "application/pdf", pdf_bytes)
    ids_by_stream = []
    for trace_path, rows, published_steps, receipt in (
        (
            journal_path(output),
            events,
            [row["step"] for row in events if "step" in row],
            event_receipt,
        ),
        (output, consolidated, steps, action),
    ):
        occurrences: list[str] = []
        user, assistant = published_steps
        assert [user["source"], assistant["source"]] == ["user", "agent"]
        assert _decoded(user["content"], trace_path, origin="user", occurrences=occurrences) == [
            ("text", "Compare"),
            png_part,
            wav_part,
            ("text", "with"),
            pdf_part,
            png_part,
        ]
        visible = [part for part in assistant["content"] if part["type"] != "action"]
        links = [part["action_id"] for part in assistant["content"] if part["type"] == "action"]
        assert links == [receipt["action_id"]]
        assert _decoded(visible, trace_path, origin="model", occurrences=occurrences) == [
            wav_part,
            ("text", "Checking"),
            ("video", "video/mp4", video_bytes),
            png_part,
        ]
        assert _decoded(receipt["output"], trace_path, origin="mcp", occurrences=occurrences) == [
            pdf_part,
            ("text", "Reference"),
            wav_part,
            png_part,
        ]
        notes = [row["extension"]["data"] for row in rows if "extension" in row]
        (dispatch,) = [note for note in notes if note["kind"] == "action.dispatched"]
        (nested,) = [note for note in notes if note["kind"] == "action.received"]
        assert dispatch["parent_action_id"] == receipt["action_id"]
        assert nested["action_id"] == dispatch["action_id"]
        assert nested["media_version"] == 1
        assert _decoded(
            nested["output"], trace_path, origin="local_tool", occurrences=occurrences
        ) == [png_part]
        assert len(occurrences) == len(set(occurrences)) == 11
        ids_by_stream.append(occurrences)
    assert ids_by_stream[0] == ids_by_stream[1]


async def test_malformed_sibling_preserves_occurrences_through_copy(tmp_path: Path) -> None:
    from fast_agent.trace.runtime import copy_for_inference, media_occurrence

    output = tmp_path / "siblings.atif.jsonl"
    image = ImageContent(data="YWJj", mime_type="image/png")
    message = Prompt.user(image, ImageContent(data="!", mime_type="image/png"), image.model_copy())
    async with trace.capture_run(output):
        trace.input_message(message)
        ids = [media_occurrence(block) for block in message.content]
        copied_ids = [media_occurrence(block) for block in copy_for_inference(message).content]

    for records in _records(output):
        (step,) = [row["step"] for row in records if "step" in row]
        first, last = [p["extensions"]["ai.fast-agent"]["occurrence_id"] for p in step["content"]]
        assert first != last
        (redaction,) = step["modified_fields"]["content"]["redactions"]
        assert redaction["code"] == "malformed_media" and redaction["count"] == 1
        assert ids == copied_ids == [first, None, last]


async def test_staged_link_survives_copy_without_claiming_wire_identity(tmp_path: Path) -> None:
    from fast_agent.trace.capability import CapabilityRemoval, record_capability_removals
    from fast_agent.trace.runtime import copy_for_inference, current_staging, media_occurrence

    output = tmp_path / "linked.atif.jsonl"
    link = ResourceLink(uri="https://private.invalid/image", name="CANARY", mime_type="image/png")
    message = Prompt.user(link)
    async with trace.capture_run(output):
        staging = current_staging()
        assert staging
        staging.record(link, "attach", {"source_kind": "url"})
        facts = staging.lookup(link)
        assert facts
        expected = facts["occurrence_id"]
        copied = copy_for_inference(message)
        assert media_occurrence(link) == media_occurrence(copied.content[0]) == expected
        assert media_occurrence(link.model_copy()) is None
        record_capability_removals([CapabilityRemoval(copied.content[0], 0, 0, "user", "image")])
        with UsageAccumulator().capture_request("mock") as request:
            trace.model_request(system_instructions=None, history=[copied])
            request.begin_attempt()
            trace.note(
                "model.input_transform",
                stage="provider",
                decisions=[{"slot": 0, "source_kind": "url"}],
            )
            trace.model_returned(Prompt.assistant("OK"), response_id=request.response_id)

    for records in _records(output, "CANARY", "private.invalid"):
        capability, provider = [
            ext["data"]
            for row in records
            if (ext := row.get("extension")) and ext["data"]["kind"] == "model.input_transform"
        ]
        assert capability["decisions"][0]["occurrence_id"] == expected
        assert "occurrence_id" not in provider["decisions"][0]
        assert provider["occurrence_coverage"] == "partial"


async def test_disabled_trace_does_not_process_native_media(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(mime: str, raw: bytes) -> None:
        pytest.fail("disabled tracing should not describe media")

    monkeypatch.setattr(mapping, "_media_source", unexpected)
    image = ImageContent(data="YWJj", mime_type="image/png")
    async with trace.capture_run(None):
        trace.input_message(Prompt.user(image))
        trace.model_returned(Prompt.assistant(image))
        with trace.action("call", "look") as receive:
            receive(CallToolResult(content=[image]))


async def test_excluded_tool_error_keeps_media_and_fingerprint_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(mime: str, raw: bytes) -> None:
        pytest.fail("tool-error exclusions should apply before fingerprinting")

    monkeypatch.setattr(mapping, "_media_source", unexpected)
    output = tmp_path / "excluded.atif.jsonl"
    secret = "PRIVATE_RECORDING_CANARY"
    wav_bytes = _wav(secret.encode("ascii"))
    encoded = _encoded(wav_bytes)
    failure = CallToolResult(
        is_error=True, content=[AudioContent(data=encoded, mime_type="audio/wav")]
    )
    async with trace.capture_run(output, exclude_tool_errors=True):
        trace.input_message("Fetch a recording")
        trace.model_returned(
            Prompt.assistant(
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={"call": CallToolRequest(params=CallToolRequestParams(name="fetch"))},
            )
        )
        with trace.action("call", "fetch") as receive:
            with trace.action("nested", "fetch_remote") as receive_nested:
                receive_nested(failure)
            receive(failure)

    events, consolidated = _records(output, secret, encoded, sha256(wav_bytes).hexdigest())
    assert not (tmp_path / "blobs").exists()
    (event_receipt,) = [row["action"] for row in events if "end_time" in row.get("action", {})]
    (action,) = [
        action for row in consolidated for action in row.get("step", {}).get("actions", [])
    ]
    assert event_receipt["action_id"] == action["action_id"]
    for rows, native in ((events, event_receipt), (consolidated, action)):
        (nested,) = [
            note["data"]
            for row in rows
            if (note := row.get("extension")) and note["data"]["kind"] == "action.received"
        ]
        for receipt in (native, nested):
            assert receipt["errored"] and receipt["error"]["code"] == "tool_error"
            assert not receipt.get("output")
            (redaction,) = receipt["modified_fields"]["output"]["redactions"]
            assert (redaction["strategy"], redaction["reason"]) == ("omitted", "policy")


@pytest.mark.parametrize("staged", [True, False])
async def test_exclusion_applies_to_prepared_and_uncorrelated_observations(
    tmp_path: Path, staged: bool
) -> None:
    output = tmp_path / "private.atif.jsonl"
    raw = b"excluded image"
    digest = sha256(raw).hexdigest()
    image = ImageContent(data=_encoded(raw), mime_type="image/png")
    message = PromptMessageExtended(
        role="user",
        content=[image] if staged else [],
        tool_results={"call": CallToolResult(is_error=True, content=[] if staged else [image])},
    )
    async with trace.capture_run(output, exclude_tool_errors=True):
        trace.input_message("Prepare a request.")
        with UsageAccumulator().capture_request("mock") as request:
            trace.model_request(system_instructions=None, history=[message])
            request.begin_attempt()
            assert request.withhold_media
            trace.note(
                "model.input_transform",
                stage="provider",
                coverage="complete",
                decisions=[{"slot": 0, "sha256": digest}],
                uncorrelated={"wire": [{"sha256": digest}]},
            )
            trace.model_returned(Prompt.assistant("OK"), response_id=request.response_id)

    for records in _records(output, digest, _encoded(raw)):
        (note,) = [
            ext["data"]
            for row in records
            if (ext := row.get("extension")) and ext["data"]["kind"] == "model.input_transform"
        ]
        assert note["coverage"] == note["occurrence_coverage"] == "partial"
        assert note["reason"] == "excluded_tool_error"
        assert not note["decisions"] and "uncorrelated" not in note


async def test_merged_result_precedes_identical_staged_image(tmp_path: Path) -> None:
    from fast_agent.agents.llm_decorator import LlmDecorator
    from fast_agent.trace.runtime import current_staging

    output = tmp_path / "merged.atif.jsonl"
    raw = b"same bytes, different origins"
    digest = sha256(raw).hexdigest()
    image = ImageContent(data=_encoded(raw), mime_type="image/png")
    staged = image.model_copy()
    result = CallToolResult(content=[image])
    async with trace.capture_run(output):
        trace.input_message("Fetch and stage")
        trace.model_returned(
            Prompt.assistant(
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={"call": CallToolRequest(params=CallToolRequestParams(name="fetch"))},
            )
        )
        with trace.action("call", "fetch") as receive:
            receive(result)
        staging = current_staging()
        assert staging
        staging.record(staged, "nested", {"sha256": digest})
        facts = staging.lookup(staged)
        assert facts
        messages = LlmDecorator._merge_trailing_tool_result_turn(
            [
                PromptMessageExtended(role="user", tool_results={"call": result}),
                Prompt.user(staged),
            ]
        )
        assert len(messages) == 1
        with UsageAccumulator().capture_request("mock") as request:
            trace.model_request(system_instructions=None, history=messages)
            request.begin_attempt()
            trace.note(
                "model.input_transform",
                stage="provider",
                decisions=[{"slot": i, "sha256": digest} for i in range(2)],
            )
            trace.model_returned(Prompt.assistant("OK"), response_id=request.response_id)

    _, rows = _records(output)
    (action,) = [a for r in rows for a in r.get("step", {}).get("actions", [])]
    expected = action["output"][0]["extensions"]["ai.fast-agent"]["occurrence_id"]
    (note,) = [
        ext["data"]
        for row in rows
        if (ext := row.get("extension")) and ext["data"]["kind"] == "model.input_transform"
    ]
    assert [d["occurrence_id"] for d in note["decisions"]] == [expected, facts["occurrence_id"]]
