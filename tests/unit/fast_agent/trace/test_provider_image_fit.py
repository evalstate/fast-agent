"""Match live ATIF image decisions to the JSON sent by the provider SDK."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import random
from typing import TYPE_CHECKING, Any

import atif
import httpx2
import pytest
from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument
from mcp_types import ImageContent, ResourceLink, TextContent
from openai import AsyncOpenAI
from PIL import Image

from fast_agent import trace
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_decorator import LlmDecorator
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import HuggingFaceSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.provider.openai.llm_huggingface import HUGGINGFACE_BASE_URL, HuggingFaceLLM
from fast_agent.llm.provider.request_images import ChatRequestImageFitter
from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime
from fast_agent.trace.writer import journal_path
from fast_agent.types import PromptMessageExtended

if TYPE_CHECKING:
    from pathlib import Path

    from atif.v2 import Step

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_MODEL = "meta-models/Muse-Glimmer-1.5-30B:together"
_NAMESPACE = "ai.fast-agent"
_REMOTE_URL = "https://media.example.invalid/private.png?signed=NOT_FOR_TRACE"


def _png(size: tuple[int, int], *, noisy: bool = False) -> bytes:
    image = Image.new("RGB", size, color="purple")
    if noisy:
        image.frombytes(random.Random(42).randbytes(size[0] * size[1] * 3))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _image(data: bytes) -> ImageContent:
    return ImageContent(type="image", data=_b64(data), mime_type="image/png")


def _decode_image(url: str) -> tuple[str, bytes]:
    header, payload = url.split(",", 1)
    assert header.startswith("data:image/") and header.endswith(";base64")
    return header.removeprefix("data:").removesuffix(";base64"), base64.b64decode(
        payload, validate=True
    )


def _parts(request_body: bytes) -> list[dict[str, Any]]:
    [user] = [
        message for message in json.loads(request_body)["messages"] if message["role"] == "user"
    ]
    assert isinstance(user["content"], list)
    return user["content"]


async def _run(
    output: Path,
    monkeypatch: pytest.MonkeyPatch,
    images: list[ImageContent | ResourceLink],
    *,
    max_request_bytes: int | None = None,
    reject_above_bytes: int | None = None,
    dedicated_image_limit: int | None = None,
    empty_stream: bool = False,
    through_agent: bool = False,
    attachment: Path | None = None,
    prompt: str = "Compare.",
) -> tuple[list[bytes], list[dict[str, Any]], list[Step]]:
    base_url = (
        "https://dedicated.example.invalid/v1"
        if dedicated_image_limit is not None
        else HUGGINGFACE_BASE_URL
    )
    llm = HuggingFaceLLM(
        context=Context(
            config=Settings(
                hf=HuggingFaceSettings(
                    base_url=base_url,
                    image_max_dimension=64,
                    image_reencode_min_bytes=None,
                    max_request_bytes=max_request_bytes,
                )
            )
        ),
        model=_MODEL,
    )
    llm.retry_count = 0  # An outer harness retry cannot stand in for the fitter's resend.
    sent: list[bytes] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert str(request.url) == f"{base_url}/chat/completions"
        sent.append(request.content)
        assert json.loads(request.content)["stream"] is (not empty_stream or len(sent) == 1)
        if dedicated_image_limit is not None:
            count = sum(part["type"] == "image_url" for part in _parts(request.content))
            if count > dedicated_image_limit:
                message = f"At most {dedicated_image_limit} image(s) may be provided in one prompt."
                return httpx2.Response(400, json={"error": {"message": message, "param": "image"}})
        if reject_above_bytes is not None and len(request.content) > reject_above_bytes:
            return httpx2.Response(413, json={"error": {"message": "Request body too large"}})
        common = {
            "id": "mock-reply",
            "created": 0,
            "model": _MODEL,
            "object": "chat.completion.chunk",
        }
        delta: dict[str, Any] = {"role": "assistant", "content": "OK"}
        if attachment is not None and len(sent) == 1:
            call = {
                "index": 0,
                "id": "attach",
                "type": "function",
                "function": {
                    "name": "attach_media",
                    "arguments": json.dumps({"source": attachment.name}),
                },
            }
            delta = {"role": "assistant", "tool_calls": [call]}
        chunks = [
            {
                **common,
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": "tool_calls" if "tool_calls" in delta else "stop",
                    }
                ],
            },
            {
                **common,
                "choices": [],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
            },
        ]
        if empty_stream:
            if len(sent) == 1:
                chunks = []
            else:
                return httpx2.Response(
                    200,
                    json={
                        **common,
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "OK"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": chunks[1]["usage"],
                    },
                )
        sse = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    # Exercise the SDK with the configured endpoint but no network.
    monkeypatch.setattr(
        llm,
        "_openai_client",
        lambda: AsyncOpenAI(
            api_key="offline-test",
            base_url=base_url,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
            max_retries=0,
        ),
    )
    message = PromptMessageExtended(role="user", content=[TextContent(text=prompt), *images])
    events_path = journal_path(output)
    async with trace.capture_run(output):
        if attachment is not None:
            config = AgentConfig("vision", model=_MODEL, instruction="Attach files.")
            async with McpAgent(config) as media_agent:
                await media_agent.attach_llm(lambda agent, **kwargs: llm)
                media_agent.set_filesystem_runtime(
                    LocalFilesystemRuntime(
                        media_agent.logger,
                        working_directory=attachment.parent,
                        model_info=llm.model_info,
                    )
                )
                reply = await media_agent.generate(message)
        elif through_agent:
            agent = LlmDecorator(AgentConfig("vision", model=_MODEL))
            await agent.attach_llm(lambda agent, **kwargs: llm)
            await agent.generate(message)
            reply = await agent.generate("Again.")
        else:
            with trace.invocation("vision", [message]):
                reply = await llm.generate([message])
        assert reply.first_text() == "OK"
        assert not output.exists()
        assert not atif.validate(events_path, format="v2_events")
        live = atif.load(events_path)
        assert isinstance(live, AtifEventsDocument)

    assert not atif.validate(events_path, format="v2_events")
    assert not atif.validate(output, format="v2_trajectories")
    document = atif.load(output)
    assert isinstance(document, AtifTrajectoriesDocument)
    [trajectory] = document.trajectories

    def transforms(doc: AtifEventsDocument | AtifTrajectoriesDocument) -> list[dict[str, Any]]:
        return [
            row.extension.data
            for row in doc.extensions
            if row.extension.namespace == _NAMESPACE
            and row.extension.data.get("kind") == "model.input_transform"
        ]

    notes = transforms(live)
    assert transforms(document) == notes
    return sent, notes, trajectory.steps


@pytest.mark.parametrize("width", [48, 128], ids=["unchanged", "resized"])
async def test_attachment_blob_precedes_request_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    source = tmp_path / "board.png"
    board = Image.new("RGB", (width, width), "ivory")
    tile = width // 8
    for row in range(8):
        for col in range(8):
            if (row + col) % 2:
                board.paste("teal", (col * tile, row * tile, (col + 1) * tile, (row + 1) * tile))
    board.save(source)
    output = tmp_path / "board.atif.jsonl"
    sent, notes, _ = await _run(
        output, monkeypatch, [], attachment=source, prompt="Attach board.png."
    )
    _, followup = sent
    [url] = [
        part["image_url"]["url"]
        for message in json.loads(followup)["messages"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part["type"] == "image_url"
    ]
    _, wire = _decode_image(url)
    [attachment] = [
        item
        for record in atif.iter_raw_records(output)
        if record["type"] == "extension"
        and (data := record["extension"]["data"])["kind"] == "tool_media"
        for item in data["media"]
    ]
    [blob] = (tmp_path / "blobs" / "sha256").glob("*/*")
    assert blob == tmp_path / attachment["source"]["uri"]
    assert blob.read_bytes() == source.read_bytes()
    [decision] = [d for note in notes if note.get("wire_images") for d in note["decisions"]]
    assert decision["occurrence_id"] == attachment["occurrence_id"]
    assert decision["output_sha256"] == hashlib.sha256(wire).hexdigest()
    assert decision["action"] == ("resized" if width > 64 else "unchanged")
    assert (wire == blob.read_bytes()) is (width <= 64)


def _assert_trace_matches_wire(
    note: dict[str, Any],
    step: Step,
    *,
    attempt: int,
    trigger: str,
    sources: list[bytes | str],
    wire: list[dict[str, Any]],
    actions: list[str],
) -> None:
    assert note["stage"] == "provider"
    assert note["media_version"] == 1
    assert note["phase"] == "prepared"
    assert note["coverage"] == "complete"
    assert note["wire_format"] == "chat_completions"
    assert note["trigger"] == trigger
    assert note["attempt"] == attempt
    assert note["request_id"]
    assert step.metrics and step.metrics.response_id == note["response_id"]

    before = len(sources)
    after = sum(part["type"] == "image_url" for part in wire)
    assert (note["images_before"], note["images_after"]) == (before, after)
    assert step.extensions
    summary = step.extensions[_NAMESPACE]["input_images"]
    assert (summary["before"], summary["after"], summary["omitted"]) == (
        before,
        after,
        before - after,
    )

    extension_json = json.dumps([note, step.extensions[_NAMESPACE]])
    assert "data:image/" not in extension_json
    assert ";base64," not in extension_json
    decisions = note["decisions"]
    wire_slot = 0
    for slot, (source, part, action, decision) in enumerate(
        zip(sources, wire, actions, decisions, strict=True)
    ):
        assert (decision["slot"], decision["action"]) == (slot, action)
        if action == "omitted":
            assert part["type"] == "text"
            assert "omitted" in part["text"].lower()
            assert decision["placeholder"] == [0, "content", slot + 1]
            assert "wire_slot" not in decision
            assert "after" not in decision and "output_sha256" not in decision
        else:
            assert part["type"] == "image_url"
            assert decision["wire_slot"] == wire_slot
            assert decision["wire_position"] == [0, "content", slot + 1]
            assert "placeholder" not in decision
            wire_slot += 1
        if isinstance(source, str):
            assert decision["source_kind"] == "url"
            assert part["image_url"]["url"] == source
            assert source not in extension_json
            assert "NOT_FOR_TRACE" not in extension_json
            assert "after" not in decision and "output_sha256" not in decision
            continue

        assert decision["source_kind"] == "inline"
        digest = hashlib.sha256(source).hexdigest()
        assert decision["sha256"] == digest
        assert decision["before"]["source"] == {
            "digest": f"urn:sha256:{digest}",
            "media_type": "image/png",
            "size_bytes": len(source),
        }
        assert _b64(source) not in extension_json
        if action != "omitted":
            mime_type, payload = _decode_image(part["image_url"]["url"])
            assert _b64(payload) not in extension_json
            output_digest = hashlib.sha256(payload).hexdigest()
            assert decision["output_sha256"] == output_digest
            assert decision["after"]["source"] == {
                "digest": f"urn:sha256:{output_digest}",
                "media_type": mime_type,
                "size_bytes": len(payload),
            }
            if action == "unchanged":
                assert (mime_type, payload) == ("image/png", source)
            else:
                assert payload != source
                if mime_type != "image/png":
                    assert decision["mime_type"] == "image/png"
                    assert decision["output_mime_type"] == mime_type


def _assert_original_images(trace_path: Path, step: Step, originals: list[bytes]) -> None:
    assert step.source == "user"
    sources = [part.source for part in step.content or [] if part.type == "image"]
    assert len(sources) == len(originals)
    for source, original in zip(sources, originals, strict=True):
        assert source and source.uri and source.media_type == "image/png"
        if source.uri.startswith("data:"):
            assert _decode_image(source.uri) == ("image/png", original)
        else:
            # Independently derive the only permissible path from the expected bytes.
            digest = hashlib.sha256(original).hexdigest()
            assert source.digest == f"urn:sha256:{digest}"
            assert source.size_bytes == len(original)
            assert source.uri == f"blobs/sha256/{digest[:2]}/{digest}"
            blob = trace_path.parent / source.uri
            assert blob.is_file() and not blob.is_symlink() and blob.stat().st_nlink == 1
            assert blob.read_bytes() == original


async def test_provider_budget_trace_matches_omitted_resized_and_kept_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dropped = _png((64, 64), noisy=True)
    large = _png((96, 48))
    kept = _png((8, 8))
    output = tmp_path / "budget.atif.jsonl"
    sent, notes, steps = await _run(
        output,
        monkeypatch,
        [
            _image(dropped),
            _image(large),
            _image(kept),
            ResourceLink(
                type="resource_link", uri=_REMOTE_URL, name="reference image", mime_type="image/png"
            ),
        ],
        max_request_bytes=2_000,
    )

    [body] = sent
    assert len(body) <= 2_000
    text, *wire = _parts(body)
    assert text == {"type": "text", "text": "Compare."}
    _, resized = _decode_image(wire[1]["image_url"]["url"])
    with Image.open(io.BytesIO(resized)) as image:
        assert image.size == (64, 32)

    [note] = notes
    user, reply = steps
    _assert_original_images(output, user, [dropped, large, kept])
    ids = [
        (part.extensions or {})[_NAMESPACE]["occurrence_id"]
        for part in user.content or []
        if part.type == "image"
    ]
    assert note["occurrence_coverage"] == "partial"
    assert [decision.get("occurrence_id") for decision in note["decisions"]] == [*ids, None]
    _assert_trace_matches_wire(
        note,
        reply,
        attempt=1,
        trigger="budget",
        sources=[dropped, large, kept, _REMOTE_URL],
        wire=wire,
        actions=["omitted", "resized", "unchanged", "unchanged"],
    )


async def test_dedicated_hf_http_400_trace_matches_count_limited_resend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dropped, kept = _png((8, 8)), _png((96, 48))
    output = tmp_path / "count.atif.jsonl"
    sent, notes, steps = await _run(
        output,
        monkeypatch,
        [_image(dropped), _image(kept)],
        dedicated_image_limit=1,
    )

    first_body, retry_body = sent
    first_text, *first_wire = _parts(first_body)
    retry_text, *retry_wire = _parts(retry_body)
    assert first_text == retry_text == {"type": "text", "text": "Compare."}
    assert [_decode_image(p["image_url"]["url"])[1] for p in first_wire] == [dropped, kept]
    assert "Image 1 omitted" in retry_wire[0]["text"]

    user, failed, succeeded = steps
    _assert_original_images(output, user, [dropped, kept])
    assert failed.error and succeeded.error is None
    first, retry = notes
    assert first["request_id"] == retry["request_id"]
    assert first["response_id"] != retry["response_id"]
    _assert_trace_matches_wire(
        first,
        failed,
        attempt=1,
        trigger="provider",
        sources=[dropped, kept],
        wire=first_wire,
        actions=["unchanged", "unchanged"],
    )
    _assert_trace_matches_wire(
        retry,
        succeeded,
        attempt=2,
        trigger="http_400_image_count",
        sources=[dropped, kept],
        wire=retry_wire,
        actions=["omitted", "unchanged"],
    )
    assert retry["decisions"][0]["reason"] == "image_count"
    assert succeeded.extensions
    summary = succeeded.extensions[_NAMESPACE]["input_images"]
    assert summary["max_images"] == retry["max_images"] == retry["wire_images"] == 1


async def test_dedicated_hf_observes_unchanged_success_without_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_fit(*args: Any, **kwargs: Any) -> None:
        pytest.fail("observing the first adaptive request must not run the fitter")

    monkeypatch.setattr(ChatRequestImageFitter, "fit", unexpected_fit)
    # Larger than the router's resize threshold, but this route must send it unchanged.
    original = _png((96, 48))
    [body], [note], [_, reply] = await _run(
        tmp_path / "unchanged.atif.jsonl", monkeypatch, [_image(original)], dedicated_image_limit=1
    )
    _assert_trace_matches_wire(
        note,
        reply,
        attempt=1,
        trigger="provider",
        sources=[original],
        wire=_parts(body)[1:],
        actions=["unchanged"],
    )


async def test_provider_http_413_trace_matches_smaller_resend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dropped = _png((64, 64), noisy=True)
    kept = _png((8, 8))
    output = tmp_path / "retry.atif.jsonl"
    sent, notes, steps = await _run(
        output,
        monkeypatch,
        [_image(dropped), _image(kept)],
        reject_above_bytes=4_000,
    )

    first_body, retry_body = sent
    assert len(retry_body) <= 4_000 < len(first_body)
    first_text, *first_wire = _parts(first_body)
    retry_text, *retry_wire = _parts(retry_body)
    assert first_text == retry_text == {"type": "text", "text": "Compare."}

    user, failed, succeeded = steps
    _assert_original_images(output, user, [dropped, kept])
    assert failed.error and failed.error.code == "request_too_large"
    assert succeeded.error is None
    first, retry = notes
    assert first["request_id"] == retry["request_id"]
    assert first["response_id"] != retry["response_id"]
    _assert_trace_matches_wire(
        first,
        failed,
        attempt=1,
        trigger="budget",
        sources=[dropped, kept],
        wire=first_wire,
        actions=["unchanged", "unchanged"],
    )
    _assert_trace_matches_wire(
        retry,
        succeeded,
        attempt=2,
        trigger="http_413",
        sources=[dropped, kept],
        wire=retry_wire,
        actions=["omitted", "unchanged"],
    )


async def test_empty_stream_reuses_fitted_images_on_the_non_streaming_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _png((96, 48))
    sent, notes, steps = await _run(
        tmp_path / "empty.atif.jsonl", monkeypatch, [_image(original)], empty_stream=True
    )
    initial, retry = sent
    assert _parts(initial) == _parts(retry)
    first, second = notes
    assert first["decisions"] == second["decisions"]
    _assert_trace_matches_wire(
        second,
        steps[-1],
        attempt=2,
        trigger="non_streaming",
        sources=[original],
        wire=_parts(retry)[1:],
        actions=["resized"],
    )


async def test_413_can_recover_above_the_estimated_retry_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _png((64, 64), noisy=True)
    prompt = "X" * 30_000
    output = tmp_path / "text-heavy.atif.jsonl"
    sent, notes, steps = await _run(
        output,
        monkeypatch,
        [_image(original)],
        reject_above_bytes=35_000,
        prompt=prompt,
    )
    initial, retry = sent
    assert len(initial) // 2 < len(retry) <= 35_000 < len(initial)
    text, placeholder = _parts(retry)
    assert text == {"type": "text", "text": prompt}
    assert placeholder["type"] == "text"
    _assert_original_images(output, steps[0], [original])
    _assert_trace_matches_wire(
        notes[1],
        steps[-1],
        attempt=2,
        trigger="http_413",
        sources=[original],
        wire=[placeholder],
        actions=["omitted"],
    )


async def test_dedicated_image_count_retry_preserves_duplicate_occurrences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repeated, marker = _png((8, 8)), _png((12, 10))
    originals = [repeated, marker, repeated]
    # Two distinct payloads fit the limit, but their three occurrences do not.
    output = tmp_path / "duplicate-count.atif.jsonl"
    sent, notes, steps = await _run(
        output,
        monkeypatch,
        [_image(data) for data in originals],
        dedicated_image_limit=2,
    )

    first_body, retry_body = sent
    first_text, *first_wire = _parts(first_body)
    retry_text, *retry_wire = _parts(retry_body)
    assert first_text == retry_text == {"type": "text", "text": "Compare."}
    assert [_decode_image(p["image_url"]["url"]) for p in first_wire] == [
        ("image/png", data) for data in originals
    ]
    assert "Image 1 omitted" in retry_wire[0]["text"]

    user, failed, succeeded = steps
    _assert_original_images(output, user, originals)
    assert user.content and [part.type for part in user.content] == [
        "text",
        "image",
        "image",
        "image",
    ]
    assert not user.modified_fields or "content" not in user.modified_fields
    assert failed.error and succeeded.error is None
    assert failed.metrics and failed.metrics.response_id
    first, retry = notes
    occurrences = []
    for part in user.content[1:]:
        assert part.extensions
        occurrences.append(part.extensions[_NAMESPACE]["occurrence_id"])
    assert len(set(occurrences)) == 3
    for note in (first, retry):
        assert note["occurrence_coverage"] == "complete"
        assert [decision["occurrence_id"] for decision in note["decisions"]] == occurrences
    assert first["request_id"] == retry["request_id"]
    assert retry["response_id"] != failed.metrics.response_id
    _assert_trace_matches_wire(
        first,
        failed,
        attempt=1,
        trigger="provider",
        sources=[*originals],
        wire=first_wire,
        actions=["unchanged", "unchanged", "unchanged"],
    )
    _assert_trace_matches_wire(
        retry,
        succeeded,
        attempt=2,
        trigger="http_400_image_count",
        sources=[*originals],
        wire=retry_wire,
        actions=["omitted", "unchanged", "unchanged"],
    )
    assert next(d for d in retry["decisions"] if d["slot"] == 0)["reason"] == "image_count"
    assert retry["max_images"] == retry["wire_images"] == 2


async def test_413_retry_keeps_one_resized_duplicate_in_its_original_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _png((96, 48), noisy=True)
    originals = [original] * 3
    limit = 4_500
    output = tmp_path / "duplicate-413.atif.jsonl"
    sent, notes, steps = await _run(
        output,
        monkeypatch,
        [_image(data) for data in originals],
        reject_above_bytes=limit,
    )

    first_body, retry_body = sent
    assert len(retry_body) <= limit < len(first_body)
    _, *first_wire = _parts(first_body)
    _, *retry_wire = _parts(retry_body)
    resized = _decode_image(first_wire[2]["image_url"]["url"])
    with Image.open(io.BytesIO(resized[1])) as image:
        assert image.size == (64, 32)
    assert [_decode_image(p["image_url"]["url"]) for p in first_wire] == [resized] * 3
    assert _decode_image(retry_wire[2]["image_url"]["url"]) == resized

    user, failed, succeeded = steps
    _assert_original_images(output, user, originals)
    assert failed.error and failed.error.code == "request_too_large"
    assert succeeded.error is None
    first, retry = notes
    assert first["request_id"] == retry["request_id"]
    assert first["response_id"] != retry["response_id"]
    _assert_trace_matches_wire(
        first,
        failed,
        attempt=1,
        trigger="budget",
        sources=[*originals],
        wire=first_wire,
        actions=["resized", "resized", "resized"],
    )
    _assert_trace_matches_wire(
        retry,
        succeeded,
        attempt=2,
        trigger="http_413",
        sources=[*originals],
        wire=retry_wire,
        actions=["omitted", "omitted", "resized"],
    )


async def test_agent_history_copies_preserve_occurrences_across_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = _png((8, 8))
    sent, notes, steps = await _run(
        tmp_path / "history.atif.jsonl",
        monkeypatch,
        [_image(image), _image(image)],
        through_agent=True,
    )
    assert len(sent) == len(notes) == 2
    assert steps[0].content
    ids = [(p.extensions or {})[_NAMESPACE]["occurrence_id"] for p in steps[0].content[1:]]
    assert len(set(ids)) == 2
    for note in notes:
        assert note["occurrence_coverage"] == "complete"
        assert [d["occurrence_id"] for d in note["decisions"]] == ids
