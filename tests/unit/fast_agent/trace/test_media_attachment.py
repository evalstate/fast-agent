"""Retain prepared attachments, not extra copies of pre-conversion originals."""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
from functools import partial
from io import BytesIO
from typing import TYPE_CHECKING, Any

import atif
import httpx
import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, ImageContent, TextContent
from PIL import Image, ImageGrab
from PIL.PngImagePlugin import PngInfo

from fast_agent import trace
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import (
    OpenAISettings,
    ProgrammaticToolCallingSettings,
    Settings,
    ShellSettings,
)
from fast_agent.constants import FAST_AGENT_TOOL_MEDIA_MESSAGE, IMAGE_DISPLAY_META
from fast_agent.context import Context
from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.model_info import ModelInfo
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.tool_result_metadata import get_tool_result_media_preview
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.ptc.prompt import PTC_TOOL_NAME
from fast_agent.tools import image_gen
from fast_agent.tools.image_gen import (
    GENERATE_IMAGE_TOOL_NAME,
    ImageGenRuntime,
    ResolvedImageGenModel,
)
from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime
from fast_agent.tools.local_shell_executor import LocalEnvironment
from fast_agent.trace.blobs import MediaStore
from fast_agent.trace.writer import journal_path
from fast_agent.types import LlmStopReason
from fast_agent.ui.prompt import clipboard_image
from fast_agent.ui.prompt.attachment_tokens import build_local_attachment_token
from fast_agent.ui.prompt.resource_mentions import (
    build_prompt_with_resources,
    parse_mentions,
    resolve_mentions,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mcp_types import Tool

    from fast_agent.types import PromptMessageExtended, RequestParams

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


class _ImagePassthrough(PassthroughLLM):
    @property
    def model_info(self) -> ModelInfo:
        return ModelInfo(
            name="fixture",
            provider=Provider.GENERIC,
            context_window=None,
            max_output_tokens=None,
            tokenizes=["text/plain", "image/png", "application/pdf"],
            json_mode=None,
            reasoning=None,
            fallback_to_model_database=False,
        )


@pytest.mark.parametrize("source_format", ["PNG", "BMP"], ids=["png-resave", "bmp-to-png"])
async def test_attachment_trace_describes_prepared_image(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, source_format: str
) -> None:
    metadata_canary = "PRIVATE_PNG_COMMENT"
    source_dir = tmp_path / "private-source-dir"
    source_dir.mkdir()
    source = source_dir / f"picture #1.{source_format.lower()}"
    pixels = Image.new("RGB", (9, 5), (23, 40, 59))
    metadata = PngInfo()
    metadata.add_text("Comment", metadata_canary)
    options = {"pnginfo": metadata} if source_format == "PNG" else {}
    pixels.save(source, format=source_format, **options)
    original = source.read_bytes()
    if source_format == "PNG":
        assert metadata_canary.encode() in original

    output = tmp_path / "attachment.atif.jsonl"
    async with McpAgent(AgentConfig("media", instruction="Attach files.")) as agent:
        await agent.attach_llm(lambda agent, **kwargs: _ImagePassthrough(name=agent.name, **kwargs))
        agent.set_filesystem_runtime(
            LocalFilesystemRuntime(
                agent.logger,
                working_directory=source_dir,
                model_info=agent.llm.model_info,
            )
        )
        async with trace.capture_run(output):
            args = {"source": source.name, "mime_type": "image/png"}
            await agent.generate(f"***CALL_TOOL attach_media {json.dumps(args)}")

        (continuation,) = [
            message
            for message in agent.message_history
            if FAST_AGENT_TOOL_MEDIA_MESSAGE in (message.channels or {})
        ]
        (staged,) = continuation.content
        (receipt,) = [
            result
            for message in agent.message_history
            for result in (message.tool_results or {}).values()
        ]

    assert isinstance(staged, ImageContent)
    assert staged.mime_type == "image/png"
    assert staged.meta is not None
    assert staged.meta[IMAGE_DISPLAY_META]["uri"] == source.resolve().as_uri()
    prepared = base64.b64decode(staged.data, validate=True)
    assert prepared != original
    with Image.open(BytesIO(prepared)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.size == pixels.size
        assert decoded.tobytes() == pixels.tobytes()
        assert "Comment" not in decoded.info
    assert source.read_bytes() == original

    assert not receipt.is_error
    (text,) = receipt.content
    assert isinstance(text, TextContent)
    assert "next model call" in text.text
    if source_format == "BMP":
        assert "from image/bmp to image/png" in text.text
    assert get_tool_result_media_preview(receipt) == [staged]
    assert set(staged.meta) == {IMAGE_DISPLAY_META}

    digest = hashlib.sha256(prepared).hexdigest()
    for document, rows, steps, actions in _captured_receipts(output):
        (action,) = actions
        for private_value in (
            metadata_canary,
            source_dir.name,
            staged.data,
            base64.b64encode(original).decode("ascii"),
        ):
            assert private_value not in document
        (observation,) = _tool_media(rows)
        assert observation["media_version"] == 1
        (media,) = observation["media"]
        assert media["mime_type"] == "image/png"
        assert media["size_bytes"] == len(prepared)
        assert media["sha256"] == digest
        assert media["action_id"] == action["action_id"]
        assert media["ordinal"] == 0
        assert media["occurrence_id"] not in continuation.model_dump_json()
        assert media["retention"] == "blob"
        uri = f"blobs/sha256/{digest[:2]}/{digest}"
        assert media["source"] == {
            **_source("image/png", prepared),
            "uri": uri,
            "filename": source.name,
        }
        (transform,) = media["transforms"]
        assert transform["stage"] == "attach_media"
        assert transform["after"] == {
            "source": _source("image/png", prepared),
            "width": 9,
            "height": 5,
        }
        if source_format == "PNG":
            assert "declared_mime_type" not in media
            assert transform["operation"] == "reencode"
            assert transform["reason"] == "png_resave"
            original_mime = "image/png"
        else:
            assert media["declared_mime_type"] == "image/png"
            assert transform["operation"] == "transcode"
            assert transform["reason"] == "attachment_format_selection"
            original_mime = "image/bmp"
        assert transform["before"] == {
            "source": _source(original_mime, original),
            "width": 9,
            "height": 5,
        }
        assert sum(step["source"] == "user" for step in steps) == 1
        assert action["output"] == [{"type": "text", "text": text.text}]

    # A reviewer has just the relocated v2 evidence, not the original
    # file, v1 history, provider request or private event journal.
    source.unlink()
    moved = tmp_path_factory.mktemp("review")
    shutil.copytree(tmp_path / "blobs", moved / "blobs")
    trace_path = shutil.copyfile(output, moved / output.name)
    store = MediaStore(moved)
    for row in atif.iter_raw_records(trace_path):
        store.verify(row)
    (stored_uri,) = store.verified_blob_uris()
    assert (moved / stored_uri).read_bytes() == prepared
    assert [p for p in moved.rglob("*") if p.is_file() and p != trace_path] == [moved / stored_uri]
    with Image.open(moved / stored_uri) as restored:
        assert restored.tobytes() == pixels.tobytes()
        assert "Comment" not in restored.info


def _source(mime: str, raw: bytes) -> dict[str, Any]:
    return {
        "media_type": mime,
        "digest": f"urn:sha256:{hashlib.sha256(raw).hexdigest()}",
        "size_bytes": len(raw),
    }


def _tool_media(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row["extension"]["data"]
        for row in rows
        if row["type"] == "extension" and row["extension"]["data"]["kind"] == "tool_media"
    ]


async def test_binary_attachment_retains_prepared_document_only(tmp_path: Path) -> None:
    report = tmp_path / "report.pdf"
    Image.new("RGB", (64, 48), "teal").save(report, creationDate=None, modDate=None)
    raw = report.read_bytes()
    output = tmp_path / "document.atif.jsonl"
    async with McpAgent(AgentConfig("media", instruction="Attach files.")) as agent:
        await agent.attach_llm(lambda agent, **kwargs: _ImagePassthrough(name=agent.name, **kwargs))
        agent.set_filesystem_runtime(
            LocalFilesystemRuntime(
                agent.logger, working_directory=tmp_path, model_info=agent.llm.model_info
            )
        )
        async with trace.capture_run(output):
            await agent.generate('***CALL_TOOL attach_media {"source": "report.pdf"}')

    for document, rows, _, _ in _captured_receipts(output):
        (observation,) = _tool_media(rows)
        (item,) = observation["media"]
        assert item["retention"] == "blob"
        assert item["mime_type"] == "application/pdf"
        assert item["source"]["filename"] == "report.pdf"
        assert (tmp_path / item["source"]["uri"]).read_bytes() == raw
        assert base64.b64encode(raw).decode() not in document


async def test_parallel_equal_bytes_are_distinct_staged_occurrences(tmp_path: Path) -> None:
    names = ("first.png", "second.png")
    for name in names:
        Image.new("RGB", (4, 3), "red").save(tmp_path / name)

    class ParallelAttachments(_ImagePassthrough):
        async def _apply_prompt_provider_specific(
            self,
            multipart_messages: list[PromptMessageExtended],
            request_params: RequestParams | None = None,
            tools: list[Tool] | None = None,
            is_template: bool = False,
        ) -> PromptMessageExtended:
            if multipart_messages[-1].first_text() != "Attach twice":
                return await super()._apply_prompt_provider_specific(
                    multipart_messages, request_params, tools, is_template
                )
            self.history.extend(multipart_messages, is_prompt=is_template)
            return Prompt.assistant(
                "Attaching twice",
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={
                    name: CallToolRequest(
                        params=CallToolRequestParams(
                            name="attach_media", arguments={"source": name}
                        )
                    )
                    for name in names
                },
            )

    output = tmp_path / "parallel.atif.jsonl"
    async with McpAgent(AgentConfig("media", instruction="Attach files.")) as agent:
        await agent.attach_llm(
            lambda agent, **kwargs: ParallelAttachments(name=agent.name, **kwargs)
        )
        agent.set_filesystem_runtime(
            LocalFilesystemRuntime(
                agent.logger,
                working_directory=tmp_path,
                model_info=agent.llm.model_info,
            )
        )
        async with trace.capture_run(output):
            await agent.generate("Attach twice")
        (continuation,) = [
            message
            for message in agent.message_history
            if FAST_AGENT_TOOL_MEDIA_MESSAGE in (message.channels or {})
        ]

    for _, rows, _, actions in _captured_receipts(output):
        (observation,) = _tool_media(rows)
        assert observation["count"] == 2
        first, second = observation["media"]
        assert first["source"]["uri"] == second["source"]["uri"]
        assert {first["source"]["filename"], second["source"]["filename"]} == set(names)
        assert first["retention"] == second["retention"] == "blob"
        (blob,) = (tmp_path / "blobs" / "sha256").glob("*/*")
        assert blob == tmp_path / first["source"]["uri"]
        assert hashlib.sha256(blob.read_bytes()).hexdigest() == first["sha256"]
        assert first["occurrence_id"] != second["occurrence_id"]
        assert first["action_id"] != second["action_id"]

        for media in (first, second):
            block = continuation.content[media["index"]]
            assert isinstance(block, ImageContent) and block.meta
            name = block.meta[IMAGE_DISPLAY_META]["label"]
            assert media["source"]["filename"] == name
            (action,) = [action for action in actions if name in action["output"][0]["text"]]
            assert media["action_id"] == action["action_id"]
            assert media["ordinal"] == 0
            assert "transforms" not in media


@pytest.mark.parametrize("exclude_error", [False, True])
async def test_nested_attachments_reference_nested_action_receipts(
    tmp_path: Path, exclude_error: bool
) -> None:
    image = tmp_path / "picture.png"
    Image.new("RGB", (4, 3), "red").save(image)
    environment = LocalEnvironment(logger=get_logger(__name__), working_directory=tmp_path)
    settings = Settings(
        ptc=ProgrammaticToolCallingSettings(enabled=True),
        shell_execution=ShellSettings(enable_attach_media="on"),
    )
    output = tmp_path / "nested.atif.jsonl"
    try:
        async with McpAgent(
            AgentConfig(name="media", instruction="Attach files.", servers=[], shell=True),
            shell_environment=environment,
            context=Context(config=settings, server_registry=ServerRegistry(settings)),
        ) as agent:
            await agent.attach_llm(
                lambda agent, **kwargs: _ImagePassthrough(name=agent.name, **kwargs)
            )
            args = {
                "code": (
                    "await attach_media(source='picture.png', name='nested first')\n"
                    "await attach_media(source='picture.png', name='nested second')\n"
                    "'done'"
                )
            }
            if exclude_error:
                args["code"] += "\nraise RuntimeError('excluded')"
            async with trace.capture_run(output, exclude_tool_errors=exclude_error):
                await agent.generate(f"***CALL_TOOL {PTC_TOOL_NAME} {json.dumps(args)}")
    finally:
        await environment.close()

    for _, rows, _, actions in _captured_receipts(output):
        (observation,) = _tool_media(rows)
        if exclude_error:
            assert observation["reason"] == "excluded_tool_error"
            assert observation["media"] == []
            assert hashlib.sha256(image.read_bytes()).hexdigest() not in json.dumps(rows)
            assert not (tmp_path / "blobs").exists()
            continue
        (outer,) = actions
        assert observation["count"] == 2
        first, second = observation["media"]
        assert first["source"] == second["source"]
        assert first["source"]["filename"] == image.name  # Not the nested display label.
        assert first["retention"] == second["retention"] == "blob"
        (blob,) = (tmp_path / "blobs" / "sha256").glob("*/*")
        assert blob == tmp_path / first["source"]["uri"]
        assert hashlib.sha256(blob.read_bytes()).hexdigest() == first["sha256"]
        assert first["occurrence_id"] != second["occurrence_id"]
        assert first["action_id"] != second["action_id"]
        nested_receipts = {
            extension["action_id"]: extension
            for row in rows
            if row["type"] == "extension"
            and (extension := row["extension"]["data"])["kind"] == "action.received"
        }
        for media, name in ((first, "nested first"), (second, "nested second")):
            assert media["action_id"] != outer["action_id"]
            assert media["ordinal"] == 0
            (receipt,) = nested_receipts[media["action_id"]]["output"]
            assert name in receipt["text"]


def _captured_receipts(
    output: Path,
) -> Iterator[tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]]:
    events = journal_path(output)
    assert not atif.validate(events, format="v2_events")
    assert not atif.validate(output, format="v2_trajectories")
    for path in (events, output):
        document = path.read_text()
        rows = [json.loads(line) for line in document.splitlines()]
        if path == events:
            steps = [row["event"]["step"] for row in rows if "step" in row.get("event", {})]
            actions = [
                row["event"]["action"]
                for row in rows
                if "output" in row.get("event", {}).get("action", {})
            ]
        else:
            steps = [row["step"] for row in rows if row["type"] == "step"]
            actions = [action for step in steps for action in step.get("actions", [])]
        yield document, rows, steps, actions


async def test_small_unchanged_preview_uses_detected_mime() -> None:
    buffer = BytesIO()
    Image.new("RGB", (4, 3), "red").save(buffer, format="PNG")
    data = buffer.getvalue()
    preview = image_gen._build_preview_block(data, "image/jpeg")
    assert preview and preview.mime_type == "image/png"
    assert base64.b64decode(preview.data) == data


@pytest.mark.parametrize("returned", [True, False], ids=["returned", "display-only"])
async def test_generated_image_receipt_contains_preview_not_saved_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returned: bool
) -> None:
    width, height = 2048, 128
    buffer = BytesIO()
    Image.new("RGB", (width, height), "blue").save(buffer, format="PNG")
    original = buffer.getvalue()
    encoded = base64.b64encode(original).decode("ascii")
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"data": [{"b64_json": encoded}]})
    )
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    runtime = ImageGenRuntime(
        ResolvedImageGenModel(backend="openai", model="gpt-image-2.6-flare"),
        settings=Settings(openai=OpenAISettings(api_key="fixture", base_url="https://image.test")),
        working_dir=tmp_path,
        supports_vision=lambda: returned,
    )
    output = tmp_path / "generation.atif.jsonl"
    name = GENERATE_IMAGE_TOOL_NAME
    async with trace.capture_run(output):
        trace.model_returned(
            Prompt.assistant(
                "Generating an image",
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={"call": CallToolRequest(params=CallToolRequestParams(name=name))},
            )
        )
        with trace.action("call", name, local=True) as receive:
            result = await runtime.call_tool(name, {"prompt": "Blue", "output_path": "full.png"})
            receive(result)

    assert not result.is_error
    assert (tmp_path / "full.png").read_bytes() == original
    preview_blocks = result.content if returned else get_tool_result_media_preview(result) or []
    (preview,) = [block for block in preview_blocks if isinstance(block, ImageContent)]
    preview_bytes = base64.b64decode(preview.data, validate=True)
    assert preview_bytes != original
    with Image.open(BytesIO(preview_bytes)) as decoded:
        assert decoded.format is not None
        assert Image.MIME[decoded.format] == preview.mime_type
        assert decoded.width < width and decoded.height < height
        assert decoded.width * height == decoded.height * width

    for document, rows, _, actions in _captured_receipts(output):
        (action,) = actions
        assert encoded not in document
        if rows[0]["meta"]["document_type"] == "trajectories":
            assert action["canonical"]["type"] == "generate_media"
            generation = action["canonical"]["generate_media"]
            assert generation["modality"] == "image" and generation["prompt"] == "Blue"
            assert generation["model"]["name"] == "gpt-image-2.6-flare"
        generated = _generation_record(rows, action)
        assert generated["source"] == _source("image/png", original)
        assert generated["retention"] == "digest_only"
        assert (generated["width"], generated["height"]) == (width, height)
        native_images = [part for part in action["output"] if part["type"] == "image"]
        expected_preview = _source(preview.mime_type, preview_bytes)
        if returned:
            (part,) = native_images
            assert generated["disposition"] == "returned_preview"
            source = part["source"]
            assert source == {**expected_preview, "uri": source["uri"]}
            uri = source["uri"]
            assert uri.startswith("blobs/sha256/")
            assert (output.parent / uri).read_bytes() == preview_bytes
            provenance = part["extensions"]["ai.fast-agent"]
            assert generated["preview_occurrence_id"] == provenance["occurrence_id"]
        else:
            assert not native_images
            assert not (tmp_path / "blobs").exists()
            assert generated["disposition"] == "display_only_preview"
            provenance = generated["preview"]
            assert provenance["source"] == expected_preview
            assert provenance["retention"] == "digest_only"
            assert preview.data not in document

        assert provenance["origin"] == "image_generation"
        assert provenance["parent_occurrence_id"] == generated["occurrence_id"]
        assert provenance["occurrence_id"] != generated["occurrence_id"]
        (transform,) = provenance["transforms"]
        assert transform["operation"] == "create_preview"
        assert "resize" in transform["changes"]
        assert transform["before"] == {
            "source": generated["source"],
            "width": width,
            "height": height,
        }
        assert transform["after"] == {
            "source": expected_preview,
            "width": decoded.width,
            "height": decoded.height,
        }
        assert "full.png" not in json.dumps(generated)


def _generation_record(rows: list[dict[str, Any]], action: dict[str, Any]) -> dict[str, Any]:
    (record,) = [
        row["extension"]["data"]
        for row in rows
        if row["type"] == "extension" and row["extension"]["data"]["kind"] == "media.generated"
    ]
    assert record["media_version"] == 1
    assert record["action_id"] == action["action_id"]
    (generated,) = record["media"]
    return generated


@pytest.mark.parametrize("supported", [True, False], ids=["preview-limit", "decode-limit"])
async def test_saved_only_generation_obs_without_a_native_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    buffer = BytesIO()
    Image.new("RGB", (32, 32), "red").save(buffer, format="PNG")
    original = buffer.getvalue()
    encoded = base64.b64encode(original).decode("ascii")
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"data": [{"b64_json": encoded}]})
    )
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    if supported:
        monkeypatch.setattr(image_gen, "DEFAULT_PREVIEW_MAX_BYTES", 1)
    else:
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 4)
    runtime = ImageGenRuntime(
        ResolvedImageGenModel(backend="openai", model="gpt-image-2.6-flare"),
        settings=Settings(openai=OpenAISettings(api_key="fixture", base_url="https://image.test")),
        working_dir=tmp_path,
    )
    output = tmp_path / "unsupported.atif.jsonl"
    name = GENERATE_IMAGE_TOOL_NAME
    async with trace.capture_run(output):
        trace.model_returned(
            Prompt.assistant(
                "Generating an image",
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={"call": CallToolRequest(params=CallToolRequestParams(name=name))},
            )
        )
        with trace.action("call", name, local=True) as receive:
            result = await runtime.call_tool(name, {"prompt": "Red", "output_path": "full.png"})
            receive(result)

    assert not result.is_error
    assert (tmp_path / "full.png").read_bytes() == original
    assert all(isinstance(block, TextContent) for block in result.content)
    for document, rows, _, actions in _captured_receipts(output):
        generated = _generation_record(rows, actions[0])
        assert generated["disposition"] == "saved_only"
        if supported:
            assert generated["reason"] == "preview_unavailable"
            assert generated["source"] == _source("image/png", original)
            assert generated["retention"] == "digest_only"
        else:
            assert generated["reason"] == "unrecognized_generated_image"
            assert "source" not in generated
            assert hashlib.sha256(original).hexdigest() not in document
        assert "preview" not in generated and "preview_occurrence_id" not in generated
        assert encoded not in document
        assert not (tmp_path / "blobs").exists()


async def test_file_mention_and_clipboard_png_bind_provenance_at_user_ingress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clipboard_image.tempfile, "gettempdir", lambda: str(tmp_path))
    pixels = Image.new("RGB", (7, 5), "blue")
    monkeypatch.setattr(ImageGrab, "grabclipboard", lambda: pixels)
    image_path = tmp_path / "original.bmp"
    pixels.save(image_path)
    original = image_path.read_bytes()
    output = tmp_path / "mentions.atif.jsonl"
    async with trace.capture_run(output):
        # Like the interactive editor, first make a PNG file and then resolve its mention.
        pasted = clipboard_image.paste_clipboard_image_to_temp_png()
        pasted_png = pasted.path.read_bytes()
        text = f"Look {build_local_attachment_token(image_path)} {build_local_attachment_token(pasted.path)}"
        parsed = parse_mentions(text)
        prompt = build_prompt_with_resources(text, await resolve_mentions(object(), parsed))
        trace.input_message(prompt)

    image_content = [block for block in prompt.content if isinstance(block, ImageContent)]
    assert len(image_content) == 2
    assert all(
        set(block.meta or {}) == {IMAGE_DISPLAY_META, "fast_agent_source_uri"}
        for block in image_content
    )
    assert not atif.validate(journal_path(output), format="v2_events")
    assert not atif.validate(output, format="v2_trajectories")
    for path in (journal_path(output), output):
        document = path.read_text()
        rows = [json.loads(line) for line in document.splitlines()]
        steps = [row.get("event", row)["step"] for row in rows if "step" in row.get("event", row)]
        (step,) = [step for step in steps if "content" in step]
        mention, clipboard = [part for part in step["content"] if part["type"] == "image"]

        mention_provenance = mention["extensions"]["ai.fast-agent"]
        assert mention_provenance["origin"] == "file_mention"
        assert mention["source"]["filename"] == "original.bmp"
        assert mention["source"]["media_type"] == "image/png"
        assert "filename" not in mention_provenance
        (transform,) = mention_provenance["transforms"]
        assert transform["operation"] == "transcode"
        assert transform["before"] == {
            "source": _source("image/bmp", original),
            "width": 7,
            "height": 5,
        }
        assert transform["after"] == {
            "source": _source("image/png", base64.b64decode(image_content[0].data)),
            "width": 7,
            "height": 5,
        }
        original_digest = hashlib.sha256(original).hexdigest()
        assert not (tmp_path / "blobs" / "sha256" / original_digest[:2] / original_digest).exists()

        clipboard_provenance = clipboard["extensions"]["ai.fast-agent"]
        assert clipboard_provenance["origin"] == "clipboard"
        assert "filename" not in clipboard["source"]
        assert clipboard_provenance["first_observed"] == "clipboard_png"
        assert clipboard_provenance["occurrence_id"] != mention_provenance["occurrence_id"]
        assert "transforms" not in clipboard_provenance
        assert clipboard["source"]["digest"] == _source("image/png", pasted_png)["digest"]
        assert (tmp_path / clipboard["source"]["uri"]).read_bytes() == pasted_png
        assert str(pasted.path) not in document
        assert str(image_path) not in document
