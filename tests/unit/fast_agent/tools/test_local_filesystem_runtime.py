import base64
import logging
from io import BytesIO
from pathlib import Path, PureWindowsPath
from random import Random

import pytest
from mcp_types import (
    BlobResourceContents,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
)
from PIL import Image

from fast_agent.history.compaction import estimate_tokens
from fast_agent.llm.model_info import ModelInfo
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.tool_result_metadata import get_tool_result_media_preview
from fast_agent.tools import attach_media
from fast_agent.tools.apply_patch_tool import APPLY_PATCH_TOOL_NAME
from fast_agent.tools.attach_media import _classify_source
from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime
from fast_agent.types import PromptMessageExtended
from fast_agent.ui.terminal_images import extract_image_artifacts

_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _tool_by_name(runtime: LocalFilesystemRuntime, name: str):
    for tool in runtime.tools:
        if tool.name == name:
            return tool
    return None


def _model_info(*mime_types: str) -> ModelInfo:
    return ModelInfo(
        name="test-model",
        provider=Provider.GENERIC,
        context_window=None,
        max_output_tokens=None,
        tokenizes=list(mime_types),
        json_mode=None,
        reasoning=None,
    )


def test_read_text_file_tool_schema_matches_acp_signature() -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))

    tool = _tool_by_name(runtime, "read_text_file")
    assert tool is not None
    assert tool.name == "read_text_file"
    assert tool.input_schema == {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute path to the file to read.",
            },
            "line": {
                "type": "integer",
                "description": "Optional line number to start reading from (1-based).",
                "minimum": 1,
            },
            "limit": {
                "type": "integer",
                "description": "Optional maximum number of lines to read.",
                "minimum": 1,
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    }


def test_write_text_file_tool_schema_matches_acp_signature() -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))

    tool = _tool_by_name(runtime, "write_text_file")
    assert tool is not None
    assert tool.name == "write_text_file"
    assert tool.input_schema == {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute path to the file to write.",
            },
            "content": {
                "type": "string",
                "description": "The text content to write to the file.",
            },
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    }
    assert list(tool.input_schema["properties"]) == ["path", "content"]


def test_tools_property_respects_enable_flags() -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_read=False,
        enable_write=True,
    )
    assert [tool.name for tool in runtime.tools] == ["write_text_file"]

    runtime.set_enabled_tools(enable_read=True, enable_write=False, enable_apply_patch=False)
    assert [tool.name for tool in runtime.tools] == ["read_text_file"]


def test_attach_media_auto_exposes_for_attachment_capable_model() -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        model_info=_model_info("image/png"),
    )

    assert _tool_by_name(runtime, "attach_media") is not None


def test_attach_media_auto_hidden_for_text_only_model() -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        model_info=_model_info("text/plain"),
    )

    assert _tool_by_name(runtime, "attach_media") is None


def test_attach_media_classifies_remote_sources_as_links(tmp_path: Path) -> None:
    source = _classify_source(
        "https://example.com/photo.jpg",
        base_directory=tmp_path,
        mime_type=None,
        name=None,
    )

    assert source.kind == "link"
    assert source.local_path is None


def test_attach_media_classifies_local_sources_as_local(tmp_path: Path) -> None:
    image_path = tmp_path / "pixel.png"
    image_path.write_bytes(_PNG_BYTES)

    source = _classify_source(
        "pixel.png",
        base_directory=tmp_path,
        mime_type=None,
        name=None,
    )

    assert source.kind == "local"
    assert source.local_path == image_path


def test_attach_media_file_uri_localhost_resolves_local_path(tmp_path: Path) -> None:
    image_path = tmp_path / "pixel.png"
    image_path.write_bytes(_PNG_BYTES)

    source = _classify_source(
        image_path.as_uri().replace("file://", "file://localhost", 1),
        base_directory=tmp_path,
        mime_type=None,
        name=None,
    )

    assert source.kind == "local"
    assert source.local_path == image_path


def test_attach_media_file_uri_preserves_nonlocal_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Path] = {}

    def capture_local_source_info(raw_source, local_path, normalized_mime, name):
        del raw_source, normalized_mime, name
        captured["local_path"] = local_path
        raise RuntimeError("captured")

    monkeypatch.setattr(attach_media, "_local_source_info", capture_local_source_info)

    with pytest.raises(RuntimeError, match="captured"):
        _classify_source(
            "file://server/share/pixel.png",
            base_directory=tmp_path,
            mime_type=None,
            name=None,
        )

    assert captured["local_path"] == Path("//server/share/pixel.png").resolve()


@pytest.mark.asyncio
@pytest.mark.parametrize("absolute", [False, True])
async def test_attach_media_local_png_stages_image_content(tmp_path: Path, absolute: bool) -> None:
    image_path = tmp_path / "pixel.png"
    image_path.write_bytes(_PNG_BYTES)
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        working_directory=tmp_path,
        model_info=_model_info("image/png"),
    )

    result = await runtime.attach_media({"source": str(image_path) if absolute else "pixel.png"})

    assert result.is_error is False
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert len(result.content) == 1
    preview = get_tool_result_media_preview(result)
    assert preview is not None
    assert len(preview) == 1
    assert isinstance(preview[0], ImageContent)
    [artifact] = extract_image_artifacts(preview)
    assert artifact.uri == image_path.as_uri()
    pending = runtime.consume_pending_media_attachments()
    assert len(pending) == 1
    assert isinstance(pending[0], ImageContent)
    assert pending[0].mime_type == "image/png"
    assert runtime.consume_pending_media_attachments() == []


@pytest.mark.asyncio
async def test_attachment_preview_does_not_inflate_history_estimate(tmp_path: Path) -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("attachment-estimate-test"),
        enable_attach_media="on",
        working_directory=tmp_path,
        model_info=_model_info("image/png"),
    )
    # Preparation re-encodes PNGs, so vary pixel compressibility, not encoder settings.
    images = [
        Image.frombytes("RGB", (512, 512), Random(0).randbytes(512 * 512 * 3)),
        Image.new("RGB", (512, 512), color="blue"),
    ]
    estimates: list[int] = []
    preview_sizes: list[int] = []
    for image in images:
        image.save(tmp_path / "pixel.png")
        result = await runtime.attach_media({"source": "pixel.png"})
        assert not result.is_error
        preview = get_tool_result_media_preview(result)
        assert preview is not None
        assert isinstance(preview[0], ImageContent)
        preview_sizes.append(len(preview[0].data))
        serialized = result.model_dump_json()
        message = PromptMessageExtended(role="user", content=[], tool_results={"call": result})
        estimate = estimate_tokens([message])
        estimates.append(estimate)
        pending = runtime.consume_pending_media_attachments()
        assert pending == preview
        message.content.extend(pending)
        assert estimate_tokens([message]) == estimate + 2000
        assert result.model_dump_json() == serialized
        assert get_tool_result_media_preview(result) == preview
        assert runtime.consume_pending_media_attachments() == []

    assert preview_sizes[0] > preview_sizes[1] * 100
    assert estimates[0] == estimates[1]
    assert estimates[0] < 1000


@pytest.mark.asyncio
async def test_attach_media_local_pdf_stages_embedded_blob(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=_model_info("application/pdf"),
    )

    result = await runtime.attach_media({"source": pdf_path.as_uri()})

    assert result.is_error is False
    assert result.content is not None
    assert len(result.content) == 1
    assert get_tool_result_media_preview(result) is None
    pending = runtime.consume_pending_media_attachments()
    assert len(pending) == 1
    assert isinstance(pending[0], EmbeddedResource)
    assert isinstance(pending[0].resource, BlobResourceContents)
    assert pending[0].resource.mime_type == "application/pdf"


@pytest.mark.asyncio
async def test_attach_media_https_image_stages_resource_link() -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=_model_info("image/jpeg"),
    )

    result = await runtime.attach_media({"source": "https://example.com/photo.jpg"})

    assert result.is_error is False
    assert result.content is not None
    assert len(result.content) == 1
    pending = runtime.consume_pending_media_attachments()
    assert len(pending) == 1
    assert isinstance(pending[0], ResourceLink)
    assert str(pending[0].uri) == "https://example.com/photo.jpg"
    assert pending[0].mime_type == "image/jpeg"


@pytest.mark.asyncio
async def test_attach_media_trims_optional_mime_type() -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=_model_info("image/png"),
    )

    result = await runtime.attach_media(
        {
            "source": "https://example.com/download",
            "mime_type": " image/png ",
        }
    )

    assert result.is_error is False
    pending = runtime.consume_pending_media_attachments()
    assert len(pending) == 1
    assert isinstance(pending[0], ResourceLink)
    assert pending[0].mime_type == "image/png"


@pytest.mark.asyncio
async def test_attach_media_ignores_blank_optional_name(tmp_path: Path) -> None:
    image_path = tmp_path / "pixel.png"
    image_path.write_bytes(_PNG_BYTES)
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=_model_info("image/png"),
    )

    result = await runtime.attach_media(
        {
            "source": str(image_path),
            "name": "   ",
        }
    )

    assert result.is_error is False
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert "Staged pixel.png as embedded image/png media input" in result.content[0].text


@pytest.mark.asyncio
async def test_attach_media_youtube_url_stages_video_resource_link() -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=_model_info("video/mp4"),
    )

    result = await runtime.attach_media({"source": "https://WWW.YouTube.com/watch?v=dQw4w9WgXcQ"})

    assert result.is_error is False
    assert result.content is not None
    assert len(result.content) == 1
    pending = runtime.consume_pending_media_attachments()
    assert len(pending) == 1
    assert isinstance(pending[0], ResourceLink)
    assert pending[0].mime_type == "video/mp4"


@pytest.mark.asyncio
async def test_attach_media_rejects_google_remote_pdf_link() -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=ModelInfo(
            name="Gemini-Test",
            provider=Provider.GOOGLE,
            context_window=None,
            max_output_tokens=None,
            tokenizes=["application/pdf"],
            json_mode=None,
            reasoning=None,
        ),
    )

    result = await runtime.attach_media({"source": "https://example.com/report.pdf"})

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert "remote PDF links" in result.content[0].text


@pytest.mark.asyncio
async def test_attach_media_rejects_unsupported_mime_for_model(tmp_path: Path) -> None:
    image_path = tmp_path / "pixel.png"
    image_path.write_bytes(_PNG_BYTES)
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=_model_info("application/pdf"),
    )

    result = await runtime.attach_media({"source": str(image_path)})

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert (
        "does not support embedded attachments with MIME type 'image/png'" in result.content[0].text
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target_mime", "magic"),
    [
        ("image/png", b"\x89PNG\r\n\x1a\n"),
        ("image/jpeg", b"\xff\xd8\xff"),
    ],
)
async def test_attach_media_converts_unsupported_local_image(
    tmp_path: Path,
    target_mime: str,
    magic: bytes,
) -> None:
    image_path = tmp_path / "screen.ppm"
    image_path.write_bytes(b"P6\n1 1\n255\n\x00\x00\x00")
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=_model_info(target_mime),
    )

    result = await runtime.attach_media(
        {
            "source": str(image_path),
        }
    )

    assert result.is_error is False
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert (
        f"Converted screen.ppm from image/x-portable-anymap to {target_mime}"
        in result.content[0].text
    )
    pending = runtime.consume_pending_media_attachments()
    assert len(pending) == 1
    assert isinstance(pending[0], ImageContent)
    assert pending[0].mime_type == target_mime
    assert base64.b64decode(pending[0].data).startswith(magic)


@pytest.mark.asyncio
async def test_attach_media_rejects_oversized_local_file(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        attach_media_max_bytes=4,
        model_info=_model_info("application/pdf"),
    )

    result = await runtime.attach_media({"source": str(pdf_path)})

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == (
        "Error: attachment is 9 B; maximum inline attachment size is 4 B"
    )


def test_attach_media_rejects_boolean_size_limits(tmp_path: Path) -> None:
    image_path = tmp_path / "pixel.png"
    image_path.write_bytes(_PNG_BYTES)

    with pytest.raises(ValueError, match="integer greater than or equal to 1"):
        LocalFilesystemRuntime(
            logging.getLogger("local-filesystem-runtime-test"),
            enable_attach_media="on",
            attach_media_max_bytes=True,
            model_info=_model_info("image/png"),
        )

    with pytest.raises(ValueError, match="integer greater than or equal to 1"):
        attach_media.build_attach_media(
            str(image_path),
            base_directory=tmp_path,
            model_info=_model_info("image/png"),
            max_bytes=False,
        )


@pytest.mark.asyncio
async def test_attach_media_rejects_internal_resource_uri() -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=_model_info("application/pdf"),
    )

    result = await runtime.attach_media({"source": "internal://fast-agent/example.pdf"})

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert "use get_resource" in result.content[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "expected_error"),
    [
        (None, "Error: arguments must be a dict"),
        ({}, "Error: 'source' argument is required and must be a string"),
        ({"source": "   "}, "Error: 'source' argument is required and must be a string"),
        ({"source": "x", "mime_type": 1}, "Error: 'mime_type' must be a string"),
        ({"source": "x", "name": 1}, "Error: 'name' must be a string"),
        ({"source": "x", "description": 1}, "Error: 'description' must be a string"),
    ],
)
async def test_attach_media_rejects_invalid_arguments(
    arguments: dict[str, object] | None,
    expected_error: str,
) -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=_model_info("image/png"),
    )

    result = await runtime.attach_media(arguments)

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == expected_error


def test_set_enabled_tools_preserves_edit_file_flag_when_omitted() -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_read=False,
        enable_write=False,
        enable_edit_file=True,
    )

    runtime.set_enabled_tools(enable_read=True, enable_write=False, enable_apply_patch=False)

    assert [tool.name for tool in runtime.tools] == ["read_text_file", "edit_file"]


@pytest.mark.asyncio
async def test_edit_file_creates_missing_local_file(tmp_path: Path) -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        working_directory=tmp_path,
        enable_edit_file=True,
    )

    result = await runtime.edit_file({"path": "nested/created.txt", "new_string": "created\n"})

    assert result.is_error is False
    assert result.structured_content is not None
    assert result.structured_content["created"] is True
    assert (tmp_path / "nested/created.txt").read_text() == "created\n"


@pytest.mark.asyncio
async def test_read_text_file_reads_full_file(tmp_path: Path) -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))
    test_file = tmp_path / "sample.txt"
    test_file.write_text("first\nsecond\nthird\n", encoding="utf-8")

    result = await runtime.read_text_file({"path": str(test_file)})

    assert result.is_error is False
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "first\nsecond\nthird\n"


@pytest.mark.asyncio
async def test_read_text_file_supports_line_and_limit(tmp_path: Path) -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))
    test_file = tmp_path / "sample.txt"
    test_file.write_text("first\nsecond\nthird\nfourth\n", encoding="utf-8")

    result = await runtime.read_text_file(
        {"path": str(test_file), "line": 2, "limit": 2},
    )

    assert result.is_error is False
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "second\nthird"


@pytest.mark.asyncio
async def test_read_text_file_line_numbers_match_newlines_only(tmp_path: Path) -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))
    test_file = tmp_path / "sample.txt"
    test_file.write_text("first\nsec\u2028ond\fstill second\nthird\n", encoding="utf-8")

    result = await runtime.read_text_file({"path": str(test_file), "line": 2, "limit": 2})

    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "sec\u2028ond\fstill second\nthird"


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["line", "limit"])
async def test_read_text_file_rejects_boolean_line_or_limit(
    tmp_path: Path,
    field: str,
) -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))
    test_file = tmp_path / "sample.txt"
    test_file.write_text("first\nsecond\nthird\n", encoding="utf-8")

    result = await runtime.read_text_file({"path": str(test_file), field: True})

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert (
        result.content[0].text
        == f"Error: '{field}' argument must be an integer greater than or equal to 1"
    )


@pytest.mark.asyncio
async def test_read_text_file_rejects_whitespace_only_path() -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))

    result = await runtime.read_text_file({"path": "   "})

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "Error: 'path' argument is required and must be a string"


@pytest.mark.asyncio
async def test_read_text_file_resolves_relative_paths_from_working_directory(
    tmp_path: Path,
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    nested_dir = project_dir / "nested"
    nested_dir.mkdir()
    test_file = nested_dir / "sample.txt"
    test_file.write_text("relative content", encoding="utf-8")

    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        working_directory=project_dir,
    )

    result = await runtime.read_text_file({"path": "nested/sample.txt"})

    assert result.is_error is False
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "relative content"


@pytest.mark.asyncio
async def test_read_text_file_reports_stable_permission_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))

    def deny_read(self: Path, *args, **kwargs) -> str:
        del self, args, kwargs
        raise PermissionError("blocked")

    monkeypatch.setattr(Path, "read_text", deny_read)

    result = await runtime.read_text_file({"path": "secret.txt"})

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "Permission denied for file: secret.txt."


@pytest.mark.asyncio
async def test_write_text_file_writes_file_successfully(tmp_path: Path) -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))
    output_file = tmp_path / "output.txt"

    result = await runtime.write_text_file(
        {"path": str(output_file), "content": "hello world"},
    )

    assert result.is_error is False
    assert output_file.read_text(encoding="utf-8") == "hello world"
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == f"Successfully wrote 11 characters to {output_file}"


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["first\nsecond\n", "first\r\nsecond\r\n", "first\rsecond\r"])
async def test_write_text_file_preserves_newlines(tmp_path: Path, content: str) -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))
    target = tmp_path / "line-endings.txt"

    result = await runtime.write_text_file({"path": str(target), "content": content})

    assert result.is_error is False
    assert target.read_bytes() == content.encode("utf-8")


@pytest.mark.asyncio
async def test_write_text_file_creates_parent_directories(tmp_path: Path) -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))
    output_file = tmp_path / "nested" / "dir" / "output.txt"

    result = await runtime.write_text_file(
        {"path": str(output_file), "content": "nested"},
    )

    assert result.is_error is False
    assert output_file.exists()
    assert output_file.read_text(encoding="utf-8") == "nested"


@pytest.mark.asyncio
async def test_write_text_file_overwrites_existing_content(tmp_path: Path) -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))
    output_file = tmp_path / "output.txt"
    output_file.write_text("old", encoding="utf-8")

    result = await runtime.write_text_file(
        {"path": str(output_file), "content": "new"},
    )

    assert result.is_error is False
    assert output_file.read_text(encoding="utf-8") == "new"


@pytest.mark.asyncio
async def test_write_text_file_invalid_args_returns_error() -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))

    invalid_results = [
        await runtime.write_text_file(None),
        await runtime.write_text_file({"path": "file.txt"}),
        await runtime.write_text_file({"path": "", "content": "x"}),
        await runtime.write_text_file({"path": "   ", "content": "x"}),
        await runtime.write_text_file({"path": "file.txt", "content": 123}),
    ]

    for result in invalid_results:
        assert result.is_error is True
        assert result.content is not None
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text.startswith("Error:")


@pytest.mark.asyncio
async def test_write_text_file_resolves_relative_paths_from_working_directory(
    tmp_path: Path,
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()

    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        working_directory=project_dir,
    )

    result = await runtime.write_text_file(
        {"path": "nested/output.txt", "content": "relative write"},
    )

    output_file = project_dir / "nested" / "output.txt"
    assert result.is_error is False
    assert output_file.exists()
    assert output_file.read_text(encoding="utf-8") == "relative write"


@pytest.mark.asyncio
async def test_write_text_file_reports_stable_permission_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))

    def deny_write(self: Path, *args, **kwargs) -> int:
        del self, args, kwargs
        raise PermissionError("blocked")

    monkeypatch.setattr(Path, "write_text", deny_write)

    result = await runtime.write_text_file({"path": "secret.txt", "content": "x"})

    assert result.is_error is True
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "Permission denied for file: secret.txt."


def test_apply_patch_tool_schema_uses_input_field() -> None:
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_apply_patch=True,
    )

    tool = _tool_by_name(runtime, APPLY_PATCH_TOOL_NAME)
    assert tool is not None
    assert tool.name == APPLY_PATCH_TOOL_NAME
    assert tool.input_schema == {
        "type": "object",
        "properties": {
            "input": {
                "type": "string",
                "description": (
                    "Patch text in apply_patch format beginning with "
                    "'*** Begin Patch' and ending with '*** End Patch'."
                ),
            }
        },
        "required": ["input"],
        "additionalProperties": False,
    }
    assert tool.meta is not None
    assert "fast-agent/openai.responses_custom_tool" in tool.meta
    tool_payload = tool.model_dump(mode="json", by_alias=True, exclude_none=True)
    assert "_meta" in tool_payload
    assert "fast-agent/openai.responses_custom_tool" in tool_payload["_meta"]


@pytest.mark.asyncio
async def test_apply_patch_updates_file_relative_to_working_directory(tmp_path: Path) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    file_path = project_dir / "notes.txt"
    file_path.write_text("one\ntwo\n", encoding="utf-8")

    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        working_directory=project_dir,
        enable_write=False,
        enable_apply_patch=True,
    )

    patch_text = (
        "*** Begin Patch\n*** Update File: notes.txt\n@@\n-one\n+ONE\n two\n*** End Patch\n"
    )
    result = await runtime.apply_patch({"input": patch_text})

    assert result.is_error is False
    assert file_path.read_text(encoding="utf-8") == "ONE\ntwo\n"
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    assert "Success. Updated the following files:" in result.content[0].text


@pytest.mark.asyncio
async def test_apply_patch_invalid_args_returns_error() -> None:
    runtime = LocalFilesystemRuntime(logging.getLogger("local-filesystem-runtime-test"))

    invalid_results = [
        await runtime.apply_patch(None),
        await runtime.apply_patch({}),
        await runtime.apply_patch({"input": 123}),
    ]

    for result in invalid_results:
        assert result.is_error is True
        assert result.content is not None
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text.startswith("Error:")


def test_attach_media_tool_description_conditional() -> None:
    # Google/Gemini
    google_runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=ModelInfo(
            name="gemini-test",
            provider=Provider.GOOGLE,
            context_window=None,
            max_output_tokens=None,
            tokenizes=["image/png"],
            json_mode=None,
            reasoning=None,
        ),
    )
    google_tool = _tool_by_name(google_runtime, "attach_media")
    assert google_tool is not None
    assert "Gemini YouTube links" in google_tool.description
    assert "Supported MIME types for the current model: image/png." in google_tool.description
    assert "20971520 bytes" in google_tool.description
    assert "Use this for images, PDFs, audio, and video" not in google_tool.description

    # OpenAI (Non-Google)
    openai_runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=ModelInfo(
            name="gpt-4o",
            provider=Provider.OPENAI,
            context_window=None,
            max_output_tokens=None,
            tokenizes=["image/png"],
            json_mode=None,
            reasoning=None,
        ),
    )
    openai_tool = _tool_by_name(openai_runtime, "attach_media")
    assert openai_tool is not None
    assert "Gemini YouTube links" not in openai_tool.description

    gemini_named_runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        model_info=ModelInfo(
            name="Gemini-Compatible",
            provider=Provider.OPENAI,
            context_window=None,
            max_output_tokens=None,
            tokenizes=["image/png"],
            json_mode=None,
            reasoning=None,
        ),
    )
    gemini_named_tool = _tool_by_name(gemini_named_runtime, "attach_media")
    assert gemini_named_tool is not None
    assert "Gemini YouTube links" in gemini_named_tool.description


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [r"C:\assets\pixel.png", "C:/assets/pixel.png"])
async def test_attach_media_accepts_windows_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    image_path = tmp_path / "pixel.png"
    image_path.write_bytes(_PNG_BYTES)

    class WindowsFilesystemPath(PureWindowsPath):
        def expanduser(self) -> "WindowsFilesystemPath":
            return self

        def resolve(self) -> Path:
            return image_path

    def filesystem_path(value: str) -> Path | WindowsFilesystemPath:
        return WindowsFilesystemPath(value) if value == source else Path(value)

    # Use pathlib's Windows parser on every host, mapping only filesystem
    # resolution to a real PNG. The public tool, classification and staging run normally.
    monkeypatch.setattr(attach_media, "Path", filesystem_path)
    runtime = LocalFilesystemRuntime(
        logging.getLogger("local-filesystem-runtime-test"),
        enable_attach_media="on",
        working_directory=tmp_path,
        model_info=_model_info("image/png"),
    )

    result = await runtime.attach_media({"source": source})

    assert result.is_error is False
    pending = runtime.consume_pending_media_attachments()
    assert len(pending) == 1
    assert isinstance(pending[0], ImageContent)
    assert pending[0].mime_type == "image/png"
    with Image.open(BytesIO(base64.b64decode(pending[0].data))) as staged:
        assert staged.size == (1, 1)
        assert staged.convert("RGBA").tobytes() == bytes([0, 0, 0, 255])


@pytest.mark.asyncio
async def test_optional_file_root_stays_fixed_across_cwd_changes(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "other.png"
    outside.write_bytes(_PNG_BYTES)
    logger = logging.getLogger("file-root")
    runtime = LocalFilesystemRuntime(logger, root_directory=root)
    assert not (await runtime.write_text_file({"path": "ok", "content": "yes"})).is_error
    assert (root / "ok").read_text() == "yes"
    assert (await runtime.read_text_file({"path": "../other.png"})).is_error
    assert (await runtime.attach_media({"source": outside.as_uri()})).is_error
    assert (await runtime.edit_file({"path": str(outside), "new_string": "new"})).is_error
    runtime.set_working_directory(tmp_path)
    assert (await runtime.write_text_file({"path": "other.png", "content": "no"})).is_error
    assert outside.read_bytes() == _PNG_BYTES
    runtime.set_working_directory(None)
    assert not (await runtime.read_text_file({"path": "ok"})).is_error
    unrestricted = LocalFilesystemRuntime(logger, working_directory=root)
    assert not (await unrestricted.write_text_file({"path": "../new", "content": "ok"})).is_error


@pytest.mark.asyncio
async def test_root_checks_patch_moves_before_writing_any_hunk(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "old").write_text("before\n")
    runtime = LocalFilesystemRuntime(logging.getLogger("file-root"), root_directory=root)
    patch = (
        "*** Begin Patch\n*** Add File: new\n+ok\n*** Update File: old\n"
        "*** Move to: ../moved\n@@\n-before\n+after\n*** End Patch\n"
    )
    result = await runtime.apply_patch({"input": patch})
    assert result.is_error and result.content and isinstance(result.content[0], TextContent)
    assert "outside the configured root" in result.content[0].text
    assert not (root / "new").exists()
    assert not (tmp_path / "moved").exists()
    assert (root / "old").read_text() == "before\n"


@pytest.mark.asyncio
async def test_root_checks_resolved_symlink_targets(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    try:
        (root / "alias").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    runtime = LocalFilesystemRuntime(logging.getLogger("file-root"), root_directory=root)
    assert (await runtime.write_text_file({"path": "alias/file", "content": "x"})).is_error
    assert not (tmp_path / "file").exists()
