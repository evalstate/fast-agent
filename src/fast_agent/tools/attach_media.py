"""Build MCP attachment blocks for local files and provider-fetchable URIs."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote, unquote, urlparse

from mcp_types import (
    BlobResourceContents,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
)
from PIL import Image
from pydantic import ByteSize

from fast_agent import trace
from fast_agent.constants import FAST_AGENT_PTC_VALUE, IMAGE_DISPLAY_META
from fast_agent.io.path_uri import file_uri_to_path
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.mime_utils import (
    guess_mime_type,
    is_image_mime_type,
    is_text_mime_type,
    normalize_mime_type,
)
from fast_agent.mcp.tool_result_metadata import set_tool_result_media_preview
from fast_agent.tools.filesystem_tool_args import (
    coerce_optional_string_argument,
    coerce_required_string_argument,
    coerce_tool_arguments,
)
from fast_agent.tools.invocation_context import is_programmatic_tool_call
from fast_agent.trace.runtime import current_staging
from fast_agent.utils.numeric import positive_int_or_none
from fast_agent.utils.text import strip_casefold

if TYPE_CHECKING:
    from fast_agent.llm.model_info import ModelInfo

DEFAULT_ATTACH_MEDIA_MAX_BYTES = 20 * 1024 * 1024

ATTACHABLE_MIME_TYPES = [
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
    "application/pdf",
    "audio/mpeg",
    "audio/mp3",
    "audio/wav",
    "audio/mp4",
    "audio/webm",
    "audio/ogg",
    "video/mp4",
    "video/mpeg",
    "video/quicktime",
    "video/webm",
]

type SourceKind = Literal["link", "local"]
type NativeAttachmentOrigin = Literal["file_mention", "clipboard"]


@dataclass(frozen=True, slots=True)
class AttachMediaResult:
    """Result of converting a source into an MCP content block."""

    block: ContentBlock
    source: str
    mime_type: str
    display_name: str
    linked: bool
    converted_from_mime_type: str | None = None


@dataclass(frozen=True, slots=True)
class AttachMediaArguments:
    source: str
    mime_type: str | None = None
    name: str | None = None
    description: str | None = None


@dataclass(frozen=True, slots=True)
class _SourceInfo:
    raw_source: str
    resolved_source: str
    kind: SourceKind
    mime_type: str
    display_name: str
    local_path: Path | None = None


@dataclass(frozen=True, slots=True)
class _PreparedMedia:
    data: bytes
    mime_type: str
    original_mime_type: str
    dimensions: tuple[int, int] | None = None

    @property
    def converted_from_mime_type(self) -> str | None:
        return self.original_mime_type if self.original_mime_type != self.mime_type else None


_ATTACH_MEDIA_OPTIONAL_STRING_FIELDS = ("mime_type", "name", "description")


def parse_attach_media_arguments(arguments: dict[str, Any] | None) -> AttachMediaArguments:
    """Parse shared attach_media tool arguments."""
    payload = coerce_tool_arguments(arguments)
    source_value = coerce_required_string_argument(payload.get("source"), "source", strip=True)
    optional_values = {
        field_name: coerce_optional_string_argument(
            payload.get(field_name),
            field_name,
            include_argument_word=False,
            empty_as_none=True,
            strip=True,
        )
        for field_name in _ATTACH_MEDIA_OPTIONAL_STRING_FIELDS
    }
    return AttachMediaArguments(source=source_value, **optional_values)


def supported_attach_media_mime_types(model_info: ModelInfo | None) -> list[str]:
    """Return known attachment MIME types supported by the current model."""
    if model_info is None:
        return []

    return [
        mime_type
        for mime_type in ATTACHABLE_MIME_TYPES
        if model_info.supports_mime(mime_type, resource_source="embedded")
        or model_info.supports_mime(
            mime_type,
            resource_source="link",
        )
    ]


def model_supports_attach_media(model_info: ModelInfo | None) -> bool:
    """Return whether the model supports at least one non-text attachment MIME."""
    return bool(supported_attach_media_mime_types(model_info))


def normalize_attach_media_max_bytes(value: object) -> int:
    max_bytes = positive_int_or_none(value)
    if max_bytes is None:
        raise ValueError("attach media maximum size must be an integer greater than or equal to 1")
    return max_bytes


def build_attach_media(
    source: str,
    *,
    root_directory: Path | None = None,
    base_directory: Path,
    mime_type: str | None = None,
    name: str | None = None,
    description: str | None = None,
    model_info: ModelInfo | None = None,
    max_bytes: int = DEFAULT_ATTACH_MEDIA_MAX_BYTES,
    trace_staging: bool = False,
    native_origin: NativeAttachmentOrigin | None = None,
) -> AttachMediaResult:
    """Create an MCP attachment block for a local file or provider-fetchable URI."""
    max_byte_limit = normalize_attach_media_max_bytes(max_bytes)
    source_info = _classify_source(
        source,
        root_directory=root_directory,
        base_directory=base_directory,
        mime_type=mime_type,
        name=name,
    )

    if source_info.kind == "link":
        return _build_resolved_link(
            source_info, description=description, model_info=model_info, trace_staging=trace_staging
        )

    if (
        not is_image_mime_type(source_info.mime_type)
        and source_info.mime_type != "application/octet-stream"
    ):
        _validate_attachment(
            mime_type=source_info.mime_type,
            resource_source="embedded",
            model_info=model_info,
        )

    if source_info.local_path is None:
        raise ValueError("Error: local attachment path could not be resolved")

    size = source_info.local_path.stat().st_size
    if size > max_byte_limit:
        _raise_attachment_too_large(size, max_byte_limit)

    data = source_info.local_path.read_bytes()
    return build_attach_media_from_bytes(
        source=source_info.resolved_source,
        data=data,
        mime_type=mime_type,
        inferred_mime_type=source_info.mime_type,
        name=source_info.display_name,
        model_info=model_info,
        max_bytes=max_byte_limit,
        trace_staging=trace_staging,
        native_origin=native_origin,
    )


def build_attach_media_link(
    source: str,
    *,
    mime_type: str | None = None,
    name: str | None = None,
    description: str | None = None,
    model_info: ModelInfo | None = None,
    trace_staging: bool = False,
) -> AttachMediaResult:
    """Create an MCP attachment block for a provider-fetchable URI."""
    raw_source = source.strip()
    if not raw_source:
        raise ValueError("Error: 'source' argument is required and must be a non-empty string")

    if not is_provider_fetchable_uri(raw_source):
        parsed = urlparse(raw_source)
        if parsed.scheme == "internal":
            raise ValueError(
                "Error: attach_media does not read internal resources; use get_resource for "
                "internal:// or MCP resource URIs"
            )
        raise ValueError(
            f"Error: unsupported attachment URI scheme '{parsed.scheme}'; use get_resource for "
            "internal:// or MCP resource URIs"
        )

    resolved_mime = normalize_mime_type(mime_type) or _infer_remote_mime(raw_source)
    source_info = _SourceInfo(
        raw_source=raw_source,
        resolved_source=raw_source,
        kind="link",
        mime_type=resolved_mime,
        display_name=name or _remote_display_name(raw_source),
    )
    return _build_resolved_link(
        source_info, description=description, model_info=model_info, trace_staging=trace_staging
    )


def _build_resolved_link(
    source_info: _SourceInfo,
    *,
    description: str | None,
    model_info: ModelInfo | None,
    trace_staging: bool,
) -> AttachMediaResult:
    _validate_attachment(
        mime_type=source_info.mime_type,
        resource_source="link",
        model_info=model_info,
    )
    if (
        model_info is not None
        and model_info.provider in {Provider.GOOGLE, Provider.GOOGLE_VERTEX}
        and source_info.mime_type == "application/pdf"
    ):
        raise ValueError(
            "Error: Google attachments do not support arbitrary remote PDF links yet; "
            "attach a local PDF file instead"
        )

    block = ResourceLink(
        type="resource_link",
        uri=source_info.resolved_source,
        name=source_info.display_name,
        mime_type=source_info.mime_type,
        description=description,
    )
    if trace_staging:
        _record_staged_link(block)
    return AttachMediaResult(
        block=block,
        source=source_info.resolved_source,
        mime_type=source_info.mime_type,
        display_name=source_info.display_name,
        linked=True,
    )


def build_attach_media_from_bytes(
    *,
    source: str,
    data: bytes,
    mime_type: str | None = None,
    inferred_mime_type: str | None = None,
    name: str | None = None,
    model_info: ModelInfo | None = None,
    max_bytes: int = DEFAULT_ATTACH_MEDIA_MAX_BYTES,
    trace_staging: bool = False,
    native_origin: NativeAttachmentOrigin | None = None,
) -> AttachMediaResult:
    """Create an embedded MCP attachment block from already-read bytes."""
    max_byte_limit = normalize_attach_media_max_bytes(max_bytes)
    raw_source = source.strip()
    if not raw_source:
        raise ValueError("Error: 'source' argument is required and must be a non-empty string")

    declared_mime = normalize_mime_type(mime_type) if mime_type else None
    resolved_mime = (
        declared_mime
        or inferred_mime_type
        or ("application/octet-stream" if mime_type else guess_mime_type(raw_source))
    )
    size = len(data)
    if size > max_byte_limit:
        _raise_attachment_too_large(size, max_byte_limit)

    prepared = _prepare_image_bytes(
        raw_source,
        data,
        resolved_mime,
        model_info,
    )
    resolved_mime = prepared.mime_type
    _validate_attachment(
        mime_type=resolved_mime,
        resource_source="embedded",
        model_info=model_info,
    )
    if len(prepared.data) > max_byte_limit:
        _raise_attachment_too_large(len(prepared.data), max_byte_limit)

    encoded = base64.b64encode(prepared.data).decode("ascii")
    display_name = name or _source_display_name(raw_source)
    if is_image_mime_type(resolved_mime):
        block = ImageContent(
            type="image",
            data=encoded,
            mime_type=resolved_mime,
            meta={IMAGE_DISPLAY_META: {"label": display_name, "uri": attachment_uri(raw_source)}},
        )
    else:
        block = EmbeddedResource(
            type="resource",
            resource=BlobResourceContents(
                uri=attachment_uri(raw_source),
                blob=encoded,
                mime_type=resolved_mime,
            ),
        )

    if trace_staging:
        _record_staged_bytes(block, data, prepared, declared_mime, raw_source)
    if native_origin is not None and (staging := current_staging()) is not None:
        facts = _preparation_facts(data, prepared, declared_mime)
        if native_origin == "clipboard":
            facts["first_observed"] = "clipboard_png"
        elif filename := _attachment_filename(raw_source):
            facts["filename"] = filename
        staging.register_native(block, {"origin": native_origin, **facts})
    return AttachMediaResult(
        block=block,
        source=raw_source,
        mime_type=resolved_mime,
        display_name=display_name,
        linked=False,
        converted_from_mime_type=prepared.converted_from_mime_type,
    )


def _record_staged_link(block: ResourceLink) -> None:
    action_id = trace.current_action_id()
    if action_id is None or (staging := current_staging()) is None:
        return
    from fast_agent.trace.mapping import media_observation

    if (observation := media_observation(block)) is not None:
        staging.record(block, action_id, observation)


def _attachment_filename(source: str) -> str | None:
    """Record the input basename, not a display label, URL or clipboard temp path."""
    parsed = urlparse(source)
    if parsed.scheme and parsed.scheme != "file":
        return None
    path = unquote(parsed.path) if parsed.scheme else source
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    return name if name not in {"", ".", ".."} else None


def _record_staged_bytes(
    block: ContentBlock,
    original: bytes,
    prepared: _PreparedMedia,
    declared_mime: str | None,
    raw_source: str,
) -> None:
    action_id = trace.current_action_id()
    if action_id is None or (staging := current_staging()) is None:
        return
    from fast_agent.trace.mapping import describe_media_bytes

    observation: dict[str, object] = {"source_kind": "inline"}
    source = describe_media_bytes(prepared.mime_type, prepared.data)
    if source is not None:
        # Keep input metadata off the shared transform descriptor.
        name = _attachment_filename(raw_source)
        observation.update(
            source={**source, "filename": name} if name else source,
            mime_type=source["media_type"],
            size_bytes=source["size_bytes"],
            sha256=source["digest"].removeprefix("urn:sha256:"),
            # Keep the sidecar byte-free until the batch passes error exclusion.
            retention="digest_only",
        )

    observation.update(_preparation_facts(original, prepared, declared_mime, after_source=source))
    staging.record(block, action_id, observation)


def _preparation_facts(
    original: bytes,
    prepared: _PreparedMedia,
    declared_mime: str | None,
    *,
    after_source: dict[str, Any] | None = None,
) -> dict[str, object]:
    from fast_agent.trace.mapping import describe_media_bytes, normalize_media_type

    facts: dict[str, object] = {}
    if declared_mime and (declared := normalize_media_type(declared_mime)):
        if declared != prepared.original_mime_type:
            facts["declared_mime_type"] = declared
    dimensions = {}
    if prepared.dimensions is not None:
        width, height = prepared.dimensions
        dimensions = {"width": width, "height": height}
        facts.update(dimensions)
    if original == prepared.data:
        return facts

    after = after_source or describe_media_bytes(prepared.mime_type, prepared.data)
    if after and (before := describe_media_bytes(prepared.original_mime_type, original)):
        transcoded = prepared.converted_from_mime_type is not None
        facts["transforms"] = [
            {
                "stage": "attach_media",
                "operation": "transcode" if transcoded else "reencode",
                "reason": "attachment_format_selection" if transcoded else "png_resave",
                "before": {"source": before, **dimensions},
                "after": {"source": after, **dimensions},
            }
        ]
    return facts


def _classify_source(
    source: str,
    *,
    root_directory: Path | None = None,
    base_directory: Path,
    mime_type: str | None,
    name: str | None,
) -> _SourceInfo:
    raw_source = source.strip()
    if not raw_source:
        raise ValueError("Error: 'source' argument is required and must be a non-empty string")

    normalized_mime = normalize_mime_type(mime_type) if mime_type else None

    def local_source(path: Path) -> _SourceInfo:
        resolved = (path if path.is_absolute() else base_directory / path).resolve()
        if root_directory is not None and not resolved.is_relative_to(root_directory):
            raise ValueError("Attachment is outside the configured root directory")
        return _local_source_info(raw_source, resolved, normalized_mime, name)

    local_path = Path(raw_source).expanduser()
    if local_path.is_absolute():
        return local_source(local_path)

    parsed = urlparse(raw_source)

    if parsed.scheme == "file":
        return local_source(file_uri_to_path(parsed).expanduser())

    if is_provider_fetchable_uri(raw_source):
        inferred_mime = normalized_mime or _infer_remote_mime(raw_source)
        display_name = name or _remote_display_name(raw_source)
        return _SourceInfo(
            raw_source=raw_source,
            resolved_source=raw_source,
            kind="link",
            mime_type=inferred_mime,
            display_name=display_name,
        )

    if parsed.scheme:
        if parsed.scheme == "internal":
            raise ValueError(
                "Error: attach_media does not read internal resources; use get_resource for "
                "internal:// or MCP resource URIs"
            )
        raise ValueError(
            f"Error: unsupported attachment URI scheme '{parsed.scheme}'; use get_resource for "
            "internal:// or MCP resource URIs"
        )

    return local_source(local_path)


def _validate_attachment(
    *,
    mime_type: str,
    resource_source: Literal["embedded", "link"],
    model_info: ModelInfo | None,
) -> None:
    if is_text_mime_type(mime_type):
        raise ValueError(
            f"Error: '{mime_type}' is text content; read text/code files as text instead"
        )

    if model_info is not None and not model_info.supports_mime(
        mime_type,
        resource_source=resource_source,
    ):
        raise ValueError(
            "Error: current model does not support "
            f"{resource_source} attachments with MIME type '{mime_type}'"
        )


def _raise_attachment_too_large(size: int, max_byte_limit: int) -> None:
    actual_size = ByteSize(size).human_readable(separator=" ")
    limit_size = ByteSize(max_byte_limit).human_readable(separator=" ")
    raise ValueError(
        f"Error: attachment is {actual_size}; maximum inline attachment size is {limit_size}"
    )


def attachment_uri(source: str) -> str:
    """Return a URI for an attachment source, defaulting bare paths to file://."""
    parsed = urlparse(source)
    if parsed.scheme:
        return source
    path = source if source.startswith("/") else f"/{source}"
    return f"file://{quote(path)}"


def _source_display_name(source: str) -> str:
    parsed = urlparse(source)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path)).name or source
    if parsed.scheme:
        return _remote_display_name(source)
    return Path(source).name or source


def is_provider_fetchable_uri(source: str) -> bool:
    """Return whether the source is a remote URI the model provider can fetch."""
    parsed = urlparse(source)
    return parsed.scheme in {"http", "https", "gs"} or _is_gemini_file_uri(source)


def _local_source_info(
    raw_source: str,
    local_path: Path,
    mime_type: str | None,
    name: str | None,
) -> _SourceInfo:
    if not local_path.exists():
        raise ValueError(f"Error: local attachment does not exist: {local_path}")
    if not local_path.is_file():
        raise ValueError(f"Error: local attachment is not a file: {local_path}")

    path_mime = normalize_mime_type(guess_mime_type(str(local_path)))
    with local_path.open("rb") as stream:
        content_mime = _sniff_image_mime(stream.read(16))
    actual_mime = content_mime or path_mime

    inferred_mime = mime_type or actual_mime
    if inferred_mime is None:
        inferred_mime = "application/octet-stream"

    return _SourceInfo(
        raw_source=raw_source,
        resolved_source=local_path.as_uri(),
        kind="local",
        mime_type=inferred_mime,
        display_name=name or local_path.name,
        local_path=local_path,
    )


def _prepare_image_bytes(
    source: str,
    data: bytes,
    mime_type: str,
    model_info: ModelInfo | None,
) -> _PreparedMedia:
    declared_image = is_image_mime_type(mime_type)
    if not declared_image and mime_type != "application/octet-stream":
        return _PreparedMedia(data, mime_type, mime_type)

    display_name = _source_display_name(source)
    try:
        image = Image.open(BytesIO(data))
    except (OSError, SyntaxError, ValueError) as exc:
        if not declared_image:
            return _PreparedMedia(data, mime_type, mime_type)
        raise ValueError(
            f"Error: image attachment '{display_name}' does not contain valid '{mime_type}' data"
        ) from exc

    try:
        with image:
            actual_mime = _pillow_image_mime(image)
            target_mime = _image_target_mime(mime_type, actual_mime, model_info)
            dimensions = image.size
            if actual_mime == target_mime and target_mime != "image/png":
                image.verify()
                return _PreparedMedia(data, target_mime, actual_mime, dimensions)

            image.load()
            output = BytesIO()
            converted = image.convert("RGB") if target_mime == "image/jpeg" else image
            converted.save(output, format=_PILLOW_OUTPUT_FORMATS[target_mime])
            return _PreparedMedia(output.getvalue(), target_mime, actual_mime, dimensions)
    except (OSError, SyntaxError, ValueError) as exc:
        raise ValueError(
            f"Error: image attachment '{display_name}' does not contain valid '{mime_type}' data"
        ) from exc


def _pillow_image_mime(image: Image.Image) -> str:
    if image.format is None:
        raise ValueError("image format is unknown")
    mime_type = normalize_mime_type(Image.MIME.get(image.format))
    if mime_type is not None:
        return mime_type
    return f"image/x-{image.format.casefold()}"


_PILLOW_OUTPUT_FORMATS = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/gif": "GIF",
    "image/webp": "WEBP",
}


def _image_target_mime(
    mime_type: str,
    actual_mime: str,
    model_info: ModelInfo | None,
) -> str:
    candidates = [mime_type, "image/png", "image/jpeg", "image/webp", "image/gif"]
    for candidate in candidates:
        if candidate not in _PILLOW_OUTPUT_FORMATS:
            continue
        if model_info is None or model_info.supports_mime(candidate, resource_source="embedded"):
            return candidate
    return actual_mime


def attach_media_tool_result(
    attached: AttachMediaResult, *, tool_use_id: str | None
) -> CallToolResult:
    """Build the attach_media result: staging text, image preview and the PTC program value."""
    result = CallToolResult(
        content=[TextContent(type="text", text=attach_media_staging_message(attached))],
        is_error=False,
    )
    if is_image_mime_type(attached.mime_type):
        set_tool_result_media_preview(result, [attached.block])
    if is_programmatic_tool_call(tool_use_id):
        # Staged media already reaches the next model call, so the value carries no media
        # handle: returning it from sandbox code must not attach the same media twice.
        result.meta = {
            **(result.meta or {}),
            FAST_AGENT_PTC_VALUE: {
                "staged": True,
                "name": attached.display_name,
                "mime_type": attached.mime_type,
                "source": attached.source,
                "linked": attached.linked,
            },
        }
    return result


def attach_media_staging_message(attached: AttachMediaResult) -> str:
    """Describe a staged attachment, including automatic image conversion."""
    mode = "linked" if attached.linked else "embedded"
    if attached.converted_from_mime_type is not None:
        return (
            f"Converted {attached.display_name} from {attached.converted_from_mime_type} "
            f"to {attached.mime_type} and staged it as {mode} media input for the next model call."
        )
    return (
        f"Staged {attached.display_name} as {mode} {attached.mime_type} "
        "media input for the next model call."
    )


def _sniff_image_mime(data: bytes) -> str | None:
    header = data[:16]
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "image/webp"
    if len(header) >= 3 and header[:2] in {b"P1", b"P2", b"P3", b"P4", b"P5", b"P6"}:
        if chr(header[2]).isspace():
            return "image/x-portable-pixmap"
    if header.startswith(b"BM"):
        return "image/bmp"
    return None


def _infer_remote_mime(source: str) -> str:
    if _is_youtube_url(source):
        return "video/mp4"

    parsed = urlparse(source)
    path_mime = normalize_mime_type(guess_mime_type(parsed.path))
    if path_mime and path_mime != "application/octet-stream":
        return path_mime
    return "application/octet-stream"


def _remote_display_name(source: str) -> str:
    parsed = urlparse(source)
    path_name = Path(unquote(parsed.path)).name
    if path_name:
        return path_name
    return parsed.netloc or source


def _is_gemini_file_uri(source: str) -> bool:
    return source.startswith("https://generativelanguage.googleapis.com/")


def _is_youtube_url(source: str) -> bool:
    parsed = urlparse(source)
    host = strip_casefold(parsed.netloc)
    return host in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"} or host.endswith(
        ".youtube.com"
    )
