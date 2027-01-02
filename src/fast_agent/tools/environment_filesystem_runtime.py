"""Filesystem tools backed by an environment-owned filesystem."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

from fast_agent import trace
from fast_agent.patch.errors import ApplyPatchError
from fast_agent.tools.apply_patch_tool import extract_apply_patch_input, parse_patch_hunks
from fast_agent.tools.attach_media import (
    DEFAULT_ATTACH_MEDIA_MAX_BYTES,
    attach_media_tool_result,
    attachment_uri,
    build_attach_media_from_bytes,
    build_attach_media_link,
    is_provider_fetchable_uri,
    parse_attach_media_arguments,
)
from fast_agent.tools.edit_file_engine import edit_file as run_edit_file
from fast_agent.tools.edit_file_engine import (
    serialize_edit_file_result,
)
from fast_agent.tools.edit_file_tool import extract_edit_file_input
from fast_agent.tools.environment_patch import apply_patch_to_environment_filesystem
from fast_agent.tools.filesystem_runtime_base import FilesystemRuntimeBase, text_result
from fast_agent.tools.filesystem_tool_args import (
    parse_read_text_file_arguments,
    parse_write_text_file_arguments,
)
from fast_agent.tools.filesystem_trace import (
    environment_root,
    environment_scope,
    record_edit_result,
    record_patch,
    record_read,
)
from fast_agent.utils.text import split_lines

from .execution_environment import EnvironmentFilesystemWithBytes, ExclusiveTextCreator

if TYPE_CHECKING:
    from mcp_types import CallToolResult

    from fast_agent.llm.model_info import ModelInfo
    from fast_agent.tools.execution_environment import EnvironmentFilesystem
    from fast_agent.tools.runtime_host import RuntimeHost


class EnvironmentFilesystemRuntime(FilesystemRuntimeBase):
    """Expose existing LLM filesystem tools against an environment filesystem."""

    @property
    def filesystem(self) -> EnvironmentFilesystem:
        """The filesystem owning this runtime's paths."""
        return self._filesystem

    def __init__(
        self,
        filesystem: "EnvironmentFilesystem",
        *,
        enable_read: bool = True,
        enable_write: bool = True,
        enable_apply_patch: bool = False,
        enable_edit_file: bool = False,
        enable_attach_media: str | None = "auto",
        attach_media_max_bytes: int = DEFAULT_ATTACH_MEDIA_MAX_BYTES,
        model_info: "ModelInfo | None" = None,
        host: "RuntimeHost | None" = None,
    ) -> None:
        self._filesystem = filesystem
        super().__init__(
            tracking_source="environment",
            supports_create_only=isinstance(filesystem, ExclusiveTextCreator),
            enable_read=enable_read,
            enable_write=enable_write,
            enable_apply_patch=enable_apply_patch,
            enable_edit_file=enable_edit_file,
            enable_attach_media=enable_attach_media,
            attach_media_max_bytes=attach_media_max_bytes,
            model_info=model_info,
            host=host,
        )

    def _attach_media_enabled(self) -> bool:
        if not isinstance(self._filesystem, EnvironmentFilesystemWithBytes):
            return False
        return super()._attach_media_enabled()

    async def read_text_file(
        self, arguments: dict[str, Any] | None = None, tool_use_id: str | None = None
    ) -> CallToolResult:
        del tool_use_id
        try:
            parsed = parse_read_text_file_arguments(arguments)
            record_read(parsed, environment_scope(parsed.path, self._filesystem))
            content = await self._filesystem.read_text(parsed.path)
        except Exception as exc:
            return text_result(f"Error reading file: {exc}", is_error=True)

        if parsed.line is not None or parsed.limit is not None:
            lines = split_lines(content)
            start_index = (parsed.line - 1) if parsed.line is not None else 0
            selected = lines[start_index:]
            if parsed.limit is not None:
                selected = selected[: parsed.limit]
            content = "\n".join(selected)
        return text_result(content, is_error=False)

    async def write_text_file(
        self, arguments: dict[str, Any] | None = None, tool_use_id: str | None = None
    ) -> CallToolResult:
        del tool_use_id
        try:
            parsed = parse_write_text_file_arguments(arguments)
            trace.canonical(
                "file_write",
                path=parsed.path,
                scope=environment_scope(parsed.path, self._filesystem),
            )
            if parsed.overwrite:
                await self._filesystem.write_text(parsed.path, parsed.content)
            elif isinstance(self._filesystem, ExclusiveTextCreator):
                await self._filesystem.create_text_exclusive(parsed.path, parsed.content)
            else:
                return text_result(
                    "This filesystem does not support overwrite=false", is_error=True
                )
        except Exception as exc:
            return text_result(f"Error writing file: {exc}", is_error=True)
        return text_result(f"Successfully wrote file: {parsed.path}", is_error=False)

    async def attach_media(
        self, arguments: dict[str, Any] | None = None, tool_use_id: str | None = None
    ) -> CallToolResult:
        if not isinstance(self._filesystem, EnvironmentFilesystemWithBytes):
            return text_result(
                "Error: attach_media is not available for this environment filesystem",
                is_error=True,
            )

        try:
            parsed_args = parse_attach_media_arguments(arguments)
            source = parsed_args.source
            if is_provider_fetchable_uri(source):
                attached = build_attach_media_link(
                    source,
                    mime_type=parsed_args.mime_type,
                    name=parsed_args.name,
                    description=parsed_args.description,
                    model_info=self._model_info,
                    trace_staging=True,
                )
            else:
                environment_path = _environment_path_from_source(source)
                resolved_path = self._filesystem.resolve_path(environment_path)
                data = await self._filesystem.read_bytes(environment_path)
                attached = build_attach_media_from_bytes(
                    source=attachment_uri(resolved_path),
                    data=data,
                    mime_type=parsed_args.mime_type,
                    name=parsed_args.name,
                    model_info=self._model_info,
                    max_bytes=self._attach_media_max_bytes,
                    trace_staging=True,
                )
        except Exception as exc:
            return text_result(str(exc), is_error=True)

        self._pending_media_attachments.append(attached.block)
        return attach_media_tool_result(attached, tool_use_id=tool_use_id)

    async def edit_file(
        self, arguments: dict[str, Any] | None = None, tool_use_id: str | None = None
    ) -> CallToolResult:
        del tool_use_id
        edit_input = extract_edit_file_input(arguments)
        if edit_input is None:
            return text_result(
                (
                    "Error: 'path' and 'new_string' are required strings; "
                    "'old_string' must be a string when provided and defaults to empty "
                    "for creation"
                ),
                is_error=True,
            )

        trace.canonical(
            "file_write",
            path=edit_input.path,
            scope=environment_scope(edit_input.path, self._filesystem),
        )
        with tempfile.TemporaryDirectory(prefix="fast-agent-environment-edit-") as temp_dir:
            local_path = Path(temp_dir) / "target.txt"
            if edit_input.old_string == "":
                try:
                    if await self._filesystem.exists(edit_input.path):
                        return text_result(
                            (
                                f"File already exists: {edit_input.path}. Re-read it and "
                                "provide old_string for an exact replacement."
                            ),
                            is_error=True,
                        )
                except Exception as exc:
                    return text_result(f"Error checking file: {exc}", is_error=True)
            else:
                try:
                    local_path.write_text(
                        await self._filesystem.read_text(edit_input.path),
                        encoding="utf-8",
                        newline="",
                    )
                except Exception as exc:
                    return text_result(f"Error reading file: {exc}", is_error=True)

            result = run_edit_file(
                local_path,
                display_path=edit_input.path,
                old_string=edit_input.old_string,
                new_string=edit_input.new_string,
                replace_all=edit_input.replace_all,
            )
            if result["success"] is True:
                try:
                    with local_path.open("r", encoding="utf-8", newline="") as handle:
                        updated_content = handle.read()
                    await self._filesystem.write_text(
                        edit_input.path,
                        updated_content,
                    )
                except Exception as exc:
                    return text_result(f"Error writing file: {exc}", is_error=True)
                record_edit_result(result)
            return text_result(
                _format_jsonish(serialize_edit_file_result(result)),
                is_error=result["success"] is False,
            )

    async def apply_patch(
        self, arguments: dict[str, Any] | None = None, tool_use_id: str | None = None
    ) -> CallToolResult:
        del tool_use_id
        patch_text = extract_apply_patch_input(arguments)
        if patch_text is None:
            return text_result(
                "Error: 'input' argument is required and must be a string", is_error=True
            )

        try:
            hunks = parse_patch_hunks(patch_text)
            output = await apply_patch_to_environment_filesystem(self._filesystem, hunks)
        except ApplyPatchError as exc:
            return text_result(str(exc), is_error=True)
        except Exception as exc:
            return text_result(f"Error applying patch: {exc}", is_error=True)
        record_patch(hunks, environment_root(self._filesystem))
        return text_result(output, is_error=False)

    def metadata(self) -> dict[str, Any]:
        return {
            "type": "environment_filesystem",
            "cwd": self._filesystem.cwd,
            "tools": [tool.name for tool in self.tools],
        }


def _environment_path_from_source(source: str) -> str:
    parsed = urlparse(source)
    if parsed.scheme == "file":
        return unquote(parsed.path)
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
    return source


def _format_jsonish(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, indent=2)
