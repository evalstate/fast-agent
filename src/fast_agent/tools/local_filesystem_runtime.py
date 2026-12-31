"""Local filesystem runtime for shell-enabled agents.

Provides ACP-compatible ``read_text_file`` / ``write_text_file`` tool
implementations for non-ACP environments plus local edit tools such as
``apply_patch`` and ``edit_file``.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp_types import CallToolResult, TextContent

from fast_agent import trace
from fast_agent.patch.engine import apply_hunks_to_files, print_summary
from fast_agent.patch.errors import ApplyPatchError
from fast_agent.tools.apply_patch_tool import extract_apply_patch_input, parse_patch_hunks
from fast_agent.tools.attach_media import (
    DEFAULT_ATTACH_MEDIA_MAX_BYTES,
    attach_media_tool_result,
    build_attach_media,
    parse_attach_media_arguments,
)
from fast_agent.tools.edit_file_engine import (
    edit_file as run_edit_file,
)
from fast_agent.tools.edit_file_engine import (
    serialize_edit_file_result,
)
from fast_agent.tools.edit_file_tool import extract_edit_file_input
from fast_agent.tools.filesystem_runtime_base import FilesystemRuntimeBase, text_result
from fast_agent.tools.filesystem_tool_args import (
    is_permission_error,
    parse_read_text_file_arguments,
    parse_write_text_file_arguments,
    permission_denied_message,
)
from fast_agent.tools.filesystem_trace import (
    file_scope,
    record_edit_result,
    record_patch,
    record_read,
)
from fast_agent.utils.text import split_lines

if TYPE_CHECKING:
    from fast_agent.llm.model_info import ModelInfo
    from fast_agent.tools.runtime_host import RuntimeHost


class LocalFilesystemRuntime(FilesystemRuntimeBase):
    """Expose local filesystem tools with ACP-compatible signatures.

    Optional root_directory limits local targets including patch moves and
    attachments. It stays fixed across working directory changes. Path checks
    do not restrict shell commands or guard against concurrent tree changes.
    """

    def __init__(
        self,
        logger,
        working_directory: Path | None = None,
        *,
        root_directory: Path | None = None,
        enable_read: bool = True,
        enable_write: bool = True,
        enable_apply_patch: bool = False,
        enable_edit_file: bool = False,
        enable_attach_media: str | None = "auto",
        attach_media_max_bytes: int = DEFAULT_ATTACH_MEDIA_MAX_BYTES,
        model_info: "ModelInfo | None" = None,
        host: "RuntimeHost | None" = None,
    ) -> None:
        self._logger = logger
        self._root_directory = root_directory.resolve() if root_directory is not None else None
        self._working_directory = working_directory or self._root_directory
        super().__init__(
            tracking_source="local",
            enable_read=enable_read,
            enable_write=enable_write,
            enable_apply_patch=enable_apply_patch,
            enable_edit_file=enable_edit_file,
            enable_attach_media=enable_attach_media,
            attach_media_max_bytes=attach_media_max_bytes,
            model_info=model_info,
            host=host,
        )

    def set_working_directory(self, working_directory: Path | None) -> None:
        """Set the base for relative paths, or reset it to the configured root or process cwd."""
        self._working_directory = working_directory or self._root_directory

    @property
    def working_directory(self) -> Path:
        """Absolute directory used by local file operations."""
        return self._base_directory()

    def _base_directory(self) -> Path:
        if self._working_directory is None:
            return Path.cwd()
        if self._working_directory.is_absolute():
            return self._working_directory.resolve()
        return (Path.cwd() / self._working_directory).resolve()

    def _check_target(self, target: Path) -> None:
        if self._root_directory is not None and not target.is_relative_to(self._root_directory):
            raise ValueError("File path is outside the configured root directory")

    def _resolve_path(self, raw_path: str) -> tuple[Path, str | None]:
        candidate = Path(raw_path).expanduser()
        if candidate.is_absolute():
            resolved = candidate.resolve()
            self._check_target(resolved)
            root = self._working_directory
            if trace.enabled() and root is not None and root.is_absolute():
                try:
                    return resolved, file_scope(resolved, root.resolve())
                except (OSError, RuntimeError):
                    pass
            return resolved, None
        root = self._base_directory()
        resolved = (root / candidate).resolve()
        self._check_target(resolved)
        return resolved, file_scope(resolved, root)

    async def read_text_file(
        self, arguments: dict[str, Any] | None = None, tool_use_id: str | None = None
    ) -> CallToolResult:
        """Read a local text file, optionally slicing by line and limit."""
        del tool_use_id

        try:
            parsed = parse_read_text_file_arguments(arguments)
            resolved_path, scope = self._resolve_path(parsed.path)
        except (ValueError, OSError, RuntimeError) as exc:
            return text_result(str(exc), is_error=True)

        record_read(parsed, scope)

        try:
            content = resolved_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            self._logger.exception("Error reading file")
            if is_permission_error(exc):
                return text_result(permission_denied_message(parsed.path), is_error=True)
            return text_result(f"Error reading file: {exc}", is_error=True)

        if parsed.line is not None or parsed.limit is not None:
            lines = split_lines(content)
            start_index = (parsed.line - 1) if parsed.line is not None else 0
            end_index = start_index + parsed.limit if parsed.limit is not None else None
            content = "\n".join(lines[start_index:end_index])

        self._logger.debug(f"Read local file: {resolved_path} ({len(content)} chars)")
        return text_result(content, is_error=False)

    async def write_text_file(
        self, arguments: dict[str, Any] | None = None, tool_use_id: str | None = None
    ) -> CallToolResult:
        """Write a local text file, creating parent directories as needed."""
        del tool_use_id

        try:
            parsed = parse_write_text_file_arguments(arguments)
            resolved_path, scope = self._resolve_path(parsed.path)
        except (ValueError, OSError, RuntimeError) as exc:
            return text_result(str(exc), is_error=True)

        trace.canonical("file_write", path=parsed.path, scope=scope)
        try:
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
            resolved_path.write_text(parsed.content, encoding="utf-8", errors="replace", newline="")
        except OSError as exc:
            self._logger.exception("Error writing file")
            if is_permission_error(exc):
                return text_result(permission_denied_message(parsed.path), is_error=True)
            return text_result(f"Error writing file: {exc}", is_error=True)

        self._logger.debug(f"Wrote local file: {resolved_path} ({len(parsed.content)} chars)")
        return text_result(
            f"Successfully wrote {len(parsed.content)} characters to {parsed.path}",
            is_error=False,
        )

    async def attach_media(
        self, arguments: dict[str, Any] | None = None, tool_use_id: str | None = None
    ) -> CallToolResult:
        """Stage a local file or provider-fetchable URI as model input."""
        try:
            parsed_args = parse_attach_media_arguments(arguments)
            attached = build_attach_media(
                parsed_args.source,
                root_directory=self._root_directory,
                base_directory=self._base_directory(),
                mime_type=parsed_args.mime_type,
                name=parsed_args.name,
                description=parsed_args.description,
                model_info=self._model_info,
                max_bytes=self._attach_media_max_bytes,
                trace_staging=True,
            )
        except Exception as exc:
            self._logger.exception("Error attaching resource")
            return CallToolResult(
                content=[TextContent(type="text", text=str(exc))],
                is_error=True,
            )

        self._pending_media_attachments.append(attached.block)
        return attach_media_tool_result(attached, tool_use_id=tool_use_id)

    async def apply_patch(
        self, arguments: dict[str, Any] | None = None, tool_use_id: str | None = None
    ) -> CallToolResult:
        """Apply a patch using the local apply_patch engine."""
        del tool_use_id

        if not isinstance(arguments, dict):
            return CallToolResult(
                content=[TextContent(type="text", text="Error: arguments must be a dict")],
                is_error=True,
            )

        patch_text = extract_apply_patch_input(arguments)
        if patch_text is None:
            return CallToolResult(
                content=[
                    TextContent(
                        type="text",
                        text="Error: 'input' argument is required and must be a string",
                    )
                ],
                is_error=True,
            )

        stdout = io.StringIO()
        base_directory = self._base_directory()
        try:
            hunks = parse_patch_hunks(patch_text)
            if self._root_directory is not None:
                # Check every path before the first hunk mutates the tree.
                for hunk in hunks:
                    paths = [hunk.path]
                    if hunk.kind == "update" and hunk.move_path is not None:
                        paths.append(hunk.move_path)
                    for path in paths:
                        target = base_directory / path
                        # Deleting a link acts on the entry, reading follows it.
                        self._check_target(target.parent.resolve())
                        self._check_target(target.resolve())
            affected = apply_hunks_to_files(hunks, base_directory=base_directory)
        except (ApplyPatchError, ValueError, OSError, RuntimeError) as exc:
            self._logger.error(f"Error applying patch: {exc}")
            error_text = str(exc).strip()
            return CallToolResult(
                content=[TextContent(type="text", text=error_text)],
                is_error=True,
            )

        record_patch(hunks, base_directory)
        print_summary(affected, stdout)
        output = stdout.getvalue().strip()
        if not output:
            output = "Success. Updated the requested files."
        self._logger.debug("Applied local patch", base_directory=str(base_directory))
        return CallToolResult(
            content=[TextContent(type="text", text=output)],
            is_error=False,
        )

    async def edit_file(
        self, arguments: dict[str, Any] | None = None, tool_use_id: str | None = None
    ) -> CallToolResult:
        """Edit a local file using exact string replacement semantics."""
        del tool_use_id

        edit_input = extract_edit_file_input(arguments)
        if edit_input is None:
            return CallToolResult(
                content=[
                    TextContent(
                        type="text",
                        text=(
                            "Error: 'path' and 'new_string' are required strings; "
                            "'old_string' must be a string when provided and defaults to empty "
                            "for creation; 'replace_all' must be a boolean when provided"
                        ),
                    )
                ],
                is_error=True,
            )

        try:
            resolved_path, scope = self._resolve_path(edit_input.path)
        except (ValueError, OSError, RuntimeError) as exc:
            return text_result(str(exc), is_error=True)
        trace.canonical("file_write", path=edit_input.path, scope=scope)
        result_payload = run_edit_file(
            resolved_path,
            display_path=edit_input.path,
            old_string=edit_input.old_string,
            new_string=edit_input.new_string,
            replace_all=edit_input.replace_all,
        )
        record_edit_result(result_payload)
        structured_payload = serialize_edit_file_result(result_payload)
        payload_text = json.dumps(structured_payload, ensure_ascii=False, indent=2)
        is_error = structured_payload["success"] is False
        return CallToolResult(
            content=[TextContent(type="text", text=payload_text)],
            structured_content=structured_payload,
            is_error=is_error,
        )

    def metadata(self) -> dict[str, Any]:
        """Expose runtime metadata for tool displays and diagnostics."""
        return {
            "type": "local_filesystem",
            "tools": [tool.name for tool in self.tools],
            "working_directory": str(self._base_directory()),
        }
