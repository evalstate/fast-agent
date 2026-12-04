from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from rich.cells import cell_len
from rich.console import Group
from rich.markup import escape as escape_markup
from rich.syntax import Syntax
from rich.text import Text

from fast_agent.config import Settings, ShellSettings
from fast_agent.constants import FAST_AGENT_SHELL_PROCESS_METADATA
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.app_integrations import AppIntegrationKind
from fast_agent.mcp.tool_result_metadata import (
    get_tool_result_media_preview,
    tool_result_display_metadata,
)
from fast_agent.tools.apply_patch_tool import extract_apply_patch_input, is_apply_patch_tool_name
from fast_agent.tools.edit_file_tool import EDIT_FILE_TOOL_NAME
from fast_agent.tools.invocation_context import outer_tool_call_id
from fast_agent.tools.tool_sources import FAST_AGENT_TOOL_SOURCE_META, TOOL_SOURCE_LABELS
from fast_agent.ui import console
from fast_agent.ui.apply_patch_preview import (
    build_apply_patch_preview,
    build_apply_patch_preview_from_input,
    extract_non_command_args,
    format_apply_patch_preview,
    is_shell_execution_tool,
    limit_preview_lines,
    shell_syntax_language,
    style_apply_patch_preview_text,
)
from fast_agent.ui.edit_file_preview import build_edit_file_preview, format_edit_file_preview
from fast_agent.ui.message_primitives import MESSAGE_CONFIGS, MessageType
from fast_agent.ui.message_styles import build_code_rule, format_code_tool_pill_label
from fast_agent.ui.shell_output_truncation import (
    format_shell_output_line_count,
    truncate_shell_output_lines,
)
from fast_agent.ui.streaming.json_prefix import format_json_prefix
from fast_agent.ui.syntax_highlighting import (
    python_syntax_blocks,
    shell_syntax_blocks,
    shell_syntax_lexer,
    syntax_language_for_path,
)
from fast_agent.ui.tool_call_ids import format_tool_call_id
from fast_agent.ui.tool_result_preview import preview_tool_result, single_line_label
from fast_agent.utils.count_display import format_count
from fast_agent.utils.numeric import positive_int_or_none
from fast_agent.utils.path_display import fit_path_for_display
from fast_agent.utils.text import strip_str_to_none
from fast_agent.utils.tool_names import (
    POLL_PROCESS_TOOL_NAME,
    PROCESS_TOOL_NAME,
    SHELL_EXECUTION_TOOL_NAMES,
    is_read_text_file_tool_name,
    is_write_text_file_tool_name,
    normalize_tool_name,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mcp_types import CallToolResult
    from rich.console import RenderableType

    from fast_agent.mcp.app_integrations import AppServerConfig
    from fast_agent.ptc.search import ToolSearchResult
    from fast_agent.ui.console_display import ConsoleDisplay
    from fast_agent.ui.ptc_tool_display import PtcToolDisplay


@dataclass(frozen=True, slots=True)
class ShellOutputExitCodeExtraction:
    lines: list[str]
    exit_code_line: str | None


@dataclass(frozen=True, slots=True)
class LimitedReadTextOutput:
    text: str
    omitted_line_count: int


@dataclass(frozen=True, slots=True)
class PreparedToolResultContent:
    display_content: object
    source_content: object
    truncate_content: bool
    read_omitted_line_count: int = 0


@dataclass(frozen=True, slots=True)
class AppIntegrationResultDetails:
    is_app_integration_tool: bool
    resource_uri: str | None = None


@dataclass(frozen=True, slots=True)
class PreparedReadTextFileResultDisplay:
    display_content: object
    render_markdown: bool | None = None
    additional_message: Text | None = None


@dataclass(frozen=True, slots=True)
class ToolResultDisplayMetadata:
    read_text_file_path: str | None = None
    read_text_file_line: int | None = None
    read_text_file_limit: int | None = None
    transport_channel: str | None = None
    output_line_count: int | None = None


@dataclass(slots=True)
class PreparedToolCallDisplay:
    content: object
    right_info: str
    bottom_items: list[str] | None
    highlight_indexes: list[int]
    max_item_length: int | None
    truncate_content: bool = True
    render_markdown: bool | None = None
    code_language: str | None = None


@dataclass(frozen=True, slots=True)
class ToolCallDisplayRequest:
    tool_name: str
    tool_args: dict[str, Any] | None
    bottom_items: list[str] | None = None
    highlight_indexes: list[int] | None = None
    max_item_length: int | None = None
    name: str | None = None
    metadata: dict[str, Any] | None = None
    tool_call_id: str | None = None
    type_label: str = "tool call"
    source_label: str | None = None
    server_name: str | None = None
    show_hook_indicator: bool = False


@dataclass(frozen=True, slots=True)
class ToolResultDisplayRequest:
    result: "CallToolResult"
    name: str | None = None
    tool_name: str | None = None
    app_integration_config: "AppServerConfig | None" = None
    timing_ms: float | None = None
    tool_call_id: str | None = None
    type_label: str | None = None
    truncate_content: bool = True
    source_label: str | None = None
    server_name: str | None = None
    show_hook_indicator: bool = False


_TRANSPORT_METADATA_LABELS: dict[str, str] = {
    "post-json": "HTTP (JSON-RPC)",
    "post-sse": "HTTP (SSE response)",
    "get": "HTTP (GET stream)",
    "resumption": "Resumption",
    "stdio": "STDIO",
}
_COMPACT_GENERIC_ARGUMENT_ROWS = 6
_SENSITIVE_TOOL_ARGUMENT_KEYS = frozenset(
    {
        "accesstoken",
        "apikey",
        "auth",
        "authorization",
        "clientsecret",
        "cookie",
        "credentials",
        "password",
        "privatekey",
        "proxyauthorization",
        "refreshtoken",
        "secret",
        "setcookie",
        "token",
        "xapikey",
    }
)


class ToolDisplay:
    """Encapsulates rendering logic for tool calls and results."""

    def __init__(self, display: "ConsoleDisplay") -> None:
        self._display = display
        self._ptc_rendered_image_digests: dict[str, set[bytes]] = {}

    @property
    def _markup(self) -> bool:
        return self._display._markup

    def _render_tool_result_images(
        self,
        image_content: Sequence[object] | None,
        tool_call_id: str | None,
    ) -> RenderableType | None:
        parent_id = outer_tool_call_id(tool_call_id) if tool_call_id else None
        is_nested_ptc = bool(tool_call_id and parent_id and parent_id != tool_call_id)
        already_rendered = (
            self._ptc_rendered_image_digests.pop(tool_call_id, None)
            if tool_call_id and not is_nested_ptc
            else None
        )

        settings = self._display.terminal_image_settings
        if not image_content or not settings.enabled or settings.backend == "none":
            return None

        from fast_agent.ui.terminal_images import extract_image_render_items, render_image_items

        items = extract_image_render_items(image_content)
        if not items:
            return None

        if is_nested_ptc and parent_id is not None:
            digests = self._ptc_rendered_image_digests.setdefault(parent_id, set())
            for item in items:
                digests.add(hashlib.sha256(item.artifact.data).digest())
            if len(self._ptc_rendered_image_digests) > 64:
                self._ptc_rendered_image_digests.pop(next(iter(self._ptc_rendered_image_digests)))
        elif already_rendered:
            items = [
                item
                for item in items
                if hashlib.sha256(item.artifact.data).digest() not in already_rendered
            ]
            if not items:
                return None

        return render_image_items(settings, items)

    def _read_text_file_summary(self, tool_args: Mapping[str, Any]) -> str | None:
        path_value = tool_args.get("path")
        if not isinstance(path_value, str):
            return None

        stripped_path = path_value.strip()
        if not stripped_path:
            return None

        line = positive_int_or_none(tool_args.get("line"))
        limit = positive_int_or_none(tool_args.get("limit"))

        offset_suffix = f" (offset {line})." if line is not None else "."
        if limit is not None:
            prefix = f"The assistant is reading {format_shell_output_line_count(limit)} from "
        elif line is not None:
            prefix = "The assistant is reading from "
        else:
            prefix = "The assistant is reading a file from "

        max_width = max(16, console.console.size.width - len(prefix) - len(offset_suffix))
        display_path = fit_path_for_display(stripped_path, max_width)
        return f"{prefix}{display_path}{offset_suffix}"

    def _build_code_tool_call_syntax(
        self,
        tool_args: Mapping[str, Any],
        metadata: Mapping[str, Any],
    ) -> tuple[RenderableType, list[str]]:
        code_arg = str(metadata.get("code_arg") or "code")
        language = str(metadata.get("language") or "text")
        raw_code = tool_args.get(code_arg)

        if isinstance(raw_code, str):
            code_text = raw_code.rstrip()
        elif raw_code is None:
            code_text = ""
        else:
            code_text = json.dumps(raw_code, ensure_ascii=False, indent=2).rstrip()

        footer_items: list[str] = []
        for key, value in tool_args.items():
            if key == code_arg:
                continue
            rendered = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            footer_items.append(f"{key}: {rendered}")

        if language.lower() == "python":
            blocks = python_syntax_blocks(code_text, language=language)
            if len(blocks) > 1:
                return (
                    Group(
                        *(
                            Syntax(
                                block.code,
                                block.language,
                                theme=self._display.code_style,
                                line_numbers=False,
                                word_wrap=self._display.code_word_wrap,
                            )
                            for block in blocks
                        )
                    ),
                    footer_items,
                )

        return (
            Syntax(
                code_text,
                language,
                theme=self._display.code_style,
                line_numbers=False,
                word_wrap=self._display.code_word_wrap,
            ),
            footer_items,
        )

    def _configured_output_line_limit(self) -> int | None:
        shell_settings = self._shell_settings()
        if shell_settings is None:
            return None
        return shell_settings.output_display_lines

    def _shell_settings(self) -> ShellSettings | None:
        config = self._display.config
        if isinstance(config, Settings):
            return config.shell_execution
        return None

    @staticmethod
    def _display_tool_name(tool_name: str) -> str:
        if tool_name.startswith("agent__"):
            return tool_name[7:]
        return tool_name

    @staticmethod
    def _base_tool_name(tool_name: str) -> str:
        if "__" in tool_name:
            return tool_name.split("__", 1)[1]
        return ToolDisplay._display_tool_name(tool_name)

    @staticmethod
    def _metadata_source_label(metadata: Mapping[str, Any]) -> str | None:
        source = metadata.get(FAST_AGENT_TOOL_SOURCE_META)
        return TOOL_SOURCE_LABELS.get(source) if source in TOOL_SOURCE_LABELS else None

    @staticmethod
    def _compact_event_prefix(
        *,
        message_type: MessageType,
        name: str | None,
        is_error: bool = False,
        show_hook_indicator: bool = False,
    ) -> Text:
        config = MESSAGE_CONFIGS[message_type]
        color = "red" if is_error else config["block_color"]
        prefix = Text()
        prefix.append("▎", style=color)
        prefix.append(config["arrow"], style=config["arrow_style"])
        if show_hook_indicator:
            prefix.append(" ◆", style=color)
        from fast_agent.ui.progress_display import progress_display

        display_name = None if progress_display.is_default_agent_name(name) else name
        if display_name:
            prefix.append(f" {display_name}", style=color)
        return prefix

    @classmethod
    def _compact_code_rule_line(
        cls,
        *,
        message_type: MessageType,
        name: str | None,
        label: str = "",
        annotations: list[str],
        is_error: bool = False,
        show_hook_indicator: bool = False,
    ) -> Text:
        prefix = cls._compact_event_prefix(
            message_type=message_type,
            name=name,
            is_error=is_error,
            show_hook_indicator=show_hook_indicator,
        )
        prefix.append(" ")
        suffix = Text(" · ".join(annotations), style="dim") if annotations else None
        return build_code_rule(
            label,
            max_width=console.console.size.width,
            prefix=prefix,
            suffix=suffix,
        )

    @classmethod
    def _compact_event_line(
        cls,
        *,
        message_type: MessageType,
        name: str | None,
        identity: str,
        annotations: list[str],
        is_error: bool = False,
        show_hook_indicator: bool = False,
    ) -> Text:
        line = cls._compact_event_prefix(
            message_type=message_type,
            name=name,
            is_error=is_error,
            show_hook_indicator=show_hook_indicator,
        )
        line.append(f" {identity}")
        if annotations:
            line.append(" · ", style="dim")
            line.append(" · ".join(annotations), style="dim")
        return line

    @staticmethod
    def _foreground_auto_await_label(metadata: Mapping[str, Any]) -> str | None:
        value = metadata.get("foreground_auto_await_max_seconds")
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        if value <= 0:
            return "auto-await off"
        return f"auto-await max {value:g}s total"

    @staticmethod
    def _compact_tool_identity(
        *,
        tool_name: str,
        metadata: Mapping[str, Any],
        source_label: str | None,
        server_name: str | None,
    ) -> str:
        variant = metadata.get("variant")
        normalized_name = normalize_tool_name(tool_name)
        if variant == "shell":
            shell_name = str(metadata.get("shell_name") or "bash")
            shell_path = metadata.get("shell_path")
            identity = shell_name
            if isinstance(shell_path, str) and shell_path and shell_path != shell_name:
                identity += f" ({shell_path})"
            if metadata.get("background"):
                return f"{identity} | backgrounded"
            idle = metadata.get("idle_yield_seconds")
            total = metadata.get("foreground_yield_seconds")
            timeout = metadata.get("timeout_seconds")
            if timeout:
                return f"{identity} | timeout {timeout}s"
            if idle and total:
                label = f"{identity} | yield {idle}s idle / {total}s total"
                if auto_await := ToolDisplay._foreground_auto_await_label(metadata):
                    label += f" + {auto_await}"
                return label
            if idle:
                return f"{identity} | idle yield {idle}s"
            return identity
        if variant == "shell_process":
            action = str(metadata.get("action") or "process")
            if action == "list":
                return "process list"
            process_id = str(metadata.get("process_id") or "process")
            return f"process {action} {process_id}"
        if normalized_name in {POLL_PROCESS_TOOL_NAME, PROCESS_TOOL_NAME, "terminate_process"}:
            return "process"
        if is_shell_execution_tool(tool_name):
            return "bash"
        if is_read_text_file_tool_name(tool_name):
            return "file read"
        if is_write_text_file_tool_name(tool_name):
            return "file write"
        if is_apply_patch_tool_name(tool_name) or normalized_name == EDIT_FILE_TOOL_NAME:
            return f"edit {ToolDisplay._base_tool_name(tool_name)}"

        source = source_label or ToolDisplay._metadata_source_label(metadata)
        parts = ["tool"]
        if source:
            parts.append(f"({source})")
        if server_name:
            parts.append(server_name)
        parts.append(ToolDisplay._base_tool_name(tool_name))
        return " ".join(parts)

    @staticmethod
    def _compact_shell_annotations(
        metadata: Mapping[str, Any],
        *,
        tool_call_id: str | None,
    ) -> list[str]:
        annotations: list[str] = []
        working_dir = metadata.get("working_dir_display") or metadata.get("working_dir")
        if isinstance(working_dir, str) and working_dir:
            annotations.append(f"cwd: {working_dir}")
        if short_id := format_tool_call_id(tool_call_id):
            annotations.append(f"id: {short_id}")
        return annotations

    def _compact_call_annotations(
        self,
        *,
        metadata: Mapping[str, Any],
        tool_call_id: str | None,
        request_count: int,
    ) -> list[str]:
        if metadata.get("variant") == "shell":
            return self._compact_shell_annotations(metadata, tool_call_id=tool_call_id)
        annotations = [f"{request_count} requests"] if request_count > 1 else []
        if short_id := format_tool_call_id(tool_call_id):
            annotations.append(f"id: {short_id}")
        return annotations

    @staticmethod
    def _is_sensitive_tool_argument_key(key: object) -> bool:
        normalized = "".join(character for character in str(key).casefold() if character.isalnum())
        return normalized in _SENSITIVE_TOOL_ARGUMENT_KEYS

    @classmethod
    def _redact_compact_tool_arguments(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): (
                    "[REDACTED]"
                    if cls._is_sensitive_tool_argument_key(key)
                    else cls._redact_compact_tool_arguments(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [cls._redact_compact_tool_arguments(item) for item in value]
        return value

    def _compact_generic_argument_preview(self, tool_args: Mapping[str, Any]) -> Group | Syntax:
        redacted_args = self._redact_compact_tool_arguments(tool_args)
        compact_args = json.dumps(
            redacted_args,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        lines = (format_json_prefix(compact_args) or compact_args).splitlines()
        visible_lines = lines[:_COMPACT_GENERIC_ARGUMENT_ROWS]
        truncated = len(lines) > _COMPACT_GENERIC_ARGUMENT_ROWS or any(
            cell_len(line) > console.console.size.width for line in visible_lines
        )
        if truncated:
            visible_lines = lines[: _COMPACT_GENERIC_ARGUMENT_ROWS - 1]

        preview = Syntax(
            "\n".join(visible_lines),
            "json",
            theme=self._display.code_style,
            background_color="default",
            line_numbers=False,
            word_wrap=False,
        )
        if not truncated:
            return preview
        return Group(preview, Text("…", style="dim"))

    def _compact_write_text_file_preview(
        self,
        code_text: str,
        path_value: object,
        *,
        language: str,
        max_lines: int | None,
    ) -> Group:
        path = strip_str_to_none(path_value)
        preview = Syntax(
            limit_preview_lines(code_text, max_lines=max_lines),
            language or "text",
            theme=self._display.code_style,
            line_numbers=False,
            word_wrap=self._display.code_word_wrap,
        )
        renderables: list[RenderableType] = []
        if path:
            label = Text("path: ", style="dim")
            label.append(
                fit_path_for_display(path, max(1, console.console.size.width - len("path: "))),
                style="cyan",
            )
            renderables.append(label)
        renderables.append(preview)
        return Group(*renderables)

    def _show_compact_tool_call(
        self,
        *,
        prepared: PreparedToolCallDisplay,
        tool_name: str,
        tool_args: Mapping[str, Any],
        metadata: Mapping[str, Any],
        name: str | None,
        tool_call_id: str | None,
        source_label: str | None,
        server_name: str | None,
        request_count: int,
        show_hook_indicator: bool,
    ) -> None:
        annotations = self._compact_call_annotations(
            metadata=metadata,
            tool_call_id=tool_call_id,
            request_count=request_count,
        )
        if prepared.code_language is not None:
            line = self._compact_code_rule_line(
                message_type=MessageType.TOOL_CALL,
                name=name,
                label=format_code_tool_pill_label(
                    tool_name,
                    prepared.code_language,
                ),
                annotations=annotations,
                show_hook_indicator=show_hook_indicator,
            )
        else:
            identity = self._compact_tool_identity(
                tool_name=tool_name,
                metadata=metadata,
                source_label=source_label,
                server_name=server_name,
            )
            line = self._compact_event_line(
                message_type=MessageType.TOOL_CALL,
                name=name,
                identity=identity,
                annotations=annotations,
                show_hook_indicator=show_hook_indicator,
            )
        console.ensure_blocking_console()
        console.console.print(line, markup=self._markup)

        arguments = self._display.tool_display_settings.arguments
        if arguments == "none":
            return
        if is_write_text_file_tool_name(tool_name) and prepared.code_language is not None:
            raw_content = tool_args.get("content")
            code_text = raw_content if isinstance(raw_content, str) else ""
            console.console.print(
                self._compact_write_text_file_preview(
                    code_text,
                    tool_args.get("path"),
                    language=prepared.code_language,
                    max_lines=(
                        self._display.apply_patch_preview_max_lines if arguments == "auto" else None
                    ),
                )
            )
            console.console.print(
                build_code_rule(max_width=console.console.size.width),
                markup=self._markup,
            )
            return
        if (
            arguments == "auto"
            and request_count == 1
            and self._is_generic_tool(tool_name, metadata)
        ):
            console.console.print(self._compact_generic_argument_preview(tool_args))
            return
        show_specialized_body = (
            metadata.get("variant") in {"code", "shell"}
            or is_apply_patch_tool_name(tool_name)
            or normalize_tool_name(tool_name) == EDIT_FILE_TOOL_NAME
        )
        if arguments != "all" and (arguments != "auto" or not show_specialized_body):
            return
        self._display._display_content(
            prepared.content,
            prepared.truncate_content,
            False,
            MessageType.TOOL_CALL,
            check_markdown_markers=False,
            render_markdown=prepared.render_markdown,
        )
        if metadata.get("variant") == "code":
            console.console.print(
                build_code_rule(max_width=console.console.size.width),
                markup=self._markup,
            )

    @staticmethod
    def _parallel_call_identity(request: ToolCallDisplayRequest) -> tuple[str | None, ...]:
        return (
            request.name,
            request.source_label,
            request.server_name,
            request.tool_name,
        )

    @staticmethod
    def _parallel_result_identity(request: ToolResultDisplayRequest) -> tuple[str | None, ...]:
        return (
            request.name,
            request.source_label,
            request.server_name,
            request.tool_name,
        )

    @staticmethod
    def _is_generic_tool(tool_name: str | None, metadata: Mapping[str, Any] | None = None) -> bool:
        normalized_name = normalize_tool_name(tool_name)
        if metadata and metadata.get("variant") in {"code", "shell", "shell_process"}:
            return False
        return not (
            is_shell_execution_tool(tool_name)
            or is_read_text_file_tool_name(tool_name)
            or is_write_text_file_tool_name(tool_name)
            or is_apply_patch_tool_name(tool_name or "")
            or normalized_name == EDIT_FILE_TOOL_NAME
        )

    def _can_aggregate_parallel_call(self, request: ToolCallDisplayRequest) -> bool:
        return (
            self._display.tool_display_layout == "compact"
            and self._display.tool_display_settings.aggregate_parallel
            and self._display.tool_display_settings.arguments == "none"
            and not request.show_hook_indicator
            and self._is_generic_tool(request.tool_name, request.metadata)
        )

    def show_parallel_tool_calls(self, requests: "Sequence[ToolCallDisplayRequest]") -> None:
        """Render a parallel call batch, compacting identical safe requests."""
        groups: dict[tuple[str | None, ...], list[ToolCallDisplayRequest]] = {}
        for request in requests:
            if self._can_aggregate_parallel_call(request):
                groups.setdefault(self._parallel_call_identity(request), []).append(request)

        aggregated_ids = {
            id(request) for group in groups.values() if len(group) > 1 for request in group
        }
        rendered_groups: set[tuple[str | None, ...]] = set()
        for request in requests:
            identity = self._parallel_call_identity(request)
            group = groups.get(identity)
            if id(request) in aggregated_ids:
                if identity in rendered_groups:
                    continue
                rendered_groups.add(identity)
                self.show_tool_call(
                    request.tool_name,
                    request.tool_args,
                    bottom_items=request.bottom_items,
                    highlight_indexes=request.highlight_indexes,
                    max_item_length=request.max_item_length,
                    name=request.name,
                    metadata=request.metadata,
                    type_label=request.type_label,
                    source_label=request.source_label,
                    server_name=request.server_name,
                    request_count=len(group or []),
                )
                continue
            self.show_tool_call(
                request.tool_name,
                request.tool_args,
                bottom_items=request.bottom_items,
                highlight_indexes=request.highlight_indexes,
                max_item_length=request.max_item_length,
                name=request.name,
                metadata=request.metadata,
                tool_call_id=request.tool_call_id,
                type_label=request.type_label,
                source_label=request.source_label,
                server_name=request.server_name,
                show_hook_indicator=request.show_hook_indicator,
            )

    @staticmethod
    def _generic_text_result_char_count(result: "CallToolResult") -> int | None:
        from mcp_types import TextContent

        if result.is_error or result.structured_content is not None:
            return None
        if get_tool_result_media_preview(result):
            return None
        content = result.content
        text_blocks = [block for block in content if isinstance(block, TextContent)]
        if not text_blocks or len(text_blocks) != len(content):
            return None
        return sum(len(block.text) for block in text_blocks)

    def _can_aggregate_parallel_result(self, request: ToolResultDisplayRequest) -> bool:
        return (
            self._display.tool_display_layout == "compact"
            and self._display.tool_display_settings.aggregate_parallel
            and self._display.tool_display_settings.results != "all"
            and not request.show_hook_indicator
            and self._is_generic_tool(request.tool_name)
            and self._generic_text_result_char_count(request.result) is not None
        )

    def _show_compact_parallel_result(
        self,
        requests: "Sequence[ToolResultDisplayRequest]",
    ) -> None:
        first = requests[0]
        char_count = sum(
            char_count
            for request in requests
            if (char_count := self._generic_text_result_char_count(request.result)) is not None
        )
        annotations = [
            f"{format_count(len(requests), 'result')}, {format_count(char_count, 'char')}"
        ]
        timings = [request.timing_ms for request in requests if request.timing_ms is not None]
        if timings:
            annotations.append(self._display._format_elapsed(max(timings) / 1000))
        line = self._compact_event_line(
            message_type=MessageType.TOOL_RESULT,
            name=first.name,
            identity=self._compact_tool_identity(
                tool_name=first.tool_name or "tool",
                metadata={},
                source_label=first.source_label,
                server_name=first.server_name,
            ),
            annotations=annotations,
        )
        console.ensure_blocking_console()
        console.console.print(line, markup=self._markup)

    def show_parallel_tool_results(self, requests: "Sequence[ToolResultDisplayRequest]") -> None:
        """Render a parallel result batch, compacting safe generic text results."""
        groups: dict[tuple[str | None, ...], list[ToolResultDisplayRequest]] = {}
        for request in requests:
            if self._can_aggregate_parallel_result(request):
                groups.setdefault(self._parallel_result_identity(request), []).append(request)

        aggregated_ids = {
            id(request) for group in groups.values() if len(group) > 1 for request in group
        }
        rendered_groups: set[tuple[str | None, ...]] = set()
        for request in requests:
            identity = self._parallel_result_identity(request)
            group = groups.get(identity)
            if id(request) in aggregated_ids:
                if identity in rendered_groups:
                    continue
                rendered_groups.add(identity)
                self._show_compact_parallel_result(group or [])
                continue
            self.show_tool_result(
                request.result,
                name=request.name,
                tool_name=request.tool_name,
                app_integration_config=request.app_integration_config,
                timing_ms=request.timing_ms,
                tool_call_id=request.tool_call_id,
                type_label=request.type_label or "tool result",
                truncate_content=request.truncate_content,
                source_label=request.source_label,
                server_name=request.server_name,
                show_hook_indicator=request.show_hook_indicator,
            )

    def ptc_tool_display(self, name: str | None) -> PtcToolDisplay | None:
        settings = self._display.tool_display_settings
        if (
            not self._display.show_tools_enabled
            or self._display.tool_display_layout != "compact"
            or "all" in (settings.arguments, settings.results)
        ):
            return None
        from fast_agent.ui.ptc_tool_display import PtcToolDisplay

        return PtcToolDisplay(
            settings,
            lambda pending, error: self._compact_event_prefix(
                message_type=MessageType.TOOL_CALL if pending else MessageType.TOOL_RESULT,
                name=name,
                is_error=error,
            ),
            self._is_sensitive_tool_argument_key,
            self._display._format_elapsed,
            show_bash=self._shell_show_bash("bash"),
        )

    def show_tool_search(
        self,
        arguments: dict[str, Any],
        result: "ToolSearchResult",
        *,
        name: str | None,
        tool_call_id: str | None,
    ) -> None:
        if not self._display.show_tools_enabled:
            return

        settings = self._display.tool_display_settings
        if settings.layout == "full" or "all" in (settings.arguments, settings.results):
            from mcp_types import CallToolResult, TextContent

            from fast_agent.ptc.search import SEARCH_FUNCTION_NAME

            self.show_tool_call(
                SEARCH_FUNCTION_NAME,
                arguments,
                name=name,
                tool_call_id=tool_call_id,
                source_label="PTC",
            )
            self.show_tool_result(
                CallToolResult(content=[TextContent(type="text", text=result.text)]),
                name=name,
                tool_name=SEARCH_FUNCTION_NAME,
                tool_call_id=tool_call_id,
                source_label="PTC",
            )
            return

        from fast_agent.ui.ptc_tool_display import compact_ptc_width, print_compact_ptc_rows

        width = compact_ptc_width()
        header = self._compact_event_line(
            message_type=MessageType.TOOL_RESULT, name=name, identity="tool search", annotations=[]
        )
        if settings.arguments != "none":
            query = strip_str_to_none(arguments.get("query"))
            server = strip_str_to_none(arguments.get("server"))
            query_label = Text(f"“{single_line_label(query)}”", "yellow") if query else Text()
            scope_label = Text(f"@{single_line_label(server)}", "dim") if server else Text()
            if query_label and scope_label:
                scope_label.truncate(width // 3, overflow="ellipsis")
                query_label.truncate(
                    max(0, width - header.cell_len - scope_label.cell_len - 4),
                    overflow="ellipsis",
                )
            detail = Text("  ").join(label for label in (query_label, scope_label) if label)
            header.append("  ")
            header.append_text(detail or Text("browse sources", "dim"))

        outcomes: list[Text] = []
        if settings.results != "none":
            repeated = f" · {result.already_shown} already shown" if result.already_shown else ""
            summary = Text(result.status + repeated, "dim")
            sources = result.sources
            if not sources:
                if result.top_match:
                    summary.append(f" → {result.top_match}", "cyan")
                outcomes.append(summary)
            else:
                show_total = len(sources) > 1 or sources[0].status != result.status
                if show_total:
                    outcomes.append(summary)
                for source in sources[:4]:
                    top_match = source.top_match.removeprefix(f"{source.source}__")
                    row = Text.assemble(
                        single_line_label(source.source),
                        (f" · {source.status}", "dim"),
                        (f" → {top_match}", "cyan"),
                    )
                    if not show_total:
                        row.append(repeated, "dim")
                    outcomes.append(row)
                if len(sources) > 4:
                    outcomes.append(Text(format_count(len(sources) - 4, "more source"), "dim"))

        rows = [header]
        for index, outcome in enumerate(outcomes):
            branch = "╰─" if index == len(outcomes) - 1 else "├─"
            rows.append(Text.assemble((f"   {branch} ", "dim magenta"), outcome))
        for row in rows:
            row.truncate(width, overflow="ellipsis")
        print_compact_ptc_rows(*rows)

    def _compact_result_body_visible(
        self,
        *,
        result: "CallToolResult",
        tool_name: str | None,
    ) -> bool:
        result_policy = self._display.tool_display_settings.results
        if result_policy == "all":
            return True
        if is_read_text_file_tool_name(tool_name) or result_policy == "none":
            return False
        if normalize_tool_name(tool_name) in {
            POLL_PROCESS_TOOL_NAME,
            PROCESS_TOOL_NAME,
            "terminate_process",
        }:
            return True
        if is_shell_execution_tool(tool_name):
            return False
        if result.is_error:
            return True
        return False

    def _show_compact_tool_result(
        self,
        *,
        result: "CallToolResult",
        name: str | None,
        tool_name: str | None,
        status: str,
        display_content: object,
        truncate_content: bool,
        render_markdown: bool | None,
        additional_message: Text | None,
        post_content: "RenderableType | None",
        bottom_metadata: list[str] | None,
        tool_call_id: str | None,
        source_label: str | None,
        server_name: str | None,
        show_hook_indicator: bool,
        is_app_integration_tool: bool,
        structured_content: object,
        app_resource_uri: str | None,
        show_structured_content: bool = False,
    ) -> None:
        result_policy = self._display.tool_display_settings.results
        collapse_shell_exit = (
            result_policy != "all"
            and is_shell_execution_tool(tool_name)
            and additional_message is not None
            and not show_hook_indicator
            and structured_content is None
        )
        console.ensure_blocking_console()
        if collapse_shell_exit:
            console.console.print(additional_message, markup=self._markup)
            if post_content is not None:
                console.console.print(post_content, markup=self._markup)
            return

        preview = (
            preview_tool_result(result)
            if result_policy == "auto"
            and not show_structured_content
            and not is_app_integration_tool
            and post_content is None
            and self._is_generic_tool(tool_name)
            and normalize_tool_name(tool_name) != "exec_sandbox"
            else None
        )
        annotations = [preview.status if preview else status, *(bottom_metadata or [])]
        if short_id := format_tool_call_id(tool_call_id):
            annotations.append(f"id: {short_id}")
        if tool_name and normalize_tool_name(tool_name) == "exec_sandbox":
            line = self._compact_code_rule_line(
                message_type=MessageType.TOOL_RESULT,
                name=name,
                label="python (sandbox) result",
                annotations=annotations,
                is_error=result.is_error,
                show_hook_indicator=show_hook_indicator,
            )
        else:
            identity = self._compact_tool_identity(
                tool_name=tool_name or "tool",
                metadata={},
                source_label=source_label,
                server_name=server_name,
            )
            line = self._compact_event_line(
                message_type=MessageType.TOOL_RESULT,
                name=name,
                identity=identity,
                annotations=annotations,
                is_error=result.is_error,
                show_hook_indicator=show_hook_indicator,
            )
        console.console.print(line, markup=self._markup)

        show_body = self._compact_result_body_visible(result=result, tool_name=tool_name)
        if preview is not None and (body := preview.body(console.console.size.width)) is not None:
            console.console.print(body)
        if show_body:
            self._display._display_content(
                display_content,
                truncate_content,
                result.is_error,
                MessageType.TOOL_RESULT,
                check_markdown_markers=False,
                render_markdown=render_markdown,
            )
        if additional_message and (show_body or is_shell_execution_tool(tool_name)):
            console.console.print(additional_message, markup=self._markup)
        if post_content is not None:
            console.console.print(post_content, markup=self._markup)
        if is_app_integration_tool:
            self._render_app_integration_structured_content(
                structured_content=structured_content,
                resource_uri=app_resource_uri,
            )
        elif show_structured_content and structured_content is not None:
            self._render_structured_content(
                structured_content=structured_content,
                label="■ structured content",
            )

    @classmethod
    def _normalize_tool_footer_items(
        cls,
        bottom_items: list[str] | None,
        *,
        display_tool_name: str,
    ) -> list[str] | None:
        if not bottom_items:
            return bottom_items
        if len(bottom_items) != 1:
            return bottom_items
        only_item = cls._display_tool_name(bottom_items[0])
        if only_item == display_tool_name:
            return None
        return bottom_items

    @classmethod
    def _build_tool_right_info(cls, base_label: str | None, tool_call_id: str | None) -> str:
        parts: list[str] = []
        if base_label:
            parts.append(base_label)

        short_id = format_tool_call_id(tool_call_id)
        if short_id:
            parts.append(f"id: {short_id}")

        if not parts:
            return ""

        joined = " · ".join(parts)
        return f"[dim]{joined}[/dim]"

    def _shell_output_line_limit(self, tool_name: str | None) -> int | None:
        if not is_shell_execution_tool(tool_name):
            return None
        return self._configured_output_line_limit()

    def _read_text_file_output_line_limit(self, tool_name: str | None) -> int | None:
        if not is_read_text_file_tool_name(tool_name):
            return None
        return self._configured_output_line_limit()

    def _shell_show_bash(self, tool_name: str | None) -> bool:
        if not is_shell_execution_tool(tool_name):
            return True
        shell_settings = self._shell_settings()
        if shell_settings is None:
            return True
        return shell_settings.show_bash

    @staticmethod
    def _extract_exit_code_line(lines: list[str]) -> ShellOutputExitCodeExtraction:
        if not lines:
            return ShellOutputExitCodeExtraction(lines=lines, exit_code_line=None)
        for index in range(len(lines) - 1, -1, -1):
            candidate = lines[index].strip()
            if candidate.startswith(("[Exit code:", "process exit code was")):
                return ShellOutputExitCodeExtraction(
                    lines=[*lines[:index], *lines[index + 1 :]],
                    exit_code_line=candidate,
                )
        return ShellOutputExitCodeExtraction(lines=lines, exit_code_line=None)

    @staticmethod
    def _parse_exit_code_value(exit_line: str | None) -> int | None:
        if not exit_line:
            return None

        bracket_match = re.search(r"\[Exit code:\s*(-?\d+)", exit_line)
        if bracket_match:
            return int(bracket_match.group(1))

        process_match = re.search(r"process exit code was\s+(-?\d+)", exit_line)
        if process_match:
            return int(process_match.group(1))

        return None

    def _shell_exit_detail(
        self,
        *,
        no_output: bool,
        tool_call_id: str | None,
        output_line_count: int | None,
        timing_ms: float | None = None,
    ) -> str | None:
        detail_parts: list[str] = []
        if output_line_count is not None and output_line_count > 0:
            detail_parts.append(format_shell_output_line_count(output_line_count))
        if no_output:
            detail_parts.append("(no output)")
        if timing_ms is not None:
            detail_parts.append(self._display._format_elapsed(timing_ms / 1000.0))

        formatted_id = format_tool_call_id(tool_call_id)
        if formatted_id:
            detail_parts.append(f"id: {formatted_id}")

        if not detail_parts:
            return None
        return f" {' · '.join(detail_parts)}"

    @staticmethod
    def _shell_output_line_count_from_content(content) -> int | None:
        from fast_agent.mcp.helpers.content_helpers import get_text, is_text_content

        if not content or len(content) != 1 or not is_text_content(content[0]):
            return None

        text = get_text(content[0]) or ""
        lines = cast("list[str]", text.splitlines())
        extraction = ToolDisplay._extract_exit_code_line(lines)
        return len(extraction.lines)

    def _build_shell_exit_additional_message(
        self,
        *,
        content,
        source_content,
        tool_name: str | None,
        tool_call_id: str | None,
        output_line_count: int | None = None,
        timing_ms: float | None = None,
    ):
        from mcp_types import TextContent

        from fast_agent.mcp.helpers.content_helpers import get_text, is_text_content

        if not tool_name:
            return content, None
        normalized_tool_name = normalize_tool_name(tool_name)
        if normalized_tool_name not in SHELL_EXECUTION_TOOL_NAMES:
            return content, None

        if not content or len(content) != 1 or not is_text_content(content[0]):
            return content, None

        text = get_text(content[0]) or ""
        lines = cast("list[str]", text.splitlines())
        extraction = self._extract_exit_code_line(lines)
        exit_code = self._parse_exit_code_value(extraction.exit_code_line)
        if exit_code is None:
            return content, None

        line_count = output_line_count
        if line_count is None:
            line_count = self._shell_output_line_count_from_content(source_content)
        if line_count is None:
            line_count = len(extraction.lines)

        no_output = not any(line.strip() for line in extraction.lines)
        detail = self._shell_exit_detail(
            no_output=no_output,
            tool_call_id=tool_call_id,
            output_line_count=line_count,
            timing_ms=timing_ms,
        )
        additional_message = self._display.style.shell_exit_line(
            exit_code,
            detail,
        )

        if not extraction.lines:
            return "", additional_message

        rendered_text = "\n".join(extraction.lines)
        return [TextContent(type="text", text=rendered_text)], additional_message

    def _limit_shell_output_text(self, text: str, line_limit: int) -> str:
        if line_limit < 0:
            return text
        lines = text.splitlines()
        if not lines:
            return text if line_limit != 0 else ""
        if line_limit == 0:
            extraction = self._extract_exit_code_line(lines)
            return extraction.exit_code_line or ""

        extraction = self._extract_exit_code_line(lines)
        if line_limit >= len(extraction.lines):
            return text

        output_lines, _ = truncate_shell_output_lines(extraction.lines, line_limit)
        if extraction.exit_code_line:
            output_lines.append(extraction.exit_code_line)
        return "\n".join(output_lines)

    def _limit_shell_output_content(self, content, line_limit: int):
        from mcp_types import TextContent

        from fast_agent.mcp.helpers.content_helpers import get_text, is_text_content

        if not content or len(content) != 1 or not is_text_content(content[0]):
            return content
        text = get_text(content[0]) or ""
        limited = self._limit_shell_output_text(text, line_limit)
        if limited == text:
            return content
        return [TextContent(type="text", text=limited)]

    def _limit_read_text_output_text(self, text: str, line_limit: int) -> LimitedReadTextOutput:
        if line_limit < 0:
            return LimitedReadTextOutput(text=text, omitted_line_count=0)

        lines = text.splitlines()
        if line_limit == 0:
            if not lines:
                return LimitedReadTextOutput(text=text, omitted_line_count=0)
            return LimitedReadTextOutput(text="", omitted_line_count=len(lines))

        if len(lines) <= line_limit + 2:
            return LimitedReadTextOutput(text=text, omitted_line_count=0)

        start_index = 0
        while start_index < len(lines) and not lines[start_index].strip():
            start_index += 1
        if start_index >= len(lines):
            start_index = 0

        visible_lines = lines[start_index : start_index + line_limit]
        omitted_line_count = len(lines) - len(visible_lines)
        return LimitedReadTextOutput(
            text="\n".join(visible_lines),
            omitted_line_count=omitted_line_count,
        )

    def _limit_read_text_output_content(self, content, line_limit: int):
        from mcp_types import TextContent

        from fast_agent.mcp.helpers.content_helpers import get_text, is_text_content

        if not content or len(content) != 1 or not is_text_content(content[0]):
            return content, 0
        text = get_text(content[0]) or ""
        limited = self._limit_read_text_output_text(text, line_limit)
        if limited.text == text and limited.omitted_line_count == 0:
            return content, 0
        return [TextContent(type="text", text=limited.text)], limited.omitted_line_count

    @staticmethod
    def _longest_backtick_run(text: str) -> int:
        matches = re.findall(r"`+", text)
        if not matches:
            return 0
        return max(len(match) for match in matches)

    @staticmethod
    def _read_text_file_language_from_path(path_value: object) -> str | None:
        if not isinstance(path_value, str):
            return None
        return syntax_language_for_path(path_value)

    def _format_read_text_file_content_as_markdown(
        self,
        content,
        *,
        path_value: object,
    ) -> str | None:
        from fast_agent.mcp.helpers.content_helpers import get_text, is_text_content

        if not content or len(content) != 1 or not is_text_content(content[0]):
            return None

        text = get_text(content[0])
        if text is None:
            return None

        fence_length = max(3, self._longest_backtick_run(text) + 1)
        fence = "`" * fence_length
        language = self._read_text_file_language_from_path(path_value)
        opening_fence = f"{fence}{language}" if language else fence
        return f"{opening_fence}\n{text}\n{fence}"

    def _read_text_file_header_status(
        self,
        path_value: object,
        *,
        line_value: object = None,
        limit_value: object = None,
    ) -> str:
        if isinstance(path_value, str):
            stripped = path_value.strip()
            base_status = fit_path_for_display(stripped, 42) if stripped else "preview"
        else:
            base_status = "preview"

        line = positive_int_or_none(line_value)
        limit = positive_int_or_none(limit_value)

        details: list[str] = []
        if line is not None:
            details.append(f"offset {line}")
        if limit is not None:
            details.append(format_shell_output_line_count(limit))

        if not details:
            return base_status
        return f"{base_status} ({', '.join(details)})"

    @staticmethod
    def _read_text_file_more_lines_message(omitted_line_count: int) -> Text | None:
        if omitted_line_count <= 0:
            return None
        return Text(
            f"(+{format_count(omitted_line_count, 'more line')})",
            style="dim italic",
        )

    @staticmethod
    def _read_text_file_line_count_from_content(content) -> int | None:
        from fast_agent.mcp.helpers.content_helpers import get_text, is_text_content

        if not content or len(content) != 1 or not is_text_content(content[0]):
            return None
        text = get_text(content[0])
        if text is None:
            return None
        return len(text.splitlines())

    @staticmethod
    def _combine_additional_messages(
        *messages: Text | None,
    ) -> Text | None:
        present_messages = [message for message in messages if message is not None]
        if not present_messages:
            return None
        if len(present_messages) == 1:
            return present_messages[0]
        combined = Text()
        for index, message in enumerate(present_messages):
            if index:
                combined.append("\n")
            combined.append_text(message)
        return combined

    def _prepare_tool_result_content(
        self,
        *,
        content,
        structured_content: object = None,
        tool_name: str | None,
        truncate_content: bool,
        show_structured_content: bool = False,
    ) -> PreparedToolResultContent:
        source_content = content
        display_content = (
            content
            if show_structured_content
            else self._structured_tool_result_display_content(
                content=content,
                structured_content=structured_content,
            )
        )
        display_content = self._compact_managed_process_result(
            display_content,
            tool_name=tool_name,
        )
        if not truncate_content:
            return PreparedToolResultContent(
                display_content=display_content,
                source_content=source_content,
                truncate_content=truncate_content,
            )

        show_bash_output = self._shell_show_bash(tool_name)
        if not show_bash_output:
            display_content = self._compact_managed_process_result(
                self._limit_shell_output_content(content, 0),
                tool_name=tool_name,
            )
            return PreparedToolResultContent(
                display_content=display_content,
                source_content=source_content,
                truncate_content=False,
            )

        shell_line_limit = self._shell_output_line_limit(tool_name)
        if shell_line_limit is not None:
            display_content = self._compact_managed_process_result(
                self._limit_shell_output_content(content, shell_line_limit),
                tool_name=tool_name,
            )
            return PreparedToolResultContent(
                display_content=display_content,
                source_content=source_content,
                truncate_content=False,
            )

        read_line_limit = self._read_text_file_output_line_limit(tool_name)
        if read_line_limit is None:
            return PreparedToolResultContent(
                display_content=display_content,
                source_content=source_content,
                truncate_content=truncate_content,
            )

        display_content, read_omitted_line_count = self._limit_read_text_output_content(
            display_content,
            read_line_limit,
        )
        return PreparedToolResultContent(
            display_content=display_content,
            source_content=source_content,
            truncate_content=False,
            read_omitted_line_count=read_omitted_line_count,
        )

    @staticmethod
    def _compact_managed_process_result(content, *, tool_name: str | None):
        """Hide model-oriented process metadata in favor of one lifecycle line."""
        from mcp_types import TextContent

        if normalize_tool_name(tool_name) not in SHELL_EXECUTION_TOOL_NAMES:
            return content
        if (
            not isinstance(content, list)
            or len(content) != 1
            or not isinstance(content[0], TextContent)
        ):
            return content

        lines = content[0].text.splitlines()
        process_line = next(
            (line for line in lines if line.startswith("process_id: ")),
            None,
        )
        if process_line is None:
            return content
        process_id = process_line.partition(":")[2].strip()

        outcome_line = next(
            (line for line in lines if line.startswith("outcome: ")),
            None,
        )
        if outcome_line is not None:
            outcome = outcome_line.partition(":")[2].strip().replace("_", " ")
            return [TextContent(type="text", text=f"▶ {process_id} {outcome}")]

        running_index = next(
            (
                index
                for index, line in enumerate(lines)
                if line.startswith(
                    (
                        "Process is still running",
                        "Command is still running",
                        "Managed background process is still running",
                    )
                )
            ),
            None,
        )
        if running_index is not None:
            metadata = {
                key.strip(): value.strip()
                for line in lines[running_index + 1 :]
                if ":" in line
                for key, value in [line.split(":", 1)]
            }
            reason = lines[running_index]
            detail_parts = ["running"]
            if "auto-await" in reason:
                detail_parts.append("auto-await cap")
            elif "background" in reason:
                detail_parts.append("background")
            elif "no-output" in reason:
                detail_parts.append("idle yield")
            elif "foreground" in reason:
                detail_parts.append("foreground yield")
            if elapsed := metadata.get("elapsed_seconds"):
                detail_parts.append(f"{elapsed}s")
            if pid := metadata.get("os_pid"):
                detail_parts.append(f"pid {pid}")
            compact_line = f"▶ {process_id} {' • '.join(detail_parts)}"
            output_lines = lines[:running_index]
            return [
                TextContent(
                    type="text",
                    text="\n".join([*output_lines, compact_line]),
                )
            ]

        return [
            TextContent(
                type="text",
                text="\n".join(line for line in lines if line != process_line),
            )
        ]

    @staticmethod
    def _is_quiet_running_process_result(
        result: "CallToolResult",
        *,
        tool_name: str | None,
    ) -> bool:
        """Return whether a poll result contains liveness metadata but no new output."""
        from mcp_types import TextContent

        if normalize_tool_name(tool_name) != POLL_PROCESS_TOOL_NAME:
            if normalize_tool_name(tool_name) != normalize_tool_name(PROCESS_TOOL_NAME):
                return False
            process_metadata = (result.meta or {}).get(FAST_AGENT_SHELL_PROCESS_METADATA)
            if not isinstance(process_metadata, dict) or "poll_wait_sec" not in process_metadata:
                return False
        content = result.content
        if (
            not isinstance(content, list)
            or len(content) != 1
            or not isinstance(content[0], TextContent)
        ):
            return False
        lines = content[0].text.splitlines()
        return bool(lines) and lines[0].startswith(
            (
                "Process is still running",
                "Command is still running",
                "Managed background process is still running",
            )
        )

    @staticmethod
    def _structured_tool_result_display_content(
        *,
        content,
        structured_content: object = None,
    ):
        from mcp_types import TextContent

        from fast_agent.mcp.helpers.content_helpers import is_text_content

        if not (
            isinstance(structured_content, (dict, list))
            and isinstance(content, list)
            and len(content) > 1
            and all(is_text_content(item) for item in content)
        ):
            return content

        return [
            TextContent(
                type="text",
                text=json.dumps(structured_content, ensure_ascii=False, indent=2),
            )
        ]

    @staticmethod
    def _resolve_app_integration_result_details(
        *,
        has_structured: bool,
        tool_name: str | None,
        app_integration_config: "AppServerConfig | None",
    ) -> AppIntegrationResultDetails:
        if not has_structured or not tool_name or app_integration_config is None:
            return AppIntegrationResultDetails(is_app_integration_tool=False)

        for tool_cfg in app_integration_config.tools:
            if tool_cfg.tool_name == tool_name and tool_cfg.is_valid:
                resource_uri = (
                    str(tool_cfg.linked_resource_uri)
                    if tool_cfg.linked_resource_uri is not None
                    else None
                )
                return AppIntegrationResultDetails(
                    is_app_integration_tool=True,
                    resource_uri=resource_uri,
                )

        return AppIntegrationResultDetails(is_app_integration_tool=False)

    def _default_tool_result_status(self, result: "CallToolResult") -> str:
        from fast_agent.mcp.helpers.content_helpers import get_text, is_text_content

        content = self._structured_tool_result_display_content(
            content=result.content,
            structured_content=getattr(result, "structured_content", None),
        )
        if result.is_error:
            return "ERROR"

        if not content:
            return "No Content"

        if len(content) == 1 and is_text_content(content[0]):
            text_content = get_text(content[0])
            char_count = len(text_content) if text_content else 0
            return f"text ({format_count(char_count, 'char')})"

        text_count = sum(1 for item in content if is_text_content(item))
        if text_count == len(content):
            return format_count(len(content), "Text Block", "Text Blocks")

        return format_count(len(content), "Content Block", "Content Blocks")

    @staticmethod
    def _optional_string_metadata(metadata: dict[str, object], name: str) -> str | None:
        value = metadata.get(name)
        return strip_str_to_none(value)

    @staticmethod
    def _optional_int_metadata(metadata: dict[str, object], name: str) -> int | None:
        return positive_int_or_none(metadata.get(name))

    @staticmethod
    def _optional_nonnegative_int_attribute(
        metadata: dict[str, object],
        name: str,
    ) -> int | None:
        value = metadata.get(name)
        if type(value) is not int or value < 0:
            return None
        return value

    @classmethod
    def _tool_result_display_metadata(
        cls,
        result: "CallToolResult",
    ) -> ToolResultDisplayMetadata:
        metadata = dict(tool_result_display_metadata(result))
        process_metadata = (result.meta or {}).get(FAST_AGENT_SHELL_PROCESS_METADATA)
        if not isinstance(process_metadata, Mapping):
            process_metadata = {}
        output_line_count = cls._optional_nonnegative_int_attribute(
            metadata,
            "output_line_count",
        )
        if output_line_count is None:
            output_line_count = cls._optional_nonnegative_int_attribute(
                dict(process_metadata),
                "output_line_count",
            )
        return ToolResultDisplayMetadata(
            read_text_file_path=cls._optional_string_metadata(metadata, "read_text_file_path"),
            read_text_file_line=cls._optional_int_metadata(metadata, "read_text_file_line"),
            read_text_file_limit=cls._optional_int_metadata(metadata, "read_text_file_limit"),
            transport_channel=cls._optional_string_metadata(metadata, "transport_channel"),
            output_line_count=output_line_count,
        )

    def _tool_result_status(
        self,
        result: "CallToolResult",
        *,
        tool_name: str | None,
        metadata: ToolResultDisplayMetadata,
    ) -> str:
        if background_status := self._background_process_launch_status(
            result,
            tool_name=tool_name,
        ):
            return background_status

        if is_read_text_file_tool_name(tool_name) and not result.is_error:
            return self._read_text_file_header_status(
                metadata.read_text_file_path,
                line_value=metadata.read_text_file_line,
                limit_value=metadata.read_text_file_limit,
            )

        return self._default_tool_result_status(result)

    @staticmethod
    def _background_process_launch_status(
        result: "CallToolResult",
        *,
        tool_name: str | None,
    ) -> str | None:
        if result.is_error or not is_shell_execution_tool(tool_name):
            return None
        process_metadata = (result.meta or {}).get(FAST_AGENT_SHELL_PROCESS_METADATA)
        if not isinstance(process_metadata, Mapping):
            return None
        if (
            process_metadata.get("process_status") != "running"
            or process_metadata.get("process_yield_reason") != "background"
        ):
            return None
        process_id = strip_str_to_none(process_metadata.get("process_id"))
        return f"started {process_id}" if process_id else None

    @staticmethod
    def _transport_metadata_label(channel: str) -> str:
        return _TRANSPORT_METADATA_LABELS.get(channel, channel.upper())

    def _build_tool_result_bottom_metadata(
        self,
        *,
        result: "CallToolResult",
        metadata: ToolResultDisplayMetadata,
        timing_ms: float | None,
        has_structured: bool,
    ) -> list[str] | None:
        bottom_metadata_items: list[str] = []

        if metadata.transport_channel:
            bottom_metadata_items.append(self._transport_metadata_label(metadata.transport_channel))

        if timing_ms is not None:
            timing_seconds = timing_ms / 1000.0
            bottom_metadata_items.append(self._display._format_elapsed(timing_seconds))

        if has_structured:
            structured_label = "Structured ■"
            if self._has_structured_text_content_mismatch(result):
                structured_label += " (TextContent mismatch)"
            bottom_metadata_items.append(structured_label)

        return bottom_metadata_items or None

    @staticmethod
    def _has_structured_text_content_mismatch(result: "CallToolResult") -> bool:
        from fast_agent.mcp.helpers.content_helpers import get_text, is_text_content

        structured_content = getattr(result, "structured_content", None)
        content = getattr(result, "content", None)
        if not (
            isinstance(structured_content, (dict, list))
            and isinstance(content, list)
            and len(content) > 1
            and all(is_text_content(item) for item in content)
        ):
            return False

        parsed_blocks: list[object] = []
        for item in content:
            text = get_text(item)
            if text is None:
                return False
            try:
                parsed_blocks.append(json.loads(text))
            except json.JSONDecodeError:
                return False

        if structured_content == parsed_blocks:
            return False

        if isinstance(structured_content, dict):
            return all(value != parsed_blocks for value in structured_content.values())

        return True

    def _prepare_read_text_file_result_display(
        self,
        *,
        result: "CallToolResult",
        metadata: ToolResultDisplayMetadata,
        tool_name: str | None,
        source_content,
        display_content,
        read_omitted_line_count: int,
    ) -> PreparedReadTextFileResultDisplay:
        if not is_read_text_file_tool_name(tool_name) or result.is_error:
            return PreparedReadTextFileResultDisplay(display_content=display_content)

        render_markdown: bool | None = None
        source_line_count = self._read_text_file_line_count_from_content(source_content)
        no_lines_returned = source_line_count == 0 or not source_content
        read_no_lines_message: Text | None = None

        if no_lines_returned and read_omitted_line_count == 0:
            display_content = ""
            render_markdown = False
            read_no_lines_message = Text("(No lines returned)", style="dim italic")
        else:
            markdown_content = self._format_read_text_file_content_as_markdown(
                display_content,
                path_value=metadata.read_text_file_path,
            )
            if markdown_content is not None:
                display_content = markdown_content
                render_markdown = True

        read_more_lines_message = self._read_text_file_more_lines_message(read_omitted_line_count)
        read_additional_message = self._combine_additional_messages(
            read_more_lines_message,
            read_no_lines_message,
        )
        return PreparedReadTextFileResultDisplay(
            display_content=display_content,
            render_markdown=render_markdown,
            additional_message=read_additional_message,
        )

    def _render_tool_result_footer(
        self,
        *,
        highlight_color: str,
        bottom_metadata_items: list[str] | None,
    ) -> None:
        line = self._display.style.bottom_metadata_line(
            bottom_metadata_items,
            [],
            highlight_color,
            None,
            console.console.size.width,
        )
        if line is None:
            return

        console.console.print(line, markup=self._markup)
        console.console.print()

    def _render_app_integration_structured_content(
        self,
        *,
        structured_content: object,
        resource_uri: str | None,
    ) -> None:
        resource_label = f"app resource: {resource_uri}" if resource_uri else "app resource"
        self._render_structured_content(
            structured_content=structured_content,
            label=resource_label,
        )

    def _render_structured_content(
        self,
        *,
        structured_content: object,
        label: str,
    ) -> None:
        label_text = Text(label, style="magenta")
        line = self._display.style.metadata_line(label_text)
        console.console.print(line, markup=self._markup)
        console.console.print()

        json_str = json.dumps(structured_content, indent=2)
        syntax_obj = Syntax(
            json_str,
            "json",
            theme=self._display.code_style,
            background_color="default",
            word_wrap=self._display.code_word_wrap,
        )
        console.console.print(syntax_obj, markup=self._markup)

    def _render_structured_tool_result(
        self,
        *,
        result: "CallToolResult",
        name: str | None,
        display_content,
        truncate_content: bool,
        right_info: str,
        bottom_metadata_items: list[str] | None,
        structured_content: object,
        is_app_integration_tool: bool,
        app_resource_uri: str | None,
        show_hook_indicator: bool,
        show_structured_content: bool,
        post_content: RenderableType | None = None,
    ) -> None:
        config_map = MESSAGE_CONFIGS[MessageType.TOOL_RESULT]
        block_color = "red" if result.is_error else config_map["block_color"]
        arrow = config_map["arrow"]
        arrow_style = config_map["arrow_style"]

        left = self._display.build_header_left(
            block_color=block_color,
            arrow=arrow,
            arrow_style=arrow_style,
            name=name,
            is_error=result.is_error,
            show_hook_indicator=show_hook_indicator,
        )

        self._display._create_combined_separator_status(left, right_info)
        self._display._display_content(
            display_content,
            truncate_content,
            result.is_error,
            MessageType.TOOL_RESULT,
            check_markdown_markers=False,
        )
        if post_content:
            console.console.print()
            console.console.print(post_content, markup=self._markup)
        console.console.print()

        if is_app_integration_tool:
            self._render_app_integration_structured_content(
                structured_content=structured_content,
                resource_uri=app_resource_uri,
            )
            return

        if show_structured_content:
            self._render_structured_content(
                structured_content=structured_content,
                label="■ structured content",
            )

        self._render_tool_result_footer(
            highlight_color=config_map["highlight_color"],
            bottom_metadata_items=bottom_metadata_items,
        )

    def show_tool_result(
        self,
        result: "CallToolResult",
        *,
        name: str | None = None,
        tool_name: str | None = None,
        app_integration_config: "AppServerConfig | None" = None,
        timing_ms: float | None = None,
        tool_call_id: str | None = None,
        type_label: str = "tool result",
        truncate_content: bool = True,
        source_label: str | None = None,
        server_name: str | None = None,
        show_hook_indicator: bool = False,
        show_structured_content: bool = False,
    ) -> None:
        """Display a tool result in the console."""
        logger = get_logger(__name__)
        if not self._display.show_tools_enabled:
            return
        if self._is_quiet_running_process_result(result, tool_name=tool_name):
            return

        try:
            metadata = self._tool_result_display_metadata(result)
            structured_content = getattr(result, "structured_content", None)
            has_structured = structured_content is not None
            prepared_content = self._prepare_tool_result_content(
                content=result.content,
                structured_content=structured_content,
                tool_name=tool_name,
                truncate_content=truncate_content,
                show_structured_content=show_structured_content,
            )
            display_content = prepared_content.display_content
            source_content = prepared_content.source_content
            truncate_content = prepared_content.truncate_content

            app_integration_details = self._resolve_app_integration_result_details(
                has_structured=has_structured,
                tool_name=tool_name,
                app_integration_config=app_integration_config,
            )
            status = self._tool_result_status(result, tool_name=tool_name, metadata=metadata)
            bottom_metadata = self._build_tool_result_bottom_metadata(
                result=result,
                metadata=metadata,
                timing_ms=timing_ms,
                has_structured=has_structured,
            )
            display_type_label = type_label
            if is_read_text_file_tool_name(tool_name) and type_label == "tool result":
                display_type_label = "file read"
            right_info = self._build_tool_right_info(
                f"{display_type_label} - {status}",
                tool_call_id,
            )

            display_content, shell_exit_additional_message = (
                self._build_shell_exit_additional_message(
                    content=display_content,
                    source_content=source_content,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    output_line_count=metadata.output_line_count,
                    timing_ms=timing_ms,
                )
            )

            read_text_display = self._prepare_read_text_file_result_display(
                result=result,
                metadata=metadata,
                tool_name=tool_name,
                source_content=source_content,
                display_content=display_content,
                read_omitted_line_count=prepared_content.read_omitted_line_count,
            )
            display_content = read_text_display.display_content
            additional_message = self._combine_additional_messages(
                shell_exit_additional_message,
                read_text_display.additional_message,
            )
            image_content = get_tool_result_media_preview(result) or result.content
            post_content = self._render_tool_result_images(image_content, tool_call_id)

            if self._display.tool_display_layout == "compact":
                successful_read = is_read_text_file_tool_name(tool_name) and not result.is_error
                if (
                    successful_read
                    and not self._display.tool_display_settings.show_successful_file_reads
                    and post_content is None
                ):
                    return
                self._show_compact_tool_result(
                    result=result,
                    name=name,
                    tool_name=tool_name,
                    status=status,
                    display_content=display_content,
                    truncate_content=truncate_content,
                    render_markdown=read_text_display.render_markdown,
                    additional_message=additional_message,
                    post_content=post_content,
                    bottom_metadata=bottom_metadata,
                    tool_call_id=tool_call_id,
                    source_label=source_label,
                    server_name=server_name,
                    show_hook_indicator=show_hook_indicator,
                    is_app_integration_tool=(app_integration_details.is_app_integration_tool),
                    structured_content=structured_content,
                    app_resource_uri=app_integration_details.resource_uri,
                    show_structured_content=show_structured_content,
                )
                return

            if has_structured:
                self._render_structured_tool_result(
                    result=result,
                    name=name,
                    display_content=display_content,
                    truncate_content=truncate_content,
                    right_info=right_info,
                    bottom_metadata_items=bottom_metadata,
                    structured_content=structured_content,
                    is_app_integration_tool=(app_integration_details.is_app_integration_tool),
                    app_resource_uri=app_integration_details.resource_uri,
                    show_hook_indicator=show_hook_indicator,
                    show_structured_content=show_structured_content,
                    post_content=post_content,
                )
            else:
                self._display.display_message(
                    content=display_content,
                    message_type=MessageType.TOOL_RESULT,
                    name=name,
                    right_info=right_info,
                    bottom_metadata=bottom_metadata,
                    is_error=result.is_error,
                    truncate_content=truncate_content,
                    additional_message=additional_message,
                    post_content=post_content,
                    render_markdown=read_text_display.render_markdown,
                    show_hook_indicator=show_hook_indicator,
                )
        except Exception:
            logger.exception(
                "Tool result display failed",
                tool_name=tool_name,
                agent_name=name,
                is_error=result.is_error,
            )

    def _shell_tool_call_content(
        self,
        *,
        command: object,
        tool_args: dict[str, Any],
        metadata: dict[str, Any],
    ) -> object:
        command_text = Text()
        if not isinstance(command, str) or not command:
            command_text.append("$ ", style="magenta")
            command_text.append("(no shell command provided)", style="dim")
            return command_text

        preview = build_apply_patch_preview(
            command,
            max_lines=self._display.apply_patch_preview_max_lines,
        )
        if preview is not None:
            command_text.append("$ ", style="magenta")
            command_text.append("apply_patch (preview)", style="white")
            command_text.append("\n")
            command_text.append_text(
                style_apply_patch_preview_text(
                    format_apply_patch_preview(
                        preview,
                        other_args=extract_non_command_args(tool_args),
                    ),
                    default_style="dim",
                )
            )
            return command_text

        shell_language = shell_syntax_language(
            metadata.get("shell_name"),
            shell_path=cast("str | None", metadata.get("shell_path")),
        )
        blocks = shell_syntax_blocks(command, shell_language=shell_language)
        if len(blocks) == 1:
            block = blocks[0]
            return self._shell_syntax(block.code, block.language)
        return Group(*(self._shell_syntax(block.code, block.language) for block in blocks))

    def _shell_syntax(self, code: str, language: str) -> Syntax:
        return Syntax(
            code,
            shell_syntax_lexer(language),
            theme=self._display.code_style,
            line_numbers=False,
            word_wrap=self._display.code_word_wrap,
        )

    @staticmethod
    def _shell_tool_call_bottom_items(metadata: dict[str, Any]) -> list[str]:
        bottom_items: list[str] = []
        shell_path = metadata.get("shell_path")
        if shell_path:
            bottom_items.append(str(shell_path))

        working_dir_display = metadata.get("working_dir_display") or metadata.get("working_dir")
        if working_dir_display:
            bottom_items.append(f"cwd: {working_dir_display}")

        idle_yield_seconds = metadata.get("idle_yield_seconds")
        foreground_yield_seconds = metadata.get("foreground_yield_seconds")
        if (
            not metadata.get("background")
            and not metadata.get("timeout_seconds")
            and idle_yield_seconds
            and foreground_yield_seconds
        ):
            label = f"yield: {idle_yield_seconds}s idle / {foreground_yield_seconds}s total"
            if auto_await := ToolDisplay._foreground_auto_await_label(metadata):
                label += f"; {auto_await}"
            bottom_items.append(label)
        return bottom_items

    def _shell_tool_call_right_info(
        self,
        metadata: dict[str, Any],
        tool_call_id: str | None,
    ) -> str:
        shell_name = metadata.get("shell_name") or "shell"
        shell_path = metadata.get("shell_path")
        right_parts: list[str] = []
        if shell_path and shell_path != shell_name:
            right_parts.append(f"{shell_name} ({shell_path})")
        elif shell_name:
            right_parts.append(shell_name)

        if metadata.get("background"):
            right_parts.append("background")
        else:
            idle_yield_seconds = metadata.get("idle_yield_seconds")
            foreground_yield_seconds = metadata.get("foreground_yield_seconds")
            if timeout_seconds := metadata.get("timeout_seconds"):
                right_parts.append(f"timeout {timeout_seconds}s")
            elif idle_yield_seconds and foreground_yield_seconds:
                label = f"yield {idle_yield_seconds}s idle / {foreground_yield_seconds}s total"
                if auto_await := self._foreground_auto_await_label(metadata):
                    label += f" + {auto_await}"
                right_parts.append(label)
            elif idle_yield_seconds:
                right_parts.append(f"idle yield {idle_yield_seconds}s")

        base_label = " | ".join(right_parts) if right_parts else None
        return self._build_tool_right_info(base_label, tool_call_id)

    def _prepare_shell_tool_call_display(
        self,
        *,
        tool_args: dict[str, Any],
        metadata: dict[str, Any],
        tool_call_id: str | None,
    ) -> PreparedToolCallDisplay:
        command = metadata.get("command") or tool_args.get("command")
        return PreparedToolCallDisplay(
            content=self._shell_tool_call_content(
                command=command,
                tool_args=tool_args,
                metadata=metadata,
            ),
            right_info=self._shell_tool_call_right_info(metadata, tool_call_id),
            bottom_items=self._shell_tool_call_bottom_items(metadata),
            highlight_indexes=[],
            max_item_length=50,
            truncate_content=False,
            render_markdown=False,
        )

    def _prepare_shell_process_tool_call_display(
        self,
        *,
        metadata: dict[str, Any],
        tool_call_id: str | None,
    ) -> PreparedToolCallDisplay:
        action = str(metadata.get("action") or "process")
        if action == "list":
            return PreparedToolCallDisplay(
                content=Text("list managed processes", style="bold"),
                right_info=self._build_tool_right_info("list", tool_call_id),
                bottom_items=None,
                highlight_indexes=[],
                max_item_length=None,
                truncate_content=False,
                render_markdown=False,
            )

        process_id = str(metadata.get("process_id") or "process")
        content = Text()
        content.append(action, style="bold")
        content.append(" ")
        content.append(process_id, style="cyan")

        right_label = action
        if action == "poll":
            wait_sec = metadata.get("wait_sec")
            if type(wait_sec) is int and wait_sec > 0:
                right_label = f"wait up to {wait_sec}s"
            else:
                right_label = "non-blocking"

        return PreparedToolCallDisplay(
            content=content,
            right_info=self._build_tool_right_info(right_label, tool_call_id),
            bottom_items=None,
            highlight_indexes=[],
            max_item_length=None,
            truncate_content=False,
            render_markdown=False,
        )

    def _apply_patch_tool_call_content(self, tool_args: dict[str, Any]) -> Text:
        patch_input = extract_apply_patch_input(tool_args)
        preview = (
            build_apply_patch_preview_from_input(
                patch_input,
                max_lines=self._display.apply_patch_preview_max_lines,
            )
            if patch_input is not None
            else None
        )

        patch_text = Text()
        if preview is not None:
            patch_text.append("apply_patch (preview)", style="white")
            patch_text.append("\n")
            patch_text.append_text(
                style_apply_patch_preview_text(
                    format_apply_patch_preview(
                        preview,
                        other_args={
                            key: value for key, value in tool_args.items() if key != "input"
                        },
                    ),
                    default_style="dim",
                )
            )
        elif patch_input is not None:
            patch_text.append(patch_input, style="white")
        else:
            patch_text.append("(no apply_patch input provided)", style="dim")
        return patch_text

    def _edit_file_tool_call_content(self, tool_args: dict[str, Any]) -> Text:
        preview = build_edit_file_preview(tool_args)
        if preview is None:
            return Text("(incomplete edit_file arguments)", style="dim")
        return style_apply_patch_preview_text(
            format_edit_file_preview(
                preview,
                max_lines=self._display.apply_patch_preview_max_lines,
            ),
            default_style="dim",
        )

    def _prepare_tool_call_display(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        bottom_items: list[str] | None,
        highlight_indexes: list[int],
        max_item_length: int | None,
        metadata: dict[str, Any],
        tool_call_id: str | None,
        type_label: str,
    ) -> PreparedToolCallDisplay:
        display_tool_name = self._display_tool_name(tool_name)
        normalized_bottom_items = self._normalize_tool_footer_items(
            bottom_items,
            display_tool_name=display_tool_name,
        )
        right_info = self._build_tool_right_info(
            f"{type_label} - {display_tool_name}",
            tool_call_id,
        )

        if metadata.get("variant") == "shell":
            return self._prepare_shell_tool_call_display(
                tool_args=tool_args,
                metadata=metadata,
                tool_call_id=tool_call_id,
            )

        if metadata.get("variant") == "shell_process":
            return self._prepare_shell_process_tool_call_display(
                metadata=metadata,
                tool_call_id=tool_call_id,
            )

        if is_write_text_file_tool_name(tool_name):
            path_value = tool_args.get("path")
            language = (
                syntax_language_for_path(path_value.strip())
                if isinstance(path_value, str)
                else None
            )
            metadata = {
                **metadata,
                "variant": "code",
                "code_arg": "content",
                "language": language or "text",
            }

        if metadata.get("variant") == "code":
            resolved_language = str(metadata.get("language") or "text")
            content, footer_items = self._build_code_tool_call_syntax(tool_args, metadata)
            return PreparedToolCallDisplay(
                content=content,
                right_info=right_info,
                bottom_items=[*(normalized_bottom_items or []), *footer_items],
                highlight_indexes=highlight_indexes,
                max_item_length=max(max_item_length or 0, 50) or None,
                truncate_content=False,
                render_markdown=False,
                code_language=resolved_language,
            )

        if is_apply_patch_tool_name(tool_name):
            return PreparedToolCallDisplay(
                content=self._apply_patch_tool_call_content(tool_args),
                right_info=right_info,
                bottom_items=normalized_bottom_items,
                highlight_indexes=highlight_indexes,
                max_item_length=max_item_length,
                truncate_content=False,
                render_markdown=False,
            )

        if normalize_tool_name(tool_name) == EDIT_FILE_TOOL_NAME:
            return PreparedToolCallDisplay(
                content=self._edit_file_tool_call_content(tool_args),
                right_info=right_info,
                bottom_items=normalized_bottom_items,
                highlight_indexes=highlight_indexes,
                max_item_length=max_item_length,
                truncate_content=False,
                render_markdown=False,
            )

        content: object = tool_args
        truncate_content = True
        if is_read_text_file_tool_name(tool_name):
            read_summary = self._read_text_file_summary(tool_args)
            if read_summary:
                content = Text(read_summary, style="dim")
                truncate_content = False

        return PreparedToolCallDisplay(
            content=content,
            right_info=right_info,
            bottom_items=normalized_bottom_items,
            highlight_indexes=highlight_indexes,
            max_item_length=max_item_length,
            truncate_content=truncate_content,
        )

    def show_tool_call(
        self,
        tool_name: str,
        tool_args: dict[str, Any] | None,
        *,
        bottom_items: list[str] | None = None,
        highlight_indexes: list[int] | None = None,
        max_item_length: int | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        tool_call_id: str | None = None,
        type_label: str = "tool call",
        source_label: str | None = None,
        server_name: str | None = None,
        request_count: int = 1,
        show_hook_indicator: bool = False,
    ) -> None:
        """Display a tool call header and body."""
        logger = get_logger(__name__)
        if not self._display.show_tools_enabled:
            return

        try:
            tool_args = tool_args or {}
            metadata = metadata or {}
            if metadata.get("variant") == "shell_process" and metadata.get("action") == "poll":
                if self._display.logger_settings.progress_display:
                    return
                elapsed = metadata.get("elapsed_seconds")
                wait_sec = metadata.get("wait_sec")
                from fast_agent.ui.progress_display import progress_display

                self._display.show_managed_process_poll(
                    name=None if progress_display.is_default_agent_name(name) else name,
                    process_id=str(metadata.get("process_id") or "process"),
                    command=(
                        command
                        if isinstance(
                            command := metadata.get("command_summary"),
                            str,
                        )
                        else None
                    ),
                    elapsed_seconds=(
                        float(elapsed)
                        if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool)
                        else None
                    ),
                    wait_sec=wait_sec if type(wait_sec) is int else None,
                    has_observed_output=(
                        observed
                        if isinstance(observed := metadata.get("has_observed_output"), bool)
                        else None
                    ),
                    seconds_since_last_output=(
                        float(since_output)
                        if isinstance(
                            since_output := metadata.get("seconds_since_last_output"),
                            (int, float),
                        )
                        and not isinstance(since_output, bool)
                        else None
                    ),
                    total_output_bytes=(
                        total_output_bytes
                        if type(total_output_bytes := metadata.get("total_output_bytes")) is int
                        and total_output_bytes >= 0
                        else None
                    ),
                    seconds_since_last_stdout=(
                        float(since_stdout)
                        if isinstance(
                            since_stdout := metadata.get("seconds_since_last_stdout"),
                            (int, float),
                        )
                        and not isinstance(since_stdout, bool)
                        else None
                    ),
                    seconds_since_last_stderr=(
                        float(since_stderr)
                        if isinstance(
                            since_stderr := metadata.get("seconds_since_last_stderr"),
                            (int, float),
                        )
                        and not isinstance(since_stderr, bool)
                        else None
                    ),
                    stdout_bytes=(
                        stdout_bytes
                        if type(stdout_bytes := metadata.get("stdout_bytes")) is int
                        and stdout_bytes >= 0
                        else None
                    ),
                    stderr_bytes=(
                        stderr_bytes
                        if type(stderr_bytes := metadata.get("stderr_bytes")) is int
                        and stderr_bytes >= 0
                        else None
                    ),
                    tool_call_id=tool_call_id,
                )
                return
            pre_content: Text | None = None
            prepared = self._prepare_tool_call_display(
                tool_name=tool_name,
                tool_args=tool_args,
                bottom_items=bottom_items,
                highlight_indexes=highlight_indexes or [],
                max_item_length=max_item_length,
                metadata=metadata,
                tool_call_id=tool_call_id,
                type_label=type_label,
            )

            if self._display.tool_display_layout == "compact":
                if is_read_text_file_tool_name(tool_name):
                    return
                self._show_compact_tool_call(
                    prepared=prepared,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    metadata=metadata,
                    name=name,
                    tool_call_id=tool_call_id,
                    source_label=source_label,
                    server_name=server_name,
                    request_count=request_count,
                    show_hook_indicator=show_hook_indicator,
                )
                return

            self._display.display_message(
                content=prepared.content,
                message_type=MessageType.TOOL_CALL,
                name=name,
                pre_content=pre_content,
                right_info=prepared.right_info,
                bottom_metadata=prepared.bottom_items,
                highlight_indexes=prepared.highlight_indexes,
                max_item_length=prepared.max_item_length,
                truncate_content=prepared.truncate_content,
                render_markdown=prepared.render_markdown,
                show_hook_indicator=show_hook_indicator,
            )
        except Exception:
            logger.exception(
                "Tool call display failed",
                tool_name=tool_name,
                agent_name=name,
            )

    async def show_tool_update(self, updated_server: str, *, agent_name: str | None = None) -> None:
        """Show a background tool update notification."""
        if not self._display.show_tools_enabled:
            return

        try:
            if "prompt_toolkit.application.current" not in sys.modules:
                raise RuntimeError("prompt_toolkit not active")
            from prompt_toolkit.application.current import get_app

            app = get_app()
            from fast_agent.ui import notification_tracker

            notification_tracker.add_tool_update(updated_server)
            app.invalidate()
        except Exception:
            if agent_name:
                left = (
                    "[magenta]▎[/magenta][dim magenta]▶[/dim magenta] "
                    f"[magenta]{escape_markup(agent_name)}[/magenta]"
                )
            else:
                left = "[magenta]▎[/magenta][dim magenta]▶[/dim magenta]"

            right = f"[dim]{escape_markup(updated_server)}[/dim]"
            self._display._create_combined_separator_status(left, right)

            message = f"Updating tools for server {escape_markup(updated_server)}"
            console.console.print(message, style="dim", markup=self._markup)

            console.console.print()
            line = self._display.style.tool_update_line()
            console.console.print(line, markup=self._markup)
            console.console.print()

    @staticmethod
    def _has_app_integration_signal(config: "AppServerConfig", resources: list[Any]) -> bool:
        return bool(config.enabled or resources or config.tools or config.warnings)

    @staticmethod
    def _app_resource_counts(resources: list[Any]) -> dict[str, int]:
        return {
            "valid_resource_count": sum(1 for resource in resources if resource.is_valid),
            "mcp_apps_resource_count": sum(
                1 for resource in resources if resource.kind is AppIntegrationKind.MCP_APPS
            ),
            "openai_apps_sdk_resource_count": sum(
                1 for resource in resources if resource.kind is AppIntegrationKind.OPENAI_APPS_SDK
            ),
        }

    @staticmethod
    def _active_app_tools(config: "AppServerConfig") -> list[dict[str, Any]]:
        return [
            {
                "name": tool.display_name,
                "resource_uri": str(tool.resource_uri) if tool.resource_uri else None,
                "kind": tool.kind,
            }
            for tool in config.tools
            if tool.is_valid
        ]

    @staticmethod
    def _app_tool_counts(config: "AppServerConfig") -> dict[str, int]:
        return {
            "mcp_apps_tool_count": sum(
                1
                for tool in config.tools
                if tool.is_valid and tool.kind is AppIntegrationKind.MCP_APPS
            ),
            "openai_apps_sdk_tool_count": sum(
                1
                for tool in config.tools
                if tool.is_valid and tool.kind is AppIntegrationKind.OPENAI_APPS_SDK
            ),
        }

    @classmethod
    def _app_integration_server_row(
        cls,
        server_name: str,
        config: "AppServerConfig",
        resources: list[Any],
    ) -> dict[str, Any]:
        return {
            "server_name": server_name,
            "config": config,
            "resources": resources,
            **cls._app_resource_counts(resources),
            **cls._app_tool_counts(config),
            "total_resource_count": len(resources),
            "active_tools": cls._active_app_tools(config),
            "enabled": config.enabled,
        }

    @staticmethod
    def _add_app_integration_warning(
        *,
        warnings: list[str],
        warning_seen: set[str],
        server_name: str,
        warning: str,
    ) -> None:
        message = warning.strip()
        if not message:
            return
        if not message.startswith(server_name):
            message = f"{server_name} {message}"
        if message not in warning_seen:
            warnings.append(message)
            warning_seen.add(message)

    @classmethod
    def summarize_app_integration_configs(
        cls,
        configs: Mapping[str, "AppServerConfig"] | None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Convert app integration configs into display-ready structures."""
        server_rows: list[dict[str, Any]] = []
        warnings: list[str] = []
        warning_seen: set[str] = set()

        if not configs:
            return server_rows, warnings

        for server_name in sorted(configs.keys()):
            config = configs.get(server_name)
            if not config:
                continue
            resources = list(config.resources)
            if not cls._has_app_integration_signal(config, resources):
                continue

            server_rows.append(cls._app_integration_server_row(server_name, config, resources))

            for warning in config.warnings:
                cls._add_app_integration_warning(
                    warnings=warnings,
                    warning_seen=warning_seen,
                    server_name=server_name,
                    warning=warning,
                )

        return server_rows, warnings

    def show_app_integration_summary(
        self,
        agent_name: str,
        configs: Mapping[str, "AppServerConfig"] | None,
    ) -> None:
        """Display aggregated interactive app integration status."""
        del agent_name
        server_rows, warnings = self.summarize_app_integration_configs(configs)

        if not server_rows and not warnings:
            return

        heading = "[dim]Interactive app integrations detected:[/dim]"
        console.console.print()
        console.console.print(heading, markup=self._markup)

        if not server_rows:
            console.console.print("[dim]  ● none detected[/dim]", markup=self._markup)
        else:
            for row in server_rows:
                server_name = escape_markup(row["server_name"])
                tool_infos = row["active_tools"]
                enabled = row["enabled"]

                segments: list[str] = []
                if row["mcp_apps_tool_count"] or row["mcp_apps_resource_count"]:
                    segments.append(
                        "[cyan]MCP Apps[/cyan][dim]: "
                        f"{format_count(row['mcp_apps_tool_count'], 'tool')}, "
                        f"{format_count(row['mcp_apps_resource_count'], 'resource')}[/dim]"
                    )
                if row["openai_apps_sdk_tool_count"] or row["openai_apps_sdk_resource_count"]:
                    segments.append(
                        "[cyan]OpenAI Apps SDK[/cyan][dim]: "
                        f"{format_count(row['openai_apps_sdk_tool_count'], 'tool')}, "
                        f"{format_count(row['openai_apps_sdk_resource_count'], 'resource')}[/dim]"
                    )
                integration_segment = (
                    "[dim]; [/dim]".join(segments)
                    if segments
                    else "[dim]no active app integrations[/dim]"
                )
                name_style = "cyan" if enabled else "yellow"
                status_suffix = "" if enabled else "[dim] (issues detected)[/dim]"

                console.console.print(
                    f"[dim]  ● [/dim][{name_style}]{server_name}[/{name_style}]{status_suffix}"
                    f"[dim] — [/dim]{integration_segment}",
                    markup=self._markup,
                )

                if tool_infos:
                    for tool in tool_infos:
                        resource_info = (
                            f" [dim]({escape_markup(tool['resource_uri'])})[/dim]"
                            if tool["resource_uri"]
                            else ""
                        )
                        console.console.print(
                            f"[dim]     · [/dim]{escape_markup(tool['name'])}{resource_info}",
                            markup=self._markup,
                        )
                else:
                    console.console.print("[dim]     · no active tools[/dim]", markup=self._markup)

        if warnings:
            console.console.print()
            console.console.print(
                "[yellow]Warnings[/yellow]",
                markup=self._markup,
            )
            for warning in warnings:
                console.console.print(Text(f"- {warning}", style="yellow"))
