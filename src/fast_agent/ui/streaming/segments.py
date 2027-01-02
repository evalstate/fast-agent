"""Segmented streaming buffer for assistant output and tool events."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from fast_agent.tool_activity_presentation import (
    ToolActivityFamily,
    build_tool_activity_presentation,
    is_tool_activity_family,
    tool_activity_family_preserves_sections,
    tool_activity_family_uses_status_body,
    tool_activity_status_text,
)
from fast_agent.tools.apply_patch_tool import is_apply_patch_tool_name
from fast_agent.ui.apply_patch_preview import (
    build_apply_patch_preview,
    build_apply_patch_preview_from_input,
    build_partial_apply_patch_preview,
    extract_non_command_args,
    format_apply_patch_preview,
    format_partial_apply_patch_preview,
    is_shell_execution_tool,
    shell_syntax_language,
)
from fast_agent.ui.edit_file_preview import (
    build_edit_file_preview,
    build_partial_edit_file_preview,
    format_edit_file_preview,
)
from fast_agent.ui.sandbox_display import SandboxStream, is_sandbox_call, resolve_stream_metadata
from fast_agent.ui.streaming.json_prefix import JsonPrefixFormatter
from fast_agent.ui.syntax_highlighting import syntax_language_for_path
from fast_agent.utils.reasoning_stream_parser import ReasoningSegment, ReasoningStreamParser
from fast_agent.utils.text import strip_casefold, strip_str_to_none
from fast_agent.utils.tool_names import is_write_text_file_tool_name

if TYPE_CHECKING:
    from fast_agent.llm.stream_types import StreamChunk

BaseSegmentKind = Literal["markdown", "plain"]
SegmentKind = Literal["markdown", "plain", "reasoning", "tool"]
_JSON_PARSE_FAILED = object()
_FENCE_OPEN_LINE_RE = re.compile(r"^\s{0,3}(?P<delim>`{3,}|~{3,})(?P<info>.*)$")
_CONTAINER_BLOCK_LINE_RE = re.compile(r"^\s{0,3}(?:>|\d+[.)][ \t]+|[*+-][ \t]+)")
_JSON_SIMPLE_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_TOOL_EVENT_TYPES = frozenset({"start", "delta", "replace", "status", "stop"})


@dataclass
class StreamSegment:
    """A contiguous chunk of streamed content with a single rendering mode."""

    kind: SegmentKind
    text: str
    tool_name: str | None = None
    tool_use_id: str | None = None
    tool_family: "ToolActivityFamily | None" = None
    tool_completed: bool = False
    frozen: bool = False
    code_preview: "ToolCodePreview | None" = None
    apply_patch_preview: bool = False

    def append(self, text: str) -> None:
        self.text += text

    def copy_with_text(self, text: str) -> "StreamSegment":
        return StreamSegment(
            kind=self.kind,
            text=text,
            tool_name=self.tool_name,
            tool_use_id=self.tool_use_id,
            tool_family=self.tool_family,
            tool_completed=self.tool_completed,
            frozen=self.frozen,
            code_preview=self.code_preview,
            apply_patch_preview=self.apply_patch_preview,
        )

    @property
    def uses_markdown_layout(self) -> bool:
        """Whether viewport measurement/truncation should use markdown rendering."""
        return self.kind in ("markdown", "reasoning")


class LiteralNewlineDecoder:
    """Convert escaped newline sequences while preserving trailing backslashes."""

    def __init__(self) -> None:
        self._pending_backslashes = ""

    def decode(self, chunk: str) -> str:
        if not chunk:
            return chunk

        text = chunk
        if self._pending_backslashes:
            text = self._pending_backslashes + text
            self._pending_backslashes = ""

        result: list[str] = []
        length = len(text)
        index = 0

        while index < length:
            char = text[index]
            if char == "\\":
                start = index
                while index < length and text[index] == "\\":
                    index += 1
                count = index - start

                if index >= length:
                    self._pending_backslashes = "\\" * count
                    break

                next_char = text[index]
                if next_char == "n" and count % 2 == 1:
                    if count > 1:
                        result.append("\\" * (count - 1))
                    result.append("\n")
                    index += 1
                else:
                    result.append("\\" * count)
            else:
                result.append(char)
                index += 1

        return "".join(result)


class StreamSegmentBuffer:
    """Collect streaming content while keeping markdown/table boundaries intact."""

    def __init__(self, base_kind: BaseSegmentKind) -> None:
        self._base_kind: BaseSegmentKind = base_kind
        self._segments: list[StreamSegment] = []
        self._pending_table_row = ""
        self._markdown_line_has_content = False
        self._markdown_line_is_table = False
        self._reasoning_separator_pending = False
        self._plain_decoder = LiteralNewlineDecoder()
        self._reasoning_decoder = LiteralNewlineDecoder()

    @property
    def segments(self) -> list[StreamSegment]:
        return self._segments

    @property
    def pending_table_row(self) -> str:
        return self._pending_table_row

    def mark_reasoning_boundary(self) -> None:
        self._reasoning_separator_pending = True

    def ensure_separator(self) -> None:
        """Insert a newline before switching into a plain segment if needed."""
        if self._pending_table_row:
            return
        if not self._segments:
            return
        if self._segments[-1].text.endswith("\n"):
            return
        self._append_to_segment(self._base_kind, "\n")

    def append_content(self, text: str) -> bool:
        if self._base_kind == "plain":
            return self._append_plain(text, kind="plain", decoder=self._plain_decoder)
        return self._append_markdown(text)

    def append_reasoning(self, text: str) -> bool:
        return self._append_plain(text, kind="reasoning", decoder=self._reasoning_decoder)

    def append_segment(self, segment: StreamSegment) -> None:
        self._segments.append(segment)

    def consume_reasoning_gap(self) -> None:
        gap = self._consume_reasoning_gap()
        if gap:
            target_kind: BaseSegmentKind = self._base_kind
            self._append_to_segment(target_kind, gap)

    def _append_plain(
        self,
        text: str,
        *,
        kind: SegmentKind,
        decoder: LiteralNewlineDecoder,
    ) -> bool:
        if not text:
            return False
        processed = decoder.decode(text)
        if not processed:
            return False
        if kind != "reasoning":
            self.consume_reasoning_gap()
        self._append_to_segment(kind, processed)
        return True

    def _append_markdown(self, text: str) -> bool:
        if not text:
            return False
        self.consume_reasoning_gap()

        if self._pending_table_row:
            if "\n" not in text:
                self._pending_table_row += text
                return False
            text = self._pending_table_row + text
            self._pending_table_row = ""

        last_segment = self._last_segment(kind="markdown")
        text_so_far = last_segment.text if last_segment else ""
        currently_in_table = bool(last_segment) and self._markdown_line_is_table
        starts_table_row = text.lstrip().startswith("|")

        if "\n" not in text and (currently_in_table or starts_table_row):
            pending_seed = ""
            if currently_in_table and last_segment:
                split_index = text_so_far.rfind("\n")
                if split_index == -1:
                    pending_seed = text_so_far
                    last_segment.text = ""
                else:
                    pending_seed = text_so_far[split_index + 1 :]
                    last_segment.text = text_so_far[: split_index + 1]
                if last_segment.text == "":
                    self._segments.pop()
            self._pending_table_row = pending_seed + text
            return False

        if self._pending_table_row:
            self._append_to_segment("markdown", self._pending_table_row)
            self._pending_table_row = ""

        should_check_stable_tail = "\n" in text or (
            not self._markdown_line_has_content and not text.strip()
        )
        self._append_to_segment("markdown", text)
        if should_check_stable_tail:
            self._freeze_completed_markdown_tail()
        return True

    def _update_markdown_line_state(self, text: str) -> None:
        if "\n" in text:
            tail = text.rsplit("\n", 1)[-1]
            stripped = tail.strip()
            self._markdown_line_has_content = bool(stripped)
            self._markdown_line_is_table = stripped.startswith("|")
            return

        if self._markdown_line_has_content:
            return
        stripped = text.strip()
        if stripped:
            self._markdown_line_has_content = True
            self._markdown_line_is_table = stripped.startswith("|")

    def _consume_reasoning_gap(self) -> str:
        if not self._reasoning_separator_pending:
            return ""
        if self._pending_table_row:
            self._reasoning_separator_pending = False
            return ""
        if not self._segments:
            self._reasoning_separator_pending = False
            return ""

        last_text = self._segments[-1].text
        if not last_text:
            self._reasoning_separator_pending = False
            return ""

        last_line = last_text.split("\n")[-1]
        if last_line.strip().startswith("|"):
            self._reasoning_separator_pending = False
            return ""

        if last_text.endswith("\n\n"):
            gap = ""
        elif last_text.endswith("\n"):
            gap = "\n"
        else:
            gap = "\n\n"

        self._reasoning_separator_pending = False
        return gap

    def _append_to_segment(self, kind: SegmentKind, text: str) -> None:
        if not text:
            return
        last_segment = self._last_segment(kind=kind)
        if last_segment is not None:
            last_segment.append(text)
        else:
            self._segments.append(StreamSegment(kind=kind, text=text))
        if kind == "markdown":
            self._update_markdown_line_state(text)

    def _last_segment(self, *, kind: SegmentKind) -> StreamSegment | None:
        if not self._segments:
            return None
        last_segment = self._segments[-1]
        if last_segment.kind != kind or last_segment.frozen:
            return None
        return last_segment

    def _freeze_completed_markdown_tail(self) -> None:
        segment = self._last_segment(kind="markdown")
        if segment is None or not segment.text:
            return
        # Freeze only stable block prefixes so cached measurement/rendering can
        # reuse earlier markdown while the active tail keeps growing.
        split_at = self._stable_markdown_prefix_length(segment.text)
        if split_at <= 0:
            return

        frozen_text = segment.text[:split_at]
        if not frozen_text.strip():
            return
        tail_text = segment.text[split_at:]
        frozen_segment = StreamSegment(kind="markdown", text=frozen_text, frozen=True)
        last_index = len(self._segments) - 1
        if tail_text:
            segment.text = tail_text
            self._segments.insert(last_index, frozen_segment)
            return
        self._segments[last_index] = frozen_segment

    def _stable_markdown_prefix_length(self, text: str) -> int:
        if not text:
            return 0

        boundary = 0
        current_block_safe: bool | None = None
        in_fence = False
        fence_char = ""
        fence_len = 0
        offset = 0

        for raw_line in text.splitlines(keepends=True):
            line = raw_line.removesuffix("\n")

            if in_fence:
                if self._is_fence_closing_line(
                    line,
                    fence_char=fence_char,
                    fence_len=fence_len,
                ):
                    in_fence = False
                    if current_block_safe and raw_line.endswith("\n"):
                        boundary = offset + len(raw_line)
                    # A closed fence is a complete block; the next line starts fresh.
                    current_block_safe = None
                offset += len(raw_line)
                continue

            if not line.strip():
                if current_block_safe:
                    boundary = offset + len(raw_line)
                current_block_safe = None
                offset += len(raw_line)
                continue

            current_block_safe = self._updated_block_safety(
                current_block_safe=current_block_safe,
                line=line,
            )

            opening = self._fence_opening(line)
            if opening:
                in_fence = True
                fence_char, fence_len = opening

            offset += len(raw_line)

        return boundary

    @classmethod
    def _is_fence_closing_line(
        cls,
        line: str,
        *,
        fence_char: str,
        fence_len: int,
    ) -> bool:
        stripped = line.lstrip(" ")
        if not stripped or stripped[0] != fence_char:
            return False
        marker_len = cls._leading_run_length(stripped, fence_char)
        return marker_len >= fence_len and stripped[marker_len:].strip() == ""

    @staticmethod
    def _leading_run_length(text: str, char: str) -> int:
        index = 0
        while index < len(text) and text[index] == char:
            index += 1
        return index

    @classmethod
    def _fence_opening(cls, line: str) -> tuple[str, int] | None:
        opening = _FENCE_OPEN_LINE_RE.match(line)
        if opening is None:
            return None
        delimiter = opening.group("delim")
        info = opening.group("info")
        if delimiter[0] == "`" and "`" in info:
            return None
        return delimiter[0], len(delimiter)

    def _updated_block_safety(self, *, current_block_safe: bool | None, line: str) -> bool:
        line_safe = self._is_freeze_safe_markdown_line(line)
        return line_safe if current_block_safe is None else current_block_safe and line_safe

    def _is_freeze_safe_markdown_line(self, line: str) -> bool:
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if indent != 0:
            return False
        return _CONTAINER_BLOCK_LINE_RE.match(line) is None


@dataclass
class ToolStreamState:
    tool_use_id: str
    tool_name: str
    canonical_tool_name: str
    family: ToolActivityFamily
    segment_index: int | None
    tool_metadata: Mapping[str, Any] | None = None
    apply_patch_preview_max_lines: int | None = None
    stream_edit_previews: bool = True
    preserve_details: bool = False
    raw_text: str = ""
    display_text: str = ""
    status_text: str = ""
    result_text: str = ""
    completed: bool = False
    decoder: LiteralNewlineDecoder = field(default_factory=LiteralNewlineDecoder)
    json_formatter: JsonPrefixFormatter | None = None
    json_formatter_length: int = 0
    sandbox: SandboxStream | None = None
    sandbox_chunks: list[str] = field(default_factory=list)
    literal_rows: tuple[str, ...] = ()

    def append(self, chunk: str) -> None:
        if not chunk:
            return
        if self.sandbox or is_sandbox_call(
            self.canonical_tool_name or self.tool_name, self.tool_metadata
        ):
            if self.sandbox is None:
                self.sandbox = SandboxStream.for_tool(self.tool_metadata)
            self.sandbox_chunks.append(chunk)
            self.display_text += self.sandbox.feed(chunk)
        else:
            self.raw_text += chunk
            self.display_text += self.decoder.decode(chunk)

    def finish_sandbox(self) -> None:
        assert self.sandbox is not None
        display = self.sandbox.finish("".join(self.sandbox_chunks))
        self.sandbox_chunks.clear()
        self.display_text = display.code
        self.literal_rows = display.rows

    def has_visible_content(self) -> bool:
        return bool(
            self.raw_text
            or self.display_text
            or self.status_text
            or self.result_text
            or self.sandbox
        )

    def code_preview(self) -> "ToolCodePreview | None":
        tool_name = self.canonical_tool_name or self.tool_name
        if self.sandbox:
            if not self.display_text:
                return None
            return ToolCodePreview(
                code=self.display_text,
                language="python",
                complete=self.completed or self.sandbox.done,
                literal_rows=self.literal_rows,
            )
        if is_write_text_file_tool_name(tool_name):
            content = extract_partial_json_string_field(self.raw_text, field_name="content")
            path_field = extract_partial_json_string_field(self.raw_text, field_name="path")
            early_path = strip_str_to_none(path_field.value) if path_field is not None else None
            clean_path = early_path if path_field is not None and path_field.complete else None
            language = syntax_language_for_path(early_path) if early_path is not None else None
            if content is None:
                if clean_path is None:
                    return None
                return ToolCodePreview(
                    code="",
                    language=language or "text",
                    complete=False,
                    path=clean_path,
                )
            return ToolCodePreview(
                code=content.value,
                language=language or "text",
                complete=content.complete,
                path=clean_path,
            )

        preview_spec = _tool_code_preview_spec(self.tool_metadata)
        if preview_spec is None:
            return None
        if preview_spec.raw_input:
            if not self.raw_text:
                return None
            return ToolCodePreview(
                code=self.raw_text,
                language=preview_spec.language,
                complete=self.completed,
                variant=preview_spec.variant,
            )
        extracted = extract_partial_json_string_field(
            self.raw_text,
            field_name=preview_spec.field_name,
        )
        if extracted is None or not extracted.value:
            return None
        if (
            preview_spec.field_name == "command"
            and build_partial_apply_patch_preview(extracted.value) is not None
        ):
            return None
        return ToolCodePreview(
            code=extracted.value,
            language=preview_spec.language,
            complete=extracted.complete,
            variant=preview_spec.variant,
        )

    def has_apply_patch_preview(self) -> bool:
        if not self.stream_edit_previews:
            return False
        tool_name = self.canonical_tool_name or self.tool_name or "tool"
        stripped_text = self.raw_text.strip()
        if not stripped_text:
            return False

        if tool_name == "edit_file":
            return self._edit_file_preview() is not None

        if is_apply_patch_tool_name(tool_name):
            return build_apply_patch_preview_from_input(
                stripped_text,
                max_lines=self.apply_patch_preview_max_lines,
            ) is not None or (stripped_text.lstrip().startswith("*** Begin Patch"))

        if not is_shell_execution_tool(tool_name):
            return False

        parsed_args = _parse_json_value(self.raw_text)
        if parsed_args is not _JSON_PARSE_FAILED:
            if not isinstance(parsed_args, dict):
                return False
            command = parsed_args.get("command")
            return isinstance(command, str) and (
                build_apply_patch_preview(
                    command,
                    max_lines=self.apply_patch_preview_max_lines,
                )
                is not None
                or build_partial_apply_patch_preview(
                    command,
                    max_lines=self.apply_patch_preview_max_lines,
                )
                is not None
            )

        extracted = extract_partial_json_string_field(self.raw_text, field_name="command")
        return (
            extracted is not None
            and bool(extracted.value)
            and (
                build_partial_apply_patch_preview(
                    extracted.value,
                    max_lines=self.apply_patch_preview_max_lines,
                )
                is not None
            )
        )

    def render_text(self, *, prefix: str, pretty: bool) -> str:
        display_name = self.tool_name or "tool"
        canonical_name = self.canonical_tool_name or display_name
        header = self._render_header(prefix=prefix, tool_name=display_name)
        if self.sandbox:
            return header + "\n".join((self.display_text, *self.literal_rows))
        args_text = self._render_args_text(tool_name=canonical_name)

        if self.preserve_details and not self.completed:
            return header + self._preserved_in_progress_body(args_text, pretty=pretty)

        if self.completed:
            compact_body = self._completed_body(args_text)
            if self._is_generic_json_prefix(canonical_name):
                return header + compact_body
            return header + self._with_trailing_newline(compact_body)

        if pretty:
            args_text = self._with_trailing_newline(args_text)
        return header + (args_text or "")

    @staticmethod
    def _render_header(*, prefix: str, tool_name: str) -> str:
        header_prefix = prefix.strip()
        return f"{header_prefix} {tool_name}\n" if header_prefix else f"{tool_name}\n"

    def _render_args_text(self, *, tool_name: str) -> str:
        if self.stream_edit_previews:
            edit_file_preview = self._edit_file_preview()
            if edit_file_preview is not None:
                return edit_file_preview

        args_text = self._apply_patch_args_text(tool_name)
        if not self.raw_text.strip():
            return args_text

        if self._uses_specialized_formatting(tool_name):
            parsed_args = _parse_json_value(self.raw_text)
            if isinstance(parsed_args, dict) and is_shell_execution_tool(tool_name):
                return self._shell_args_text(parsed_args) or args_text
            return self._partial_shell_args_text(tool_name) or args_text

        return self._generic_json_prefix(tool_name) or args_text

    def _uses_specialized_formatting(self, tool_name: str) -> bool:
        return (
            tool_name == "tool"
            or tool_name == "edit_file"
            or is_apply_patch_tool_name(tool_name)
            or is_shell_execution_tool(tool_name)
            or _tool_code_preview_spec(self.tool_metadata) is not None
        )

    def _is_generic_json_prefix(self, tool_name: str) -> bool:
        return self._generic_json_prefix(tool_name) is not None

    def _generic_json_prefix(self, tool_name: str) -> str | None:
        if self._uses_specialized_formatting(tool_name):
            return None
        if self.json_formatter is None or self.json_formatter_length > len(self.raw_text):
            self.json_formatter = JsonPrefixFormatter()
            self.json_formatter_length = 0
        if self.json_formatter_length < len(self.raw_text):
            self.json_formatter.append(self.raw_text[self.json_formatter_length :])
            self.json_formatter_length = len(self.raw_text)
        return self.json_formatter.formatted

    def _apply_patch_args_text(self, tool_name: str) -> str:
        if not self.stream_edit_previews:
            return self.display_text
        if not is_apply_patch_tool_name(tool_name):
            return self.display_text

        stripped_text = self.raw_text.strip()
        if not stripped_text:
            return self.display_text

        preview = build_apply_patch_preview_from_input(
            stripped_text,
            max_lines=self.apply_patch_preview_max_lines,
        )
        if preview is not None:
            return format_apply_patch_preview(preview)
        if stripped_text.lstrip().startswith("*** Begin Patch"):
            return format_partial_apply_patch_preview(
                stripped_text,
                max_lines=self.apply_patch_preview_max_lines,
            )
        return self.display_text

    def _shell_args_text(self, parsed_args: dict[str, Any]) -> str | None:
        if not self.stream_edit_previews:
            return None
        command = parsed_args.get("command")
        if not isinstance(command, str):
            return None

        preview = build_apply_patch_preview(
            command,
            max_lines=self.apply_patch_preview_max_lines,
        )
        if preview is not None:
            return format_apply_patch_preview(
                preview,
                other_args=extract_non_command_args(parsed_args),
            )
        return build_partial_apply_patch_preview(
            command,
            other_args=extract_non_command_args(parsed_args),
            max_lines=self.apply_patch_preview_max_lines,
        )

    def _partial_shell_args_text(self, tool_name: str) -> str | None:
        if not self.stream_edit_previews:
            return None
        if not is_shell_execution_tool(tool_name):
            return None

        extracted = extract_partial_json_string_field(self.raw_text, field_name="command")
        if extracted is None or not extracted.value:
            return None
        return build_partial_apply_patch_preview(
            extracted.value,
            max_lines=self.apply_patch_preview_max_lines,
        )

    def _edit_file_preview(self) -> str | None:
        if self.canonical_tool_name != "edit_file":
            return None

        parsed_args = _parse_json_value(self.raw_text)
        if isinstance(parsed_args, dict):
            preview = build_edit_file_preview(parsed_args)
            if preview is not None:
                return format_edit_file_preview(
                    preview,
                    max_lines=self.apply_patch_preview_max_lines,
                )

        fields = {
            field_name: extract_partial_json_string_field(self.raw_text, field_name=field_name)
            for field_name in ("path", "old_string", "new_string")
        }
        preview = build_partial_edit_file_preview(
            path=fields["path"].value if fields["path"] else None,
            old_string=fields["old_string"].value if fields["old_string"] else None,
            new_string=fields["new_string"].value if fields["new_string"] else None,
        )
        if preview is None:
            return None
        return format_edit_file_preview(
            preview,
            max_lines=self.apply_patch_preview_max_lines,
        )

    def _preserved_in_progress_body(self, args_text: str, *, pretty: bool) -> str:
        parts: list[str] = []
        if args_text:
            parts.append(self._labeled_section("args", args_text))
        if self.status_text:
            parts.append(self._labeled_section("status", self.status_text))
        if self.result_text:
            parts.append(self._labeled_section("result", self.result_text))
        body = "\n".join(part for part in parts if part)
        return self._with_trailing_newline(body) if pretty else body

    @staticmethod
    def _with_trailing_newline(text: str) -> str:
        if text and not text.endswith("\n"):
            return f"{text}\n"
        return text

    def _completed_body(self, args_text: str) -> str:
        if self.family == "remote_tool":
            return self._completed_remote_tool_body(args_text)
        if tool_activity_family_uses_status_body(self.family):
            return self._completed_remote_status_body(args_text)
        if self.preserve_details:
            return self._labeled_tool_details(
                args_text,
                include_trivial_args=False,
            )
        return args_text

    def _completed_remote_tool_body(self, args_text: str) -> str:
        if self._status_is_failure():
            return self._labeled_tool_details(args_text)
        parts: list[str] = []
        if args_text:
            parts.append(args_text)
        if self.result_text:
            parts.append(self.result_text)
        elif self.status_text:
            parts.append(self.status_text)
        if parts:
            return "\n\n".join(parts)
        return ""

    def _completed_remote_status_body(self, args_text: str) -> str:
        if self._status_is_failure():
            return self._labeled_tool_details(
                args_text,
                include_trivial_args=False,
            )
        return self.result_text or self.status_text or args_text

    def _labeled_tool_details(
        self,
        args_text: str,
        *,
        include_trivial_args: bool = True,
    ) -> str:
        parts: list[str] = []
        if args_text and (include_trivial_args or not self._is_trivial_args(args_text)):
            parts.append(self._labeled_section("args", args_text))
        if self.status_text:
            parts.append(self._labeled_section("status", self.status_text))
        if self.result_text:
            parts.append(self._labeled_section("result", self.result_text))
        return "\n".join(part for part in parts if part)

    def _status_is_failure(self) -> bool:
        normalized = strip_casefold(self.status_text)
        return "failed" in normalized or "error" in normalized or "cancel" in normalized

    @staticmethod
    def _is_trivial_args(text: str) -> bool:
        normalized = text.strip()
        return normalized in {"", "{}", "[]"}

    @staticmethod
    def _labeled_section(label: str, text: str) -> str:
        normalized = text.rstrip("\n")
        if not normalized:
            return ""
        if "\n" in normalized:
            return f"{label}:\n{normalized}"
        return f"{label}: {normalized}"


@dataclass(slots=True)
class ToolEventContext:
    tool_use_id: str
    tool_name: str
    canonical_tool_name: str
    family: ToolActivityFamily
    tool_metadata: Mapping[str, Any] | None
    preserve_details: bool
    state: ToolStreamState | None


@dataclass(frozen=True)
class PartialJsonStringField:
    key: str
    value: str
    complete: bool


@dataclass(frozen=True)
class ToolCodePreview:
    code: str
    language: str
    complete: bool
    variant: Literal["code", "shell"] = "code"
    path: str | None = None
    literal_rows: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolCodePreviewSpec:
    field_name: str
    language: str
    variant: Literal["code", "shell"]
    raw_input: bool = False
    """The streamed tool input is the code itself (a freeform tool), not JSON arguments."""


def _tool_code_preview_spec(metadata: Mapping[str, Any] | None) -> ToolCodePreviewSpec | None:
    if not metadata:
        return None

    variant = metadata.get("variant")
    if variant == "code":
        code_arg = metadata.get("code_arg") or "code"
        language = metadata.get("language") or "python"
    elif variant == "shell":
        code_arg = "command"
        shell_path = metadata.get("shell_path")
        language = shell_syntax_language(
            metadata.get("shell_name"),
            shell_path=shell_path if isinstance(shell_path, str) else None,
        )
    else:
        return None

    if not isinstance(code_arg, str) or not code_arg:
        return None
    if not isinstance(language, str) or not language:
        return None
    return ToolCodePreviewSpec(
        field_name=code_arg,
        language=language,
        variant=variant,
        raw_input=metadata.get("code_format") == "raw",
    )


def _decode_json_string_at(raw_text: str, start_index: int) -> tuple[str, int, bool]:
    if start_index >= len(raw_text) or raw_text[start_index] != '"':
        return "", start_index, False

    result: list[str] = []
    index = start_index + 1
    length = len(raw_text)

    while index < length:
        char = raw_text[index]
        if char == '"':
            return "".join(result), index + 1, True
        if char != "\\":
            result.append(char)
            index += 1
            continue
        if index + 1 >= length:
            return "".join(result), length, False

        escape = raw_text[index + 1]
        replacement = _JSON_SIMPLE_ESCAPES.get(escape)
        if replacement is not None:
            result.append(replacement)
            index += 2
            continue
        if escape == "u":
            if index + 5 >= length:
                return "".join(result), length, False
            hex_digits = raw_text[index + 2 : index + 6]
            try:
                result.append(chr(int(hex_digits, 16)))
            except ValueError:
                result.append("\\u" + hex_digits)
            index += 6
            continue

        result.append(escape)
        index += 2

    return "".join(result), length, False


def _skip_json_whitespace(raw_text: str, index: int) -> int:
    while index < len(raw_text) and raw_text[index].isspace():
        index += 1
    return index


def _skip_json_string_value(raw_text: str, start_index: int) -> int:
    _, end_index, complete = _decode_json_string_at(raw_text, start_index)
    return end_index if complete else -1


def _advance_json_string_scan_state(current: str, *, escape: bool) -> tuple[bool, bool]:
    if escape:
        return True, False
    if current == "\\":
        return True, True
    if current == '"':
        return False, False
    return True, False


def _skip_json_container(raw_text: str, start_index: int) -> int:
    stack = [raw_text[start_index]]
    index = start_index + 1
    in_string = False
    escape = False
    matching = {"{": "}", "[": "]"}

    while index < len(raw_text):
        current = raw_text[index]
        if in_string:
            in_string, escape = _advance_json_string_scan_state(current, escape=escape)
            index += 1
            continue

        if current == '"':
            in_string = True
        elif current in "[{":
            stack.append(current)
        elif current in "]}":
            if not stack or matching[stack[-1]] != current:
                return -1
            stack.pop()
            if not stack:
                return index + 1
        index += 1

    return -1


def _skip_json_scalar(raw_text: str, start_index: int) -> int:
    index = start_index
    while index < len(raw_text) and raw_text[index] not in ",}":
        index += 1
    return index


def _skip_json_value(raw_text: str, start_index: int) -> int:
    if start_index >= len(raw_text):
        return -1

    char = raw_text[start_index]
    if char == '"':
        return _skip_json_string_value(raw_text, start_index)
    if char in "[{":
        return _skip_json_container(raw_text, start_index)
    return _skip_json_scalar(raw_text, start_index)


def _json_object_body_start(raw_text: str) -> int:
    index = _skip_json_whitespace(raw_text, 0)
    if index >= len(raw_text) or raw_text[index] != "{":
        return -1
    return index + 1


def _decode_json_field_key(raw_text: str, index: int) -> tuple[str, int] | None:
    if index >= len(raw_text) or raw_text[index] != '"':
        return None

    key, index, key_complete = _decode_json_string_at(raw_text, index)
    if not key_complete:
        return None

    index = _skip_json_whitespace(raw_text, index)
    if index >= len(raw_text) or raw_text[index] != ":":
        return None
    index = _skip_json_whitespace(raw_text, index + 1)
    if index >= len(raw_text):
        return None
    return key, index


def _decode_partial_json_string_field_value(
    raw_text: str,
    *,
    field_name: str,
    index: int,
) -> PartialJsonStringField | None:
    if raw_text[index] != '"':
        return None

    value, _end_index, complete = _decode_json_string_at(raw_text, index)
    return PartialJsonStringField(
        key=field_name,
        value=value,
        complete=complete,
    )


def _next_json_field(
    raw_text: str,
    index: int,
) -> tuple[str | None, int]:
    index = _skip_json_whitespace(raw_text, index)
    if index >= len(raw_text) or raw_text[index] == "}":
        return None, -1
    if raw_text[index] == ",":
        return "", index + 1

    field = _decode_json_field_key(raw_text, index)
    if field is None:
        return None, -1
    return field


def extract_partial_json_string_field(
    raw_text: str,
    *,
    field_name: str,
) -> PartialJsonStringField | None:
    if not raw_text:
        return None

    index = _json_object_body_start(raw_text)
    if index < 0:
        return None

    while index < len(raw_text):
        key, index = _next_json_field(raw_text, index)
        if key == "":
            continue
        if key is None:
            return None

        if key != field_name:
            index = _skip_json_value(raw_text, index)
            if index < 0:
                return None
            continue

        return _decode_partial_json_string_field_value(
            raw_text,
            field_name=field_name,
            index=index,
        )

    return None


def _parse_json_value(raw_text: str) -> Any:
    if not raw_text:
        return _JSON_PARSE_FAILED
    try:
        return json.loads(raw_text)
    except Exception:
        return _JSON_PARSE_FAILED


def _tool_event_chunk(info: Mapping[str, Any] | None) -> str:
    if not info:
        return ""
    return str(info.get("chunk") or "")


def _tool_status_chunk(
    info: Mapping[str, Any] | None,
    family: ToolActivityFamily,
) -> str:
    chunk = _tool_event_chunk(info)
    if chunk or not info:
        return chunk
    raw_status = info.get("status")
    if not isinstance(raw_status, str):
        return ""
    return tool_activity_status_text(
        family=family,
        status=raw_status,
    ) or tool_activity_status_text(
        family="tool",
        status=raw_status,
    )


class StreamSegmentAssembler:
    """Route streamed chunks into markdown/reasoning/tool segments."""

    def __init__(
        self,
        *,
        base_kind: BaseSegmentKind,
        tool_prefix: str,
        tool_metadata_resolver: Callable[[str], Mapping[str, Any] | None] | None = None,
        apply_patch_preview_max_lines: int | None = None,
        stream_edit_previews: bool = True,
    ) -> None:
        self._base_kind = base_kind
        self._buffer = StreamSegmentBuffer(base_kind)
        self._reasoning_parser = ReasoningStreamParser()
        self._reasoning_active = False
        self._tool_prefix = tool_prefix
        self._tool_metadata_resolver = tool_metadata_resolver
        self._apply_patch_preview_max_lines = apply_patch_preview_max_lines
        self._stream_edit_previews = stream_edit_previews
        self._tool_states: dict[str, ToolStreamState] = {}
        self._fallback_tool_counter = 0
        self._last_tool_id: str | None = None
        self._committed_state = self._capture_state()

    @property
    def segments(self) -> list[StreamSegment]:
        return self._buffer.segments

    @property
    def pending_table_row(self) -> str:
        return self._buffer.pending_table_row

    def has_pending_content(self) -> bool:
        """Return True when buffered stream state can still emit content on flush."""
        if self._buffer.pending_table_row:
            return True
        if self._reasoning_parser.in_think or self._reasoning_parser.has_pending_text:
            return True
        return any(state.has_visible_content() for state in self._tool_states.values())

    def handle_stream_chunk(self, chunk: StreamChunk) -> bool:
        if chunk.event == "rollback":
            self._restore_committed_state()
            return True
        if chunk.event == "commit":
            self._committed_state = self._capture_state()
            return False
        if not chunk.text:
            return False

        if not chunk.is_reasoning and self._process_reasoning_tags(chunk.text):
            return True

        if chunk.is_reasoning:
            if not self._reasoning_active:
                self._buffer.ensure_separator()
                self._reasoning_active = True
            return self._buffer.append_reasoning(chunk.text)

        if self._reasoning_active:
            self._reasoning_active = False
            self._buffer.mark_reasoning_boundary()

        return self._buffer.append_content(chunk.text)

    def reset(self) -> None:
        """Reset all streamed content and establish a new clean boundary."""

        self._buffer = StreamSegmentBuffer(self._base_kind)
        self._reasoning_parser = ReasoningStreamParser()
        self._reasoning_active = False
        self._tool_states.clear()
        self._fallback_tool_counter = 0
        self._last_tool_id = None
        self._committed_state = self._capture_state()

    def _capture_state(
        self,
    ) -> tuple[
        StreamSegmentBuffer,
        ReasoningStreamParser,
        bool,
        dict[str, ToolStreamState],
        int,
        str | None,
    ]:
        return (
            deepcopy(self._buffer),
            deepcopy(self._reasoning_parser),
            self._reasoning_active,
            deepcopy(self._tool_states),
            self._fallback_tool_counter,
            self._last_tool_id,
        )

    def _restore_committed_state(self) -> None:
        (
            self._buffer,
            self._reasoning_parser,
            self._reasoning_active,
            self._tool_states,
            self._fallback_tool_counter,
            self._last_tool_id,
        ) = deepcopy(self._committed_state)

    def handle_text(self, chunk: str) -> bool:
        if not chunk:
            return False
        if self._process_reasoning_tags(chunk):
            return True
        if self._reasoning_active:
            self._reasoning_active = False
            self._buffer.mark_reasoning_boundary()
        return self._buffer.append_content(chunk)

    def flush(self) -> bool:
        if not self._reasoning_parser.has_pending_text:
            return False
        segments = self._reasoning_parser.flush()
        return self._handle_reasoning_segments(segments)

    def handle_tool_event(self, event_type: str, info: dict[str, Any] | None) -> bool:
        if event_type not in _TOOL_EVENT_TYPES:
            return False

        context = self._tool_event_context(event_type, info)

        if event_type == "stop":
            return self._stop_tool_event(context)

        if event_type == "status":
            return self._apply_tool_event_update(
                context,
                chunk=_tool_status_chunk(info, context.family),
                apply_chunk=self._apply_status,
            )

        chunk = _tool_event_chunk(info)
        if event_type == "replace":
            return self._apply_tool_event_update(
                context,
                chunk=chunk,
                apply_chunk=self._apply_replacement,
            )
        if event_type == "start":
            return self._start_tool_event(context, chunk)
        return self._append_tool_event_chunk(context, chunk)

    def _tool_event_context(
        self,
        event_type: str,
        info: Mapping[str, Any] | None,
    ) -> ToolEventContext:
        raw_tool_name = info.get("tool_name") if info else None
        lookup_tool_name = str(raw_tool_name) if raw_tool_name else ""
        raw_family = info.get("presentation_family") if info else None
        presentation = build_tool_activity_presentation(
            tool_name=lookup_tool_name or "tool",
            family=raw_family if is_tool_activity_family(raw_family) else None,
            phase="call",
        )
        presentation_family = presentation.family
        raw_display_name = info.get("tool_display_name") if info else None
        provided_identity = bool(raw_display_name or raw_tool_name)
        tool_name = str(raw_display_name or presentation.display_name)
        tool_use_id = str(info.get("tool_use_id")) if info and info.get("tool_use_id") else ""

        if not tool_use_id:
            if event_type == "start":
                tool_use_id = self._fallback_tool_id()
            else:
                tool_use_id = self._last_tool_id or self._fallback_tool_id()
        self._last_tool_id = tool_use_id

        state = self._tool_states.get(tool_use_id)
        if state is not None and provided_identity:
            if raw_display_name or not state.canonical_tool_name:
                state.tool_name = tool_name
            if lookup_tool_name:
                state.canonical_tool_name = lookup_tool_name
        if state is not None and (
            provided_identity or (info and info.get("presentation_family") is not None)
        ):
            state.family = presentation_family
        if state is not None:
            tool_name = state.tool_name
            lookup_tool_name = state.canonical_tool_name
            presentation_family = state.family
        tool_metadata = self._resolve_tool_metadata(lookup_tool_name, info)
        if state is not None and tool_metadata is not None:
            state.tool_metadata = tool_metadata
        preserve_details = info.get("preserve_details") if info else None
        if not isinstance(preserve_details, bool):
            preserve_details = tool_activity_family_preserves_sections(presentation_family)
        if state is not None and preserve_details:
            state.preserve_details = True

        return ToolEventContext(
            tool_use_id=tool_use_id,
            tool_name=tool_name,
            canonical_tool_name=lookup_tool_name,
            family=presentation_family,
            tool_metadata=tool_metadata,
            preserve_details=preserve_details,
            state=state,
        )

    def _ensure_context_tool_state(self, context: ToolEventContext) -> ToolStreamState:
        return self._ensure_tool_state(
            state=context.state,
            tool_use_id=context.tool_use_id,
            tool_name=context.tool_name,
            canonical_tool_name=context.canonical_tool_name,
            family=context.family,
            tool_metadata=context.tool_metadata,
            preserve_details=context.preserve_details,
        )

    def _start_tool_event(self, context: ToolEventContext, chunk: str) -> bool:
        state = self._ensure_context_tool_state(context)
        state.completed = False
        if not chunk:
            return False
        state.append(chunk)
        self._update_tool_segment(state, pretty=False)
        return True

    def _append_tool_event_chunk(self, context: ToolEventContext, chunk: str) -> bool:
        if not chunk:
            return False
        state = self._ensure_context_tool_state(context)
        before = len(state.display_text)
        done = state.sandbox.done if state.sandbox else None
        state.append(chunk)
        if state.sandbox and state.sandbox.done == done and len(state.display_text) == before:
            return False
        self._update_tool_segment(state, pretty=False)
        return True

    def _apply_tool_event_update(
        self,
        context: ToolEventContext,
        *,
        chunk: str,
        apply_chunk: Callable[[ToolStreamState, str], None],
    ) -> bool:
        if not chunk:
            return False
        state = self._ensure_context_tool_state(context)
        apply_chunk(state, chunk)
        self._update_tool_segment(state, pretty=False)
        return True

    def _stop_tool_event(self, context: ToolEventContext) -> bool:
        state = context.state
        if state is None:
            return False
        state.completed = True
        if state.sandbox:
            state.finish_sandbox()
        if not state.has_visible_content():
            self._remove_tool_state(context.tool_use_id)
            return False
        self._update_tool_segment(state, pretty=True)
        self._remove_tool_state(context.tool_use_id)
        return True

    def _remove_tool_state(self, tool_use_id: str) -> None:
        self._tool_states.pop(tool_use_id, None)
        if self._last_tool_id == tool_use_id:
            self._last_tool_id = None

    def compact(self, window_segments: list[StreamSegment]) -> None:
        if not window_segments or self._tool_states:
            return
        segments = self._buffer.segments
        if not segments:
            return
        filtered = [(idx, segment) for idx, segment in enumerate(segments) if segment.text]
        if not filtered:
            return
        last_window = window_segments[-1]
        last_pos = next(
            (pos for pos, (_, segment) in enumerate(filtered) if segment is last_window),
            None,
        )
        if last_pos is None:
            last_pos = len(filtered) - 1
            last_index = filtered[last_pos][0]
            last_segment = segments[last_index]
            if (
                last_segment.kind != last_window.kind
                or last_segment.tool_use_id != last_window.tool_use_id
                or not last_segment.text.endswith(last_window.text)
            ):
                return
        start_pos = last_pos - (len(window_segments) - 1)
        if start_pos < 0:
            return
        if start_pos >= len(filtered):
            return
        start_index = filtered[start_pos][0]
        first_window = window_segments[0]
        original_first = segments[start_index]
        if first_window is not original_first:
            original_first.text = first_window.text
        if start_index > 0:
            del segments[:start_index]

    def _start_tool(
        self,
        tool_use_id: str,
        tool_name: str,
        canonical_tool_name: str,
        *,
        family: ToolActivityFamily,
        tool_metadata: Mapping[str, Any] | None = None,
        preserve_details: bool = False,
        create_segment: bool = True,
    ) -> ToolStreamState:
        segment_index: int | None = None
        if create_segment:
            self._buffer.consume_reasoning_gap()
            self._buffer.ensure_separator()
            segment = StreamSegment(
                kind="tool",
                text="",
                tool_name=tool_name,
                tool_use_id=tool_use_id,
                tool_family=family,
            )
            self._buffer.append_segment(segment)
            segment_index = len(self._buffer.segments) - 1
        state = ToolStreamState(
            tool_use_id=tool_use_id,
            tool_name=tool_name,
            canonical_tool_name=canonical_tool_name,
            family=family,
            segment_index=segment_index,
            tool_metadata=tool_metadata,
            apply_patch_preview_max_lines=self._apply_patch_preview_max_lines,
            stream_edit_previews=self._stream_edit_previews,
            preserve_details=preserve_details,
        )
        self._tool_states[tool_use_id] = state
        return state

    def _ensure_tool_state(
        self,
        *,
        state: ToolStreamState | None,
        tool_use_id: str,
        tool_name: str,
        canonical_tool_name: str,
        family: ToolActivityFamily,
        tool_metadata: Mapping[str, Any] | None,
        preserve_details: bool,
    ) -> ToolStreamState:
        if state is not None:
            return state
        return self._start_tool(
            tool_use_id,
            tool_name,
            canonical_tool_name,
            family=family,
            tool_metadata=tool_metadata,
            preserve_details=preserve_details,
            create_segment=False,
        )

    @staticmethod
    def _reset_tool_body(state: ToolStreamState) -> None:
        state.raw_text = ""
        state.display_text = ""
        state.decoder = LiteralNewlineDecoder()
        state.json_formatter = None
        state.json_formatter_length = 0
        state.sandbox = None
        state.sandbox_chunks.clear()
        state.literal_rows = ()

    @classmethod
    def _apply_replacement(cls, state: ToolStreamState, chunk: str) -> None:
        if state.preserve_details:
            state.result_text = chunk
            return
        cls._reset_tool_body(state)
        state.append(chunk)

    @classmethod
    def _apply_status(cls, state: ToolStreamState, chunk: str) -> None:
        if state.preserve_details:
            state.status_text = chunk
            return
        cls._reset_tool_body(state)
        state.append(chunk)

    def _resolve_tool_metadata(
        self,
        tool_name: str,
        info: Mapping[str, Any] | None,
    ) -> Mapping[str, Any] | None:
        if info:
            metadata = info.get("tool_metadata")
            if isinstance(metadata, Mapping):
                return metadata
        if self._tool_metadata_resolver is None or not tool_name:
            return None
        return resolve_stream_metadata(tool_name, self._tool_metadata_resolver)

    def _update_tool_segment(self, state: ToolStreamState, *, pretty: bool) -> None:
        if state.segment_index is None or state.segment_index >= len(self._buffer.segments):
            self._buffer.consume_reasoning_gap()
            self._buffer.ensure_separator()
            segment = StreamSegment(
                kind="tool",
                text="",
                tool_name=state.tool_name,
                tool_use_id=state.tool_use_id,
                tool_family=state.family,
            )
            self._buffer.append_segment(segment)
            state.segment_index = len(self._buffer.segments) - 1
        segment = self._buffer.segments[state.segment_index]
        segment.text = state.render_text(prefix=self._tool_prefix, pretty=pretty)
        segment.tool_name = state.tool_name
        segment.tool_family = state.family
        segment.tool_completed = state.completed
        segment.code_preview = state.code_preview()
        segment.apply_patch_preview = state.has_apply_patch_preview()

    def _fallback_tool_id(self) -> str:
        self._fallback_tool_counter += 1
        return f"tool-{self._fallback_tool_counter}"

    def _process_reasoning_tags(self, chunk: str) -> bool:
        should_process = (
            self._reasoning_parser.has_pending_text
            or self._reasoning_parser.in_think
            or "<" in chunk
        )
        if not should_process:
            return False
        segments = self._reasoning_parser.feed(chunk)
        return self._handle_reasoning_segments(segments)

    def _handle_reasoning_segments(self, segments: list[ReasoningSegment]) -> bool:
        if not segments:
            return False
        handled = False
        emitted_non_reasoning = False

        for segment in segments:
            if segment.is_thinking:
                if not self._reasoning_active:
                    self._buffer.ensure_separator()
                    self._reasoning_active = True
                handled = self._buffer.append_reasoning(segment.text) or handled
            else:
                if self._reasoning_active:
                    self._reasoning_active = False
                    self._buffer.mark_reasoning_boundary()
                emitted_non_reasoning = True
                handled = self._buffer.append_content(segment.text) or handled

        if (
            self._reasoning_active
            and not self._reasoning_parser.in_think
            and not emitted_non_reasoning
        ):
            self._reasoning_active = False
            self._buffer.mark_reasoning_boundary()

        return handled


__all__ = [
    "SegmentKind",
    "BaseSegmentKind",
    "StreamSegment",
    "StreamSegmentAssembler",
    "StreamSegmentBuffer",
]
