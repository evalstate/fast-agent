"""``ConsoleDisplay`` adapter routing streaming, PTC, and tool events into ``SessionActivityStore``."""

from __future__ import annotations

import re
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rich.text import Text

from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.core.logging.listeners import EventListener, convert_log_event
from fast_agent.event_progress import ProgressAction
from fast_agent.mcp.tool_result_metadata import get_tool_result_media_preview
from fast_agent.ptc.prompt import PTC_TOOL_NAME
from fast_agent.ptc.search import ToolSearchResult
from fast_agent.ptc.transcript import SandboxResult
from fast_agent.tools.invocation_context import outer_tool_call_id
from fast_agent.ui.console_display import ConsoleDisplay
from fast_agent.ui.display_suppression import (
    display_chat_enabled,
    display_status_enabled,
    display_tools_enabled,
)
from fast_agent.ui.live.hc_parser import parse_hc_shell_commands
from fast_agent.ui.live.model import (
    AssistantProseItem,
    CompactionDelta,
    ImageBlockItem,
    ToolSearchSummary,
)
from fast_agent.ui.live.reducer import (
    ProjectedToolResult,
    extract_sandbox_code_arg,
    project_tool_result_for_live,
)
from fast_agent.ui.live.styles import (
    make_link_style,
    render_trusted_markup_ansi16,
    resolve_glyph_set,
    resolve_style,
    sanitize_display_text,
    sanitize_rich_text_ansi16,
)
from fast_agent.ui.mermaid_utils import (
    create_mermaid_live_link,
    detect_diagram_type,
    extract_mermaid_diagrams,
)
from fast_agent.ui.tool_previews import read_regular_text_file
from fast_agent.utils.tool_names import normalize_tool_name

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping

    from mcp.types import CallToolResult
    from rich.console import Group

    from fast_agent.command_actions.models import PluginCommandActionImage
    from fast_agent.config import TerminalImageSettings
    from fast_agent.core.logging.events import Event
    from fast_agent.llm.stream_types import StreamChunk
    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.live.model import (
        LivePhase,
        SandboxChildCall,
        SessionActivityStore,
        ToolRowItem,
    )
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.streaming import StreamContextBaseline, StreamingHandle
    from fast_agent.ui.tool_display import ToolCallDisplayRequest, ToolResultDisplayRequest

    type AssistantResponseCallback = Callable[[str | Text | PromptMessageExtended], None]


def _record_result_images(
    reducer: ActivityReducer,
    result: Any,
    *,
    agent_name: str = "agent",
) -> None:
    if result is None:
        return
    try:
        from fast_agent.ui.terminal_images import extract_image_render_items

        blocks = get_tool_result_media_preview(result) or getattr(result, "content", None)
        if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes)):
            return
        for item in extract_image_render_items(blocks):
            art = item.artifact
            reducer.add_image_block(
                art.data,
                art.mime_type,
                label=art.label,
                uri=art.uri,
                metadata=item.metadata,
                agent_name=agent_name,
            )
    except Exception:
        return


def _has_matching_user_image(
    reducer: ActivityReducer,
    *,
    uri: str | None,
    data_len: int,
    label: str,
) -> bool:
    active = reducer.store.active_turn
    if active is None:
        return False
    clean_uri = sanitize_display_text(uri, preserve_newlines=False) if uri else None
    clean_label = sanitize_display_text(label, preserve_newlines=False)
    for existing in active.items:
        if (
            isinstance(existing, ImageBlockItem)
            and existing.role == "user"
            and existing.uri == clean_uri
            and len(existing.data) == data_len
            and existing.label == clean_label
        ):
            return True
    return False


def record_message_images(
    reducer: ActivityReducer,
    message: Any,
    *,
    agent_name: str = "agent",
    role: Literal["user", "assistant"] = "assistant",
) -> None:
    content = getattr(message, "content", None)
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
        return
    try:
        from fast_agent.ui.terminal_images import extract_image_render_items

        for item in extract_image_render_items(content):
            art = item.artifact
            if role == "user" and _has_matching_user_image(
                reducer,
                uri=art.uri,
                data_len=len(art.data),
                label=art.label,
            ):
                continue
            reducer.add_image_block(
                art.data,
                art.mime_type,
                label=art.label,
                uri=art.uri,
                metadata=item.metadata,
                agent_name=agent_name,
                role=role,
            )
    except Exception:
        return


_record_message_images = record_message_images


def _extract_result_process_id(result: Any) -> str | None:
    if result is None:
        return None
    if hasattr(result, "structured_content"):
        structured = getattr(result, "structured_content", None)
    else:
        structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        pid = structured.get("process_id")
        if isinstance(pid, str) and pid.strip():
            return pid.strip()
    meta = getattr(result, "meta", None)
    if isinstance(meta, dict):
        proc_meta = meta.get("fast-agent.process")
        if isinstance(proc_meta, dict):
            pid = proc_meta.get("process_id")
            if isinstance(pid, str) and pid.strip():
                return pid.strip()
        pid = meta.get("process_id")
        if isinstance(pid, str) and pid.strip():
            return pid.strip()
    return None


def _tool_search_summary(arguments: dict[str, Any], result: ToolSearchResult) -> ToolSearchSummary:
    def label(value: object) -> str:
        if not isinstance(value, str):
            return ""
        return " ".join(sanitize_display_text(value).splitlines()).strip()

    return ToolSearchSummary(
        query=label(arguments.get("query")),
        server=label(arguments.get("server")),
        status=label(result.status),
        top_match=label(result.top_match) or None,
        already_shown=result.already_shown,
        sources=tuple(
            replace(source, source=label(source.source), top_match=label(source.top_match))
            for source in result.sources
        ),
    )


def _extract_call_tool_result_text(result: Any) -> str:
    if result is None:
        return ""
    base_text = ""
    content = getattr(result, "content", None)
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            text = getattr(block, "text", None)
            if isinstance(text, str) and text:
                parts.append(text)
        if parts:
            base_text = "\n".join(parts)
    elif isinstance(result, str):
        base_text = result
    pid = _extract_result_process_id(result)
    if pid and pid not in base_text:
        return f"{base_text}\nprocess_id={pid}" if base_text else f"process_id={pid}"
    return base_text


_LOCAL_EDIT_SERVERS: frozenset[str | None] = frozenset({None, "", "local", "acp_terminal"})
_LOCAL_EDIT_TOOLS: frozenset[str] = frozenset({"edit_file", "replace_in_file", "str_replace"})
_ANCHOR_MAX_BYTES = 2 * 1024 * 1024


def _locate_edit_anchor_line(
    path_str: str,
    new_string: str,
    *,
    cwd: Path | None = None,
) -> int | None:
    """Return 1-based start line of ``new_string`` in a regular file iff it appears exactly once."""
    if not path_str or not new_string or "\x00" in path_str:
        return None
    target = Path(path_str)
    if not target.is_absolute() and cwd is not None:
        target = cwd / target
    content = read_regular_text_file(target, max_bytes=_ANCHOR_MAX_BYTES)
    if content is None:
        return None
    first_idx = content.find(new_string)
    if first_idx == -1 or content.find(new_string, first_idx + 1) != -1:
        return None
    return 1 + content[:first_idx].count("\n")


def _tidy_auto_compact_notice(raw: str) -> str:
    """Strip leaked A3 hook framing (e.g. ``│  extension auto-compact — ``) for live notices."""
    text = raw.strip().lstrip("│|▎").strip()
    if text.lower().startswith("extension "):
        text = text[len("extension ") :].strip()
    text = text.replace(" — ", " · ").replace(" -- ", " · ")
    return text


def _extract_message_text(message: Any) -> str:
    if message is None:
        return ""
    if isinstance(message, str):
        return message
    plain = getattr(message, "plain", None)
    if isinstance(plain, str):
        return plain
    all_text = getattr(message, "all_text", None)
    if callable(all_text):
        return str(all_text() or "")
    last_text = getattr(message, "last_text", None)
    if callable(last_text):
        return str(last_text() or "")
    return str(message)


class LiveStreamingHandle:
    """``StreamingHandle`` implementation feeding ``ActivityReducer`` without writing to stdout."""

    def __init__(
        self,
        store: SessionActivityStore,
        reducer: ActivityReducer,
        *,
        agent_name: str = "agent",
        model: str | None = None,
        on_assistant_response: AssistantResponseCallback | None = None,
    ) -> None:
        self._store = store
        self._reducer = reducer
        self._agent_name = agent_name
        self._closed = False
        self._last_tool_use_id: str | None = None
        self._tool_names_by_id: dict[str, str] = {}
        self._web_rows: dict[str, ToolRowItem] = {}
        self._prose_ids: set[str] = set()
        self._attempt_ids: set[str] = set()
        self._on_assistant_response = on_assistant_response
        if model:
            self._reducer.set_model(model, notify=False)

    def update_model(self, model: str | None) -> None:
        self._reducer.set_model(model)

    def update(self, chunk: str) -> None:
        if self._closed or not chunk:
            return
        self._write_prose(chunk)

    def _write_prose(self, text: str, *, replace: bool = False) -> None:
        write = self._reducer.replace_prose if replace else self._reducer.append_prose
        item = write(text, agent_name=self._agent_name)
        if item is not None:
            self._prose_ids.add(item.item_id)
            self._attempt_ids.add(item.item_id)

    def update_chunk(self, chunk: StreamChunk) -> None:
        if self._closed:
            return
        event = getattr(chunk, "event", "delta")
        reset = bool(getattr(chunk, "reset", False))
        if event == "commit":
            self._reducer.seal_stream_text()
            self._attempt_ids.clear()
            return
        if event == "rollback":
            self._prose_ids.difference_update(self._attempt_ids)
            self._web_rows = {
                key: row
                for key, row in self._web_rows.items()
                if row.item_id not in self._attempt_ids
            }
            self._last_tool_use_id = None
            self._tool_names_by_id.clear()
            self._reducer.rollback_stream_attempt(self._attempt_ids)
            self._attempt_ids.clear()
            return

        replace = reset or event in ("replace", "reset")
        if not replace and not chunk.text:
            return
        if chunk.is_reasoning:
            write = self._reducer.replace_reasoning if replace else self._reducer.append_reasoning
            item = write(chunk.text or "", agent_name=self._agent_name)
            if item is not None:
                self._attempt_ids.add(item.item_id)
        else:
            self._write_prose(chunk.text or "", replace=replace)

    def handle_tool_event(self, event_type: str, info: dict[str, Any] | None = None) -> None:
        if self._closed or not display_tools_enabled():
            return
        payload = info or {}
        raw_id = payload.get("tool_use_id")
        tool_use_id = str(raw_id) if raw_id else None
        if tool_use_id:
            self._last_tool_use_id = tool_use_id
        else:
            tool_use_id = self._last_tool_use_id

        raw_name = payload.get("tool_name")
        tool_name = str(raw_name) if raw_name else None
        if tool_use_id and tool_name:
            self._tool_names_by_id[tool_use_id] = tool_name
        elif tool_use_id and not tool_name:
            tool_name = self._tool_names_by_id.get(tool_use_id)

        chunk = str(payload.get("chunk") or "")

        if tool_name == PTC_TOOL_NAME:
            if event_type in ("start", "delta", "replace"):
                cell = self._reducer.stream_sandbox_code_delta(
                    tool_use_id,
                    chunk,
                    agent_name=self._agent_name,
                    replace=(event_type == "replace"),
                )
                self._attempt_ids.add(cell.item_id)
            elif event_type == "stop":
                self._reducer.set_phase("running", detail="exec_sandbox")
            return

        # Hosted searches run inside generation and never reach show_tool_call.
        if tool_use_id and tool_use_id in self._web_rows:
            if event_type == "stop" and self._web_rows[tool_use_id].state == "running":
                self._reducer.finish_tool_call(
                    tool_use_id,
                    is_error=payload.get("status") == "failed",
                    cancelled=payload.get("status") == "cancelled",
                )
            return
        if (
            event_type == "start"
            and tool_use_id
            and payload.get("presentation_family") == "web_search"
        ):
            row = self._reducer.start_tool_call(
                "web_search",
                tool_use_id=tool_use_id,
                agent_name=self._agent_name,
                provider_hosted=True,
            )
            assert row is not None
            self._web_rows[tool_use_id] = row
            self._attempt_ids.add(row.item_id)
            return

        if event_type == "start":
            self._reducer.set_phase("running", detail=tool_name or "tool")
        elif event_type == "status" and chunk:
            self._reducer.set_phase("running", detail=chunk[:80])

    def finalize(self, message: PromptMessageExtended | str) -> None:
        if self._closed:
            return
        self._attempt_ids.clear()
        self._reducer.seal_reasoning()
        if not isinstance(message, str) and display_tools_enabled():
            self._reducer.record_web_tools(
                message, agent_name=self._agent_name, streamed=self._web_rows
            )
        else:
            for row in self._web_rows.values():
                if row.state == "running":
                    self._reducer.finish_tool_call(row.tool_use_id)
        _record_message_images(self._reducer, message, agent_name=self._agent_name)
        text = _extract_message_text(message) or None
        acknowledge = self._on_assistant_response
        if acknowledge is not None and (text is None or not self._reconcile_split_prose(text)):
            acknowledge = None
        item = self._reducer.finalize_prose(
            text,
            agent_name=self._agent_name,
            streamed_prose_ids=self._prose_ids,
        )
        if item is not None and acknowledge is not None:
            acknowledge(message)

    def _reconcile_split_prose(self, text: str) -> bool:
        """Keep sealed split rows in place and give the remaining final prose to the last row."""
        turn = self._store.active_turn
        if turn is None or len(self._prose_ids) < 2:
            return True
        parts = [
            item
            for item in turn.items
            if isinstance(item, AssistantProseItem) and item.item_id in self._prose_ids
        ]
        if len(parts) < 2:
            return True

        remainder = sanitize_display_text(text)
        for part in parts[:-1]:
            prefix = part.markdown_text.strip()
            remainder = remainder.lstrip()
            if not remainder.startswith(prefix):
                # The final snapshot rewrote a sealed row; it cannot be reconciled in place.
                return False
            remainder = remainder[len(prefix) :]
        if remainder.strip() != parts[-1].markdown_text.strip():
            parts[-1].markdown_text = remainder
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for row in self._web_rows.values():
            if row.state == "running":
                self._reducer.finish_tool_call(row.tool_use_id, cancelled=True)
        self._reducer.seal_reasoning()

    def has_scrolled(self) -> bool:
        return False

    def preserve_final_frame(self) -> bool:
        return True

    async def wait_for_drain(self) -> None:
        return None


class LivePtcToolTranscript:
    """Drop-in replacement for ``PtcToolDisplay`` routing inner PTC calls into ``SandboxCellItem``."""

    def __init__(
        self,
        reducer: ActivityReducer,
        *,
        parent_tool_use_id: str | None = None,
    ) -> None:
        self._reducer = reducer
        self._parent_tool_use_id = parent_tool_use_id
        self._active_calls: dict[str, SandboxChildCall] = {}

    def _resolve_parent(self, call_id: str) -> str | None:
        if self._parent_tool_use_id:
            return self._parent_tool_use_id
        outer = outer_tool_call_id(call_id)
        return outer if outer != call_id else None

    def seal(self) -> None:
        return None

    def start(
        self,
        route: Any,
        tool: Any,
        arguments: Mapping[str, object],
        call_id: str,
    ) -> None:
        dest = getattr(route, "destination", None)
        server_name = getattr(dest, "server_name", None) if dest is not None else None
        tool_name = (
            getattr(dest, "tool_name", None)
            if dest is not None
            else (getattr(route, "name", None) or getattr(tool, "name", "tool"))
        )
        self._active_calls[call_id] = self._reducer.start_sandbox_child_call(
            call_id,
            str(tool_name or "tool"),
            dict(arguments),
            server_name=str(server_name) if server_name else None,
            parent_tool_use_id=self._resolve_parent(call_id),
        )

    def finish(
        self,
        call_id: str,
        *,
        result: CallToolResult | None = None,
        cancelled: bool = False,
        timing_ms: float = 0.0,
    ) -> bool:
        self._finish(call_id, result, cancelled, timing_ms, record_images=True)
        return False

    def _finish(
        self,
        call_id: str,
        result: CallToolResult | None,
        cancelled: bool,
        timing_ms: float,
        *,
        record_images: bool,
    ) -> None:
        call = self._active_calls.pop(call_id, None)
        if call is None:
            return
        proj = (
            project_tool_result_for_live(result, sandbox_child=True)
            if result is not None
            else ProjectedToolResult(text="", is_error=True)
        )
        finished = self._reducer.finish_sandbox_child_call(
            call_id,
            expected=call,
            is_error=proj.is_error,
            cancelled=cancelled,
            duration_ms=timing_ms,
            result_text=proj.text,
            process_id=proj.process_id,
        )
        if finished and record_images and not (proj.is_error or proj.hide_output or cancelled):
            _record_result_images(self._reducer, result)

    def start_shell(self, call_id: str, arguments: Mapping[str, object] | None = None) -> bool:
        self._active_calls[call_id] = self._reducer.start_sandbox_child_call(
            call_id,
            "shell",
            dict(arguments) if arguments else {},
            server_name=None,
            parent_tool_use_id=self._resolve_parent(call_id),
        )
        return True

    def finish_shell(
        self,
        call_id: str,
        *,
        result: CallToolResult | None = None,
        cancelled: bool = False,
        timing_ms: float = 0.0,
        show_result: Callable[..., Any] | None = None,
    ) -> None:
        _ = show_result
        self._finish(call_id, result, cancelled, timing_ms, record_images=False)

    def close(self) -> None:
        for call_id, call in tuple(self._active_calls.items()):
            self._reducer.finish_sandbox_child_call(call_id, expected=call, cancelled=True)
        self._active_calls.clear()


class LiveDisplay(ConsoleDisplay):
    """``ConsoleDisplay`` subclass that feeds ``SessionActivityStore`` instead of printing Rich panels."""

    consumes_streamed_assistant_message: bool = True
    manages_terminal_viewport: bool = True

    def __init__(
        self,
        store: SessionActivityStore,
        reducer: ActivityReducer,
        config: Any | None = None,
        *,
        on_assistant_response: AssistantResponseCallback | None = None,
    ) -> None:
        self.store = store
        self.reducer = reducer
        self._on_assistant_response = on_assistant_response
        super().__init__(config=config)

    # Fail-closed overrides preventing ConsoleDisplay from mutating global Rich themes
    # or printing directly to stdout while live mode owns the terminal frame.
    def _apply_console_theme(self) -> None:
        return None

    def _print_with_style(self, content: object, *, style: str | None) -> None:
        _ = style
        if not (display_status_enabled() or display_chat_enabled()):
            return
        plain = sanitize_display_text(
            _extract_message_text(content), preserve_newlines=False
        ).strip()
        if plain:
            self.reducer.add_notice("info", plain)

    def _print_plain_text(self, text: str, *, truncate: bool, style: str | None) -> None:
        _ = style
        if not (display_status_enabled() or display_chat_enabled()):
            return
        safe_text = self._truncate_text(text, truncate=truncate)
        plain = sanitize_display_text(safe_text, preserve_newlines=False).strip()
        if plain:
            self.reducer.add_notice("info", plain)

    def _print_pretty(self, content: object, *, truncate: bool, style: str | None) -> None:
        _ = style
        if not (display_status_enabled() or display_chat_enabled()):
            return
        safe_text = self._truncate_text(_extract_message_text(content), truncate=truncate)
        plain = sanitize_display_text(safe_text, preserve_newlines=False).strip()
        if plain:
            self.reducer.add_notice("info", plain)

    @contextmanager
    def streaming_assistant_message(
        self,
        *,
        name: str | None = None,
        model: str | None = None,
        show_hook_indicator: bool = False,
        tool_metadata_resolver: Callable[[str], Mapping[str, Any] | None] | None = None,
        context_baseline: StreamContextBaseline | None = None,
    ) -> Generator[StreamingHandle]:
        _ = (show_hook_indicator, tool_metadata_resolver, context_baseline)
        handle = LiveStreamingHandle(
            self.store,
            self.reducer,
            agent_name=name or self.store.world.agent_name,
            model=model,
            on_assistant_response=self._on_assistant_response,
        )
        try:
            yield handle
        finally:
            handle.close()

    def ptc_tool_display(self, name: str | None) -> Any:
        _ = name
        if not display_tools_enabled():
            return None
        return LivePtcToolTranscript(self.reducer)

    def _render_tool_call(
        self,
        request: ToolCallDisplayRequest,
        *,
        request_count: int = 1,
    ) -> None:
        _ = request_count
        agent = request.name or self.store.world.agent_name
        if request.tool_name == PTC_TOOL_NAME:
            code = extract_sandbox_code_arg(request.tool_args)
            self.reducer.start_sandbox_cell(request.tool_call_id, code=code, agent_name=agent)
            return

        if request.source_label == "PTC":
            call_id = request.tool_call_id or f"ptc-{request.tool_name}"
            outer = outer_tool_call_id(call_id)
            parent_id = outer if outer != call_id else None
            self.reducer.start_sandbox_child_call(
                call_id,
                request.tool_name,
                request.tool_args,
                server_name=request.server_name,
                parent_tool_use_id=parent_id,
            )
            return

        self.reducer.start_tool_call(
            request.tool_name,
            request.tool_args,
            tool_use_id=request.tool_call_id,
            agent_name=agent,
            server_name=request.server_name,
            source_label=request.source_label,
        )

    def show_tool_result(
        self,
        result: CallToolResult,
        name: str | None = None,
        tool_name: str | None = None,
        app_integration_config: Any | None = None,
        timing_ms: float | None = None,
        tool_call_id: str | None = None,
        type_label: str | None = None,
        truncate_content: bool = True,
        source_label: str | None = None,
        server_name: str | None = None,
        show_hook_indicator: bool = False,
    ) -> None:
        _ = (
            name,
            app_integration_config,
            type_label,
            truncate_content,
            show_hook_indicator,
        )
        if not display_tools_enabled():
            return
        if tool_name == PTC_TOOL_NAME:
            proj = project_tool_result_for_live(result)
            meta = getattr(result, "meta", None)
            ptc_calls = meta.get(FAST_AGENT_PTC_CALLS) if isinstance(meta, dict) else None
            cell = self.reducer.finish_sandbox_cell(
                tool_call_id,
                result_text=proj.text,
                is_error=proj.is_error,
                duration_ms=timing_ms,
                ptc_calls=ptc_calls if isinstance(ptc_calls, list) else None,
                hide_output=proj.hide_output,
                sections=result.output_sections() if isinstance(result, SandboxResult) else None,
            )
            # Only keep text that survived the child's display projection. Raw MCP
            # responses can contain hidden output, binary media or private metadata.
            if cell is not None and isinstance(result, SandboxResult):
                result.remember(
                    (child.call_id, child.full_result, child.search) for child in cell.calls
                )
            return

        is_child = source_label == "PTC"
        if is_child and not tool_call_id:
            tool_call_id = f"ptc-{tool_name}"
        proj = project_tool_result_for_live(result, sandbox_child=is_child)
        row = self.reducer.finish_tool_call(
            tool_call_id,
            tool_name=tool_name,
            result_text=proj.text,
            is_error=proj.is_error,
            duration_ms=timing_ms,
            source_label=source_label,
            result_preview=proj.result_preview,
            hide_output=proj.hide_output,
            exit_code=proj.exit_code,
            process_id=proj.process_id,
            process_status=proj.process_status,
            subagent_meta=proj.subagent_meta,
        )
        if row is not None and not proj.is_error:
            effective_server = server_name if server_name is not None else row.server_name
            base_tool = normalize_tool_name(row.tool_name) or row.tool_name.lower()
            if effective_server in _LOCAL_EDIT_SERVERS and base_tool in _LOCAL_EDIT_TOOLS:
                new_str = row.args.get("new_string") or row.args.get("new_text")
                path_val = (
                    row.args.get("path")
                    or row.args.get("file_path")
                    or (row.file_edit.paths[0] if row.file_edit and row.file_edit.paths else None)
                )
                if isinstance(new_str, str) and new_str and isinstance(path_val, str) and path_val:
                    anchor = _locate_edit_anchor_line(
                        path_val,
                        new_str,
                        cwd=self.reducer._resolve_preview_cwd(),
                    )
                    if anchor is not None:
                        self.reducer.set_tool_anchor_line(row.item_id, anchor)
        if not proj.is_error and not proj.hide_output:
            _record_result_images(
                self.reducer,
                result,
                agent_name=name or self.store.world.agent_name,
            )

    def show_tool_search(
        self,
        arguments: dict[str, Any],
        result: Any,
        *,
        name: str | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        if not display_tools_enabled():
            return
        agent = name or self.store.world.agent_name
        parent_id: str | None = None
        if tool_call_id:
            outer = outer_tool_call_id(tool_call_id)
            if outer != tool_call_id:
                parent_id = outer
        active_cell = self.reducer._active_sandbox_cell(parent_id)
        search = None
        if isinstance(result, ToolSearchResult):
            search = _tool_search_summary(arguments, result)
            result_text = result.text
            self.reducer.record_typed_tool_search_hits(search, result_text)
        else:
            # Legacy strings and content blocks can also contain untyped or sync definitions.
            if getattr(result, "meta", None):
                result_text = project_tool_result_for_live(result, sandbox_child=True).text
            else:
                result_text = _extract_call_tool_result_text(result) or str(result or "")
            hits = re.findall(
                r"^\s*(?:async\s+)?def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(",
                result_text,
                re.MULTILINE,
            )
            if hits:
                self.reducer.record_tool_search_hits(hits)
        if active_cell is not None and active_cell.state == "executing":
            call = self.reducer.start_sandbox_child_call(
                tool_call_id,
                "search_tools",
                arguments,
                parent_tool_use_id=parent_id or active_cell.tool_use_id,
                search=search,
            )
            self.reducer.finish_sandbox_child_call(call.call_id, result_text=result_text)
        else:
            self.reducer.start_tool_call(
                "search_tools",
                arguments,
                tool_use_id=tool_call_id,
                agent_name=agent,
                search=search,
            )
            self.reducer.finish_tool_call(
                tool_call_id,
                tool_name="search_tools",
                result_text=result_text,
            )

    def show_parallel_tool_calls(self, calls: list[ToolCallDisplayRequest]) -> None:
        for req in calls:
            self.show_tool_call(
                req.tool_name,
                req.tool_args,
                name=req.name,
                tool_call_id=req.tool_call_id,
                source_label=req.source_label,
                server_name=req.server_name,
            )

    def show_parallel_tool_results(self, results: list[ToolResultDisplayRequest]) -> None:
        for req in results:
            self.show_tool_result(
                req.result,
                name=req.name,
                tool_name=req.tool_name,
                timing_ms=req.timing_ms,
                tool_call_id=req.tool_call_id,
                source_label=req.source_label,
                server_name=req.server_name,
            )

    async def show_tool_update(self, updated_server: str, agent_name: str | None = None) -> None:
        _ = agent_name
        self.reducer.add_notice("mcp_notice", f"{updated_server} tools updated")

    def show_user_message(
        self,
        message: str | Text,
        model: str | None = None,
        chat_turn: int = 0,
        total_turns: int | None = None,
        turn_range: tuple[int, int] | None = None,
        name: str | None = None,
        attachments: list[str] | None = None,
        image_previews: list[Any] | None = None,
        part_count: int | None = None,
        show_hook_indicator: bool = False,
        from_hc: bool = False,
    ) -> None:
        _ = (
            model,
            chat_turn,
            total_turns,
            turn_range,
            part_count,
            show_hook_indicator,
            from_hc,
        )
        if not display_chat_enabled():
            return
        target_agent = name or self.store.world.agent_name
        active = self.store.active_turn
        if active is not None:
            # Turn already owned by WorkbenchApp / StreamSession submission boundary;
            # decorate with attachments without creating a duplicate orphan TurnRecord.
            if attachments:
                self.reducer.attach_to_active_user_prompt(attachments)
        else:
            text = _extract_message_text(message)
            self.reducer.begin_turn(
                text,
                agent_name=target_agent,
                attachments=attachments,
            )
        if image_previews:
            for preview in image_previews:
                art = getattr(preview, "artifact", None)
                if art is None or not getattr(art, "data", None):
                    continue
                art_uri = getattr(art, "uri", None)
                art_label = getattr(art, "label", "") or ""
                if _has_matching_user_image(
                    self.reducer,
                    uri=art_uri,
                    data_len=len(art.data),
                    label=art_label,
                ):
                    continue
                metadata = getattr(preview, "metadata", ()) or ()
                self.reducer.add_image_block(
                    art.data,
                    getattr(art, "mime_type", "image/png") or "image/png",
                    label=art_label,
                    uri=art_uri,
                    metadata=metadata,
                    agent_name=target_agent,
                    role="user",
                )

    async def show_assistant_message(
        self,
        message_text: str | Text | PromptMessageExtended,
        bottom_items: list[str] | None = None,
        highlight_indexes: list[int] | None = None,
        max_item_length: int | None = None,
        name: str | None = None,
        model: str | None = None,
        additional_message: Text | None = None,
        pre_content: Text | Group | None = None,
        render_markdown: bool | None = None,
        show_hook_indicator: bool = False,
        show_reprint_banner: bool = False,
    ) -> None:
        _ = (
            highlight_indexes,
            max_item_length,
            render_markdown,
            show_hook_indicator,
            show_reprint_banner,
        )
        if not display_chat_enabled():
            return
        text = _extract_message_text(message_text)
        if isinstance(name, str) and (name == "subagent" or name.startswith("subagent:")):
            sub_label = name[len("subagent:") :].strip() if name.startswith("subagent:") else None
            child_session_id: str | None = None
            for entry in bottom_items or ():
                cleaned = str(entry).strip()
                if cleaned.lower().startswith("session "):
                    sid = cleaned[len("session ") :].strip()
                    if sid:
                        child_session_id = sid
                        break
            first_line = ""
            for raw_line in text.splitlines():
                stripped = raw_line.strip()
                if stripped:
                    first_line = stripped[:160]
                    break
            if self.reducer.attach_subagent_receipt(
                label=sub_label,
                child_session_id=child_session_id,
                result_line=first_line,
            ):
                return
        target_agent = name or self.store.world.agent_name
        if model:
            self.reducer.set_model(model, notify=False)
        if isinstance(pre_content, Text) and pre_content.plain.strip():
            self.reducer.add_rich_block(pre_content, agent_name=target_agent)
        web_chips: list[str] = []
        if display_tools_enabled():
            for item in bottom_items or ():
                clean_chip = str(item).strip()
                if (
                    clean_chip.lower().startswith(("web_search", "web_fetch"))
                    and clean_chip not in web_chips
                ):
                    web_chips.append(clean_chip)
            try:
                from fast_agent.types import PromptMessageExtended as _PME
                from fast_agent.ui.citation_display import web_tool_badges

                if isinstance(message_text, _PME):
                    self.reducer.record_web_tools(message_text, agent_name=target_agent)
                    for badge in web_tool_badges(message_text):
                        if badge not in web_chips:
                            web_chips.append(badge)
            except Exception:
                pass
        if text:
            item = self.reducer.finalize_prose(
                text,
                agent_name=target_agent,
                footer_chips=web_chips or None,
                # This producer supplied final prose directly, with no stream to reconcile.
                streamed_prose_ids=set() if self._on_assistant_response is not None else None,
            )
            if item is not None and self._on_assistant_response is not None:
                self._on_assistant_response(message_text)
        _record_message_images(
            self.reducer,
            message_text,
            agent_name=target_agent,
        )
        if isinstance(additional_message, Text) and additional_message.plain.strip():
            add_plain = additional_message.plain.strip()
            if add_plain != "The assistant requested shell access":
                if web_chips and text and add_plain.lower().startswith("web activity:"):
                    pass
                else:
                    self.reducer.add_rich_block(additional_message, agent_name=target_agent)
        self.show_mermaid_diagrams_from_message_text(message_text)

    def attach_assistant_footer_chips(
        self,
        chips: Sequence[str],
        *,
        agent_name: str | None = None,
    ) -> None:
        if display_tools_enabled():
            self.reducer.attach_assistant_footer_chips(chips, agent_name=agent_name)

    def show_system_message(
        self,
        system_prompt: str,
        agent_name: str | None = None,
        server_count: int = 0,
    ) -> None:
        _ = agent_name
        if not display_status_enabled():
            return
        summary = f"system prompt loaded ({len(system_prompt)} chars"
        if server_count > 0:
            summary += f", {server_count} MCP server{'s' if server_count != 1 else ''}"
        summary += ")"
        self.reducer.add_notice("info", summary)

    def show_status_message(self, content: Text) -> None:
        if not display_status_enabled():
            return
        if isinstance(content, Text):
            sanitized = sanitize_rich_text_ansi16(content)
            plain = sanitized.plain.strip()
            if not plain:
                return
            if plain == "The assistant requested shell access":
                return
            if plain.startswith("Agents have shell (") and " | " in plain:
                plain = plain.replace(" | ", " · ")
                content = Text(sanitized.plain.replace(" | ", " · "), style=sanitized.style)
            plain_lower = plain.lower()
            is_auto_compact = "auto-compact" in plain_lower
            has_links = any(
                bool(s.style and getattr(s.style, "link", None)) for s in sanitized.spans
            )
            if "\n" in plain or has_links:
                self.reducer.add_rich_block(content, agent_name=self.store.world.agent_name)
                if is_auto_compact:
                    if "compacting history" in plain_lower:
                        self.reducer.set_phase("compacting", "")
                    elif self.store.world.phase == "compacting":
                        self.reducer.set_phase(
                            "sending" if self.store.active_turn is not None else "idle",
                            "",
                        )
                return
            if plain_lower.startswith("web activity:"):
                self.reducer.add_notice("web", plain)
                return
            if is_auto_compact:
                clean_compact = _tidy_auto_compact_notice(plain)
                self.reducer.add_notice("compaction", clean_compact)
                if "compacting history" in plain_lower:
                    self.reducer.set_phase("compacting", "")
                elif self.store.world.phase == "compacting":
                    self.reducer.set_phase(
                        "sending" if self.store.active_turn is not None else "idle",
                        "",
                    )
                return
            self.reducer.add_notice("info", plain)
            return
        text = _extract_message_text(content).strip()
        if text:
            text_lower = text.lower()
            if text_lower.startswith("web activity:"):
                self.reducer.add_notice("web", text)
                return
            if "auto-compact" in text_lower:
                self.reducer.add_notice("compaction", _tidy_auto_compact_notice(text))
                if "compacting history" in text_lower:
                    self.reducer.set_phase("compacting", "")
                elif self.store.world.phase == "compacting":
                    self.reducer.set_phase(
                        "sending" if self.store.active_turn is not None else "idle",
                        "",
                    )
                return
            self.reducer.add_notice("info", text)

    def show_compaction_result(
        self,
        result: Any,
        *,
        agent_name: str | None = None,
    ) -> None:
        _ = agent_name
        if not display_status_enabled():
            return
        is_native = bool(getattr(result, "is_native", False))
        tokens_before = int(getattr(result, "tokens_before", None) or 0)
        tokens_after_raw = getattr(result, "tokens_after_estimate", None)
        tokens_after = None if is_native or tokens_after_raw is None else int(tokens_after_raw)
        window_raw = getattr(result, "context_window", None)
        window = int(window_raw) if window_raw is not None else None
        archive_raw = getattr(result, "archive_file", None) or getattr(result, "archive_path", None)
        strategy_raw = getattr(result, "strategy", "")
        strategy = (
            str(strategy_raw.value) if hasattr(strategy_raw, "value") else str(strategy_raw or "")
        )
        checkpoint_raw = getattr(result, "checkpoint_bytes", None)
        summary_raw = str(getattr(result, "summary_text", "") or "").strip()
        delta = CompactionDelta(
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            window=window,
            messages_before=int(getattr(result, "messages_before", 0) or 0),
            messages_after=int(getattr(result, "messages_after", 0) or 0),
            archive_file=str(archive_raw) if archive_raw else None,
            strategy=strategy,
            native=is_native,
            checkpoint_bytes=int(checkpoint_raw) if checkpoint_raw is not None else None,
            summary_text=summary_raw,
        )
        self.reducer.add_compaction_notice(delta)

    def show_mcp_ui_links(self, links: Sequence[Any]) -> None:
        g = resolve_glyph_set()
        for link in links:
            uri = getattr(link, "uri", None) or (
                link.get("uri") if isinstance(link, dict) else str(link)
            )
            title = getattr(link, "title", None) or (
                link.get("title") if isinstance(link, dict) else None
            )
            if uri:
                uri_str = str(uri)
                label_str = str(title or uri_str)
                row = Text()
                row.append(f"{g.ui_resource} ", style=resolve_style("role.peer"))
                row.append("UI resource: ", style=resolve_style("muted"))
                row.append(label_str, style=make_link_style(uri_str))
                if title and uri_str != label_str:
                    row.append(f" ({uri_str})", style=resolve_style("muted"))
                self.reducer.add_rich_block(row, agent_name=self.store.world.agent_name)

    def show_url_elicitation(
        self,
        message: str,
        url: str,
        server_name: str,
        agent_name: str | None = None,
        elicitation_id: str | None = None,
    ) -> None:
        _ = (agent_name, elicitation_id)
        if self.store.active_elicitation is None:
            msg_part = (message or "").strip() or "open link"
            url_part = (url or "").strip()
            notice = (
                f"{server_name}: {msg_part} · {url_part}"
                if url_part
                else f"{server_name}: {msg_part}"
            )
            self.reducer.add_notice("info", notice)

    # Suppress legacy direct-to-stdout Rich printers while --live owns the screen
    def display_message(self, *args: Any, **kwargs: Any) -> None:
        return None

    def show_stream_reprint_banner(self, *, label: str | None = None) -> None:
        _ = label
        return None

    def show_shell_exit_code(self, *args: Any, **kwargs: Any) -> None:
        return None

    def show_managed_process_status(self, *args: Any, **kwargs: Any) -> None:
        return None

    def show_managed_process_poll(self, *args: Any, **kwargs: Any) -> None:
        return None

    def show_mermaid_diagrams_from_message_text(
        self,
        message_text: PromptMessageExtended | str | Text | None,
        *_args: Any,
        **_kwargs: Any,
    ) -> None:
        if not display_chat_enabled() or message_text is None:
            return
        plain_text = _extract_message_text(message_text)
        if not plain_text or "```mermaid" not in plain_text:
            return
        diagrams = extract_mermaid_diagrams(plain_text)
        if not diagrams:
            return
        g = resolve_glyph_set()
        muted_s = resolve_style("muted")
        line = Text()
        line.append(f"{g.done_dot} ", style=muted_s)
        for idx, diagram in enumerate(diagrams, 1):
            if idx > 1:
                line.append(" · ", style=muted_s)
            url = create_mermaid_live_link(diagram.content)
            if diagram.title:
                label = f"{idx} - {diagram.title}"
            else:
                dtype = detect_diagram_type(diagram.content)
                label = f"{idx} - {dtype}" if dtype != "Diagram" else f"Diagram {idx}"
            line.append(label, style=make_link_style(url))
            line.append(f" {g.ext_link}", style=muted_s)
        self.reducer.add_rich_block(line, agent_name=self.store.world.agent_name)

    def show_plugin_post_user_turn_images(
        self,
        images: Sequence[PluginCommandActionImage],
        *,
        settings: TerminalImageSettings | None = None,
        base_dir: Path | None = None,
    ) -> None:
        """Render terminal images returned by post-user-turn plugins (e.g. ``mermaid-render``)."""
        if not images:
            return
        if settings is not None and (not settings.enabled or settings.backend == "none"):
            return
        from fast_agent.ui.terminal_images.renderer import _artifact_from_plugin_image

        resolved_base = base_dir or Path.cwd()
        for img in images:
            art = _artifact_from_plugin_image(img, base_dir=resolved_base)
            if art is None:
                continue
            self.reducer.add_image_block(
                art.data,
                art.mime_type,
                label=art.label,
                uri=art.uri,
                caption=img.label or art.label,
                width=art.width,
                height=art.height,
                agent_name=self.store.world.agent_name,
            )

    def show_plugin_post_user_turn(self, line: str) -> None:
        """Render trusted Rich-markup or text output returned by a post-user-turn plugin."""
        if not line or not line.strip():
            return
        styled = render_trusted_markup_ansi16(line)
        if not styled.plain.strip():
            return
        # Prefer the dedicated post-turn item (chrome under the receipt, not assistant prose).
        add_post_turn = getattr(self.reducer, "add_plugin_post_turn", None)
        if callable(add_post_turn):
            add_post_turn(line)
            return
        self.reducer.add_rich_block(styled, agent_name=self.store.world.agent_name)

    async def show_prompt_loaded(
        self,
        prompt_name: str,
        description: str | None = None,
        message_count: int = 0,
        agent_name: str | None = None,
        server_list: list[str] | None = None,
        highlight_server: str | None = None,
        arguments: dict[str, str] | None = None,
    ) -> None:
        _ = (description, agent_name, server_list, highlight_server, arguments)
        if not display_tools_enabled():
            return
        self.reducer.add_notice(
            "info",
            f"loaded prompt '{prompt_name}' ({message_count} message{'s' if message_count != 1 else ''})",
        )

    def show_app_integration_summary(self, *args: Any, **kwargs: Any) -> None:
        return None

    def show_history_tool_result(self, *args: Any, **kwargs: Any) -> None:
        return None

    def show_parallel_results(self, parallel_agent: Any) -> None:
        if not display_chat_enabled() or parallel_agent is None:
            return
        for child in self._parallel_fan_out_agents(parallel_agent):
            hist = getattr(child, "message_history", None)
            if hist:
                cname = str(getattr(child, "name", "parallel"))
                last_msg = hist[-1]
                text = _extract_message_text(last_msg)
                if text:
                    self.reducer.finalize_prose(
                        f"**@{cname}**\n\n{text}", agent_name=cname, streamed_prose_ids=set()
                    )
                _record_message_images(self.reducer, last_msg, agent_name=cname)


def _format_process_wait_detail(pid: str, cmd: str) -> str:
    """Format a concise status-bar wait label from a process's origin shell command."""
    clean_cmd = cmd.strip()
    if clean_cmd:
        parsed = parse_hc_shell_commands(clean_cmd)
        if parsed:
            targets: list[str] = []
            for pc in parsed:
                for tgt in pc.targets:
                    if tgt != "children" and tgt not in targets:
                        targets.append(tgt)
            if not targets:
                tgt_label = "workers"
            elif len(targets) <= 2:
                tgt_label = ", ".join(targets)
            else:
                tgt_label = f"{', '.join(targets[:2])}, +{len(targets) - 2}"
            return f"wait hc {tgt_label}"
    return f"wait {pid}"


_COMPACTING_ACTION_DETAILS: dict[ProgressAction, str] = {
    ProgressAction.COMPACTING: "",
    ProgressAction.COMPACTING_IN_REQUEST: "in-request",
    ProgressAction.COMPACTING_CHECKPOINT: "checkpoint",
}


class LiveProgressBusListener(EventListener):
    """Bridge ``AsyncEventBus`` compaction progress events into ``ActivityReducer``."""

    def __init__(
        self,
        *,
        store: SessionActivityStore,
        reducer: ActivityReducer,
    ) -> None:
        self.store = store
        self.reducer = reducer
        self._compacting_prev_phase: LivePhase | None = None
        self._compacting_prev_detail: str = ""

    async def handle_event(self, event: Event) -> None:
        progress_event = convert_log_event(event)
        if progress_event is None:
            return

        raw_payload = event.data.get("data") if isinstance(event.data, dict) else None
        pid = (progress_event.process_id or "").strip()
        if pid:
            world = self.store.world
            if (
                world.available_agents
                and progress_event.agent_name
                and progress_event.agent_name != world.agent_name
            ):
                return  # Managed process IDs are local to the active agent's runtime.
            status = progress_event.process_status
            if status is None:
                # Older events report the process outcome only as a human-readable label.
                details = (progress_event.details or "").strip().lower()
                if details == "running" or details.startswith("running ("):
                    status = "running"
                elif details.startswith(f"{pid.lower()}: "):
                    status = details.split(": ", 1)[1]
                elif details.startswith("auto-awaiting "):
                    status = "foreground"
                else:
                    status = "exited" if progress_event.tool_terminal else "unknown"

            known_cmd = self.reducer.get_process_command(pid) or ""
            command = (progress_event.process_command or "").strip()
            if command and (not known_cmd or not command.endswith("…")):
                self.reducer.register_process_command(pid, command)
                known_cmd = command
            if status in {
                "exited",
                "completed",
                "failed",
                "terminated",
                "cancelled",
                "timed_out",
                "already_exited",
                "not_found",
                "unavailable",
            }:
                self.reducer.update_shell_process_task(pid, state="exited")
            elif status in {"running", "stopping", "foreground"}:
                if status != "foreground":
                    self.reducer.update_shell_process_task(
                        pid,
                        state="running",
                        command=known_cmd or None,
                        elapsed_s=progress_event.process_elapsed_seconds,
                        output_bytes=progress_event.process_total_output_bytes,
                    )
                task = world.background_tasks.get(pid)
                progress_text = task.progress_text if task and task.kind == "shell_process" else ""
                phase_detail_low = world.phase_detail.lower()
                base_label = _format_process_wait_detail(pid, known_cmd)
                base_label_low = base_label.lower()
                pid_low = pid.lower()
                has_process_id = re.search(
                    rf"(?<![\w-]){re.escape(pid_low)}(?![\w-])", phase_detail_low
                )
                matches_active_wait = (
                    (
                        "process" in phase_detail_low
                        and (has_process_id or phase_detail_low == "process")
                    )
                    or phase_detail_low == base_label_low
                    or phase_detail_low.startswith(f"{base_label_low} · ")
                    or phase_detail_low == f"wait {pid_low}"
                    or phase_detail_low.startswith(f"wait {pid_low} · ")
                )
                if world.phase == "running" and matches_active_wait:
                    detail = base_label + (f" · {progress_text}" if progress_text else "")
                    self.reducer.set_phase("running", detail)

        action = progress_event.action
        if action == ProgressAction.TOOL_PROGRESS and not pid:
            call_id = (progress_event.correlation_id or "").strip()
            if call_id:
                raw_details = raw_payload.get("details") if isinstance(raw_payload, dict) else None
                raw_message = raw_details if isinstance(raw_details, str) else None
                self.reducer.update_tool_progress(
                    call_id,
                    progress=progress_event.progress,
                    total=progress_event.total,
                    message=raw_message,
                    terminal=progress_event.tool_terminal,
                )
            return

        if action in _COMPACTING_ACTION_DETAILS:
            detail = _COMPACTING_ACTION_DETAILS[action]
            if self.store.world.phase != "compacting":
                self._compacting_prev_phase = self.store.world.phase
                self._compacting_prev_detail = self.store.world.phase_detail
            self.reducer.set_phase("compacting", detail)
            return

        if self.store.world.phase != "compacting":
            return

        if action in (
            ProgressAction.FINISHED,
            ProgressAction.READY,
            ProgressAction.FATAL_ERROR,
        ):
            prev_phase = self._compacting_prev_phase
            self._compacting_prev_phase = None
            self._compacting_prev_detail = ""
            if self.store.active_turn is None:
                target_phase: LivePhase = "idle"
            elif prev_phase is not None and prev_phase != "compacting":
                target_phase = prev_phase
            else:
                target_phase = "sending"
            self.reducer.set_phase(target_phase, "")
        elif action == ProgressAction.THINKING:
            self._compacting_prev_phase = None
            self._compacting_prev_detail = ""
            self.reducer.set_phase("thinking", "")
        elif action == ProgressAction.STREAMING:
            self._compacting_prev_phase = None
            self._compacting_prev_detail = ""
            self.reducer.set_phase("responding", "")
        elif action == ProgressAction.CALLING_TOOL:
            self._compacting_prev_phase = None
            self._compacting_prev_detail = ""
            self.reducer.set_phase("running", "")
