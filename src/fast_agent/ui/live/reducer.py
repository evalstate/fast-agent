"""Causal event reducer mapping LLM/tool/PTC/Herdr events into ``SessionActivityStore``."""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import json
import mimetypes
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable
from urllib.parse import unquote, urlparse

from fast_agent.constants import EVENTS_TOOL_NAME
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.queued_input import QueuedSteer
from fast_agent.history.tool_activities import provider_tool_uses
from fast_agent.integrations.herdr_lifecycle import report_queued_input
from fast_agent.io.path_uri import file_uri_to_path
from fast_agent.mcp.background_wake import (
    is_mcp_wake_message,
)
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.ptc.definitions import visible_signatures
from fast_agent.ptc.search import SEARCH_FUNCTION_NAME
from fast_agent.tools.apply_patch_tool import (
    APPLY_PATCH_INPUT_FIELD as FREEFORM_TOOL_INPUT_FIELD,
)
from fast_agent.tools.invocation_context import outer_tool_call_id
from fast_agent.ui.citation_display import split_citation_blocks
from fast_agent.ui.live.hc_parser import parse_hc_shell_commands
from fast_agent.ui.live.model import (
    AssistantProseItem,
    BackgroundTaskSnapshot,
    CodeFenceBlock,
    CompactionDelta,
    ElicitationSheetRequest,
    ImageBlockItem,
    LifecycleNoticeItem,
    LivePhase,
    MCPServerHealth,
    PeerReportItem,
    PluginPostTurnItem,
    QueuedInputMessage,
    ReasoningItem,
    RequestInferenceMetrics,
    SandboxCellItem,
    SandboxCellState,
    SandboxChildBatch,
    SandboxChildCall,
    SessionActivityStore,
    SubagentGroupItem,
    SubagentRow,
    ToolResultSummary,
    ToolRowItem,
    ToolSearchSummary,
    ToolVerb,
    TranscriptItem,
    TurnKind,
    TurnReceiptItem,
    TurnRecord,
    UserPromptItem,
)
from fast_agent.ui.live.queue_state import is_editable_queued_input, pop_queued_delivery
from fast_agent.ui.live.styles import (
    sanitize_rich_text_ansi16,
)
from fast_agent.utils.links import normalize_link_target, parse_link_uri
from fast_agent.utils.text import sanitize_display_text, strip_ansi

if TYPE_CHECKING:
    from rich.text import Text

    from fast_agent.event_progress import ProgressEvent
    from fast_agent.llm.turn_summary import TurnCosts
    from fast_agent.llm.usage_tracking import TurnUsage, UsageAccumulator
    from fast_agent.mcp.stdio_startup import StdioStartupProgress
    from fast_agent.ptc.transcript import ChildSnapshot
    from fast_agent.session.subagent_runs import HcChildLedgerSnapshot
    from fast_agent.ui.terminal_images import ImageArtifact


_MODEL_DISPLAY_SUFFIX_RE = re.compile(r"(?:\s+(?:[↔↗]+|\(\d+(?:\.\d+)?%\+?\)))+\s*$")


def _normalize_display_model_name(model: str | None) -> str | None:
    """Strip display-only suffixes like `` (5.42%)`` and websocket indicators (``↔``, ``↗``)."""
    if not model:
        return None
    cleaned = _MODEL_DISPLAY_SUFFIX_RE.sub("", model.strip()).strip()
    return cleaned or None


@runtime_checkable
class _ProviderBoundary(Protocol):
    """External boundary for prompt providers exposing agents by name."""

    def agent_names(self) -> Sequence[str]: ...


@runtime_checkable
class _AgentGetterBoundary(Protocol):
    """External boundary for prompt providers exposing ``_agent(name)``."""

    def _agent(self, name: str) -> Any: ...


@runtime_checkable
class _AgentsMapBoundary(Protocol):
    """External boundary for prompt providers exposing an ``agents`` mapping."""

    agents: Mapping[str, Any]


@runtime_checkable
class _AgentBoundary(Protocol):
    """External boundary for agent instances queried during world sync/rehydration."""

    @property
    def llm(self) -> Any: ...


@runtime_checkable
class _MessageHistoryBoundary(Protocol):
    """External boundary for agents exposing ``message_history``."""

    message_history: Sequence[Any]


@runtime_checkable
class _CacheWarmerBoundary(Protocol):
    """External boundary for prompt-cache warmers exposing ``status()``."""

    def status(self) -> Any: ...


@runtime_checkable
class _TextBlockBoundary(Protocol):
    """External boundary for content/channel blocks with a ``text`` attribute."""

    text: str | None


def agent_usage_accumulator(agent: Any) -> UsageAccumulator | None:
    """Resolve the main usage ledger for agents that expose it directly or through their LLM."""
    usage = getattr(agent, "usage_accumulator", None)
    if usage is not None:
        return usage
    return getattr(getattr(agent, "llm", None), "usage_accumulator", None)


def _enum_or_str(value: object) -> str:
    if isinstance(value, Enum):
        return str(value.value)
    raw = getattr(value, "value", None)
    if raw is not None and not callable(raw):
        return str(raw)
    return str(value)


def _resolve_provider_agent_names(prompt_provider: object) -> list[str]:
    if isinstance(prompt_provider, _ProviderBoundary):
        return [str(name) for name in prompt_provider.agent_names()]
    raw_names = getattr(prompt_provider, "agent_names", None)
    if isinstance(raw_names, Sequence) and not isinstance(raw_names, (str, bytes)):
        return [str(name) for name in raw_names]
    if isinstance(prompt_provider, _AgentsMapBoundary) and isinstance(
        prompt_provider.agents, Mapping
    ):
        return [str(name) for name in prompt_provider.agents.keys()]
    return []


def _resolve_provider_agent(prompt_provider: object, agent_name: str) -> Any:
    if isinstance(prompt_provider, _AgentGetterBoundary):
        try:
            return prompt_provider._agent(agent_name)
        except (KeyError, LookupError, ValueError):
            return None
    if isinstance(prompt_provider, _AgentsMapBoundary) and isinstance(
        prompt_provider.agents, Mapping
    ):
        return prompt_provider.agents.get(agent_name)
    return None


def _extract_text_blocks(blocks: object) -> list[str]:
    if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes)):
        return []
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, _TextBlockBoundary) and isinstance(block.text, str) and block.text:
            parts.append(block.text)
    return parts


_HC_ENVELOPE_RE = re.compile(
    r"""<hc(?:\s+from=["'](?P<sender>[^"']+)["'][^>]*|\s[^>]*)?>(?P<body>.*?)</hc>""",
    re.DOTALL,
)
_BOX_BORDER_ONLY_RE = re.compile(r"^[\s─━═╭╮╯╰┌┐┘└├┤┬┴┼│┃║|+=-]+$")
_BOX_TITLE_BORDER_RE = re.compile(
    r"^(?:[╭┌├╔╞╠][\s─━═]*|[─━═]{2,}\s*)(?P<title>.+?)(?:[\s─━═]*[╮┐┤╗╡╣]|\s*[─━═]{2,})$"
)
_BOX_SIDE_RAIL_RE = re.compile(r"^[\s│┃║|]+|[\s│┃║|]+$")
_BOX_RULE_RUN_RE = re.compile(r"[─━═]{4,}")


def _parse_hc_envelopes(raw_text: str) -> list[tuple[str | None, str]] | None:
    """Parse one or more ``<hc>`` / ``<hc from="...">`` blocks separated only by whitespace."""
    if not raw_text or not raw_text.strip():
        return None
    envelopes: list[tuple[str | None, str]] = []
    pos = 0
    for match in _HC_ENVELOPE_RE.finditer(raw_text):
        if raw_text[pos : match.start()].strip():
            return None
        envelopes.append((match.group("sender"), match.group("body")))
        pos = match.end()
    if not envelopes or raw_text[pos:].strip():
        return None
    return envelopes


def _compact_hc_notice_body(raw_body: str) -> str:
    """Compact a bare ``<hc>`` notice body, stripping TUI/Rich box borders cleanly."""
    clean_raw = sanitize_display_text(raw_body, preserve_newlines=True)
    parts: list[str] = []
    for raw_line in clean_raw.splitlines():
        line = raw_line.strip()
        if not line or _BOX_BORDER_ONLY_RE.match(line):
            continue
        title_match = _BOX_TITLE_BORDER_RE.match(line)
        if title_match is not None:
            title = title_match.group("title").strip(" ─━═╭╮╯╰┌┐┘└├┤┬┴┼│┃║")
            title = re.sub(r"\s+", " ", title).strip()
            if title:
                parts.append(title if title.endswith((":", ".", "!", "?")) else f"{title}:")
            continue
        line = _BOX_SIDE_RAIL_RE.sub("", line).strip()
        if not line or _BOX_BORDER_ONLY_RE.match(line):
            continue
        line = _BOX_RULE_RUN_RE.sub(" ", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            parts.append(line)
    return sanitize_display_text(" ".join(parts), preserve_newlines=False)


_PROCESS_ID_RE = re.compile(r"process_id['\"\s:=]+((?:process|proc)[-_][A-Za-z0-9_-]+)")
_SHELL_EXIT_FOOTER_RE = re.compile(r"^process exit code was (-?\d+)\s*$")
_SHELL_PID_LINE_RE = re.compile(r"^process_id[:=]\s*(?:process|proc)[-_][A-Za-z0-9_-]+\s*$")
_SHELL_BG_PID_LINE_RE = re.compile(r"(?i)^process_id[:=]\s*\S+\s*$")
_SHELL_STATUS_RUNNING_RE = re.compile(r"(?im)^status:\s*running\s*$")
_SHELL_COMMAND_TOOLS: frozenset[str] = frozenset(
    {
        "shell",
        "bash",
        "execute",
        "exec",
        "sh",
        "zsh",
        "pwsh",
        "powershell",
        "cmd",
        "run_command",
        "run_shell",
    }
)
_PROCESS_LIFECYCLE_TOOLS: frozenset[str] = frozenset(
    {"process", "poll_process", "terminate_process"}
)


def _clean_completed_shell_output(text: str) -> tuple[str, int | None]:
    """Strip ``ShellRuntime`` exit-code/process-id trailer from completed shell output."""
    if not text:
        return "", None
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return "", None
    trailing_pid: str | None = None
    if len(lines) >= 2 and _SHELL_PID_LINE_RE.match(lines[-1]):
        trailing_pid = lines.pop()
    m = _SHELL_EXIT_FOOTER_RE.match(lines[-1]) if lines else None
    if m is None:
        if trailing_pid is not None:
            lines.append(trailing_pid)
        return text, None
    exit_code = int(m.group(1))
    lines.pop()
    if lines and _SHELL_PID_LINE_RE.match(lines[-1]):
        lines.pop()
    while lines and not lines[-1].strip():
        lines.pop()
    cleaned = "\n".join(lines)
    if cleaned.strip() == "(no output)":
        cleaned = ""
    return cleaned, exit_code


def _strip_bg_shell_boilerplate(text: str) -> str:
    """Strip pure process_id/status boilerplate lines from background shell output."""
    if not text:
        return ""
    kept: list[str] = []
    for line in text.splitlines():
        if _SHELL_BG_PID_LINE_RE.match(line) or _SHELL_STATUS_RUNNING_RE.match(line):
            continue
        kept.append(line)
    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept)


@dataclass(frozen=True, slots=True)
class ProjectedToolResult:
    """Normalized tool result payload shared by live display and history replay."""

    text: str
    is_error: bool
    hide_output: bool = False
    exit_code: int | None = None
    process_id: str | None = None
    process_status: str | None = None
    result_preview: ToolResultSummary | None = None
    subagent_meta: Mapping[str, Any] | None = None


def _sandbox_child_result_text(result: Any, structured: Any) -> str:
    # Only result content belongs in an inspectable payload, never the result object's repr.
    text = ""
    if isinstance(result, str) or isinstance(getattr(result, "content", None), list):
        text = ActivityReducer._extract_result_text(result)
    if text.strip() or structured is None:
        return text
    try:
        return json.dumps(structured, ensure_ascii=False, indent=2, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return ""


def project_tool_result_for_live(
    result: Any, *, sandbox_child: bool = False
) -> ProjectedToolResult:
    """Project a ``CallToolResult`` for live display or history replay."""
    from fast_agent.constants import FAST_AGENT_SUBAGENT_RESULT_METADATA
    from fast_agent.mcp.tool_result_metadata import tool_result_display_metadata

    display_meta = tool_result_display_metadata(result) or {}
    hide_output = bool(display_meta.get("hide_output") or display_meta.get("suppress_display"))
    raw_exit = display_meta.get("exit_code")
    exit_code = raw_exit if isinstance(raw_exit, int) and not isinstance(raw_exit, bool) else None

    if hasattr(result, "structured_content"):
        structured = getattr(result, "structured_content", None)
    else:
        structured = getattr(result, "structuredContent", None)
    meta = getattr(result, "meta", None) or getattr(result, "_meta", None)

    process_id: str | None = None
    process_status: str | None = None
    if isinstance(structured, Mapping):
        raw_pid = structured.get("process_id")
        if isinstance(raw_pid, str) and raw_pid.strip():
            process_id = raw_pid.strip()
        raw_status = structured.get("status")
        if isinstance(raw_status, str) and raw_status.strip():
            process_status = raw_status.strip().lower()
    if isinstance(meta, Mapping):
        proc_meta = meta.get("fast-agent.process")
        if isinstance(proc_meta, Mapping):
            if process_id is None:
                raw_pid = proc_meta.get("process_id")
                if isinstance(raw_pid, str) and raw_pid.strip():
                    process_id = raw_pid.strip()
            if process_status is None:
                raw_status = proc_meta.get("status")
                if isinstance(raw_status, str) and raw_status.strip():
                    process_status = raw_status.strip().lower()
        if process_id is None:
            raw_pid = meta.get("process_id")
            if isinstance(raw_pid, str) and raw_pid.strip():
                process_id = raw_pid.strip()

    subagent_meta: Mapping[str, Any] | None = None
    if isinstance(meta, Mapping):
        raw_sub = meta.get(FAST_AGENT_SUBAGENT_RESULT_METADATA)
        if isinstance(raw_sub, Mapping):
            subagent_meta = raw_sub

    raw_is_err = getattr(result, "is_error", None)
    is_error = bool(raw_is_err if raw_is_err is not None else getattr(result, "isError", False))
    if exit_code is not None and exit_code != 0:
        is_error = True

    if hide_output or sandbox_child:
        return ProjectedToolResult(
            text="" if hide_output else _sandbox_child_result_text(result, structured),
            is_error=is_error,
            hide_output=hide_output,
            exit_code=exit_code,
            process_id=process_id,
            process_status=process_status,
            result_preview=None,
            subagent_meta=subagent_meta,
        )

    text = ActivityReducer._extract_result_text(result)
    result_preview: ToolResultSummary | None = None
    try:
        from fast_agent.ui.tool_result_preview import preview_tool_result

        preview = preview_tool_result(result)
        if preview is not None:
            result_preview = ToolResultSummary(
                status=preview.status,
                labels=preview.labels,
                remaining=preview.remaining,
                is_collection=preview.is_collection,
            )
    except Exception:
        result_preview = None

    return ProjectedToolResult(
        text=text,
        is_error=is_error,
        hide_output=False,
        exit_code=exit_code,
        process_id=process_id,
        process_status=process_status,
        result_preview=result_preview,
        subagent_meta=subagent_meta,
    )


_PROCESS_SUMMARY_LINE_RE = re.compile(r"(?m)^\s*-\s*(process-\d+):\s*`([^`]+)`")
_CODE_FENCE_RE = re.compile(
    r"(?:^|\n)[ ]{0,3}(`{3,}|~{3,})([a-zA-Z0-9_+.-]*)[^\n]*\n(.*?)\n[ ]{0,3}\1(?=\s*(?:\n|$))",
    re.DOTALL,
)
_MONTY_HEADER_RE = re.compile(
    r"^Script\s+(completed|failed)\s+in\s+(\d+(?:\.\d+)?)s\s+\((\d+)\s+calls?(?:,\s*(\d+)\s+failed)?\)",
)
_MONTY_RESULT_TRAILER_RE = re.compile(
    r"\n(?:Note: (?:a function call was not awaited|\d+ commands? returned while still running)"
    r"|Attached \d+ media item\(s\) referenced by the result\.)"
)
_TRACEBACK_LINE_RE = re.compile(r'File\s+"<[^"]+>",\s+line\s+(\d{1,10})\b')
_GENERIC_LINE_RE = re.compile(r"\bline\s+(\d{1,10})\b")
_SKYBRIDGE_URI_RE = re.compile(r"""ui://[^\s\)\]"'>]+""")
_CODE_KEY_RE = re.compile(r'"code"\s*:\s*"')
_MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

_ESCAPES: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
}


def _extract_streaming_code(raw_buf: str) -> str:
    """Incrementally decode the ``"code"`` string from partial JSON or pass raw code through."""
    stripped = raw_buf.lstrip()
    if not stripped:
        return ""
    if not stripped.startswith("{"):
        return raw_buf

    match = _CODE_KEY_RE.search(stripped)
    if match is None:
        return ""

    out: list[str] = []
    i = match.end()
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = stripped[i + 1]
            if nxt == "u":
                if i + 6 > n:
                    break
                hex_part = stripped[i + 2 : i + 6]
                try:
                    out.append(chr(int(hex_part, 16)))
                except ValueError:
                    out.append(stripped[i : i + 6])
                i += 6
                continue
            out.append(_ESCAPES.get(nxt, nxt))
            i += 2
            continue
        if ch == '"':
            break
        out.append(ch)
        i += 1
    return "".join(out)


_JSON_STR_SPECIAL_RE = re.compile(r'[\\"]')
_NEEDS_SANITIZE_RE = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")
_INCOMPLETE_ANSI_RE = re.compile(r"\x1b(?:\][^\x07\x1b]*\x1b?|\[[0-?]*[ -/]*)?$")


def _sanitize_no_ansi(text: str, col: int) -> tuple[str, int]:
    """Sanitize text with no CR/ANSI escapes while preserving ``expandtabs(4)`` column state."""
    if not text:
        return "", col
    if _NEEDS_SANITIZE_RE.search(text) is None:
        nl = text.rfind("\n")
        new_col = len(text) - nl - 1 if nl != -1 else col + len(text)
        return text, new_col

    out: list[str] = []
    for ch in text:
        if ch == "\n":
            out.append("\n")
            col = 0
        elif ch == "\t":
            spaces = 4 - (col % 4)
            out.append(" " * spaces)
            col += spaces
        else:
            code = ord(ch)
            col += 1
            if code >= 0x20 and code != 0x7F and not (0x80 <= code <= 0x9F):
                out.append(ch)
    return "".join(out), col


@dataclass(slots=True)
class _SandboxCodeStreamDecoder:
    """O(delta) incremental JSON ``"code"`` extractor + display sanitizer."""

    mode: Literal["leading_ws", "seeking_key", "in_string", "done", "raw"] = "leading_ws"
    header_buf: str = ""
    pending_escape: str = ""
    pending_cr: bool = False
    col: int = 0
    ansi_tail: str = ""
    committed: str = ""

    def _consume_decoded(self, decoded_delta: str) -> None:
        if not decoded_delta:
            return
        if self.pending_cr:
            if decoded_delta.startswith("\n"):
                decoded_delta = decoded_delta[1:]
            self.pending_cr = False
            if not decoded_delta:
                return
        if decoded_delta.endswith("\r"):
            self.pending_cr = True
        if "\r" in decoded_delta:
            decoded_delta = decoded_delta.replace("\r\n", "\n").replace("\r", "\n")

        if not self.ansi_tail and "\x1b" not in decoded_delta:
            clean, self.col = _sanitize_no_ansi(decoded_delta, self.col)
            if clean:
                self.committed += clean
            return

        buf = self.ansi_tail + decoded_delta
        match = _INCOMPLETE_ANSI_RE.search(buf)
        if match is None:
            self.ansi_tail = ""
            stripped = strip_ansi(buf)
            clean, self.col = _sanitize_no_ansi(stripped, self.col)
            if clean:
                self.committed += clean
        else:
            prefix = strip_ansi(buf[: match.start()])
            self.ansi_tail = buf[match.start() :]
            if prefix:
                clean, self.col = _sanitize_no_ansi(prefix, self.col)
                if clean:
                    self.committed += clean

    def _decode_json_string_chunk(self, delta: str) -> None:
        chunk = self.pending_escape + delta if self.pending_escape else delta
        self.pending_escape = ""
        n = len(chunk)
        i = 0
        parts: list[str] = []
        while i < n:
            match = _JSON_STR_SPECIAL_RE.search(chunk, i)
            if match is None:
                parts.append(chunk[i:])
                break
            pos = match.start()
            if pos > i:
                parts.append(chunk[i:pos])
            ch = chunk[pos]
            if ch == '"':
                self.mode = "done"
                break
            if pos + 1 >= n:
                self.pending_escape = "\\"
                break
            nxt = chunk[pos + 1]
            if nxt == "u":
                if pos + 6 > n:
                    self.pending_escape = chunk[pos:]
                    break
                hex_part = chunk[pos + 2 : pos + 6]
                try:
                    parts.append(chr(int(hex_part, 16)))
                except ValueError:
                    parts.append(chunk[pos : pos + 6])
                i = pos + 6
                continue
            parts.append(_ESCAPES.get(nxt, nxt))
            i = pos + 2
        if parts:
            self._consume_decoded("".join(parts))

    def feed(self, delta: str) -> str:
        if delta:
            if self.mode == "in_string":
                self._decode_json_string_chunk(delta)
            elif self.mode == "raw":
                self._consume_decoded(delta)
            elif self.mode == "done":
                pass
            elif self.mode == "leading_ws":
                self.header_buf += delta
                stripped = self.header_buf.lstrip()
                if stripped:
                    if not stripped.startswith("{"):
                        raw = self.header_buf
                        self.header_buf = ""
                        self.mode = "raw"
                        self._consume_decoded(raw)
                    else:
                        self.header_buf = stripped
                        self.mode = "seeking_key"
                        match = _CODE_KEY_RE.search(self.header_buf)
                        if match is not None:
                            rem = self.header_buf[match.end() :]
                            self.header_buf = ""
                            self.mode = "in_string"
                            if rem:
                                self._decode_json_string_chunk(rem)
            elif self.mode == "seeking_key":
                self.header_buf += delta
                match = _CODE_KEY_RE.search(self.header_buf)
                if match is not None:
                    rem = self.header_buf[match.end() :]
                    self.header_buf = ""
                    self.mode = "in_string"
                    if rem:
                        self._decode_json_string_chunk(rem)

        if self.ansi_tail:
            preview, _ = _sanitize_no_ansi(strip_ansi(self.ansi_tail), self.col)
            return self.committed + preview
        return self.committed


def _normalize_user_attachment_label(raw: str) -> str:
    """Compact verbose file/image URI attachment labels into short chip names."""
    clean = sanitize_display_text(raw, preserve_newlines=False).strip()
    if not clean:
        return ""

    candidate = clean
    if candidate.startswith("image (") and candidate.endswith(")"):
        candidate = candidate[len("image (") : -1].strip()
    if not candidate.startswith("file://"):
        return clean

    try:
        path_text = unquote(urlparse(candidate).path)
    except ValueError:
        return clean

    fname = sanitize_display_text(Path(path_text).name, preserve_newlines=False).strip()
    if fname.startswith("fast-agent-clipboard-"):
        return "clipboard.png"
    return fname or clean


def _attachment_matches(existing: str, *, raw: str, normalized: str) -> bool:
    """Return whether ``existing`` already represents an incoming attachment label.

    Live mention resolution labels MCP resources as ``server:uri``, whereas
    ``extract_user_attachments`` emits the bare ``uri``.
    """
    if existing == normalized:
        return True
    if ":" not in raw:
        return False
    _, sep, existing_uri = existing.partition(":")
    return bool(sep) and existing_uri == raw


def _first_meaningful_line(text: str, *, max_len: int = 120) -> str:
    for line in text.splitlines():
        cleaned = line.strip()
        if cleaned:
            cleaned = cleaned.strip("#*-•>_` ").strip()
            if cleaned:
                return cleaned[:max_len]
    return ""


def _reasoning_summary(text: str, *, max_len: int = 100) -> str:
    parts = [
        cleaned
        for line in text.lstrip()[:400].splitlines()
        if (cleaned := line.replace("**", "").strip().strip("#*-•>_` ").strip())
    ]
    return " ".join(" ".join(parts).split())[:max_len]


def extract_sandbox_code_arg(tool_args: dict[str, Any] | None) -> str:
    """Extract Python source from ``exec_sandbox`` args (``code`` or freeform input field)."""
    if not tool_args:
        return ""
    for key in ("code", FREEFORM_TOOL_INPUT_FIELD, "input", "__freeform__"):
        val = tool_args.get(key)
        if isinstance(val, str) and val:
            return val
    return ""


def _compact_val(val: Any, *, max_len: int = 48) -> str:
    if val is None:
        return "None"
    if isinstance(val, str):
        clean = sanitize_display_text(val, preserve_newlines=True)
        first = clean.splitlines()[0].strip() if clean else ""
        return first[:max_len] + ("…" if len(first) > max_len else "")
    rendered = sanitize_display_text(repr(val), preserve_newlines=False)
    return rendered[:max_len] + ("…" if len(rendered) > max_len else "")


def _preview_shell_command_line(cmd: str, *, max_len: int) -> str:
    if "\n" not in cmd:
        return cmd.strip()[:max_len]
    first_line = cmd.splitlines()[0].strip()
    if first_line.count("'") % 2 == 1:
        preview = f"{first_line}…'"
    elif first_line.count('"') % 2 == 1:
        preview = f'{first_line}…"'
    else:
        preview = f"{first_line} …"
    return preview[:max_len]


def _extract_skill_name_from_path(raw_path: str) -> str | None:
    """Return the parent directory skill name when ``raw_path`` points to a ``SKILL.md`` file."""
    clean = re.sub(r":\d+(?:-\d+)?$", "", raw_path.strip()).replace("\\", "/")
    if not clean.endswith("/SKILL.md"):
        return None
    parts = [p for p in clean.split("/") if p and p != "."]
    if len(parts) >= 2 and parts[-1] == "SKILL.md":
        parent = parts[-2]
        if parent and parent != "..":
            return parent
    return None


def _extract_skill_name_from_uri(raw_uri: str) -> str | None:
    """Extract the skill directory name from an MCP skill URI like ``skill://acme/refunds/SKILL.md``."""
    from_path = _extract_skill_name_from_path(raw_uri)
    if from_path:
        return from_path
    stripped = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", raw_uri.strip()).strip("/")
    if not stripped:
        return None
    parts = [p for p in stripped.split("/") if p and p != "."]
    if parts and parts[-1] == "SKILL.md":
        parts = parts[:-1]
    return parts[-1] if parts else None


def _infer_mcp_skill_subject(
    a: dict[str, Any],
    server_name: str | None,
    tool_name: str,
) -> str:
    """Format a concise, high-signal subject for ``read_mcp_skill`` calls."""
    action = str(a.get("action") or "read").strip().lower()
    srv = str(a.get("server") or a.get("server_name") or server_name or "").strip()
    raw_uri = str(a.get("uri") or "").strip()
    skill = str(
        a.get("skill")
        or a.get("name")
        or a.get("skill_name")
        or (_extract_skill_name_from_uri(raw_uri) if raw_uri else "")
        or ""
    ).strip()
    path = str(a.get("path") or a.get("file_path") or "").strip()
    norm_path = path.replace("\\", "/").lstrip("/")
    target = f"{srv}:{skill}" if (srv and skill) else (skill or srv)

    if action == "list_skills":
        return f"list {srv}" if srv else "list"
    if action == "list_files":
        if target and norm_path:
            return f"files {target}/{norm_path}"
        return f"files {target}" if target else "files"
    is_skill_md = not norm_path or norm_path == "SKILL.md" or norm_path.endswith("/SKILL.md")
    if is_skill_md:
        return target or tool_name
    if target:
        return f"file {target}/{norm_path}"
    return f"file {norm_path}"


def _infer_tool_verb_and_subject(
    tool_name: str,
    args: dict[str, Any] | None,
    server_name: str | None = None,
) -> tuple[ToolVerb, str]:
    """Map a tool name + arguments to a concise verb and subject for calm rendering."""
    a = args or {}
    lower = tool_name.lower()

    if lower in _SHELL_COMMAND_TOOLS:
        cmd = str(a.get("command") or a.get("cmd") or "").strip()
        hc_cmds = parse_hc_shell_commands(cmd)
        if hc_cmds:
            p0 = hc_cmds[0]
            all_targets: list[str] = []
            for pc in hc_cmds:
                for t in pc.targets:
                    if t and t not in all_targets:
                        all_targets.append(t)
            t_str = ", ".join(all_targets[:3])
            if len(all_targets) > 3:
                t_str += f", +{len(all_targets) - 3}"
            if p0.kind == "spawn":
                mod_s = f" ({p0.model})" if p0.model else ""
                return "delegate", f"hc spawn {t_str or 'worker'}{mod_s}"[:96]
            if p0.kind == "send":
                return "delegate", f"hc send {t_str or 'worker'}"[:96]
            if p0.kind == "wait":
                return "wait", f"hc wait {t_str or 'workers'}"[:96]
            if p0.kind == "read":
                return "delegate", f"hc read {t_str or 'worker'}"[:96]
            if p0.kind == "cleanup":
                return "stop", f"hc cleanup {t_str or 'workers'}"[:96]
            return "run", f"hc {p0.subcmd}"[:96]
        first_line = _preview_shell_command_line(cmd, max_len=96) if cmd else tool_name
        return "run", first_line

    if lower in _PROCESS_LIFECYCLE_TOOLS:
        if lower == "poll_process":
            action = "wait"
        elif lower == "terminate_process":
            action = "stop"
        else:
            action = str(a.get("action") or ("wait" if "wait_sec" in a else "status")).lower()
        pid = str(a.get("process_id") or "")
        origin_cmd = str(a.get("_origin_command") or "").strip()
        verb: ToolVerb = (
            "wait"
            if action == "wait"
            else ("stop" if action == "stop" else ("read" if action == "read_output" else "run"))
        )
        if origin_cmd:
            hc_orig = parse_hc_shell_commands(origin_cmd)
            if hc_orig:
                t_orig = ", ".join(hc_orig[0].targets[:2]) or "workers"
                return verb, f"{action} hc {t_orig}"[:96]
            short_orig = _preview_shell_command_line(origin_cmd, max_len=56)
            return verb, f"{action} {short_orig}"[:96]
        subj = f"{action} {pid}".strip() if pid else action
        return verb, subj

    if not server_name and lower == EVENTS_TOOL_NAME:
        action = a.get("action")
        if action in ("list", "status", "subscribe", "unsubscribe"):
            target = ""
            if action == "subscribe":
                target = "/".join(str(a[k]) for k in ("server", "name") if a.get(k))
            elif action == "unsubscribe":
                target = a.get("id") or ""
            elif action == "list":
                target = a.get("server") or ""
            return "call", f"{tool_name} {action} {_compact_val(target, max_len=60)}".rstrip()

    if lower == "read_mcp_skill":
        return "skill", _infer_mcp_skill_subject(a, server_name, tool_name)

    if lower in ("slice_file", "read_text_file", "read_file", "view_file", "cat", "read"):
        path = str(a.get("path") or a.get("file_path") or a.get("filename") or "")
        skill_name = _extract_skill_name_from_path(path) if path else None
        if skill_name:
            return "skill", skill_name
        start = a.get("start") or a.get("start_line") or a.get("line") or a.get("offset")
        end = a.get("end") or a.get("end_line")
        limit = a.get("limit")
        if end is None and isinstance(start, int) and isinstance(limit, int) and limit > 0:
            end = start + limit - 1
        if path and start is not None and end is not None:
            return "read", f"{path}:{start}-{end}"
        if path and start is not None:
            return "read", f"{path}:{start}"
        return "read", path or tool_name

    if lower in ("edit_file", "apply_patch", "replace_in_file", "patch_file", "str_replace"):
        path = str(a.get("path") or a.get("file_path") or a.get("filename") or "")
        return "edit", path or tool_name

    if lower in ("write_text_file", "write_file", "create_file", "save_file"):
        path = str(a.get("path") or a.get("file_path") or a.get("filename") or "")
        return "write", path or tool_name

    if "search" in lower or lower in ("grep", "rg", "find", "glob", "ripgrep"):
        q = str(a.get("query") or a.get("pattern") or a.get("q") or a.get("text") or "")
        return "search", q[:80] if q else tool_name

    if "fetch" in lower or lower.startswith(("http", "web_", "get_url")):
        url = str(a.get("url") or a.get("uri") or "")
        return "fetch", url[:96] if url else tool_name

    if "subagent" in lower or "delegate" in lower:
        target = str(a.get("agent") or a.get("name") or a.get("target") or tool_name)
        return "delegate", target

    if "skill" in lower:
        raw_path = str(a.get("path") or a.get("file_path") or "")
        skill_name = str(
            a.get("name")
            or a.get("skill")
            or a.get("skill_name")
            or (_extract_skill_name_from_path(raw_path) if raw_path else "")
            or tool_name
        )
        return "skill", skill_name

    prefix = f"{server_name}.{tool_name}" if server_name else tool_name
    for key in ("path", "query", "url", "command", "name", "id", "session_id", "repo"):
        if key in a and a[key] is not None:
            return "call", f"{prefix} {_compact_val(a[key], max_len=60)}"
    return "call", prefix


def _recompute_batch_summary(batch: SandboxChildBatch) -> None:
    """Compute ``shared_args``, ``varying_key``, and ``varying_values`` for a child batch."""
    if len(batch.calls) < 2:
        batch.shared_args = {}
        batch.varying_key = None
        batch.varying_values = []
        return

    all_keys: list[str] = []
    seen_keys: set[str] = set()
    for call in batch.calls:
        for k in call.args:
            if k not in seen_keys:
                seen_keys.add(k)
                all_keys.append(k)

    shared: dict[str, Any] = {}
    varying: list[str] = []
    for key in all_keys:
        vals = [c.args.get(key) for c in batch.calls]
        first = vals[0]
        if all(v == first for v in vals[1:]):
            shared[key] = first
        else:
            varying.append(key)

    batch.shared_args = shared
    if len(varying) == 1:
        vk = varying[0]
        batch.varying_key = vk
        batch.varying_values = [_compact_val(c.args.get(vk)) for c in batch.calls]
    else:
        batch.varying_key = None
        batch.varying_values = []


def _extract_code_fences(markdown_text: str) -> list[CodeFenceBlock]:
    fences: list[CodeFenceBlock] = []
    for idx, match in enumerate(_CODE_FENCE_RE.finditer(markdown_text)):
        lang = match.group(2).strip()
        code = match.group(3)
        fences.append(CodeFenceBlock(fence_index=idx, language=lang, code=code))
    return fences


def _summarize_sandbox_media(text: str) -> str:
    """Replace PTC handles, not ordinary fields named media_id or neighboring data."""
    if '"media_id"' not in text:
        return text

    labels: list[str] = []

    def summarize_handle(obj: dict[str, Any]) -> dict[str, Any] | str:
        media_id = obj.get("media_id")
        if not isinstance(media_id, str) or not media_id.startswith("media-"):
            return obj
        if obj.get("type") not in ("image", "audio", "resource") or "mime_type" not in obj:
            return obj
        is_image = obj["type"] == "image" or str(obj["mime_type"]).startswith("image/")
        label = "image attached" if is_image else "media attached"
        labels.append(label)
        return label

    try:
        value = json.loads(text, object_hook=summarize_handle)
    except (ValueError, RecursionError):
        return text
    if not labels:
        return text
    if isinstance(value, str) or value == labels:
        return "image attached" if "image attached" in labels else "media attached"
    return sanitize_display_text(json.dumps(value, ensure_ascii=False))


def _parse_monty_output(
    result_text: str,
    *,
    is_error: bool,
    sections: list[str] | None = None,
) -> dict[str, Any]:
    """Parse Monty PTC output envelope (or raw text fallback) into structured fields."""
    parsed: dict[str, Any] = {
        "header_failed": False,
        "header_duration_s": None,
        "stdout_text": "",
        "stdout_line_count": 0,
        "return_text": "",
        "return_preview": None,
        "error_headline": None,
        "error_traceback": None,
        "error_line_no": None,
    }
    if not result_text:
        return parsed

    first = result_text.partition("\n")[0].strip()
    header_match = _MONTY_HEADER_RE.match(first)

    if header_match:
        parsed["header_failed"] = header_match.group(1) == "failed"
        try:
            parsed["header_duration_s"] = float(header_match.group(2))
        except ValueError:
            pass

        success = not (is_error or parsed["header_failed"])
        return_text = ""
        stdout_lines: list[str] = []
        error_lines: list[str] = []
        if sections:
            for block in sections[1:]:
                label, _, raw = block.partition("\n")
                value = sanitize_display_text(raw, preserve_newlines=True)
                if label in ("Output:", "Output before the error:"):
                    stdout_lines = value.split("\n")
                elif label == "Result:" and success:
                    return_text = value
                elif label == "Error:" and not success:
                    error_lines = value.split("\n")
        else:
            # Older sessions and plain CallToolResult objects lack section boundaries.
            # Result is the last payload on success. Its lines can themselves be
            # "Output:", "Error:", etc.; only runtime trailers end the value.
            if success:
                result_text, _, value = result_text.partition("\nResult:\n")
                return_text = _MONTY_RESULT_TRAILER_RE.split(value, maxsplit=1)[0]

            section: str | None = None

            for line in result_text.splitlines()[1:]:
                if section is None and line in ("Output:", "Output before the error:"):
                    section = "stdout"
                    continue
                if not success and section != "error" and line == "Error:":
                    section = "error"
                    continue
                if _MONTY_RESULT_TRAILER_RE.match("\n" + line):
                    break
                if (
                    not success
                    and section != "error"
                    and line.startswith("Calls that completed (avoid repeating side effects):")
                ):
                    section = None
                    continue

                if section == "stdout":
                    stdout_lines.append(line)
                elif section == "error":
                    error_lines.append(line)
                elif success and line.startswith("→ ") and not return_text:
                    return_text = line[2:].strip()

        if stdout_lines:
            parsed["stdout_text"] = "\n".join(stdout_lines)
            parsed["stdout_line_count"] = len(stdout_lines)
        if return_text:
            return_text = _summarize_sandbox_media(return_text)
            parsed["return_text"] = return_text
            preview = " ".join(part.strip() for part in return_text.splitlines() if part.strip())
            parsed["return_preview"] = preview[:160] if preview else None
        if error_lines:
            tb = "\n".join(error_lines)
            parsed["error_traceback"] = tb
            non_empty = [ln.strip() for ln in error_lines if ln.strip()]
            if non_empty:
                parsed["error_headline"] = non_empty[-1][:160]
            lm = _TRACEBACK_LINE_RE.search(tb) or _GENERIC_LINE_RE.search(tb)
            if lm:
                parsed["error_line_no"] = int(lm.group(1))
        return parsed

    # Non-Monty or syntax error envelope fallback
    lines = result_text.splitlines()
    if is_error or first.startswith("Syntax error"):
        parsed["header_failed"] = True
        parsed["error_traceback"] = result_text
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if non_empty:
            parsed["error_headline"] = non_empty[-1][:160]
        lm = _TRACEBACK_LINE_RE.search(result_text) or _GENERIC_LINE_RE.search(result_text)
        if lm:
            parsed["error_line_no"] = int(lm.group(1))
    else:
        parsed["stdout_text"] = result_text
        parsed["stdout_line_count"] = len(lines)
    return parsed


class ActivityReducer:
    """Stateful event reducer updating ``SessionActivityStore`` from agent/display/PTC events."""

    def __init__(
        self,
        store: SessionActivityStore,
        *,
        tools_expand: Literal["failures", "never", "always"] = "failures",
        reasoning_mode: Literal["collapse", "show", "hide"] = "collapse",
    ) -> None:
        self.store = store
        self.tools_expand: Literal["failures", "never", "always"] = tools_expand
        self.reasoning_mode: Literal["collapse", "show", "hide"] = reasoning_mode

        self._item_seq = 0
        self._turn_epoch = 0
        self._sandbox_by_tool_use_id: dict[str, SandboxCellItem] = {}
        self._sandbox_code_decoders: dict[str, _SandboxCodeStreamDecoder] = {}
        self._child_calls_by_id: dict[str, tuple[SandboxCellItem, SandboxChildCall]] = {}
        self._tool_rows_by_id: dict[str, ToolRowItem] = {}
        self._subagent_rows_by_tool_use_id: dict[str, tuple[SubagentGroupItem, SubagentRow]] = {}
        self._subagent_rows_by_id: dict[str, tuple[SubagentGroupItem, SubagentRow]] = {}
        self._process_commands: dict[str, str] = {}
        self._shell_runtime: object | None = None
        self.shell_exit_revision = 0
        self._last_hop_by_agent_model: dict[tuple[str, str], RequestInferenceMetrics] = {}
        self._pending_turn_summary: Any | None = None
        self._session_manager: Any | None = None
        self._file_touched_listeners: list[Callable[[str], None]] = []
        self._file_mutated_listeners: list[Callable[[str], None]] = []

    def update_stdio_startup(self, event: StdioStartupProgress) -> None:
        """Preserve launch order across parallel handshakes, including same-name retries."""
        world = self.store.world
        pending = {s.attempt_id: s for s in world.stdio_startups}
        if event.finished:
            pending.pop(event.attempt_id, None)
        else:
            pending[event.attempt_id] = event
        world.stdio_startups = tuple(pending.values())
        self.store.notify()

    def add_file_touched_listener(self, listener: Callable[[str], None]) -> None:
        if listener not in self._file_touched_listeners:
            self._file_touched_listeners.append(listener)

    def add_file_mutated_listener(self, listener: Callable[[str], None]) -> None:
        if listener not in self._file_mutated_listeners:
            self._file_mutated_listeners.append(listener)

    def notify_file_mutated(self, path: str = "") -> None:
        for listener in list(self._file_mutated_listeners):
            try:
                listener(path)
            except Exception:
                pass

    def _maybe_record_touched_file(self, tool_name: str, args: Mapping[str, Any] | None) -> None:
        if (
            not self._file_touched_listeners and not self._file_mutated_listeners
        ) or not isinstance(args, Mapping):
            return
        lower = tool_name.lower()
        mutating_tools = (
            "edit_file",
            "write_text_file",
            "apply_patch",
            "write_file",
            "create_file",
            "save_file",
            "replace_in_file",
            "patch_file",
            "str_replace",
        )
        is_mutating = lower in mutating_tools
        if not is_mutating and lower not in ("read_text_file", "read_file"):
            return
        raw_path = args.get("path") or args.get("file_path") or args.get("filename")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return
        path_str = raw_path.strip()
        for listener in list(self._file_touched_listeners):
            try:
                listener(path_str)
            except Exception:
                pass
        if is_mutating:
            for listener in list(self._file_mutated_listeners):
                try:
                    listener(path_str)
                except Exception:
                    pass

    def _next_id(self, prefix: str) -> str:
        self._item_seq += 1
        return f"{prefix}-{self._item_seq}"

    def _make_turn_id(self, turn_number: int) -> str:
        if self._turn_epoch > 0:
            return f"turn-{self._turn_epoch}-{turn_number}"
        return f"turn-{turn_number}"

    def _ensure_active_turn(self, *, agent_name: str = "agent") -> TurnRecord:
        turn = self.store.active_turn
        if turn is not None:
            return turn
        turn_number = len(self.store.turns) + 1
        turn = TurnRecord(
            turn_id=self._make_turn_id(turn_number),
            turn_number=turn_number,
            agent_name=agent_name,
            phase="sending",
        )
        self.store.append_turn(turn)
        self.store.world.agent_name = agent_name
        return turn

    def _active_sandbox_cell(self, tool_use_id: str | None = None) -> SandboxCellItem | None:
        if tool_use_id:
            if tool_use_id in self._sandbox_by_tool_use_id:
                return self._sandbox_by_tool_use_id[tool_use_id]
            turn = self.store.active_turn
            if turn is not None:
                for item in reversed(turn.items):
                    if (
                        isinstance(item, SandboxCellItem)
                        and item.tool_use_id == tool_use_id
                        and item.state in ("streaming_code", "executing", "waiting_human")
                    ):
                        self._sandbox_by_tool_use_id[tool_use_id] = item
                        return item
                # Only fall back to an anonymous (tool_use_id is None) active cell
                for item in reversed(turn.items):
                    if (
                        isinstance(item, SandboxCellItem)
                        and item.tool_use_id is None
                        and item.state in ("streaming_code", "executing", "waiting_human")
                    ):
                        return item
            return None
        turn = self.store.active_turn
        if turn is None:
            return None
        for item in reversed(turn.items):
            if isinstance(item, SandboxCellItem) and item.state in (
                "streaming_code",
                "executing",
                "waiting_human",
            ):
                return item
        return None

    def _find_previous_failed_sandbox(
        self, current_cell: SandboxCellItem
    ) -> SandboxCellItem | None:
        candidate_turns = self.store.turns[-2:] if len(self.store.turns) >= 2 else self.store.turns
        for turn in reversed(candidate_turns):
            for item in reversed(turn.items):
                if (
                    isinstance(item, SandboxCellItem)
                    and item.item_id != current_cell.item_id
                    and item.state == "failed"
                    and item.code.strip()
                ):
                    return item
        return None

    # ------------------------------------------------------------------
    # Turn lifecycle & Herdr XML parsing
    # ------------------------------------------------------------------

    def seal_stream_text(self) -> None:
        """Start fresh rows if another generation follows this commit."""
        self.seal_reasoning()
        self._seal_active_prose()

    def rollback_stream_attempt(self, item_ids: set[str]) -> None:
        """Discard this attempt's rows, even those sealed by a channel switch."""
        turn = self.store.active_turn
        if turn is None:
            return
        for item in reversed(turn.items):
            if item.item_id not in item_ids:
                continue
            if isinstance(item, SandboxCellItem):
                if item.state != "streaming_code":
                    continue  # Never retract an execution.
                self._sandbox_code_decoders.pop(item.item_id, None)
                if item.tool_use_id and self._sandbox_by_tool_use_id.get(item.tool_use_id) is item:
                    self._sandbox_by_tool_use_id.pop(item.tool_use_id)
                if item.cell_number == self.store.next_sandbox_number - 1:
                    self.store.next_sandbox_number -= 1
            elif isinstance(item, ToolRowItem):
                if item.tool_use_id and self._tool_rows_by_id.get(item.tool_use_id) is item:
                    self._tool_rows_by_id.pop(item.tool_use_id)
            self.store.remove_item(turn, item)
        self.store.stream_rollbacks += 1
        self.set_phase("sending")

    def _seal_active_prose(self) -> None:
        turn = self.store.active_turn
        if turn is None:
            return
        for item in turn.items:
            if isinstance(item, AssistantProseItem) and item.streaming:
                item.streaming = False
                item.finalized = True

    def add_image_block(
        self,
        artifact: ImageArtifact,
        *,
        caption: str = "",
        metadata: Sequence[str] = (),
        agent_name: str = "agent",
        role: Literal["user", "assistant"] = "assistant",
        target_turn: TurnRecord | None = None,
        notify: bool = True,
    ) -> ImageBlockItem | None:
        """Keep each image once per turn, including previews and restored history."""
        if not artifact.data:
            return None
        turn = target_turn or self._ensure_active_turn(agent_name=agent_name)
        digest = hashlib.sha256(artifact.data).hexdigest()
        if any(
            isinstance(item, ImageBlockItem) and item.digest_hex == digest for item in turn.items
        ):
            return None
        item = ImageBlockItem(
            item_id=self._next_id("image"),
            turn_id=turn.turn_id,
            data=artifact.data,
            mime_type=artifact.mime_type or "image/png",
            label=sanitize_display_text(artifact.label, preserve_newlines=False),
            uri=sanitize_display_text(artifact.uri, preserve_newlines=False)
            if artifact.uri
            else None,
            caption=sanitize_display_text(caption, preserve_newlines=False),
            digest_hex=digest,
            metadata=tuple(
                sanitize_display_text(m, preserve_newlines=False) for m in metadata if m
            ),
            width=artifact.width,
            height=artifact.height,
            role=role,
        )
        self.store.register_item(turn, item)
        if notify:
            self.store.notify()
        return item

    def _extract_markdown_local_images(
        self,
        markdown_text: str,
        *,
        agent_name: str = "agent",
        allow_non_tty_remote: bool = False,
    ) -> str:
        """Rewrite `sandbox:/path` image links and attach local or remote Markdown images not yet rendered."""
        if "![" not in markdown_text:
            return markdown_text

        def _replace(match: re.Match[str]) -> str:
            alt = match.group(1).strip()
            raw_target = match.group(2).strip()
            clean_target = normalize_link_target(raw_target)
            parsed = parse_link_uri(clean_target)
            if parsed is None:
                return match.group(0)
            if parsed.scheme in ("http", "https"):
                try:
                    from fast_agent.config import get_settings
                    from fast_agent.ui.terminal_images import read_markdown_image_source

                    artifact = read_markdown_image_source(
                        clean_target,
                        config=get_settings(),
                        allow_non_tty_remote=allow_non_tty_remote,
                    )
                    if artifact is not None:
                        self.add_image_block(artifact, agent_name=agent_name)
                except Exception:
                    get_logger(__name__).debug(
                        f"Failed to fetch markdown image source: {clean_target}", exc_info=True
                    )
                return f"![{alt}]({clean_target})" if clean_target != raw_target else match.group(0)

            if parsed.scheme == "file":
                try:
                    resolved = file_uri_to_path(urlparse(clean_target)).resolve()
                    if resolved.is_file() and resolved.stat().st_size <= 25 * 1024 * 1024:
                        mime = mimetypes.guess_type(resolved.as_posix())[0] or ""
                        if mime.startswith("image/"):
                            from fast_agent.ui.terminal_images import ImageArtifact

                            self.add_image_block(
                                ImageArtifact(
                                    resolved.read_bytes(), mime, resolved.name, uri=clean_target
                                ),
                                caption=alt,
                                agent_name=agent_name,
                            )
                            link_label = alt or resolved.name
                            return f"[{link_label}]({clean_target})"
                except (OSError, ValueError):
                    pass
            if raw_target.startswith("sandbox:"):
                return f"![{alt}]({raw_target.removeprefix('sandbox:')})"
            return match.group(0)

        return _MARKDOWN_IMAGE_RE.sub(_replace, markdown_text)

    def begin_turn(
        self,
        prompt_text: str,
        *,
        agent_name: str = "agent",
        attachments: list[str] | None = None,
    ) -> TurnRecord:
        """Start a turn, parsing ``<hc from="X">`` peer cards and coalescing bare ``<hc>`` notices."""
        self._prepare_new_turn(agent_name)
        envelopes = _parse_hc_envelopes(prompt_text)
        if envelopes is not None:
            # 1. All bare <hc>NOTICE</hc> envelopes
            if all(sender is None for sender, _ in envelopes):
                notices = [_compact_hc_notice_body(body) for _, body in envelopes]
                if notices and all(n == notices[0] for n in notices):
                    existing = self._coalesce_trailing_hc_notice(notices[0], increment=len(notices))
                    if existing is not None:
                        self.store.notify()
                        return existing

                turn = self._append_new_turn(agent_name=agent_name, kind="wake")
                for notice_text in notices:
                    self._append_hc_notice_item(turn, notice_text)
                self.set_phase("sending")
                return turn

            # 2. One or more <hc from="SENDER">BODY</hc> (possibly mixed with bare <hc> notices)
            turn = self._append_new_turn(agent_name=agent_name, kind="peer")
            for sender, raw_body in envelopes:
                if sender is not None:
                    clean_sender = sanitize_display_text(sender.strip(), preserve_newlines=False)
                    clean_body = sanitize_display_text(raw_body.strip(), preserve_newlines=True)
                    peer_item = PeerReportItem(
                        item_id=self._next_id("peer"),
                        turn_id=turn.turn_id,
                        sender=clean_sender,
                        body=clean_body,
                        summary_line=_first_meaningful_line(clean_body),
                    )
                    self.store.register_item(turn, peer_item)
                else:
                    self._append_hc_notice_item(turn, _compact_hc_notice_body(raw_body))
            self.set_phase("sending")
            return turn

        # 3. Regular user prompt
        turn = self._append_new_turn(agent_name=agent_name, kind="user")
        clean_prompt = sanitize_display_text(prompt_text, preserve_newlines=True)
        clean_attachments = [
            label for a in (attachments or ()) if (label := _normalize_user_attachment_label(a))
        ]
        user_item = UserPromptItem(
            item_id=self._next_id("user"),
            turn_id=turn.turn_id,
            text=clean_prompt,
            attachments=clean_attachments,
        )
        self.store.register_item(turn, user_item)

        self.set_phase("sending")
        return turn

    def begin_wake_turn(self, payload: object, *, agent_name: str) -> TurnRecord:
        """Start a turn for a background delivery, not a human prompt."""
        self._prepare_new_turn(agent_name)
        turn = self._append_new_turn(agent_name=agent_name, kind="wake")
        self._append_mcp_wake_item(turn, payload)
        self.set_phase("sending")
        return turn

    def record_mcp_wake_delivery(self, message: PromptMessageExtended) -> None:
        """Show a wake drained into the model's current turn without starting another turn."""
        turn = self.store.active_turn
        if turn is not None:
            self._append_mcp_wake_item(turn, message)
            self.store.notify()

    def _append_mcp_wake_item(self, turn: TurnRecord, payload: object) -> None:
        from fast_agent.ui.live.queue_preview import wake_display

        heading, body, compact = wake_display(payload)

        def notice_text(body: str) -> str:
            text = f"{heading}\n{body}" if body.strip() else heading
            return sanitize_display_text(text, preserve_newlines=True)

        self.store.register_item(
            turn,
            LifecycleNoticeItem(
                item_id=self._next_id("notice"),
                turn_id=turn.turn_id,
                kind="mcp_notice",
                message=notice_text(body),
                compact_message=notice_text(compact) if compact is not None else None,
            ),
        )

    def _prepare_new_turn(self, agent_name: str) -> None:
        self.store.world.last_compaction_pct = None
        self.store.world.agent_name = agent_name

    def _append_new_turn(
        self,
        *,
        agent_name: str,
        kind: TurnKind,
        phase: LivePhase = "sending",
    ) -> TurnRecord:
        turn_number = len(self.store.turns) + 1
        turn = TurnRecord(
            turn_id=self._make_turn_id(turn_number),
            turn_number=turn_number,
            agent_name=agent_name,
            kind=kind,
            phase=phase,
        )
        self.store.append_turn(turn)
        return turn

    def _append_hc_notice_item(self, turn: TurnRecord, notice_text: str) -> None:
        if (
            turn.items
            and isinstance(turn.items[-1], LifecycleNoticeItem)
            and turn.items[-1].kind == "hc_notice"
            and turn.items[-1].message == notice_text
        ):
            turn.items[-1].count += 1
            turn.items[-1].timestamp = time.time()
            return
        notice = LifecycleNoticeItem(
            item_id=self._next_id("notice"),
            turn_id=turn.turn_id,
            kind="hc_notice",
            message=notice_text,
            count=1,
        )
        self.store.register_item(turn, notice)

    def _coalesce_trailing_hc_notice(
        self, message: str, *, increment: int = 1
    ) -> TurnRecord | None:
        if not self.store.turns:
            return None
        last_turn = self.store.turns[-1]
        if not last_turn.items:
            return None
        tail = last_turn.items[-1]
        if (
            isinstance(tail, LifecycleNoticeItem)
            and tail.kind == "hc_notice"
            and tail.message == message
        ):
            tail.count += increment
            tail.timestamp = time.time()
            if last_turn.ended_at is not None:
                last_turn.sealed_revision += 1
            return last_turn
        return None

    def add_notice(
        self,
        kind: Literal["hc_notice", "compaction", "mcp_notice", "web", "info", "warning", "error"],
        message: str | Text,
        *,
        target_turn: TurnRecord | None = None,
        compact_message: str | None = None,
    ) -> LifecycleNoticeItem:
        """Append a lifecycle notice, coalescing identical consecutive notices."""
        if compact_message is not None:
            compact_message = sanitize_display_text(compact_message)
        if isinstance(message, str):
            rich_text = None
            clean_msg = sanitize_display_text(
                message, preserve_newlines=compact_message is not None
            )
        else:
            rich_text = sanitize_rich_text_ansi16(message)
            clean_msg = rich_text.plain
        target_turn = target_turn or self.store.active_turn
        if target_turn is None and kind == "compaction" and self.store.turns:
            last_t = self.store.turns[-1]
            target_turn = (
                last_t
                if last_t.turn_id.startswith("cmdturn-")
                else self.create_command_turn(notify=False)
            )
        target_list = target_turn.items if target_turn is not None else self.store.pre_turn_notices
        if target_list:
            tail = target_list[-1]
            if (
                isinstance(tail, LifecycleNoticeItem)
                and tail.kind == kind
                and tail.message == clean_msg
                and tail.compact_message == compact_message
                and tail.rich_text == rich_text
            ):
                tail.count += 1
                tail.timestamp = time.time()
                if target_turn is not None and target_turn.ended_at is not None:
                    target_turn.sealed_revision += 1
                self.store.notify()
                return tail

        notice = LifecycleNoticeItem(
            item_id=self._next_id("notice"),
            turn_id=target_turn.turn_id if target_turn is not None else None,
            kind=kind,
            message=clean_msg,
            compact_message=compact_message,
            rich_text=rich_text,
            count=1,
        )
        if target_turn is not None:
            self.store.register_item(target_turn, notice)
        else:
            self.store.append_pre_turn_notice(notice)
        self.store.notify()
        return notice

    def add_compaction_notice(
        self,
        delta: CompactionDelta,
        *,
        message: str = "",
        from_history: bool = False,
    ) -> LifecycleNoticeItem:
        """Emit a structured compaction before->after whisper and update world context telemetry."""
        delta = replace(
            delta,
            summary_text=(
                sanitize_display_text(delta.summary_text, preserve_newlines=True).strip()
                if delta.summary_text
                else ""
            ),
            archive_file=(
                sanitize_display_text(delta.archive_file, preserve_newlines=False).strip() or None
                if delta.archive_file
                else None
            ),
            strategy=(
                sanitize_display_text(delta.strategy, preserve_newlines=False).strip()
                if delta.strategy
                else ""
            ),
        )
        if not message:
            if delta.messages_after:
                message = f"compacted {delta.messages_before}->{delta.messages_after} msgs"
            elif delta.messages_before:
                message = f"compacted {delta.messages_before} msgs"
            else:
                message = "compacted"
        clean_msg = sanitize_display_text(message, preserve_newlines=False)
        turn = self.store.active_turn

        def _is_pending_compaction(it: Any) -> bool:
            return (
                isinstance(it, LifecycleNoticeItem)
                and it.kind == "compaction"
                and it.compaction is None
                and "compacting history" in it.message.lower()
            )

        stale_ids: list[str] = []
        if turn is not None:
            stale_ids.extend(it.item_id for it in turn.items if _is_pending_compaction(it))
            if stale_ids:
                stale_set = set(stale_ids)
                turn.items[:] = [it for it in turn.items if it.item_id not in stale_set]
        if self.store.turns:
            last_turn = self.store.turns[-1]
            last_stale = [it.item_id for it in last_turn.items if _is_pending_compaction(it)]
            if last_stale:
                stale_ids.extend(last_stale)
                last_set = set(last_stale)
                last_turn.items[:] = [it for it in last_turn.items if it.item_id not in last_set]
        pre_stale = [it.item_id for it in self.store.pre_turn_notices if _is_pending_compaction(it)]
        if pre_stale:
            stale_ids.extend(pre_stale)
            pre_set = set(pre_stale)
            self.store.pre_turn_notices[:] = [
                it for it in self.store.pre_turn_notices if it.item_id not in pre_set
            ]
        for sid in stale_ids:
            self.store._items_by_id.pop(sid, None)

        target_turn = turn
        if target_turn is None and self.store.turns:
            last_turn = self.store.turns[-1]
            if last_turn.turn_id.startswith("cmdturn-") and not last_turn.items:
                target_turn = last_turn
            else:
                target_turn = self.create_command_turn(notify=False)
        notice = LifecycleNoticeItem(
            item_id=self._next_id("notice"),
            turn_id=target_turn.turn_id if target_turn is not None else None,
            kind="compaction",
            message=clean_msg,
            count=1,
            compaction=delta,
        )
        if target_turn is not None:
            self.store.register_item(target_turn, notice)
        else:
            self.store.append_pre_turn_notice(notice)

        if not from_history:
            world = self.store.world
            if delta.window is not None and delta.window > 0:
                world.context_window_max = delta.window
                if delta.tokens_after is not None:
                    after_pct_f = (delta.tokens_after / delta.window) * 100.0
                    world.context_used_pct = after_pct_f
                    world.context_tokens_used = delta.tokens_after
                    if delta.tokens_before > 0:
                        before_pct = int(round((delta.tokens_before / delta.window) * 100.0))
                        after_pct = int(round(after_pct_f))
                        world.last_compaction_pct = (before_pct, after_pct)
            if world.phase == "compacting":
                world.phase = "sending" if turn is not None else "idle"
                world.phase_detail = ""
            self.store.notify()
        return notice

    # ------------------------------------------------------------------
    # Single-writer store mutation gateway
    # ------------------------------------------------------------------

    def create_command_turn(
        self,
        *,
        agent_name: str | None = None,
        notify: bool = True,
    ) -> TurnRecord:
        """Create and append a sealed command turn for slash-command / local output."""
        now = time.monotonic()
        target_agent = agent_name or self.store.world.agent_name
        turn = TurnRecord(
            turn_id=self._next_id("cmdturn"),
            turn_number=0,
            agent_name=target_agent,
            kind="command",
            phase="done",
            started_at=now,
            ended_at=now,
            exit_code=0,
        )
        self.store.append_turn(turn)
        if notify:
            self.store.notify()
        return turn

    def append_command_prose(
        self,
        turn: TurnRecord,
        markdown_text: str,
        *,
        agent_name: str,
        rich_text: Text | None = None,
    ) -> None:
        """Append a finalized block to a command's batch of text and images."""
        item = AssistantProseItem(
            item_id=self._next_id("cmd"),
            turn_id=turn.turn_id,
            agent_name=agent_name,
            markdown_text=markdown_text,
            code_fences=[] if rich_text is not None else _extract_code_fences(markdown_text),
            streaming=False,
            finalized=True,
            rich_text=rich_text,
        )
        self.store.register_item(turn, item)

    def set_phase(self, phase: LivePhase, detail: str = "", *, notify: bool = True) -> None:
        if self.store.world.phase != phase:
            self.store.world.phase = phase
            self.store.world.phase_started_at = time.monotonic()
        self.store.world.phase_detail = sanitize_display_text(detail, preserve_newlines=False)
        turn = self.store.active_turn
        if turn is not None:
            turn.phase = phase
            if phase not in ("idle", "done", "error") and (
                not turn.phases_seen or turn.phases_seen[-1] != phase
            ):
                turn.phases_seen.append(phase)
        if notify:
            self.store.notify()

    def set_external_wake(
        self,
        active: bool,
        summary: str = "",
        *,
        count: int = 0,
        since: float | None = None,
        notify: bool = True,
    ) -> bool:
        """Publish all fields of the external wait together, including count-only changes."""
        world = self.store.world
        incoming = (
            active,
            sanitize_display_text(summary.strip(), preserve_newlines=False) if active else "",
            count if active else 0,
            since if active else None,
        )
        if incoming == (
            world.external_wake_active,
            world.external_wake_summary,
            world.external_wake_count,
            world.external_wake_since,
        ):
            return False
        (
            world.external_wake_active,
            world.external_wake_summary,
            world.external_wake_count,
            world.external_wake_since,
        ) = incoming
        if notify:
            self.store.notify()
        return True

    def set_active_agent(
        self,
        agent_name: str,
        *,
        available_agents: Sequence[str] | None = None,
        notify: bool = True,
    ) -> None:
        if self.store.world.agent_name != agent_name:
            self.store.world.agent_name = agent_name
            self.sync_mcp_and_ptc(None, notify=False)
        if available_agents is not None:
            self.store.world.available_agents = list(available_agents)
        if notify:
            self.store.notify()

    def set_available_agents(
        self,
        agents: Sequence[str],
        *,
        notify: bool = True,
    ) -> None:
        self.store.world.available_agents = list(agents)
        if notify:
            self.store.notify()

    def set_model(self, model: str | None, *, notify: bool = True) -> None:
        normalized = _normalize_display_model_name(model)
        if not normalized:
            return
        self.store.world.model = normalized
        if notify:
            self.store.notify()

    def toggle_inspector(self, *, notify: bool = True) -> bool:
        self.store.inspector_open = not self.store.inspector_open
        if notify:
            self.store.notify()
        return self.store.inspector_open

    def begin_elicitation(
        self,
        request: ElicitationSheetRequest,
        *,
        notify: bool = True,
    ) -> tuple[LivePhase, str]:
        prev_phase = self.store.world.phase
        prev_detail = self.store.world.phase_detail
        self.store.active_elicitation = request
        self.set_phase("waiting", detail=f"{request.server_name} needs input", notify=notify)
        return prev_phase, prev_detail

    def end_elicitation(
        self,
        *,
        restore_phase: LivePhase = "idle",
        restore_detail: str = "",
        notify: bool = True,
    ) -> None:
        self.store.active_elicitation = None
        self.set_phase(restore_phase, detail=restore_detail, notify=notify)

    def enqueue_input(self, message: QueuedInputMessage, *, notify: bool = True) -> int:
        # Capture the author's choice on Enter. Undo/reorder uses insert_queued_input
        # directly and must not reinterpret it using a later session preference.
        if message.source == "user" and (
            not self.store.steering_enabled or self.store.mid_turn_input_blocked
        ):
            message.new_turn_only = True
        return self.insert_queued_input(len(self.store.queued_inputs), message, notify=notify)

    def insert_queued_input(
        self, index: int, message: QueuedInputMessage, *, notify: bool = True
    ) -> int:
        if self.store.queued_inputs and self.store.queued_inputs[0].steer_pending:
            index = max(1, index)
        self.store.queued_inputs.insert(index, message)
        count = len(self.store.queued_inputs)
        report_queued_input(count)
        if notify:
            self.store.notify()
        return count

    def pop_next_queued_text(self, *, notify: bool = True) -> str | None:
        """Take text only; never consume a structured wake to get its display string."""
        queued = self.store.queued_inputs
        if queued and queued[0].payload is not None and not isinstance(queued[0].payload, str):
            return None
        return self.pop_next_queued_input(notify=notify)

    def pop_next_queued_input(self, *, notify: bool = True) -> Any:
        queued = self.store.queued_inputs
        had_inputs = bool(queued)
        delivery = pop_queued_delivery(queued)
        report_queued_input(len(queued))
        if had_inputs and notify:
            self.store.notify()
        return delivery

    def remove_queued_input(
        self,
        index: int,
        *,
        notify: bool = True,
    ) -> QueuedInputMessage | None:
        if index < 0 or index >= len(self.store.queued_inputs):
            return None
        if self.store.queued_inputs[index].steer_pending:
            return None
        removed = self.store.queued_inputs.pop(index)
        report_queued_input(len(self.store.queued_inputs))
        if notify:
            self.store.notify()
        return removed

    def remove_queued_input_by_id(
        self,
        queue_id: str,
        *,
        require_user: bool = True,
        notify: bool = True,
    ) -> QueuedInputMessage | None:
        for idx, item in enumerate(self.store.queued_inputs):
            if item.queue_id == queue_id:
                if require_user and not is_editable_queued_input(item):
                    return None
                return self.remove_queued_input(idx, notify=notify)
        return None

    def reorder_queued_input_by_id(
        self,
        queue_id: str,
        delta: int,
        *,
        notify: bool = True,
    ) -> bool:
        queued = self.store.queued_inputs
        for idx, item in enumerate(queued):
            if item.queue_id == queue_id:
                target = idx + delta
                if target < 0 or target >= len(queued):
                    return False
                if item.steer_pending or queued[target].steer_pending:
                    return False
                queued[idx], queued[target] = queued[target], queued[idx]
                if notify:
                    self.store.notify()
                return True
        return False

    def append_mid_turn_input(
        self,
        raw_text: str,
        *,
        agent_name: str | None = None,
        notify: bool = True,
    ) -> list[TranscriptItem]:
        """Append a mid-turn ``<hc>`` envelope or user steering message onto the active turn."""
        active = self.store.active_turn
        if active is None:
            turn = self.begin_turn(
                raw_text,
                agent_name=agent_name or self.store.world.agent_name,
            )
            return list(turn.items)

        added: list[TranscriptItem] = []
        envelopes = _parse_hc_envelopes(raw_text)
        if envelopes is not None:
            for sender, raw_body in envelopes:
                if sender is not None:
                    clean_sender = sanitize_display_text(sender.strip(), preserve_newlines=False)
                    clean_body = sanitize_display_text(raw_body.strip(), preserve_newlines=True)
                    peer_item = PeerReportItem(
                        item_id=self._next_id("peer"),
                        turn_id=active.turn_id,
                        sender=clean_sender,
                        body=clean_body,
                        summary_line=_first_meaningful_line(clean_body),
                    )
                    self.store.register_item(active, peer_item)
                    added.append(peer_item)
                else:
                    notice_text = _compact_hc_notice_body(raw_body)
                    if (
                        active.items
                        and isinstance(active.items[-1], LifecycleNoticeItem)
                        and active.items[-1].kind == "hc_notice"
                        and active.items[-1].message == notice_text
                    ):
                        active.items[-1].count += 1
                        active.items[-1].timestamp = time.time()
                        if active.items[-1] not in added:
                            added.append(active.items[-1])
                    else:
                        notice = LifecycleNoticeItem(
                            item_id=self._next_id("notice"),
                            turn_id=active.turn_id,
                            kind="hc_notice",
                            message=notice_text,
                            count=1,
                        )
                        self.store.register_item(active, notice)
                        added.append(notice)
        else:
            clean_prompt = sanitize_display_text(raw_text, preserve_newlines=True)
            user_item = UserPromptItem(
                item_id=self._next_id("user"),
                turn_id=active.turn_id,
                text=clean_prompt,
            )
            self.store.register_item(active, user_item)
            added.append(user_item)

        if notify:
            self.store.notify()
        return added

    def toggle_steering(self) -> str | None:
        """Change the session preference only while new input has both options."""
        if self.store.steering_choice is None:
            return None
        self.store.steering_enabled = not self.store.steering_enabled
        self.store.notify()
        return "Steer this turn" if self.store.steering_enabled else "Queue for next turn"

    async def reserve_steer(self) -> QueuedSteer:
        """Reserve only plain user text at the head. Never skip a command or attachment."""
        changed = asyncio.Event()
        unsubscribe = self.store.subscribe(lambda _: changed.set())
        try:
            while True:
                changed.clear()
                if self.store.input_targets_active_turn and self.store.queued_inputs:
                    head = self.store.queued_inputs[0]
                    if is_editable_queued_input(head) and not head.new_turn_only:
                        # Keep the draft visible in its original position until the
                        # successor actually starts. It is not editable while in flight.
                        head.steer_pending = True
                        self.store.notify()

                        def deliver() -> None:
                            head.steer_pending = False
                            self.remove_queued_input(0, notify=False)
                            self.append_mid_turn_input(head.text)

                        def restore() -> None:
                            head.steer_pending = False
                            self.store.notify()

                        return QueuedSteer(head.text, deliver, restore)
                await changed.wait()
        finally:
            unsubscribe()

    def take_mid_turn_messages(self) -> list[str]:
        """Drain an eligible FIFO prefix of queued inputs at a tool-loop continuation boundary."""
        if not self.store.input_targets_active_turn or not self.store.queued_inputs:
            return []

        messages: list[str] = []
        consumed_count = 0
        for qmsg in self.store.queued_inputs:
            if qmsg.new_turn_only or qmsg.steer_pending:
                break
            if qmsg.text.strip():
                messages.append(qmsg.text)
            consumed_count += 1

        if consumed_count == 0:
            return []

        self.store.queued_inputs = self.store.queued_inputs[consumed_count:]
        report_queued_input(len(self.store.queued_inputs))
        for msg_text in messages:
            self.append_mid_turn_input(msg_text, notify=False)
        self.store.notify()
        return messages

    def attach_to_active_user_prompt(
        self,
        attachments: Sequence[str],
        *,
        notify: bool = True,
    ) -> bool:
        """Append normalized attachment labels to the active turn's latest ``UserPromptItem``."""
        active = self.store.active_turn
        if active is None or not attachments:
            return False

        user_item = next(
            (item for item in reversed(active.items) if isinstance(item, UserPromptItem)),
            None,
        )
        if user_item is None:
            return False

        unmatched_existing = list(user_item.attachments)
        changed = False
        for raw in attachments:
            raw_clean = sanitize_display_text(raw, preserve_newlines=False).strip()
            label = _normalize_user_attachment_label(raw_clean)
            if not label:
                continue

            match_index = next(
                (
                    idx
                    for idx, existing in enumerate(unmatched_existing)
                    if _attachment_matches(existing, raw=raw_clean, normalized=label)
                ),
                None,
            )
            if match_index is not None:
                unmatched_existing.pop(match_index)
                continue

            user_item.attachments.append(label)
            changed = True

        if changed and notify:
            self.store.notify()
        return changed

    def clear_transcript(self, *, notify: bool = True) -> None:
        self.store.clear_transcript_data()
        self._reset_usage_projection()
        self._sandbox_by_tool_use_id.clear()
        self._sandbox_code_decoders.clear()
        self._child_calls_by_id.clear()
        self._tool_rows_by_id.clear()
        self._subagent_rows_by_tool_use_id.clear()
        self._subagent_rows_by_id.clear()
        self._process_commands.clear()
        if notify:
            self.store.notify()

    def set_pending_turn_summary(self, summary: Any | None) -> None:
        """Stage a pre-computed ``TurnSummary`` for the upcoming ``end_turn()`` seal."""
        self._pending_turn_summary = summary

    def rehydrate_from_agent(
        self,
        prompt_provider: Any,
        agent_name: str,
        *,
        session_manager: Any | None = None,
        notify: bool = True,
    ) -> None:
        self.clear_transcript(notify=False)
        if session_manager is not None:
            self._session_manager = session_manager
        agent = _resolve_provider_agent(prompt_provider, agent_name)
        history: Sequence[Any] | None = None
        if isinstance(agent, _MessageHistoryBoundary):
            history = agent.message_history
        if isinstance(history, Sequence) and not isinstance(history, (str, bytes)) and history:
            self.hydrate_from_history(history, agent_name=agent_name)
        self.sync_world_from_provider(
            prompt_provider,
            agent_name,
            session_manager=session_manager,
        )
        if notify:
            self.store.notify()

    def end_turn(
        self,
        *,
        receipt: TurnReceiptItem | None = None,
        restored_costs: TurnCosts | None = None,
        exit_code: int = 0,
        cancelled: bool = False,
        error_summary: str | None = None,
    ) -> TurnReceiptItem | None:
        turn = self.store.active_turn
        if turn is None:
            self.set_phase("idle")
            return None

        self.seal_reasoning()
        self.finalize_prose()

        now = time.monotonic()
        # Late completions must not mutate a sealed or cancelled turn.
        self._sandbox_by_tool_use_id.clear()
        self._child_calls_by_id.clear()
        terminal_state: Literal["cancelled", "failed"] = "cancelled" if cancelled else "failed"
        for item in turn.items:
            if isinstance(item, SandboxCellItem):
                for child in item.calls:
                    if child.state in ("queued", "running"):
                        child.state = terminal_state
                        child.ended_at = now
                        if child.duration_s is None:
                            child.duration_s = max(0.0, now - child.started_at)
                if item.state in ("streaming_code", "executing", "waiting_human"):
                    item.state = terminal_state
                    item.ended_at = now
                    if item.duration_s is None:
                        item.duration_s = max(0.0, now - item.started_at)
                    self._sandbox_code_decoders.pop(item.item_id, None)
            elif isinstance(item, ToolRowItem) and item.state == "running":
                item.state = terminal_state
                item.ended_at = now
                if item.duration_s is None:
                    item.duration_s = max(0.0, now - item.started_at)
            elif isinstance(item, SubagentGroupItem):
                for sub_row in item.rows.values():
                    if sub_row.ended_at is None or sub_row.state == "running":
                        sub_row.state = terminal_state
                        if sub_row.ended_at is None:
                            sub_row.ended_at = now

        clean_error_summary = (
            sanitize_display_text(error_summary, preserve_newlines=False) if error_summary else None
        )
        error_summary = clean_error_summary
        hop_duration_s = sum(max(0.0, h.duration_s) for h in turn.hops)
        sandbox_duration_s = sum(
            max(0.0, it.duration_s or 0.0) for it in turn.items if isinstance(it, SandboxCellItem)
        )
        wall_s = max(0.0, now - turn.started_at, hop_duration_s + sandbox_duration_s)

        pending_summary = self._pending_turn_summary
        self._pending_turn_summary = None

        tool_call_total = 0
        for it in turn.items:
            if isinstance(it, SandboxCellItem):
                tool_call_total += max(1, it.call_count)
            elif isinstance(it, ToolRowItem):
                tool_call_total += max(1, len(it.grouped_subjects) or 1)
            elif isinstance(it, SubagentGroupItem):
                tool_call_total += len(it.rows)

        if receipt is None and pending_summary is not None:
            receipt = pending_summary.to_turn_receipt_item(
                item_id=self._next_id("receipt"),
                turn_id=turn.turn_id,
            )
            receipt.wall_time_s = max(wall_s, receipt.wall_time_s)
            receipt.tool_calls = max(tool_call_total, receipt.tool_calls)
            receipt.cancelled = cancelled
            receipt.error_summary = error_summary
            if receipt.context_used_pct is None:
                receipt.context_used_pct = self.store.world.context_used_pct
            if receipt.context_tokens_used is None and self.store.world.context_tokens_used > 0:
                receipt.context_tokens_used = self.store.world.context_tokens_used
            if receipt.context_window_max is None:
                receipt.context_window_max = self.store.world.context_window_max
            if receipt.compaction_trigger_tokens is None:
                receipt.compaction_trigger_tokens = self.store.world.compaction_trigger_tokens
        elif receipt is None:
            in_tok = sum(h.input_tokens for h in turn.hops)
            cached_tok = sum(h.cached_input_tokens for h in turn.hops)
            cache_write_tok = sum(h.cache_write_tokens for h in turn.hops)
            uncached_tok = max(0, in_tok - cached_tok - cache_write_tok)
            out_tok = sum(h.output_tokens for h in turn.hops)
            reason_tok = sum(h.reasoning_tokens for h in turn.hops)
            cache_hit_pct = (cached_tok / in_tok * 100.0) if in_tok > 0 else None
            cache_busted = any(h.cache_busted for h in turn.hops)
            reason_pct = (reason_tok / out_tok * 100.0) if out_tok > 0 and reason_tok > 0 else None
            ttfts = [h.ttft_s for h in turn.hops if h.ttft_s is not None]
            tps_vals = [h.output_tok_per_s for h in turn.hops if h.output_tok_per_s is not None]
            costs = [h.cost_usd for h in turn.hops if h.cost_usd is not None]
            cost_usd = sum(costs) if costs else None
            unpriced_hops = sum(1 for h in turn.hops if h.cost_usd is None)
            if cost_usd is not None:
                cost_status: Literal["priced", "partial", "unpriced", "free"] = (
                    "partial" if unpriced_hops > 0 else ("free" if cost_usd == 0.0 else "priced")
                )
            else:
                cost_status = "unpriced"
            cost_is_approx = any(h.cost_is_approx for h in turn.hops)
            world = self.store.world
            sess_usd = (
                world.total_cost_usd
                if world.total_cost_status != "unpriced" or world.total_cost_usd > 0
                else None
            )
            sess_status: Literal["priced", "partial", "unpriced", "free"] = (
                world.total_cost_status
                if world.total_cost_status != "unpriced"
                else ("priced" if sess_usd is not None and sess_usd > 0 else "unpriced")
            )
            receipt = TurnReceiptItem(
                item_id=self._next_id("receipt"),
                turn_id=turn.turn_id,
                wall_time_s=wall_s,
                hop_count=max(1, len(turn.hops)),
                tool_calls=tool_call_total,
                input_tokens=in_tok,
                cached_input_tokens=cached_tok,
                uncached_input_tokens=uncached_tok,
                cache_write_tokens=cache_write_tok,
                cache_hit_pct=cache_hit_pct,
                cache_busted=cache_busted,
                output_tokens=out_tok,
                reasoning_tokens=reason_tok,
                reasoning_pct=reason_pct,
                ttft_s=ttfts[0] if ttfts else None,
                ttft_min_s=min(ttfts) if ttfts else None,
                ttft_max_s=max(ttfts) if ttfts else None,
                output_tok_per_s=(sum(tps_vals) / len(tps_vals)) if tps_vals else None,
                context_used_pct=world.context_used_pct,
                context_tokens_used=world.context_tokens_used or None,
                context_window_max=world.context_window_max,
                compaction_trigger_tokens=world.compaction_trigger_tokens,
                compaction_auto=world.compaction_auto,
                cost_usd=cost_usd,
                cost_status=cost_status,
                cost_is_approx=cost_is_approx,
                session_cost_usd=sess_usd,
                session_cost_status=sess_status,
                session_cost_is_approx=world.total_cost_is_approx or cost_is_approx,
                unpriced_calls=unpriced_hops if cost_status == "partial" else 0,
                cancelled=cancelled,
                error_summary=error_summary,
            )

        # An update that missed its turn becomes a follow-up, not an
        # interruption of whichever unrelated request runs next.
        for message in self.store.queued_inputs:
            if message.source == "user":
                message.new_turn_only = True

        if restored_costs is not None:
            restored_costs.apply_to(receipt)
        turn.receipt = receipt
        turn.ended_at = now
        turn.exit_code = exit_code
        turn.phase = "error" if (error_summary or exit_code != 0) else "done"
        trailing_plugins: list[PluginPostTurnItem] = []
        while turn.items:
            last_it = turn.items[-1]
            if not isinstance(last_it, PluginPostTurnItem):
                break
            turn.items.pop()
            trailing_plugins.append(last_it)
        self.store.register_item(turn, receipt)
        if trailing_plugins:
            turn.items.extend(reversed(trailing_plugins))

        self.store.world.phase = "idle"
        self.store.world.phase_detail = ""
        self.store.notify()
        return receipt

    # ------------------------------------------------------------------
    # Reasoning
    # ------------------------------------------------------------------

    def append_reasoning(
        self,
        delta: str,
        *,
        agent_name: str = "agent",
    ) -> ReasoningItem | None:
        clean_delta = sanitize_display_text(delta, preserve_newlines=True)
        active_turn = self.store.active_turn
        has_active_reasoning = bool(
            active_turn is not None
            and active_turn.items
            and isinstance(active_turn.items[-1], ReasoningItem)
            and active_turn.items[-1].streaming
        )
        if not has_active_reasoning and not clean_delta.strip():
            return None
        if self.reasoning_mode == "hide":
            return None
        self._seal_active_prose()
        turn = self._ensure_active_turn(agent_name=agent_name)
        item: ReasoningItem | None = None
        if turn.items and isinstance(turn.items[-1], ReasoningItem) and turn.items[-1].streaming:
            item = turn.items[-1]
        if item is None:
            item = ReasoningItem(
                item_id=self._next_id("reason"),
                turn_id=turn.turn_id,
                agent_name=agent_name,
                streaming=True,
                expanded=(self.reasoning_mode == "show"),
            )
            self.store.register_item(turn, item)

        item.text += clean_delta
        if len(item.summary_line) < 100:
            item.summary_line = _reasoning_summary(item.text, max_len=100)
        self.set_phase("thinking")
        return item

    def replace_reasoning(
        self,
        text: str,
        *,
        agent_name: str = "agent",
    ) -> ReasoningItem | None:
        """Replace the active streaming reasoning buffer (handles rollback/snapshot chunks)."""
        if self.reasoning_mode == "hide":
            return None
        clean_text = sanitize_display_text(text, preserve_newlines=True)
        turn = self._ensure_active_turn(agent_name=agent_name)
        item: ReasoningItem | None = None
        if turn.items and isinstance(turn.items[-1], ReasoningItem) and turn.items[-1].streaming:
            item = turn.items[-1]
        if item is None:
            if not clean_text:
                return None
            item = ReasoningItem(
                item_id=self._next_id("reason"),
                turn_id=turn.turn_id,
                agent_name=agent_name,
                streaming=True,
                expanded=(self.reasoning_mode == "show"),
            )
            self.store.register_item(turn, item)

        item.text = clean_text
        item.summary_line = _reasoning_summary(item.text, max_len=100)
        self.set_phase("thinking")
        return item

    def seal_reasoning(self, *, token_count: int | None = None) -> ReasoningItem | None:
        turn = self.store.active_turn
        if turn is None:
            return None
        item: ReasoningItem | None = None
        for candidate in reversed(turn.items):
            if isinstance(candidate, ReasoningItem) and candidate.streaming:
                item = candidate
                break
        if item is None:
            return None
        if not item.text.strip() and token_count is None:
            self.store.remove_item(turn, item)
            self.store.notify()
            return None

        now = time.monotonic()
        item.ended_at = now
        item.duration_s = max(0.0, now - item.started_at)
        item.streaming = False
        if token_count is not None:
            item.token_count = token_count
        item.summary_line = _reasoning_summary(item.text, max_len=100)
        item.expanded = self.reasoning_mode == "show"
        self.store.notify()
        return item

    # ------------------------------------------------------------------
    # First-class PTC (exec_sandbox)
    # ------------------------------------------------------------------

    def _prepare_sandbox_turn_and_find_cell(
        self,
        tool_use_id: str | None,
        *,
        agent_name: str,
    ) -> tuple[TurnRecord, SandboxCellItem | None]:
        self.seal_reasoning()
        self._seal_active_prose()
        turn = self._ensure_active_turn(agent_name=agent_name)
        if tool_use_id and tool_use_id in self._sandbox_by_tool_use_id:
            return turn, self._sandbox_by_tool_use_id[tool_use_id]
        for item in reversed(turn.items):
            if (
                isinstance(item, SandboxCellItem)
                and item.state == "streaming_code"
                and (tool_use_id is None or item.tool_use_id in (None, tool_use_id))
            ):
                return turn, item
        return turn, None

    def _create_sandbox_cell(
        self,
        turn: TurnRecord,
        *,
        tool_use_id: str | None,
        agent_name: str,
        state: SandboxCellState,
        code: str = "",
    ) -> SandboxCellItem:
        cell_num = self.store.next_sandbox_number
        self.store.next_sandbox_number += 1
        cell = SandboxCellItem(
            item_id=self._next_id("sandbox"),
            turn_id=turn.turn_id,
            cell_number=cell_num,
            tool_use_id=tool_use_id,
            agent_name=agent_name,
            state=state,
            code=code,
        )
        self.store.register_item(turn, cell)
        if tool_use_id:
            self._sandbox_by_tool_use_id[tool_use_id] = cell
        return cell

    def stream_sandbox_code_delta(
        self,
        tool_use_id: str | None,
        raw_json_or_code_delta: str,
        *,
        agent_name: str = "agent",
        replace: bool = False,
    ) -> SandboxCellItem:
        """Incrementally stream ``exec_sandbox`` Python code (decoding partial JSON safely)."""
        turn, cell = self._prepare_sandbox_turn_and_find_cell(tool_use_id, agent_name=agent_name)
        if cell is None:
            cell = self._create_sandbox_cell(
                turn,
                tool_use_id=tool_use_id,
                agent_name=agent_name,
                state="streaming_code",
            )
        elif tool_use_id and cell.tool_use_id is None:
            cell.tool_use_id = tool_use_id
            self._sandbox_by_tool_use_id[tool_use_id] = cell

        if replace:
            decoder = _SandboxCodeStreamDecoder()
            self._sandbox_code_decoders[cell.item_id] = decoder
        else:
            decoder = self._sandbox_code_decoders.get(cell.item_id)
            if decoder is None:
                decoder = _SandboxCodeStreamDecoder()
                self._sandbox_code_decoders[cell.item_id] = decoder
        decoded = decoder.feed(raw_json_or_code_delta)
        if replace or decoded or not cell.code:
            cell.code = decoded

        self.set_phase("scripting", detail=f"sandbox {cell.cell_number}")
        return cell

    def start_sandbox_cell(
        self,
        tool_use_id: str | None,
        code: str,
        *,
        agent_name: str = "agent",
    ) -> SandboxCellItem:
        """Open or transition a ``SandboxCellItem`` to ``executing``, computing retry diffs."""
        code = sanitize_display_text(code, preserve_newlines=True)
        turn, cell = self._prepare_sandbox_turn_and_find_cell(tool_use_id, agent_name=agent_name)
        if cell is None:
            cell = self._create_sandbox_cell(
                turn,
                tool_use_id=tool_use_id,
                agent_name=agent_name,
                state="executing",
                code=code,
            )
        else:
            if code:
                cell.code = code
            if tool_use_id:
                cell.tool_use_id = tool_use_id
                self._sandbox_by_tool_use_id[tool_use_id] = cell
            cell.state = "executing"
            self._sandbox_code_decoders.pop(cell.item_id, None)

        prev_failed = self._find_previous_failed_sandbox(cell)
        if prev_failed is not None and cell.code and prev_failed.code != cell.code:
            cell.previous_code = prev_failed.code
            cell.retry_of_cell_number = prev_failed.cell_number
            raw_diff = list(
                difflib.unified_diff(
                    prev_failed.code.splitlines(),
                    cell.code.splitlines(),
                    lineterm="",
                    n=2,
                )
            )
            cell.retry_diff_lines = [ln for ln in raw_diff if not ln.startswith(("---", "+++"))]

        self.set_phase("running", detail=f"sandbox {cell.cell_number}")
        return cell

    def start_sandbox_child_call(
        self,
        call_id: str | None,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        server_name: str | None = None,
        parent_tool_use_id: str | None = None,
        search: ToolSearchSummary | None = None,
    ) -> SandboxChildCall:
        """Record an inner tool call dispatched inside the owning ``SandboxCellItem``."""
        call_id = call_id or self._next_id("ptc-call")
        clean_tool = sanitize_display_text(tool_name, preserve_newlines=False)
        clean_server = (
            sanitize_display_text(server_name, preserve_newlines=False) if server_name else None
        )

        enriched_args = self._enrich_process_args(clean_tool, args)
        self._maybe_record_touched_file(clean_tool, enriched_args)
        if call_id in self._child_calls_by_id:
            cell_existing, existing = self._child_calls_by_id[call_id]
            if search is not None:
                existing.search = search
            if clean_server and not existing.server_name:
                existing.server_name = clean_server
            if enriched_args and not existing.args:
                existing.args = dict(enriched_args)
                verb, subject = _infer_tool_verb_and_subject(
                    clean_tool, enriched_args, existing.server_name
                )
                existing.verb = verb
                existing.subject = sanitize_display_text(subject, preserve_newlines=False)
                for b in cell_existing.batches:
                    if existing in b.calls:
                        _recompute_batch_summary(b)
                        break
                if cell_existing.state == "executing" and self.store.world.phase == "running":
                    self._refresh_sandbox_running_detail(cell_existing)
                    return existing
            self.store.notify()
            return existing

        resolved_parent = parent_tool_use_id
        if resolved_parent is None:
            outer = outer_tool_call_id(call_id)
            if outer != call_id:
                resolved_parent = outer

        cell = self._active_sandbox_cell(resolved_parent)
        if cell is None:
            cell = self.start_sandbox_cell(
                resolved_parent,
                code="",
                agent_name=self.store.world.agent_name,
            )

        verb, subject = _infer_tool_verb_and_subject(clean_tool, enriched_args, clean_server)
        clean_subject = sanitize_display_text(subject, preserve_newlines=False)
        call = SandboxChildCall(
            call_id=call_id,
            cell_item_id=cell.item_id,
            tool_name=clean_tool,
            server_name=clean_server,
            verb=verb,
            subject=clean_subject,
            search=search,
            args=dict(enriched_args or {}),
            state="running",
        )

        # Group concurrent overlapping calls or consecutive calls to same (server_name, tool_name)
        batch: SandboxChildBatch | None = None
        if cell.batches:
            last_batch = cell.batches[-1]
            if last_batch.calls:
                ref = last_batch.calls[0]
                if ref.server_name == clean_server and ref.tool_name == clean_tool:
                    batch = last_batch

        if batch is None:
            batch = SandboxChildBatch(batch_index=len(cell.batches))
            cell.batches.append(batch)

        call.batch_index = batch.batch_index
        batch.calls.append(call)
        cell.calls.append(call)
        _recompute_batch_summary(batch)
        self._child_calls_by_id[call_id] = (cell, call)

        self._refresh_sandbox_running_detail(cell)
        return call

    def bind_shell_runtime(self, runtime: object | None) -> None:
        """Local process handles are valid only for the lifetime of one runtime."""
        if self._shell_runtime is runtime:
            return
        if self._shell_runtime is not None:
            self._process_commands.clear()
            world = self.store.world
            if any(task.kind == "shell_process" for task in world.background_tasks.values()):
                world.background_tasks = {
                    key: task
                    for key, task in world.background_tasks.items()
                    if task.kind != "shell_process"
                }
                self.store.notify()
        self._shell_runtime = runtime

    def update_shell_process_task(
        self,
        process_id: str,
        *,
        state: Literal["running", "exited"],
        command: str | None = None,
        elapsed_s: float | None = None,
        output_bytes: int | None = None,
        notify: bool = True,
    ) -> bool:
        """Apply a partial process update without resetting telemetry absent from the event."""
        pid = process_id.strip()
        tasks = self.store.world.background_tasks
        previous = tasks.get(pid)
        if previous is not None and previous.kind != "shell_process":
            return False
        if state == "exited":
            self.shell_exit_revision += 1
            if tasks.pop(pid, None) is None:
                return False
        else:
            progress = previous.progress_text if previous else ""
            if output_bytes is not None:
                if output_bytes >= 1024:
                    progress = f"{output_bytes // 1024}KB"
                else:
                    progress = f"{output_bytes}B" if output_bytes > 0 else ""
            label = previous.label if previous else pid
            if command:
                label = sanitize_display_text(
                    _preview_shell_command_line(command, max_len=96), preserve_newlines=False
                )
            if elapsed_s is None:
                elapsed_s = previous.elapsed_s if previous else 0.0
            task = BackgroundTaskSnapshot(
                task_id=pid,
                kind="shell_process",
                label=label or pid,
                state="running",
                elapsed_s=max(0.0, elapsed_s),
                progress_text=progress,
            )
            if previous == task:
                return False
            tasks[pid] = task
        if notify:
            self.store.notify()
        return True

    def register_process_command(self, process_id: str, command: str) -> None:
        pid = process_id.strip()
        cmd = command.strip()
        if pid and cmd:
            self._process_commands[pid] = cmd

    def get_process_command(self, process_id: str) -> str | None:
        pid = process_id.strip()
        return self._process_commands.get(pid) if pid else None

    def _enrich_process_args(
        self, tool_name: str, args: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if not args:
            return args
        if tool_name.lower() in _PROCESS_LIFECYCLE_TOOLS:
            pid = str(args.get("process_id") or "").strip()
            if pid and pid in self._process_commands and "_origin_command" not in args:
                out = dict(args)
                out["_origin_command"] = self._process_commands[pid]
                return out
        return args

    def _record_process_command_from_pid(
        self, tool_name: str, args: dict[str, Any] | None, pid: str | None
    ) -> None:
        if not pid or tool_name.lower() not in _SHELL_COMMAND_TOOLS:
            return
        cmd = str((args or {}).get("command") or (args or {}).get("cmd") or "").strip()
        if cmd:
            self._process_commands[pid] = cmd

    def _record_process_command_from_text(
        self, tool_name: str, args: dict[str, Any] | None, text: str
    ) -> None:
        if not text or tool_name.lower() not in _SHELL_COMMAND_TOOLS:
            return
        cmd = str((args or {}).get("command") or (args or {}).get("cmd") or "").strip()
        if not cmd:
            return
        for m in _PROCESS_ID_RE.finditer(text):
            self._process_commands[m.group(1)] = cmd

    @staticmethod
    def _format_child_call_detail(call: SandboxChildCall) -> str:
        t = call.tool_name.strip()
        s = call.subject.strip()
        prefix = f"{call.server_name}.{t}" if call.server_name else t
        if not s or s.casefold() in (t.casefold(), prefix.casefold()):
            return prefix
        if s.casefold().startswith(f"{prefix.casefold()} "):
            rest = s[len(prefix) :].strip()
            return f"{prefix} · {rest}" if rest else prefix
        if s.casefold().startswith(f"{t.casefold()} "):
            rest = s[len(t) :].strip()
            return f"{t} · {rest}" if rest else t
        return f"{t} · {s}"

    def _refresh_sandbox_running_detail(self, cell: SandboxCellItem) -> None:
        running_calls = [c for c in cell.calls if c.state == "running"]
        if not running_calls:
            detail = f"sandbox {cell.cell_number}"
        elif len(running_calls) == 1:
            detail = self._format_child_call_detail(running_calls[0])
        else:
            detail = f"{len(running_calls)} calls running"
        self.set_phase("running", detail=detail)

    def finish_sandbox_child_call(
        self,
        call_id: str,
        *,
        is_error: bool = False,
        cancelled: bool = False,
        duration_ms: float | None = None,
        result_text: str = "",
        error_text: str | None = None,
        process_id: str | None = None,
        expected: SandboxChildCall | None = None,
    ) -> SandboxChildCall | None:
        entry = self._child_calls_by_id.get(call_id)
        # A cancelled transcript can finish or close after a retry reused its IDs.
        if entry is None or (expected is not None and entry[1] is not expected):
            return None
        cell, call = entry
        clean_result = sanitize_display_text(result_text, preserve_newlines=True)
        now = time.monotonic()
        call.ended_at = now
        call.duration_s = (
            duration_ms / 1000.0 if duration_ms is not None else max(0.0, now - call.started_at)
        )
        call.state = "cancelled" if cancelled else ("failed" if is_error else "completed")
        call.progress_current = None
        call.progress_total = None
        call.progress_message = None
        self._record_process_command_from_pid(call.tool_name, call.args, process_id)
        self._record_process_command_from_text(call.tool_name, call.args, clean_result)
        call.full_result = clean_result
        call.result_summary = _first_meaningful_line(clean_result, max_len=72)
        if error_text is not None:
            call.error_text = sanitize_display_text(error_text, preserve_newlines=False)
        elif is_error and clean_result:
            call.error_text = _first_meaningful_line(clean_result, max_len=140)
        if cell.state == "executing" and self.store.world.phase == "running":
            self._refresh_sandbox_running_detail(cell)
        else:
            self.store.notify()
        return call

    def update_tool_progress(
        self,
        call_id: str | None,
        *,
        progress: float | None = None,
        total: float | None = None,
        message: str | None = None,
        terminal: bool = False,
    ) -> bool:
        """Update or clear transient MCP progress on a running tool or sandbox child call."""
        if not call_id:
            return False
        target: SandboxChildCall | ToolRowItem | None = None
        child_entry = self._child_calls_by_id.get(call_id)
        if child_entry is not None:
            target = child_entry[1]
        else:
            target = self._tool_rows_by_id.get(call_id)
        if target is None or target.state not in ("running", "queued"):
            return False

        if terminal:
            if (
                target.progress_current is None
                and target.progress_total is None
                and target.progress_message is None
            ):
                return False
            target.progress_current = None
            target.progress_total = None
            target.progress_message = None
            self.store.notify()
            return True

        clean_msg = (
            sanitize_display_text(message, preserve_newlines=False).strip() if message else ""
        ) or None
        if (
            target.progress_current == progress
            and target.progress_total == total
            and target.progress_message == clean_msg
        ):
            return False
        target.progress_current = progress
        target.progress_total = total
        target.progress_message = clean_msg
        self.store.notify()
        return True

    def _reconcile_ptc_calls(
        self,
        cell: SandboxCellItem,
        ptc_calls: Sequence[Any],
        *,
        transcript: Mapping[str, ChildSnapshot] | None = None,
    ) -> None:
        """Reconcile authoritative ``FAST_AGENT_PTC_CALLS`` ledger entries onto ``cell``."""
        for rec in ptc_calls:
            if not isinstance(rec, dict):
                continue
            cid = str(rec.get("id") or "")
            raw_tname = str(rec.get("tool") or rec.get("function") or "tool")
            raw_srv = rec.get("server")
            srv_name = str(raw_srv) if isinstance(raw_srv, str) and raw_srv else None
            tname = raw_tname
            if srv_name is None and "__" in raw_tname:
                maybe_srv, _, maybe_tool = raw_tname.partition("__")
                if maybe_srv and maybe_tool:
                    srv_name = maybe_srv
                    tname = maybe_tool
            raw_args = rec.get("arguments")
            args_dict = raw_args if isinstance(raw_args, dict) else {}
            rec_status = str(rec.get("status") or "")
            rec_err = rec_status == "raised" or bool(rec.get("is_error"))
            rec_cancelled = rec_status == "cancelled"
            raw_dur = rec.get("duration_ms")
            if raw_dur is None:
                raw_dur = rec.get("timing_ms")
            dur_ms = float(raw_dur) if isinstance(raw_dur, (int, float)) else None

            entry = self._child_calls_by_id.get(cid)
            if entry is not None and entry[0] is cell:
                _, call = entry
                if srv_name and not call.server_name:
                    call.server_name = sanitize_display_text(srv_name, preserve_newlines=False)
                if args_dict and not call.args:
                    call.args = dict(args_dict)
                    verb, subject = _infer_tool_verb_and_subject(
                        call.tool_name or tname, args_dict, call.server_name
                    )
                    call.verb = verb
                    call.subject = sanitize_display_text(subject, preserve_newlines=False)
                if dur_ms is not None and call.duration_s is None:
                    call.duration_s = dur_ms / 1000.0
                if call.state in ("queued", "running"):
                    call.state = (
                        "cancelled" if rec_cancelled else ("failed" if rec_err else "completed")
                    )
            else:
                # Only use this parent’s snapshot when rebuilding from its ledger.
                snapshot = (
                    transcript.get(cid)
                    if transcript and cid and rec_status not in {"raised", "cancelled"}
                    else None
                )
                search = (
                    snapshot.search
                    if snapshot and raw_tname == SEARCH_FUNCTION_NAME and not srv_name
                    else None
                )
                synthetic_id = cid
                while not synthetic_id or synthetic_id in self._child_calls_by_id:
                    synthetic_id = self._next_id("ptc-call")
                self.start_sandbox_child_call(
                    synthetic_id,
                    tname,
                    args_dict,
                    server_name=srv_name,
                    parent_tool_use_id=cell.tool_use_id,
                    search=search,
                )
                result_text = snapshot.text if snapshot else ""
                self.finish_sandbox_child_call(
                    synthetic_id,
                    is_error=rec_err,
                    cancelled=rec_cancelled,
                    duration_ms=dur_ms,
                    result_text=result_text,
                )
                if search is not None and not rec_err and not rec_cancelled:
                    self.record_typed_tool_search_hits(search, result_text)

        for batch in cell.batches:
            _recompute_batch_summary(batch)

    def finish_sandbox_cell(
        self,
        tool_use_id: str | None,
        *,
        result_text: str,
        is_error: bool = False,
        cancelled: bool = False,
        duration_ms: float | None = None,
        ptc_calls: Sequence[Any] | None = None,
        transcript: Mapping[str, ChildSnapshot] | None = None,
        sections: list[str] | None = None,
        hide_output: bool = False,
    ) -> SandboxCellItem | None:
        cell = self._active_sandbox_cell(tool_use_id)
        if cell is None:
            return None

        if hide_output:
            result_text = ""
            sections = transcript = None
            # Children can finish before the parent's display policy arrives.
            for child in cell.calls:
                child.full_result = child.result_summary = ""
                child.error_text = child.progress_message = None
                child.search = None
        clean_result = sanitize_display_text(result_text, preserve_newlines=True)
        now = time.monotonic()
        cell.ended_at = now

        if ptc_calls:
            self._reconcile_ptc_calls(cell, ptc_calls, transcript=transcript)

        shell_children = [
            c
            for c in cell.calls
            if c.tool_name.lower() in ("shell", "bash", "execute", "run_command", "run_shell")
        ]
        if len(shell_children) == 1:
            self._record_process_command_from_text(
                shell_children[0].tool_name, shell_children[0].args, clean_result
            )
        for m in _PROCESS_SUMMARY_LINE_RE.finditer(clean_result):
            pid_m, summary_cmd = m.group(1), m.group(2)
            existing_cmd = self._process_commands.get(pid_m, "")
            if not existing_cmd or existing_cmd.endswith("…"):
                self.register_process_command(pid_m, summary_cmd)
        parsed = _parse_monty_output(clean_result, is_error=is_error, sections=sections)
        failed = is_error or parsed["header_failed"]
        cell.state = "cancelled" if cancelled else ("failed" if failed else "completed")

        # Provider IDs identify in-flight work, not permanent transcript rows.
        # Subsequent requests can reuse both the outer ID and its nested IDs.
        if cell.tool_use_id:
            self._sandbox_by_tool_use_id.pop(cell.tool_use_id, None)
        # Seal any child calls still stuck in running/queued state
        child_terminal: Literal["cancelled", "failed", "completed"] = (
            "cancelled" if cancelled else ("failed" if failed else "completed")
        )
        for child in cell.calls:
            self._child_calls_by_id.pop(child.call_id, None)
            if child.state in ("queued", "running"):
                child.state = child_terminal
                child.ended_at = now
                if child.duration_s is None:
                    child.duration_s = max(0.0, now - child.started_at)

        if duration_ms is not None:
            cell.duration_s = duration_ms / 1000.0
        elif parsed["header_duration_s"] is not None:
            cell.duration_s = parsed["header_duration_s"]
        else:
            cell.duration_s = max(0.0, now - cell.started_at)

        cell.stdout_text = parsed["stdout_text"]
        cell.stdout_line_count = parsed["stdout_line_count"]
        cell.return_text = parsed["return_text"]
        cell.return_preview = parsed["return_preview"]
        cell.error_headline = parsed["error_headline"]
        cell.error_traceback = parsed["error_traceback"]
        cell.error_line_no = parsed["error_line_no"]

        if cell.state == "failed" and self.tools_expand == "failures":
            cell.expanded = True
            cell.auto_expanded_reason = "failure"
        elif self.tools_expand == "always":
            cell.expanded = True

        self._sandbox_code_decoders.pop(cell.item_id, None)
        if not self._has_running_operations() and self.store.world.phase == "running":
            self.set_phase("sending")
        else:
            self.store.notify()
        return cell

    # ------------------------------------------------------------------
    # Standalone Tools (non-PTC)
    # ------------------------------------------------------------------

    def _resolve_preview_cwd(self) -> Path | None:
        raw_cwd = self.store.world.exec_cwd
        if raw_cwd:
            candidate = Path(raw_cwd)
            if candidate.is_dir():
                return candidate
        try:
            return Path.cwd()
        except OSError:
            return None

    def _get_or_create_subagent_group(
        self,
        turn: TurnRecord,
        *,
        agent_name: str,
    ) -> SubagentGroupItem:
        if turn.items and isinstance(turn.items[-1], SubagentGroupItem):
            return turn.items[-1]
        group = SubagentGroupItem(
            item_id=self._next_id("subagents"),
            turn_id=turn.turn_id,
            agent_name=agent_name,
        )
        self.store.register_item(turn, group)
        return group

    def start_provider_tool(
        self,
        name: str,
        *,
        tool_use_id: str | None,
        agent_name: str,
        replay: bool = False,
        before: TranscriptItem | None = None,
    ) -> ToolRowItem:
        """Hosted calls never run local file previews or group as local read operations."""
        if not replay:
            self.seal_reasoning()
            self._seal_active_prose()
        turn = self._ensure_active_turn(agent_name=agent_name)
        name = sanitize_display_text(name, preserve_newlines=False)
        row = ToolRowItem(
            item_id=self._next_id("tool"),
            turn_id=turn.turn_id,
            tool_use_id=tool_use_id,
            agent_name=agent_name,
            tool_name=name,
            verb="search" if name == "web_search" else "fetch" if name == "web_fetch" else "call",
            subject=name,
            provider_hosted=True,
            state="completed" if replay else "running",
        )
        self.store.register_item(turn, row, before=before)
        if not replay:
            if tool_use_id:
                self._tool_rows_by_id[tool_use_id] = row
            self.set_phase("running", detail=name)
        return row

    def record_provider_tools(
        self,
        message: PromptMessageExtended,
        *,
        agent_name: str,
        streamed: Mapping[str, ToolRowItem] | None = None,
    ) -> None:
        """Reconcile provider metadata with this response's live steps, or replay them."""
        calls = provider_tool_uses(message)
        if not calls and not streamed:
            return
        unmatched = dict(streamed or {})
        turn = self._ensure_active_turn(agent_name=agent_name)
        tail = turn.items[-1] if turn.items else None
        before: TranscriptItem | None = (
            tail if isinstance(tail, AssistantProseItem) and tail.streaming else None
        )
        matched = []
        for call in calls:
            key = call.tool_use_id
            if not key:
                # Some providers record the call order but omit ids from history.
                key = next((k for k, v in unmatched.items() if v.tool_name == call.name), None)
            matched.append((call, unmatched.pop(key, None) if key else None))

        # Insert unstreamed calls before the next known step or the final answer.
        for call, row in reversed(matched):
            if row is None:
                row = self.start_provider_tool(
                    call.name,
                    tool_use_id=call.tool_use_id,
                    agent_name=agent_name,
                    replay=True,
                    before=before,
                )
            elif row.state == "running":
                self.finish_tool_call(row.tool_use_id)
            before = row
            row.tool_name = row.subject = sanitize_display_text(call.name, preserve_newlines=False)
            if call.status in ("failed", "cancelled"):
                row.state = call.status
            if row.verb in ("search", "fetch"):
                detail = call.arguments.get("query") or call.arguments.get("url")
                if isinstance(detail, str):
                    row.result_text = sanitize_display_text(detail)
            else:
                row.args = call.arguments
                if call.result is not None:
                    projection = project_tool_result_for_live(call.result)
                    row.result_text = sanitize_display_text(projection.text)
                    row.result_preview = projection.result_preview
                    row.result_summary = _first_meaningful_line(row.result_text, max_len=72)
                    if row.state == "failed":
                        row.error_text = row.result_summary or None
        for row in unmatched.values():
            if row.state == "running":
                self.finish_tool_call(row.tool_use_id)
        self.store.notify()

    def start_tool_call(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        tool_use_id: str | None = None,
        agent_name: str = "agent",
        server_name: str | None = None,
        source_label: str | None = None,
        skybridge_uri: str | None = None,
        skybridge_title: str | None = None,
        from_history: bool = False,
        search: ToolSearchSummary | None = None,
    ) -> ToolRowItem | None:
        """Record a standalone tool call; PTC inner calls route to the active ``SandboxCellItem``."""
        if source_label == "PTC":
            self.start_sandbox_child_call(
                tool_use_id, tool_name, args, server_name=server_name, search=search
            )
            return None

        self.seal_reasoning()
        self._seal_active_prose()
        turn = self._ensure_active_turn(agent_name=agent_name)
        tool_name = sanitize_display_text(tool_name, preserve_newlines=False)
        server_name = (
            sanitize_display_text(server_name, preserve_newlines=False) if server_name else None
        )
        enriched_args = self._enrich_process_args(tool_name, args)
        self._maybe_record_touched_file(tool_name, enriched_args)
        verb, raw_subject = _infer_tool_verb_and_subject(tool_name, enriched_args, server_name)
        subject = sanitize_display_text(raw_subject, preserve_newlines=False)

        # Top-level subagent/delegate tool calls group into SubagentGroupItem
        lower_tool = tool_name.lower()
        if verb == "delegate" and ("subagent" in lower_tool or "delegate" in lower_tool):
            group = self._get_or_create_subagent_group(turn, agent_name=agent_name)
            args_map = enriched_args or {}
            row_key = tool_use_id or self._next_id("subagent-row")
            raw_label = str(
                args_map.get("label")
                or args_map.get("agent")
                or args_map.get("name")
                or args_map.get("target")
                or subject
                or tool_name
            )
            label = sanitize_display_text(raw_label, preserve_newlines=False)
            raw_child = str(args_map.get("agent") or args_map.get("name") or label)
            child_agent = sanitize_display_text(raw_child, preserve_newlines=False)
            raw_model = args_map.get("model")
            model_val = str(raw_model) if isinstance(raw_model, str) and raw_model.strip() else None
            sub_row = SubagentRow(
                row_id=row_key,
                parent_tool_use_id=tool_use_id,
                label=label,
                child_agent=child_agent,
                model=model_val,
                state="running",
            )
            group.rows[row_key] = sub_row
            self._subagent_rows_by_id[row_key] = (group, sub_row)
            if tool_use_id:
                self._subagent_rows_by_tool_use_id[tool_use_id] = (group, sub_row)
            self.set_phase("running", detail=f"delegate {label}")
            return None

        from fast_agent.ui.tool_previews import build_tool_args_preview

        preview = build_tool_args_preview(
            tool_name,
            enriched_args,
            server_name=server_name,
            cwd=self._resolve_preview_cwd(),
            read_existing_files=not from_history,
        )
        file_edit = preview.file_edit
        if file_edit is not None and file_edit.kind == "patch" and file_edit.paths:
            if len(file_edit.paths) == 1:
                subject = sanitize_display_text(file_edit.paths[0], preserve_newlines=False)
            else:
                subject = f"{len(file_edit.paths)} files"

        # Group consecutive read-only calls to the same (server_name, tool_name)
        if verb in ("read", "search") and turn.items and isinstance(turn.items[-1], ToolRowItem):
            prev = turn.items[-1]
            if (
                not prev.provider_hosted
                and search is None
                and prev.search is None
                and prev.tool_name == tool_name
                and prev.server_name == server_name
                and prev.verb == verb
                and prev.state == "completed"
            ):
                if not prev.grouped_subjects:
                    prev.grouped_subjects.append(prev.subject)
                prev.grouped_subjects.append(subject)
                prev.state = "running"
                if tool_use_id:
                    self._tool_rows_by_id[tool_use_id] = prev
                self.set_phase("running", detail=f"{verb} {subject}")
                return prev

        row = ToolRowItem(
            item_id=self._next_id("tool"),
            turn_id=turn.turn_id,
            tool_use_id=tool_use_id,
            agent_name=agent_name,
            tool_name=tool_name,
            server_name=server_name,
            verb=verb,
            search=search,
            subject=subject,
            args=dict(enriched_args or {}),
            state="running",
            skybridge_uri=skybridge_uri,
            skybridge_title=skybridge_title,
            file_edit=file_edit,
        )
        self.store.register_item(turn, row)
        if tool_use_id:
            self._tool_rows_by_id[tool_use_id] = row
        self.set_phase("running", detail=f"{verb} {subject}")
        return row

    def finish_tool_call(
        self,
        tool_use_id: str | None = None,
        *,
        tool_name: str | None = None,
        result_text: str = "",
        is_error: bool = False,
        cancelled: bool = False,
        duration_ms: float | None = None,
        source_label: str | None = None,
        skybridge_uri: str | None = None,
        skybridge_title: str | None = None,
        result_preview: ToolResultSummary | None = None,
        anchor_line: int | None = None,
        hide_output: bool = False,
        exit_code: int | None = None,
        process_id: str | None = None,
        process_status: str | None = None,
        subagent_meta: Mapping[str, Any] | None = None,
    ) -> ToolRowItem | None:
        if source_label == "PTC":
            if tool_use_id:
                self.finish_sandbox_child_call(
                    tool_use_id,
                    is_error=is_error,
                    cancelled=cancelled,
                    duration_ms=duration_ms,
                    result_text="" if hide_output else result_text,
                    process_id=process_id,
                )
            return None

        sub_lookup_id: str | None = None
        if tool_use_id and tool_use_id in self._subagent_rows_by_tool_use_id:
            sub_lookup_id = tool_use_id
        elif isinstance(subagent_meta, Mapping):
            parent_id = subagent_meta.get("parent_tool_call_id")
            if isinstance(parent_id, str) and parent_id in self._subagent_rows_by_tool_use_id:
                sub_lookup_id = parent_id

        if sub_lookup_id is not None:
            _group, sub_row = self._subagent_rows_by_tool_use_id[sub_lookup_id]
            if isinstance(subagent_meta, Mapping):
                child_sid = subagent_meta.get("child_session_id")
                if isinstance(child_sid, str) and child_sid.strip():
                    sub_row.child_session_id = child_sid.strip()
                model_spec = subagent_meta.get("model_spec")
                if isinstance(model_spec, str) and model_spec.strip() and not sub_row.model:
                    sub_row.model = model_spec.strip()
                turn_count = subagent_meta.get("turn_count")
                if (
                    isinstance(turn_count, int)
                    and not isinstance(turn_count, bool)
                    and turn_count > 0
                    and not sub_row.turn
                ):
                    sub_row.turn = turn_count
                meta_label = subagent_meta.get("label") or subagent_meta.get("alias")
                if isinstance(meta_label, str) and meta_label.strip():
                    if (
                        not sub_row.label
                        or sub_row.label == sub_row.row_id
                        or sub_row.label.strip().lower() in {"subagent", "delegate"}
                    ):
                        sub_row.label = sanitize_display_text(meta_label, preserve_newlines=False)
            if sub_row.ended_at is None:
                sub_row.ended_at = time.monotonic()
            if cancelled:
                sub_row.state = "cancelled"
            elif is_error:
                sub_row.state = "failed"
            elif sub_row.state == "running":
                sub_row.state = "done"
            clean_res = (
                "" if hide_output else sanitize_display_text(result_text, preserve_newlines=True)
            )
            if not sub_row.result_line and clean_res:
                sub_row.result_line = _first_meaningful_line(clean_res, max_len=160)
            if not self._has_running_operations() and self.store.world.phase == "running":
                self.set_phase("sending")
            else:
                self.store.notify()
            return None

        row: ToolRowItem | None = None
        if tool_use_id and tool_use_id in self._tool_rows_by_id:
            row = self._tool_rows_by_id[tool_use_id]
        else:
            turn = self.store.active_turn
            if turn is not None:
                for item in reversed(turn.items):
                    if isinstance(item, ToolRowItem) and (
                        tool_name is None or item.tool_name == tool_name
                    ):
                        row = item
                        break
        if row is None:
            return None

        self._record_process_command_from_pid(row.tool_name, row.args, process_id)
        if hide_output:
            clean_result = ""
            result_preview = None
        else:
            clean_result = sanitize_display_text(result_text, preserve_newlines=True)
            self._record_process_command_from_text(row.tool_name, row.args, clean_result)

        shell_exit_code: int | None = exit_code if isinstance(exit_code, int) else None
        if row.tool_name.lower() in _SHELL_COMMAND_TOOLS:
            cleaned_completed, parsed_exit = (
                ("", None) if hide_output else _clean_completed_shell_output(clean_result)
            )
            is_bg_running = process_status == "running" or (
                not hide_output
                and parsed_exit is None
                and bool(_SHELL_STATUS_RUNNING_RE.search(clean_result))
            )
            if is_bg_running:
                row.verb = "start"
                bg_pid = process_id
                if not bg_pid and not hide_output:
                    pid_match = _PROCESS_ID_RE.search(clean_result)
                    if pid_match:
                        bg_pid = pid_match.group(1)
                if bg_pid:
                    row.args["_bg_process_id"] = bg_pid
                    self._record_process_command_from_pid(row.tool_name, row.args, bg_pid)
                if not hide_output:
                    clean_result = _strip_bg_shell_boilerplate(clean_result)
            else:
                if not hide_output:
                    clean_result = cleaned_completed
                if parsed_exit is not None:
                    shell_exit_code = parsed_exit
                if shell_exit_code is not None and shell_exit_code != 0:
                    is_error = True
        elif shell_exit_code is not None and shell_exit_code != 0:
            is_error = True

        now = time.monotonic()
        row.ended_at = now
        row.duration_s = (
            duration_ms / 1000.0 if duration_ms is not None else max(0.0, now - row.started_at)
        )
        row.state = "cancelled" if cancelled else ("failed" if is_error else "completed")
        row.progress_current = None
        row.progress_total = None
        row.progress_message = None
        row.result_text = clean_result
        row.result_summary = _first_meaningful_line(clean_result, max_len=72)
        if result_preview is not None:
            row.result_preview = result_preview
        elif hide_output:
            row.result_preview = None
        if anchor_line is not None:
            row.anchor_line = anchor_line
        if shell_exit_code is not None and shell_exit_code != 0:
            row.error_text = f"exit {shell_exit_code}"
        elif is_error and clean_result and not hide_output:
            row.error_text = _first_meaningful_line(clean_result, max_len=160)

        if skybridge_uri:
            row.skybridge_uri = skybridge_uri
            row.skybridge_title = skybridge_title
        elif not row.skybridge_uri and result_text:
            ui_match = _SKYBRIDGE_URI_RE.search(result_text)
            if ui_match:
                row.skybridge_uri = ui_match.group(0)

        if row.state == "failed" and self.tools_expand == "failures":
            row.expanded = True
        elif self.tools_expand == "always":
            row.expanded = True

        # Standalone tools can report a result after cancellation.
        active = self.store.active_turn
        if active is None or active.turn_id != row.turn_id:
            for owner in reversed(self.store.turns):
                if owner.turn_id == row.turn_id:
                    owner.sealed_revision += 1
                    break

        if not self._has_running_operations() and self.store.world.phase == "running":
            self.set_phase("sending")
        else:
            self.store.notify()
        return row

    def set_tool_anchor_line(self, item_id: str, anchor_line: int | None) -> None:
        """Attach a verified 1-based anchor line to an existing ``ToolRowItem``."""
        item = self.store.get_item(item_id)
        if isinstance(item, ToolRowItem) and item.anchor_line != anchor_line:
            item.anchor_line = anchor_line
            self.store.notify()

    def upsert_subagent_progress(self, event: ProgressEvent) -> SubagentRow:
        """Update or create a ``SubagentRow`` from a ``subagent_monitor`` progress event."""
        from fast_agent.event_progress import ProgressAction

        inst_key = event.instance_name or event.correlation_id or self._next_id("subagent-row")
        corr_id = event.correlation_id
        existing: tuple[SubagentGroupItem, SubagentRow] | None = None
        if inst_key in self._subagent_rows_by_id:
            existing = self._subagent_rows_by_id[inst_key]
        elif corr_id and corr_id in self._subagent_rows_by_tool_use_id:
            existing = self._subagent_rows_by_tool_use_id[corr_id]

        if existing is not None:
            group, sub_row = existing
            if event.instance_name and sub_row.row_id != event.instance_name:
                old_key = sub_row.row_id
                sub_row.row_id = event.instance_name
                if old_key in group.rows and event.instance_name not in group.rows:
                    group.rows[event.instance_name] = group.rows.pop(old_key)
                self._subagent_rows_by_id[event.instance_name] = (group, sub_row)
            if corr_id and corr_id not in self._subagent_rows_by_tool_use_id:
                self._subagent_rows_by_tool_use_id[corr_id] = (group, sub_row)
        else:
            turn = self._ensure_active_turn(agent_name=self.store.world.agent_name)
            group = self._get_or_create_subagent_group(
                turn,
                agent_name=self.store.world.agent_name,
            )
            sub_row = SubagentRow(
                row_id=inst_key,
                parent_tool_use_id=corr_id,
                label=sanitize_display_text(event.target or inst_key, preserve_newlines=False),
                child_agent=sanitize_display_text(
                    event.agent_name or event.target or inst_key,
                    preserve_newlines=False,
                ),
            )
            group.rows[inst_key] = sub_row
            self._subagent_rows_by_id[inst_key] = (group, sub_row)
            if corr_id:
                self._subagent_rows_by_tool_use_id[corr_id] = (group, sub_row)

        if event.target:
            sub_row.label = sanitize_display_text(event.target, preserve_newlines=False)
        if event.agent_name:
            sub_row.child_agent = sanitize_display_text(event.agent_name, preserve_newlines=False)
        if event.activity:
            sub_row.activity = sanitize_display_text(event.activity, preserve_newlines=False)

        failed_states = {"failed", "error", "timeout", "timed_out"}
        cancelled_states = {"cancelled", "canceled"}
        done_states = {"done", "completed", "finished"}
        lifecycle_terminal = {"done", "failed", "cancelled"}

        def _map_terminal_state(raw: str) -> Literal["done", "failed", "cancelled"] | None:
            low = raw.strip().lower()
            if low in failed_states:
                return "failed"
            if low in cancelled_states:
                return "cancelled"
            if low in done_states:
                return "done"
            return None

        snap = event.subagent_monitor
        if snap is not None:
            if snap.model is not None:
                sub_row.model = snap.model
            if snap.state:
                mapped_state = _map_terminal_state(snap.state)
                if mapped_state is not None:
                    sub_row.state = mapped_state
                else:
                    if not event.activity:
                        sub_row.activity = sanitize_display_text(
                            snap.state, preserve_newlines=False
                        )
                    if sub_row.state not in lifecycle_terminal:
                        sub_row.state = "running"
            sub_row.turn = snap.turn
            sub_row.context_pct = snap.context_percentage
            sub_row.input_tokens = snap.input_tokens
            sub_row.cache_pct = snap.cache_percentage
            sub_row.output_tokens = snap.output_tokens
            sub_row.output_estimated = snap.output_estimated

        if event.action in (
            ProgressAction.READY,
            ProgressAction.FINISHED,
            ProgressAction.FATAL_ERROR,
        ):
            details_lower = (event.details or "").strip().lower()
            if event.action == ProgressAction.FATAL_ERROR or details_lower in failed_states:
                sub_row.state = "failed"
            elif details_lower in cancelled_states:
                sub_row.state = "cancelled"
            elif sub_row.state not in lifecycle_terminal:
                sub_row.state = "done"
            if sub_row.ended_at is None:
                sub_row.ended_at = time.monotonic()
        elif sub_row.state in lifecycle_terminal and sub_row.ended_at is None:
            sub_row.ended_at = time.monotonic()

        self.store.notify()
        return sub_row

    def attach_subagent_receipt(
        self,
        *,
        label: str | None = None,
        child_session_id: str | None = None,
        result_line: str = "",
        parent_tool_use_id: str | None = None,
    ) -> bool:
        """Fold a subagent's session receipt and summary line onto its ``SubagentRow``."""
        clean_result = (
            sanitize_display_text(result_line, preserve_newlines=False) if result_line else ""
        )
        matched_row: SubagentRow | None = None
        fallback_row: SubagentRow | None = None

        if parent_tool_use_id and parent_tool_use_id in self._subagent_rows_by_tool_use_id:
            _group, matched_row = self._subagent_rows_by_tool_use_id[parent_tool_use_id]

        if matched_row is None:
            candidate_turns: list[TurnRecord] = []
            active = self.store.active_turn
            if active is not None:
                candidate_turns.append(active)
            elif self.store.turns:
                candidate_turns.append(self.store.turns[-1])

            clean_label = (label or "").strip().lower()
            for turn in candidate_turns:
                for item in reversed(turn.items):
                    if not isinstance(item, SubagentGroupItem):
                        continue
                    rows = list(item.rows.values())
                    if clean_label:
                        for row in reversed(rows):
                            child_lower = row.child_agent.strip().lower()
                            if (
                                row.label.strip().lower() == clean_label
                                or child_lower == clean_label
                                or child_lower.endswith(f"[{clean_label}]")
                            ):
                                matched_row = row
                                break
                    if matched_row is not None:
                        break
                    if fallback_row is None and not clean_label and len(rows) == 1:
                        fallback_row = rows[0]
                if matched_row is not None:
                    break

        target = matched_row or fallback_row
        if target is None:
            return False
        if child_session_id:
            target.child_session_id = child_session_id.strip()
        if clean_result:
            target.result_line = clean_result
        if target.ended_at is None:
            target.ended_at = time.monotonic()
        if target.state == "running":
            target.state = "done"
        self.store.notify()
        return True

    def attach_assistant_footer_chips(
        self,
        chips: Sequence[str],
        *,
        agent_name: str | None = None,
    ) -> bool:
        """Attach typed footer chips onto the latest ``AssistantProseItem`` of the active/last turn."""
        _ = agent_name
        clean_chips = [
            sanitize_display_text(str(c), preserve_newlines=False).strip()
            for c in chips
            if str(c).strip()
        ]
        if not clean_chips:
            return False
        turn = self.store.active_turn or (self.store.turns[-1] if self.store.turns else None)
        if turn is None:
            return False
        for item in reversed(turn.items):
            if isinstance(item, AssistantProseItem) and item.rich_text is None:
                merged = list(item.footer_chips)
                changed = False
                for chip in clean_chips:
                    if chip not in merged:
                        merged.append(chip)
                        changed = True
                if changed:
                    item.footer_chips = merged
                    if turn.ended_at is not None:
                        turn.sealed_revision += 1
                    self.store.notify()
                return True
        return False

    def _has_running_operations(self) -> bool:
        turn = self.store.active_turn
        if turn is None:
            return False
        for it in turn.items:
            if isinstance(it, SandboxCellItem) and it.state in (
                "streaming_code",
                "executing",
                "waiting_human",
            ):
                return True
            if isinstance(it, ToolRowItem) and it.state == "running":
                return True
            if isinstance(it, SubagentGroupItem) and any(
                r.ended_at is None and r.state == "running" for r in it.rows.values()
            ):
                return True
        return False

    # ------------------------------------------------------------------
    # Assistant Prose
    # ------------------------------------------------------------------

    def append_prose(
        self,
        delta: str,
        *,
        agent_name: str = "agent",
    ) -> AssistantProseItem | None:
        clean_delta = sanitize_display_text(delta, preserve_newlines=True)
        active_turn = self.store.active_turn
        has_active_prose = bool(
            active_turn is not None
            and active_turn.items
            and isinstance(active_turn.items[-1], AssistantProseItem)
            and active_turn.items[-1].streaming
            and active_turn.items[-1].rich_text is None
        )
        if not has_active_prose and not clean_delta.strip():
            return None
        self.seal_reasoning()
        turn = self._ensure_active_turn(agent_name=agent_name)
        item: AssistantProseItem | None = None
        if (
            turn.items
            and isinstance(turn.items[-1], AssistantProseItem)
            and turn.items[-1].streaming
            and turn.items[-1].rich_text is None
        ):
            item = turn.items[-1]
        if item is None:
            item = AssistantProseItem(
                item_id=self._next_id("prose"),
                turn_id=turn.turn_id,
                agent_name=agent_name,
                streaming=True,
                finalized=False,
            )
            self.store.register_item(turn, item)

        item.markdown_text += clean_delta
        self.set_phase("responding")
        return item

    def replace_prose(
        self,
        text: str,
        *,
        agent_name: str = "agent",
    ) -> AssistantProseItem | None:
        """Replace the active streaming prose buffer (handles rollback/snapshot chunks)."""
        self.seal_reasoning()
        clean_text = sanitize_display_text(text, preserve_newlines=True)
        turn = self._ensure_active_turn(agent_name=agent_name)
        item: AssistantProseItem | None = None
        if (
            turn.items
            and isinstance(turn.items[-1], AssistantProseItem)
            and turn.items[-1].streaming
        ):
            item = turn.items[-1]
        if item is None:
            if not clean_text:
                return None
            item = AssistantProseItem(
                item_id=self._next_id("prose"),
                turn_id=turn.turn_id,
                agent_name=agent_name,
                streaming=True,
                finalized=False,
            )
            self.store.register_item(turn, item)

        item.markdown_text = clean_text
        self.set_phase("responding")
        return item

    def finalize_prose(
        self,
        full_text: str | None = None,
        *,
        agent_name: str = "agent",
        footer_chips: Sequence[str] | None = None,
        streamed_prose_ids: set[str] | None = None,
    ) -> AssistantProseItem | None:
        clean_full = (
            sanitize_display_text(full_text, preserve_newlines=True)
            if full_text is not None
            else None
        )
        turn = self.store.active_turn
        if turn is None:
            if not clean_full or not clean_full.strip():
                return None
            turn = self._ensure_active_turn(agent_name=agent_name)

        if streamed_prose_ids is not None:
            # A streamed sandbox can seal prose before its own response finishes.
            # Preserve the original positions, even across multiple tool rows.
            hop_prose = [
                item
                for item in turn.items
                if isinstance(item, AssistantProseItem) and item.item_id in streamed_prose_ids
            ]
        else:
            last_tool_idx = -1
            for idx, candidate in enumerate(turn.items):
                # A hosted tool can divide the streamed prose within one model response.
                # Its final text may contain both the preamble and the answer.
                if isinstance(candidate, ToolRowItem) and candidate.provider_hosted:
                    continue
                if isinstance(candidate, (SandboxCellItem, ToolRowItem, SubagentGroupItem)):
                    last_tool_idx = idx
            hop_prose = [
                candidate
                for candidate in turn.items[last_tool_idx + 1 :]
                if isinstance(candidate, AssistantProseItem) and candidate.rich_text is None
            ]

        if not hop_prose:
            if not clean_full or not clean_full.strip():
                return None
            item = AssistantProseItem(
                item_id=self._next_id("prose"),
                turn_id=turn.turn_id,
                agent_name=agent_name,
                markdown_text=clean_full,
                streaming=False,
                finalized=True,
            )
            self.store.register_item(turn, item)
            targets = [item]
        elif len(hop_prose) == 1:
            item = hop_prose[0]
            if clean_full is not None:
                item.markdown_text = clean_full
            targets = [item]
        else:
            targets = hop_prose

        last_valid: AssistantProseItem | None = None
        for target in targets:
            cleaned_md = self._extract_markdown_local_images(
                target.markdown_text, agent_name=agent_name
            )
            if cleaned_md != target.markdown_text:
                target.markdown_text = cleaned_md
            if not target.markdown_text.strip():
                self.store.remove_item(turn, target)
                continue
            target.code_fences = _extract_code_fences(target.markdown_text)
            target.streaming = False
            target.finalized = True
            last_valid = target

        if last_valid is not None and footer_chips:
            cleaned_chips = [
                sanitize_display_text(str(chip), preserve_newlines=False).strip()
                for chip in footer_chips
                if str(chip).strip()
            ]
            if cleaned_chips:
                last_valid.footer_chips = cleaned_chips

        self.store.notify()
        return last_valid

    def add_rich_block(
        self,
        text: Text,
        *,
        agent_name: str = "agent",
        copyable: bool = False,
    ) -> AssistantProseItem | None:
        """Append a pre-styled Rich ``Text`` block (e.g. plugin output or citations) at column 0."""
        last_item = None
        for block, source_count in split_citation_blocks(text):
            item = self._append_rich_block(
                block, agent_name=agent_name, copyable=copyable, source_count=source_count
            )
            if item is not None:
                last_item = item
        if last_item is not None:
            self.store.notify()
        return last_item

    def _append_rich_block(
        self, text: Text, *, agent_name: str, copyable: bool, source_count: int
    ) -> AssistantProseItem | None:
        sanitized = sanitize_rich_text_ansi16(text)
        plain = sanitized.plain.strip("\n")
        if not plain.strip():
            return None
        # Trim leading/trailing blank lines while preserving internal spans
        if sanitized.plain != plain:
            lead = len(sanitized.plain) - len(sanitized.plain.lstrip("\n"))
            end = lead + len(plain)
            sanitized = sanitized[lead:end]
        turn = self._ensure_active_turn(agent_name=agent_name)
        item = AssistantProseItem(
            item_id=self._next_id("prose"),
            turn_id=turn.turn_id,
            agent_name=agent_name,
            markdown_text=plain,
            streaming=False,
            finalized=True,
            rich_text=sanitized,
            copyable=copyable,
            source_count=source_count,
        )
        self.store.register_item(turn, item)
        return item

    def add_plugin_post_turn(
        self,
        text: str,
        *,
        agent_name: str = "agent",
        plugin_name: str = "",
    ) -> PluginPostTurnItem | None:
        """Append a post-turn plugin chrome block (rendered after the turn receipt, not as prose)."""
        clean = text.strip("\n")
        if not clean.strip():
            return None
        turn = self._ensure_active_turn(agent_name=agent_name)
        item = PluginPostTurnItem(
            item_id=self._next_id("plugin"),
            turn_id=turn.turn_id,
            text=clean,
            plugin_name=plugin_name,
        )
        self.store.register_item(turn, item)
        self.store.notify()
        return item

    # ------------------------------------------------------------------
    # Telemetry & Cache-Bust Detection
    # ------------------------------------------------------------------

    def record_provider_attempts(
        self,
        attempts: Sequence[TurnUsage],
        *,
        agent_name: str,
        duration_s: float = 0.0,
        ttft_s: float | None = None,
        tool_names: list[str] | None = None,
    ) -> None:
        """Project live and restored attempts into the same inspector metrics."""
        from fast_agent.llm.pricing import price_turn_usage

        for idx, attempt in enumerate(attempts):
            # Channel timing and tools describe the outward response, not
            # each retry. Do not manufacture latency for earlier attempts.
            final = idx == len(attempts) - 1
            timing = attempt.timing
            elapsed = timing.duration_ms / 1000.0 if timing else (duration_s if final else 0.0)
            ttft = (
                timing.ttft_ms / 1000.0
                if timing and timing.ttft_ms is not None
                else (ttft_s if final else None)
            )
            output = attempt.completion.total or 0
            generation = elapsed - (ttft or 0.0)
            if generation <= 0.02:
                generation = elapsed
            price = price_turn_usage(attempt)
            self.record_hop_metrics(
                agent_name=agent_name,
                provider=_enum_or_str(attempt.provider),
                model=attempt.model,
                duration_s=elapsed,
                ttft_s=ttft,
                output_tok_per_s=output / generation if output and generation > 0 else None,
                input_tokens=attempt.prompt.total or 0,
                cached_input_tokens=attempt.prompt.cache_read or 0,
                cache_write_tokens=attempt.prompt.cache_write or 0,
                output_tokens=output,
                reasoning_tokens=attempt.completion.reasoning or 0,
                cost_usd=price.cost_usd,
                cost_is_approx=price.is_approx,
                service_tier=attempt.service_tier,
                tool_calls_triggered=tool_names if final else None,
            )

    def record_hop_metrics(
        self,
        *,
        agent_name: str = "agent",
        provider: str = "",
        model: str = "",
        stop_reason: str = "",
        duration_s: float = 0.0,
        ttft_s: float | None = None,
        output_tok_per_s: float | None = None,
        input_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        output_tokens: int = 0,
        reasoning_tokens: int = 0,
        cost_usd: float | None = None,
        cost_is_approx: bool = False,
        service_tier: str | None = None,
        tool_calls_triggered: list[str] | None = None,
    ) -> RequestInferenceMetrics:
        turn = self._ensure_active_turn(agent_name=agent_name)
        cache_hit_pct = (cached_input_tokens / input_tokens * 100.0) if input_tokens > 0 else None

        cache_busted = False
        key = (agent_name, model)
        prev = self._last_hop_by_agent_model.get(key)
        if (
            prev is not None
            and prev.input_tokens >= 4000
            and prev.cache_hit_pct is not None
            and prev.cache_hit_pct >= 50.0
            and cache_hit_pct is not None
            and (prev.cache_hit_pct - cache_hit_pct) >= 40.0
        ):
            cache_busted = True

        hop = RequestInferenceMetrics(
            hop_index=len(turn.hops) + 1,
            turn_id=turn.turn_id,
            agent_name=agent_name,
            provider=provider,
            model=model,
            stop_reason=stop_reason,
            duration_s=duration_s,
            ttft_s=ttft_s,
            output_tok_per_s=output_tok_per_s,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_write_tokens=cache_write_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            cache_hit_pct=cache_hit_pct,
            cache_busted=cache_busted,
            cost_usd=cost_usd,
            cost_is_approx=cost_is_approx,
            service_tier=service_tier,
            tool_calls_triggered=list(tool_calls_triggered or ()),
        )
        turn.hops.append(hop)
        self._last_hop_by_agent_model[key] = hop

        world = self.store.world
        world.total_input_tokens += input_tokens
        world.total_cached_tokens += cached_input_tokens
        world.total_output_tokens += output_tokens
        if cost_usd is None:
            world.unpriced_calls += 1
        else:
            world.total_cost_usd += cost_usd
            world.total_cost_is_approx |= cost_is_approx
        if world.total_cost_usd > 0:
            world.total_cost_status = "partial" if world.unpriced_calls else "priced"
        else:
            world.total_cost_status = "unpriced" if world.unpriced_calls else "free"
        if provider:
            world.provider = provider
        normalized_model = _normalize_display_model_name(model)
        if normalized_model:
            world.model = normalized_model
        if service_tier:
            world.service_tier = service_tier

        self.store.notify()
        return hop

    # ------------------------------------------------------------------
    # World sync & History hydration
    # ------------------------------------------------------------------

    def sync_context_usage(self, usage: Any) -> None:
        """Refresh the context gauge without a full session and child-ledger scan."""
        world = self.store.world
        ctx_pct = getattr(usage, "context_usage_percentage", None)
        if ctx_pct is not None:
            world.context_used_pct = float(ctx_pct)
        ctx_win = getattr(usage, "context_window_size", None)
        if ctx_win is not None:
            world.context_window_max = int(ctx_win)
        ctx_used = getattr(usage, "current_context_tokens", None)
        if ctx_used is not None:
            world.context_tokens_used = int(ctx_used)

    def _reset_usage_projection(self) -> None:
        world = self.store.world
        world.total_input_tokens = 0
        world.total_cached_tokens = 0
        world.total_output_tokens = 0
        world.total_cost_usd = 0.0
        world.total_cost_status = "unpriced"
        world.total_cost_is_approx = False
        world.unpriced_calls = 0
        world.worker_totals = ()
        self._last_hop_by_agent_model.clear()

    def _sync_session_usage(
        self,
        agent: Any,
        usage: Any,
        agent_name: str,
        session_manager: Any | None,
    ) -> tuple[HcChildLedgerSnapshot, ...]:
        from fast_agent.llm.turn_summary import session_totals, session_worker_totals
        from fast_agent.session.subagent_runs import collect_hc_child_ledger_snapshots

        children = collect_hc_child_ledger_snapshots(session_manager, parent_agent_name=agent_name)
        subagent_usage = getattr(agent, "subagent_usage_accumulator", None)
        main = [a for a in getattr(usage, "turns", ()) if not a.merged_subagent]
        receipts = (
            entry
            for turn in self.store.turns
            if turn.agent_name == agent_name and not turn.is_command_turn and turn.receipt
            for entry in turn.receipt.delegated
        )
        workers = session_worker_totals(children, getattr(subagent_usage, "turns", ()), receipts)
        session = getattr(session_manager, "current_session", None)
        journal = getattr(session, "journal", None)
        missing = journal.view.missing_usage_count(agent_name) if journal is not None else 0
        price, tokens = session_totals(main, workers, missing_receipts=missing)
        world = self.store.world
        world.total_input_tokens = tokens.input_tokens
        world.total_cached_tokens = tokens.cached_input_tokens
        world.total_output_tokens = tokens.output_tokens
        world.total_cost_usd = price.cost_usd or 0.0
        world.total_cost_status = price.status
        world.total_cost_is_approx = price.is_approx
        world.unpriced_calls = price.unpriced_calls
        world.worker_totals = workers
        return children

    def sync_cache_warmer(self, warmer: Any) -> None:
        """Refresh the idle cache countdown without reconciling session spend."""
        self._project_cache_warmer(warmer)
        self.store.notify()

    def _project_cache_warmer(self, warmer: Any) -> None:
        world = self.store.world
        logger = get_logger(__name__)
        if isinstance(warmer, _CacheWarmerBoundary):
            try:
                st = warmer.status()
                st_state = str(getattr(st, "state", "off") or "off")
                world.cache_warm_state = (
                    st_state if st_state in ("off", "active", "failed") else "off"
                )
                world.cache_warm_lapses_at = getattr(st, "lapses_at", None)
                world.cache_warm_next_ping_at = getattr(st, "next_ping_at", None)
                world.cache_warm_until = getattr(st, "until", None)
                pings = getattr(st, "pings", ()) or ()
                world.cache_warm_pings_total = len(pings)
                world.cache_warm_pings_ok = sum(
                    1 for p in pings if getattr(p, "error", None) is None
                )
                world.cache_warm_last_outcome = (
                    str(getattr(pings[-1], "outcome", "") or "") or None if pings else None
                )
            except Exception:
                logger.debug("Failed to read cache warmer status", exc_info=True)

    def sync_mcp_and_ptc(self, agent: object | None, *, notify: bool = True) -> bool:
        """Replace the agent's inspector projection using only in-memory snapshots."""
        world = self.store.world
        enabled = getattr(agent, "ptc_enabled", False) is True
        store = getattr(agent, "ptc_store", None) if enabled else None
        keys = list(store.keys()) if store is not None else []
        helpers = store.helpers.summaries() if store is not None else ()
        aggregator = getattr(agent, "aggregator", None)
        read_status = getattr(aggregator, "cached_server_status", None)
        servers = {
            name: MCPServerHealth.from_status(name, status)
            for name, status in (read_status().items() if callable(read_status) else ())
        }
        if (enabled, keys, helpers, servers) == (
            world.ptc_enabled,
            world.sandbox_stored_keys,
            world.sandbox_helpers,
            world.mcp_servers,
        ):
            return False

        world.ptc_enabled = enabled
        world.sandbox_stored_keys = keys
        world.sandbox_helpers = helpers
        world.mcp_servers = servers
        if notify:
            self.store.notify()
        return True

    def sync_world_from_provider(
        self,
        prompt_provider: Any,
        current_agent_name: str,
        *,
        session_id: str | None = None,
        session_title: str | None = None,
        session_manager: Any | None = None,
    ) -> tuple[HcChildLedgerSnapshot, ...]:
        """Refresh the live world and return the same child ledgers for turn sealing."""
        if session_manager is not None:
            self._session_manager = session_manager
        elif self._session_manager is not None:
            # Callers such as model/skill commands omit this optional dependency.
            # Read the manager's *current* session, not a cached accounting result.
            current = self._session_manager.current_session
            if session_id is None or session_id == getattr(current, "session_id", None):
                session_manager = self._session_manager
        world = self.store.world
        world.agent_name = current_agent_name
        if session_id is not None:
            world.session_id = session_id
        elif session_manager is not None:
            world.session_id = getattr(session_manager.current_session, "session_id", None)
        if session_manager is not None:
            world.session_format = getattr(session_manager, "format_version", 9)
        elif session_id is not None:
            world.session_format = 9
        if session_title is not None:
            world.session_title = session_title

        logger = get_logger(__name__)

        try:
            names = _resolve_provider_agent_names(prompt_provider)
            if names:
                world.available_agents = names
        except Exception:
            logger.debug("Failed to read available agents from provider", exc_info=True)

        agent: Any = None
        try:
            agent = _resolve_provider_agent(prompt_provider, current_agent_name)
        except Exception:
            logger.debug(
                f"Failed to resolve agent {current_agent_name!r} from provider", exc_info=True
            )
            agent = None

        working_dir: Path | None = None
        try:
            from fast_agent.ui.prompt.shell_context import resolve_shell_working_dir

            working_dir = resolve_shell_working_dir(
                agent_name=current_agent_name,
                agent_provider=prompt_provider,
            )
        except Exception:
            working_dir = None
        if working_dir is None:
            try:
                working_dir = Path(os.getcwd())
            except OSError:
                logger.debug("Failed to resolve current working directory", exc_info=True)
        if working_dir is not None:
            world.exec_cwd = str(working_dir)
            if not world.cwd:
                from fast_agent.utils.path_display import format_parent_current_path

                world.cwd = format_parent_current_path(str(working_dir))
        if not world.version:
            try:
                world.version = pkg_version("fast-agent-mcp")
            except PackageNotFoundError:
                pass

        self.sync_mcp_and_ptc(agent, notify=False)
        if agent is None:
            self.store.notify()
            return ()

        try:
            from fast_agent.core.agent_capabilities import (
                agent_capability_mode_supported,
                resolve_agent_capability_mode,
            )

            world.capability_mode = (
                resolve_agent_capability_mode(agent).value
                if agent_capability_mode_supported(agent)
                else None
            )
        except Exception:
            logger.debug("Failed to resolve agent capability mode", exc_info=True)

        # LLM info & model capabilities
        world.reasoning_levels = ()
        llm: Any = agent.llm if isinstance(agent, _AgentBoundary) else getattr(agent, "llm", None)
        if llm is not None:
            try:
                model_name = getattr(llm, "model_name", None) or getattr(llm, "model", None)
                normalized_model = (
                    _normalize_display_model_name(str(model_name)) if model_name else None
                )
                if normalized_model:
                    world.model = normalized_model
                provider = getattr(llm, "provider", None)
                if provider is not None:
                    world.provider = _enum_or_str(provider)

                try:
                    from fast_agent.commands.model_capabilities import (
                        resolve_reasoning_effort,
                        resolve_reasoning_effort_spec,
                        resolve_service_tier,
                        resolve_service_tier_supported,
                        resolve_text_verbosity,
                        resolve_web_fetch_enabled,
                        resolve_web_fetch_supported,
                        resolve_web_search_enabled,
                        resolve_web_search_supported,
                    )

                    spec = resolve_reasoning_effort_spec(llm)
                    if spec is not None and spec.allowed_efforts:
                        world.reasoning_levels = tuple(spec.allowed_efforts)
                    effort_setting = resolve_reasoning_effort(llm)
                    if effort_setting is not None:
                        if getattr(effort_setting, "kind", None) == "toggle":
                            world.reasoning_effort = "on" if effort_setting.value else "off"
                        else:
                            world.reasoning_effort = _enum_or_str(effort_setting)
                    else:
                        raw_eff = getattr(llm, "reasoning_effort", None)
                        world.reasoning_effort = (
                            _enum_or_str(raw_eff) if raw_eff is not None else None
                        )

                    verb_val = resolve_text_verbosity(llm)
                    if verb_val is not None:
                        world.text_verbosity = _enum_or_str(verb_val)
                    else:
                        raw_verb = getattr(llm, "text_verbosity", None)
                        world.text_verbosity = str(raw_verb) if raw_verb is not None else None

                    world.service_tier_supported = bool(resolve_service_tier_supported(llm))
                    tier_val = resolve_service_tier(llm)
                    if tier_val is not None:
                        world.service_tier = str(tier_val)
                    else:
                        raw_tier = getattr(llm, "service_tier", None)
                        world.service_tier = str(raw_tier) if raw_tier else None

                    world.web_search_supported = bool(resolve_web_search_supported(llm))
                    world.web_search_enabled = bool(resolve_web_search_enabled(llm))
                    world.web_fetch_supported = bool(resolve_web_fetch_supported(llm))
                    world.web_fetch_enabled = bool(resolve_web_fetch_enabled(llm))
                except Exception:
                    logger.debug("Failed to resolve LLM model capabilities", exc_info=True)
                    effort = getattr(llm, "reasoning_effort", None)
                    world.reasoning_effort = _enum_or_str(effort) if effort is not None else None
                    tier = getattr(llm, "service_tier", None)
                    world.service_tier = str(tier) if tier else None

                from fast_agent.commands.model_capabilities import resolve_resolved_model
                from fast_agent.llm.model_info import ModelInfo
                from fast_agent.llm.provider_types import Provider

                raw_model_str = str(model_name).strip() if model_name else ""
                is_copilot = provider == Provider.COPILOT or raw_model_str.startswith(
                    ("copilot.", "copilot/")
                )
                is_codex = provider == Provider.CODEX_RESPONSES
                resolved_model = resolve_resolved_model(llm)
                is_overlay = (
                    resolved_model.overlay is not None if resolved_model is not None else False
                )
                if is_copilot and is_codex:
                    world.model_source = "copilot_codex"
                elif is_codex:
                    world.model_source = "codex"
                elif is_overlay:
                    world.model_source = "overlay"
                elif is_copilot:
                    world.model_source = "copilot"
                else:
                    world.model_source = ""

                model_info = getattr(llm, "model_info", None)
                if model_info is None and raw_model_str:
                    model_info = ModelInfo.from_name(
                        raw_model_str,
                        provider=provider if isinstance(provider, Provider) else None,
                    )
                tdv = getattr(model_info, "tdv_flags", None) if model_info is not None else None
                if isinstance(tdv, tuple) and len(tdv) == 3:
                    t_flag, d_flag, v_flag = tdv
                    world.tdv_supported = (bool(t_flag), bool(d_flag), bool(v_flag))
                    world.capabilities = "".join(
                        ch for ok, ch in ((t_flag, "T"), (v_flag, "V"), (d_flag, "D")) if ok
                    )
                else:
                    world.tdv_supported = (True, False, False)
            except Exception:
                logger.debug("Failed to sync LLM metadata into world state", exc_info=True)

        # History TDV alert flags
        try:
            from fast_agent.ui.prompt.status_bar.alert_flags import (
                resolve_alert_flags_from_history,
            )

            history = getattr(agent, "message_history", None)
            if isinstance(history, (list, tuple)):
                world.tdv_alerts = frozenset(resolve_alert_flags_from_history(history))
            else:
                world.tdv_alerts = frozenset()
        except Exception:
            logger.debug("Failed to resolve history TDV alert flags", exc_info=True)

        # Context uses only the main request. Session accounting uses all attempts.
        usage = agent_usage_accumulator(agent)
        children: tuple[HcChildLedgerSnapshot, ...] = ()
        try:
            if usage is not None:
                self.sync_context_usage(usage)
            children = self._sync_session_usage(agent, usage, current_agent_name, session_manager)
        except Exception:
            logger.debug("Failed to reconcile session usage", exc_info=True)

        # Fallback to persisted session snapshot context_state for instant first paint on --resume
        snap_ctx_state: Any = None
        if session_manager is not None and (
            world.context_used_pct is None or world.compaction_trigger_tokens is None
        ):
            try:
                cur_sess = getattr(session_manager, "current_session", None)
                if cur_sess is not None and hasattr(cur_sess, "load_snapshot_unlocked"):
                    snap = cur_sess.load_snapshot_unlocked()
                    snap_ctx_state = snap.analysis.context_state.get(current_agent_name)
                    if snap_ctx_state is not None and world.context_used_pct is None:
                        if snap_ctx_state.context_window and snap_ctx_state.context_window > 0:
                            world.context_window_max = int(snap_ctx_state.context_window)
                        if (
                            snap_ctx_state.context_tokens is not None
                            and snap_ctx_state.context_tokens >= 0
                        ):
                            world.context_tokens_used = int(snap_ctx_state.context_tokens)
                            if world.context_window_max and world.context_window_max > 0:
                                world.context_used_pct = (
                                    world.context_tokens_used / world.context_window_max * 100.0
                                )
            except Exception:
                logger.debug("Failed to seed context state from session snapshot", exc_info=True)

        # Compaction configuration & trigger tokens (resolved after context_window_max is populated)
        try:
            from fast_agent.config import get_settings
            from fast_agent.llm.compaction_support import compaction_trigger_tokens

            comp_settings = get_settings().compaction
            world.compaction_auto = bool(comp_settings.auto)
            if world.context_window_max is None and llm is not None:
                mi = getattr(llm, "model_info", None)
                mi_win = getattr(mi, "context_window", None) if mi is not None else None
                if isinstance(mi_win, int) and mi_win > 0:
                    world.context_window_max = mi_win
            comp_llm = (
                llm
                if llm is not None
                and hasattr(llm, "compact_at_override")
                and hasattr(llm, "default_compact_at")
                else None
            )
            trig_tok = compaction_trigger_tokens(comp_llm, comp_settings, world.context_window_max)
            if trig_tok is not None and trig_tok > 0:
                world.compaction_trigger_tokens = int(trig_tok)
        except Exception:
            logger.debug("Failed to resolve compaction trigger tokens", exc_info=True)

        if (
            world.compaction_trigger_tokens is None
            and snap_ctx_state is not None
            and snap_ctx_state.compaction_trigger_tokens
            and snap_ctx_state.compaction_trigger_tokens > 0
        ):
            world.compaction_trigger_tokens = int(snap_ctx_state.compaction_trigger_tokens)

        self._project_cache_warmer(getattr(agent, "cache_warmer", None))

        self.store.notify()
        return children

    def hydrate_from_history(
        self,
        messages: Sequence[Any],
        *,
        agent_name: str = "agent",
        allow_non_tty_remote_images: bool = False,
    ) -> None:
        """Hydrate ``TurnRecord``s from ``PromptMessageExtended`` history on ``--resume``."""
        self._reset_usage_projection()
        logger = get_logger(__name__)
        if self._item_seq > 0:
            self._turn_epoch += 1
        self._sandbox_by_tool_use_id.clear()
        self._sandbox_code_decoders.clear()
        self._child_calls_by_id.clear()
        self._tool_rows_by_id.clear()
        self._subagent_rows_by_tool_use_id.clear()
        self._subagent_rows_by_id.clear()
        self._process_commands.clear()

        from fast_agent.constants import (
            FAST_AGENT_COMPACTION_CHANNEL,
            FAST_AGENT_PTC_CALLS,
            FAST_AGENT_TIMING,
            FAST_AGENT_TOOL_LOOP_MESSAGE,
            FAST_AGENT_TOOL_TIMING,
            REASONING,
        )
        from fast_agent.mcp.prompts.prompt_load import usage_reports_from_message
        from fast_agent.mcp.tool_result_metadata import get_tool_result_media_preview
        from fast_agent.ptc.context_blocks import user_authored_text
        from fast_agent.ptc.transcript import SandboxResult
        from fast_agent.session.snapshot import SessionSnapshot
        from fast_agent.ui.terminal_images import extract_image_render_items

        def _extract_clean_text(message: Any) -> tuple[str, list[str]]:
            content = getattr(message, "content", None)
            if isinstance(content, list) and content:
                try:
                    from fast_agent.ui.message_display_helpers import build_user_message_display

                    if getattr(message, "role", None) == "user":
                        disp_text, att = build_user_message_display([message])
                        clean_disp = re.sub(
                            r"\s*<fastagent:tool-sources>.*?</fastagent:tool-sources>\s*",
                            "",
                            disp_text,
                            flags=re.DOTALL,
                        ).strip()
                        if clean_disp and clean_disp != "<no text>":
                            return clean_disp, list(att or ())
                        return "", list(att or ())
                except Exception:
                    logger.debug("Failed to format hydrated user message display", exc_info=True)
                try:
                    authored = user_authored_text(content)
                    if authored is not None:
                        return authored, []
                except Exception:
                    logger.debug("Failed to extract user-authored text from history", exc_info=True)
            all_text_fn = getattr(message, "all_text", None)
            if callable(all_text_fn):
                return str(all_text_fn() or ""), []
            if isinstance(content, str):
                return content, []
            if isinstance(content, list):
                return "\n".join(_extract_text_blocks(content)), []
            return "", []

        def _record_blocks_images(blocks: Any) -> None:
            if not isinstance(blocks, (list, tuple)) or not blocks:
                return
            try:
                for item in extract_image_render_items(blocks):
                    self.add_image_block(
                        item.artifact, metadata=item.metadata, agent_name=agent_name
                    )
            except Exception:
                logger.debug("Failed to extract images from hydrated blocks", exc_info=True)

        def _tool_timing_map(channels: Any) -> dict[str, float]:
            if not isinstance(channels, dict):
                return {}
            raw_list = channels.get(FAST_AGENT_TOOL_TIMING)
            if not isinstance(raw_list, list):
                return {}
            out: dict[str, float] = {}
            for raw_txt in _extract_text_blocks(raw_list):
                try:
                    parsed = json.loads(raw_txt)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    for cid, entry in parsed.items():
                        if isinstance(entry, dict):
                            ms = entry.get("timing_ms")
                            if isinstance(ms, (int, float)):
                                out[str(cid)] = float(ms)
            return out

        def _restore_hop_metrics(message: Any, tool_names: list[str]) -> None:
            channels = getattr(message, "channels", None)
            if not isinstance(channels, dict):
                return
            duration_s = 0.0
            ttft_s: float | None = None
            for raw_txt in _extract_text_blocks(channels.get(FAST_AGENT_TIMING)):
                try:
                    tdata = json.loads(raw_txt)
                except json.JSONDecodeError:
                    continue
                if isinstance(tdata, dict):
                    dms = tdata.get("duration_ms")
                    tms = tdata.get("ttft_ms")
                    if isinstance(dms, (int, float)):
                        duration_s = float(dms) / 1000.0
                    if isinstance(tms, (int, float)):
                        ttft_s = float(tms) / 1000.0
            attempts = (
                [
                    attempt
                    for report in usage_reports_from_message(message)
                    for attempt in report.provider_attempts
                ]
                if isinstance(message, PromptMessageExtended)
                else []
            )

            if not attempts and duration_s > 0:
                self.record_hop_metrics(
                    agent_name=agent_name,
                    duration_s=duration_s,
                    ttft_s=ttft_s,
                    tool_calls_triggered=tool_names,
                )
                return

            self.record_provider_attempts(
                attempts,
                agent_name=agent_name,
                duration_s=duration_s,
                ttft_s=ttft_s,
                tool_names=tool_names,
            )

        # Hydration replays main hops, not worker ledgers. Match only the
        # terminal assistant message, never a position that compaction can shift.
        session = getattr(self._session_manager, "current_session", None)
        snapshot = getattr(session, "snapshot", None)
        costs = (
            snapshot.turn_costs_for_history(agent_name, messages)
            if isinstance(snapshot, SessionSnapshot)
            else {}
        )
        last_costs = None

        def _seal(*, cancelled: bool = False) -> None:
            nonlocal last_costs
            self.end_turn(cancelled=cancelled, restored_costs=last_costs)
            last_costs = None

        for msg_idx, msg in enumerate(messages):
            channels = getattr(msg, "channels", None)
            tool_loop_input = (
                isinstance(channels, dict) and FAST_AGENT_TOOL_LOOP_MESSAGE in channels
            )
            if isinstance(msg, PromptMessageExtended) and is_mcp_wake_message(msg):
                if tool_loop_input and self.store.active_turn is not None:
                    self.record_mcp_wake_delivery(msg)
                else:
                    if self.store.active_turn is not None:
                        _seal()
                    self.begin_wake_turn(msg, agent_name=agent_name)
                _record_blocks_images(msg.content)
                continue

            role = getattr(msg, "role", None)
            text, attachments = _extract_clean_text(msg)

            if role == "user":
                tool_results = getattr(msg, "tool_results", None)
                if isinstance(tool_results, dict) and tool_results:
                    timings = _tool_timing_map(channels)
                    for tid, res in tool_results.items():
                        tid_str = str(tid)
                        dur_ms = timings.get(tid_str)
                        res_meta = getattr(res, "meta", None) or getattr(res, "_meta", None)
                        ptc_calls = (
                            res_meta.get(FAST_AGENT_PTC_CALLS)
                            if isinstance(res_meta, dict)
                            else None
                        )
                        proj = project_tool_result_for_live(res)
                        if tid_str in self._sandbox_by_tool_use_id:
                            self.finish_sandbox_cell(
                                tid_str,
                                result_text=proj.text,
                                is_error=proj.is_error,
                                duration_ms=dur_ms,
                                ptc_calls=ptc_calls if isinstance(ptc_calls, list) else None,
                                hide_output=proj.hide_output,
                                sections=res.output_sections()
                                if isinstance(res, SandboxResult)
                                else None,
                                transcript=(
                                    res.transcript if isinstance(res, SandboxResult) else None
                                ),
                            )
                        else:
                            self.finish_tool_call(
                                tid_str,
                                result_text=proj.text,
                                is_error=proj.is_error,
                                duration_ms=dur_ms,
                                result_preview=proj.result_preview,
                                hide_output=proj.hide_output,
                                exit_code=proj.exit_code,
                                process_id=proj.process_id,
                                process_status=proj.process_status,
                                subagent_meta=proj.subagent_meta,
                            )
                        if not proj.hide_output:
                            preview_blocks = get_tool_result_media_preview(res) or getattr(
                                res, "content", None
                            )
                            _record_blocks_images(preview_blocks)
                elif isinstance(channels, dict) and FAST_AGENT_COMPACTION_CHANNEL in channels:
                    mid_turn_continuation = False
                    if self.store.active_turn is not None:
                        for nxt in messages[msg_idx + 1 :]:
                            nxt_ch = getattr(nxt, "channels", None)
                            if isinstance(nxt_ch, dict) and FAST_AGENT_COMPACTION_CHANNEL in nxt_ch:
                                continue
                            nxt_role = getattr(nxt, "role", None)
                            nxt_tool_res = getattr(nxt, "tool_results", None)
                            if nxt_role == "assistant" or (
                                nxt_role == "user"
                                and (
                                    bool(nxt_tool_res)
                                    or (
                                        isinstance(nxt_ch, dict)
                                        and FAST_AGENT_TOOL_LOOP_MESSAGE in nxt_ch
                                    )
                                )
                            ):
                                mid_turn_continuation = True
                            break
                    if self.store.active_turn is not None and not mid_turn_continuation:
                        _seal()
                    comp_meta: dict[str, Any] = {}
                    for raw_c in _extract_text_blocks(channels.get(FAST_AGENT_COMPACTION_CHANNEL)):
                        try:
                            parsed_c = json.loads(raw_c)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(parsed_c, dict):
                            comp_meta = parsed_c
                            break
                    strategy_val = str(comp_meta.get("strategy") or "")
                    is_nat = bool(strategy_val and strategy_val != "summary")
                    summary_body = text.strip()
                    if summary_body.startswith("[COMPACTED HISTORY]"):
                        summary_body = summary_body[len("[COMPACTED HISTORY]") :].lstrip()
                    try:
                        from fast_agent.history.compaction import (
                            LEGACY_SUMMARY_NOTICE,
                            SUMMARY_NOTICE,
                        )

                        for boilerplate in (SUMMARY_NOTICE, LEGACY_SUMMARY_NOTICE):
                            if summary_body.startswith(boilerplate):
                                summary_body = summary_body[len(boilerplate) :].lstrip()
                                break
                    except Exception:
                        pass
                    tok_before = comp_meta.get("tokens_before")
                    win_val = comp_meta.get("context_window")
                    msgs_comp = comp_meta.get("messages_compacted")
                    chk_bytes = comp_meta.get("checkpoint_bytes")
                    arch_val = comp_meta.get("archive_file")
                    self.add_compaction_notice(
                        CompactionDelta(
                            tokens_before=int(tok_before)
                            if isinstance(tok_before, (int, float))
                            else 0,
                            tokens_after=None,
                            window=int(win_val) if isinstance(win_val, (int, float)) else None,
                            messages_before=int(msgs_comp)
                            if isinstance(msgs_comp, (int, float))
                            else 0,
                            messages_after=0,
                            archive_file=str(arch_val) if arch_val else None,
                            strategy=strategy_val,
                            native=is_nat,
                            checkpoint_bytes=int(chk_bytes)
                            if isinstance(chk_bytes, (int, float))
                            else None,
                            summary_text=summary_body,
                        ),
                        from_history=True,
                    )
                else:
                    if tool_loop_input and self.store.active_turn is not None:
                        self.append_mid_turn_input(text)
                    else:
                        if self.store.active_turn is not None:
                            _seal()
                        self.begin_turn(text, agent_name=agent_name, attachments=attachments)
                    _record_blocks_images(getattr(msg, "content", None))
            elif role == "assistant":
                if isinstance(channels, dict) and REASONING in channels:
                    r_parts = [
                        str(getattr(b, "text", ""))
                        for b in (channels.get(REASONING) or ())
                        if getattr(b, "text", None)
                    ]
                    r_text = "\n".join(r_parts).strip()
                    if r_text:
                        self.append_reasoning(r_text, agent_name=agent_name)
                        self.seal_reasoning()

                _record_blocks_images(getattr(msg, "content", None))

                if channels:
                    self.record_provider_tools(msg, agent_name=agent_name)
                prose_item: AssistantProseItem | None = None
                if text.strip():
                    prose_item = self.finalize_prose(text, agent_name=agent_name)
                    if (
                        allow_non_tty_remote_images
                        and prose_item is not None
                        and "![" in prose_item.markdown_text
                    ):
                        self._extract_markdown_local_images(
                            prose_item.markdown_text,
                            agent_name=agent_name,
                            allow_non_tty_remote=True,
                        )

                try:
                    from fast_agent.ui.citation_display import (
                        render_sources_additional_text,
                        web_tool_badges,
                    )

                    src = render_sources_additional_text(msg)
                    if src is not None:
                        self.add_rich_block(src, agent_name=agent_name)
                    badges = web_tool_badges(msg)
                    if badges and prose_item is not None:
                        prose_item.footer_chips = list(badges)
                except Exception:
                    logger.debug("Failed to hydrate assistant citations/web badges", exc_info=True)

                tool_calls = getattr(msg, "tool_calls", None)
                triggered_tools: list[str] = []
                if isinstance(tool_calls, dict):
                    for tid, call in tool_calls.items():
                        params = getattr(call, "params", call)
                        raw_tname = str(getattr(params, "name", "") or "")
                        targs = getattr(params, "arguments", None) or {}
                        if raw_tname:
                            triggered_tools.append(raw_tname)
                        if raw_tname == "exec_sandbox":
                            # A new historical request is never a streaming update to an
                            # earlier cell, even if the provider reused its call ID.
                            self._sandbox_by_tool_use_id.pop(str(tid), None)
                            self.start_sandbox_cell(
                                str(tid),
                                extract_sandbox_code_arg(
                                    targs if isinstance(targs, dict) else None
                                ),
                                agent_name=agent_name,
                            )
                        elif raw_tname:
                            srv_name: str | None = None
                            tname = raw_tname
                            if "__" in raw_tname:
                                maybe_srv, _, maybe_tool = raw_tname.partition("__")
                                if maybe_srv and maybe_tool:
                                    srv_name = maybe_srv
                                    tname = maybe_tool
                            self.start_tool_call(
                                tname,
                                targs if isinstance(targs, dict) else {},
                                tool_use_id=str(tid),
                                server_name=srv_name,
                                agent_name=agent_name,
                                from_history=True,
                            )

                _restore_hop_metrics(msg, triggered_tools)
                if costs:
                    last_costs = costs.get(msg_idx)

        try:
            from fast_agent.ui.prompt.status_bar.alert_flags import (
                resolve_alert_flags_from_history,
            )

            self.store.world.tdv_alerts = frozenset(resolve_alert_flags_from_history(messages))
        except Exception:
            logger.debug("Failed to resolve TDV alert flags from hydrated history", exc_info=True)

        if self.store.active_turn is not None:
            has_unanswered_tool = any(
                (isinstance(it, SandboxCellItem) and it.state in ("streaming_code", "executing"))
                or (isinstance(it, ToolRowItem) and it.state == "running")
                or (
                    isinstance(it, SubagentGroupItem)
                    and any(r.ended_at is None and r.state == "running" for r in it.rows.values())
                )
                for it in self.store.active_turn.items
            )
            _seal(cancelled=has_unanswered_tool)

    def record_typed_tool_search_hits(self, search: ToolSearchSummary, result_text: str) -> None:
        # Diagnostics echo the query or server, which may itself contain signature lines.
        if search.status not in {
            "no matches",
            "no remaining matches",
            "unknown server",
            "tool unavailable",
            "no searchable functions",
            "no more results",
        }:
            self.record_tool_search_hits([name for name, _ in visible_signatures(result_text)])

    def record_tool_search_hits(self, tool_names: Sequence[str]) -> None:
        """Record PTC function names discovered via ``search_tools``."""
        added = False
        for raw in tool_names:
            name = str(raw).strip()
            if name and name not in self.store.discovered_tools:
                self.store.discovered_tools.add(name)
                added = True
        if added:
            self.store.notify()

    @staticmethod
    def _extract_result_text(result: Any) -> str:
        content = getattr(result, "content", None)
        if isinstance(content, list):
            parts = [
                str(getattr(block, "text", "")) for block in content if getattr(block, "text", None)
            ]
            return "\n".join(parts)
        return str(result or "")
