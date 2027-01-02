"""Minimal-mode coalesced machinery rollup and step-row rendering."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len
from rich.text import Text

from fast_agent.ui.live.hc_parser import extract_embedded_hc_commands
from fast_agent.ui.live.model import (
    ParsedHcCommand,
    PeerReportItem,
    ReasoningItem,
    SandboxCellItem,
    SandboxChildCall,
    SubagentGroupItem,
    ToolResultSummary,
    ToolRowItem,
    ToolSearchSummary,
    TranscriptItem,
    parse_hc_shell_commands,
)
from fast_agent.ui.live.search_display import search_heading, search_sources
from fast_agent.ui.live.status_bar import (
    _fit_line,
    _fmt_duration,
    _fmt_tokens,
    append_streaming_cursor,
    format_tool_progress,
)
from fast_agent.ui.live.styles import (
    ASCII_GLYPHS,
    DisclosureLevel,
    GlyphSet,
    no_color_enabled,
    resolve_glyph_set,
    resolve_style,
    step_done_style,
    truncate_text_cells,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.style import Style


# ----------------------------------------------------------------------
# Minimal Mode Coalesced Machinery Rollup (Option 2)
# ----------------------------------------------------------------------

_CODE_READ_RE = re.compile(
    r"""(?:slice_file|read_text_file|read_file|view_file)\(\s*(?:path\s*=\s*)?["']([^"']+)["']"""
    r"""|Path\(\s*["']([^"']+)["']\s*\)\.read_(?:text|bytes)"""
    r"""|\bopen\(\s*["']([^"']+)["'](?:\s*,\s*["']r[bt]?["'])?\s*(?:,|\))"""
)
_CODE_WRITE_RE = re.compile(
    r"""\bopen\(\s*["']([^"']+)["']\s*,\s*["'][wax][bt+]*["']"""
    r"""|Path\(\s*["']([^"']+)["']\s*\)\.write_(?:text|bytes)"""
)
_CODE_SEARCH_RE = re.compile(r"\b(?:os\.walk|os\.listdir|glob|fnmatch|re\.search|re\.findall)\s*\(")
_RAW_HC_TERMINAL_ID_RE = re.compile(r"^(?:[\w.-]+/)?t\d[0-9a-z]*$")
_HC_MANUAL_SUBCMDS: frozenset[str] = frozenset(
    {"--skill", "--help", "-h", "--version", "-V", "--licenses", "schema"}
)
_INTERNAL_STATE_TOOLS: frozenset[str] = frozenset({"store", "load", "stored"})
_SHELL_CMD_TOOL_NAMES: frozenset[str] = frozenset(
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
_PROCESS_LIFE_TOOL_NAMES: frozenset[str] = frozenset(
    {"process", "poll_process", "terminate_process"}
)
_SHELL_TOOL_NAMES: frozenset[str] = _SHELL_CMD_TOOL_NAMES | _PROCESS_LIFE_TOOL_NAMES
_SHELL_EXIT_TAG_RE = re.compile(r"^exit -?\d+$")


def _strip_error_prefix(text: str) -> str:
    s = text.strip()
    if s.lower().startswith("error:"):
        return s[6:].strip()
    return s


def tool_row_body_text(item: ToolRowItem) -> str:
    """Return expandable body text for ``item``, omitting header-only shell exit tags and duplicate 1-line errors."""
    candidate = ""
    if item.result_text.strip():
        candidate = item.result_text
    elif item.error_text:
        if item.tool_name.lower() in _SHELL_CMD_TOOL_NAMES and _SHELL_EXIT_TAG_RE.match(
            item.error_text.strip()
        ):
            return ""
        candidate = item.error_text
    if not candidate:
        return ""
    if item.state == "failed" and item.file_edit is None and item.error_text:
        trimmed = candidate.strip()
        if "\n" not in trimmed:
            cand_norm = _strip_error_prefix(trimmed)
            err_norm = _strip_error_prefix(item.error_text)
            if cand_norm and cand_norm in err_norm:
                return ""
    return candidate


_READ_TOOL_NAMES: frozenset[str] = frozenset(
    {"slice_file", "read_text_file", "read_file", "view_file", "cat", "read"}
)
_SEARCH_TOOL_NAMES: frozenset[str] = frozenset(
    {"sessions_search", "sessions_read", "search_tools", "grep", "rg", "find", "glob", "ripgrep"}
)
_EDIT_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "edit_file",
        "write_text_file",
        "write_file",
        "create_file",
        "save_file",
        "apply_patch",
        "replace_in_file",
        "patch_file",
        "str_replace",
    }
)


def is_minimal_machinery_item(item: TranscriptItem) -> bool:
    """Return True when ``item`` belongs in a minimal-mode coalesced machinery rollup."""
    if isinstance(item, ReasoningItem):
        return not item.expanded
    if isinstance(item, SandboxCellItem):
        return not (item.expanded and item.auto_expanded_reason == "user")
    if isinstance(item, ToolRowItem):
        return not item.expanded
    return False


def _short_rollup_file(raw: str) -> str:
    clean = re.sub(r":\d+(?:-\d+)?$", "", raw.strip())
    if not clean:
        return ""
    name = Path(clean).name
    return name or clean


def _extract_skill_name_from_path(raw: str) -> str | None:
    """Return the parent directory skill name when ``raw`` points to a ``SKILL.md`` file."""
    clean = re.sub(r":\d+(?:-\d+)?$", "", raw.strip()).replace("\\", "/")
    if not clean.endswith("/SKILL.md"):
        return None
    parts = [p for p in clean.split("/") if p and p != "."]
    if len(parts) >= 2 and parts[-1] == "SKILL.md":
        parent = parts[-2]
        if parent and parent != "..":
            return parent
    return None


_CODE_SKILL_VAR_ASSIGN_RE = re.compile(
    r"""\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:(?:pathlib\.)?Path\(\s*)?["']([^"']+[/\\]SKILL\.md)["']"""
)


def _extract_code_skill_reads(code: str) -> list[str]:
    """Extract local skill names activated via ``SKILL.md`` reads in sandbox Python code."""
    if not code:
        return []
    skills: list[str] = []
    for m in _CODE_READ_RE.finditer(code):
        raw = next((g for g in m.groups() if g), "")
        skill_name = _extract_skill_name_from_path(raw)
        if skill_name and skill_name not in skills:
            skills.append(skill_name)
    for m in _CODE_SKILL_VAR_ASSIGN_RE.finditer(code):
        var_name, raw = m.group(1), m.group(2)
        skill_name = _extract_skill_name_from_path(raw)
        if not skill_name or skill_name in skills:
            continue
        var_read_re = re.compile(
            rf"\b(?:open|slice_file|read_text_file|read_file|view_file)\(\s*(?:path\s*=\s*)?{re.escape(var_name)}\b"
            rf"|\b{re.escape(var_name)}\.read_(?:text|bytes)\s*\("
        )
        if var_read_re.search(code):
            skills.append(skill_name)
    return skills


def _extract_code_host_ops(code: str) -> tuple[list[str], list[str], int]:
    """Inspect Monty sandbox Python code for built-in host reads/writes/searches."""
    if not code:
        return ([], [], 0)
    reads: list[str] = []
    writes: list[str] = []
    for m in _CODE_WRITE_RE.finditer(code):
        raw = next((g for g in m.groups() if g), "")
        short = _short_rollup_file(raw)
        if short and short not in writes:
            writes.append(short)
    for m in _CODE_READ_RE.finditer(code):
        raw = next((g for g in m.groups() if g), "")
        if _extract_skill_name_from_path(raw) is not None:
            continue
        short = _short_rollup_file(raw)
        if short and short not in writes and short not in reads:
            reads.append(short)
    searches = len(_CODE_SEARCH_RE.findall(code))
    return (reads, writes, searches)


def _short_shell_cmd(raw_cmd: str, *, max_len: int = 56) -> str:
    first = ""
    for ln in raw_cmd.splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            first = s
            break
    if not first:
        return "shell"
    first = re.sub(r"^cd\s+\S+\s*&&\s*", "", first)
    first = re.sub(r"\s+", " ", first)
    if len(first) > max_len:
        return first[: max_len - 1].rstrip() + "…"
    return first


def _fmt_rollup_duration(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(seconds), 60)
    return f"{mins}m{secs:02d}s"


def _format_file_list(files: Sequence[str], *, max_shown: int = 3) -> str:
    if not files:
        return ""
    if len(files) <= max_shown:
        return ", ".join(files)
    shown = ", ".join(files[:2])
    return f"{shown}, +{len(files) - 2}"


@dataclass(slots=True)
class _MinimalRollupState:
    """Mutable coalescing state for ``render_minimal_machinery_rollup``."""

    cols: int
    glyphs: GlyphSet
    ascii_mode: bool
    sep: str
    active_glyph: str
    hc_glyph: str
    muted: Style
    text_s: Style
    peer_s: Style
    peer_icon_s: Style
    ok_s: Style
    run_s: Style
    fail_s: Style
    no_color: bool = False
    cmd_max: int = 28
    child_rows_visible: bool = False
    rows: list[Text] = field(default_factory=list)
    exp_files: list[str] = field(default_factory=list)
    exp_searches: int = 0
    exp_web: bool = False
    exp_steps: int = 0
    exp_recovered: int = 0
    exp_dur_s: float = 0.0
    exp_return: str | None = None
    exp_running: str | None = None
    exp_progress: str | None = None
    exp_hc_manual: bool = False
    exp_hc_check: bool = False
    exp_hc_targets: list[str] = field(default_factory=list)
    edit_files: list[str] = field(default_factory=list)
    edit_deltas: dict[str, tuple[str, int, int]] = field(default_factory=dict)
    edit_total_added: int = 0
    edit_total_removed: int = 0
    edit_dur_s: float = 0.0
    edit_recovered: int = 0
    edit_running: bool = False
    edit_progress: str | None = None
    hc_bucket: Literal["spawn", "send", "wait_read", "cleanup"] | None = None
    hc_targets: list[str] = field(default_factory=list)
    hc_models: list[str] = field(default_factory=list)
    hc_had_read: bool = False
    hc_had_wait: bool = False
    hc_last_kind: Literal["wait", "read"] | None = None
    hc_running: bool = False
    hc_recovered: int = 0
    hc_dur_s: float = 0.0
    hc_live_started_at: float | None = None
    hc_last_wr_row_idx: int = -1
    hc_last_wr_targets: tuple[str, ...] = ()
    hc_last_wr_verb: str = ""
    hc_last_wr_dur_s: float = 0.0
    hc_last_wr_recovered: int = 0
    pending_tool_shells: list[SandboxChildCall] = field(default_factory=list)


def _add_unique(dst: list[str], val: str) -> None:
    if val and val not in dst:
        dst.append(val)


def _extract_call_hc(call: SandboxChildCall) -> list[ParsedHcCommand] | None:
    t_low_c = call.tool_name.lower()
    if t_low_c in _PROCESS_LIFE_TOOL_NAMES:
        origin = str(call.args.get("_origin_command") or "").strip()
        if not origin:
            return None
        parsed_orig = parse_hc_shell_commands(origin)
        if not parsed_orig:
            return None
        if t_low_c == "terminate_process":
            act = "stop"
        elif t_low_c == "poll_process":
            act = "wait"
        else:
            act = str(call.args.get("action") or "wait").lower()
        if act == "stop":
            return [
                ParsedHcCommand(kind="cleanup", subcmd="stop", targets=p.targets)
                for p in parsed_orig
            ]
        return [ParsedHcCommand(kind="wait", subcmd="wait", targets=p.targets) for p in parsed_orig]
    if t_low_c in _SHELL_CMD_TOOL_NAMES:
        raw_c = str(call.args.get("command") or call.args.get("cmd") or "").strip()
        return parse_hc_shell_commands(raw_c)
    return None


def _format_skill_rollup_label(subject: str, tool_name: str) -> str:
    """Format a crisp minimal-mode label for a skill activation or MCP skill operation."""
    subj = subject.strip()
    if not subj or subj.casefold() == tool_name.lower():
        return f"skill {tool_name}"
    if subj.startswith(("file ", "files ", "list ")):
        return f"skill {subj}"
    if subj == "list":
        return "skill list"
    if subj == "files":
        return "skill files"
    return f"skill {subj}"


def _format_rollup_external_label(
    tool_name: str, server_name: str | None, verb: str, subject: str
) -> str:
    if verb == "delegate":
        return f"delegated {subject}"
    if verb == "skill":
        return _format_skill_rollup_label(subject, tool_name)
    if server_name:
        return f"{server_name}.{tool_name}"
    if subject.startswith(f"{tool_name} "):
        return subject
    if subject and subject.casefold() != tool_name.lower():
        return f"{tool_name} {subject}"
    return tool_name


def _flush_rollup_explore(st: _MinimalRollupState) -> None:
    if not (st.exp_files or st.exp_searches or st.exp_steps or st.exp_running):
        return
    row = Text(" ")
    if st.exp_running is not None:
        row.append(f"{st.active_glyph} ", style=st.run_s)
    else:
        row.append(f"{st.glyphs.done} ", style=st.ok_s)

    if st.exp_files:
        if len(st.exp_files) <= 3 and not st.exp_searches:
            verb_w = "reading " if st.exp_running else "read "
            row.append(verb_w, style=st.muted)
            row.append(_format_file_list(st.exp_files, max_shown=3), style=st.muted)
        else:
            verb_w = "exploring " if st.exp_running else "explored "
            n_f = len(st.exp_files)
            f_word = "file" if n_f == 1 else "files"
            row.append(
                f"{verb_w}{n_f} {f_word} ({_format_file_list(st.exp_files, max_shown=2)})",
                style=st.muted,
            )
        if st.exp_searches:
            s_word = "search" if st.exp_searches == 1 else "searches"
            row.append(f"{st.sep}{st.exp_searches} {s_word}", style=st.muted)
    elif st.exp_searches:
        verb_w = "searching" if st.exp_running else "searched"
        if st.exp_web:
            verb_w += " the web"
        times = "x" if st.ascii_mode else "×"
        suffix_n = f" {times}{st.exp_searches}" if st.exp_searches > 1 else ""
        row.append(f"{verb_w}{suffix_n}", style=st.muted)
    elif st.exp_running:
        row.append(st.exp_running, style=st.muted)
    elif st.exp_hc_manual or st.exp_hc_check:
        if st.exp_hc_manual and not st.exp_hc_check:
            row.append("read hc manual", style=st.muted)
        else:
            tgt = (
                _format_file_list(st.exp_hc_targets, max_shown=3)
                if st.exp_hc_targets
                else "workers"
            )
            row.append("checked ", style=st.muted)
            row.append(tgt, style=st.peer_s if st.exp_hc_targets else st.muted)
    elif st.exp_return and st.exp_steps == 1:
        arrow = "->" if st.ascii_mode else "→"
        row.append(f"computed {arrow} {st.exp_return}", style=st.muted)
    elif st.exp_steps == 1:
        row.append("ran python step", style=st.muted)
    else:
        row.append(f"ran {st.exp_steps} python steps", style=st.muted)

    if st.exp_running is not None and st.exp_progress:
        row.append(f"{st.sep}{st.exp_progress}", style=st.muted)
    if st.exp_recovered:
        row.append(f"{st.sep}{st.exp_recovered} recovered", style=st.muted)
    if st.exp_dur_s >= 1.0:
        row.append(f"{st.sep}{_fmt_rollup_duration(st.exp_dur_s)}", style=st.muted)
    st.rows.append(_fit_line(row, st.cols))

    st.exp_files = []
    st.exp_searches = 0
    st.exp_web = False
    st.exp_steps = 0
    st.exp_recovered = 0
    st.exp_dur_s = 0.0
    st.exp_return = None
    st.exp_running = None
    st.exp_progress = None
    st.exp_hc_manual = False
    st.exp_hc_check = False
    st.exp_hc_targets = []


def _flush_rollup_edits(st: _MinimalRollupState) -> None:
    if not st.edit_files and not st.edit_running:
        return
    add_s = resolve_style("diff.add", no_color=st.no_color)
    del_s = resolve_style("diff.del", no_color=st.no_color)
    minus = "-" if st.ascii_mode else "−"
    all_writes = (
        bool(st.edit_files)
        and bool(st.edit_deltas)
        and all(
            st.edit_deltas.get(f, ("edit", 0, 0))[0] in ("write", "create")
            and st.edit_deltas.get(f, ("edit", 0, 0))[2] == 0
            for f in st.edit_files
            if f in st.edit_deltas
        )
    )
    mixed_edit_and_write = not all_writes and any(
        st.edit_deltas.get(f, ("edit", 0, 0))[0] in ("write", "create")
        and st.edit_deltas.get(f, ("edit", 0, 0))[2] == 0
        for f in st.edit_files
        if f in st.edit_deltas
    )

    row = Text(" ")
    if st.edit_running:
        row.append(f"{st.active_glyph} ", style=st.run_s)
        row.append("writing " if all_writes else "editing ", style=st.muted)
    else:
        row.append(f"{st.glyphs.done} ", style=st.ok_s)
        row.append("wrote " if all_writes else "edited ", style=st.muted)

    if len(st.edit_files) <= 3:
        files_to_show = st.edit_files or ["file"]
        has_per_file = any(f in st.edit_deltas for f in files_to_show)
        item_sep = st.sep if has_per_file else ", "
        for idx_f, fname in enumerate(files_to_show):
            if idx_f > 0:
                row.append(item_sep, style=st.muted if has_per_file else st.text_s)
            row.append(fname, style=st.text_s)
            delta = st.edit_deltas.get(fname)
            if delta is not None:
                d_kind, d_add, d_rem = delta
                if d_kind == "create":
                    row.append(
                        f" (new, {d_add} line{'s' if d_add != 1 else ''})",
                        style=st.muted,
                    )
                elif d_kind == "write" and d_rem == 0:
                    prefix_new = "new, " if mixed_edit_and_write else ""
                    row.append(
                        f" ({prefix_new}{d_add} line{'s' if d_add != 1 else ''})",
                        style=st.muted,
                    )
                elif d_add or d_rem:
                    row.append(f" +{d_add}", style=add_s)
                    row.append(f" {minus}{d_rem}", style=del_s)
        if not has_per_file and (st.edit_total_added or st.edit_total_removed):
            row.append(f" +{st.edit_total_added}", style=add_s)
            row.append(f" {minus}{st.edit_total_removed}", style=del_s)
    else:
        row.append(
            f"{len(st.edit_files)} files ({_format_file_list(st.edit_files, max_shown=2)})",
            style=st.text_s,
        )
        tot_add = st.edit_total_added + sum(d[1] for d in st.edit_deltas.values())
        tot_rem = st.edit_total_removed + sum(d[2] for d in st.edit_deltas.values())
        if tot_add or tot_rem:
            row.append(f" +{tot_add}", style=add_s)
            row.append(f" {minus}{tot_rem}", style=del_s)

    if st.edit_running and st.edit_progress:
        row.append(f"{st.sep}{st.edit_progress}", style=st.muted)
    if st.edit_recovered:
        row.append(f"{st.sep}{st.edit_recovered} recovered", style=st.muted)
    if st.edit_dur_s >= 1.0:
        row.append(f"{st.sep}{_fmt_rollup_duration(st.edit_dur_s)}", style=st.muted)
    st.rows.append(_fit_line(row, st.cols))

    st.edit_files = []
    st.edit_deltas = {}
    st.edit_total_added = 0
    st.edit_total_removed = 0
    st.edit_dur_s = 0.0
    st.edit_recovered = 0
    st.edit_running = False
    st.edit_progress = None


def _flush_rollup_hc(st: _MinimalRollupState) -> None:
    if st.hc_bucket is None:
        return
    concrete_targets = [t for t in st.hc_targets if t != "children"]
    tgt_label = _format_file_list(concrete_targets, max_shown=3) if concrete_targets else "workers"
    row = Text(" ")
    if st.hc_running:
        row.append(f"{st.active_glyph} ", style=st.run_s)
    else:
        row.append(f"{st.hc_glyph} ", style=st.peer_icon_s)

    if st.hc_bucket == "spawn":
        row.append("spawning " if st.hc_running else "spawned ", style=st.muted)
        row.append(tgt_label, style=st.peer_s)
        if st.hc_running:
            row.append("…", style=st.muted)
        elif st.hc_models:
            row.append(f" ({_format_file_list(st.hc_models, max_shown=2)})", style=st.muted)
    elif st.hc_bucket == "send":
        is_raw_tid = bool(concrete_targets) and all(
            _RAW_HC_TERMINAL_ID_RE.match(t) for t in concrete_targets
        )
        if is_raw_tid:
            verb_s = "sending to " if st.hc_running else "sent to "
        else:
            verb_s = "tasking " if st.hc_running else "tasked "
        row.append(verb_s, style=st.muted)
        row.append(tgt_label, style=st.peer_s)
        if st.hc_running:
            row.append("…", style=st.muted)
    elif st.hc_bucket == "wait_read":
        if st.hc_running:
            verb_w = (
                "reading "
                if (st.hc_last_kind == "read" or (st.hc_had_read and not st.hc_had_wait))
                else "awaiting "
            )
        else:
            verb_w = "collected " if (st.hc_had_read and st.hc_last_kind != "wait") else "awaited "
        row.append(verb_w, style=st.muted)
        row.append(tgt_label, style=st.peer_s)
    else:
        verb_w = ""
        row.append("cleaning up " if st.hc_running else "cleaned up ", style=st.muted)
        row.append(tgt_label, style=st.muted)

    if st.hc_bucket != "wait_read":
        verb_w = ""

    total_d = st.hc_dur_s
    if st.hc_running and st.hc_live_started_at is not None:
        total_d += max(0.0, time.monotonic() - st.hc_live_started_at)
    total_rec = st.hc_recovered

    coalesce_prev_wr = (
        st.hc_bucket == "wait_read"
        and not st.hc_running
        and st.hc_last_wr_row_idx >= 0
        and st.hc_last_wr_row_idx == len(st.rows) - 1
        and tuple(concrete_targets) == st.hc_last_wr_targets
        and verb_w == st.hc_last_wr_verb
    )
    if coalesce_prev_wr:
        total_d += st.hc_last_wr_dur_s
        total_rec += st.hc_last_wr_recovered

    if total_rec:
        row.append(f"{st.sep}{total_rec} recovered", style=st.muted)
    if total_d >= 1.0:
        row.append(f"{st.sep}{_fmt_rollup_duration(total_d)}", style=st.muted)

    if coalesce_prev_wr:
        st.rows[st.hc_last_wr_row_idx] = _fit_line(row, st.cols)
        st.hc_last_wr_dur_s = total_d
        st.hc_last_wr_recovered = total_rec
    else:
        st.rows.append(_fit_line(row, st.cols))
        if st.hc_bucket == "wait_read" and not st.hc_running:
            st.hc_last_wr_row_idx = len(st.rows) - 1
            st.hc_last_wr_targets = tuple(concrete_targets)
            st.hc_last_wr_verb = verb_w
            st.hc_last_wr_dur_s = total_d
            st.hc_last_wr_recovered = total_rec
        else:
            st.hc_last_wr_row_idx = -1

    st.hc_bucket = None
    st.hc_targets = []
    st.hc_models = []
    st.hc_had_read = False
    st.hc_had_wait = False
    st.hc_last_kind = None
    st.hc_running = False
    st.hc_recovered = 0
    st.hc_dur_s = 0.0
    st.hc_live_started_at = None


def _record_rollup_hc_call(
    st: _MinimalRollupState,
    call: SandboxChildCall,
    parsed_cmds: Sequence[ParsedHcCommand],
    *,
    fallback_dur_s: float | None = None,
) -> bool:
    """Absorb an ``hc`` child call; returns True if it counted as a side-effect row."""
    call_dur = call.duration_s if call.duration_s is not None else (fallback_dur_s or 0.0)
    non_info = [p for p in parsed_cmds if p.kind != "info"]
    if not non_info:
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        for pc in parsed_cmds:
            if pc.subcmd in _HC_MANUAL_SUBCMDS:
                st.exp_hc_manual = True
            else:
                st.exp_hc_check = True
                for tgt in pc.targets:
                    _add_unique(st.exp_hc_targets, tgt)
        if call.state == "failed":
            st.exp_recovered += 1
        if call.state == "running" and st.exp_running is None:
            if st.exp_hc_manual and not st.exp_hc_check:
                st.exp_running = "reading hc manual…"
            else:
                tgt = (
                    _format_file_list(st.exp_hc_targets, max_shown=3)
                    if st.exp_hc_targets
                    else "workers"
                )
                st.exp_running = f"checking {tgt}…"
        return False

    _flush_rollup_explore(st)
    _flush_rollup_edits(st)
    for idx_p, pc in enumerate(non_info):
        target_bucket: Literal["spawn", "send", "wait_read", "cleanup"] = (
            "wait_read"
            if pc.kind in ("wait", "read")
            else ("spawn" if pc.kind == "spawn" else ("send" if pc.kind == "send" else "cleanup"))
        )
        if st.hc_bucket is not None and st.hc_bucket != target_bucket:
            _flush_rollup_hc(st)
        elif st.hc_bucket == "wait_read" and target_bucket == "wait_read":
            existing_concrete = [t for t in st.hc_targets if t != "children"]
            incoming_concrete = [t for t in pc.targets if t != "children"]
            incoming_children_only = ("children" in pc.targets) and not incoming_concrete
            if existing_concrete and incoming_children_only:
                _flush_rollup_hc(st)
            elif (
                existing_concrete
                and incoming_concrete
                and pc.kind == "wait"
                and st.hc_last_kind == "read"
                and set(incoming_concrete) != set(existing_concrete)
            ):
                _flush_rollup_hc(st)
        st.hc_bucket = target_bucket
        for tgt in pc.targets:
            _add_unique(st.hc_targets, tgt)
        if pc.model:
            _add_unique(st.hc_models, pc.model)
        if pc.kind == "read":
            st.hc_had_read = True
            st.hc_last_kind = "read"
        if pc.kind == "wait":
            st.hc_had_wait = True
            st.hc_last_kind = "wait"
        if idx_p == 0:
            if call.state == "running":
                st.hc_running = True
                if st.hc_live_started_at is None or call.started_at < st.hc_live_started_at:
                    st.hc_live_started_at = call.started_at
            else:
                st.hc_dur_s += call_dur
            if call.state == "failed":
                st.hc_recovered += 1
    return True


def _emit_rollup_shell_group(
    st: _MinimalRollupState,
    calls: Sequence[SandboxChildCall],
    *,
    cell_dur_s: float | None,
    show_duration: bool = True,
) -> None:
    _flush_rollup_explore(st)
    _flush_rollup_edits(st)
    _flush_rollup_hc(st)
    running_n = sum(1 for c in calls if c.state == "running")
    failed_n = sum(1 for c in calls if c.state == "failed")
    cmds: list[str] = []
    for c in calls:
        raw_c = str(c.args.get("command") or c.args.get("cmd") or "").strip()
        if not raw_c and c.subject and c.subject.casefold() != c.tool_name.casefold():
            raw_c = c.subject
        if raw_c:
            short_c = _short_shell_cmd(
                raw_c, max_len=max(48, st.cmd_max) if len(calls) == 1 else st.cmd_max
            )
            if short_c not in cmds:
                cmds.append(short_c)

    row = Text(" ")
    if running_n > 0:
        row.append(f"{st.active_glyph} ", style=st.run_s)
        row.append("running ", style=st.muted)
        if len(calls) == 1:
            row.append(cmds[0] if cmds else calls[0].tool_name, style=st.text_s)
        else:
            done_n = len(calls) - running_n
            if cmds:
                row.append(
                    f"{len(calls)} commands ({_format_file_list(cmds, max_shown=2)})",
                    style=st.text_s,
                )
            else:
                row.append(f"shell ×{len(calls)}", style=st.text_s)
            row.append(f"{st.sep}{done_n}/{len(calls)}…", style=st.muted)
        now_m = time.monotonic()
        live_d = max((now_m - c.started_at for c in calls if c.state == "running"), default=0.0)
        if live_d >= 1.0:
            row.append(f"{st.sep}{_fmt_rollup_duration(live_d)}", style=st.muted)
    else:
        row.append(f"{st.glyphs.done} ", style=st.ok_s)
        row.append("ran ", style=st.muted)
        if len(calls) == 1:
            row.append(cmds[0] if cmds else calls[0].tool_name, style=st.text_s)
        elif cmds:
            row.append(
                f"{len(calls)} commands ({_format_file_list(cmds, max_shown=2)})",
                style=st.text_s,
            )
        else:
            row.append(f"{len(calls)} commands", style=st.text_s)
        if failed_n:
            row.append(f"{st.sep}{failed_n} recovered", style=st.muted)
        if show_duration:
            dur_total = sum((c.duration_s or 0.0) for c in calls) or (cell_dur_s or 0.0)
            if dur_total >= 1.0:
                row.append(f"{st.sep}{_fmt_rollup_duration(dur_total)}", style=st.muted)
    st.rows.append(_fit_line(row, st.cols))


def _append_result_preview_to_row(
    row: Text,
    preview: ToolResultSummary,
    *,
    cols: int,
    sep: str,
    muted: Style,
    peer_s: Style,
) -> None:
    """Append ``ToolResultSummary`` status, labels (shedding first when narrow), and +N more."""
    if preview.status:
        row.append(f"{sep}{preview.status}", style=muted)
    clean_labels = [lbl.strip() for lbl in preview.labels if lbl.strip()]
    total_labels = len(clean_labels)
    shown = 0
    for idx, clean_lbl in enumerate(clean_labels):
        rem_after = preview.remaining + (total_labels - (idx + 1))
        tail_reserve = cell_len(f"{sep}+{rem_after} more") if rem_after > 0 else 0
        need = cell_len(row.plain) + cell_len(sep) + cell_len(clean_lbl) + tail_reserve
        if need <= cols:
            row.append(sep, style=muted)
            row.append(clean_lbl, style=peer_s)
            shown += 1
        else:
            break
    omitted = preview.remaining + (total_labels - shown)
    if shown > 0 and omitted > 0:
        rem_tail = f"{sep}+{omitted} more"
        if cell_len(row.plain) + cell_len(rem_tail) <= cols:
            row.append(rem_tail, style=muted)


def _emit_rollup_external_call(
    st: _MinimalRollupState,
    label: str,
    *,
    running: bool,
    dur_s: float | None,
    recovered: bool = False,
    result_preview: ToolResultSummary | None = None,
    progress_text: str | None = None,
) -> None:
    _flush_rollup_explore(st)
    _flush_rollup_edits(st)
    _flush_rollup_hc(st)
    row = Text(" ")
    if running:
        row.append(f"{st.active_glyph} ", style=st.run_s)
        row.append(label, style=st.text_s)
        if progress_text:
            row.append(f"{st.sep}{progress_text}", style=st.muted)
    else:
        row.append(f"{st.glyphs.done} ", style=st.ok_s)
        row.append(label, style=st.text_s)
        if recovered:
            row.append(f"{st.sep}recovered", style=st.muted)
        if dur_s is not None and dur_s >= 1.0:
            row.append(f"{st.sep}{_fmt_rollup_duration(dur_s)}", style=st.muted)
        if result_preview is not None:
            _append_result_preview_to_row(
                row,
                result_preview,
                cols=st.cols,
                sep=st.sep,
                muted=st.muted,
                peer_s=st.peer_s,
            )
    st.rows.append(_fit_line(row, st.cols))


def _emit_rollup_skill(
    st: _MinimalRollupState,
    label: str,
    *,
    running: bool,
    dur_s: float | None,
    recovered: bool = False,
    result_preview: ToolResultSummary | None = None,
    progress_text: str | None = None,
) -> None:
    _flush_rollup_explore(st)
    _flush_rollup_edits(st)
    _flush_rollup_hc(st)
    row = Text(" ")
    if running:
        row.append(f"{st.active_glyph} ", style=st.run_s)
    else:
        row.append(f"{st.glyphs.done} ", style=st.ok_s)
    for prefix in ("skill file ", "skill files ", "skill list ", "skill "):
        if label.startswith(prefix):
            row.append(prefix, style=st.muted)
            row.append(label[len(prefix) :], style=st.text_s)
            break
    else:
        row.append(label, style=st.text_s)
    if running:
        if progress_text:
            row.append(f"{st.sep}{progress_text}", style=st.muted)
    else:
        if recovered:
            row.append(f"{st.sep}recovered", style=st.muted)
        if dur_s is not None and dur_s >= 1.0:
            row.append(f"{st.sep}{_fmt_rollup_duration(dur_s)}", style=st.muted)
        if result_preview is not None:
            _append_result_preview_to_row(
                row,
                result_preview,
                cols=st.cols,
                sep=st.sep,
                muted=st.muted,
                peer_s=st.peer_s,
            )
    st.rows.append(_fit_line(row, st.cols))


def _emit_rollup_failure(
    st: _MinimalRollupState,
    headline: str,
    *,
    dur_s: float | None,
) -> None:
    _flush_rollup_explore(st)
    _flush_rollup_edits(st)
    _flush_rollup_hc(st)
    row = Text(" ")
    row.append(f"{st.glyphs.fail} ", style=st.fail_s)
    row.append(headline or "step failed", style=st.fail_s)
    if dur_s is not None and dur_s >= 1.0:
        row.append(f"{st.sep}{_fmt_rollup_duration(dur_s)}", style=st.muted)
    st.rows.append(_fit_line(row, st.cols))


def _emit_tool_search(st: _MinimalRollupState, search: ToolSearchSummary) -> None:
    """Keep tool discovery separate from file, web and session searches."""
    _flush_rollup_explore(st)
    _flush_rollup_edits(st)
    _flush_rollup_hc(st)
    row = Text(" ")
    row.append(f"{st.glyphs.done} ", style=st.ok_s)
    row.append_text(search_heading(search, cols=st.cols - row.cell_len, no_color=st.no_color))
    st.rows.append(row)


def _process_rollup_non_shell_call(
    st: _MinimalRollupState,
    call: SandboxChildCall,
    t_low: str,
) -> bool:
    """Handle a non-shell sandbox child call; returns True if it emitted/recorded a side effect."""
    prog_text = (
        format_tool_progress(
            call.progress_current,
            call.progress_total,
            call.progress_message,
            sep=st.sep,
        )
        if call.state == "running"
        else None
    )
    if call.search is not None and not st.child_rows_visible:
        _emit_tool_search(st, call.search)
        return True
    if call.verb == "skill":
        lbl = _format_skill_rollup_label(call.subject, call.tool_name)
        _emit_rollup_skill(
            st,
            lbl,
            running=(call.state == "running"),
            dur_s=call.duration_s,
            recovered=(call.state == "failed"),
            progress_text=prog_text,
        )
        return True
    if call.verb in ("edit", "write") or t_low in _EDIT_TOOL_NAMES:
        _flush_rollup_explore(st)
        _flush_rollup_hc(st)
        target_f = _short_rollup_file(
            str(call.args.get("path") or call.args.get("file_path") or call.subject)
        )
        _add_unique(st.edit_files, target_f or call.tool_name)
        st.edit_dur_s += call.duration_s or 0.0
        if call.state == "failed":
            st.edit_recovered += 1
        if call.state == "running":
            st.edit_running = True
            if prog_text:
                st.edit_progress = prog_text
        return True
    if call.verb == "read" or t_low in _READ_TOOL_NAMES:
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        target_f = _short_rollup_file(
            str(call.args.get("path") or call.args.get("file_path") or call.subject)
        )
        if target_f and target_f.casefold() != t_low:
            _add_unique(st.exp_files, target_f)
        if call.state == "failed":
            st.exp_recovered += 1
        if call.state == "running":
            st.exp_running = f"reading {target_f}…" if target_f else "reading…"
            if prog_text:
                st.exp_progress = prog_text
        return False
    if call.verb in ("search", "fetch") or t_low in _SEARCH_TOOL_NAMES:
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        st.exp_searches += 1
        if call.state == "failed":
            st.exp_recovered += 1
        if call.state == "running":
            st.exp_running = "searching…"
            if prog_text:
                st.exp_progress = prog_text
        return False
    lbl = _format_rollup_external_label(call.tool_name, call.server_name, call.verb, call.subject)
    _emit_rollup_external_call(
        st,
        lbl,
        running=(call.state == "running"),
        dur_s=call.duration_s,
        recovered=(call.state == "failed"),
        progress_text=prog_text,
    )
    return True


def _code_writes_before_calls(code: str, calls: Sequence[SandboxChildCall]) -> bool:
    if not code or not calls:
        return False
    write_m = _CODE_WRITE_RE.search(code)
    if write_m is None:
        return False
    call_names = sorted(
        {c.tool_name for c in calls if c.tool_name.lower() not in _INTERNAL_STATE_TOOLS}
    )
    if not call_names:
        return False
    call_re = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in call_names) + r")\s*\(")
    call_m = call_re.search(code)
    return call_m is not None and write_m.start() < call_m.start()


def _process_rollup_sandbox_cell(st: _MinimalRollupState, item: SandboxCellItem) -> None:
    if item.state == "failed":
        err_h = item.error_headline or "sandbox failed"
        _emit_rollup_failure(
            st,
            f"failed{st.sep}{err_h}" if item.error_headline else err_h,
            dur_s=item.duration_s,
        )
        return
    if item.state == "cancelled":
        _flush_rollup_explore(st)
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        row_c = Text(" ")
        row_c.append(f"{st.glyphs.cancelled} cancelled", style=st.muted)
        st.rows.append(_fit_line(row_c, st.cols))
        return

    code_skills = _extract_code_skill_reads(item.code)
    code_reads, code_writes, code_searches = _extract_code_host_ops(item.code)
    cell_running = item.state in ("streaming_code", "executing", "waiting_human")
    had_side_effect = False

    if code_skills:
        only_skills = (
            len(code_skills) == 1
            and not code_reads
            and not code_writes
            and not code_searches
            and not item.calls
        )
        for sk in code_skills:
            _emit_rollup_skill(
                st,
                f"skill {sk}",
                running=cell_running,
                dur_s=item.duration_s if only_skills else None,
            )
        had_side_effect = True

    for rf in code_reads:
        _add_unique(st.exp_files, rf)
    st.exp_searches += code_searches

    calls_dur = sum((c.duration_s or 0.0) for c in item.calls)
    writes_emitted = False
    if code_writes and _code_writes_before_calls(item.code, item.calls):
        _flush_rollup_explore(st)
        _flush_rollup_hc(st)
        for wf in code_writes:
            _add_unique(st.edit_files, wf)
        if item.duration_s and st.edit_dur_s == 0.0:
            residual = max(0.0, item.duration_s - calls_dur)
            if residual > 0.0:
                st.edit_dur_s += residual
        had_side_effect = True
        writes_emitted = True

    pending_shells: list[SandboxChildCall] = []

    def _flush_pending_shells() -> None:
        nonlocal had_side_effect
        if pending_shells:
            cell_dur = item.duration_s if len(item.calls) == len(pending_shells) else None
            _emit_rollup_shell_group(st, pending_shells, cell_dur_s=cell_dur)
            pending_shells.clear()
            had_side_effect = True

    for call in item.calls:
        t_low = call.tool_name.lower()
        if t_low in _INTERNAL_STATE_TOOLS:
            continue
        if t_low in _SHELL_TOOL_NAMES:
            hc_parsed = _extract_call_hc(call)
            if hc_parsed is not None:
                _flush_pending_shells()
                fallback = item.duration_s if len(item.calls) == 1 else None
                if _record_rollup_hc_call(st, call, hc_parsed, fallback_dur_s=fallback):
                    had_side_effect = True
                continue
            raw_c = str(call.args.get("command") or call.args.get("cmd") or "").strip()
            embedded_hc = extract_embedded_hc_commands(raw_c) if raw_c else []
            if embedded_hc:
                _flush_pending_shells()
                _emit_rollup_shell_group(st, [call], cell_dur_s=None, show_duration=False)
                fallback = item.duration_s if len(item.calls) == 1 else None
                _record_rollup_hc_call(st, call, embedded_hc, fallback_dur_s=fallback)
                had_side_effect = True
                continue
            pending_shells.append(call)
            continue
        _flush_pending_shells()

        if _process_rollup_non_shell_call(st, call, t_low):
            had_side_effect = True

    _flush_pending_shells()

    if code_writes and not writes_emitted:
        _flush_rollup_explore(st)
        _flush_rollup_hc(st)
        for wf in code_writes:
            _add_unique(st.edit_files, wf)
        if cell_running:
            st.edit_running = True
        had_side_effect = True

    if not had_side_effect:
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        st.exp_steps += 1
        st.exp_dur_s += item.duration_s or 0.0
        if item.return_preview and not st.exp_return:
            st.exp_return = item.return_preview
        if cell_running and st.exp_running is None:
            st.exp_running = "writing script…" if item.state == "streaming_code" else "exploring…"
    elif st.edit_files and item.duration_s and st.edit_dur_s == 0.0:
        residual = max(0.0, item.duration_s - calls_dur)
        if residual > 0.0:
            st.edit_dur_s += residual


def _flush_rollup_tool_shells(st: _MinimalRollupState) -> None:
    if not st.pending_tool_shells:
        return
    calls = list(st.pending_tool_shells)
    st.pending_tool_shells.clear()
    _emit_rollup_shell_group(st, calls, cell_dur_s=None)


def _format_process_lifecycle_label(item: ToolRowItem, *, running: bool) -> str:
    subj = item.subject.strip()
    if item.verb == "wait":
        target = subj[5:].strip() if subj.lower().startswith("wait ") else subj
        return f"waiting {target}".strip() if running else f"waited {target}".strip()
    if item.verb == "stop":
        target = subj[5:].strip() if subj.lower().startswith("stop ") else subj
        return f"stopping {target}".strip() if running else f"stopped {target}".strip()
    if subj == "list":
        return "listing processes" if running else "listed processes"
    if subj.lower().startswith("read_output"):
        rest = subj[len("read_output") :].strip()
        base = f"output {rest}".strip() if rest else "process output"
        return f"reading {base}" if running else f"read {base}"
    return f"checking {subj}".strip() if running else f"checked {subj}".strip()


def _process_rollup_tool_row(st: _MinimalRollupState, item: ToolRowItem) -> None:
    t_low = item.tool_name.lower()
    is_run = item.state == "running"
    if item.state == "failed":
        _flush_rollup_tool_shells(st)
        raw_err = item.error_text.splitlines()[0].strip() if item.error_text else ""
        err_msg = _strip_error_prefix(raw_err)
        if item.provider_hosted and item.verb in ("search", "fetch"):
            operation = "web search" if item.verb == "search" else "web fetch"
            headline = f"{operation} failed" + (f"{st.sep}{err_msg}" if err_msg else "")
        elif item.verb == "start":
            raw_c = str(
                item.args.get("command") or item.args.get("cmd") or item.subject or ""
            ).strip()
            short_c = (
                _short_shell_cmd(raw_c, max_len=max(48, st.cmd_max)) if raw_c else item.tool_name
            )
            headline = (
                f"start {short_c}{st.sep}{err_msg}" if err_msg else f"start {short_c}{st.sep}failed"
            )
        elif t_low in _SHELL_CMD_TOOL_NAMES:
            raw_c = str(
                item.args.get("command") or item.args.get("cmd") or item.subject or ""
            ).strip()
            short_c = (
                _short_shell_cmd(raw_c, max_len=max(48, st.cmd_max)) if raw_c else item.tool_name
            )
            headline = (
                f"ran {short_c}{st.sep}{err_msg}" if err_msg else f"ran {short_c}{st.sep}failed"
            )
        elif t_low in _PROCESS_LIFE_TOOL_NAMES:
            lbl_p = _format_process_lifecycle_label(item, running=False)
            headline = f"{lbl_p}{st.sep}{err_msg}" if err_msg else f"{lbl_p}{st.sep}failed"
        elif item.verb == "skill":
            lbl_sk = _format_skill_rollup_label(item.subject, item.tool_name)
            headline = f"{lbl_sk}{st.sep}{err_msg}" if err_msg else f"{lbl_sk}{st.sep}failed"
        elif item.verb == "read" or t_low in _READ_TOOL_NAMES:
            sf = _short_rollup_file(item.subject) or item.tool_name
            headline = f"read {sf}{st.sep}{err_msg}" if err_msg else f"read {sf}{st.sep}failed"
        elif item.verb == "search" or t_low in _SEARCH_TOOL_NAMES:
            subj = item.subject.strip() or item.tool_name
            headline = (
                f"search {subj}{st.sep}{err_msg}" if err_msg else f"search {subj}{st.sep}failed"
            )
        elif item.verb in ("edit", "write") or t_low in _EDIT_TOOL_NAMES:
            sf = _short_rollup_file(item.subject) or item.tool_name
            verb_w = "write" if item.verb == "write" else "edit"
            headline = (
                f"{verb_w} {sf}{st.sep}{err_msg}" if err_msg else f"{verb_w} {sf}{st.sep}failed"
            )
        else:
            lbl_e = f"{item.server_name}.{item.tool_name}" if item.server_name else item.tool_name
            headline = f"{lbl_e} failed{st.sep}{err_msg}" if err_msg else f"{lbl_e} failed"
        _emit_rollup_failure(
            st,
            headline,
            dur_s=item.duration_s,
        )
        return
    if item.state == "cancelled":
        _flush_rollup_tool_shells(st)
        _flush_rollup_explore(st)
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        row_c = Text(" ")
        row_c.append(f"{st.glyphs.cancelled} cancelled", style=st.muted)
        st.rows.append(_fit_line(row_c, st.cols))
        return
    if item.search is not None:
        _flush_rollup_tool_shells(st)
        _emit_tool_search(st, item.search)
        return
    if item.verb == "start":
        _flush_rollup_tool_shells(st)
        _flush_rollup_explore(st)
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        raw_c = str(item.args.get("command") or item.args.get("cmd") or item.subject or "").strip()
        short_c = _short_shell_cmd(raw_c, max_len=max(48, st.cmd_max)) if raw_c else item.tool_name
        pid = str(item.args.get("_bg_process_id") or "").strip()
        row_s = Text(" ")
        if is_run:
            row_s.append(f"{st.active_glyph} ", style=st.run_s)
            row_s.append("starting ", style=st.muted)
            row_s.append(short_c, style=st.text_s)
        else:
            row_s.append(f"{st.glyphs.done} ", style=st.ok_s)
            row_s.append("started ", style=st.muted)
            row_s.append(short_c, style=st.text_s)
            if pid:
                row_s.append(f"{st.sep}{pid}", style=st.muted)
            if item.duration_s is not None and item.duration_s >= 1.0:
                row_s.append(f"{st.sep}{_fmt_rollup_duration(item.duration_s)}", style=st.muted)
        st.rows.append(_fit_line(row_s, st.cols))
        return
    if t_low in _SHELL_CMD_TOOL_NAMES:
        fake_call = SandboxChildCall(
            call_id=item.tool_use_id or item.item_id,
            tool_name=item.tool_name,
            server_name=item.server_name,
            verb=item.verb,
            subject=item.subject,
            args=dict(item.args),
            state=item.state,
            started_at=item.started_at,
            ended_at=item.ended_at,
            duration_s=item.duration_s,
        )
        hc_standalone = _extract_call_hc(fake_call)
        if hc_standalone is not None:
            _flush_rollup_tool_shells(st)
            if not _record_rollup_hc_call(
                st, fake_call, hc_standalone, fallback_dur_s=item.duration_s
            ):
                st.exp_steps += 1
                st.exp_dur_s += item.duration_s or 0.0
        else:
            raw_c = str(fake_call.args.get("command") or fake_call.args.get("cmd") or "").strip()
            embedded_hc = extract_embedded_hc_commands(raw_c) if raw_c else []
            if embedded_hc:
                _flush_rollup_tool_shells(st)
                _emit_rollup_shell_group(st, [fake_call], cell_dur_s=None, show_duration=False)
                _record_rollup_hc_call(st, fake_call, embedded_hc, fallback_dur_s=item.duration_s)
            else:
                st.pending_tool_shells.append(fake_call)
        return
    _flush_rollup_tool_shells(st)
    if item.provider_hosted and item.verb == "fetch":
        _emit_rollup_external_call(
            st,
            "fetching web page" if is_run else "fetched web page",
            running=is_run,
            dur_s=item.duration_s,
        )
        return
    if t_low in _PROCESS_LIFE_TOOL_NAMES:
        fake_proc = SandboxChildCall(
            call_id=item.tool_use_id or item.item_id,
            tool_name=item.tool_name,
            server_name=item.server_name,
            verb=item.verb,
            subject=item.subject,
            args=dict(item.args),
            state=item.state,
            started_at=item.started_at,
            ended_at=item.ended_at,
            duration_s=item.duration_s,
        )
        hc_proc = _extract_call_hc(fake_proc)
        if hc_proc is not None:
            if not _record_rollup_hc_call(st, fake_proc, hc_proc, fallback_dur_s=item.duration_s):
                st.exp_steps += 1
                st.exp_dur_s += item.duration_s or 0.0
        else:
            lbl_proc = _format_process_lifecycle_label(item, running=is_run)
            _emit_rollup_external_call(st, lbl_proc, running=is_run, dur_s=item.duration_s)
        return
    item_prog = (
        format_tool_progress(
            item.progress_current,
            item.progress_total,
            item.progress_message,
            sep=st.sep,
        )
        if is_run
        else None
    )
    if item.verb == "skill":
        lbl_sk = _format_skill_rollup_label(item.subject, item.tool_name)
        _emit_rollup_skill(
            st,
            lbl_sk,
            running=is_run,
            dur_s=item.duration_s,
            result_preview=item.result_preview,
            progress_text=item_prog,
        )
    elif item.verb in ("edit", "write") or t_low in _EDIT_TOOL_NAMES:
        _flush_rollup_explore(st)
        _flush_rollup_hc(st)
        fe = item.file_edit
        if fe is not None and fe.paths:
            if len(fe.paths) == 1:
                sf = _short_rollup_file(fe.paths[0]) or item.tool_name
                _add_unique(st.edit_files, sf)
                prev = st.edit_deltas.get(sf)
                if prev is not None:
                    st.edit_deltas[sf] = (
                        fe.kind,
                        prev[1] + fe.added_lines,
                        prev[2] + fe.removed_lines,
                    )
                else:
                    st.edit_deltas[sf] = (fe.kind, fe.added_lines, fe.removed_lines)
            else:
                for p in fe.paths:
                    _add_unique(st.edit_files, _short_rollup_file(p) or item.tool_name)
                st.edit_total_added += fe.added_lines
                st.edit_total_removed += fe.removed_lines
        else:
            subjects = item.grouped_subjects or (
                [item.subject] if item.subject else [item.tool_name]
            )
            for s in subjects:
                sf = _short_rollup_file(s) or item.tool_name
                _add_unique(st.edit_files, sf)
                if fe is not None and len(subjects) == 1:
                    st.edit_deltas[sf] = (fe.kind, fe.added_lines, fe.removed_lines)
        st.edit_dur_s += item.duration_s or 0.0
        if is_run:
            st.edit_running = True
            if item_prog:
                st.edit_progress = item_prog
    elif item.result_preview is not None:
        lbl = _format_rollup_external_label(
            item.tool_name, item.server_name, item.verb, item.subject
        )
        _emit_rollup_external_call(
            st,
            lbl,
            running=is_run,
            dur_s=item.duration_s,
            result_preview=item.result_preview,
            progress_text=item_prog,
        )
    elif item.verb == "read" or t_low in _READ_TOOL_NAMES:
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        subjects = item.grouped_subjects or ([item.subject] if item.subject else [])
        for s in subjects:
            sf = _short_rollup_file(s)
            if sf and sf.casefold() != t_low:
                _add_unique(st.exp_files, sf)
        st.exp_steps += 1
        st.exp_dur_s += item.duration_s or 0.0
        if is_run:
            st.exp_running = "reading…"
            if item_prog:
                st.exp_progress = item_prog
    elif item.verb in ("search", "fetch") or t_low in _SEARCH_TOOL_NAMES:
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        if st.exp_web != item.provider_hosted:
            _flush_rollup_explore(st)
        st.exp_web = item.provider_hosted
        st.exp_searches += max(1, len(item.grouped_subjects))
        st.exp_dur_s += item.duration_s or 0.0
        if is_run:
            st.exp_running = "searching…"
            if item_prog:
                st.exp_progress = item_prog
    else:
        lbl = _format_rollup_external_label(
            item.tool_name, item.server_name, item.verb, item.subject
        )
        _emit_rollup_external_call(
            st, lbl, running=is_run, dur_s=item.duration_s, progress_text=item_prog
        )


def _decorate_step_rows(
    rows: list[Text],
    *,
    cols: int,
    indent: int,
    open_: bool,
    has_body: bool,
    active: bool,
    focused: bool,
    g: GlyphSet,
    no_color: bool,
) -> list[Text]:
    """Prefix row 0 with tight ``▸``/``▾``/space; align continuation rows under the glyph."""
    chev_style = resolve_style(
        "focus" if focused else ("role.peer_strong" if active else "role.peer"),
        no_color=no_color,
    )
    pad_left = " " * indent
    cont_pad = " " * (indent + 1)
    decorated: list[Text] = []
    for idx, r in enumerate(rows):
        body = r[2:] if r.plain.startswith("  ") else (r[1:] if r.plain.startswith(" ") else r)
        line = Text()
        if idx == 0:
            if indent:
                line.append(pad_left)
            if has_body:
                line.append(g.expand_open if open_ else g.expand_closed, style=chev_style)
            else:
                line.append(" ")
        else:
            line.append(cont_pad)
        line.append_text(body)
        decorated.append(_fit_line(line, cols))
    return decorated


def _step_has_body(item: TranscriptItem) -> bool:
    """Return True only when expanding ``item`` actually reveals a body."""
    if isinstance(item, ReasoningItem):
        return bool(item.text.strip())
    if isinstance(item, SandboxCellItem):
        return bool(
            item.code.strip()
            or item.literal_rows
            or item.calls
            or item.batches
            or item.stdout_text.strip()
            or item.return_preview
            or item.error_traceback
            or item.error_headline
        )
    if isinstance(item, ToolRowItem):
        return bool(
            (item.file_edit is not None and bool(item.file_edit.diff_lines))
            or tool_row_body_text(item)
        )
    if isinstance(item, SubagentGroupItem):
        return bool(item.rows)
    return False


def _thought_step_row(
    item: ReasoningItem,
    *,
    cols: int,
    tick: int,
    g: GlyphSet,
    no_color: bool,
    open_: bool = False,
) -> Text:
    ascii_mode = g is ASCII_GLYPHS
    sep = " . " if ascii_mode else " · "
    muted = resolve_style("muted", no_color=no_color)
    muted_emph = resolve_style("muted_emph", no_color=no_color)
    run_s = resolve_style("state.running", no_color=no_color)
    clean_sum = item.summary_line.replace("**", "").strip() if item.summary_line else ""
    row = Text(" ")
    if item.streaming:
        spin_frames = g.spinner_frames or (g.running,)
        active_glyph = spin_frames[tick % len(spin_frames)]
        row.append(f"{active_glyph} ", style=run_s)
        row.append("thinking..." if ascii_mode else "thinking…", style=muted)
        if clean_sum and not open_:
            row.append(sep, style=muted)
            row.append(clean_sum, style=muted_emph)
        if not open_:
            fitted = _fit_line(row, max(1, cols - 2))
            fitted.append(" ")
            append_streaming_cursor(fitted, glyphs=g, no_color=no_color)
            return fitted
    else:
        row.append(f"{g.thought} ", style=muted)
        dur = (
            (
                _fmt_rollup_duration(item.duration_s)
                if item.duration_s >= 1.0
                else _fmt_duration(item.duration_s, omit_tiny=True)
            )
            if item.duration_s is not None
            else ""
        )
        row.append(f"thought {dur}" if dur else "thought", style=muted)
        if clean_sum and not open_:
            row.append(sep, style=muted)
            row.append(clean_sum, style=muted_emph)
        if item.token_count:
            row.append(f"{sep}{_fmt_tokens(item.token_count)} tok", style=muted)
    return _fit_line(row, cols)


def render_step_rows(
    item: ReasoningItem | SandboxCellItem | ToolRowItem,
    *,
    cols: int,
    depth: int = 0,
    detail: DisclosureLevel = "calm",
    open_: bool = False,
    child_rows_visible: bool | None = None,
    interactive: bool = True,
    active: bool = False,
    focused: bool = False,
    tick: int = 0,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> list[Text]:
    """Single unified sympathetic machinery header for Reasoning, Sandbox, and Tool steps."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    indent = max(0, depth)
    inner_cols = max(16, cols - indent - 1) if interactive else cols
    if isinstance(item, ReasoningItem):
        rows = [
            _thought_step_row(
                item,
                cols=inner_cols,
                tick=tick,
                g=g,
                no_color=is_no_color,
                open_=open_,
            )
        ]
        has_body = bool(item.text.strip())
    else:
        rows = render_minimal_machinery_rollup(
            [item],
            cols=inner_cols,
            tick=tick,
            glyphs=g,
            no_color=is_no_color,
            cmd_max=48,
            detail=detail,
            child_rows_visible=open_ if child_rows_visible is None else child_rows_visible,
        )
        if isinstance(item, ToolRowItem) and item.search is not None and open_:
            # A standalone search has no sandbox child to carry the source breakdown.
            for source in search_sources(item.search, cols=inner_cols - 4, no_color=is_no_color):
                rows.append(Text.assemble("    ", source))
        if not rows:
            fallback = Text(" ")
            fallback.append(f"{g.done} ", style=step_done_style(detail, no_color=is_no_color))
            fallback.append(
                getattr(item, "tool_name", "step") or "step",
                style=resolve_style("muted", no_color=is_no_color),
            )
            rows = [_fit_line(fallback, inner_cols)]
        has_body = _step_has_body(item)
    if not interactive:
        return rows
    return _decorate_step_rows(
        rows,
        cols=cols,
        indent=indent,
        open_=open_,
        has_body=has_body,
        active=active,
        focused=focused,
        g=g,
        no_color=is_no_color,
    )


def render_minimal_machinery_rollup(
    items: Sequence[TranscriptItem],
    *,
    cols: int,
    tick: int = 0,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
    interactive: bool = False,
    active: bool = False,
    focused: bool = False,
    cmd_max: int = 28,
    child_rows_visible: bool = False,
    detail: DisclosureLevel = "minimal",
) -> list[Text]:
    """Coalesce consecutive thought/read/compute hops into 1 exploration line while keeping
    mutations (`edit`/`write`), `shell` commands, external MCP/delegations, and errors explicit.

    When ``interactive=True`` (used by the workbench ``MinimalRollupWidget``), prepends an
    ANSI-16 disclosure chevron handle (``▸`` in unicode mode, ``>`` in ASCII mode) on the
    first row and aligns continuation rows underneath it.
    """
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    spin_frames = g.spinner_frames or (g.running,)
    inner_cols = max(16, cols - 1) if interactive else cols
    st = _MinimalRollupState(
        cols=inner_cols,
        glyphs=g,
        ascii_mode=ascii_mode,
        sep=" . " if ascii_mode else " · ",
        active_glyph=spin_frames[tick % len(spin_frames)],
        hc_glyph="*" if ascii_mode else "◈",
        muted=resolve_style("muted", no_color=is_no_color),
        text_s=resolve_style("text", no_color=is_no_color),
        peer_s=resolve_style("role.peer", no_color=is_no_color),
        peer_icon_s=resolve_style(
            "role.peer_dim" if detail == "minimal" else "role.peer", no_color=is_no_color
        ),
        ok_s=step_done_style(detail, no_color=is_no_color),
        run_s=resolve_style("state.running", no_color=is_no_color),
        fail_s=resolve_style("state.fail", no_color=is_no_color),
        no_color=is_no_color,
        cmd_max=cmd_max,
        child_rows_visible=child_rows_visible,
    )

    thought_streaming_summary: str | None = None
    for item in items:
        if st.exp_web and not (isinstance(item, ToolRowItem) and item.provider_hosted):
            _flush_rollup_explore(st)
        if isinstance(item, ReasoningItem):
            if item.streaming:
                clean_sum = item.summary_line.replace("**", "").strip() if item.summary_line else ""
                thought_streaming_summary = (
                    f"thinking{st.sep}{clean_sum}" if clean_sum else "thinking…"
                )
            elif item.duration_s is not None and item.duration_s >= 0.5:
                st.exp_dur_s += item.duration_s
            continue

        thought_streaming_summary = None
        if isinstance(item, SandboxCellItem):
            _flush_rollup_tool_shells(st)
            _process_rollup_sandbox_cell(st, item)
        elif isinstance(item, ToolRowItem):
            _process_rollup_tool_row(st, item)
        elif isinstance(item, SubagentGroupItem):
            from fast_agent.ui.live.renderers import render_subagent_minimal_row

            _flush_rollup_tool_shells(st)
            _flush_rollup_explore(st)
            _flush_rollup_edits(st)
            _flush_rollup_hc(st)
            st.rows.append(
                render_subagent_minimal_row(
                    item,
                    cols=st.cols,
                    tick=tick,
                    glyphs=g,
                    no_color=is_no_color,
                )
            )

    _flush_rollup_tool_shells(st)
    _flush_rollup_explore(st)
    _flush_rollup_edits(st)
    _flush_rollup_hc(st)

    if not st.rows and thought_streaming_summary:
        t_row = Text("  ")
        t_row.append(f"{st.active_glyph} ", style=st.run_s)
        t_row.append(thought_streaming_summary, style=st.muted)
        fitted = _fit_line(t_row, max(1, st.cols - 2))
        fitted.append(" ")
        append_streaming_cursor(fitted, glyphs=g, no_color=is_no_color)
        st.rows.append(fitted)

    if not interactive or not st.rows:
        return st.rows

    chev_style = resolve_style(
        "focus" if focused else ("role.peer_strong" if active else "role.peer"),
        no_color=is_no_color,
    )
    decorated: list[Text] = []
    for idx, r in enumerate(st.rows):
        body = r[2:] if r.plain.startswith("  ") else (r[1:] if r.plain.startswith(" ") else r)
        line = Text()
        if idx == 0:
            line.append(g.expand_closed, style=chev_style)
        else:
            line.append(" ")
        line.append_text(body)
        decorated.append(_fit_line(line, cols))
    return decorated


def render_minimal_rollup_expanded_header(
    items: Sequence[TranscriptItem],
    *,
    cols: int,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
    active: bool = False,
    focused: bool = False,
) -> Text:
    """Render the clickable/focusable expanded group header above unrolled minimal-mode items."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    sep = " . " if ascii_mode else " · "

    n_steps = len(items)
    step_label = f"{n_steps} {'step' if n_steps == 1 else 'steps'}"
    total_dur = sum(float(getattr(it, "duration_s", None) or 0.0) for it in items)
    summary = (
        f"{step_label}{sep}{_fmt_rollup_duration(total_dur)}" if total_dur >= 0.05 else step_label
    )

    return render_minimal_disclosure_header(
        summary,
        cols=cols,
        expanded=True,
        active=active,
        focused=focused,
        glyphs=g,
        no_color=is_no_color,
    )


def render_minimal_disclosure_header(
    summary: str,
    *,
    cols: int,
    expanded: bool,
    active: bool,
    focused: bool,
    glyphs: GlyphSet,
    no_color: bool,
) -> Text:
    """Inline rollup handle shared by step groups and the sources list."""
    label = resolve_style("role.peer_strong" if active else "role.peer", no_color=no_color)
    chevron = resolve_style("focus", no_color=no_color) if focused else label
    out = Text()
    out.append(glyphs.expand_open if expanded else glyphs.expand_closed, style=chevron)
    out.append(" ")
    out.append(summary, style=label)
    if expanded:
        out.append(f" {glyphs.turn_rule} ", style=resolve_style("structure", no_color=no_color))
        out.append(
            "collapse", style=resolve_style("link" if active else "muted", no_color=no_color)
        )
    return _fit_line(out, cols)


def render_minimal_peer_row(
    item: PeerReportItem,
    *,
    cols: int,
    expanded: bool = False,
    active: bool = False,
    focused: bool = False,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> Text:
    """Render a minimal-mode inline chevron row/header for ``PeerCardWidget``."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    sep = " . " if ascii_mode else " · "
    hc_glyph = getattr(g, "hc_peer", "*" if ascii_mode else "◈")

    chev_style = resolve_style(
        "focus" if focused else ("role.peer_strong" if active else "role.peer"),
        no_color=is_no_color,
    )
    label_style = resolve_style("role.peer_strong" if active else "role.peer", no_color=is_no_color)
    peer_style = resolve_style("role.peer", no_color=is_no_color)
    muted_style = resolve_style("muted", no_color=is_no_color)
    rule_style = resolve_style("structure", no_color=is_no_color)
    action_style = resolve_style("link" if active else "muted", no_color=is_no_color)

    raw_lines = item.body.strip().splitlines()
    n_lines = len(raw_lines)
    sender_label = f"hc{sep}{item.sender}"

    out = Text()
    if expanded:
        out.append(g.expand_open, style=chev_style)
        out.append(f"{hc_glyph} ", style=peer_style)
        out.append(sender_label, style=label_style)
        if n_lines > 0:
            line_word = "line" if n_lines == 1 else "lines"
            out.append(f"{sep}{n_lines} {line_word}", style=muted_style)
        out.append(f" {g.turn_rule} ", style=rule_style)
        out.append("collapse", style=action_style)
        return _fit_line(out, cols)

    out.append(g.expand_closed, style=chev_style)
    out.append(f"{hc_glyph} ", style=peer_style)
    out.append(sender_label, style=peer_style)

    first_non_empty = next((ln.strip() for ln in raw_lines if ln.strip()), "")
    preview = (item.summary_line or "").strip() or first_non_empty
    suffix = ""
    if n_lines > 1:
        extra = n_lines - 1
        suffix = f" (+{extra} {'line' if extra == 1 else 'lines'})"

    safe_cols = max(1, cols)
    if preview:
        prefix_len = cell_len(out.plain) + 2
        suffix_len = cell_len(suffix)
        avail_for_preview = safe_cols - prefix_len - suffix_len
        if avail_for_preview >= 6:
            fitted_preview = truncate_text_cells(
                Text(preview, style=muted_style), avail_for_preview
            )
            out.append("  ", style=muted_style)
            out.append_text(fitted_preview)
            if suffix:
                out.append(suffix, style=muted_style)
        else:
            out.append(f"  {preview}", style=muted_style)
            if suffix:
                out.append(suffix, style=muted_style)
    elif suffix:
        out.append(suffix, style=muted_style)

    return _fit_line(out, safe_cols)


# ----------------------------------------------------------------------
# ANSI-16 Exporter
# ----------------------------------------------------------------------
