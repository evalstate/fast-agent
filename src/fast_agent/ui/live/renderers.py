"""Pure width-aware ANSI-16 renderers shared by ``WorkbenchApp`` and ``StreamSession``."""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len
from rich.console import Console
from rich.style import Style
from rich.text import Text

from fast_agent.ui.context_usage_display import resolve_context_severity
from fast_agent.ui.cost_display import format_cost
from fast_agent.ui.live.animation import (
    _BRAILLE_BASE as _BRAILLE_BASE,
)
from fast_agent.ui.live.animation import (
    _BRAILLE_DOT_BIT as _BRAILLE_DOT_BIT,
)
from fast_agent.ui.live.animation import (
    _CLOUD_PHASE_ANCHOR_TICK as _CLOUD_PHASE_ANCHOR_TICK,
)
from fast_agent.ui.live.animation import (
    SPINNER_FRAME_SECONDS as SPINNER_FRAME_SECONDS,
)
from fast_agent.ui.live.animation import (
    _diffuse_cloud_cycle_frames as _diffuse_cloud_cycle_frames,
)
from fast_agent.ui.live.animation import (
    _render_braille_lit as _render_braille_lit,
)
from fast_agent.ui.live.animation import (
    _weighted_dot_pop as _weighted_dot_pop,
)
from fast_agent.ui.live.animation import (
    current_spinner_tick as current_spinner_tick,
)
from fast_agent.ui.live.animation import (
    render_diffuse_cloud_frame as render_diffuse_cloud_frame,
)
from fast_agent.ui.live.cost_inspector import render_cost, turn_cost
from fast_agent.ui.live.inspector_view import (
    inference_turns,
    inspector_tab_bar,
    selected_turn_index,
)
from fast_agent.ui.live.markdown import (
    IncrementalMarkdownProseRenderer,
)
from fast_agent.ui.live.markdown import (
    MarkdownSegment as MarkdownSegment,
)
from fast_agent.ui.live.markdown import (
    _allocate_table_col_widths as _allocate_table_col_widths,
)
from fast_agent.ui.live.markdown import (
    _append_inline_md as _append_inline_md,
)
from fast_agent.ui.live.markdown import (
    _combine_styles as _combine_styles,
)
from fast_agent.ui.live.markdown import (
    _find_closing_delim as _find_closing_delim,
)
from fast_agent.ui.live.markdown import (
    _normalize_link_target as _normalize_link_target,
)
from fast_agent.ui.live.markdown import (
    _pad_aligned_cell as _pad_aligned_cell,
)
from fast_agent.ui.live.markdown import (
    _parse_bracket_span as _parse_bracket_span,
)
from fast_agent.ui.live.markdown import (
    _parse_paren_destination as _parse_paren_destination,
)
from fast_agent.ui.live.markdown import (
    _parse_pipe_row as _parse_pipe_row,
)
from fast_agent.ui.live.markdown import (
    _parse_table_alignments as _parse_table_alignments,
)
from fast_agent.ui.live.markdown import (
    _render_markdown_prose_text as _render_markdown_prose_text,
)
from fast_agent.ui.live.markdown import (
    _render_markdown_table as _render_markdown_table,
)
from fast_agent.ui.live.markdown import (
    _wrap_cell_text as _wrap_cell_text,
)
from fast_agent.ui.live.markdown import (
    extract_markdown_link_refs as extract_markdown_link_refs,
)
from fast_agent.ui.live.markdown import (
    split_markdown_fences as split_markdown_fences,
)
from fast_agent.ui.live.model import (
    AssistantProseItem,
    CompactionDelta,
    CopyArtifact,
    DelegatedReceiptEntry,
    ElicitationSheetRequest,
    ImageBlockItem,
    LifecycleNoticeItem,
    PeerReportItem,
    PluginPostTurnItem,
    ReasoningItem,
    SandboxCellItem,
    SandboxChildBatch,
    SandboxChildCall,
    SessionActivityStore,
    SubagentGroupItem,
    SubagentRow,
    ToolRowItem,
    TranscriptItem,
    TurnReceiptItem,
    TurnRecord,
    UserPromptItem,
    WorldStateSnapshot,
)
from fast_agent.ui.live.output_display import render_output_preview
from fast_agent.ui.live.rollup import (
    _CODE_READ_RE as _CODE_READ_RE,
)
from fast_agent.ui.live.rollup import (
    _CODE_SEARCH_RE as _CODE_SEARCH_RE,
)
from fast_agent.ui.live.rollup import (
    _CODE_WRITE_RE as _CODE_WRITE_RE,
)
from fast_agent.ui.live.rollup import (
    _EDIT_TOOL_NAMES as _EDIT_TOOL_NAMES,
)
from fast_agent.ui.live.rollup import (
    _HC_MANUAL_SUBCMDS as _HC_MANUAL_SUBCMDS,
)
from fast_agent.ui.live.rollup import (
    _INTERNAL_STATE_TOOLS as _INTERNAL_STATE_TOOLS,
)
from fast_agent.ui.live.rollup import (
    _PROCESS_LIFE_TOOL_NAMES as _PROCESS_LIFE_TOOL_NAMES,
)
from fast_agent.ui.live.rollup import (
    _RAW_HC_TERMINAL_ID_RE as _RAW_HC_TERMINAL_ID_RE,
)
from fast_agent.ui.live.rollup import (
    _READ_TOOL_NAMES as _READ_TOOL_NAMES,
)
from fast_agent.ui.live.rollup import (
    _SEARCH_TOOL_NAMES as _SEARCH_TOOL_NAMES,
)
from fast_agent.ui.live.rollup import (
    _SHELL_CMD_TOOL_NAMES as _SHELL_CMD_TOOL_NAMES,
)
from fast_agent.ui.live.rollup import (
    _SHELL_EXIT_TAG_RE as _SHELL_EXIT_TAG_RE,
)
from fast_agent.ui.live.rollup import (
    _SHELL_TOOL_NAMES as _SHELL_TOOL_NAMES,
)
from fast_agent.ui.live.rollup import (
    _add_unique as _add_unique,
)
from fast_agent.ui.live.rollup import (
    _append_result_preview_to_row as _append_result_preview_to_row,
)
from fast_agent.ui.live.rollup import (
    _code_writes_before_calls as _code_writes_before_calls,
)
from fast_agent.ui.live.rollup import (
    _decorate_step_rows as _decorate_step_rows,
)
from fast_agent.ui.live.rollup import (
    _emit_rollup_external_call as _emit_rollup_external_call,
)
from fast_agent.ui.live.rollup import (
    _emit_rollup_failure as _emit_rollup_failure,
)
from fast_agent.ui.live.rollup import (
    _emit_rollup_shell_group as _emit_rollup_shell_group,
)
from fast_agent.ui.live.rollup import (
    _extract_call_hc as _extract_call_hc,
)
from fast_agent.ui.live.rollup import (
    _extract_code_host_ops as _extract_code_host_ops,
)
from fast_agent.ui.live.rollup import (
    _flush_rollup_edits as _flush_rollup_edits,
)
from fast_agent.ui.live.rollup import (
    _flush_rollup_explore as _flush_rollup_explore,
)
from fast_agent.ui.live.rollup import (
    _flush_rollup_hc as _flush_rollup_hc,
)
from fast_agent.ui.live.rollup import (
    _flush_rollup_tool_shells as _flush_rollup_tool_shells,
)
from fast_agent.ui.live.rollup import (
    _fmt_rollup_duration as _fmt_rollup_duration,
)
from fast_agent.ui.live.rollup import (
    _format_file_list as _format_file_list,
)
from fast_agent.ui.live.rollup import (
    _format_process_lifecycle_label as _format_process_lifecycle_label,
)
from fast_agent.ui.live.rollup import (
    _format_rollup_external_label as _format_rollup_external_label,
)
from fast_agent.ui.live.rollup import (
    _MinimalRollupState as _MinimalRollupState,
)
from fast_agent.ui.live.rollup import (
    _process_rollup_non_shell_call as _process_rollup_non_shell_call,
)
from fast_agent.ui.live.rollup import (
    _process_rollup_sandbox_cell as _process_rollup_sandbox_cell,
)
from fast_agent.ui.live.rollup import (
    _process_rollup_tool_row as _process_rollup_tool_row,
)
from fast_agent.ui.live.rollup import (
    _record_rollup_hc_call as _record_rollup_hc_call,
)
from fast_agent.ui.live.rollup import (
    _short_rollup_file as _short_rollup_file,
)
from fast_agent.ui.live.rollup import (
    _short_shell_cmd as _short_shell_cmd,
)
from fast_agent.ui.live.rollup import (
    _step_has_body as _step_has_body,
)
from fast_agent.ui.live.rollup import (
    _strip_error_prefix as _strip_error_prefix,
)
from fast_agent.ui.live.rollup import (
    _thought_step_row as _thought_step_row,
)
from fast_agent.ui.live.rollup import (
    is_minimal_machinery_item as is_minimal_machinery_item,
)
from fast_agent.ui.live.rollup import (
    render_minimal_machinery_rollup as render_minimal_machinery_rollup,
)
from fast_agent.ui.live.rollup import (
    render_minimal_peer_row as render_minimal_peer_row,
)
from fast_agent.ui.live.rollup import (
    render_minimal_rollup_expanded_header as render_minimal_rollup_expanded_header,
)
from fast_agent.ui.live.rollup import (
    render_step_rows as render_step_rows,
)
from fast_agent.ui.live.rollup import (
    tool_row_body_text as tool_row_body_text,
)
from fast_agent.ui.live.search_display import search_heading, search_sources
from fast_agent.ui.live.status_bar import (
    _DEFAULT_AGENT_NAMES as _DEFAULT_AGENT_NAMES,
)
from fast_agent.ui.live.status_bar import (
    _MODEL_DATE_SUFFIX_RE as _MODEL_DATE_SUFFIX_RE,
)
from fast_agent.ui.live.status_bar import (
    _REASONING_GAUGE_MAP as _REASONING_GAUGE_MAP,
)
from fast_agent.ui.live.status_bar import (
    _VERBOSITY_GAUGE_MAP as _VERBOSITY_GAUGE_MAP,
)
from fast_agent.ui.live.status_bar import (
    _build_bar_alert as _build_bar_alert,
)
from fast_agent.ui.live.status_bar import (
    _build_live_code_rule as _build_live_code_rule,
)
from fast_agent.ui.live.status_bar import (
    _center_cell_str as _center_cell_str,
)
from fast_agent.ui.live.status_bar import (
    _clean_phase_detail as _clean_phase_detail,
)
from fast_agent.ui.live.status_bar import (
    _fit_line as _fit_line,
)
from fast_agent.ui.live.status_bar import (
    _flashing_cursor_visible as _flashing_cursor_visible,
)
from fast_agent.ui.live.status_bar import (
    _fmt_duration as _fmt_duration,
)
from fast_agent.ui.live.status_bar import (
    _fmt_live_seconds as _fmt_live_seconds,
)
from fast_agent.ui.live.status_bar import (
    _fmt_tokens as _fmt_tokens,
)
from fast_agent.ui.live.status_bar import (
    _format_bar_cache_warm as _format_bar_cache_warm,
)
from fast_agent.ui.live.status_bar import (
    _format_wait_elapsed as _format_wait_elapsed,
)
from fast_agent.ui.live.status_bar import (
    _join_left_right as _join_left_right,
)
from fast_agent.ui.live.status_bar import (
    _render_active_pulse as _render_active_pulse,
)
from fast_agent.ui.live.status_bar import (
    _short_model_name as _short_model_name,
)
from fast_agent.ui.live.status_bar import (
    _shorten_home_path as _shorten_home_path,
)
from fast_agent.ui.live.status_bar import (
    append_streaming_cursor as append_streaming_cursor,
)
from fast_agent.ui.live.status_bar import (
    build_expandable_pill as build_expandable_pill,
)
from fast_agent.ui.live.status_bar import (
    format_tool_progress as format_tool_progress,
)
from fast_agent.ui.live.status_bar import (
    render_assistant_turn_header as render_assistant_turn_header,
)
from fast_agent.ui.live.status_bar import (
    render_header_bar as render_header_bar,
)
from fast_agent.ui.live.status_bar import (
    render_shortcuts_card as render_shortcuts_card,
)
from fast_agent.ui.live.status_bar import (
    render_status_bar as render_status_bar,
)
from fast_agent.ui.live.styles import (
    ASCII_GLYPHS,
    DisclosureLevel,
    GlyphSet,
    IncrementalCodeHighlighter,
    highlight_code_ansi16,
    highlight_python_ansi16,
    make_link_style,
    no_color_enabled,
    render_context_gauge,
    render_trusted_markup_ansi16,
    resolve_glyph_set,
    resolve_style,
    sanitize_display_text,
    sanitize_rich_text_ansi16,
    step_done_style,
    truncate_text_cells,
    width_tier,
)
from fast_agent.ui.mcp_display import format_mcp_activity
from fast_agent.ui.turn_usage_display import (
    ReceiptRole,
    ReceiptSegment,
    format_receipt_cache_percentage,
    format_receipt_duration,
    format_receipt_tokens,
    receipt_cost_groups,
    receipt_money_segments,
)
from fast_agent.utils.count_display import format_bytes

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from fast_agent.ui.live.keymap_spec import InspectorTab
    from fast_agent.ui.live.model import RequestInferenceMetrics


@dataclass(slots=True)
class RenderedBlockPart:
    """One chrome or pure-payload segment of a rendered transcript item."""

    kind: Literal["chrome", "payload"]
    text: Text
    copy_artifact: CopyArtifact | None = None


def render_phase_ribbon(
    world: WorldStateSnapshot,
    turn: TurnRecord | None,
    *,
    cols: int,
    tick: int | None = None,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
    active_elicitation: ElicitationSheetRequest | None = None,
    show_interrupt_hint: bool = True,
) -> Text | None:
    """Render the active phase line framed by vertical spinner bars + elapsed time, or ``None`` when idle."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    safe_cols = max(1, cols)
    tier = width_tier(safe_cols)
    edge_s = resolve_style("code.edge", no_color=is_no_color)
    muted = resolve_style("muted", no_color=is_no_color)
    strong = resolve_style("strong", no_color=is_no_color)

    if active_elicitation is not None:
        line = Text()
        line.append(f"{g.needs_you} ", style=resolve_style("state.attention", no_color=is_no_color))
        line.append(active_elicitation.server_name, style=strong)
        line.append(" needs input · form below", style=muted)
        return _fit_line(line, safe_cols)

    if world.phase == "idle":
        return None

    pulse = _render_active_pulse(world, turn, cols=safe_cols, tick=tick, glyphs=g)
    pulse_s = resolve_style(
        "role.peer" if world.phase == "compacting" else "state.pulse",
        no_color=is_no_color,
    )

    phase_map = {
        "responding": "writing",
        "scripting": "writing",
    }
    phase_word = phase_map.get(world.phase, world.phase)

    started = turn.started_at if turn is not None else world.phase_started_at
    elapsed_str = _fmt_live_seconds(max(0.0, time.monotonic() - started))

    right = Text()
    if show_interrupt_hint:
        if safe_cols >= 76:
            right.append("esc to interrupt", style=muted)
        elif safe_cols >= 56:
            right.append("esc to stop", style=muted)
    right_len = cell_len(right.plain)

    line = Text()
    line.append(g.conduit_border_left, style=edge_s)
    line.append(pulse, style=pulse_s)
    line.append(g.conduit_border_right, style=edge_s)
    line.append(" ")
    line.append(phase_word, style=strong)

    clock_seg = f" · {elapsed_str}"
    if world.phase_detail and tier in ("s", "m", "l"):
        clean_detail = _clean_phase_detail(world.phase_detail)
        min_gap = 2 if right_len > 0 else 0
        detail_budget = (
            safe_cols - cell_len(line.plain) - cell_len(clock_seg) - right_len - min_gap - 3
        )
        if clean_detail and detail_budget >= 6:
            trimmed_detail = truncate_text_cells(Text(clean_detail), detail_budget).plain
            line.append(" · ", style=muted)
            line.append(trimmed_detail, style=muted)

    line.append(clock_seg, style=muted)

    if right_len > 0:
        fill_len = safe_cols - cell_len(line.plain) - right_len
        if fill_len >= 2:
            line.append(" " * fill_len)
            line.append_text(right)

    return _fit_line(line, safe_cols)


def render_composer_rule(
    world: WorldStateSnapshot,
    turn: TurnRecord | None,
    *,
    cols: int,
    tick: int | None = None,
    multiline: bool = False,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
    active_elicitation: ElicitationSheetRequest | None = None,
    toast: str | None = None,
) -> Text:
    """Render the 1-line slot above the composer (elicitation banner, multiline hint, or toast)."""
    if active_elicitation is not None:
        active_rule = render_phase_ribbon(
            world,
            turn,
            cols=cols,
            tick=tick,
            glyphs=glyphs,
            no_color=no_color,
            active_elicitation=active_elicitation,
        )
        if active_rule is not None:
            return active_rule
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    safe_cols = max(1, cols)
    muted = resolve_style("muted", no_color=is_no_color)

    right_mlt = Text()
    if multiline and safe_cols >= 40:
        sep = " . " if ascii_mode else " · "
        if safe_cols >= 64:
            mlt_label = f"multiline{sep}ctrl+j send{sep}shift/alt+enter newline{sep}ctrl+t"
        else:
            mlt_label = f"multiline{sep}ctrl+j send"
        right_mlt.append(mlt_label, style=muted)

    if toast:
        line = Text()
        line.append(toast, style=muted)
        rem = safe_cols - cell_len(line.plain) - cell_len(right_mlt.plain)
        if right_mlt.plain and rem >= 2:
            line.append(" " * rem)
            line.append_text(right_mlt)
        return _fit_line(line, safe_cols)

    if right_mlt.plain:
        fill = safe_cols - cell_len(right_mlt.plain)
        if fill >= 0:
            line = Text(" " * fill)
            line.append_text(right_mlt)
            return _fit_line(line, safe_cols)

    return Text("")


# ----------------------------------------------------------------------
# Transcript Item Renderers (Split Chrome / Pure Payload)
# ----------------------------------------------------------------------


def _render_sandbox_call_line(
    call: SandboxChildCall,
    *,
    cols: int,
    glyphs: GlyphSet,
    number: int | None = None,
    no_color: bool,
    is_last: bool = False,
    cell_completed: bool = False,
) -> Text:
    muted = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    arg_val_s = resolve_style("syntax.number", no_color=no_color)
    branch_s = resolve_style("tree.branch", no_color=no_color)
    fail_s = muted if cell_completed else resolve_style("state.fail", no_color=no_color)

    branch = glyphs.tree_last if is_last else glyphs.tree_mid
    line = Text()
    line.append(f" {branch} ", style=branch_s)

    if number is not None:
        line.append(f"#{number} ", style=muted)
    if call.state == "failed":
        line.append(f"{glyphs.fail} ", style=fail_s)
    if call.search is not None:
        line.append_text(
            search_heading(call.search, cols=max(1, cols - line.cell_len), no_color=no_color)
        )
        return _fit_line(line, cols)

    label = f"{call.server_name}.{call.tool_name}" if call.server_name else call.tool_name
    is_running = call.state in ("queued", "running")
    line.append(label, style=muted if is_running else text_s)
    if call.subject and call.subject != label:
        subject = call.subject.removeprefix(f"{label} ")
        if "=" in subject:
            k, v = subject.split("=", 1)
            line.append(f" {k}=", style=muted)
            line.append(v, style=muted if is_running else arg_val_s)
        else:
            line.append(f" {subject}", style=muted if is_running else text_s)
    if call.state == "failed":
        if call.error_text:
            line.append(f" · {call.error_text}", style=fail_s)
    elif call.state == "cancelled":
        line.append(" · cancelled", style=muted)
    elif call.result_summary:
        line.append(f" {glyphs.arrow_right} {call.result_summary}", style=muted)
    elif number is not None and call.state == "completed" and not call.full_result.strip():
        line.append(" · no retained text", style=muted)
    if call.duration_s is not None:
        dur = _fmt_duration(call.duration_s)
        if dur:
            line.append(f" · {dur}", style=muted)
    elif is_running:
        prog_text = format_tool_progress(
            call.progress_current,
            call.progress_total,
            call.progress_message,
        )
        if prog_text:
            line.append(f" · {prog_text}", style=muted)
        else:
            line.append("…", style=muted)
    return _fit_line(line, cols)


def _render_sandbox_batch_line(
    batch: SandboxChildBatch,
    *,
    cols: int,
    glyphs: GlyphSet,
    tick: int,
    no_color: bool,
    is_last: bool = False,
    cell_completed: bool = False,
) -> Text:
    _ = tick
    if len(batch.calls) == 1:
        return _render_sandbox_call_line(
            batch.calls[0],
            cols=cols,
            glyphs=glyphs,
            no_color=no_color,
            is_last=is_last,
            cell_completed=cell_completed,
        )

    muted = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    arg_val_s = resolve_style("syntax.number", no_color=no_color)
    branch_s = resolve_style("tree.branch", no_color=no_color)
    fail_s = muted if cell_completed else resolve_style("state.fail", no_color=no_color)

    branch = glyphs.tree_last if is_last else glyphs.tree_mid
    line = Text()
    line.append(f" {branch} ", style=branch_s)

    latest = batch.calls[-1]
    if latest.search is not None and all(c.search is not None for c in batch.calls):
        line.append("last: ", style=muted)
        line.append_text(
            search_heading(latest.search, cols=max(1, cols - line.cell_len), no_color=no_color)
        )
        return _fit_line(line, cols)

    # Folded multi-call batch
    ref: SandboxChildCall = batch.calls[0]
    label = f"{ref.server_name}.{ref.tool_name}" if ref.server_name else ref.tool_name
    is_running = batch.running_count > 0
    line.append(f"{label} ×{len(batch.calls)}", style=muted if is_running else text_s)
    if batch.running_count > 0:
        line.append(f" · {batch.completed_count}/{len(batch.calls)}…", style=muted)
        active_prog = next(
            (
                prog
                for c in reversed(batch.calls)
                if c.state in ("queued", "running")
                and (
                    prog := format_tool_progress(
                        c.progress_current, c.progress_total, c.progress_message
                    )
                )
            ),
            None,
        )
        if active_prog:
            line.append(f" · {active_prog}", style=muted)
    elif batch.failed_count > 0:
        ok_n = batch.completed_count
        if ok_n > 0:
            line.append(f" → {ok_n} ok", style=muted)
        line.append(f" · {glyphs.fail} {batch.failed_count} failed", style=fail_s)

    if batch.shared_args:
        for k, v in list(batch.shared_args.items())[:1]:
            line.append(f" · {k}=", style=muted)
            line.append(repr(v), style=arg_val_s)
    if batch.varying_key and batch.varying_values:
        vals = ", ".join(batch.varying_values[:3])
        if len(batch.varying_values) > 3:
            vals += ", …"
        line.append(f" · {batch.varying_key} [{vals}]", style=muted)

    durations = [c.duration_s for c in batch.calls if c.duration_s is not None]
    if durations:
        total_dur = _fmt_duration(sum(durations))
        if total_dur:
            line.append(f" · {total_dur}", style=muted)

    return _fit_line(line, cols)


def _render_sandbox_seal(
    cell: SandboxCellItem,
    *,
    cols: int,
    no_color: bool,
) -> Text | None:
    if cell.state not in ("completed", "failed", "cancelled"):
        return None
    stats: list[str] = []
    if dur := _fmt_duration(cell.duration_s, omit_tiny=True):
        stats.append(dur)
    if cell.call_count:
        stats.append(f"{cell.call_count} call{'s' if cell.call_count != 1 else ''}")
    if cell.state == "completed":
        if recovered := sum(c.state == "failed" for c in cell.calls):
            stats.append(f"{recovered} recovered")
    elif cell.error_line_no is not None:
        stats.append(f"line {cell.error_line_no}")
    if any(c.result_artifact for c in cell.calls):
        stats.append("tool results: /copy")
    if not stats:
        return None
    return _fit_line(
        Text(" " + " · ".join(stats), style=resolve_style("muted", no_color=no_color)), cols
    )


def _render_sandbox_cell_parts(
    cell: SandboxCellItem,
    *,
    cols: int,
    detail: DisclosureLevel,
    glyphs: GlyphSet,
    focused: bool,
    tick: int,
    sandbox_functions: Collection[str],
    no_color: bool,
    show_chevron: bool = True,
) -> list[RenderedBlockPart]:
    parts: list[RenderedBlockPart] = []
    muted = resolve_style("muted", no_color=no_color)
    fail_s = resolve_style("state.fail", no_color=no_color)

    # 1. Unified sympathetic step header (semantic verb phrase, zero reverse-video pill)
    user_expanded = cell.expanded and cell.auto_expanded_reason == "user"
    is_minimal_collapsed = detail == "minimal" and not user_expanded
    is_exp = False if is_minimal_collapsed else (cell.expanded or detail == "detail")
    # The result has its own row below. Don't echo it in the computed-step header.
    step_rows = render_step_rows(
        replace(cell, return_preview=None)
        if cell.return_preview and not is_minimal_collapsed
        else cell,
        cols=cols,
        detail=detail,
        open_=is_exp or (not is_minimal_collapsed and detail == "calm" and _step_has_body(cell)),
        interactive=show_chevron,
        active=focused,
        focused=focused,
        tick=tick,
        glyphs=glyphs,
        no_color=no_color,
    )
    if (
        not is_minimal_collapsed
        and cell.state == "completed"
        and len(step_rows) > 1
        and cell.calls
        and all(c.verb == "call" or c.search is not None for c in cell.calls)
    ):
        # Avoid listing all the tools twice, above and below the script.
        header = Text.assemble((f" {glyphs.done} ", step_done_style(detail, no_color=no_color)))
        header.append(f"sandbox {cell.cell_number}", style=muted)
        step_rows = [header]
    for step_row in step_rows:
        parts.append(RenderedBlockPart(kind="chrome", text=step_row))

    if is_minimal_collapsed:
        return parts

    # 2. Pure column-0 script payload (or retry diff)
    code_lines = cell.code.splitlines() if cell.code else []
    script_artifact = (
        CopyArtifact(
            item_id=cell.item_id,
            kind="script",
            label=f"sandbox {cell.cell_number} script",
            content=cell.code,
            language="python",
        )
        if cell.code.strip()
        else None
    )

    compact_diff = (
        bool(cell.retry_diff_lines)
        and len(cell.retry_diff_lines) <= 8
        and max((len(ln) for ln in cell.retry_diff_lines), default=0) <= 92
    )

    if compact_diff and not cell.expanded and detail == "calm":
        diff_text = highlight_code_ansi16(
            "\n".join(cell.retry_diff_lines),
            "diff",
            no_color=no_color,
        )
        parts.append(
            RenderedBlockPart(kind="payload", text=diff_text, copy_artifact=script_artifact)
        )
    elif cell.code:
        if (
            detail == "calm"
            and cell.state in ("streaming_code", "executing")
            and not cell.expanded
            and len(code_lines) > 8
        ):
            hidden_live = len(code_lines) - 8
            elision_live = Text(f" {glyphs.elision} +{hidden_live} lines", style=muted)
            tail_live_hl = highlight_python_ansi16(
                "\n".join(code_lines[-8:]),
                sandbox_functions=sandbox_functions,
                no_color=no_color,
            )
            parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(elision_live, cols)))
            parts.append(
                RenderedBlockPart(kind="payload", text=tail_live_hl, copy_artifact=script_artifact)
            )
        elif (
            detail == "calm"
            and cell.state == "completed"
            and not cell.expanded
            and len(code_lines) > 8
        ):
            head_src = "\n".join(code_lines[:4])
            tail_src = "\n".join(code_lines[-2:])
            head_hl = highlight_python_ansi16(
                head_src,
                sandbox_functions=sandbox_functions,
                no_color=no_color,
            )
            tail_hl = highlight_python_ansi16(
                tail_src,
                sandbox_functions=sandbox_functions,
                no_color=no_color,
            )
            hidden = len(code_lines) - 6
            elision = Text(f" {glyphs.elision} +{hidden} lines", style=muted)
            parts.append(
                RenderedBlockPart(kind="payload", text=head_hl, copy_artifact=script_artifact)
            )
            parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(elision, cols)))
            parts.append(RenderedBlockPart(kind="payload", text=tail_hl))
        else:
            highlighted = highlight_code_ansi16(
                cell.code,
                "python",
                sandbox_functions=sandbox_functions,
                no_color=no_color,
            )
            parts.append(
                RenderedBlockPart(kind="payload", text=highlighted, copy_artifact=script_artifact)
            )

    has_stdout = bool(cell.stdout_text.strip())
    # Use the same start-order numbers as fullscreen and the /copy picker.
    # Keep raw child bodies out of permanent scrollback unless the script
    # explicitly printed or returned them.
    for number, call in enumerate(cell.calls, 1):
        line = _render_sandbox_call_line(
            call,
            cols=cols,
            glyphs=glyphs,
            no_color=no_color,
            number=number,
            is_last=number == cell.call_count and not has_stdout,
            cell_completed=cell.state == "completed",
        )
        parts.append(RenderedBlockPart(kind="chrome", text=line))
        if call.search is not None:
            for source in search_sources(call.search, cols=cols - 5, no_color=no_color):
                parts.append(RenderedBlockPart(kind="chrome", text=Text.assemble("     ", source)))

    if has_stdout:
        stdout_art = CopyArtifact(
            item_id=f"{cell.item_id}:stdout",
            kind="output",
            label=f"sandbox {cell.cell_number} stdout",
            content=cell.stdout_text,
        )
        label = Text()
        label.append(f" {glyphs.tree_last} ", style=resolve_style("tree.branch", no_color=no_color))
        label.append("stdout", style=resolve_style("strong", no_color=no_color))
        if is_exp or cell.state == "failed":
            _, body, clipped = render_output_preview(
                cell.stdout_text.rstrip("\n"),
                copy_hint="/copy for full stdout",
                glyphs=glyphs,
                no_color=no_color,
            )
            label.append(
                f" · {cell.stdout_line_count} line{'s' if cell.stdout_line_count != 1 else ''}",
                style=muted,
            )
            if clipped:
                label.append(" · /copy for full stdout", style=muted)
            parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(label, cols)))
            parts.append(RenderedBlockPart(kind="payload", text=body, copy_artifact=stdout_art))
        else:
            first = next((s.strip() for s in cell.stdout_text[:2400].splitlines() if s.strip()), "")
            if cell.stdout_line_count > 1:
                label.append(f" · {cell.stdout_line_count} lines", style=muted)
            label.append(f"  {first}", style=resolve_style("text", no_color=no_color))
            parts.append(
                RenderedBlockPart(
                    kind="chrome", text=_fit_line(label, cols), copy_artifact=stdout_art
                )
            )

    if is_exp and (result := cell.result_artifact):
        label, body, _ = render_output_preview(
            result.content,
            copy_hint="/copy for full result",
            glyphs=glyphs,
            no_color=no_color,
        )
        label.stylize(resolve_style("strong", no_color=no_color), 0, len(" result"))
        parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(label, cols)))
        parts.append(RenderedBlockPart(kind="payload", text=body, copy_artifact=result))
    elif cell.return_preview:
        label = Text.assemble((" result  ", resolve_style("strong", no_color=no_color)))
        label.append(cell.return_preview, style=resolve_style("text", no_color=no_color))
        parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(label, cols)))

    # 5. Separate error traceback (dim traceback lines, capped in calm mode)
    err_tb = cell.error_traceback or ""
    is_redundant_tool_tb = (
        detail == "calm"
        and cell.auto_expanded_reason == "failure"
        and bool(cell.error_headline)
        and err_tb.count('File "') <= 1
        and "<python-input-" in err_tb
    )
    if (
        cell.state == "failed"
        and cell.error_traceback
        and (cell.expanded or detail == "detail")
        and not is_redundant_tool_tb
    ):
        err_art = CopyArtifact(
            item_id=f"{cell.item_id}:error",
            kind="error",
            label=f"sandbox {cell.cell_number} error",
            content=cell.error_traceback,
        )
        parts.append(RenderedBlockPart(kind="chrome", text=Text(" error", style=fail_s)))
        tb_lines = cell.error_traceback.splitlines()
        tb_shown = (
            "\n".join(tb_lines[-4:])
            if detail == "calm" and len(tb_lines) > 4
            else cell.error_traceback
        )
        parts.append(
            RenderedBlockPart(
                kind="payload",
                text=Text(
                    tb_shown,
                    style=muted,
                    no_wrap=False,
                ),
                copy_artifact=err_art,
            )
        )
    # 6. Crisp seal jewel at bottom
    seal = _render_sandbox_seal(cell, cols=cols, no_color=no_color)
    if seal is not None:
        parts.append(RenderedBlockPart(kind="chrome", text=seal))

    return parts


_USER_BLOCKQUOTE_RE = re.compile(r"^\s*(>+)\s?(.*)$")


def render_user_prompt_markdown(
    text: str,
    *,
    cols: int,
    attachments: Sequence[str] = (),
    glyphs: GlyphSet | None = None,
    no_color: bool = False,
) -> Text:
    """Render user prompt prose with inline markdown, fenced code, blockquotes, and attachment chips."""
    _ = cols
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    strong_s = resolve_style("strong", no_color=no_color)
    emph_s = resolve_style("emph", no_color=no_color)
    muted_s = resolve_style("muted", no_color=no_color)
    peer_s = resolve_style("role.peer", no_color=no_color)

    chip_prefix = "[img] " if ascii_mode else "▣ "
    chips_str = "  ".join(f"{chip_prefix}{a}" for a in attachments) if attachments else ""

    if not text.strip() and chips_str:
        return Text(chips_str, style=peer_s)

    logical_lines: list[Text] = []
    last_was_fence = False
    segments = split_markdown_fences(text, streaming=False)
    if not segments:
        logical_lines.append(Text(""))
    else:
        for seg in segments:
            if seg.kind == "prose":
                last_was_fence = False
                prose_lines = seg.text.splitlines()
                if not prose_lines:
                    logical_lines.append(Text(""))
                for raw_ln in prose_lines:
                    bq = _USER_BLOCKQUOTE_RE.match(raw_ln)
                    line_t = Text()
                    if bq is not None:
                        quote_bar = "| " if ascii_mode else f"{g.rail} "
                        line_t.append(quote_bar, style=muted_s)
                        _append_inline_md(line_t, bq.group(2), no_color=no_color, base_style=emph_s)
                    else:
                        _append_inline_md(line_t, raw_ln, no_color=no_color, base_style=strong_s)
                    logical_lines.append(line_t)
            else:
                last_was_fence = True
                if seg.language:
                    logical_lines.append(Text(seg.language, style=muted_s))
                code_t = highlight_code_ansi16(
                    seg.text.rstrip("\n"), seg.language or "text", no_color=no_color
                )
                logical_lines.extend(code_t.split("\n"))

    if chips_str:
        if last_was_fence or not logical_lines:
            logical_lines.append(Text(chips_str, style=peer_s))
        else:
            logical_lines[-1].append(f"  {chips_str}", style=peer_s)

    out = Text()
    for idx, ln in enumerate(logical_lines):
        if idx > 0:
            out.append("\n")
        out.append_text(ln)
    return out


_FOOTER_CHIP_COUNT_X_RE = re.compile(r" x(\d+\b)")


def render_footer_chips_line(
    chips: Sequence[str],
    *,
    cols: int | None = None,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> Text:
    """Format footer chips with a subdued ``  ◇ `` (``  * `` ASCII) prefix and unicode ``×`` counts."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    muted = resolve_style("muted", no_color=is_no_color)
    prefix = "  * " if ascii_mode else "  ◇ "
    sep_chips = " . " if ascii_mode else " · "
    formatted = (
        list(chips) if ascii_mode else [_FOOTER_CHIP_COUNT_X_RE.sub(r" ×\1", c) for c in chips]
    )
    out = Text(f"{prefix}{sep_chips.join(formatted)}", style=muted)
    if cols is not None:
        return _fit_line(out, cols)
    return out


def render_image_caption(
    item: ImageBlockItem,
    *,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> Text:
    """Render the same attachment line in fullscreen and permanent scrollback."""
    ascii_mode = (glyphs or resolve_glyph_set()) is ASCII_GLYPHS
    sep = " . " if ascii_mode else " · "
    muted = resolve_style("muted", no_color=no_color)
    title = item.caption or item.label
    # Only unwrap the terminal renderer's generated labels, not producer captions.
    numbered = re.fullmatch(r"\[IMAGE (\d+): image/[^,]+, \d+ bytes(?:, .*)?\]", title)
    named = re.fullmatch(r"\[IMAGE: (.+), image/[^,]+, \d+ bytes\]", title)
    if numbered:
        title = f"Image {numbered[1]}"
    elif named:
        title = named[1]

    fmt = item.mime_type.partition(";")[0].removeprefix("image/").removesuffix("+xml")
    fmt = sanitize_display_text(fmt, preserve_newlines=False).upper()
    target = _normalize_link_target(item.uri) if item.uri else ""
    link = make_link_style(target, no_color=no_color) if target else None
    accent = resolve_style("role.peer", no_color=no_color)
    cap = Text(style=Style(link=link.link) if link else "")
    cap.append("[img] " if ascii_mode else "▣ ", style=accent)
    cap.append(title or "Image", style=link or resolve_style("strong", no_color=no_color))
    cap.append(sep, style=muted)
    cap.append(fmt, style=accent)
    cap.append(f"{sep}{format_bytes(len(item.data))}", style=muted)
    if item.uri and item.uri not in title:
        cap.append(sep, style=muted)
        cap.append(item.uri, style=link or muted)
    return cap


def _indent_rich_text(text: Text, spaces: int = 3) -> Text:
    if spaces <= 0:
        return text
    pad = " " * spaces
    lines = text.split("\n", include_separator=False)
    out = Text(no_wrap=text.no_wrap)
    for idx, ln in enumerate(lines):
        if idx > 0:
            out.append("\n")
        if ln.plain:
            out.append(pad)
            out.append_text(ln)
    return out


def _wrap_and_indent_text(
    body: str,
    *,
    cols: int,
    indent: int = 3,
    style: Style,
) -> Text:
    inner_cols = max(16, cols - indent)
    pad = " " * indent if indent > 0 else ""
    out = Text(no_wrap=False)
    first = True
    for raw_ln in body.split("\n"):
        if not raw_ln:
            if not first:
                out.append("\n")
            first = False
            continue
        wrapped = _wrap_cell_text(Text(raw_ln, style=style), inner_cols)
        for seg in wrapped:
            if not first:
                out.append("\n")
            if pad:
                out.append(pad)
            out.append_text(seg)
            first = False
    return out


class IncrementalProseTailCache:
    """Per-item incremental tail renderer for unsealed ``AssistantProseItem`` blocks."""

    def __init__(self) -> None:
        self._config_key: tuple[int, bool, GlyphSet, tuple[str, ...]] | None = None
        self._seg_caches: list[
            tuple[
                Literal["prose", "fence"],
                IncrementalMarkdownProseRenderer | IncrementalCodeHighlighter,
            ]
        ] = []

    def render_tail_lines(
        self,
        item: AssistantProseItem,
        *,
        cols: int,
        glyphs: GlyphSet | None = None,
        sandbox_functions: Collection[str] = (),
        no_color: bool | None = None,
        extra_link_refs: Mapping[str, str] | None = None,
    ) -> list[Text] | None:
        if item.rich_text is not None:
            return None
        src = item.markdown_text
        if "\x1b" in src or "\r" in src:
            return None

        is_no_color = bool(no_color_enabled() if no_color is None else no_color)
        g = glyphs or resolve_glyph_set()
        fns_key = tuple(sorted(sandbox_functions)) if sandbox_functions else ()
        cfg = (cols, is_no_color, g, fns_key)
        if self._config_key != cfg:
            self._config_key = cfg
            self._seg_caches = []

        is_streaming = bool(item.streaming and not item.finalized)
        cursor_on = _flashing_cursor_visible() if is_streaming else False
        md_segments = split_markdown_fences(src, streaming=is_streaming)
        if not md_segments:
            tail_t = Text()
            if is_streaming:
                append_streaming_cursor(tail_t, glyphs=g, no_color=is_no_color, visible=cursor_on)
            out_empty: list[Text] = [tail_t]
            if item.footer_chips and not is_streaming:
                chip_t = render_footer_chips_line(
                    item.footer_chips, cols=cols, glyphs=g, no_color=is_no_color
                )
                out_empty.append(chip_t)
            return out_empty

        if len(self._seg_caches) > len(md_segments):
            del self._seg_caches[len(md_segments) :]

        doc_refs: dict[str, str] | None = None
        if extra_link_refs or (len(md_segments) > 1 and "]:" in src):
            merged = dict(extra_link_refs) if extra_link_refs else {}
            if "]:" in src:
                merged.update(extract_markdown_link_refs(src, complete_lines_only=is_streaming))
            doc_refs = merged or None

        out: list[Text] = []
        last_seg_idx = len(md_segments) - 1
        for seg_idx, seg in enumerate(md_segments):
            is_last = seg_idx == last_seg_idx
            if seg_idx < len(self._seg_caches) and self._seg_caches[seg_idx][0] == seg.kind:
                seg_cache = self._seg_caches[seg_idx][1]
            else:
                del self._seg_caches[seg_idx:]
                seg_cache = (
                    IncrementalMarkdownProseRenderer()
                    if seg.kind == "prose"
                    else IncrementalCodeHighlighter()
                )
                self._seg_caches.append((seg.kind, seg_cache))

            if seg.kind == "prose":
                assert isinstance(seg_cache, IncrementalMarkdownProseRenderer)
                prose_lines = seg_cache.render_lines(
                    seg.text,
                    cols=cols,
                    no_color=is_no_color,
                    streaming=is_streaming and is_last,
                    extra_link_refs=doc_refs,
                )
                is_ref_only_empty = (
                    len(md_segments) > 1
                    and len(prose_lines) == 1
                    and not prose_lines[0].plain
                    and "]:" in seg.text
                )
                if is_streaming and is_last:
                    if is_ref_only_empty and out:
                        last_ln = out[-1].copy()
                        append_streaming_cursor(
                            last_ln, glyphs=g, no_color=is_no_color, visible=cursor_on
                        )
                        out[-1] = last_ln
                    else:
                        last_ln = prose_lines[-1].copy()
                        append_streaming_cursor(
                            last_ln, glyphs=g, no_color=is_no_color, visible=cursor_on
                        )
                        out.extend(prose_lines[:-1])
                        out.append(last_ln)
                elif not is_ref_only_empty:
                    out.extend(prose_lines)
            else:
                assert isinstance(seg_cache, IncrementalCodeHighlighter)
                rule_label = (
                    f"{seg.language} · {seg.title}"
                    if seg.language and seg.title
                    else (seg.language or seg.title)
                )
                if rule_label:
                    out.append(
                        _build_live_code_rule(rule_label, cols=cols, glyphs=g, no_color=is_no_color)
                    )
                code_lines = seg_cache.render_lines(
                    seg.text,
                    seg.language,
                    sandbox_functions=fns_key,
                    no_color=is_no_color,
                )
                if is_streaming and is_last:
                    last_ln = code_lines[-1].copy()
                    append_streaming_cursor(
                        last_ln, glyphs=g, no_color=is_no_color, visible=cursor_on
                    )
                    out.extend(code_lines[:-1])
                    out.append(last_ln)
                else:
                    out.extend(code_lines)

        if item.footer_chips and not is_streaming:
            chip_t = render_footer_chips_line(
                item.footer_chips, cols=cols, glyphs=g, no_color=is_no_color
            )
            if "\x1b" in chip_t.plain or "\r" in chip_t.plain:
                return None
            out.append(chip_t)
        return out


def notice_message(item: LifecycleNoticeItem, detail: DisclosureLevel, cols: int) -> str:
    """Keep compact acknowledgements on one line without clipping accompanying task updates."""
    if detail == "detail" or item.compact_message is None:
        return item.message
    heading, sep, body = item.compact_message.partition("\n")
    return truncate_text_cells(Text(heading), cols).plain + sep + body


def render_item_parts(
    item: TranscriptItem,
    *,
    cols: int,
    detail: DisclosureLevel = "calm",
    glyphs: GlyphSet | None = None,
    focused: bool = False,
    tick: int = 0,
    sandbox_functions: Collection[str] = (),
    no_color: bool | None = None,
    show_chevron: bool = True,
    extra_link_refs: Mapping[str, str] | None = None,
) -> list[RenderedBlockPart]:
    """Render any ``TranscriptItem`` into chrome and pure-payload parts."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    muted = resolve_style("muted", no_color=is_no_color)
    focus_s = resolve_style("focus", no_color=is_no_color)

    # `none` is receipt-only; every other renderer keeps minimal semantics.
    if detail == "none" and not isinstance(item, (TurnReceiptItem, PluginPostTurnItem)):
        detail = "minimal"

    if isinstance(item, UserPromptItem):
        user_rail_s = resolve_style("role.user_strong", no_color=is_no_color)
        prefix_cols = 4 if focused else 2
        wrap_w = max(8, cols - prefix_cols)
        body_t = render_user_prompt_markdown(
            item.text,
            cols=wrap_w,
            attachments=item.attachments,
            glyphs=g,
            no_color=is_no_color,
        )
        wrapped_physical: list[Text] = []
        for logical_t in body_t.split("\n"):
            wrapped_physical.extend(_wrap_cell_text(logical_t, wrap_w))
        if not wrapped_physical:
            wrapped_physical = [Text()]
        out_prompt = Text(no_wrap=True)
        for p_idx, phys_ln in enumerate(wrapped_physical):
            if p_idx > 0:
                out_prompt.append("\n")
            if focused:
                out_prompt.append(
                    f"{g.menu_cursor} " if p_idx == 0 else "  ",
                    style=focus_s,
                )
            out_prompt.append(f"{g.rail} ", style=user_rail_s)
            out_prompt.append_text(phys_ln)
        return [RenderedBlockPart(kind="payload", text=out_prompt)]

    if isinstance(item, PeerReportItem):
        lines = item.body.splitlines()
        show_body = item.expanded or detail == "detail" or (detail == "calm" and len(lines) <= 6)
        hdr = build_expandable_pill(
            f"hc · {item.sender}",
            expanded=show_body,
            active=focused,
            interactive=show_chevron,
            glyphs=g,
            no_color=is_no_color,
        )
        if item.summary_line and not show_body:
            hdr.append(f"  {item.summary_line}", style=muted)
        parts: list[RenderedBlockPart] = [
            RenderedBlockPart(kind="chrome", text=_fit_line(hdr, cols))
        ]
        if show_body and item.body:
            art = CopyArtifact(
                item_id=item.item_id,
                kind="peer",
                label=f"peer {item.sender}",
                content=item.body,
            )
            parts.append(
                RenderedBlockPart(
                    kind="payload",
                    text=Text(item.body, no_wrap=False),
                    copy_artifact=art,
                )
            )
        elif not show_body and len(lines) > 6:
            elision = Text(f"  {g.elision} +{len(lines)} lines", style=muted)
            parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(elision, cols)))
        return parts

    if isinstance(item, LifecycleNoticeItem):
        if item.rich_text is not None:
            rich = sanitize_rich_text_ansi16(item.rich_text, no_color=is_no_color)
            if item.count > 1:
                rich.append(f" ×{item.count}", style=muted)
            return [RenderedBlockPart(kind="payload", text=rich)]
        if item.compaction is not None:
            c_lines = render_compaction_notice_lines(
                item,
                cols=cols,
                detail=detail,
                glyphs=g,
                no_color=is_no_color,
            )
            return [RenderedBlockPart(kind="chrome", text=ln) for ln in c_lines]
        web_glyph = "*" if g is ASCII_GLYPHS else "◇"
        glyph, slot = {
            "hc_notice": (g.wake, "role.peer"),
            "compaction": (g.compacted, "state.attention"),
            "mcp_notice": (g.done_dot, "role.tool"),
            "web": (web_glyph, "role.peer"),
            "info": (g.done_dot, "muted"),
            "warning": (g.needs_you, "state.attention"),
            "error": (g.fail, "state.fail"),
        }.get(item.kind, (g.done_dot, "muted"))
        glyph_style = resolve_style(slot, no_color=is_no_color)
        msg_style = resolve_style(
            "role.system"
            if item.kind == "compaction"
            else (slot if item.kind in ("warning", "error", "web") else "muted"),
            no_color=is_no_color,
        )
        body_w = max(8, cols - 2)
        body = Text(notice_message(item, detail, body_w), style=msg_style)
        if item.count > 1:
            body.append(f" (×{item.count})", style=muted)
        wrapped = _wrap_cell_text(body, body_w)
        out = Text()
        for idx_ln, ln in enumerate(wrapped):
            if idx_ln > 0:
                out.append("\n  ")
            else:
                out.append(f"{glyph} ", style=glyph_style)
            out.append_text(ln)
        return [RenderedBlockPart(kind="payload", text=out)]

    if isinstance(item, ReasoningItem):
        is_exp = (not item.streaming) and (item.expanded or detail == "detail")
        step_rows = render_step_rows(
            item,
            cols=cols,
            detail=detail,
            open_=is_exp,
            interactive=show_chevron,
            active=focused,
            focused=focused,
            tick=tick,
            glyphs=g,
            no_color=is_no_color,
        )
        parts = [RenderedBlockPart(kind="chrome", text=r) for r in step_rows]
        if is_exp and item.text.strip():
            inner_cols = max(16, cols - 3)
            body_t = _render_markdown_prose_text(
                item.text.rstrip("\n"), cols=inner_cols, no_color=is_no_color
            )
            body_t.stylize(muted)
            parts.append(RenderedBlockPart(kind="payload", text=_indent_rich_text(body_t, 3)))
        return parts

    if isinstance(item, SandboxCellItem):
        return _render_sandbox_cell_parts(
            item,
            cols=cols,
            detail=detail,
            glyphs=g,
            focused=focused,
            tick=tick,
            sandbox_functions=sandbox_functions,
            no_color=is_no_color,
            show_chevron=show_chevron,
        )

    if isinstance(item, ToolRowItem):
        has_diff = item.file_edit is not None and bool(item.file_edit.diff_lines)
        show_diff = has_diff and (item.expanded or detail in ("calm", "detail"))
        is_exp = (
            item.expanded
            or detail == "detail"
            or (detail == "calm" and (item.state == "failed" or has_diff))
        )
        step_rows = render_step_rows(
            item,
            cols=cols,
            detail=detail,
            open_=is_exp,
            interactive=show_chevron,
            active=focused,
            focused=focused,
            tick=tick,
            glyphs=g,
            no_color=is_no_color,
        )
        parts = [RenderedBlockPart(kind="chrome", text=r) for r in step_rows]
        if show_diff:
            if is_exp and item.state == "failed" and item.error_text:
                err_clean = item.error_text.rstrip("\n")
                err_art = CopyArtifact(
                    item_id=item.item_id,
                    kind="error",
                    label=f"{item.verb} {item.subject}".strip(),
                    content=err_clean,
                )
                err_t = _wrap_and_indent_text(
                    err_clean,
                    cols=cols,
                    indent=3,
                    style=resolve_style("state.fail", no_color=is_no_color),
                )
                parts.append(
                    RenderedBlockPart(
                        kind="payload",
                        text=err_t,
                        copy_artifact=err_art,
                    )
                )
            parts.extend(
                render_tool_diff_parts(
                    item,
                    cols=cols,
                    detail=detail,
                    glyphs=g,
                    no_color=is_no_color,
                    interactive=show_chevron,
                    focused=focused,
                    indent=3,
                )
            )
        elif is_exp:
            body = tool_row_body_text(item).rstrip("\n")
            if body:
                art = CopyArtifact(
                    item_id=item.item_id,
                    kind="error" if item.state == "failed" else "output",
                    label=f"{item.verb} {item.subject}".strip(),
                    content=item.result_text or body,
                )
                if item.state == "completed" and not show_chevron:
                    # Keep logical lines intact for native terminal reflow and selection.
                    label, body_t, clipped = render_output_preview(
                        body, copy_hint="/copy for full result", glyphs=g, no_color=is_no_color
                    )
                    if clipped:
                        parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(label, cols)))
                else:
                    style = resolve_style(
                        "state.fail" if item.state == "failed" else "text", no_color=is_no_color
                    )
                    body_t = _wrap_and_indent_text(body, cols=cols, indent=3, style=style)
                parts.append(
                    RenderedBlockPart(
                        kind="payload",
                        text=body_t,
                        copy_artifact=art,
                    )
                )
        return parts

    if isinstance(item, SubagentGroupItem):
        return render_subagent_group_parts(
            item,
            cols=cols,
            detail=detail,
            glyphs=g,
            focused=focused,
            tick=tick,
            no_color=is_no_color,
            show_chevron=show_chevron,
        )

    if isinstance(item, AssistantProseItem):
        if item.rich_text is not None:
            rich_t = sanitize_rich_text_ansi16(item.rich_text, no_color=is_no_color)
            art = (
                CopyArtifact(
                    item_id=item.item_id,
                    kind="prose",
                    label="assistant output",
                    content=rich_t.plain,
                )
                if rich_t.plain.strip()
                else None
            )
            rich_parts = [RenderedBlockPart(kind="payload", text=rich_t, copy_artifact=art)]
            if item.footer_chips:
                chip_t = render_footer_chips_line(
                    item.footer_chips, cols=cols, glyphs=g, no_color=is_no_color
                )
                rich_parts.append(RenderedBlockPart(kind="chrome", text=chip_t))
            return rich_parts

        parts: list[RenderedBlockPart] = []
        src = item.markdown_text
        is_streaming = bool(item.streaming and not item.finalized)
        md_segments = split_markdown_fences(src, streaming=is_streaming)
        cursor_on = _flashing_cursor_visible() if is_streaming else False
        if not md_segments:
            tail_t = Text()
            if is_streaming:
                append_streaming_cursor(tail_t, glyphs=g, no_color=is_no_color, visible=cursor_on)
            empty_parts = [RenderedBlockPart(kind="payload", text=tail_t)]
            if item.footer_chips and not is_streaming:
                chip_t = render_footer_chips_line(
                    item.footer_chips, cols=cols, glyphs=g, no_color=is_no_color
                )
                empty_parts.append(RenderedBlockPart(kind="chrome", text=chip_t))
            return empty_parts

        prose_art = (
            CopyArtifact(
                item_id=item.item_id,
                kind="prose",
                label="assistant response",
                content=src,
                language="markdown",
            )
            if src.strip()
            else None
        )
        doc_refs: dict[str, str] | None = None
        if extra_link_refs or (len(md_segments) > 1 and "]:" in src):
            merged = dict(extra_link_refs) if extra_link_refs else {}
            if "]:" in src:
                merged.update(extract_markdown_link_refs(src, complete_lines_only=is_streaming))
            doc_refs = merged or None

        fence_idx = 0
        last_prose_part_idx: int | None = None
        last_seg_idx = len(md_segments) - 1
        for seg_idx, seg in enumerate(md_segments):
            is_last = seg_idx == last_seg_idx
            if seg.kind == "prose":
                prose_t = _render_markdown_prose_text(
                    seg.text,
                    cols=cols,
                    no_color=is_no_color,
                    streaming=is_streaming and is_last,
                    extra_link_refs=doc_refs,
                )
                if (
                    len(md_segments) > 1
                    and not prose_t.plain
                    and "]:" in seg.text
                    and not (is_streaming and is_last and not parts)
                ):
                    if is_streaming and is_last and parts:
                        prev_p = parts[-1]
                        cur_t = prev_p.text.copy()
                        append_streaming_cursor(
                            cur_t, glyphs=g, no_color=is_no_color, visible=cursor_on
                        )
                        parts[-1] = RenderedBlockPart(
                            kind=prev_p.kind,
                            text=cur_t,
                            copy_artifact=prev_p.copy_artifact,
                        )
                    continue
                if is_streaming and is_last:
                    append_streaming_cursor(
                        prose_t, glyphs=g, no_color=is_no_color, visible=cursor_on
                    )
                last_prose_part_idx = len(parts)
                parts.append(
                    RenderedBlockPart(
                        kind="payload",
                        text=prose_t,
                        copy_artifact=prose_art if is_last else None,
                    )
                )
            else:
                rule_label = (
                    f"{seg.language} · {seg.title}"
                    if seg.language and seg.title
                    else (seg.language or seg.title)
                )
                if rule_label:
                    parts.append(
                        RenderedBlockPart(
                            kind="chrome",
                            text=_build_live_code_rule(
                                rule_label, cols=cols, glyphs=g, no_color=is_no_color
                            ),
                        )
                    )
                art = CopyArtifact(
                    item_id=f"{item.item_id}:fence:{fence_idx}",
                    kind="code_fence",
                    label=f"{seg.language or 'code'} block",
                    content=seg.text,
                    language=seg.language or None,
                )
                code_t = highlight_code_ansi16(
                    seg.text,
                    seg.language,
                    sandbox_functions=sandbox_functions,
                    no_color=is_no_color,
                )
                if is_streaming and is_last:
                    append_streaming_cursor(
                        code_t, glyphs=g, no_color=is_no_color, visible=cursor_on
                    )
                parts.append(
                    RenderedBlockPart(
                        kind="payload",
                        text=code_t,
                        copy_artifact=art,
                    )
                )
                fence_idx += 1
        if (
            prose_art is not None
            and last_prose_part_idx is not None
            and not any(p.copy_artifact is prose_art for p in parts)
        ):
            prev_prose = parts[last_prose_part_idx]
            parts[last_prose_part_idx] = RenderedBlockPart(
                kind=prev_prose.kind,
                text=prev_prose.text,
                copy_artifact=prose_art,
            )
        if item.footer_chips and not is_streaming:
            chip_t = render_footer_chips_line(
                item.footer_chips, cols=cols, glyphs=g, no_color=is_no_color
            )
            parts.append(RenderedBlockPart(kind="chrome", text=chip_t))
        return parts

    if isinstance(item, ImageBlockItem):
        cap = Text("  ")
        cap.append_text(render_image_caption(item, glyphs=g, no_color=is_no_color))
        return [RenderedBlockPart(kind="chrome", text=_fit_line(cap, cols))]

    if isinstance(item, TurnReceiptItem):
        return [
            RenderedBlockPart(kind="chrome", text=line)
            for line in render_turn_receipt_lines(
                item, cols=cols, disclosure=detail, glyphs=g, no_color=is_no_color
            )
        ]

    if isinstance(item, PluginPostTurnItem):
        if detail == "none":
            return []
        return [
            RenderedBlockPart(kind="chrome", text=line)
            for line in render_plugin_post_turn_lines(item, cols=cols, no_color=is_no_color)
        ]

    return []


# ----------------------------------------------------------------------
# End-of-turn receipt ("R2 words") and plugin post-turn lines
# ----------------------------------------------------------------------

_RECEIPT_ROLE_STYLES: dict[ReceiptRole, str] = {
    "edge": "code.edge",
    "muted": "muted",
    "text": "text",
    "warn": "state.warn_dim",
    "critical": "state.fail_dim",
    "fail": "state.fail",
}
_RECEIPT_INDENT = "   "

type _ReceiptField = list[ReceiptSegment]


def _receipt_line(
    lead: ReceiptSegment,
    fields: Sequence[_ReceiptField],
    *,
    cols: int,
    sep: str,
    no_color: bool,
) -> Text:
    line = Text(no_wrap=True)
    segments: list[ReceiptSegment] = [lead]
    for idx, fld in enumerate(fields):
        if idx:
            segments.append((sep, "muted"))
        segments.extend(fld)
    for seg_text, role in segments:
        line.append(seg_text, style=resolve_style(_RECEIPT_ROLE_STYLES[role], no_color=no_color))
    return _fit_line(line, cols)


def _receipt_fields_width(fields: Sequence[_ReceiptField], sep: str) -> int:
    body = sep.join("".join(seg_text for seg_text, _ in fld) for fld in fields)
    return len(_RECEIPT_INDENT) + cell_len(body)


def _receipt_has_content(item: TurnReceiptItem) -> bool:
    return bool(
        item.input_tokens
        or item.output_tokens
        or item.tool_calls
        or item.context_used_pct is not None
        or item.cache_busted
        or item.cancelled
        or item.error_summary
        or item.delegated
        or item.cost_status != "unpriced"
    )


def _receipt_headline_fields(
    item: TurnReceiptItem,
    *,
    compact_cache: bool,
    show_tools: bool,
    show_worker_breakdown: bool = True,
    show_session: bool,
    show_unpriced: bool,
    ascii_only: bool,
) -> list[_ReceiptField]:
    fields: list[_ReceiptField] = []
    if item.wall_time_s > 0:
        fields.append([(format_receipt_duration(item.wall_time_s), "text")])
    if item.cancelled:
        fields.append([("cancelled", "warn")])
    elif item.error_summary:
        fields.append([(item.error_summary, "fail")])
    if show_tools and item.tool_calls > 0:
        fields.append(
            [
                (str(item.tool_calls), "text"),
                (" tool" if item.tool_calls == 1 else " tools", "muted"),
            ]
        )

    if item.input_tokens > 0:
        in_field: _ReceiptField = [
            (format_receipt_tokens(item.input_tokens), "text"),
            (" in", "muted"),
        ]
        pct = item.cache_hit_pct
        if pct is not None and (item.cached_input_tokens > 0 or pct > 0 or item.cache_busted):
            if item.cache_busted and item.cached_input_tokens == 0:
                in_field.append((" (miss)" if compact_cache else ", cache miss", "warn"))
            else:
                pct_s = format_receipt_cache_percentage(pct)
                if item.cache_busted or pct < 50.0:
                    in_field.append(
                        (f" ({pct_s})" if compact_cache else f", {pct_s} cached", "warn")
                    )
                elif compact_cache:
                    in_field += [(" (", "muted"), (pct_s, "text"), (")", "muted")]
                else:
                    in_field += [(", ", "muted"), (pct_s, "text"), (" cached", "muted")]
        fields.append(in_field)

    if item.output_tokens > 0 or (item.input_tokens > 0 and item.cancelled):
        fields.append([(format_receipt_tokens(item.output_tokens), "text"), (" out", "muted")])

    if item.context_used_pct is not None:
        severity = resolve_context_severity(
            context_used_pct=item.context_used_pct,
            context_tokens=item.context_tokens_used,
            context_window=item.context_window_max,
            compaction_trigger_tokens=item.compaction_trigger_tokens,
            compaction_auto=item.compaction_auto,
        )
        pct_s = f"{item.context_used_pct:.0f}%"
        if severity == "normal":
            fields.append([("ctx ", "muted"), (pct_s, "text")])
        else:
            fields.append([(f"ctx {pct_s}", "warn" if severity == "warn" else "critical")])

    breakdown = (
        _worker_breakdown_segments(item, ascii_only=ascii_only)
        if show_worker_breakdown and item.delegated
        else ()
    )
    cost_groups = receipt_cost_groups(
        cost_usd=item.cost_usd,
        cost_status=item.cost_status,
        cost_is_approx=item.cost_is_approx,
        session_cost_usd=item.session_cost_usd,
        session_cost_status=item.session_cost_status,
        session_cost_is_approx=item.session_cost_is_approx,
        accruing=item.cost_accruing,
        include_session=show_session,
        show_unpriced=show_unpriced,
        ascii_only=ascii_only,
        turn_breakdown=breakdown,
    )
    fields.extend(cost_groups)
    # When the turn has no priced cost at all, still surface active/completed worker count cleanly.
    if (
        item.delegated
        and (item.cost_status == "unpriced" or item.cost_usd is None)
        and item.cost_status != "free"
    ):
        worker_count = _delegate_count(item.delegated)
        running_count = _delegate_count([e for e in item.delegated if e.running])
        noun = " worker" if worker_count == 1 else " workers"
        suffix = " running" if running_count > 0 else ""
        fields.append([(str(worker_count), "text"), (f"{noun}{suffix}", "muted")])
    return fields


def _delegate_count(entries: Sequence[DelegatedReceiptEntry]) -> int:
    return sum(max(1, entry.count) for entry in entries)


def _delegate_total_money(
    entries: Sequence[DelegatedReceiptEntry], *, ascii_only: bool
) -> list[ReceiptSegment]:
    """Summed delegated cost; a floor (``≥``) when only some entries are priced."""
    priced = [
        e for e in entries if e.cost_status in ("priced", "partial") and e.cost_usd is not None
    ]
    accruing = any(e.running for e in entries)
    if not priced:
        if entries and all(e.cost_status == "free" for e in entries):
            return receipt_money_segments(None, "free")
        return []
    incomplete = any(
        e.cost_status in ("partial", "unpriced") or e.cost_usd is None
        for e in entries
        if e.cost_status != "free"
    )
    return receipt_money_segments(
        sum(e.cost_usd or 0.0 for e in priced),
        "partial" if incomplete else "priced",
        any(e.cost_is_approx for e in priced),
        accruing,
        ascii_only=ascii_only,
    )


def _resolve_main_money(item: TurnReceiptItem, *, ascii_only: bool) -> list[ReceiptSegment]:
    """Resolve the main model's own cost share for Option B parenthesized worker sum."""
    if item.main_cost_status != "unpriced" or item.main_cost_usd is not None:
        return receipt_money_segments(
            item.main_cost_usd,
            item.main_cost_status,
            item.main_cost_is_approx,
            False,
            ascii_only=ascii_only,
        )
    if item.cost_usd is not None and item.cost_status in ("priced", "partial"):
        delegated_sum = sum(
            e.cost_usd or 0.0
            for e in item.delegated
            if e.cost_status in ("priced", "partial") and e.cost_usd is not None
        )
        rem = item.cost_usd - delegated_sum
        if rem > 0.0001:
            return receipt_money_segments(
                rem,
                "priced",
                item.cost_is_approx,
                False,
                ascii_only=ascii_only,
            )
    return []


def _worker_breakdown_segments(item: TurnReceiptItem, *, ascii_only: bool) -> list[ReceiptSegment]:
    """Option B parenthesized sum: `` ($1.35 + 7 workers $16.46)``."""
    entries = item.delegated
    if not entries:
        return []
    worker_count = _delegate_count(entries)
    running_count = _delegate_count([e for e in entries if e.running])
    noun = "worker" if worker_count == 1 else "workers"
    worker_money = _delegate_total_money(entries, ascii_only=ascii_only)
    main_money = _resolve_main_money(item, ascii_only=ascii_only)

    if main_money and worker_money:
        return [
            (" (", "muted"),
            *main_money,
            (" + ", "muted"),
            (str(worker_count), "text"),
            (f" {noun} ", "muted"),
            *worker_money,
            (")", "muted"),
        ]
    if main_money and not worker_money:
        if running_count > 0 and running_count == worker_count:
            run_noun = "worker" if running_count == 1 else "workers"
            return [
                (" (", "muted"),
                (str(running_count), "text"),
                (f" {run_noun} running)", "muted"),
            ]
        segs: list[ReceiptSegment] = [
            (" (", "muted"),
            *main_money,
            (" + ", "muted"),
            (str(worker_count), "text"),
            (f" {noun}", "muted"),
        ]
        if running_count > 0:
            segs.append((" running", "muted"))
        segs.append((")", "muted"))
        return segs
    if worker_money:
        return [
            (" (", "muted"),
            (str(worker_count), "text"),
            (f" {noun})", "muted"),
        ]
    return []


def _receipt_perf_fields(
    item: TurnReceiptItem, *, show_detail: bool, ascii_only: bool
) -> list[_ReceiptField]:
    ttft_min = item.ttft_min_s if item.ttft_min_s is not None else item.ttft_s
    ttft_max = item.ttft_max_s if item.ttft_max_s is not None else ttft_min
    phases: list[tuple[str, float | None]] = [
        ("wait", item.wait_s),
        ("stream", item.stream_s),
        ("tools", item.tools_s),
        ("process", item.process_s),
    ]
    has_perf = any(value is not None and value > 0 for _, value in phases) or any(
        value is not None and value > 0 for value in (item.ttft_min_s, item.output_tok_per_s)
    )
    fields: list[_ReceiptField] = []
    if has_perf:
        if show_detail:
            phases.append(("other", item.other_s))
        if item.hop_count > 1:
            fields.append([(str(item.hop_count), "text"), (" calls", "muted")])
        for label, value in phases:
            if value is not None and value > 0:
                fields.append([(f"{label} ", "muted"), (format_receipt_duration(value), "text")])
        if ttft_min is not None and ttft_min > 0:
            ttft_s = format_receipt_duration(ttft_min)
            if ttft_max is not None and ttft_max > ttft_min:
                high = format_receipt_duration(ttft_max)
                if high != ttft_s:
                    ttft_s = f"{ttft_s}{'-' if ascii_only else '–'}{high}"
            fields.append([("ttft ", "muted"), (ttft_s, "text")])
        if item.output_tok_per_s is not None and item.output_tok_per_s > 0:
            fields.append([(f"{item.output_tok_per_s:.0f}", "text"), (" tok/s", "muted")])
    if show_detail and item.unpriced_calls > 0:
        total_calls = max(item.hop_count, item.unpriced_calls)
        fields.append(
            [
                (str(item.unpriced_calls), "text"),
                (" of ", "muted"),
                (str(total_calls), "text"),
                (" call unpriced" if total_calls == 1 else " calls unpriced", "muted"),
            ]
        )
    return fields


def _receipt_cache_fields(item: TurnReceiptItem) -> list[_ReceiptField]:
    if not (item.cached_input_tokens > 0 or item.cache_write_tokens > 0 or item.cache_busted):
        return []
    miss = (
        item.uncached_input_tokens
        if item.uncached_input_tokens > 0
        else max(0, item.input_tokens - item.cached_input_tokens - item.cache_write_tokens)
    )
    fields: list[_ReceiptField] = [
        [
            ("cache ", "muted"),
            (format_receipt_tokens(item.cached_input_tokens), "text"),
            (" hit", "muted"),
        ],
        [(format_receipt_tokens(miss), "text"), (" miss", "muted")],
    ]
    if item.cache_write_tokens > 0:
        fields.append(
            [(format_receipt_tokens(item.cache_write_tokens), "text"), (" write", "muted")]
        )
    return fields


def render_turn_receipt_lines(
    item: TurnReceiptItem,
    *,
    cols: int,
    disclosure: DisclosureLevel = "minimal",
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> list[Text]:
    """Render the end-of-turn receipt: headline, then delegation / perf / cache lines by tier."""
    if disclosure == "none":
        return []
    if not _receipt_has_content(item):
        return []
    is_no_color = no_color_enabled() if no_color is None else no_color
    ascii_only = (glyphs or resolve_glyph_set()) is ASCII_GLYPHS
    sep = " . " if ascii_only else " · "
    show_detail = disclosure == "detail"

    # Shed the least important words first; whatever still overflows is truncated.
    headline: list[_ReceiptField] = []
    for compact_cache, show_tools, show_worker_breakdown, show_session in (
        (False, True, True, cols >= 52),
        (True, True, True, cols >= 52),
        (True, False, True, cols >= 52),
        (True, False, False, cols >= 52),
        (True, False, False, False),
    ):
        headline = _receipt_headline_fields(
            item,
            compact_cache=compact_cache,
            show_tools=show_tools,
            show_worker_breakdown=show_worker_breakdown,
            show_session=show_session,
            show_unpriced=show_detail,
            ascii_only=ascii_only,
        )
        if _receipt_fields_width(headline, sep) <= cols:
            break

    def line(lead: ReceiptSegment, fields: Sequence[_ReceiptField]) -> Text:
        return _receipt_line(lead, fields, cols=cols, sep=sep, no_color=is_no_color)

    lines = [line((" - " if ascii_only else " ─ ", "edge"), headline)]
    if disclosure in ("calm", "detail"):
        perf = _receipt_perf_fields(item, show_detail=show_detail, ascii_only=ascii_only)
        if perf:
            lines.append(line((_RECEIPT_INDENT, "muted"), perf))
    if show_detail:
        cache = _receipt_cache_fields(item)
        if cache:
            lines.append(line((_RECEIPT_INDENT, "muted"), cache))
    return lines


def render_plugin_post_turn_lines(
    item: PluginPostTurnItem,
    *,
    cols: int,
    no_color: bool | None = None,
) -> list[Text]:
    """Render trusted plugin markup as wrapped chrome lines aligned under the receipt."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    styled = render_trusted_markup_ansi16(item.text.strip("\n"), no_color=is_no_color)
    if not styled.plain.strip():
        return []
    wrap_w = max(8, cols - len(_RECEIPT_INDENT))
    lines: list[Text] = []
    for logical in styled.split("\n"):
        for physical in _wrap_cell_text(logical, wrap_w) or [Text()]:
            out = Text(_RECEIPT_INDENT, no_wrap=True)
            out.append_text(physical)
            lines.append(out)
    return lines


# ----------------------------------------------------------------------
# F4 Inspector View
# ----------------------------------------------------------------------


def _inference_status(
    turn: TurnRecord | None, last: RequestInferenceMetrics | None, glyphs: GlyphSet, cols: int
) -> str:
    """Always occupy one line, including during tools and before the first token."""
    if turn is not None and (request := turn.active_request) is not None:
        number = len(turn.hops) + 1
        elapsed = _fmt_live_seconds(time.perf_counter() - request.start_time)
        ttft_ms = request.ttft_ms
        first = _fmt_duration(ttft_ms / 1000) if ttft_ms is not None else "-"
        state = "waiting" if ttft_ms is None else "streaming"
        if cols >= 42:
            return f"{glyphs.running} req {number} · {state:<9} {elapsed:>5} · TTFT {first}"
    elif last is not None:
        number = last.hop_index
        elapsed = _fmt_duration(last.duration_s)
        first = _fmt_duration(last.ttft_s) or "-"
        state = "last"
        if cols >= 38:
            return f"{glyphs.done} last req {number} · {elapsed} · TTFT {first}"
    else:
        return "No inference requests yet"

    if cols >= 31:
        return f"#{number} {state:<9} {elapsed} TTFT {first}"
    return f"#{number} {state} {elapsed}"


def _inference_group(turn: TurnRecord, *, cols: int, no_color: bool) -> list[Text]:
    """One heading and one aligned table per turn. Request numbers restart at 1."""
    muted = resolve_style("muted", no_color=no_color)
    focus = resolve_style("focus", no_color=no_color)
    normal = resolve_style("text", no_color=no_color)
    warn = resolve_style("state.attention", no_color=no_color)
    count = len(turn.hops)
    title = Text(f"Turn {turn.turn_number}", style=focus)
    if cols >= 38:
        title.append(f"  ·  {count} request{'s' if count != 1 else ''}", style=muted)
    if cols >= 55:
        output = sum(h.output_tokens for h in turn.hops)
        title.append(f"  ·  {_fmt_tokens(output)} out", style=muted)
    cost = Text(turn_cost(turn), style=focus)
    if turn.receipt and turn.receipt.delegated:
        cost = Text("incl. workers " if cols >= 65 else "+workers ", style=muted) + cost
    lines = [Text(), _join_left_right(title, cost, cols=cols)]
    if not count:
        return lines

    # Use the same widths for headings and values, including 100% cache hits.
    widths = {"req": 3, "input": 6, "cache": 5, "out": 5}
    if cols >= 41 and any(h.reasoning_tokens for h in turn.hops):
        widths["think"] = 5
    widths.update({"ttft": 6, "tok/s": 5})
    if cols >= 82 and any(h.stop_reason for h in turn.hops):
        widths["stop"] = 10
    available = cols - sum(widths.values())
    show_cost = available >= len(widths) + 10
    gap_count = len(widths) if show_cost else len(widths) - 1
    gap = " " * min(4, max(1, (available - (10 if show_cost else 0)) // gap_count))

    def row(values: dict[str, str], style: Style) -> Text:
        text = Text(
            gap.join(values[key].rjust(width) for key, width in widths.items()), style=style
        )
        if show_cost:
            # A long provider stop reason must never push the price off screen.
            return _join_left_right(text, Text(values["cost"], style=style), cols=cols)
        return _fit_line(text, cols)

    lines.append(row({key: key for key in (*widths, "cost")}, muted))
    for h in reversed(turn.hops):
        values = {
            "req": str(h.hop_index),
            "input": _fmt_tokens(h.input_tokens),
            "cache": f"{h.cache_hit_pct:.0f}%" if h.cache_hit_pct is not None else "-",
            "out": _fmt_tokens(h.output_tokens),
            "think": _fmt_tokens(h.reasoning_tokens),
            "ttft": _fmt_duration(h.ttft_s) or "-",
            "tok/s": f"{h.output_tok_per_s:.0f}" if h.output_tok_per_s is not None else "-",
            "stop": h.stop_reason or "-",
            "cost": format_cost(h.cost_usd, approx=h.cost_is_approx),
        }
        if h.cache_busted:
            values["cache"] = "!" + values["cache"]
        lines.append(row(values, warn if h.cache_busted else normal))
    return lines


def render_inspector_lines(
    store: SessionActivityStore,
    *,
    cols: int,
    tab: InspectorTab = "inference",
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> list[Text]:
    """Render the selected F4 inspector tab, strictly fitting ``cols``."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    strong = resolve_style("strong", no_color=is_no_color)
    muted = resolve_style("muted", no_color=is_no_color)
    warn = resolve_style("state.attention", no_color=is_no_color)
    fail = resolve_style("state.fail", no_color=is_no_color)

    lines = [_fit_line(inspector_tab_bar(tab, cols, no_color=is_no_color), cols)]
    world = store.world

    if tab == "inference":
        turns = inference_turns(store)
        selected = selected_turn_index(store, turns)
        turn = turns[selected] if turns else None
        last = turn.hops[-1] if turn and turn.hops else None
        status = _inference_status(turn, last, g, cols)
        active = turn is not None and turn.active_request is not None
        if selected and turn is not None:
            status = f"Turn {turn.turn_number} · history · Home for latest"
        lines.append(_fit_line(Text(status, style=strong if active or selected else muted), cols))

        hdr_parts = [turn.agent_name if turn else world.agent_name or "fast-agent"]
        model = last.model if last and last.model else world.model
        provider = last.provider if last and last.provider else world.provider
        if model:
            hdr_parts.append(_short_model_name(model))
        if provider:
            hdr_parts.append(provider)
        lines.append(_fit_line(Text(" · ".join(hdr_parts), style=muted), cols))

        cache_pct = (
            (world.total_cached_tokens / world.total_input_tokens * 100.0)
            if world.total_input_tokens > 0
            else 0.0
        )
        cost = format_cost(
            world.total_cost_usd, world.total_cost_status, world.total_cost_is_approx
        )
        incoming = _fmt_tokens(world.total_input_tokens)
        outgoing = _fmt_tokens(world.total_output_tokens)
        totals = f"session · in {incoming} ({cache_pct:.0f}% cached) · out {outgoing} · {cost}"
        if len(totals) > cols:
            totals = f"{incoming} in · {cache_pct:.0f}% cached · {outgoing} out · {cost}"
        if len(totals) > cols:
            totals = f"{incoming} in · {outgoing} out · {cost}"
        lines.append(
            _fit_line(Text(totals, style=resolve_style("text", no_color=is_no_color)), cols)
        )

        if world.context_used_pct is not None:
            gauge = render_context_gauge(
                world.context_used_pct,
                tier=width_tier(cols),
                ascii_mode=g is ASCII_GLYPHS,
            )
            win = f" / {_fmt_tokens(world.context_window_max)}" if world.context_window_max else ""
            ctx_prefix = f"context · {gauge} " if gauge else "context · "
            ctx_line = Text(
                f"{ctx_prefix}{world.context_used_pct:.0f}%{win}",
                style=muted,
            )
            if world.cache_warm_remaining_s is not None:
                ctx_line.append(
                    f" · warm {_fmt_duration(world.cache_warm_remaining_s)}",
                    style=muted,
                )
            lines.append(_fit_line(ctx_line, cols))

        for group in turns[selected:]:
            # Sealed turns don't change while the live timer ticks. Retain only
            # their most recent layout so resizing doesn't accumulate variants.
            cached = store.inference_rows.get(group.turn_id)
            if cached and cached[:2] == (cols, is_no_color):
                lines.extend(cached[2])
                continue
            rows = _inference_group(group, cols=cols, no_color=is_no_color)
            if group.ended_at is not None:
                store.inference_rows[group.turn_id] = (cols, is_no_color, rows)
            lines.extend(rows)

    elif tab == "cost":
        lines.extend(render_cost(store, cols=cols, glyphs=g, no_color=is_no_color))

    elif tab == "mcp":
        if world.mcp_servers:
            for srv in world.mcp_servers.values():
                if srv.state in ("connected", "on-demand"):
                    glyph, s_style = g.done_dot, muted
                elif srv.unavailable:
                    glyph, s_style = g.fail, fail
                else:
                    glyph, s_style = g.running, warn
                row = Text()
                row.append(f"{glyph} ", style=s_style)
                row.append(
                    srv.server_name,
                    style=strong if srv.state in ("connected", "on-demand") else s_style,
                )
                row.append(f" · {srv.state}", style=muted)
                if srv.transport:
                    row.append(f" · {srv.transport}", style=muted)
                lines.extend(_wrap_cell_text(row, cols))
                tools = (
                    "tools unknown"
                    if srv.tool_count is None
                    else f"{srv.tool_count} tool{'s' if srv.tool_count != 1 else ''}"
                )
                activity = format_mcp_activity(srv.tool_call_count, srv.operation_count)
                lines.extend(_wrap_cell_text(Text(f"  {tools} · {activity}", style=muted), cols))
        else:
            lines.append(_fit_line(Text("no MCP servers attached", style=muted), cols))
            lines.extend(_wrap_cell_text(Text("  /connect · F5 MCP Config", style=strong), cols))

        ptc_status = "enabled" if world.ptc_enabled else "disabled"
        keys_str = ", ".join(
            sanitize_display_text(key, preserve_newlines=False) for key in world.sandbox_stored_keys
        )
        lines.extend(
            _wrap_cell_text(
                Text(f"ptc: {ptc_status} · stored(): {keys_str or 'none'}", style=muted), cols
            )
        )
        if world.sandbox_helpers:
            helpers = world.sandbox_helpers
            unavailable = sum(1 for helper in helpers if helper.native and helper.reason)
            if unavailable:
                callable_count = sum(1 for helper in helpers if helper.native and not helper.reason)
                header = (
                    f"Helpers · {len(helpers)} "
                    f"({callable_count} callable, {unavailable} unavailable)"
                )
            else:
                header = f"Helpers · {len(helpers)}"
            lines.append(_fit_line(Text(header, style=strong), cols))
            for helper in helpers:
                signature = sanitize_display_text(helper.signature, preserve_newlines=False)
                if len(signature) > 180:
                    signature = signature[:179] + "…"
                row = Text("  " + signature, style=strong)
                pin = f"@{helper.revision[:10]}"
                details = [sanitize_display_text(helper.provenance, preserve_newlines=False)]
                if row.cell_len + 2 + len(pin) <= cols:
                    row.append(f"  {pin}", style=muted)
                else:
                    details.insert(0, pin)
                lines.extend(_wrap_cell_text(row, cols))
                detail = Text("    " + " · ".join(details), style=muted)
                status = sanitize_display_text(helper.status, preserve_newlines=False)
                if helper.native:
                    status += f" · {helper.usage}"
                status_style = warn if helper.saved_in is None or helper.reason else muted
                if detail.cell_len + 3 + len(status) > cols:
                    lines.extend(_wrap_cell_text(detail, cols))
                    detail = Text("    " + status, style=status_style)
                else:
                    detail.append(" · " + status, style=status_style)
                lines.extend(_wrap_cell_text(detail, cols))
            lines.extend(
                _wrap_cell_text(Text("/helpers for source, log, diff & export", style=muted), cols)
            )
        lines.append(
            _fit_line(Text("/mcp for channels, timelines & capabilities", style=muted), cols)
        )

    elif tab == "tasks":
        from fast_agent.ui.live.tasks_inspector import render_tasks

        lines.extend(render_tasks(store, cols=cols, glyphs=g, no_color=is_no_color))

    elif tab == "agents":
        all_rows: list[SubagentRow] = []
        for turn in store.turns:
            for it in turn.items:
                if isinstance(it, SubagentGroupItem):
                    all_rows.extend(it.rows.values())
        if not all_rows:
            lines.append(_fit_line(Text("no delegated subagents yet", style=muted), cols))
        else:
            for row in all_rows:
                row_txt, _ = _render_subagent_row(
                    row,
                    cols=cols,
                    detail="detail",
                    sealed=not _subagent_row_is_running(row),
                    glyphs=g,
                    no_color=is_no_color,
                    item_id="inspector",
                )
                lines.append(_fit_line(row_txt, cols))

    return lines


def export_ansi16_lines(
    texts: Sequence[Text],
    *,
    cols: int,
    wrap: bool = True,
    no_color: bool | None = None,
) -> list[str]:
    """Render Rich ``Text`` objects strictly as ANSI-16 lines fitting within ``cols`` cells."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    safe_cols = max(1, cols)
    out_lines: list[str] = []

    for item in texts:
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=safe_cols,
            color_system=None if is_no_color else "standard",
            force_terminal=not is_no_color,
            no_color=is_no_color,
            legacy_windows=False,
            highlight=False,
            markup=False,
        )
        if wrap:
            console.print(item, overflow="fold", crop=False, soft_wrap=False, end="")
        else:
            fitted = _fit_line(item, safe_cols)
            console.print(fitted, overflow="ellipsis", crop=True, soft_wrap=False, end="")
        rendered = buf.getvalue()
        if rendered == "":
            out_lines.append("")
        else:
            out_lines.extend(rendered.split("\n"))
    return out_lines


# ----------------------------------------------------------------------
# Phase 4: Inline Diff Cards, Compaction Whispers, & Subagent Group Cards
# ----------------------------------------------------------------------

_SUFFIX_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".md": "markdown",
    ".markdown": "markdown",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".rs": "rust",
    ".go": "go",
    ".css": "css",
    ".html": "html",
    ".sql": "sql",
    ".diff": "diff",
    ".patch": "diff",
}


def _infer_language_from_paths(paths: Sequence[str]) -> str:
    for p in paths:
        ext = Path(p).suffix.lower()
        if ext in _SUFFIX_LANGUAGE_MAP:
            return _SUFFIX_LANGUAGE_MAP[ext]
    return ""


_DIFF_HUNK_HDR_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def render_tool_diff_parts(
    item: ToolRowItem,
    *,
    cols: int,
    detail: DisclosureLevel = "calm",
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
    interactive: bool = True,
    focused: bool = False,
    indent: int = 0,
) -> list[RenderedBlockPart]:
    """Render an inline unified diff or write-preview body for ``ToolRowItem.file_edit``."""
    fe = item.file_edit
    if fe is None or not fe.diff_lines:
        return []
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    sep = " . " if ascii_mode else " · "
    muted = resolve_style("muted", no_color=is_no_color)
    edge_s = resolve_style("code.edge", no_color=is_no_color)
    is_write = fe.kind in ("write", "create")
    is_full = item.expanded or detail == "detail"
    cap = (40 if is_write else 120) if is_full else (6 if is_write else 12)
    pad = " " * indent if indent > 0 else ""
    inner_cols = max(16, cols - indent)

    all_lines = list(fe.diff_lines)
    # For pure create/new-file writes, strip the synthetic @@ -0,0 header when highlighting in source language
    write_only_add = is_write and not any(
        ln.startswith("-") and not ln.startswith("---") for ln in all_lines
    )
    if write_only_add and all_lines and all_lines[0].startswith("@@ "):
        code_lines = [ln[1:] if ln.startswith("+") else ln for ln in all_lines[1:]]
        visible = code_lines[:cap]
        hidden = max(0, len(code_lines) - len(visible))
        lang = _infer_language_from_paths(fe.paths) or "diff"
        hl_all = highlight_code_ansi16("\n".join(visible), lang, no_color=is_no_color)
        payload_t = Text(no_wrap=True)
        for idx_ln, seg in enumerate(hl_all.split("\n", include_separator=False)):
            if idx_ln > 0:
                payload_t.append("\n")
            if pad:
                payload_t.append(pad)
            payload_t.append_text(truncate_text_cells(seg, inner_cols))
    else:
        visible = all_lines[:cap]
        hidden = max(0, len(all_lines) - len(visible))
        # Honest line-number gutter: only for single-file, single-hunk diffs with anchor_line
        start_line: int | None = None
        if (
            item.anchor_line is not None
            and not is_write
            and fe.hunk_count <= 1
            and len(fe.paths) <= 1
        ):
            hunk_plus_start: int | None = None
            for raw_ln in visible:
                m_h = _DIFF_HUNK_HDR_RE.match(raw_ln)
                if m_h is not None:
                    hunk_plus_start = int(m_h.group(1))
                    break
            if hunk_plus_start is not None and hunk_plus_start > 1:
                start_line = hunk_plus_start
            else:
                leading_ctx = 0
                for raw_ln in visible:
                    if raw_ln.startswith(("*** ", "@@", "--- ", "+++ ")):
                        continue
                    if raw_ln.startswith(("+", "-")):
                        break
                    leading_ctx += 1
                if leading_ctx == 0:
                    start_line = max(1, item.anchor_line)

        if start_line is not None:
            bar = "|" if ascii_mode else "│"
            line_no = start_line
            max_no = line_no + len(visible)
            w = max(3, len(str(max_no)))
            gutter_w = w + 3
            content_cols = max(8, inner_cols - gutter_w)
            payload_t = Text(no_wrap=True)
            for idx_ln, raw_ln in enumerate(visible):
                if idx_ln > 0:
                    payload_t.append("\n")
                if pad:
                    payload_t.append(pad)
                hl = highlight_code_ansi16(raw_ln, "diff", no_color=is_no_color)
                if raw_ln.startswith(("*** ", "@@", "--- ", "+++ ")):
                    payload_t.append_text(truncate_text_cells(hl, inner_cols))
                elif raw_ln.startswith("-"):
                    payload_t.append(f"{line_no:>{w}} {bar} ", style=edge_s)
                    payload_t.append_text(truncate_text_cells(hl, content_cols))
                else:
                    payload_t.append(f"{line_no:>{w}} {bar} ", style=edge_s)
                    payload_t.append_text(truncate_text_cells(hl, content_cols))
                    line_no += 1
        else:
            hl_all = highlight_code_ansi16("\n".join(visible), "diff", no_color=is_no_color)
            payload_t = Text(no_wrap=True)
            for idx_ln, seg in enumerate(hl_all.split("\n", include_separator=False)):
                if idx_ln > 0:
                    payload_t.append("\n")
                if pad:
                    payload_t.append(pad)
                payload_t.append_text(truncate_text_cells(seg, inner_cols))

    patch_art = CopyArtifact(
        item_id=f"{item.item_id}:patch",
        kind="patch",
        label=f"patch {item.subject}".strip(),
        content=fe.full_patch or "\n".join(fe.diff_lines),
        language="diff",
    )
    parts: list[RenderedBlockPart] = [
        RenderedBlockPart(kind="payload", text=payload_t, copy_artifact=patch_art)
    ]

    if hidden > 0 and not is_full:
        word = "line" if hidden == 1 else "lines"
        footer = Text(f"{pad}{g.elision} {hidden} more {word}", style=muted)
        if interactive:
            footer.append(f"{sep}{g.expand_closed} expand{sep}c copy patch", style=muted)
        parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(footer, cols)))
    elif fe.truncated_lines > 0 or (hidden > 0 and is_full):
        if interactive:
            footer = Text(f"{pad}{g.elision} truncated{sep}c copy patch", style=muted)
        else:
            footer = Text(f"{pad}{g.elision} truncated", style=muted)
        parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(footer, cols)))
    elif interactive and focused and hidden == 0 and fe.truncated_lines == 0:
        footer = Text(f"{pad}c copy patch", style=muted)
        parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(footer, cols)))

    return parts


def _ctx_threshold_style(pct: float, *, no_color: bool) -> Style:
    if pct > 90.0:
        return resolve_style("state.fail_dim", no_color=no_color)
    if pct > 70.0:
        return resolve_style("state.warn_dim", no_color=no_color)
    return resolve_style("state.ok_dim", no_color=no_color)


def _render_compaction_bar(
    pct: float | None,
    *,
    width: int = 16,
    ascii_mode: bool = False,
    no_color: bool = False,
) -> Text:
    fill_ch = "#" if ascii_mode else "█"
    empty_ch = "." if ascii_mode else "░"
    muted = resolve_style("muted", no_color=no_color)
    if pct is None:
        return Text(empty_ch * width, style=muted)
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    empty = max(0, width - filled)
    bar = Text()
    if filled:
        bar.append(fill_ch * filled, style=_ctx_threshold_style(clamped, no_color=no_color))
    if empty:
        bar.append(empty_ch * empty, style=muted)
    return bar


def render_compaction_notice_lines(
    item: LifecycleNoticeItem,
    *,
    cols: int,
    detail: DisclosureLevel = "calm",
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> list[Text]:
    """Render a structured compaction before->after whisper (uses ``→``, never ``▸``)."""
    delta: CompactionDelta | None = item.compaction
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    sep = " . " if ascii_mode else " · "
    arrow = "->" if ascii_mode else "→"
    dash = "-" if ascii_mode else "—"
    yellow_bold = resolve_style("state.attention", no_color=is_no_color)
    yellow = resolve_style("role.system", no_color=is_no_color)
    yellow_dim = resolve_style("state.warn_dim", no_color=is_no_color)

    if delta is None:
        fallback = Text()
        fallback.append(f"{g.compacted} ", style=yellow_bold)
        fallback.append(item.message, style=yellow)
        return [_fit_line(fallback, cols)]

    before_pct: float | None = (
        (delta.tokens_before / delta.window * 100.0) if delta.window and delta.window > 0 else None
    )
    after_pct: float | None = (
        (delta.tokens_after / delta.window * 100.0)
        if delta.window and delta.window > 0 and delta.tokens_after is not None
        else None
    )

    line1 = Text()
    line1.append(f"{g.compacted} ", style=yellow_bold)
    line1.append("compacted", style=yellow_bold)
    if delta.native:
        line1.append(f"{sep}provider checkpoint", style=yellow)
        if before_pct is not None:
            line1.append(
                f"{sep}ctx {int(round(before_pct))}% {arrow} {dash}",
                style=yellow,
            )
        if delta.checkpoint_bytes is not None:
            kb = max(1, int(round(delta.checkpoint_bytes / 1024.0)))
            line1.append(f"{sep}{kb} KB encrypted", style=yellow_dim)
    else:
        if before_pct is not None and after_pct is not None:
            line1.append(
                f"{sep}ctx {int(round(before_pct))}% {arrow} {int(round(after_pct))}%",
                style=yellow,
            )
        elif before_pct is not None:
            line1.append(
                f"{sep}ctx {int(round(before_pct))}%",
                style=yellow,
            )
        if delta.tokens_after is not None and delta.tokens_before > delta.tokens_after:
            saved = delta.tokens_before - delta.tokens_after
            line1.append(f"{sep}saved {_fmt_tokens(saved)} tok", style=yellow_dim)

    if delta.messages_before and delta.messages_after:
        line1.append(
            f"{sep}{delta.messages_before} {arrow} {delta.messages_after} msgs", style=yellow_dim
        )
    elif delta.messages_before:
        line1.append(f"{sep}{delta.messages_before} msgs", style=yellow_dim)
    if delta.strategy and cols >= 90:
        line1.append(f"{sep}via {delta.strategy}", style=yellow_dim)

    out = [_fit_line(line1, cols)]

    if detail == "detail":
        bar_w = 16 if cols >= 90 else 10
        line2 = Text("   ")
        line2.append_text(
            _render_compaction_bar(
                before_pct, width=bar_w, ascii_mode=ascii_mode, no_color=is_no_color
            )
        )
        if before_pct is not None:
            line2.append(
                f" {int(round(before_pct))}%",
                style=_ctx_threshold_style(before_pct, no_color=is_no_color),
            )
        line2.append(f"  {arrow}  ", style=yellow_dim)
        line2.append_text(
            _render_compaction_bar(
                after_pct, width=bar_w, ascii_mode=ascii_mode, no_color=is_no_color
            )
        )
        if after_pct is not None:
            line2.append(
                f" {int(round(after_pct))}%",
                style=_ctx_threshold_style(after_pct, no_color=is_no_color),
            )
        elif delta.native:
            line2.append(f" {dash}", style=yellow_dim)
        if delta.archive_file:
            line2.append(f"{sep}archived {delta.archive_file}", style=yellow_dim)
        out.append(_fit_line(line2, cols))

    return out


def _subagent_row_is_running(row: SubagentRow) -> bool:
    return row.ended_at is None and row.state in ("running", "queued", "starting", "pending")


def _subagent_row_is_failed(row: SubagentRow) -> bool:
    return row.state in ("failed", "error", "timed_out")


def _fmt_subagent_elapsed(seconds: float) -> str:
    total_s = max(0, int(seconds))
    mins, secs = divmod(total_s, 60)
    return f"{mins}:{secs:02d}"


def _subagent_row_elapsed(row: SubagentRow) -> float:
    end = row.ended_at if row.ended_at is not None else time.monotonic()
    return max(0.0, end - row.started_at)


def _subagent_group_elapsed(item: SubagentGroupItem) -> float:
    if not item.rows:
        return 0.0
    starts = [r.started_at for r in item.rows.values()]
    ends = [r.ended_at if r.ended_at is not None else time.monotonic() for r in item.rows.values()]
    return max(0.0, max(ends) - min(starts))


def _local_session_uri(session_id: str) -> str | None:
    if not session_id:
        return None
    for base in (Path.cwd() / ".fast-agent" / "sessions", Path.home() / ".fast-agent" / "sessions"):
        cand = base / session_id
        try:
            if cand.exists():
                return cand.resolve().as_uri()
        except OSError:
            continue
    return None


_SUBAGENT_SPINNER_UNICODE: tuple[str, ...] = ("⠶", "⠷", "⠯", "⠟", "⠻", "⠽", "⠾")
_SUBAGENT_SPINNER_ASCII: tuple[str, ...] = ("*", "+", "x", "+")


def _subagent_spinner_char(tick: int, *, ascii_mode: bool) -> str:
    frames = _SUBAGENT_SPINNER_ASCII if ascii_mode else _SUBAGENT_SPINNER_UNICODE
    return frames[tick % len(frames)]


def render_subagent_minimal_row(
    item: SubagentGroupItem,
    *,
    cols: int,
    tick: int = 0,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> Text:
    """Render the single-line minimal summary for a ``SubagentGroupItem``."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    sep = " . " if ascii_mode else " · "
    muted = resolve_style("muted", no_color=is_no_color)
    text_s = resolve_style("text", no_color=is_no_color)
    pulse_s = resolve_style("state.pulse", no_color=is_no_color)
    ok_s = step_done_style("minimal", no_color=is_no_color)
    fail_s = resolve_style("state.fail", no_color=is_no_color)

    rows = list(item.rows.values())
    total = len(rows)
    running_n = sum(1 for r in rows if _subagent_row_is_running(r))
    failed_n = sum(1 for r in rows if _subagent_row_is_failed(r))
    done_n = max(0, total - running_n - failed_n)
    elapsed = _fmt_subagent_elapsed(_subagent_group_elapsed(item))
    noun = "subagent" if total == 1 else "subagents"

    out = Text(" ")
    if running_n > 0:
        pulse_ch = _subagent_spinner_char(tick, ascii_mode=ascii_mode)
        out.append(f"{pulse_ch} ", style=pulse_s)
        out.append(f"{total} {noun}", style=text_s)
        out.append(f"{sep}{running_n} running", style=muted)
        if done_n:
            out.append(f"{sep}{done_n} done", style=muted)
        if failed_n:
            out.append(f"{sep}{failed_n} failed", style=fail_s)
        out.append(f"{sep}{elapsed}", style=muted)
    else:
        if failed_n > 0:
            out.append(f"{g.fail} ", style=fail_s)
        else:
            out.append(f"{g.done} ", style=ok_s)
        out.append(f"{total} {noun}", style=text_s)
        if failed_n > 0:
            out.append(f"{sep}{failed_n} failed", style=fail_s)
        out.append(f"{sep}{elapsed}", style=muted)
        sess_n = sum(1 for r in rows if r.child_session_id)
        if sess_n:
            s_noun = "session" if sess_n == 1 else "sessions"
            out.append(f"{sep}{sess_n} {s_noun}", style=muted)
    return _fit_line(out, cols)


def _render_subagent_row(
    row: SubagentRow,
    *,
    cols: int,
    detail: DisclosureLevel,
    sealed: bool,
    glyphs: GlyphSet,
    no_color: bool,
    item_id: str,
    tick: int = 0,
) -> tuple[Text, CopyArtifact | None]:
    ascii_mode = glyphs is ASCII_GLYPHS
    up_ch = "^" if ascii_mode else "↑"
    dn_ch = "v" if ascii_mode else "↓"
    muted = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    peer_s = resolve_style("role.peer", no_color=no_color)
    pulse_s = resolve_style("state.pulse", no_color=no_color)
    ok_s = step_done_style(detail, no_color=no_color)
    fail_s = resolve_style("state.fail", no_color=no_color)

    is_running = _subagent_row_is_running(row)
    is_failed = _subagent_row_is_failed(row)
    if is_running:
        g_ch, g_sty = _subagent_spinner_char(tick, ascii_mode=ascii_mode), pulse_s
    elif is_failed:
        g_ch, g_sty = glyphs.fail, fail_s
    else:
        g_ch, g_sty = glyphs.done, ok_s

    label = row.label or row.child_agent or row.row_id
    model_short = _short_model_name(row.model) if row.model else ""
    elapsed = _fmt_subagent_elapsed(_subagent_row_elapsed(row))
    out_prefix = "~" if row.output_estimated else ""
    summary = (row.result_line or row.activity or "").strip()

    art: CopyArtifact | None = None
    if row.child_session_id:
        art = CopyArtifact(
            item_id=f"{item_id}:session:{row.row_id}",
            kind="session",
            label=f"resume {label}",
            content=f"fast-agent go --resume {row.child_session_id}",
        )

    line = Text("  ")
    line.append(f"{g_ch} ", style=g_sty)
    line.append(label, style=fail_s if is_failed else text_s)

    if cols < 72:
        # < 72 cols: label + state/activity + elapsed
        state_or_act = row.state if (cols < 56 or not summary) else summary
        line.append(f"  {state_or_act}", style=fail_s if is_failed else muted)
        line.append(f"  {elapsed}", style=muted)
        return _fit_line(line, cols), art

    if sealed:
        if model_short:
            line.append(f"  {model_short}", style=peer_s)
        line.append(f"  {elapsed}", style=muted)
        if summary:
            line.append(f"  {summary}", style=fail_s if is_failed else text_s)
        if row.child_session_id and (cols >= 98 or detail == "detail"):
            uri = _local_session_uri(row.child_session_id)
            line.append("  ")
            if uri:
                line.append(
                    f"session {row.child_session_id} {glyphs.ext_link}",
                    style=make_link_style(uri, no_color=no_color),
                )
            else:
                line.append(f"session {row.child_session_id}", style=peer_s)
        return _fit_line(line, cols), art

    # Monotonic responsive column shedding (>=98, 84-97, 72-83, <72)
    if model_short:
        line.append(f"  {model_short}", style=peer_s)
    if cols >= 84 and row.turn > 0:
        line.append(f"  t{row.turn}", style=muted)
    if row.context_pct is not None:
        line.append(
            f"  ctx {int(round(row.context_pct))}%",
            style=_ctx_threshold_style(row.context_pct, no_color=no_color),
        )
    if cols >= 98:
        if row.input_tokens > 0:
            line.append(f"  {up_ch} {_fmt_tokens(row.input_tokens)}", style=muted)
        if row.cache_pct is not None:
            line.append(f"  cache {int(round(row.cache_pct))}%", style=muted)
        if row.output_tokens > 0:
            line.append(f"  {dn_ch} {out_prefix}{_fmt_tokens(row.output_tokens)}", style=muted)
    line.append(f"  {elapsed}", style=muted)
    if summary:
        line.append(
            f"  {summary}", style=fail_s if is_failed else (text_s if not is_running else muted)
        )
    elif not is_running:
        line.append(f"  {row.state}", style=fail_s if is_failed else muted)

    return _fit_line(line, cols), art


def render_subagent_group_parts(
    item: SubagentGroupItem,
    *,
    cols: int,
    detail: DisclosureLevel = "calm",
    glyphs: GlyphSet | None = None,
    focused: bool = False,
    active: bool = False,
    tick: int = 0,
    no_color: bool | None = None,
    show_chevron: bool = True,
) -> list[RenderedBlockPart]:
    """Render a ``SubagentGroupItem`` for minimal, calm, or detail disclosure."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    sep = " . " if ascii_mode else " · "
    up_ch = "^" if ascii_mode else "↑"
    dn_ch = "v" if ascii_mode else "↓"
    muted = resolve_style("muted", no_color=is_no_color)
    text_s = resolve_style("text", no_color=is_no_color)
    pulse_s = resolve_style("state.pulse", no_color=is_no_color)
    ok_s = step_done_style(detail, no_color=is_no_color)
    fail_s = resolve_style("state.fail", no_color=is_no_color)

    if detail == "minimal" and not item.expanded:
        min_row = render_subagent_minimal_row(
            item, cols=cols, tick=tick, glyphs=g, no_color=is_no_color
        )
        if show_chevron:
            min_row = _decorate_step_rows(
                [min_row],
                cols=cols,
                indent=0,
                open_=False,
                has_body=bool(item.rows),
                active=active or focused,
                focused=focused,
                g=g,
                no_color=is_no_color,
            )[0]
        return [RenderedBlockPart(kind="chrome", text=min_row)]

    rows = list(item.rows.values())
    total = len(rows)
    running_n = sum(1 for r in rows if _subagent_row_is_running(r))
    failed_n = sum(1 for r in rows if _subagent_row_is_failed(r))
    done_n = max(0, total - running_n - failed_n)
    sealed = running_n == 0 and total > 0
    elapsed = _fmt_subagent_elapsed(_subagent_group_elapsed(item))
    noun = "subagent" if total == 1 else "subagents"

    hdr = Text(" ")
    if running_n > 0:
        hdr.append(f"{_subagent_spinner_char(tick, ascii_mode=ascii_mode)} ", style=pulse_s)
        hdr.append(f"{total} {noun}", style=text_s)
        hdr.append(f"{sep}{running_n} running", style=muted)
        if done_n:
            hdr.append(f"{sep}{done_n} done", style=muted)
        if failed_n:
            hdr.append(f"{sep}{failed_n} failed", style=fail_s)
        hdr.append(f"{sep}{elapsed}", style=muted)
    else:
        if failed_n > 0:
            hdr.append(f"{g.fail} ", style=fail_s)
        else:
            hdr.append(f"{g.done} ", style=ok_s)
        hdr.append(f"{total} {noun}", style=text_s)
        if failed_n > 0:
            hdr.append(f"{sep}{failed_n} failed", style=fail_s)
        hdr.append(f"{sep}{elapsed}", style=muted)
        tot_in = sum(r.input_tokens for r in rows)
        tot_out = sum(r.output_tokens for r in rows)
        if cols >= 90 and tot_in and tot_out:
            hdr.append(
                f"{sep}{up_ch} {_fmt_tokens(tot_in)} {dn_ch} {_fmt_tokens(tot_out)}", style=muted
            )
        elif tot_out:
            hdr.append(f"{sep}{dn_ch} {_fmt_tokens(tot_out)}", style=muted)

    if show_chevron:
        hdr_line = _decorate_step_rows(
            [hdr],
            cols=cols,
            indent=0,
            open_=True,
            has_body=bool(rows),
            active=active or focused,
            focused=focused,
            g=g,
            no_color=is_no_color,
        )[0]
    else:
        hdr_line = _fit_line(hdr, cols)

    parts: list[RenderedBlockPart] = [RenderedBlockPart(kind="chrome", text=hdr_line)]
    for r in rows:
        row_t, art = _render_subagent_row(
            r,
            cols=cols,
            detail=detail,
            sealed=sealed,
            glyphs=g,
            no_color=is_no_color,
            item_id=item.item_id,
            tick=tick,
        )
        parts.append(RenderedBlockPart(kind="chrome", text=row_t, copy_artifact=art))
    return parts
