"""Pure width-aware ANSI-16 renderers shared by ``WorkbenchApp`` and ``StreamSession``."""

from __future__ import annotations

import functools
import io
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from fast_agent.ui.live.hc_parser import extract_embedded_hc_commands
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
    split_markdown_fences as split_markdown_fences,
)
from fast_agent.ui.live.model import (
    AssistantProseItem,
    CompactionDelta,
    CopyArtifact,
    ElicitationSheetRequest,
    ImageBlockItem,
    LifecycleNoticeItem,
    ParsedHcCommand,
    PeerReportItem,
    ReasoningItem,
    SandboxCellItem,
    SandboxChildBatch,
    SandboxChildCall,
    SessionActivityStore,
    SubagentGroupItem,
    SubagentRow,
    ToolResultSummary,
    ToolRowItem,
    TranscriptItem,
    TurnReceiptItem,
    TurnRecord,
    UserPromptItem,
    WorldStateSnapshot,
    parse_hc_shell_commands,
)
from fast_agent.ui.live.styles import (
    ASCII_GLYPHS,
    DisclosureLevel,
    GlyphSet,
    agent_identity_color,
    highlight_code_ansi16,
    highlight_python_ansi16,
    make_link_style,
    no_color_enabled,
    render_context_gauge,
    resolve_glyph_set,
    resolve_style,
    sanitize_rich_text_ansi16,
    truncate_text_cells,
    width_tier,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from rich.style import Style

_MODEL_DATE_SUFFIX_RE = re.compile(r"-\d{8}$")


@dataclass(slots=True)
class RenderedBlockPart:
    """One chrome or pure-payload segment of a rendered transcript item."""

    kind: Literal["chrome", "payload"]
    text: Text
    copy_artifact: CopyArtifact | None = None


def _fmt_duration(seconds: float | None, *, omit_tiny: bool = False) -> str:
    if seconds is None:
        return ""
    if omit_tiny and seconds < 0.05:
        return ""
    if seconds < 1.0:
        ms = int(round(seconds * 1000))
        if omit_tiny and ms == 0:
            return ""
        return f"{ms}ms"
    if seconds < 60.0:
        return f"{seconds:.1f}s" if seconds >= 10.0 else f"{seconds:.2f}s"
    mins, secs = divmod(int(seconds), 60)
    return f"{mins}m{secs:02d}s"


def _fmt_live_seconds(seconds: float) -> str:
    """Constant-width 1 Hz live clock (``00:04``, ``01:05``) so broken horizontal rules never jitter."""
    whole = max(0, int(seconds))
    hours, rem = divmod(whole, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _format_wait_elapsed(seconds: float) -> str:
    """Format compact external-wake elapsed duration (``45s``, ``1m12s``, ``1h05m``)."""
    whole = max(0, int(seconds))
    if whole < 60:
        return f"{whole}s"
    mins, secs = divmod(whole, 60)
    if mins < 60:
        return f"{mins}m{secs:02d}s"
    hours, rem_mins = divmod(mins, 60)
    return f"{hours}h{rem_mins:02d}m"


def _short_model_name(model: str) -> str:
    label = model.split("/")[-1]
    return _MODEL_DATE_SUFFIX_RE.sub("", label)


def _fmt_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def _fit_line(text: Text, cols: int) -> Text:
    return truncate_text_cells(text, max(1, cols))


def _join_left_right(left: Text, right: Text, *, cols: int) -> Text:
    """Compose a single line of width ``<= cols`` with right-aligned ``right`` zone."""
    safe_cols = max(1, cols)
    right_len = cell_len(right.plain)
    if right_len == 0:
        return _fit_line(left, safe_cols)
    if right_len >= safe_cols:
        return _fit_line(right, safe_cols)

    max_left = safe_cols - right_len - 1
    if max_left <= 0:
        return _fit_line(right, safe_cols)

    fitted_left = _fit_line(left, max_left)
    pad = max(1, safe_cols - cell_len(fitted_left.plain) - right_len)
    out = Text()
    out.append_text(fitted_left)
    out.append(" " * pad)
    out.append_text(right)
    return _fit_line(out, safe_cols)


def _state_glyph_and_style(
    state: str,
    glyphs: GlyphSet,
    *,
    tick: int,
    no_color: bool,
    recovered: bool = False,
) -> tuple[str, Style]:
    _ = tick
    if state in ("running", "executing", "streaming_code", "waiting_human"):
        return "", resolve_style("muted", no_color=no_color)
    if state == "completed":
        return glyphs.done, resolve_style("state.ok_tick", no_color=no_color)
    if state == "failed":
        if recovered:
            return glyphs.fail, resolve_style("muted", no_color=no_color)
        return glyphs.fail, resolve_style("state.fail", no_color=no_color)
    if state == "cancelled":
        return glyphs.cancelled, resolve_style("muted", no_color=no_color)
    return "", resolve_style("muted", no_color=no_color)


_DEFAULT_AGENT_NAMES: frozenset[str] = frozenset({"", "agent", "default", "fast-agent"})
_REASONING_GAUGE_MAP: dict[str, str] = {
    "none": "⠀",
    "minimal": "⣀",
    "low": "⣀",
    "medium": "⣤",
    "high": "⣶",
    "xhigh": "⣿",
    "max": "⣿",
    "adaptive": "⣿",
}
_VERBOSITY_GAUGE_MAP: dict[str, str] = {
    "low": "▼",
    "medium": "▲",
    "high": "▲",
}


def build_expandable_pill(
    label: str,
    *,
    expanded: bool,
    active: bool = False,
    interactive: bool = True,
    lead_rule: bool = False,
    glyphs: GlyphSet | None = None,
    no_color: bool = False,
) -> Text:
    """Build a terse dark-inverse pill with ``▸``/``▾`` disclosure arrow and optional ``──`` rail anchor."""
    g = glyphs or resolve_glyph_set()
    pill_s = resolve_style("pill.active" if active else "pill.idle", no_color=no_color)
    clean = label.strip()
    out = Text()
    if lead_rule:
        edge_ch = "-" if g is ASCII_GLYPHS else "─"
        out.append(edge_ch, style=resolve_style("code.edge", no_color=no_color))
    if interactive:
        arrow = g.expand_open if expanded else g.expand_closed
        out.append(f" {arrow} {clean} ", style=pill_s)
    else:
        out.append(f" {clean} ", style=pill_s)
    return out


def _build_live_code_rule(
    label: str,
    *,
    cols: int,
    suffix: Text | None = None,
    prefix: Text | None = None,
    interactive: bool = False,
    pill_active: bool = False,
    glyphs: GlyphSet,
    no_color: bool,
) -> Text:
    """Build a classic fast-agent ANSI-16 short code-rule line (inverse pill when expandable, muted label when static)."""
    edge_ch = "-" if glyphs is ASCII_GLYPHS else "─"
    edge_s = resolve_style("code.edge", no_color=no_color)
    target = min(max(12, cols), 56)

    line = Text()
    if prefix is not None and prefix.plain:
        line.append_text(prefix)
    else:
        line.append(edge_ch, style=edge_s)

    clean = label.strip()
    if clean:
        if interactive:
            pill_s = resolve_style("pill.active" if pill_active else "pill.idle", no_color=no_color)
            line.append(f" {clean} ", style=pill_s)
        else:
            lbl_s = resolve_style("muted_emph", no_color=no_color)
            line.append(f" {clean} ", style=lbl_s)

    if suffix is not None and suffix.plain:
        line.append(" ")
        line.append_text(suffix)

    used = cell_len(line.plain)
    rem = target - used
    if rem >= 3:
        line.append(" ")
        line.append(edge_ch * (rem - 1), style=edge_s)
    elif rem >= 1 and (suffix is None or not suffix.plain):
        line.append(edge_ch * rem, style=edge_s)
    return _fit_line(line, cols)


def render_assistant_turn_header(
    agent_name: str,
    *,
    cols: int,
    model: str | None = None,
    after_machinery: bool = False,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> Text:
    """Assistant prose sits directly in the transcript with whitespace separation (no ``▎◀`` rail/rule)."""
    _ = (agent_name, cols, model, after_machinery, glyphs, no_color)
    return Text()


def _shorten_home_path(raw_path: str) -> str:
    clean = raw_path.strip()
    if not clean:
        return ""
    try:
        home = str(Path.home())
    except Exception:
        home = ""
    if home and clean.startswith(home):
        suffix = clean[len(home) :]
        return "~" if not suffix else f"~{suffix}"
    return clean


def _build_bar_alert(
    world: WorldStateSnapshot,
    *,
    glyphs: GlyphSet,
    ascii_mode: bool,
    no_color: bool,
) -> tuple[str, Style] | None:
    """Return the highest-priority actionable MCP or background-task alert, or None when healthy."""
    fail_s = resolve_style("state.fail", no_color=no_color)
    warn_s = resolve_style("state.attention", no_color=no_color)
    arrow = "->" if ascii_mode else "→"

    unhealthy_mcp = [
        srv
        for srv in world.mcp_servers.values()
        if srv.state in ("auth_expired", "disconnected", "degraded", "reconnecting")
    ]
    if unhealthy_mcp:
        rank = {"auth_expired": 0, "disconnected": 1, "degraded": 2, "reconnecting": 3}
        unhealthy_mcp.sort(key=lambda s: (rank.get(s.state, 9), s.server_name))
        primary = unhealthy_mcp[0]
        extra = f" +{len(unhealthy_mcp) - 1}" if len(unhealthy_mcp) > 1 else ""
        if primary.state == "auth_expired":
            return (f"{glyphs.fail} {primary.server_name} auth {arrow} /mcp{extra}", fail_s)
        if primary.state == "disconnected":
            return (f"{glyphs.fail} {primary.server_name} {arrow} /mcp{extra}", fail_s)
        return (f"{glyphs.running} {primary.server_name}{extra}", warn_s)

    blocked_tasks = [t for t in world.background_tasks.values() if t.state == "blocked"]
    if blocked_tasks:
        t0 = blocked_tasks[0]
        extra = f" +{len(blocked_tasks) - 1}" if len(blocked_tasks) > 1 else ""
        return (f"{glyphs.needs_you} {t0.label} needs input{extra}", warn_s)

    failed_tasks = [t for t in world.background_tasks.values() if t.state == "failed"]
    if failed_tasks:
        t0 = failed_tasks[0]
        extra = f" +{len(failed_tasks) - 1}" if len(failed_tasks) > 1 else ""
        return (f"{glyphs.fail} {t0.label} failed{extra}", fail_s)

    return None


def _format_bar_cache_warm(
    world: WorldStateSnapshot,
    *,
    ascii_mode: bool,
    no_color: bool,
    now_ts: float | None = None,
) -> tuple[str, Style] | None:
    """Format prompt-cache warmth in a calm dim semantic style for the single bottom bar."""
    warm_s = resolve_style("state.ok_dim", no_color=no_color)
    miss_s = resolve_style("state.warn_dim", no_color=no_color)
    expired_s = resolve_style("state.fail_dim", no_color=no_color)
    now_val = time.time() if now_ts is None else now_ts

    if world.cache_warm_state == "failed":
        return ("warm failed", expired_s)

    if world.cache_warm_state == "active":
        if world.cache_warm_last_outcome == "miss":
            return ("warm miss", miss_s)
        if world.cache_warm_pings_total > 0:
            tick = "+" if ascii_mode else "✓"
            if world.cache_warm_pings_ok == world.cache_warm_pings_total:
                return (f"warm {tick} {world.cache_warm_pings_ok}", warm_s)
            return (
                f"warm {tick} {world.cache_warm_pings_ok}/{world.cache_warm_pings_total}",
                miss_s,
            )
        if world.cache_warm_until is not None and world.cache_warm_until > now_val:
            rem_m = max(1, int(math.ceil((world.cache_warm_until - now_val) / 60.0)))
            return (f"warm {rem_m}m", warm_s)
        return ("warm", warm_s)

    rem_s: float | None = None
    if world.cache_warm_lapses_at is not None:
        rem_s = world.cache_warm_lapses_at - now_val
    elif world.cache_warm_remaining_s is not None:
        rem_s = world.cache_warm_remaining_s

    if rem_s is None:
        return None
    if rem_s <= 0:
        return ("cache cold", expired_s)
    rem_i = max(1, int(rem_s))
    if rem_i >= 3600:
        hrs = rem_i // 3600
        mins = (rem_i % 3600) // 60
        return (f"cache {hrs}h{mins:02d}m" if mins else f"cache {hrs}h", warm_s)
    if rem_i >= 600:
        return (f"cache {int(round(rem_i / 60.0))}m", warm_s)
    return (f"cache {rem_i // 60}:{rem_i % 60:02d}", warm_s)


def _center_cell_str(text: str, width: int) -> str:
    w = cell_len(text)
    if w >= width:
        return text
    pad = width - w
    left_pad = pad // 2
    right_pad = pad - left_pad
    return (" " * left_pad) + text + (" " * right_pad)


def _render_active_pulse(
    world: WorldStateSnapshot,
    turn: TurnRecord | None,
    *,
    cols: int,
    tick: int | None,
    glyphs: GlyphSet,
) -> str:
    frame_idx = current_spinner_tick() if tick is None else tick
    is_inbound = world.phase in ("responding", "scripting")
    is_running_ops = world.phase == "running"
    narrow = cols < 46

    if world.phase == "compacting":
        comp_frames = glyphs.compacting_frames
        step = (frame_idx // 2) if tick is None else frame_idx
        pulse_comp = comp_frames[step % len(comp_frames)]
        if narrow:
            target_w = 3 if glyphs is ASCII_GLYPHS else 4
            pulse_comp = pulse_comp[:target_w]
        return pulse_comp

    if is_running_ops:
        cloud_cells = (3 if narrow else 5) if glyphs is ASCII_GLYPHS else (4 if narrow else 7)
        op_count = (
            sum(
                (1 + it.call_count)
                if isinstance(it, SandboxCellItem)
                else (1 if isinstance(it, ToolRowItem) else 0)
                for it in turn.items
            )
            if turn is not None
            else 0
        )
        seed_tok = round(world.phase_started_at, 3) + op_count * 0.001
        return render_diffuse_cloud_frame(
            cells=cloud_cells,
            tick=frame_idx,
            seed_token=seed_tok,
            ascii_mode=(glyphs is ASCII_GLYPHS),
        )

    base_frames = glyphs.braille_pulse_reverse_frames if is_inbound else glyphs.braille_pulse_frames
    pulse = base_frames[frame_idx % len(base_frames)]
    if narrow and len(pulse) > 4:
        if glyphs is ASCII_GLYPHS:
            compact_frames = (
                ("--|", "-|-", "|--", "---") if is_inbound else ("|--", "-|-", "--|", "---")
            )
        else:
            compact_fwd = (
                "⠆   ",
                "⠶   ",
                "⠰⠆  ",
                " ⠶  ",
                " ⠰⠆ ",
                "  ⠶ ",
                "  ⠰⠆",
                "   ⠶",
                "   ⠰",
                "    ",
            )
            compact_frames = (
                (*compact_fwd[:-1][::-1], compact_fwd[-1]) if is_inbound else compact_fwd
            )
        pulse = compact_frames[frame_idx % len(compact_frames)]
    return pulse


def _clean_phase_detail(raw_detail: str) -> str:
    raw_parts = [p.strip() for p in raw_detail.split("·") if p.strip()]
    dedup_parts: list[str] = []
    for p in raw_parts:
        if not dedup_parts or dedup_parts[-1].casefold() != p.casefold():
            dedup_parts.append(p)
    return " · ".join(dedup_parts)


def render_status_bar(
    world: WorldStateSnapshot,
    *,
    cols: int,
    turn: TurnRecord | None = None,
    tick: int | None = None,
    active_elicitation: ElicitationSheetRequest | None = None,
    multiline: bool = False,
    disclosure: DisclosureLevel = "minimal",
    toast: str | None = None,
    show_startup_hints: bool = False,
    show_nav_hint: bool | None = None,
    view_mode: Literal["stream", "workbench"] = "stream",
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> Text:
    """Render fast-agent's ultra-quiet signal-only 1-line ANSI-16 bottom status bar."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    muted = resolve_style("muted", no_color=is_no_color)
    strong = resolve_style("strong", no_color=is_no_color)
    edge_s = resolve_style("code.edge", no_color=is_no_color)
    pulse_s = resolve_style("state.pulse", no_color=is_no_color)
    peer_s = resolve_style("role.peer", no_color=is_no_color)
    warn_s = resolve_style("state.attention", no_color=is_no_color)
    ok_dim_s = resolve_style("state.ok_dim", no_color=is_no_color)
    warn_dim_s = resolve_style("state.warn_dim", no_color=is_no_color)
    fail_dim_s = resolve_style("state.fail_dim", no_color=is_no_color)
    sep = " . " if ascii_mode else " · "
    narrow = cols < 46
    inner_w = (3 if narrow else 5) if ascii_mode else (4 if narrow else 7)

    raw_model_label = (
        _short_model_name(world.model) if world.model else (world.agent_name or "fast-agent")
    )
    source_prefix = {
        "codex": "inf:" if ascii_mode else "∞",
        "overlay": "v:" if ascii_mode else "▼",
        "copilot": "(cp) ",
        "copilot_codex": "(cp) inf:" if ascii_mode else "(cp) ∞",
    }.get(world.model_source, "")
    model_label = f"{source_prefix}{raw_model_label}"
    pct_val = world.context_used_pct
    if pct_val is not None:
        pct_clamped = max(0, min(999, int(round(pct_val))))
        ctx_str = f"ctx {pct_clamped}%"
        ctx_style = fail_dim_s if pct_val > 90.0 else (warn_dim_s if pct_val > 70.0 else ok_dim_s)
    else:
        ctx_str = ""
        ctx_style = muted

    warm_token = _format_bar_cache_warm(world, ascii_mode=ascii_mode, no_color=is_no_color)

    gauge_tokens: list[tuple[str, Style]] = []
    if not ascii_mode:
        r_glyph = _REASONING_GAUGE_MAP.get((world.reasoning_effort or "").casefold(), "")
        v_glyph = _VERBOSITY_GAUGE_MAP.get((world.text_verbosity or "").casefold(), "")
        if r_glyph:
            gauge_tokens.append((r_glyph, peer_s))
        if v_glyph:
            gauge_tokens.append((v_glyph, peer_s))
    if world.service_tier_supported or world.service_tier:
        st_val = (world.service_tier or "").casefold()
        st_glyph = ">>" if ascii_mode else "»"
        if st_val == "ultrafast":
            st_style = resolve_style("needs_you", no_color=is_no_color)
        elif st_val == "fast":
            st_style = resolve_style("state.fail", no_color=is_no_color)
        elif st_val == "flex":
            st_style = peer_s
        else:
            st_style = resolve_style("structure", no_color=is_no_color)
        gauge_tokens.append((st_glyph, st_style))
    if world.web_search_supported:
        ws_glyph = "+" if ascii_mode else "⊕"
        ws_style = (
            resolve_style("role.assistant", no_color=is_no_color)
            if world.web_search_enabled
            else resolve_style("structure", no_color=is_no_color)
        )
        gauge_tokens.append((ws_glyph, ws_style))
    if world.web_fetch_supported:
        wf_glyph = "v" if ascii_mode else "⇣"
        wf_style = (
            resolve_style("role.assistant", no_color=is_no_color)
            if world.web_fetch_enabled
            else resolve_style("structure", no_color=is_no_color)
        )
        gauge_tokens.append((wf_glyph, wf_style))

    cap_mode = (
        world.capability_mode
        if world.capability_mode and world.capability_mode.casefold() != "standard"
        else ""
    )
    agent_prefix = (
        world.agent_name
        if world.agent_name
        and world.model
        and world.agent_name not in ("agent", "fast-agent", "default")
        else ""
    )

    alert = _build_bar_alert(world, glyphs=g, ascii_mode=ascii_mode, no_color=is_no_color)
    toast_token: tuple[str, Style] | None = None
    if toast:
        toast_style = (
            warn_s
            if any(k in toast.lower() for k in ("ctrl+c", "cancel", "interrupt", "fail"))
            else muted
        )
        toast_token = (toast, toast_style)

    def _build_conduit(inner_text: str | Text, inner_style: Style | None = None) -> Text:
        slot = Text()
        slot.append(g.conduit_border_left, style=edge_s)
        if isinstance(inner_text, Text):
            slot.append_text(inner_text)
        else:
            slot.append(inner_text, style=inner_style or "")
        slot.append(g.conduit_border_right, style=edge_s)
        return slot

    # Alert-only TDV chip (!T / !V / !D): zero characters when healthy.
    tdv_alert_letters: set[str] = set()
    for raw_flag in world.tdv_alerts:
        norm = raw_flag.strip().lstrip("!").upper()
        if norm in ("T", "TEXT"):
            tdv_alert_letters.add("T")
        elif norm in ("V", "VISION", "IMAGE"):
            tdv_alert_letters.add("V")
        elif norm in ("D", "DOC", "DOCUMENT", "PDF"):
            tdv_alert_letters.add("D")
    sup_t, sup_v, sup_d = world.tdv_supported
    for raw_kind in world.draft_attachment_kinds:
        k_low = raw_kind.strip().casefold()
        if k_low in ("image", "vision", "img") or k_low.startswith("image/"):
            if not sup_v:
                tdv_alert_letters.add("V")
        elif k_low in ("document", "pdf", "doc") or k_low == "application/pdf":
            if not sup_d:
                tdv_alert_letters.add("D")
        elif k_low in ("text", "txt") or k_low.startswith("text/"):
            if not sup_t:
                tdv_alert_letters.add("T")
    tdv_alert_str = " ".join(f"!{ch}" for ch in ("T", "V", "D") if ch in tdv_alert_letters)

    def _build_steady_model(
        *,
        inc_cap: bool,
        inc_agent: bool,
        inc_gauges: bool,
        inc_view: bool,
        inc_tdv: bool = True,
    ) -> Text:
        left = Text()
        if inc_cap and cap_mode:
            left.append(cap_mode, style=peer_s)
            left.append(" ")
        if inc_agent and agent_prefix:
            left.append(agent_prefix, style=muted)
            left.append(sep, style=muted)
        left.append(model_label, style=peer_s)
        if inc_gauges and gauge_tokens:
            for tok, sty in gauge_tokens:
                left.append(" ")
                left.append(tok, style=sty)
        if inc_tdv and tdv_alert_str:
            left.append(" ")
            left.append(tdv_alert_str, style=fail_dim_s)
        if inc_view and disclosure != "minimal":
            left.append(sep, style=muted)
            left.append(disclosure, style=peer_s)
        return left

    # --- Active mode: elicitation or non-idle phase ---
    if active_elicitation is not None or world.phase != "idle":
        if active_elicitation is not None:
            conduit = _build_conduit(_center_cell_str(g.needs_you, inner_w), warn_s)

            def _build_elicit_left(
                *, inc_cap: bool, inc_agent: bool, inc_gauges: bool, inc_view: bool
            ) -> Text:
                left = conduit.copy()
                left.append(" ")
                left.append_text(
                    _build_steady_model(
                        inc_cap=inc_cap,
                        inc_agent=inc_agent,
                        inc_gauges=inc_gauges,
                        inc_view=inc_view,
                    )
                )
                left.append(sep, style=muted)
                left.append(active_elicitation.server_name, style=strong)
                left.append(" needs input", style=muted)
                return left

            compact_elicit = conduit.copy()
            compact_elicit.append(" ")
            compact_elicit.append(active_elicitation.server_name, style=strong)
            compact_elicit.append(" needs input", style=muted)

            elicit_left_opts = [
                _build_elicit_left(inc_cap=True, inc_agent=True, inc_gauges=True, inc_view=True),
                _build_elicit_left(inc_cap=True, inc_agent=False, inc_gauges=True, inc_view=True),
                _build_elicit_left(inc_cap=False, inc_agent=False, inc_gauges=True, inc_view=True),
                _build_elicit_left(
                    inc_cap=False, inc_agent=False, inc_gauges=False, inc_view=False
                ),
                compact_elicit,
            ]
            elicit_right_opts: list[Text] = []
            for inc_a, inc_t, inc_c in (
                (True, True, True),
                (True, True, False),
                (True, False, True),
                (False, True, True),
                (False, False, True),
                (False, False, False),
            ):
                segs: list[tuple[str, Style]] = []
                if inc_a and alert is not None:
                    segs.append(alert)
                if inc_t and toast_token is not None:
                    segs.append(toast_token)
                if inc_c and ctx_str:
                    segs.append((ctx_str, ctx_style))
                rt = Text()
                for idx, (stxt, ssty) in enumerate(segs):
                    if idx > 0:
                        rt.append(sep, style=muted)
                    rt.append(stxt, style=ssty)
                elicit_right_opts.append(rt)

            for left_cand in elicit_left_opts:
                for right_cand in elicit_right_opts:
                    need = cell_len(left_cand.plain) + (
                        cell_len(right_cand.plain) + 2 if right_cand.plain else 0
                    )
                    if need <= cols:
                        return _join_left_right(left_cand, right_cand, cols=cols)
            return _fit_line(compact_elicit, cols)

        # Active non-idle phase
        pulse = _render_active_pulse(world, turn, cols=cols, tick=tick, glyphs=g)
        active_pulse_s = peer_s if world.phase == "compacting" else pulse_s
        conduit = _build_conduit(pulse, active_pulse_s)
        phase_map = {
            "responding": "writing",
            "scripting": "writing",
        }
        phase_word = phase_map.get(world.phase, world.phase)
        started = turn.started_at if turn is not None else world.phase_started_at
        elapsed_str = _fmt_live_seconds(max(0.0, time.monotonic() - started))
        clean_detail = _clean_phase_detail(world.phase_detail) if world.phase_detail else ""

        def _build_active_left(
            *,
            inc_model: bool,
            inc_cap: bool,
            inc_agent: bool,
            inc_gauges: bool,
            inc_view: bool,
            detail_text: str = "",
        ) -> Text:
            left = conduit.copy()
            left.append(" ")
            if inc_model:
                left.append_text(
                    _build_steady_model(
                        inc_cap=inc_cap,
                        inc_agent=inc_agent,
                        inc_gauges=inc_gauges,
                        inc_view=inc_view,
                    )
                )
                left.append(sep, style=muted)
            left.append(phase_word, style=strong)
            if detail_text:
                left.append(sep, style=muted)
                left.append(detail_text, style=muted)
            left.append(f"{sep}{elapsed_str}", style=muted)
            return left

        esc_hint = "esc to interrupt" if cols >= 84 else ("esc stop" if cols >= 64 else "")

        def _build_active_right(
            *, inc_alert: bool, inc_toast: bool, inc_esc: bool, inc_ctx: bool
        ) -> Text:
            segs: list[tuple[str, Style]] = []
            if inc_alert and alert is not None:
                segs.append(alert)
            if inc_toast and toast_token is not None:
                segs.append(toast_token)
            if (
                inc_esc
                and esc_hint
                and not (inc_alert and alert)
                and not (inc_toast and toast_token)
            ):
                segs.append((esc_hint, muted))
            if inc_ctx and ctx_str:
                segs.append((ctx_str, ctx_style))
            rt = Text()
            for idx, (stxt, ssty) in enumerate(segs):
                if idx > 0:
                    rt.append(sep, style=muted)
                rt.append(stxt, style=ssty)
            return rt

        active_right_opts = [
            _build_active_right(inc_alert=True, inc_toast=True, inc_esc=True, inc_ctx=True),
            _build_active_right(inc_alert=True, inc_toast=True, inc_esc=False, inc_ctx=True),
            _build_active_right(inc_alert=True, inc_toast=True, inc_esc=True, inc_ctx=False),
            _build_active_right(inc_alert=True, inc_toast=True, inc_esc=False, inc_ctx=False),
            _build_active_right(inc_alert=False, inc_toast=False, inc_esc=True, inc_ctx=True),
            _build_active_right(inc_alert=False, inc_toast=False, inc_esc=False, inc_ctx=True),
            _build_active_right(inc_alert=False, inc_toast=False, inc_esc=True, inc_ctx=False),
            Text(),
        ]
        active_left_specs = (
            (True, True, True, True, True),
            (True, True, False, True, True),
            (True, False, False, True, True),
            (True, False, False, False, True),
            (True, False, False, False, False),
            (False, False, False, False, False),
        )
        for inc_m, inc_c, inc_a, inc_g, inc_v in active_left_specs:
            base_left = _build_active_left(
                inc_model=inc_m,
                inc_cap=inc_c,
                inc_agent=inc_a,
                inc_gauges=inc_g,
                inc_view=inc_v,
            )
            for right_cand in active_right_opts:
                need = cell_len(base_left.plain) + (
                    cell_len(right_cand.plain) + 2 if right_cand.plain else 0
                )
                if need <= cols:
                    if clean_detail:
                        detail_budget = cols - need - cell_len(sep)
                        if detail_budget >= 6:
                            trimmed_detail = truncate_text_cells(
                                Text(clean_detail), detail_budget
                            ).plain
                            base_left = _build_active_left(
                                inc_model=inc_m,
                                inc_cap=inc_c,
                                inc_agent=inc_a,
                                inc_gauges=inc_g,
                                inc_view=inc_v,
                                detail_text=trimmed_detail,
                            )
                    return _join_left_right(base_left, right_cand, cols=cols)

        if toast_token is not None:
            return _fit_line(Text(toast_token[0], style=toast_token[1]), cols)
        return _fit_line(
            _build_active_left(
                inc_model=False, inc_cap=False, inc_agent=False, inc_gauges=False, inc_view=False
            ),
            cols,
        )

    # --- Idle mode: permanent carved-out conduit slot ---
    running_bg = sum(1 for t in world.background_tasks.values() if t.state == "running")
    wake_token: tuple[str, Style] | None = None
    if world.external_wake_active or running_bg > 0:
        ctx_in_conduit = False
        if world.external_wake_active:
            summary_raw = (world.external_wake_summary or "").strip()
            wait_count = world.external_wake_count if world.external_wake_count > 0 else running_bg
            if wait_count > 0 and not narrow:
                candidate_inner = f"{g.queued} {wait_count}"
                raw_inner = candidate_inner if cell_len(candidate_inner) <= inner_w else g.queued
            elif (
                "hc" in summary_raw.casefold()
                and not narrow
                and cell_len(f"{g.queued} hc") <= inner_w
            ):
                raw_inner = f"{g.queued} hc"
            else:
                raw_inner = g.queued
            elapsed_wait = (
                _format_wait_elapsed(max(0.0, time.monotonic() - world.external_wake_since))
                if world.external_wake_since is not None
                else ""
            )
            if summary_raw and elapsed_wait:
                wake_label = f"{summary_raw}{sep}{elapsed_wait}"
            elif summary_raw:
                wake_label = summary_raw
            elif elapsed_wait and wait_count > 0:
                wake_label = f"{g.queued} {wait_count}{sep}{elapsed_wait}"
            elif elapsed_wait:
                wake_label = f"{g.queued} {elapsed_wait}"
            else:
                wake_label = ""
            if wake_label:
                wake_token = (wake_label, peer_s)
        else:
            raw_inner = f"{g.background} {running_bg}"
        centered_inner = _center_cell_str(raw_inner, inner_w)
        if world.external_wake_active and raw_inner.startswith(g.queued):
            idx_q = centered_inner.find(g.queued)
            conduit_inner = Text()
            conduit_inner.append(centered_inner[:idx_q])
            conduit_inner.append(g.queued, style=muted)
            conduit_inner.append(centered_inner[idx_q + len(g.queued) :], style=peer_s)
            idle_conduit = _build_conduit(conduit_inner)
        else:
            idle_conduit = _build_conduit(centered_inner, peer_s)
    elif pct_val is not None:
        ctx_in_conduit = True
        pct_str = f"{pct_clamped}%"
        idle_inner = _center_cell_str(pct_str, inner_w) if cell_len(pct_str) <= inner_w else pct_str
        idle_conduit = _build_conduit(idle_inner, ctx_style)
    else:
        ctx_in_conduit = True
        idle_inner = " " * inner_w
        idle_conduit = _build_conduit(idle_inner, muted)

    ctrl_o_label = "ctrl+o stream" if view_mode == "workbench" else "ctrl+o screen"
    startup_tiers = (
        [
            f"? shortcuts{sep}/ commands{sep}F3 view{sep}F4 stats{sep}{ctrl_o_label}",
            f"? shortcuts{sep}/ commands{sep}F3 view{sep}ctrl+o",
            f"? shortcuts{sep}/ cmds",
        ]
        if show_startup_hints and not toast_token and not alert
        else []
    )
    want_nav_hint = (
        (view_mode == "workbench" and not show_startup_hints)
        if show_nav_hint is None
        else show_nav_hint
    )
    nav_hint_text = (
        "[Tab] to navigate"
        if want_nav_hint and not show_startup_hints and not toast_token and not alert
        else ""
    )
    nav_hint_s = resolve_style("structure", no_color=is_no_color) + muted

    def _build_left(
        *,
        inc_cap: bool,
        inc_agent: bool,
        inc_gauges: bool,
        inc_view: bool,
        inc_tdv: bool = True,
    ) -> Text:
        left = idle_conduit.copy()
        left.append(" ")
        left.append_text(
            _build_steady_model(
                inc_cap=inc_cap,
                inc_agent=inc_agent,
                inc_gauges=inc_gauges,
                inc_view=inc_view,
                inc_tdv=inc_tdv,
            )
        )
        return left

    show_right_ctx = not ctx_in_conduit

    attach_base: tuple[str, Style] | None = None
    attach_full: tuple[str, Style] | None = None
    if world.draft_attachment_count > 0:
        att_lbl = (
            f"att{world.draft_attachment_count}"
            if ascii_mode
            else f"▲{world.draft_attachment_count}"
        )
        att_sty = warn_s if world.draft_attachment_questionable else ok_dim_s
        attach_base = (
            (f"{att_lbl}!", att_sty) if world.draft_attachment_questionable else (att_lbl, att_sty)
        )
        attach_full = (
            (f"{att_lbl} !mime", att_sty) if world.draft_attachment_questionable else attach_base
        )

    compact_chip: Text | None = None
    if world.last_compaction_pct is not None and world.phase == "idle":
        b_pct, a_pct = world.last_compaction_pct
        c_arrow = "->" if ascii_mode else "→"
        a_sty = fail_dim_s if a_pct > 90 else (warn_dim_s if a_pct > 70 else ok_dim_s)
        compact_chip = Text()
        compact_chip.append(f"compacted {b_pct}{c_arrow}", style=muted)
        compact_chip.append(f"{a_pct}%", style=a_sty)

    def _build_right(
        *,
        inc_alert: bool,
        inc_toast: bool,
        startup_hint: str,
        inc_nav: bool = False,
        inc_attach: bool = True,
        inc_attach_mime: bool = True,
        inc_wake: bool,
        inc_warm: bool,
        inc_compact: bool = True,
        inc_ctx: bool,
        inc_qmark: bool,
    ) -> Text:
        segments: list[Text | tuple[str, Style]] = []
        if inc_alert and alert is not None:
            segments.append(alert)
        if inc_toast and toast_token is not None:
            segments.append(toast_token)
        if inc_attach and attach_base is not None:
            segments.append(
                attach_full if (inc_attach_mime and attach_full is not None) else attach_base
            )
        if startup_hint:
            segments.append((startup_hint, muted))
        if inc_nav and nav_hint_text and not startup_hint:
            segments.append((nav_hint_text, nav_hint_s))
        if inc_wake and wake_token is not None:
            segments.append(wake_token)
        if inc_warm and warm_token is not None:
            segments.append(warm_token)
        if inc_compact and compact_chip is not None:
            segments.append(compact_chip)
        if inc_ctx and show_right_ctx and ctx_str:
            segments.append((ctx_str, ctx_style))
        if inc_qmark and not startup_hint:
            segments.append(("?", muted))

        right = Text()
        for idx, seg in enumerate(segments):
            if idx > 0:
                right.append(sep, style=muted)
            if isinstance(seg, Text):
                right.append_text(seg)
            else:
                right.append(seg[0], style=seg[1])
        return right

    right_options: list[Text] = []
    if startup_tiers:
        for hint_str in startup_tiers:
            right_options.append(
                _build_right(
                    inc_alert=False,
                    inc_toast=False,
                    startup_hint=hint_str,
                    inc_wake=True,
                    inc_warm=True,
                    inc_ctx=True,
                    inc_qmark=False,
                )
            )
            right_options.append(
                _build_right(
                    inc_alert=False,
                    inc_toast=False,
                    startup_hint=hint_str,
                    inc_wake=True,
                    inc_warm=False,
                    inc_compact=False,
                    inc_ctx=True,
                    inc_qmark=False,
                )
            )
            right_options.append(
                _build_right(
                    inc_alert=False,
                    inc_toast=False,
                    startup_hint=hint_str,
                    inc_attach_mime=False,
                    inc_wake=False,
                    inc_warm=False,
                    inc_compact=False,
                    inc_ctx=True,
                    inc_qmark=False,
                )
            )
    if nav_hint_text:
        right_options.append(
            _build_right(
                inc_alert=True,
                inc_toast=True,
                startup_hint="",
                inc_nav=True,
                inc_wake=True,
                inc_warm=True,
                inc_ctx=True,
                inc_qmark=True,
            )
        )
    right_options.extend(
        [
            _build_right(
                inc_alert=True,
                inc_toast=True,
                startup_hint="",
                inc_wake=True,
                inc_warm=True,
                inc_ctx=True,
                inc_qmark=True,
            ),
            _build_right(
                inc_alert=True,
                inc_toast=True,
                startup_hint="",
                inc_wake=True,
                inc_warm=True,
                inc_compact=False,
                inc_ctx=True,
                inc_qmark=True,
            ),
            _build_right(
                inc_alert=True,
                inc_toast=True,
                startup_hint="",
                inc_wake=True,
                inc_warm=False,
                inc_compact=False,
                inc_ctx=True,
                inc_qmark=True,
            ),
            _build_right(
                inc_alert=True,
                inc_toast=True,
                startup_hint="",
                inc_attach_mime=False,
                inc_wake=False,
                inc_warm=False,
                inc_compact=False,
                inc_ctx=True,
                inc_qmark=True,
            ),
            _build_right(
                inc_alert=True,
                inc_toast=bool(not alert),
                startup_hint="",
                inc_attach_mime=False,
                inc_wake=True,
                inc_warm=False,
                inc_compact=False,
                inc_ctx=True,
                inc_qmark=False,
            ),
            _build_right(
                inc_alert=True,
                inc_toast=bool(not alert),
                startup_hint="",
                inc_attach_mime=False,
                inc_wake=False,
                inc_warm=False,
                inc_compact=False,
                inc_ctx=True,
                inc_qmark=False,
            ),
            _build_right(
                inc_alert=False,
                inc_toast=True,
                startup_hint="",
                inc_attach=False,
                inc_wake=False,
                inc_warm=False,
                inc_compact=False,
                inc_ctx=True,
                inc_qmark=False,
            ),
            _build_right(
                inc_alert=False,
                inc_toast=False,
                startup_hint="",
                inc_attach=False,
                inc_wake=True,
                inc_warm=False,
                inc_compact=False,
                inc_ctx=True,
                inc_qmark=False,
            ),
            _build_right(
                inc_alert=False,
                inc_toast=False,
                startup_hint="",
                inc_attach=True,
                inc_attach_mime=False,
                inc_wake=False,
                inc_warm=False,
                inc_compact=False,
                inc_ctx=True,
                inc_qmark=True,
            ),
            _build_right(
                inc_alert=False,
                inc_toast=False,
                startup_hint="",
                inc_attach=False,
                inc_wake=False,
                inc_warm=False,
                inc_compact=False,
                inc_ctx=True,
                inc_qmark=True,
            ),
            _build_right(
                inc_alert=False,
                inc_toast=False,
                startup_hint="",
                inc_attach=False,
                inc_wake=False,
                inc_warm=False,
                inc_compact=False,
                inc_ctx=True,
                inc_qmark=False,
            ),
        ]
    )

    left_options = [
        _build_left(inc_cap=True, inc_agent=True, inc_gauges=True, inc_view=True, inc_tdv=True),
        _build_left(inc_cap=True, inc_agent=False, inc_gauges=True, inc_view=True, inc_tdv=True),
        _build_left(inc_cap=False, inc_agent=False, inc_gauges=True, inc_view=True, inc_tdv=True),
        _build_left(inc_cap=False, inc_agent=False, inc_gauges=False, inc_view=True, inc_tdv=True),
        _build_left(inc_cap=False, inc_agent=False, inc_gauges=False, inc_view=False, inc_tdv=True),
        _build_left(
            inc_cap=False, inc_agent=False, inc_gauges=False, inc_view=False, inc_tdv=False
        ),
    ]

    for left_cand in left_options:
        for right_cand in right_options:
            need = cell_len(left_cand.plain) + (
                cell_len(right_cand.plain) + 2 if right_cand.plain else 0
            )
            if need <= cols:
                return _join_left_right(left_cand, right_cand, cols=cols)

    if toast_token is not None:
        return _fit_line(Text(toast_token[0], style=toast_token[1]), cols)
    return _fit_line(left_options[-1], cols)


def render_shortcuts_card(
    world: WorldStateSnapshot,
    *,
    cols: int,
    disclosure: DisclosureLevel = "calm",
    multiline: bool = False,
    view_mode: Literal["stream", "workbench"] = "stream",
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> list[Text]:
    """Render the unified `?` / `F1` live keymap & ambient status card for StreamSession and WorkbenchApp."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    safe_cols = max(20, cols)
    edge_ch = "-" if ascii_mode else "─"
    sep = " . " if ascii_mode else " · "
    edge_s = resolve_style("code.edge", no_color=is_no_color)
    muted = resolve_style("muted", no_color=is_no_color)
    key_s = resolve_style("text", no_color=is_no_color)
    val_s = resolve_style("role.peer", no_color=is_no_color)
    ok_s = resolve_style("state.ok", no_color=is_no_color)
    fail_s = resolve_style("state.fail", no_color=is_no_color)
    warn_s = resolve_style("state.attention", no_color=is_no_color)

    header = Text()
    header.append(f"{edge_ch * 2} ", style=edge_s)
    header.append("shortcuts & status ", style=muted)
    right_hint = Text()
    right_hint.append(" ? or esc to close ", style=muted)
    right_hint.append(edge_ch * 2, style=edge_s)
    rem = safe_cols - cell_len(header.plain) - cell_len(right_hint.plain)
    if rem >= 2:
        header.append(edge_ch * rem, style=edge_s)
        header.append_text(right_hint)
    elif safe_cols > cell_len(header.plain):
        header.append(edge_ch * (safe_cols - cell_len(header.plain)), style=edge_s)
    lines: list[Text] = [_fit_line(header, safe_cols)]

    def _row(cat: str, items: list[tuple[str, str, str | None]]) -> Text:
        row = Text()
        row.append(f"  {cat:<7} ", style=muted)
        for idx, (k_txt, desc_txt, live_val) in enumerate(items):
            if idx > 0:
                row.append(sep, style=muted)
            if k_txt:
                row.append(k_txt, style=key_s)
            if desc_txt:
                row.append(f" {desc_txt}" if k_txt else desc_txt, style=muted)
            if live_val:
                row.append(f": {live_val}", style=val_s)
        return _fit_line(row, safe_cols)

    ctrl_o_desc = "stream" if view_mode == "workbench" else "screen"
    lines.append(
        _row(
            "view",
            [
                ("F3", "view", disclosure),
                ("F4", "stats & mcp", None),
                ("ctrl+o", ctrl_o_desc, None),
            ],
        )
    )

    tier_val = (
        (world.service_tier or "off")
        if (world.service_tier_supported or world.service_tier)
        else None
    )
    effort_val = world.reasoning_effort or None
    model_items: list[tuple[str, str, str | None]] = [
        ("shift+tab", "tier", tier_val),
        ("F6", "effort", effort_val),
        ("F7", "verbosity", world.text_verbosity or None),
        ("F8/F9", "web", None),
        ("F5", "agent", None),
    ]
    lines.append(_row("model", model_items))

    lines.append(
        _row(
            "input",
            [
                ("enter", "send", None),
                ("alt+enter", "newline", None),
                ("ctrl+t", "multiline", "on" if multiline else None),
                ("/", "commands", None),
                ("@", "agents", None),
                ("!", "shell", None),
                ("ctrl+v", "image", None),
                ("ctrl+y", "copy", None),
            ],
        )
    )

    env_row = Text()
    env_row.append(f"  {'env':<7} ", style=muted)
    env_started = False

    def _env_sep() -> None:
        nonlocal env_started
        if env_started:
            env_row.append(sep, style=muted)
        env_started = True

    if world.mcp_servers:
        _env_sep()
        unhealthy = [s for s in world.mcp_servers.values() if s.state != "connected"]
        if not unhealthy:
            env_row.append("mcp: ", style=muted)
            env_row.append(f"{len(world.mcp_servers)} healthy", style=ok_s)
        else:
            env_row.append("mcp: ", style=muted)
            names = ", ".join(f"{s.server_name} ({s.state})" for s in unhealthy[:2])
            st = (
                fail_s
                if any(s.state in ("disconnected", "auth_expired") for s in unhealthy)
                else warn_s
            )
            env_row.append(names, style=st)
            env_row.append(" -> /mcp" if ascii_mode else " → /mcp", style=muted)

    if world.capabilities.strip():
        _env_sep()
        env_row.append(f"caps: {world.capabilities.strip()}", style=muted)

    short_cwd = _shorten_home_path(world.cwd)
    if short_cwd:
        _env_sep()
        env_row.append(f"cwd: {short_cwd}", style=muted)

    if world.version:
        _env_sep()
        env_row.append(f"fast-agent {world.version}", style=muted)

    if env_started:
        lines.append(_fit_line(env_row, safe_cols))

    return lines


# ----------------------------------------------------------------------
# Header Bar & Phase Ribbon
# ----------------------------------------------------------------------


def _flashing_cursor_visible(now: float | None = None) -> bool:
    ts = time.monotonic() if now is None else now
    return int(ts / 0.5) % 2 == 0


def append_streaming_cursor(
    text: Text,
    *,
    glyphs: GlyphSet,
    no_color: bool,
    visible: bool | None = None,
) -> None:
    """Append fast-agent's signature 1 Hz flashing `●` dot to an actively streaming segment."""
    is_on = _flashing_cursor_visible() if visible is None else visible
    if is_on:
        text.append(glyphs.stream_cursor, style=resolve_style("state.cursor", no_color=no_color))
    else:
        text.append(" ")


def render_header_bar(
    world: WorldStateSnapshot,
    *,
    cols: int,
    tick: int = 0,
    disclosure: DisclosureLevel | None = None,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> Text:
    """Render the calm 1-line ambient header bar, degrading cleanly across all width tiers."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    tier = width_tier(cols)
    ascii_mode = g is ASCII_GLYPHS

    # Right zone: ctx label + optional braille context gauge + %
    right = Text()
    if world.context_used_pct is not None:
        pct = world.context_used_pct
        if pct > 90.0:
            pct_style = resolve_style("state.critical", no_color=is_no_color)
        elif pct > 70.0:
            pct_style = resolve_style("state.attention", no_color=is_no_color)
        else:
            pct_style = resolve_style("muted", no_color=is_no_color)
        if tier in ("s", "m", "l"):
            right.append("ctx ", style=resolve_style("muted", no_color=is_no_color))
        if tier in ("m", "l"):
            gauge = render_context_gauge(pct, tier=tier, ascii_mode=ascii_mode)
            if gauge:
                right.append(gauge, style=pct_style)
                right.append(" ")
        right.append(f"{pct:.0f}%", style=pct_style)

    # Left zone: calm static status dot (single braille spinner lives exclusively on the bottom phase ribbon!)
    _ = tick
    left = Text()
    if world.phase == "idle":
        left.append(g.idle, style=resolve_style("muted", no_color=is_no_color))
        left.append(" ")
    elif world.phase == "error":
        left.append(g.fail, style=resolve_style("state.fail", no_color=is_no_color))
        left.append(" ")
    else:
        left.append(g.done_dot, style=resolve_style("state.pulse", no_color=is_no_color))
        left.append(" ")

    agent_style = resolve_style(
        f"bold {agent_identity_color(world.agent_name, no_color=is_no_color)}",
        no_color=is_no_color,
    )
    left.append(world.agent_name or "fast-agent", style=agent_style)

    muted = resolve_style("muted", no_color=is_no_color)
    warn = resolve_style("state.attention", no_color=is_no_color)
    fail = resolve_style("state.fail", no_color=is_no_color)
    sep = " · "

    if world.model and tier != "xs":
        left.append(sep, style=muted)
        left.append(
            _short_model_name(world.model), style=resolve_style("text", no_color=is_no_color)
        )
        if world.reasoning_effort and tier in ("m", "l"):
            left.append(f" ({world.reasoning_effort})", style=muted)

    if world.mcp_servers and tier in ("s", "m", "l"):
        left.append(sep, style=muted)
        left.append("mcp ", style=muted)
        for srv in world.mcp_servers.values():
            if srv.state == "connected":
                left.append(g.done_dot, style=muted)
            elif srv.state in ("disconnected", "auth_expired"):
                left.append(g.fail, style=fail)
            else:
                left.append(g.running, style=warn)

    if world.ptc_enabled and tier in ("m", "l"):
        left.append(sep, style=muted)
        left.append("ptc", style=resolve_style("role.tool", no_color=is_no_color))

    if disclosure is not None and tier in ("s", "m", "l"):
        left.append(sep, style=muted)
        disc_style = (
            resolve_style("role.peer", no_color=is_no_color) if disclosure != "minimal" else muted
        )
        left.append(disclosure, style=disc_style)

    return _join_left_right(left, right, cols=cols)


# Exact 110ms per-frame cadence matching classic fast-agent `_BRAILLE_DENSE["interval"] = 110`.
SPINNER_FRAME_SECONDS: float = 0.110


def current_spinner_tick(now: float | None = None) -> int:
    """Return the monotonic 110ms spinner frame index matching classic fast-agent."""
    ts = time.monotonic() if now is None else now
    return int(ts / SPINNER_FRAME_SECONDS)


_BRAILLE_BASE = 0x2800
_BRAILLE_DOT_BIT: tuple[tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def _weighted_dot_pop(
    candidates: list[tuple[int, int]],
    weights: list[float],
    rng: random.Random,
) -> tuple[int, int]:
    total = sum(weights)
    r = rng.random() * total
    acc = 0.0
    for idx, w in enumerate(weights):
        acc += w
        if acc >= r:
            weights.pop(idx)
            return candidates.pop(idx)
    weights.pop()
    return candidates.pop()


def _render_braille_lit(cells: int, lit: set[tuple[int, int]]) -> str:
    chars: list[str] = []
    for cell in range(cells):
        mask = 0
        base_x = cell * 2
        for y in range(4):
            if (base_x, y) in lit:
                mask |= _BRAILLE_DOT_BIT[y][0]
            if (base_x + 1, y) in lit:
                mask |= _BRAILLE_DOT_BIT[y][1]
        chars.append(" " if mask == 0 else chr(_BRAILLE_BASE + mask))
    return "".join(chars)


@functools.lru_cache(maxsize=16)
def _diffuse_cloud_cycle_frames(cells: int, seed_token: float, cycle_idx: int) -> tuple[str, ...]:
    """Generate one Gaussian center-nucleating / edge-evaporating ``diffuse_cloud`` breath cycle."""
    safe_cells = max(1, cells)
    width = safe_cells * 2
    height = 4
    all_coords = [(x, y) for y in range(height) for x in range(width)]
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    def _center_weight(x: int, y: int, *, invert: bool) -> float:
        nx = (x - cx) / max(1.0, cx)
        ny = (y - cy) / max(1.0, cy)
        dist_sq = nx * nx + ny * ny
        return (0.25 + dist_sq * 1.8) if invert else (0.25 + math.exp(-1.6 * dist_sq) * 2.0)

    rng = random.Random(f"diffuse_cloud:{safe_cells}:{seed_token:.6f}:{cycle_idx}")
    dots_per_step = 2 if safe_cells >= 6 else 1
    lit: set[tuple[int, int]] = set()
    frames: list[str] = []

    # 1. Center-biased condensation (fill)
    unlit = list(all_coords)
    fill_weights = [_center_weight(x, y, invert=False) for x, y in unlit]
    while unlit:
        for _ in range(min(dots_per_step, len(unlit))):
            lit.add(_weighted_dot_pop(unlit, fill_weights, rng))
        frames.append(_render_braille_lit(safe_cells, lit))

    # 2. Brief full-cloud hold (3 ticks)
    full_frame = frames[-1]
    frames.extend((full_frame, full_frame, full_frame))

    # 3. Edge-biased evaporation inward (drain)
    lit_list = list(lit)
    drain_weights = [_center_weight(x, y, invert=True) for x, y in lit_list]
    while lit_list:
        for _ in range(min(dots_per_step, len(lit_list))):
            lit.discard(_weighted_dot_pop(lit_list, drain_weights, rng))
        frames.append(_render_braille_lit(safe_cells, lit))

    return tuple(frames)


_CLOUD_PHASE_ANCHOR_TICK: dict[float, int] = {}


def render_diffuse_cloud_frame(
    *,
    cells: int,
    tick: int,
    seed_token: float,
    ascii_mode: bool = False,
) -> str:
    """Render the ``diffuse_cloud`` frame for ``tick``, reseeding on new operations and cycles."""
    safe_cells = max(1, cells)
    key = round(seed_token, 4)
    if key in _CLOUD_PHASE_ANCHOR_TICK:
        anchor = _CLOUD_PHASE_ANCHOR_TICK[key]
    elif tick > 256:
        anchor = tick
        if len(_CLOUD_PHASE_ANCHOR_TICK) >= 16:
            _CLOUD_PHASE_ANCHOR_TICK.pop(next(iter(_CLOUD_PHASE_ANCHOR_TICK)))
        _CLOUD_PHASE_ANCHOR_TICK[key] = anchor
    else:
        anchor = 0
    step = max(0, tick - anchor)
    if ascii_mode:
        ascii_cycle = (
            " " * safe_cells,
            ".".center(safe_cells),
            "..".center(safe_cells),
            "::".center(safe_cells),
            "#" * safe_cells,
            "::".center(safe_cells),
            ".".center(safe_cells),
        )
        return ascii_cycle[step % len(ascii_cycle)]
    # Peak-computing cycle length is deterministic per cell count (all 4 braille rows = 8 dots/cell):
    dots_per_step = 2 if safe_cells >= 6 else 1
    steps_half = math.ceil((safe_cells * 8) / dots_per_step)
    cycle_len = steps_half + 3 + steps_half
    cycle_idx, step_in_cycle = divmod(step, cycle_len)
    frames = _diffuse_cloud_cycle_frames(safe_cells, round(seed_token, 3), cycle_idx)
    return frames[min(step_in_cycle, len(frames) - 1)]


def render_phase_ribbon(
    world: WorldStateSnapshot,
    turn: TurnRecord | None,
    *,
    cols: int,
    tick: int | None = None,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
    active_elicitation: ElicitationSheetRequest | None = None,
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
        mlt_label = (
            f"multiline{sep}alt+enter send{sep}ctrl+t"
            if safe_cols >= 64
            else f"multiline{sep}alt+enter"
        )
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
    muted = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    arg_val_s = resolve_style("syntax.number", no_color=no_color)
    branch_s = resolve_style("tree.branch", no_color=no_color)
    fail_s = muted if cell_completed else resolve_style("state.fail", no_color=no_color)

    branch = glyphs.tree_last if is_last else glyphs.tree_mid
    line = Text()
    line.append(f" {branch} ", style=branch_s)

    if len(batch.calls) == 1:
        call = batch.calls[0]
        label = f"{call.server_name}.{call.tool_name}" if call.server_name else call.tool_name
        is_running = call.state in ("queued", "running")
        line.append(label, style=muted if is_running else text_s)
        if call.subject and call.subject != label:
            if "=" in call.subject:
                k, v = call.subject.split("=", 1)
                line.append(f" {k}=", style=muted)
                line.append(v, style=muted if is_running else arg_val_s)
            else:
                line.append(f" {call.subject}", style=muted if is_running else text_s)
        if call.state == "failed":
            err_note = f" {call.error_text}" if call.error_text else " failed"
            line.append(f" · {glyphs.fail}{err_note}", style=fail_s)
        elif call.result_summary:
            line.append(f" → {call.result_summary}", style=muted)
        if call.duration_s is not None:
            dur = _fmt_duration(call.duration_s)
            if dur:
                line.append(f" · {dur}", style=muted)
        elif is_running:
            line.append("…", style=muted)
        return _fit_line(line, cols)

    # Folded multi-call batch
    ref: SandboxChildCall = batch.calls[0]
    label = f"{ref.server_name}.{ref.tool_name}" if ref.server_name else ref.tool_name
    is_running = batch.running_count > 0
    line.append(f"{label} ×{len(batch.calls)}", style=muted if is_running else text_s)
    if batch.running_count > 0:
        line.append(f" · {batch.completed_count}/{len(batch.calls)}…", style=muted)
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
    glyphs: GlyphSet,
    no_color: bool,
) -> Text | None:
    if cell.state not in ("completed", "failed", "cancelled"):
        return None
    muted = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    fail_s = resolve_style("state.fail", no_color=no_color)

    seal = Text(" ")
    dur = _fmt_duration(cell.duration_s, omit_tiny=True)
    if cell.state == "completed":
        stats: list[str] = []
        if dur:
            stats.append(dur)
        if cell.call_count:
            stats.append(f"{cell.call_count} call{'s' if cell.call_count != 1 else ''}")
        recovered_n = sum(1 for c in cell.calls if c.state == "failed")
        if recovered_n:
            stats.append(f"{recovered_n} recovered")
        has_any = False
        if stats:
            seal.append(" · ".join(stats), style=muted)
            has_any = True
        if cell.return_preview:
            ret_arrow = "->" if glyphs.turn_rule == "--" else "→"
            seal.append(f" · {ret_arrow} " if has_any else f"{ret_arrow} ", style=muted)
            seal.append(cell.return_preview, style=text_s)
            has_any = True
        stdout_lines = (
            cell.stdout_text.rstrip("\n").splitlines() if cell.stdout_text.strip() else []
        )
        if stdout_lines:
            word = "line" if len(stdout_lines) == 1 else "lines"
            prefix_sep = " · " if has_any else ""
            seal.append(f"{prefix_sep}printed {len(stdout_lines)} {word}", style=muted)
            has_any = True
        if not has_any:
            return None
    elif cell.state == "failed":
        lead = f"failed {dur}" if dur else "failed"
        seal.append(lead, style=fail_s)
        if cell.error_headline:
            seal.append(f" · {cell.error_headline}", style=fail_s)
            if cell.error_line_no is not None:
                seal.append(f" (line {cell.error_line_no})", style=muted)
    else:
        lead = f"cancelled {dur}" if dur else "cancelled"
        seal.append(lead, style=muted)

    return _fit_line(seal, cols)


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
    step_rows = render_step_rows(
        cell,
        cols=cols,
        open_=is_exp or (not is_minimal_collapsed and detail == "calm" and _step_has_body(cell)),
        interactive=show_chevron,
        active=focused,
        focused=focused,
        tick=tick,
        glyphs=glyphs,
        no_color=no_color,
    )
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
            highlighted = highlight_python_ansi16(
                cell.code,
                sandbox_functions=sandbox_functions,
                no_color=no_color,
            )
            parts.append(
                RenderedBlockPart(kind="payload", text=highlighted, copy_artifact=script_artifact)
            )

    # 3. Classic PTC child tool tree (├─ / ╰─) with quiet recovered failures
    cell_completed = cell.state == "completed"
    child_fail_style = muted if cell_completed else fail_s
    show_full_stdout = cell.expanded or detail == "detail" or cell.state == "failed"
    has_compact_stdout_branch = (
        bool(cell.stdout_text.strip()) and not show_full_stdout and not cell.return_preview
    )
    has_stdout_branch = bool(cell.stdout_text) and (show_full_stdout or has_compact_stdout_branch)

    n_batches = len(cell.batches)
    for b_idx, batch in enumerate(cell.batches):
        is_last_branch = (b_idx == n_batches - 1) and not has_stdout_branch
        parts.append(
            RenderedBlockPart(
                kind="chrome",
                text=_render_sandbox_batch_line(
                    batch,
                    cols=cols,
                    glyphs=glyphs,
                    tick=tick,
                    no_color=no_color,
                    is_last=is_last_branch,
                    cell_completed=cell_completed,
                ),
            )
        )

    # Only emit unfolded child error sub-rows when folded multi-call batches hid individual failures
    if any(len(b.calls) > 1 for b in cell.batches):
        failed_calls = [c for c in cell.calls if c.state == "failed"]
        max_fail_rows = len(failed_calls) if (detail == "detail" or cell.expanded) else 2
        shown_fails = failed_calls[:max_fail_rows]
        branch_s = resolve_style("tree.branch", no_color=no_color)
        for f_idx, fc in enumerate(shown_fails):
            f_branch = glyphs.tree_last if f_idx == len(shown_fails) - 1 else glyphs.tree_mid
            f_row = Text()
            f_row.append(f"   {f_branch} ", style=branch_s)
            f_label = f"{fc.server_name}.{fc.tool_name}" if fc.server_name else fc.tool_name
            f_row.append(f"{glyphs.fail} {f_label}", style=child_fail_style)
            if fc.subject and fc.subject != f_label:
                f_row.append(f" {fc.subject}", style=muted)
            if fc.error_text:
                f_row.append(f" · {fc.error_text}", style=child_fail_style)
            parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(f_row, cols)))

    # 4. Stdout branch / payload
    if cell.stdout_text:
        stdout_art = CopyArtifact(
            item_id=f"{cell.item_id}:stdout",
            kind="output",
            label=f"sandbox {cell.cell_number} stdout",
            content=cell.stdout_text,
        )
        if show_full_stdout:
            branch_s = resolve_style("tree.branch", no_color=no_color)
            lbl = Text()
            lbl.append(f" {glyphs.tree_last} ", style=branch_s)
            lbl.append(
                f"stdout · {cell.stdout_line_count} line{'s' if cell.stdout_line_count != 1 else ''}",
                style=muted,
            )
            parts.append(RenderedBlockPart(kind="chrome", text=_fit_line(lbl, cols)))
            stdout_clean = cell.stdout_text.rstrip("\n")
            if cell.auto_expanded_reason == "user":
                payload_t = Text(stdout_clean, no_wrap=False)
            else:
                lines_out = stdout_clean.splitlines()
                clipped_out = "\n".join(lines_out[:40]) if len(lines_out) > 40 else stdout_clean
                if len(clipped_out) > 2400:
                    clipped_out = clipped_out[:2400]
                omitted_chars = max(0, len(stdout_clean) - len(clipped_out))
                payload_t = Text(clipped_out, no_wrap=False)
                if omitted_chars > 0:
                    payload_t.append(
                        f"\n {glyphs.elision} +{omitted_chars} chars (use /copy for full stdout)",
                        style=muted,
                    )
            parts.append(
                RenderedBlockPart(
                    kind="payload",
                    text=payload_t,
                    copy_artifact=stdout_art,
                )
            )
        elif has_compact_stdout_branch:
            first_out = next((ln.strip() for ln in cell.stdout_text.splitlines() if ln.strip()), "")
            branch_s = resolve_style("tree.branch", no_color=no_color)
            row_out = Text()
            row_out.append(f" {glyphs.tree_last} ", style=branch_s)
            row_out.append("stdout  ", style=muted)
            row_out.append(first_out, style=resolve_style("text", no_color=no_color))
            parts.append(
                RenderedBlockPart(
                    kind="chrome",
                    text=_fit_line(row_out, cols),
                    copy_artifact=stdout_art,
                )
            )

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
    seal = _render_sandbox_seal(cell, cols=cols, glyphs=glyphs, no_color=no_color)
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
) -> list[RenderedBlockPart]:
    """Render any ``TranscriptItem`` into chrome and pure-payload parts."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    muted = resolve_style("muted", no_color=is_no_color)
    focus_s = resolve_style("focus", no_color=is_no_color)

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
            "compaction": (g.compacted, "muted"),
            "mcp_notice": (g.done_dot, "role.tool"),
            "web": (web_glyph, "role.peer"),
            "info": (g.done_dot, "muted"),
            "warning": (g.needs_you, "state.attention"),
            "error": (g.fail, "state.fail"),
        }.get(item.kind, (g.done_dot, "muted"))
        glyph_style = resolve_style(slot, no_color=is_no_color)
        msg_style = resolve_style(
            slot if item.kind in ("warning", "error", "web") else "muted",
            no_color=is_no_color,
        )
        body = Text(item.message, style=msg_style)
        if item.count > 1:
            body.append(f" (×{item.count})", style=muted)
        body_w = max(8, cols - 2)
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
                    content=body,
                )
                style = (
                    resolve_style("state.fail", no_color=is_no_color)
                    if item.state == "failed"
                    else resolve_style("text", no_color=is_no_color)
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
        if not md_segments:
            tail_t = Text()
            if is_streaming:
                append_streaming_cursor(tail_t, glyphs=g, no_color=is_no_color)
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
        fence_idx = 0
        last_seg_idx = len(md_segments) - 1
        for seg_idx, seg in enumerate(md_segments):
            is_last = seg_idx == last_seg_idx
            if seg.kind == "prose":
                prose_t = _render_markdown_prose_text(
                    seg.text,
                    cols=cols,
                    no_color=is_no_color,
                    streaming=is_streaming and is_last,
                )
                if is_streaming and is_last:
                    append_streaming_cursor(prose_t, glyphs=g, no_color=is_no_color)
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
                    append_streaming_cursor(code_t, glyphs=g, no_color=is_no_color)
                parts.append(
                    RenderedBlockPart(
                        kind="payload",
                        text=code_t,
                        copy_artifact=art,
                    )
                )
                fence_idx += 1
        if item.footer_chips and not is_streaming:
            chip_t = render_footer_chips_line(
                item.footer_chips, cols=cols, glyphs=g, no_color=is_no_color
            )
            parts.append(RenderedBlockPart(kind="chrome", text=chip_t))
        return parts

    if isinstance(item, ImageBlockItem):
        cap = Text()
        icon = "[img]" if g is ASCII_GLYPHS else "▣"
        cap.append(f"  {icon} ", style=resolve_style("role.peer", no_color=is_no_color))
        title = item.caption or item.label or item.mime_type
        link_uri = _normalize_link_target(item.uri) if item.uri else ""
        if link_uri:
            cap.append(title, style=make_link_style(link_uri, no_color=is_no_color))
        else:
            cap.append(title, style=muted)
        if item.uri and item.uri not in title:
            cap.append(" · ", style=muted)
            if link_uri:
                cap.append(item.uri, style=make_link_style(link_uri, no_color=is_no_color))
            else:
                cap.append(item.uri, style=muted)
        return [RenderedBlockPart(kind="chrome", text=_fit_line(cap, cols))]

    if isinstance(item, TurnReceiptItem):
        has_usage = bool(
            item.input_tokens
            or item.output_tokens
            or item.context_used_pct is not None
            or item.cache_busted
            or item.cancelled
            or item.error_summary
        )
        if not has_usage:
            return []

        in_s = resolve_style("role.user", no_color=is_no_color)
        out_s = resolve_style("role.assistant", no_color=is_no_color)
        warn_s = resolve_style("state.attention", no_color=is_no_color)
        text_s = resolve_style("text", no_color=is_no_color)
        compact = cols < 76

        line = Text()
        line.append("Last: ", style=muted)
        has_tokens = False
        if item.input_tokens:
            has_tokens = True
            line.append(f"{g.user_arrow} {_fmt_tokens(item.input_tokens)}", style=in_s)
            if not compact:
                line.append(" input", style=text_s)
            if item.cache_hit_pct is not None:
                c_pct = (
                    ">99%"
                    if (item.cache_hit_pct < 100 and round(item.cache_hit_pct) == 100)
                    else f"{item.cache_hit_pct:.0f}%"
                )
                c_label = f" ({c_pct})" if compact else f" (cache {c_pct})"
                line.append(c_label, style=warn_s if item.cache_busted else muted)

        if item.output_tokens:
            if has_tokens:
                line.append("  ")
            has_tokens = True
            line.append(f"{g.assistant_arrow} {_fmt_tokens(item.output_tokens)}", style=out_s)
            if not compact:
                line.append(" output", style=text_s)

        details: list[tuple[str, Style]] = []
        if item.tool_calls > 0 and not compact:
            details.append(
                (f"{item.tool_calls} tool {'call' if item.tool_calls == 1 else 'calls'}", muted)
            )
        if item.context_used_pct is not None:
            ctx_sty = (
                resolve_style("state.critical", no_color=is_no_color)
                if item.context_used_pct > 90.0
                else (warn_s if item.context_used_pct > 70.0 else muted)
            )
            details.append((f"ctx {item.context_used_pct:.0f}%", ctx_sty))
        if item.cache_busted:
            details.append(("cache miss", warn_s))
        if item.cancelled:
            details.append(("cancelled", warn_s))
        elif item.error_summary:
            details.append((item.error_summary, resolve_style("state.fail", no_color=is_no_color)))

        for idx_d, (d_txt, d_sty) in enumerate(details):
            if has_tokens or idx_d > 0:
                line.append(" · ", style=muted)
            line.append(d_txt, style=d_sty)

        return [RenderedBlockPart(kind="chrome", text=_fit_line(line, cols))]

    return []


# ----------------------------------------------------------------------
# F4 Inspector View
# ----------------------------------------------------------------------


def render_inspector_lines(
    store: SessionActivityStore,
    *,
    cols: int,
    tab: Literal["inference", "mcp", "tasks", "agents"] = "inference",
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> list[Text]:
    """Render the F4 Inference, MCP, Tasks, and Agents inspector tab, strictly fitting ``cols``."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    strong = resolve_style("strong", no_color=is_no_color)
    muted = resolve_style("muted", no_color=is_no_color)
    warn = resolve_style("state.attention", no_color=is_no_color)
    fail = resolve_style("state.fail", no_color=is_no_color)

    lines: list[Text] = []
    world = store.world

    # Tab bar
    bar = Text()
    for name in ("inference", "mcp", "tasks", "agents"):
        if bar.plain:
            bar.append("  ")
        bar.append(f"[{name}]" if name == tab else name, style=strong if name == tab else muted)
    lines.append(_fit_line(bar, cols))

    if tab == "inference":
        hdr_parts = [world.agent_name or "fast-agent"]
        if world.model:
            hdr_parts.append(_short_model_name(world.model))
        if world.provider:
            hdr_parts.append(world.provider)
        lines.append(_fit_line(Text(" · ".join(hdr_parts), style=muted), cols))

        cache_pct = (
            (world.total_cached_tokens / world.total_input_tokens * 100.0)
            if world.total_input_tokens > 0
            else 0.0
        )
        totals = Text(
            f"session · in {_fmt_tokens(world.total_input_tokens)} "
            f"({cache_pct:.0f}% cached) · out {_fmt_tokens(world.total_output_tokens)} "
            f"· ${world.total_cost_usd:.3f}",
            style=resolve_style("text", no_color=is_no_color),
        )
        lines.append(_fit_line(totals, cols))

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

        hops = [h for t in store.turns for h in t.hops]
        if hops:
            has_think = any(h.reasoning_tokens > 0 for h in hops[-8:])
            if has_think:
                hdr_tbl = "req  in/cache%   out   think  ttft   tok/s  stop"
            else:
                hdr_tbl = "req  in/cache%   out   ttft   tok/s  stop"
            lines.append(_fit_line(Text(hdr_tbl, style=muted), cols))
            for h in hops[-8:]:
                c_str = f"{h.cache_hit_pct:.0f}%" if h.cache_hit_pct is not None else "-"
                ttft_s = _fmt_duration(h.ttft_s) if h.ttft_s is not None else "-"
                tps_s = f"{h.output_tok_per_s:.0f}" if h.output_tok_per_s is not None else "-"
                think_col = f"{_fmt_tokens(h.reasoning_tokens):<6} " if has_think else ""
                row = Text(
                    f" {h.hop_index:<3} {_fmt_tokens(h.input_tokens)}/{c_str:<4} "
                    f"{_fmt_tokens(h.output_tokens):<5} {think_col}{ttft_s:<6} {tps_s:<6} {h.stop_reason or '-'}",
                    style=warn if h.cache_busted else resolve_style("text", no_color=is_no_color),
                )
                if h.cache_busted:
                    row.append(" ⚠ miss", style=warn)
                lines.append(_fit_line(row, cols))
        else:
            lines.append(_fit_line(Text("no inference requests recorded yet", style=muted), cols))

    elif tab == "mcp":
        if world.mcp_servers:
            for srv in world.mcp_servers.values():
                if srv.state == "connected":
                    glyph, s_style = g.done_dot, muted
                elif srv.state in ("disconnected", "auth_expired"):
                    glyph, s_style = g.fail, fail
                else:
                    glyph, s_style = g.running, warn
                lat = f" · {srv.avg_latency_ms:.0f}ms" if srv.avg_latency_ms is not None else ""
                row = Text()
                row.append(f"{glyph} ", style=s_style)
                row.append(
                    srv.server_name,
                    style=strong if srv.state == "connected" else s_style,
                )
                row.append(
                    f" · {srv.state} · {srv.transport} · {srv.tool_count} tools · {srv.call_count} calls{lat}",
                    style=muted,
                )
                lines.append(_fit_line(row, cols))
        else:
            lines.append(_fit_line(Text("no MCP servers attached", style=muted), cols))

        ptc_status = "enabled" if world.ptc_enabled else "disabled"
        keys_str = ", ".join(world.sandbox_stored_keys[:8]) if world.sandbox_stored_keys else "none"
        lines.append(
            _fit_line(Text(f"ptc: {ptc_status} · stored(): {keys_str}", style=muted), cols)
        )
        lines.append(
            _fit_line(Text("/mcp for channels, timelines & capabilities", style=muted), cols)
        )

    elif tab == "tasks":
        if world.background_tasks:
            for task in world.background_tasks.values():
                t_style = (
                    resolve_style("state.running", no_color=is_no_color)
                    if task.state == "running"
                    else (fail if task.state == "failed" else muted)
                )
                row = Text(
                    f"{g.background} [{task.kind}] {task.label} · {task.state} · {_fmt_duration(task.elapsed_s)}",
                    style=t_style,
                )
                if task.progress_text:
                    row.append(f" · {task.progress_text}", style=muted)
                lines.append(_fit_line(row, cols))
        else:
            lines.append(_fit_line(Text("no active background tasks", style=muted), cols))

        if store.queued_inputs:
            lines.append(
                _fit_line(
                    Text(f"{g.queued} {len(store.queued_inputs)} queued input(s)", style=muted),
                    cols,
                )
            )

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


# ----------------------------------------------------------------------
# Minimal Mode Coalesced Machinery Rollup (Option 2)
# ----------------------------------------------------------------------

_CODE_READ_RE = re.compile(
    r"""(?:slice_file|read_text_file|read_file)\(\s*(?:path\s*=\s*)?["']([^"']+)["']"""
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
    ok_s: Style
    run_s: Style
    fail_s: Style
    no_color: bool = False
    cmd_max: int = 28
    rows: list[Text] = field(default_factory=list)
    exp_files: list[str] = field(default_factory=list)
    exp_searches: int = 0
    exp_steps: int = 0
    exp_recovered: int = 0
    exp_dur_s: float = 0.0
    exp_return: str | None = None
    exp_running: str | None = None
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


def _format_rollup_external_label(
    tool_name: str, server_name: str | None, verb: str, subject: str
) -> str:
    if verb == "delegate":
        return f"delegated {subject}"
    if server_name:
        return f"{server_name}.{tool_name}"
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
        suffix_n = f" ×{st.exp_searches}" if st.exp_searches > 1 else ""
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

    if st.exp_recovered:
        row.append(f"{st.sep}{st.exp_recovered} recovered", style=st.muted)
    if st.exp_dur_s >= 1.0:
        row.append(f"{st.sep}{_fmt_rollup_duration(st.exp_dur_s)}", style=st.muted)
    st.rows.append(_fit_line(row, st.cols))

    st.exp_files = []
    st.exp_searches = 0
    st.exp_steps = 0
    st.exp_recovered = 0
    st.exp_dur_s = 0.0
    st.exp_return = None
    st.exp_running = None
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


def _flush_rollup_hc(st: _MinimalRollupState) -> None:
    if st.hc_bucket is None:
        return
    concrete_targets = [t for t in st.hc_targets if t != "children"]
    tgt_label = _format_file_list(concrete_targets, max_shown=3) if concrete_targets else "workers"
    row = Text(" ")
    if st.hc_running:
        row.append(f"{st.active_glyph} ", style=st.run_s)
    else:
        row.append(f"{st.hc_glyph} ", style=st.peer_s)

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
) -> None:
    _flush_rollup_explore(st)
    _flush_rollup_edits(st)
    _flush_rollup_hc(st)
    row = Text(" ")
    if running:
        row.append(f"{st.active_glyph} ", style=st.run_s)
        row.append(label, style=st.text_s)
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


def _process_rollup_non_shell_call(
    st: _MinimalRollupState,
    call: SandboxChildCall,
    t_low: str,
) -> bool:
    """Handle a non-shell sandbox child call; returns True if it emitted/recorded a side effect."""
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
        return False
    if call.verb in ("search", "fetch") or t_low in _SEARCH_TOOL_NAMES:
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        st.exp_searches += 1
        if call.state == "failed":
            st.exp_recovered += 1
        if call.state == "running":
            st.exp_running = "searching…"
        return False
    lbl = _format_rollup_external_label(call.tool_name, call.server_name, call.verb, call.subject)
    _emit_rollup_external_call(
        st,
        lbl,
        running=(call.state == "running"),
        dur_s=call.duration_s,
        recovered=(call.state == "failed"),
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

    code_reads, code_writes, code_searches = _extract_code_host_ops(item.code)
    cell_running = item.state in ("streaming_code", "executing", "waiting_human")
    had_side_effect = False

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
        if item.verb == "start":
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
    elif item.verb in ("search", "fetch") or t_low in _SEARCH_TOOL_NAMES:
        _flush_rollup_edits(st)
        _flush_rollup_hc(st)
        st.exp_searches += max(1, len(item.grouped_subjects))
        st.exp_dur_s += item.duration_s or 0.0
        if is_run:
            st.exp_running = "searching…"
    else:
        lbl = _format_rollup_external_label(
            item.tool_name, item.server_name, item.verb, item.subject
        )
        _emit_rollup_external_call(st, lbl, running=is_run, dur_s=item.duration_s)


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
    """Prefix row 0 with ``›``/space + ``▸``/``▾``/space; align continuation rows under the glyph."""
    chev_style = resolve_style("role.peer_strong" if active else "role.peer", no_color=no_color)
    focus_style = resolve_style("focus", no_color=no_color)
    pad_left = " " * indent
    cont_pad = " " * (indent + 3)
    decorated: list[Text] = []
    for idx, r in enumerate(rows):
        body = r[2:] if r.plain.startswith("  ") else (r[1:] if r.plain.startswith(" ") else r)
        line = Text()
        if idx == 0:
            if indent:
                line.append(pad_left)
            if focused:
                line.append(g.menu_cursor, style=focus_style)
            else:
                line.append(" ")
            if has_body:
                line.append(f"{g.expand_open if open_ else g.expand_closed} ", style=chev_style)
            else:
                line.append("  ")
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
    open_: bool = False,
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
    indent = max(0, 2 * depth)
    inner_cols = max(16, cols - indent - 3) if interactive else cols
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
        )
        if not rows:
            fallback = Text(" ")
            fallback.append(
                f"{g.done} ", style=resolve_style("state.ok_tick", no_color=is_no_color)
            )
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
    inner_cols = max(16, cols - 2) if interactive else cols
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
        ok_s=resolve_style("state.ok_tick", no_color=is_no_color),
        run_s=resolve_style("state.running", no_color=is_no_color),
        fail_s=resolve_style("state.fail", no_color=is_no_color),
        no_color=is_no_color,
        cmd_max=cmd_max,
    )

    thought_streaming_summary: str | None = None
    for item in items:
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
        st.rows.append(_fit_line(t_row, st.cols))

    if not interactive or not st.rows:
        return st.rows

    return _decorate_step_rows(
        st.rows,
        cols=cols,
        indent=0,
        open_=False,
        has_body=True,
        active=active,
        focused=focused,
        g=g,
        no_color=is_no_color,
    )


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

    chev_style = resolve_style("role.peer_strong" if active else "role.peer", no_color=is_no_color)
    focus_style = resolve_style("focus", no_color=is_no_color)
    rule_style = resolve_style("structure", no_color=is_no_color)
    action_style = resolve_style("link" if active else "muted", no_color=is_no_color)

    out = Text()
    if focused:
        out.append(g.menu_cursor, style=focus_style)
    else:
        out.append(" ")
    out.append(f"{g.expand_open} ", style=chev_style)
    out.append(summary, style=chev_style)
    out.append(f" {g.turn_rule} ", style=rule_style)
    out.append("collapse", style=action_style)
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

    chev_style = resolve_style("role.peer_strong" if active else "role.peer", no_color=is_no_color)
    peer_style = resolve_style("role.peer", no_color=is_no_color)
    focus_style = resolve_style("focus", no_color=is_no_color)
    muted_style = resolve_style("muted", no_color=is_no_color)
    rule_style = resolve_style("structure", no_color=is_no_color)
    action_style = resolve_style("link" if active else "muted", no_color=is_no_color)

    raw_lines = item.body.strip().splitlines()
    n_lines = len(raw_lines)
    sender_label = f"hc{sep}{item.sender}"

    out = Text()
    if focused:
        out.append(g.menu_cursor, style=focus_style)
    else:
        out.append(" ")

    if expanded:
        out.append(f"{g.expand_open} ", style=chev_style)
        out.append(f"{hc_glyph} ", style=peer_style)
        out.append(sender_label, style=chev_style)
        if n_lines > 0:
            line_word = "line" if n_lines == 1 else "lines"
            out.append(f"{sep}{n_lines} {line_word}", style=muted_style)
        out.append(f" {g.turn_rule} ", style=rule_style)
        out.append("collapse", style=action_style)
        return _fit_line(out, cols)

    out.append(f"{g.expand_closed} ", style=chev_style)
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
    muted = resolve_style("muted", no_color=is_no_color)

    if delta is None:
        fallback = Text(f" {g.compacted} {item.message}", style=muted)
        return [_fit_line(fallback, cols)]

    before_pct: float | None = (
        (delta.tokens_before / delta.window * 100.0) if delta.window and delta.window > 0 else None
    )
    after_pct: float | None = (
        (delta.tokens_after / delta.window * 100.0)
        if delta.window and delta.window > 0 and delta.tokens_after is not None
        else None
    )

    line1 = Text(" ")
    line1.append(f"{g.compacted} ", style=muted)
    line1.append("compacted", style=muted)
    if delta.native:
        line1.append(f"{sep}provider checkpoint", style=muted)
        if before_pct is not None:
            line1.append(f"{sep}ctx ", style=muted)
            line1.append(
                f"{int(round(before_pct))}%",
                style=_ctx_threshold_style(before_pct, no_color=is_no_color),
            )
            line1.append(f" {arrow} {dash}", style=muted)
        if delta.checkpoint_bytes is not None:
            kb = max(1, int(round(delta.checkpoint_bytes / 1024.0)))
            line1.append(f"{sep}{kb} KB encrypted", style=muted)
    else:
        if before_pct is not None and after_pct is not None:
            line1.append(f"{sep}ctx ", style=muted)
            line1.append(
                f"{int(round(before_pct))}%",
                style=_ctx_threshold_style(before_pct, no_color=is_no_color),
            )
            line1.append(f" {arrow} ", style=muted)
            line1.append(
                f"{int(round(after_pct))}%",
                style=_ctx_threshold_style(after_pct, no_color=is_no_color),
            )
        if delta.tokens_after is not None and delta.tokens_before > delta.tokens_after:
            saved = delta.tokens_before - delta.tokens_after
            line1.append(f"{sep}saved {_fmt_tokens(saved)} tok", style=muted)

    if delta.messages_before or delta.messages_after:
        line1.append(
            f"{sep}{delta.messages_before} {arrow} {delta.messages_after} msgs", style=muted
        )
    if delta.strategy and cols >= 90:
        line1.append(f"{sep}via {delta.strategy}", style=muted)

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
        line2.append(f"  {arrow}  ", style=muted)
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
            line2.append(f" {dash}", style=muted)
        if delta.archive_file:
            line2.append(f"{sep}archived {delta.archive_file}", style=muted)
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
    ok_s = resolve_style("state.ok_tick", no_color=is_no_color)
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
    ok_s = resolve_style("state.ok_tick", no_color=no_color)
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
    ok_s = resolve_style("state.ok_tick", no_color=is_no_color)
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
