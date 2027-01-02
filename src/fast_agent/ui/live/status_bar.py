"""Status bar, chrome, shortcuts card, and header-bar renderers."""

from __future__ import annotations

import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rich.cells import cell_len
from rich.text import Text

from fast_agent.llm.reasoning_effort import EFFORT_LEVELS
from fast_agent.types.view_mode import DEFAULT_VIEW_MODE, VIEW_MODE_NAMES
from fast_agent.ui.context_usage_display import resolve_context_severity
from fast_agent.ui.live.animation import (
    TV_FRAME_SECONDS,
    current_spinner_tick,
    render_diffuse_cloud_frame,
    render_tv_static,
    render_tv_switch_off,
)
from fast_agent.ui.live.model import (
    AssistantProseItem,
    ReasoningItem,
    SandboxCellItem,
    SubagentGroupItem,
    ToolRowItem,
)
from fast_agent.ui.live.styles import (
    ASCII_GLYPHS,
    DisclosureLevel,
    GlyphSet,
    agent_identity_color,
    no_color_enabled,
    render_conduit_context_gauge,
    render_context_gauge,
    resolve_glyph_set,
    resolve_style,
    resolve_world_context_pct,
    sanitize_display_text,
    truncate_text_cells,
    width_tier,
)
from fast_agent.ui.terminal_streams import supports_interactive_scrollback

if TYPE_CHECKING:
    from rich.style import Style

    from fast_agent.mcp.stdio_startup import StdioStartupProgress
    from fast_agent.ui.live.model import (
        ElicitationSheetRequest,
        TurnRecord,
        WorldStateSnapshot,
    )
    from fast_agent.ui.live_mode import LiveUIMode

_MODEL_DATE_SUFFIX_RE = re.compile(r"-\d{8}$")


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


def format_tool_progress(
    current: float | None,
    total: float | None,
    message: str | None,
    *,
    sep: str = " · ",
    max_message_len: int = 60,
) -> str | None:
    """Format transient MCP tool progress for a running tool line.

    Numeric rule:
    - When ``total`` is positive and ``current`` is finite:
      - ``total == 1.0`` with ``0 <= current <= 1`` -> percentage (``round(current * 100)%``)
      - ``total == 100.0`` with ``0 <= current <= 100`` -> percentage (``round(current)%``)
      - Both integral -> ``<current>/<total>`` (e.g. ``4/9``)
      - Otherwise (fractional values) -> percentage (``round(current / total * 100)%``)
    - When ``total`` is missing or non-positive:
      - Show only the message if present; otherwise show the bare ``current`` value.
    """
    cur = current if current is not None and math.isfinite(current) else None
    tot = total if total is not None and math.isfinite(total) and total > 0 else None

    clean_msg = " ".join(message.split()) if message else ""
    if clean_msg and len(clean_msg) > max_message_len:
        clean_msg = clean_msg[: max(1, max_message_len - 1)].rstrip() + "…"

    num_part = ""
    if cur is not None and tot is not None:
        if tot == 1.0 and 0.0 <= cur <= 1.0:
            num_part = f"{int(round(cur * 100))}%"
        elif tot == 100.0 and 0.0 <= cur <= 100.0:
            num_part = f"{int(round(cur))}%"
        elif float(cur).is_integer() and float(tot).is_integer():
            num_part = f"{int(cur)}/{int(tot)}"
        else:
            num_part = f"{int(round((cur / tot) * 100))}%"
    elif cur is not None and not clean_msg:
        num_part = f"{int(cur)}" if float(cur).is_integer() else f"{cur:g}"

    if num_part and clean_msg:
        return f"{num_part}{sep}{clean_msg}"
    if num_part:
        return num_part
    if clean_msg:
        return clean_msg
    return None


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


_DEFAULT_AGENT_NAMES: frozenset[str] = frozenset({"", "agent", "default", "fast-agent"})
_DEFAULT_REASONING_LEVELS = tuple(level for level in EFFORT_LEVELS if level not in ("auto", "none"))
# Index by enabled rank. The first cell leaves a half-cell gap against the model name.
_REASONING_GAUGE_MAP = ("⠀", "⠰", "⠰⠆", "⠰⠶", "⠰⠶⠆", "⠰⠶⠶", "⠰⠶⠶⠆")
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
    """Build an ANSI-16 short code-rule line (inverse pill when expandable, muted label when static)."""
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

    rank = {"auth_expired": 0, "failed": 1, "disconnected": 1, "degraded": 2, "reconnecting": 3}
    unhealthy_mcp = [srv for srv in world.mcp_servers.values() if srv.state in rank]
    if unhealthy_mcp:
        unhealthy_mcp.sort(key=lambda s: (rank[s.state], s.server_name))
        primary = unhealthy_mcp[0]
        extra = f" +{len(unhealthy_mcp) - 1}" if len(unhealthy_mcp) > 1 else ""
        if primary.state == "auth_expired":
            return (f"{glyphs.fail} {primary.server_name} auth {arrow} /mcp{extra}", fail_s)
        if primary.unavailable:
            return (f"{glyphs.fail} {primary.server_name} {arrow} /mcp{extra}", fail_s)
        return (f"{glyphs.running} {primary.server_name}{extra}", warn_s)

    blocked_tasks = [t for t in world.background_tasks.values() if t.state == "blocked"]
    if blocked_tasks:
        t0 = blocked_tasks[0]
        extra = f" +{len(blocked_tasks) - 1}" if len(blocked_tasks) > 1 else ""
        label = t0.task_id if t0.kind == "mcp_task" else t0.label
        return (f"{glyphs.needs_you} {label} needs input{extra} {arrow} F4", warn_s)

    failed_tasks = [t for t in world.background_tasks.values() if t.state == "failed"]
    if failed_tasks:
        t0 = failed_tasks[0]
        extra = f" +{len(failed_tasks) - 1}" if len(failed_tasks) > 1 else ""
        label = t0.task_id if t0.kind == "mcp_task" else t0.label
        return (f"{glyphs.fail} {label} failed{extra} {arrow} F4", fail_s)

    if world.wake_paused:
        return (f"MCP wake paused {arrow} F4", warn_s)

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
        return None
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


@dataclass(frozen=True, slots=True)
class _StatusBarContext:
    """Precomputed styles, labels, and signal chips for one status-bar render."""

    cols: int
    glyphs: GlyphSet
    ascii_mode: bool
    is_no_color: bool
    muted: Style
    strong: Style
    edge_s: Style
    pulse_s: Style
    peer_s: Style
    warn_s: Style
    ok_dim_s: Style
    warn_dim_s: Style
    fail_dim_s: Style
    sep: str
    narrow: bool
    inner_w: int
    model_label: str
    reasoning_gauge: str
    ctx_alert: tuple[str, Style] | None
    warm_token: tuple[str, Style] | None
    gauge_tokens: list[tuple[str, Style]]
    cap_mode: str
    agent_prefix: str
    alert: tuple[str, Style] | None
    toast_token: tuple[str, Style] | None
    tdv_alert_str: str


def _reasoning_gauge(world: WorldStateSnapshot, *, ascii_mode: bool = False) -> str:
    """Show Persistent mode or count the effort levels the current model offers."""
    effort = (world.reasoning_effort or "").casefold()
    if effort == "persistent":
        return " persistent"
    if ascii_mode:
        return ""
    if effort in ("off", "none"):
        return _REASONING_GAUGE_MAP[0]
    if effort == "on":
        return _REASONING_GAUGE_MAP[1]
    levels = _DEFAULT_REASONING_LEVELS
    if world.reasoning_levels:
        levels = tuple(level for level in levels if level in world.reasoning_levels)
    if effort == "adaptive":
        return _REASONING_GAUGE_MAP[len(levels)]
    if effort not in levels:
        return ""
    return _REASONING_GAUGE_MAP[levels.index(effort) + 1]


def _collect_gauge_tokens(
    world: WorldStateSnapshot,
    *,
    ascii_mode: bool,
    no_color: bool,
    peer_s: Style,
) -> list[tuple[str, Style]]:
    """Collect model gauges; mode glyphs appear only when set to a non-default / enabled state."""
    gauge_tokens: list[tuple[str, Style]] = []
    if not ascii_mode:
        verbosity = (world.text_verbosity or "").casefold()
        v_glyph = (
            _VERBOSITY_GAUGE_MAP.get(verbosity, "")
            if verbosity not in ("", "medium", "default")
            else ""
        )
        if v_glyph:
            gauge_tokens.append((v_glyph, peer_s))
    st_val = (world.service_tier or "").casefold()
    if st_val in ("ultrafast", "fast", "flex"):
        st_glyph = ">>" if ascii_mode else "»"
        if st_val == "ultrafast":
            st_style = resolve_style("needs_you", no_color=no_color)
        elif st_val == "fast":
            st_style = resolve_style("state.fail", no_color=no_color)
        else:
            st_style = peer_s
        gauge_tokens.append((st_glyph, st_style))
    on_s = resolve_style("role.assistant", no_color=no_color)
    if world.web_search_supported and world.web_search_enabled:
        gauge_tokens.append(("+" if ascii_mode else "⊕", on_s))
    if world.web_fetch_supported and world.web_fetch_enabled:
        gauge_tokens.append(("v" if ascii_mode else "⇣", on_s))
    return gauge_tokens


def _collect_tdv_alert_str(world: WorldStateSnapshot) -> str:
    """Build plain-language modality warning ('no vision' / 'no pdf' / 'no text'); empty when healthy."""
    tdv_alert_letters: set[str] = set()
    for raw_flag in world.tdv_alerts:
        norm = raw_flag.strip().lstrip("!").upper()
        if norm in ("T", "TEXT"):
            tdv_alert_letters.add("T")
        elif norm in ("V", "VISION", "IMAGE"):
            tdv_alert_letters.add("V")
        elif norm in ("D", "DOC", "DOCUMENT", "PDF"):
            tdv_alert_letters.add("D")
    # world.tdv_supported follows model_info.tdv_flags order: (Text, Document, Vision)
    sup_t, sup_d, sup_v = world.tdv_supported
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
    labels = {"T": "no text", "V": "no vision", "D": "no pdf"}
    return " · ".join(labels[ch] for ch in ("T", "V", "D") if ch in tdv_alert_letters)


def _build_status_bar_context(
    world: WorldStateSnapshot,
    *,
    cols: int,
    toast: str | None,
    glyphs: GlyphSet | None,
    no_color: bool | None,
) -> _StatusBarContext:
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

    # Context lives in the idle conduit gauge and the `?` card; the bar only spells out a percent
    # when nothing will compact automatically and the window is nearly exhausted.
    pct_val = world.context_used_pct
    ctx_alert: tuple[str, Style] | None = None
    if pct_val is not None and not world.compaction_auto:
        severity = resolve_context_severity(
            context_used_pct=pct_val,
            context_tokens=world.context_tokens_used,
            context_window=world.context_window_max,
            compaction_trigger_tokens=world.compaction_trigger_tokens,
            compaction_auto=world.compaction_auto,
        )
        if severity == "critical":
            pct_clamped = max(0, min(999, int(round(pct_val))))
            ctx_alert = (f"ctx {pct_clamped}%", fail_dim_s)

    warm_token = _format_bar_cache_warm(world, ascii_mode=ascii_mode, no_color=is_no_color)
    gauge_tokens = _collect_gauge_tokens(
        world, ascii_mode=ascii_mode, no_color=is_no_color, peer_s=peer_s
    )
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

    return _StatusBarContext(
        cols=cols,
        glyphs=g,
        ascii_mode=ascii_mode,
        is_no_color=is_no_color,
        muted=muted,
        strong=strong,
        edge_s=edge_s,
        pulse_s=pulse_s,
        peer_s=peer_s,
        warn_s=warn_s,
        ok_dim_s=ok_dim_s,
        warn_dim_s=warn_dim_s,
        fail_dim_s=fail_dim_s,
        sep=sep,
        narrow=narrow,
        inner_w=inner_w,
        model_label=model_label,
        reasoning_gauge=_reasoning_gauge(world, ascii_mode=ascii_mode),
        ctx_alert=ctx_alert,
        warm_token=warm_token,
        gauge_tokens=gauge_tokens,
        cap_mode=cap_mode,
        agent_prefix=agent_prefix,
        alert=alert,
        toast_token=toast_token,
        tdv_alert_str=_collect_tdv_alert_str(world),
    )


def _build_conduit(
    ctx: _StatusBarContext,
    inner_text: str | Text,
    inner_style: Style | None = None,
) -> Text:
    slot = Text()
    slot.append(ctx.glyphs.conduit_border_left, style=ctx.edge_s)
    if isinstance(inner_text, Text):
        slot.append_text(inner_text)
    else:
        slot.append(inner_text, style=inner_style or "")
    slot.append(ctx.glyphs.conduit_border_right, style=ctx.edge_s)
    return slot


def _build_steady_model(
    ctx: _StatusBarContext,
    *,
    inc_cap: bool,
    inc_agent: bool,
    inc_gauges: bool,
    inc_tdv: bool = True,
) -> Text:
    left = Text()
    if inc_cap and ctx.cap_mode:
        left.append(ctx.cap_mode, style=ctx.peer_s)
        left.append(" ")
    if inc_agent and ctx.agent_prefix:
        left.append(ctx.agent_prefix, style=ctx.muted)
        left.append(ctx.sep, style=ctx.muted)
    left.append(ctx.model_label, style=ctx.peer_s)
    if inc_gauges:
        left.append(ctx.reasoning_gauge, style=ctx.peer_s)
        for tok, sty in ctx.gauge_tokens:
            left.append(" ")
            left.append(tok, style=sty)
    if inc_tdv and ctx.tdv_alert_str:
        left.append(" ")
        left.append(ctx.tdv_alert_str, style=ctx.fail_dim_s)
    return left


def _join_right_segments(
    segments: list[Text | tuple[str, Style]],
    *,
    sep: str,
    muted: Style,
) -> Text:
    right = Text()
    for idx, seg in enumerate(segments):
        if idx > 0:
            right.append(sep, style=muted)
        if isinstance(seg, Text):
            right.append_text(seg)
        else:
            right.append(seg[0], style=seg[1])
    return right


def _build_state_conduit(
    ctx: _StatusBarContext,
    world: WorldStateSnapshot,
    turn: TurnRecord | None,
    *,
    tick: int | None,
) -> Text:
    """Build the protected conduit: activity pulse while working, context gauge whenever idle."""
    if world.phase != "idle":
        pulse = _render_active_pulse(world, turn, cols=ctx.cols, tick=tick, glyphs=ctx.glyphs)
        return _build_conduit(
            ctx, pulse, ctx.peer_s if world.phase == "compacting" else ctx.pulse_s
        )
    return _build_conduit(
        ctx,
        render_conduit_context_gauge(
            world, cells=ctx.inner_w, ascii_mode=ctx.ascii_mode, no_color=ctx.is_no_color
        ),
    )


def _render_elicitation_status_bar(
    ctx: _StatusBarContext,
    world: WorldStateSnapshot,
    turn: TurnRecord | None,
    active_elicitation: ElicitationSheetRequest,
    *,
    tick: int | None,
) -> Text:
    conduit = _build_state_conduit(ctx, world, turn, tick=tick)
    needs_s = resolve_style("needs_you", no_color=ctx.is_no_color)

    compact_elicit = conduit.copy()
    compact_elicit.append(" ")
    compact_elicit.append(
        f"{ctx.glyphs.needs_you} {active_elicitation.server_name} needs input", style=needs_s
    )

    def _build_elicit_left(*, inc_cap: bool, inc_agent: bool, inc_gauges: bool) -> Text:
        left = compact_elicit.copy()
        left.append(ctx.sep, style=ctx.muted)
        left.append_text(
            _build_steady_model(ctx, inc_cap=inc_cap, inc_agent=inc_agent, inc_gauges=inc_gauges)
        )
        return left

    elicit_left_opts = [
        _build_elicit_left(inc_cap=True, inc_agent=True, inc_gauges=True),
        _build_elicit_left(inc_cap=True, inc_agent=False, inc_gauges=True),
        _build_elicit_left(inc_cap=False, inc_agent=False, inc_gauges=True),
        _build_elicit_left(inc_cap=False, inc_agent=False, inc_gauges=False),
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
        segs: list[Text | tuple[str, Style]] = []
        if inc_a and ctx.alert is not None:
            segs.append(ctx.alert)
        if inc_t and ctx.toast_token is not None:
            segs.append(ctx.toast_token)
        if inc_c and ctx.ctx_alert is not None:
            segs.append(ctx.ctx_alert)
        elicit_right_opts.append(_join_right_segments(segs, sep=ctx.sep, muted=ctx.muted))

    for left_cand in elicit_left_opts:
        for right_cand in elicit_right_opts:
            need = cell_len(left_cand.plain) + (
                cell_len(right_cand.plain) + 2 if right_cand.plain else 0
            )
            if need <= ctx.cols:
                return _join_left_right(left_cand, right_cand, cols=ctx.cols)
    return _fit_line(compact_elicit, ctx.cols)


_LIVE_ROW_ITEM_TYPES = (
    SandboxCellItem,
    ToolRowItem,
    SubagentGroupItem,
    ReasoningItem,
    AssistantProseItem,
)


def _has_visible_live_row(turn: TurnRecord | None, *, scrolled_up: bool) -> bool:
    """True when the transcript tail already shows the running step right above the bar."""
    if scrolled_up or turn is None:
        return False
    return any(isinstance(item, _LIVE_ROW_ITEM_TYPES) for item in turn.items)


def _compact_step_detail(raw_detail: str, phase_word: str) -> str:
    """Dedupe the phase detail and strip a redundant leading/trailing phase word."""
    detail = _clean_phase_detail(raw_detail) if raw_detail else ""
    word = phase_word.casefold()
    changed = True
    while changed and detail:
        changed = False
        folded = detail.casefold()
        if folded == word:
            return ""
        if folded.startswith(f"{word} "):
            detail = detail[len(word) :].lstrip(" ·")
            changed = True
        elif folded.endswith(f" {word}"):
            detail = detail[: -len(word)].rstrip(" ·")
            changed = True
    return detail


def _render_active_status_bar(
    ctx: _StatusBarContext,
    world: WorldStateSnapshot,
    turn: TurnRecord | None,
    *,
    tick: int | None,
    esc_hint: str,
    scrolled_up: bool = False,
) -> Text:
    conduit = _build_state_conduit(ctx, world, turn, tick=tick)
    phase_map = {
        "responding": "writing",
        "scripting": "writing",
    }
    phase_word = phase_map.get(world.phase, world.phase)
    now = time.monotonic()
    started = turn.started_at if turn is not None else world.phase_started_at
    turn_elapsed = max(0.0, now - started)
    elapsed_str = _fmt_live_seconds(turn_elapsed)

    # The transcript's own live row already narrates the step; only repeat it on the bar when
    # that row does not exist yet or has scrolled out of view.
    clean_detail = ""
    step_str = ""
    if not _has_visible_live_row(turn, scrolled_up=scrolled_up):
        clean_detail = _compact_step_detail(world.phase_detail, phase_word)
        step_elapsed = max(0.0, now - world.phase_started_at)
        if step_elapsed >= 1.0 and abs(turn_elapsed - step_elapsed) >= 1.0:
            step_str = _format_wait_elapsed(step_elapsed)

    def _build_active_left(
        *,
        inc_model: bool,
        inc_cap: bool,
        inc_agent: bool,
        inc_gauges: bool,
        detail_text: str = "",
    ) -> Text:
        left = conduit.copy()
        left.append(" ")
        if inc_model:
            left.append_text(
                _build_steady_model(
                    ctx, inc_cap=inc_cap, inc_agent=inc_agent, inc_gauges=inc_gauges
                )
            )
            left.append(ctx.sep, style=ctx.muted)
        left.append(phase_word, style=ctx.strong)
        if detail_text:
            left.append(f" {detail_text}", style=ctx.muted)
        if step_str:
            left.append(f" {step_str}", style=ctx.muted)
        left.append(f"{ctx.sep}{elapsed_str}", style=ctx.muted)
        return left

    def _build_active_right(
        *, inc_alert: bool, inc_toast: bool, inc_esc: bool, inc_ctx: bool
    ) -> Text:
        segs: list[Text | tuple[str, Style]] = []
        if inc_alert and ctx.alert is not None:
            segs.append(ctx.alert)
        if inc_toast and ctx.toast_token is not None:
            segs.append(ctx.toast_token)
        if (
            inc_esc
            and esc_hint
            and not (inc_alert and ctx.alert)
            and not (inc_toast and ctx.toast_token)
        ):
            segs.append((esc_hint, ctx.muted))
        if inc_ctx and ctx.ctx_alert is not None:
            segs.append(ctx.ctx_alert)
        return _join_right_segments(segs, sep=ctx.sep, muted=ctx.muted)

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
        (True, True, True, True),
        (True, True, False, True),
        (True, False, False, True),
        (True, False, False, False),
        (False, False, False, False),
    )
    for inc_m, inc_c, inc_a, inc_g in active_left_specs:
        base_left = _build_active_left(
            inc_model=inc_m, inc_cap=inc_c, inc_agent=inc_a, inc_gauges=inc_g
        )
        for right_cand in active_right_opts:
            need = cell_len(base_left.plain) + (
                cell_len(right_cand.plain) + 2 if right_cand.plain else 0
            )
            if need <= ctx.cols:
                if clean_detail:
                    detail_budget = ctx.cols - need - 1
                    if detail_budget >= 6:
                        trimmed_detail = truncate_text_cells(
                            Text(clean_detail), detail_budget
                        ).plain
                        base_left = _build_active_left(
                            inc_model=inc_m,
                            inc_cap=inc_c,
                            inc_agent=inc_a,
                            inc_gauges=inc_g,
                            detail_text=trimmed_detail,
                        )
                return _join_left_right(base_left, right_cand, cols=ctx.cols)

    if ctx.toast_token is not None:
        return _fit_line(Text(ctx.toast_token[0], style=ctx.toast_token[1]), ctx.cols)
    return _fit_line(
        _build_active_left(inc_model=False, inc_cap=False, inc_agent=False, inc_gauges=False),
        ctx.cols,
    )


def _build_idle_wake_tokens(
    ctx: _StatusBarContext,
    world: WorldStateSnapshot,
) -> tuple[tuple[str, Style] | None, tuple[str, Style] | None, tuple[str, Style] | None]:
    """Return right-zone ``(wake_full, wake_compact, background_chip)`` tokens for the idle bar.

    These badges never enter the conduit: it is reserved for the context gauge while idle.
    """
    g = ctx.glyphs
    processes = world.running_processes
    bg_chip = (f"{g.background} {processes}", ctx.peer_s) if processes else None
    if not world.external_wake_active:
        return None, None, bg_chip

    wait_count = world.external_wake_count
    summary = (world.external_wake_summary or "").strip().removeprefix(g.queued).strip()
    elapsed_wait = (
        _format_wait_elapsed(max(0.0, time.monotonic() - world.external_wake_since))
        if world.external_wake_since is not None
        else ""
    )
    compact_label = f"{g.queued} {wait_count}" if wait_count > 0 else g.queued
    parts = [summary or (str(wait_count) if wait_count > 0 else ""), elapsed_wait]
    body = ctx.sep.join(part for part in parts if part)
    wake_label = f"{g.queued} {body}" if body else compact_label
    wake_compact = (compact_label, ctx.peer_s) if compact_label != wake_label else None
    return (wake_label, ctx.peer_s), wake_compact, bg_chip


def _render_idle_status_bar(
    ctx: _StatusBarContext,
    world: WorldStateSnapshot,
    *,
    show_startup_hints: bool,
    startup_exit_tick: int | None,
    view_mode: LiveUIMode,
) -> Text:
    if startup_exit_tick is None:
        idle_conduit = _build_state_conduit(ctx, world, None, tick=None)
    else:
        frame = render_tv_switch_off(ctx.inner_w, startup_exit_tick, ascii_mode=ctx.ascii_mode)
        idle_conduit = _build_conduit(
            ctx, frame, resolve_style("state.loading", no_color=ctx.is_no_color)
        )
    wake_token, wake_compact, bg_chip = _build_idle_wake_tokens(ctx, world)

    ctrl_o = (
        f"{ctx.sep}ctrl+o" if view_mode == "scrollback" or supports_interactive_scrollback() else ""
    )
    layout = "scrollback" if view_mode == "fullscreen" else "fullscreen"
    ctrl_o_label = f"{ctrl_o} {layout}" if ctrl_o else ""
    persistent_hint = ""
    if "persistent" in world.reasoning_levels:
        action = "leave persistent" if world.reasoning_effort == "persistent" else "persistent"
        persistent_hint = f"{ctx.sep}F11 {action}"
    startup_tiers = (
        [
            (
                f"? shortcuts{ctx.sep}/ commands{ctx.sep}F3 view mode{ctx.sep}F4 stats"
                f"{persistent_hint}{ctrl_o_label}"
            ),
            f"? shortcuts{ctx.sep}/ commands{ctx.sep}F3 view{persistent_hint}{ctrl_o_label}",
            f"? shortcuts{ctx.sep}/ commands{ctx.sep}F3 view{persistent_hint}{ctrl_o}",
            f"? shortcuts{ctx.sep}/ cmds{persistent_hint}",
            f"? shortcuts{persistent_hint}",
        ]
        if show_startup_hints and not (ctx.toast_token or ctx.alert or wake_token or bg_chip)
        else []
    )

    attach_base: tuple[str, Style] | None = None
    attach_full: tuple[str, Style] | None = None
    if world.draft_attachment_count > 0:
        att_lbl = (
            f"att{world.draft_attachment_count}"
            if ctx.ascii_mode
            else f"▲{world.draft_attachment_count}"
        )
        att_sty = ctx.warn_s if world.draft_attachment_questionable else ctx.ok_dim_s
        attach_base = (
            (f"{att_lbl}!", att_sty) if world.draft_attachment_questionable else (att_lbl, att_sty)
        )
        attach_full = (
            (f"{att_lbl} !mime", att_sty) if world.draft_attachment_questionable else attach_base
        )

    def _build_left(
        *,
        inc_cap: bool,
        inc_agent: bool,
        inc_gauges: bool,
        inc_tdv: bool = True,
    ) -> Text:
        left = idle_conduit.copy()
        left.append(" ")
        left.append_text(
            _build_steady_model(
                ctx,
                inc_cap=inc_cap,
                inc_agent=inc_agent,
                inc_gauges=inc_gauges,
                inc_tdv=inc_tdv,
            )
        )
        return left

    def _build_right(
        *,
        inc_alert: bool,
        inc_toast: bool,
        startup_hint: str,
        inc_attach: bool = True,
        inc_attach_mime: bool = True,
        inc_wake: bool,
        compact_wake: bool = False,
        inc_warm: bool,
        inc_qmark: bool,
    ) -> Text:
        segments: list[Text | tuple[str, Style]] = []
        if inc_alert and ctx.alert is not None:
            segments.append(ctx.alert)
        if inc_toast and ctx.toast_token is not None:
            segments.append(ctx.toast_token)
        if inc_attach and attach_base is not None:
            segments.append(
                attach_full if (inc_attach_mime and attach_full is not None) else attach_base
            )
        if startup_hint:
            segments.append((startup_hint, ctx.muted))
        if inc_wake and wake_token is not None:
            segments.append(wake_compact if (compact_wake and wake_compact) else wake_token)
        # The background-shell chip is ambient: it leaves with cache warmth under width pressure.
        if inc_warm and bg_chip is not None:
            segments.append(bg_chip)
        if inc_warm and ctx.warm_token is not None:
            segments.append(ctx.warm_token)
        if ctx.ctx_alert is not None:
            segments.append(ctx.ctx_alert)
        if inc_qmark and not startup_hint:
            segments.append(("?", ctx.muted))
        return _join_right_segments(segments, sep=ctx.sep, muted=ctx.muted)

    right_options: list[Text] = []

    def _add_right(
        *,
        inc_alert: bool,
        inc_toast: bool,
        startup_hint: str,
        inc_attach: bool = True,
        inc_attach_mime: bool = True,
        inc_wake: bool,
        inc_warm: bool,
        inc_qmark: bool,
    ) -> None:
        """Queue a right-zone candidate, then its compact-wake fallback once warmth is dropped."""
        compact_modes = (
            (False, True) if inc_wake and not inc_warm and wake_compact is not None else (False,)
        )
        for compact_wake in compact_modes:
            right_options.append(
                _build_right(
                    inc_alert=inc_alert,
                    inc_toast=inc_toast,
                    startup_hint=startup_hint,
                    inc_attach=inc_attach,
                    inc_attach_mime=inc_attach_mime,
                    inc_wake=inc_wake,
                    compact_wake=compact_wake,
                    inc_warm=inc_warm,
                    inc_qmark=inc_qmark,
                )
            )

    for hint_str in startup_tiers:
        _add_right(
            inc_alert=False,
            inc_toast=False,
            startup_hint=hint_str,
            inc_wake=True,
            inc_warm=True,
            inc_qmark=False,
        )
        _add_right(
            inc_alert=False,
            inc_toast=False,
            startup_hint=hint_str,
            inc_wake=True,
            inc_warm=False,
            inc_qmark=False,
        )
        _add_right(
            inc_alert=False,
            inc_toast=False,
            startup_hint=hint_str,
            inc_attach_mime=False,
            inc_wake=False,
            inc_warm=False,
            inc_qmark=False,
        )

    # (alert, toast, attach, attach_mime, wake, warm, qmark), most to least informative.
    for inc_al, inc_to, inc_at, inc_mime, inc_wk, inc_wm, inc_q in (
        (True, True, True, True, True, True, True),
        (True, True, True, True, True, False, True),
        (True, True, True, False, False, False, True),
        (True, bool(not ctx.alert), True, False, True, False, False),
        (True, bool(not ctx.alert), True, False, False, False, False),
        (False, True, False, True, False, False, False),
        (False, False, False, True, True, False, False),
        (False, False, True, False, False, False, True),
        (False, False, False, True, False, False, True),
        (False, False, False, True, False, False, False),
    ):
        _add_right(
            inc_alert=inc_al,
            inc_toast=inc_to,
            startup_hint="",
            inc_attach=inc_at,
            inc_attach_mime=inc_mime,
            inc_wake=inc_wk,
            inc_warm=inc_wm,
            inc_qmark=inc_q,
        )

    left_options = [
        _build_left(inc_cap=True, inc_agent=True, inc_gauges=True),
        _build_left(inc_cap=True, inc_agent=False, inc_gauges=True),
        _build_left(inc_cap=False, inc_agent=False, inc_gauges=True),
        _build_left(inc_cap=False, inc_agent=False, inc_gauges=False),
        _build_left(inc_cap=False, inc_agent=False, inc_gauges=False, inc_tdv=False),
    ]

    for left_cand in left_options:
        for right_cand in right_options:
            need = cell_len(left_cand.plain) + (
                cell_len(right_cand.plain) + 2 if right_cand.plain else 0
            )
            if need <= ctx.cols:
                return _join_left_right(left_cand, right_cand, cols=ctx.cols)

    if ctx.toast_token is not None:
        return _fit_line(Text(ctx.toast_token[0], style=ctx.toast_token[1]), ctx.cols)
    return _fit_line(left_options[-1], ctx.cols)


_STDIO_PHASES = {
    "starting": ("starting process", "starting"),
    "discovery": ("waiting for MCP discovery", "discovery"),
    "initializing": ("waiting for MCP initialization", "init"),
    "fallback": ("trying legacy initialization", "legacy init"),
    "downloading": ("downloading dependencies", "downloading"),
    "installing": ("installing dependencies", "installing"),
    "building": ("building dependencies", "building"),
}


def _slow_stdio_waits(
    pending: tuple[StdioStartupProgress, ...],
) -> list[tuple[str, str, str, int]]:
    """Expose only sanitized names, fixed labels and whole seconds after the quiet period."""
    now = time.monotonic()
    waits = []
    for server in pending:
        elapsed = int(now - server.started_at)
        if elapsed >= 5:
            name = sanitize_display_text(server.server_name, preserve_newlines=False)
            label, short = _STDIO_PHASES[server.package_activity or server.handshake]
            waits.append((name, label, short, elapsed))
    return waits


def format_stdio_retry_status(pending: tuple[StdioStartupProgress, ...], *, cols: int) -> str:
    """The inspector replaces the keybar. Use its status row instead."""
    waits = _slow_stdio_waits(pending)
    if not waits:
        return ""
    budget = cols - 4  # sheet status glyph and padding
    full = "   ".join(f"{name}: {label} ({elapsed}s)" for name, label, _, elapsed in waits)
    if cell_len(full) <= budget:
        return full
    name, _, short, elapsed = waits[0]
    more = f" +{len(waits) - 1}" if len(waits) > 1 else ""
    suffix = f" {short} {elapsed}s{more}"
    return truncate_text_cells(Text(name), max(1, budget - len(suffix))).plain + suffix


def _stdio_progress_bar(
    ctx: _StatusBarContext, world: WorldStateSnapshot, conduit: Text, hint: str
) -> Text | None:
    """Prefer all slow servers, then the oldest with an overflow count. Never show raw stderr."""
    slow = _slow_stdio_waits(world.stdio_startups)
    if not slow:
        return None

    right = Text(hint, style=ctx.muted)
    left = conduit.copy()
    left.append(" ")
    budget = ctx.cols - left.cell_len - right.cell_len - 1
    name_style = resolve_style("text", no_color=ctx.is_no_color) + ctx.strong
    full = Text()
    compact = Text()
    for i, (server_name, label, short, seconds) in enumerate(slow):
        name = Text(server_name, style=name_style)
        suffix = f" {short} {seconds}s"
        remaining = len(slow) - i - 1
        more = f" +{remaining}" if remaining else ""
        space = budget - compact.cell_len - len(more)
        if i:
            if cell_len(ctx.sep) + name.cell_len + len(suffix) > space:
                compact.append(f" +{remaining + 1}", style=ctx.muted)
                break
            compact.append(ctx.sep, style=ctx.muted)
            full.append("   ")
        elif name.cell_len + len(suffix) > space:
            # Very narrow terminal or long server name: keep the time and overflow count.
            if space < len(suffix) + 4:
                suffix = f" {seconds}s" if space >= 7 else ""
            name.truncate(
                max(0, space - len(suffix)), overflow="crop" if ctx.ascii_mode else "ellipsis"
            )
            compact.append_text(name)
            compact.append(suffix + more)
            break
        full.append_text(name)
        full.append(f"{ctx.sep}{label} ({seconds}s)")
        compact.append_text(name)
        compact.append(suffix)
    else:
        model = _build_steady_model(ctx, inc_cap=False, inc_agent=True, inc_gauges=False)
        model.append(ctx.sep, style=ctx.muted)
        if model.cell_len + compact.cell_len <= budget:
            left.append_text(model)
            budget -= model.cell_len
        if full.cell_len <= budget:
            compact = full
    left.append_text(compact)
    return _join_left_right(left, right, cols=ctx.cols)


def render_startup_status_bar(
    world: WorldStateSnapshot,
    *,
    cols: int,
    elapsed: float,
    status: str,
    toast: str | None = None,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> Text:
    """Keep the normal gauge and model slots in place while input is queued."""
    ctx = _build_status_bar_context(world, cols=cols, toast=toast, glyphs=glyphs, no_color=no_color)
    # Repainting the same tick (e.g. while typing) must not change the snow.
    rng = random.Random(int(elapsed / TV_FRAME_SECONDS))
    pulse = render_tv_static(ctx.inner_w, rng, ascii_mode=ctx.ascii_mode)
    left = _build_conduit(ctx, pulse, resolve_style("state.loading", no_color=ctx.is_no_color))
    if world.stdio_startups and not toast:
        progress = _stdio_progress_bar(ctx, world, left, "enter queue")
        if progress is not None:
            return progress
        status = "Connecting " + ", ".join(
            sanitize_display_text(s.server_name, preserve_newlines=False)
            for s in world.stdio_startups
        )
    left.append(" ")
    left.append_text(_build_steady_model(ctx, inc_cap=False, inc_agent=True, inc_gauges=False))

    # Keep the queue hint even on small terminals. Don't flash a progress
    # label for fast launches; give longer waits a quiet explanation.
    right = Text(toast or "enter queue", style=ctx.muted)
    if not toast:
        detail = ctx.sep + status.lower()
        exit_hint = ctx.sep + "ctrl+c twice to exit"
        spare = cols - left.cell_len - right.cell_len - 2
        if spare >= cell_len(detail):
            if elapsed >= 2.0:
                left.append(detail, style=ctx.muted)
            if spare >= cell_len(detail + exit_hint):
                right.append(exit_hint)
    right.truncate(max(0, cols - ctx.inner_w - 4))
    if ctx.ascii_mode:
        left.truncate(max(0, cols - right.cell_len - 1))
    return _join_left_right(left, right, cols=cols)


def render_status_bar(
    world: WorldStateSnapshot,
    *,
    cols: int,
    turn: TurnRecord | None = None,
    tick: int | None = None,
    active_elicitation: ElicitationSheetRequest | None = None,
    multiline: bool = False,
    disclosure: DisclosureLevel = DEFAULT_VIEW_MODE,
    toast: str | None = None,
    show_startup_hints: bool = False,
    startup_exit_tick: int | None = None,
    show_nav_hint: bool | None = None,
    can_interrupt_stdio: bool = False,
    view_mode: LiveUIMode = "scrollback",
    scrolled_up: bool = False,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> Text:
    """Render fast-agent's ultra-quiet signal-only 1-line ANSI-16 bottom status bar."""
    _ = (multiline, disclosure, show_nav_hint)
    ctx = _build_status_bar_context(
        world,
        cols=cols,
        toast=toast,
        glyphs=glyphs,
        no_color=no_color,
    )
    if active_elicitation is not None:
        return _render_elicitation_status_bar(ctx, world, turn, active_elicitation, tick=tick)
    esc_hint = ""
    if not world.stdio_startups or can_interrupt_stdio:
        esc_hint = "esc to interrupt" if cols >= 84 else "esc stop" if cols >= 64 else ""
    # A disconnected-server alert must not hide that server's retry.
    if world.stdio_startups and not ctx.toast_token:
        conduit = _build_state_conduit(ctx, world, turn, tick=tick)
        progress = _stdio_progress_bar(ctx, world, conduit, esc_hint)
        if progress is not None:
            return progress
    if world.phase != "idle":
        return _render_active_status_bar(
            ctx, world, turn, tick=tick, esc_hint=esc_hint, scrolled_up=scrolled_up
        )
    return _render_idle_status_bar(
        ctx,
        world,
        show_startup_hints=show_startup_hints,
        startup_exit_tick=startup_exit_tick,
        view_mode=view_mode,
    )


def render_shortcuts_card(
    world: WorldStateSnapshot,
    *,
    cols: int,
    disclosure: DisclosureLevel = DEFAULT_VIEW_MODE,
    multiline: bool = False,
    view_mode: LiveUIMode = "scrollback",
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
    max_rows: int | None = None,
) -> list[Text]:
    """Render the unified `?` / `F1` live keymap & ambient status pop-up card."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    ascii_mode = g is ASCII_GLYPHS
    safe_cols = max(24, cols)

    h_ch = "-" if ascii_mode else "─"
    v_ch = "|" if ascii_mode else "│"
    tl, tr, bl, br = ("+", "+", "+", "+") if ascii_mode else ("╭", "╮", "╰", "╯")
    ml, mr = ("+", "+") if ascii_mode else ("├", "┤")
    sep = " . " if ascii_mode else " · "

    edge_s = resolve_style("code.edge", no_color=is_no_color)
    title_s = resolve_style("strong", no_color=is_no_color)
    heading_s = resolve_style("role.peer", no_color=is_no_color)
    muted = resolve_style("muted", no_color=is_no_color)
    key_s = resolve_style("strong", no_color=is_no_color)
    val_s = resolve_style("role.peer", no_color=is_no_color)
    ok_s = resolve_style("state.ok", no_color=is_no_color)
    fail_s = resolve_style("state.fail", no_color=is_no_color)
    warn_s = resolve_style("state.attention", no_color=is_no_color)

    from fast_agent.ui.live.keymap_spec import build_shortcuts_card_rows

    tier_val = (
        (world.service_tier or "off")
        if (world.service_tier_supported or world.service_tier)
        else None
    )
    effort_val = world.reasoning_effort or None
    rows_data = build_shortcuts_card_rows(
        disclosure=disclosure,
        multiline=multiline,
        view_mode=view_mode,
        tier_val=tier_val,
        effort_val=effort_val,
        persistent_supported="persistent" in world.reasoning_levels,
        verbosity_val=world.text_verbosity or None,
        ascii_mode=ascii_mode,
    )
    sections: dict[str, list[tuple[str, str, str | None]]] = {
        cat: items for cat, items in rows_data
    }

    def _render_section(cat: str, items: list[tuple[str, str, str | None]]) -> list[Text]:
        key_w = max((cell_len(k_txt) for k_txt, _, _ in items if k_txt), default=0)
        sec_lines: list[Text] = [Text(cat, style=heading_s)]
        for k_txt, desc_txt, live_val in items:
            row = Text()
            if k_txt:
                row.append(k_txt.ljust(key_w), style=key_s)
                if desc_txt:
                    row.append(f"  {desc_txt}", style=muted)
            elif desc_txt:
                row.append(desc_txt, style=muted)
            if live_val:
                row.append(f": {live_val}", style=val_s)
            sec_lines.append(row)
        return sec_lines

    def _build_col(cats: tuple[str, ...]) -> list[Text]:
        col_lines: list[Text] = []
        for idx, cat in enumerate(cats):
            items = sections.get(cat)
            if not items:
                continue
            if idx > 0 and col_lines:
                col_lines.append(Text(""))
            col_lines.extend(_render_section(cat, items))
        return col_lines

    pad_x = 2 if safe_cols >= 50 else 1
    max_inner = max(12, safe_cols - 2 - (pad_x * 2))
    col_gap = 3

    layouts: tuple[tuple[tuple[str, ...], ...], ...] = (
        (("send", "edit", "exit"), ("find", "move"), ("view", "model", "copy")),
        (("send", "edit", "move", "copy"), ("find", "view", "model", "exit")),
        (("send", "find", "view", "model", "edit", "move", "copy", "exit"),),
    )

    cols_rendered: list[list[Text]] = []
    col_widths: list[int] = []
    grid_w = 0
    for layout in layouts:
        candidate = [_build_col(cats) for cats in layout]
        widths = [max((cell_len(ln.plain) for ln in col), default=0) for col in candidate]
        needed = sum(widths) + col_gap * max(0, len(widths) - 1)
        if needed <= max_inner or len(layout) == 1:
            cols_rendered = candidate
            col_widths = widths
            grid_w = needed
            break

    # Size the box snugly to the grid while leaving comfortable width for ^x and env lines.
    target_inner = max(grid_w, min(max_inner, 72))
    inner_w = min(max_inner, target_inner)
    box_w = inner_w + 2 + (pad_x * 2)

    def _frame_line(content: Text) -> Text:
        fitted = _fit_line(content, inner_w)
        w = cell_len(fitted.plain)
        framed = Text()
        framed.append(v_ch, style=edge_s)
        framed.append(" " * pad_x)
        framed.append_text(fitted)
        framed.append(" " * (max(0, inner_w - w) + pad_x))
        framed.append(v_ch, style=edge_s)
        return framed

    def _divider() -> Text:
        return Text(f"{ml}{h_ch * (box_w - 2)}{mr}", style=edge_s)

    def _wrap_prefixed(label: str, pieces: list[Text]) -> list[Text]:
        if not pieces:
            return []
        prefix_str = f"{label:<4} "
        cont_str = " " * len(prefix_str)
        wrapped: list[Text] = []
        cur = Text()
        cur.append(prefix_str, style=heading_s)
        first = True
        for piece in pieces:
            sep_len = 0 if first else cell_len(sep)
            if not first and cell_len(cur.plain) + sep_len + cell_len(piece.plain) > inner_w:
                wrapped.append(_frame_line(cur))
                cur = Text(cont_str)
                cur.append_text(piece)
            else:
                if not first:
                    cur.append(sep, style=muted)
                cur.append_text(piece)
                first = False
        if cur.plain.strip():
            wrapped.append(_frame_line(cur))
        return wrapped

    # Top border with title & dismiss hint.
    title_txt = " shortcuts & status "
    hint_txt = " ? or esc to close " if box_w >= 46 else " ? / esc "
    top = Text()
    rem = box_w - 2 - 1 - cell_len(title_txt) - cell_len(hint_txt) - 1
    top.append(f"{tl}{h_ch}", style=edge_s)
    top.append(title_txt, style=title_s)
    if rem >= 1:
        top.append(h_ch * rem, style=edge_s)
        top.append(hint_txt, style=muted)
        top.append(f"{h_ch}{tr}", style=edge_s)
    else:
        rem_title = max(0, box_w - 2 - 1 - cell_len(title_txt))
        top.append(f"{h_ch * rem_title}{tr}", style=edge_s)

    body_lines: list[Text] = []
    max_col_rows = max((len(col) for col in cols_rendered), default=0)
    extra = max(0, inner_w - grid_w)
    actual_gap = col_gap + min(4, extra // (len(col_widths) - 1)) if len(col_widths) > 1 else 0
    for r_idx in range(max_col_rows):
        row = Text()
        for c_idx, col in enumerate(cols_rendered):
            cell = col[r_idx] if r_idx < len(col) else Text("")
            row.append_text(cell)
            if c_idx < len(cols_rendered) - 1:
                row.append(" " * (col_widths[c_idx] - cell_len(cell.plain) + actual_gap))
        body_lines.append(_frame_line(row))

    # ^x chords wrapped cleanly.
    ctrl_x_items = sections.get("^x", [])
    ctrl_x_pieces: list[Text] = []
    for k_txt, desc_txt, _ in ctrl_x_items:
        piece = Text()
        if k_txt:
            piece.append(k_txt, style=key_s)
        if desc_txt:
            piece.append(f" {desc_txt}" if k_txt else desc_txt, style=muted)
        ctrl_x_pieces.append(piece)
    if ctrl_x_pieces:
        body_lines.append(_divider())
        body_lines.extend(_wrap_prefixed("^x", ctrl_x_pieces))

    # Ambient environment footer wrapped cleanly.
    env_pieces: list[Text] = []
    # Keep the terminal and session together whenever they fit on one line.
    for label, value in (("herdr", world.herdr_terminal_id), ("session", world.session_label)):
        identifier = sanitize_display_text(value or "", preserve_newlines=False).strip()
        if identifier:
            env_pieces.append(Text(f"{label}: {identifier}", style=muted))

    if world.mcp_servers:
        mcp_piece = Text()
        unhealthy = [
            s for s in world.mcp_servers.values() if s.state not in ("connected", "on-demand")
        ]
        mcp_piece.append("mcp: ", style=muted)
        if not unhealthy:
            on_demand = sum(s.state == "on-demand" for s in world.mcp_servers.values())
            connected = len(world.mcp_servers) - on_demand
            if connected:
                mcp_piece.append(f"{connected} healthy", style=ok_s)
            if on_demand:
                mcp_piece.append(f"{' · ' if connected else ''}{on_demand} on-demand", style=muted)
        else:
            names = ", ".join(f"{s.server_name} ({s.state})" for s in unhealthy[:2])
            st = fail_s if any(s.unavailable for s in unhealthy) else warn_s
            mcp_piece.append(names, style=st)
            mcp_piece.append(" -> /mcp" if ascii_mode else " → /mcp", style=muted)
        env_pieces.append(mcp_piece)

    ctx_pct = resolve_world_context_pct(world)
    if ctx_pct is not None:
        ctx_txt = f"ctx: {ctx_pct:.0f}%"
        window = world.context_window_max or 0
        if world.context_tokens_used > 0 and window > 0:
            detail = f"{_fmt_tokens(world.context_tokens_used)}/{_fmt_tokens(window)}"
            if world.compaction_trigger_tokens:
                detail += f", compacts at {_fmt_tokens(world.compaction_trigger_tokens)}"
            ctx_txt += f" ({detail})"
        env_pieces.append(Text(ctx_txt, style=muted))

    if world.capabilities.strip():
        env_pieces.append(Text(f"caps: {world.capabilities.strip()}", style=muted))

    short_cwd = _shorten_home_path(world.cwd)
    if short_cwd:
        env_pieces.append(Text(f"cwd: {short_cwd}", style=muted))

    if world.version:
        env_pieces.append(Text(f"fast-agent {world.version}", style=muted))

    footer_lines: list[Text] = []
    if env_pieces:
        footer_lines.append(_divider())
        footer_lines.extend(_wrap_prefixed("env", env_pieces))

    bottom = Text(f"{bl}{h_ch * (box_w - 2)}{br}", style=edge_s)
    lines = [_fit_line(top, box_w), *body_lines, *footer_lines, bottom]

    if max_rows is not None and max_rows >= 4 and len(lines) > max_rows:
        # Preserve top border, bottom border, and env footer when possible.
        keep_tail = [*footer_lines, bottom] if (1 + len(footer_lines) + 2) <= max_rows else [bottom]
        body_budget = max(0, max_rows - 1 - len(keep_tail))
        if body_budget >= 2:
            trimmed = [
                *body_lines[: body_budget - 1],
                _frame_line(Text("..." if ascii_mode else "…", style=muted)),
            ]
        else:
            trimmed = body_lines[:body_budget]
        lines = [_fit_line(top, box_w), *trimmed, *keep_tail]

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
            if srv.state in ("connected", "on-demand"):
                left.append(g.done_dot, style=muted)
            elif srv.unavailable:
                left.append(g.fail, style=fail)
            else:
                left.append(g.running, style=warn)

    if world.ptc_enabled and tier in ("m", "l"):
        left.append(sep, style=muted)
        left.append("ptc", style=resolve_style("role.tool", no_color=is_no_color))

    if disclosure is not None and tier in ("s", "m", "l"):
        left.append(sep, style=muted)
        disc_style = (
            resolve_style("role.peer", no_color=is_no_color)
            if disclosure != DEFAULT_VIEW_MODE
            else muted
        )
        left.append(VIEW_MODE_NAMES[disclosure], style=disc_style)

    return _join_left_right(left, right, cols=cols)
