"""Status bar, chrome, shortcuts card, and header-bar renderers."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len
from rich.text import Text

from fast_agent.ui.live.animation import current_spinner_tick, render_diffuse_cloud_frame
from fast_agent.ui.live.model import (
    SandboxCellItem,
    ToolRowItem,
)
from fast_agent.ui.live.styles import (
    ASCII_GLYPHS,
    DisclosureLevel,
    GlyphSet,
    agent_identity_color,
    no_color_enabled,
    render_context_gauge,
    resolve_glyph_set,
    resolve_style,
    truncate_text_cells,
    width_tier,
)

if TYPE_CHECKING:
    from rich.style import Style

    from fast_agent.ui.live.model import (
        ElicitationSheetRequest,
        TurnRecord,
        WorldStateSnapshot,
    )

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
    pct_val: float | None
    pct_clamped: int
    ctx_str: str
    ctx_style: Style
    warm_token: tuple[str, Style] | None
    gauge_tokens: list[tuple[str, Style]]
    cap_mode: str
    agent_prefix: str
    alert: tuple[str, Style] | None
    toast_token: tuple[str, Style] | None
    tdv_alert_str: str
    disclosure: DisclosureLevel


def _collect_gauge_tokens(
    world: WorldStateSnapshot,
    *,
    ascii_mode: bool,
    no_color: bool,
    peer_s: Style,
) -> list[tuple[str, Style]]:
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
            st_style = resolve_style("needs_you", no_color=no_color)
        elif st_val == "fast":
            st_style = resolve_style("state.fail", no_color=no_color)
        elif st_val == "flex":
            st_style = peer_s
        else:
            st_style = resolve_style("structure", no_color=no_color)
        gauge_tokens.append((st_glyph, st_style))
    if world.web_search_supported:
        ws_glyph = "+" if ascii_mode else "⊕"
        ws_style = (
            resolve_style("role.assistant", no_color=no_color)
            if world.web_search_enabled
            else resolve_style("structure", no_color=no_color)
        )
        gauge_tokens.append((ws_glyph, ws_style))
    if world.web_fetch_supported:
        wf_glyph = "v" if ascii_mode else "⇣"
        wf_style = (
            resolve_style("role.assistant", no_color=no_color)
            if world.web_fetch_enabled
            else resolve_style("structure", no_color=no_color)
        )
        gauge_tokens.append((wf_glyph, wf_style))
    return gauge_tokens


def _collect_tdv_alert_str(world: WorldStateSnapshot) -> str:
    """Build alert-only TDV chip (!T / !V / !D): empty string when healthy."""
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
    return " ".join(f"!{ch}" for ch in ("T", "V", "D") if ch in tdv_alert_letters)


def _build_status_bar_context(
    world: WorldStateSnapshot,
    *,
    cols: int,
    disclosure: DisclosureLevel,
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

    pct_val = world.context_used_pct
    if pct_val is not None:
        pct_clamped = max(0, min(999, int(round(pct_val))))
        ctx_str = f"ctx {pct_clamped}%"
        ctx_style = fail_dim_s if pct_val > 90.0 else (warn_dim_s if pct_val > 70.0 else ok_dim_s)
    else:
        pct_clamped = 0
        ctx_str = ""
        ctx_style = muted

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
        pct_val=pct_val,
        pct_clamped=pct_clamped,
        ctx_str=ctx_str,
        ctx_style=ctx_style,
        warm_token=warm_token,
        gauge_tokens=gauge_tokens,
        cap_mode=cap_mode,
        agent_prefix=agent_prefix,
        alert=alert,
        toast_token=toast_token,
        tdv_alert_str=_collect_tdv_alert_str(world),
        disclosure=disclosure,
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
    inc_view: bool,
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
    if inc_gauges and ctx.gauge_tokens:
        for tok, sty in ctx.gauge_tokens:
            left.append(" ")
            left.append(tok, style=sty)
    if inc_tdv and ctx.tdv_alert_str:
        left.append(" ")
        left.append(ctx.tdv_alert_str, style=ctx.fail_dim_s)
    if inc_view and ctx.disclosure != "minimal":
        left.append(ctx.sep, style=ctx.muted)
        left.append(ctx.disclosure, style=ctx.peer_s)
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


def _render_elicitation_status_bar(
    ctx: _StatusBarContext,
    active_elicitation: ElicitationSheetRequest,
) -> Text:
    conduit = _build_conduit(ctx, _center_cell_str(ctx.glyphs.needs_you, ctx.inner_w), ctx.warn_s)

    def _build_elicit_left(
        *, inc_cap: bool, inc_agent: bool, inc_gauges: bool, inc_view: bool
    ) -> Text:
        left = conduit.copy()
        left.append(" ")
        left.append_text(
            _build_steady_model(
                ctx,
                inc_cap=inc_cap,
                inc_agent=inc_agent,
                inc_gauges=inc_gauges,
                inc_view=inc_view,
            )
        )
        left.append(ctx.sep, style=ctx.muted)
        left.append(active_elicitation.server_name, style=ctx.strong)
        left.append(" needs input", style=ctx.muted)
        return left

    compact_elicit = conduit.copy()
    compact_elicit.append(" ")
    compact_elicit.append(active_elicitation.server_name, style=ctx.strong)
    compact_elicit.append(" needs input", style=ctx.muted)

    elicit_left_opts = [
        _build_elicit_left(inc_cap=True, inc_agent=True, inc_gauges=True, inc_view=True),
        _build_elicit_left(inc_cap=True, inc_agent=False, inc_gauges=True, inc_view=True),
        _build_elicit_left(inc_cap=False, inc_agent=False, inc_gauges=True, inc_view=True),
        _build_elicit_left(inc_cap=False, inc_agent=False, inc_gauges=False, inc_view=False),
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
        if inc_c and ctx.ctx_str:
            segs.append((ctx.ctx_str, ctx.ctx_style))
        elicit_right_opts.append(_join_right_segments(segs, sep=ctx.sep, muted=ctx.muted))

    for left_cand in elicit_left_opts:
        for right_cand in elicit_right_opts:
            need = cell_len(left_cand.plain) + (
                cell_len(right_cand.plain) + 2 if right_cand.plain else 0
            )
            if need <= ctx.cols:
                return _join_left_right(left_cand, right_cand, cols=ctx.cols)
    return _fit_line(compact_elicit, ctx.cols)


def _render_active_status_bar(
    ctx: _StatusBarContext,
    world: WorldStateSnapshot,
    turn: TurnRecord | None,
    *,
    tick: int | None,
) -> Text:
    pulse = _render_active_pulse(world, turn, cols=ctx.cols, tick=tick, glyphs=ctx.glyphs)
    active_pulse_s = ctx.peer_s if world.phase == "compacting" else ctx.pulse_s
    conduit = _build_conduit(ctx, pulse, active_pulse_s)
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
                    ctx,
                    inc_cap=inc_cap,
                    inc_agent=inc_agent,
                    inc_gauges=inc_gauges,
                    inc_view=inc_view,
                )
            )
            left.append(ctx.sep, style=ctx.muted)
        left.append(phase_word, style=ctx.strong)
        if detail_text:
            left.append(ctx.sep, style=ctx.muted)
            left.append(detail_text, style=ctx.muted)
        left.append(f"{ctx.sep}{elapsed_str}", style=ctx.muted)
        return left

    esc_hint = "esc to interrupt" if ctx.cols >= 84 else ("esc stop" if ctx.cols >= 64 else "")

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
        if inc_ctx and ctx.ctx_str:
            segs.append((ctx.ctx_str, ctx.ctx_style))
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
            if need <= ctx.cols:
                if clean_detail:
                    detail_budget = ctx.cols - need - cell_len(ctx.sep)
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
                return _join_left_right(base_left, right_cand, cols=ctx.cols)

    if ctx.toast_token is not None:
        return _fit_line(Text(ctx.toast_token[0], style=ctx.toast_token[1]), ctx.cols)
    return _fit_line(
        _build_active_left(
            inc_model=False, inc_cap=False, inc_agent=False, inc_gauges=False, inc_view=False
        ),
        ctx.cols,
    )


def _build_idle_conduit_and_wake(
    ctx: _StatusBarContext,
    world: WorldStateSnapshot,
) -> tuple[Text, bool, tuple[str, Style] | None]:
    g = ctx.glyphs
    running_bg = sum(1 for t in world.background_tasks.values() if t.state == "running")
    wake_token: tuple[str, Style] | None = None
    if world.external_wake_active or running_bg > 0:
        if world.external_wake_active:
            summary_raw = (world.external_wake_summary or "").strip()
            wait_count = world.external_wake_count if world.external_wake_count > 0 else running_bg
            if wait_count > 0 and not ctx.narrow:
                candidate_inner = f"{g.queued} {wait_count}"
                raw_inner = (
                    candidate_inner if cell_len(candidate_inner) <= ctx.inner_w else g.queued
                )
            elif (
                "hc" in summary_raw.casefold()
                and not ctx.narrow
                and cell_len(f"{g.queued} hc") <= ctx.inner_w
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
                wake_label = f"{summary_raw}{ctx.sep}{elapsed_wait}"
            elif summary_raw:
                wake_label = summary_raw
            elif elapsed_wait and wait_count > 0:
                wake_label = f"{g.queued} {wait_count}{ctx.sep}{elapsed_wait}"
            elif elapsed_wait:
                wake_label = f"{g.queued} {elapsed_wait}"
            else:
                wake_label = ""
            if wake_label:
                wake_token = (wake_label, ctx.peer_s)
        else:
            raw_inner = f"{g.background} {running_bg}"
        centered_inner = _center_cell_str(raw_inner, ctx.inner_w)
        if world.external_wake_active and raw_inner.startswith(g.queued):
            idx_q = centered_inner.find(g.queued)
            conduit_inner = Text()
            conduit_inner.append(centered_inner[:idx_q])
            conduit_inner.append(g.queued, style=ctx.muted)
            conduit_inner.append(centered_inner[idx_q + len(g.queued) :], style=ctx.peer_s)
            return _build_conduit(ctx, conduit_inner), False, wake_token
        return _build_conduit(ctx, centered_inner, ctx.peer_s), False, wake_token
    if ctx.pct_val is not None:
        pct_str = f"{ctx.pct_clamped}%"
        idle_inner = (
            _center_cell_str(pct_str, ctx.inner_w) if cell_len(pct_str) <= ctx.inner_w else pct_str
        )
        return _build_conduit(ctx, idle_inner, ctx.ctx_style), True, None
    return _build_conduit(ctx, " " * ctx.inner_w, ctx.muted), True, None


def _render_idle_status_bar(
    ctx: _StatusBarContext,
    world: WorldStateSnapshot,
    *,
    show_startup_hints: bool,
    show_nav_hint: bool | None,
    view_mode: Literal["stream", "workbench"],
) -> Text:
    idle_conduit, ctx_in_conduit, wake_token = _build_idle_conduit_and_wake(ctx, world)

    ctrl_o_label = "ctrl+o stream" if view_mode == "workbench" else "ctrl+o screen"
    startup_tiers = (
        [
            f"? shortcuts{ctx.sep}/ commands{ctx.sep}F3 view{ctx.sep}F4 stats{ctx.sep}{ctrl_o_label}",
            f"? shortcuts{ctx.sep}/ commands{ctx.sep}F3 view{ctx.sep}ctrl+o",
            f"? shortcuts{ctx.sep}/ cmds",
        ]
        if show_startup_hints and not ctx.toast_token and not ctx.alert
        else []
    )
    want_nav_hint = (
        (view_mode == "workbench" and not show_startup_hints)
        if show_nav_hint is None
        else show_nav_hint
    )
    nav_hint_label = "tab up transcript" if ctx.ascii_mode else "tab ↑ transcript"
    nav_hint_text = (
        nav_hint_label
        if want_nav_hint and not show_startup_hints and not ctx.toast_token and not ctx.alert
        else ""
    )
    nav_hint_s = resolve_style("structure", no_color=ctx.is_no_color) + ctx.muted

    show_right_ctx = not ctx_in_conduit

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

    compact_chip: Text | None = None
    if world.last_compaction_pct is not None and world.phase == "idle":
        b_pct, a_pct = world.last_compaction_pct
        c_arrow = "->" if ctx.ascii_mode else "→"
        a_sty = ctx.fail_dim_s if a_pct > 90 else (ctx.warn_dim_s if a_pct > 70 else ctx.ok_dim_s)
        compact_chip = Text()
        compact_chip.append(f"compacted {b_pct}{c_arrow}", style=ctx.muted)
        compact_chip.append(f"{a_pct}%", style=a_sty)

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
                ctx,
                inc_cap=inc_cap,
                inc_agent=inc_agent,
                inc_gauges=inc_gauges,
                inc_view=inc_view,
                inc_tdv=inc_tdv,
            )
        )
        return left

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
        if inc_nav and nav_hint_text and not startup_hint:
            segments.append((nav_hint_text, nav_hint_s))
        if inc_wake and wake_token is not None:
            segments.append(wake_token)
        if inc_warm and ctx.warm_token is not None:
            segments.append(ctx.warm_token)
        if inc_compact and compact_chip is not None:
            segments.append(compact_chip)
        if inc_ctx and show_right_ctx and ctx.ctx_str:
            segments.append((ctx.ctx_str, ctx.ctx_style))
        if inc_qmark and not startup_hint:
            segments.append(("?", ctx.muted))
        return _join_right_segments(segments, sep=ctx.sep, muted=ctx.muted)

    right_options: list[Text] = []
    if startup_tiers:
        for hint_str in startup_tiers:
            right_options.extend(
                [
                    _build_right(
                        inc_alert=False,
                        inc_toast=False,
                        startup_hint=hint_str,
                        inc_wake=True,
                        inc_warm=True,
                        inc_ctx=True,
                        inc_qmark=False,
                    ),
                    _build_right(
                        inc_alert=False,
                        inc_toast=False,
                        startup_hint=hint_str,
                        inc_wake=True,
                        inc_warm=False,
                        inc_compact=False,
                        inc_ctx=True,
                        inc_qmark=False,
                    ),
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
                    ),
                ]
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
                inc_toast=bool(not ctx.alert),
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
                inc_toast=bool(not ctx.alert),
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
            if need <= ctx.cols:
                return _join_left_right(left_cand, right_cand, cols=ctx.cols)

    if ctx.toast_token is not None:
        return _fit_line(Text(ctx.toast_token[0], style=ctx.toast_token[1]), ctx.cols)
    return _fit_line(left_options[-1], ctx.cols)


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
    _ = multiline
    ctx = _build_status_bar_context(
        world,
        cols=cols,
        disclosure=disclosure,
        toast=toast,
        glyphs=glyphs,
        no_color=no_color,
    )
    if active_elicitation is not None:
        return _render_elicitation_status_bar(ctx, active_elicitation)
    if world.phase != "idle":
        return _render_active_status_bar(ctx, world, turn, tick=tick)
    return _render_idle_status_bar(
        ctx,
        world,
        show_startup_hints=show_startup_hints,
        show_nav_hint=show_nav_hint,
        view_mode=view_mode,
    )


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

    from fast_agent.ui.live.keymap_spec import build_shortcuts_card_rows

    tier_val = (
        (world.service_tier or "off")
        if (world.service_tier_supported or world.service_tier)
        else None
    )
    effort_val = world.reasoning_effort or None
    for cat, items in build_shortcuts_card_rows(
        disclosure=disclosure,
        multiline=multiline,
        view_mode=view_mode,
        tier_val=tier_val,
        effort_val=effort_val,
        verbosity_val=world.text_verbosity or None,
        ascii_mode=ascii_mode,
    ):
        lines.append(_row(cat, items))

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
