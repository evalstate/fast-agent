"""Refreshed technical inspector and diagnostics report for `/mcp` in `--live`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len
from rich.text import Text

from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.styles import (
    GlyphSet,
    no_color_enabled,
    resolve_glyph_set,
    resolve_style,
    truncate_text_cells,
)
from fast_agent.ui.mcp_display import (
    _app_integration_capability_state,
    _build_channel_entries,
    _channel_error_entry,
    _channel_is_method_not_allowed,
    _compute_display_misses,
    _format_relative_time,
    _get_health_state,
    _has_transport_error,
    _instruction_capability_state,
    _template_expects_server_instructions,
    _truncate_middle,
)
from fast_agent.utils.text import strip_casefold
from fast_agent.utils.time import format_compact_duration, format_two_unit_duration

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fast_agent.mcp.aggregator_status import ServerStatus
    from fast_agent.mcp.transport_tracking import ChannelSnapshot
    from fast_agent.ui.mcp_display import _ChannelSummaryEntry


INSPECT_WIDTH = 70
_TIMELINE_BUCKETS = 24
_KEY_INDENT = "  "
_KEY_WIDTH = 10
_CONT_INDENT = " " * 14


@dataclass(frozen=True, slots=True)
class _ChannelSymbols:
    in_solid: str
    in_hollow: str
    out_solid: str
    out_hollow: str
    stdio: str
    req: str
    resp: str
    notif: str
    ping: str
    err: str
    disabled: str
    idle: str
    stdio_act: str
    cap_on: str
    cap_warn: str
    cap_fail: str
    cap_cancel: str
    cap_off: str
    rule: str


_UNICODE_CHANNEL_SYMBOLS = _ChannelSymbols(
    in_solid="◀",
    in_hollow="◁",
    out_solid="▶",
    out_hollow="▷",
    stdio="⇄",
    req="◆",
    resp="▼",
    notif="●",
    ping="◦",
    err="✗",
    disabled="▽",
    idle="·",
    stdio_act="●",
    cap_on="●",
    cap_warn="◆",
    cap_fail="✗",
    cap_cancel="×",
    cap_off="○",
    rule="─",
)

_ASCII_CHANNEL_SYMBOLS = _ChannelSymbols(
    in_solid="<",
    in_hollow="(",
    out_solid=">",
    out_hollow=")",
    stdio="=",
    req="^",
    resp="v",
    notif="*",
    ping="~",
    err="x",
    disabled="-",
    idle=".",
    stdio_act="*",
    cap_on="*",
    cap_warn="^",
    cap_fail="x",
    cap_cancel="x",
    cap_off="o",
    rule="-",
)


@dataclass(frozen=True, slots=True)
class _CapEntry:
    name: str
    state: Literal["on", "warn", "fail", "cancel", "off"]
    qualifier: str = ""
    warn_qualifier: bool = False


@dataclass(frozen=True, slots=True)
class McpInspection:
    """Pre-rendered 50-cell technical inspector for one MCP server."""

    title: str
    meta: str
    lines: tuple[Text, ...]
    anchors: tuple[int, ...]
    health: str
    health_slot: str
    attention_count: int
    first_issue: str
    failed: bool


def template_expects_server_instructions(agent: object) -> bool:
    """Return True when ``agent`` includes ``{{serverInstructions}}`` in its template."""
    return _template_expects_server_instructions(agent)


def _channel_symbols(glyphs: GlyphSet) -> _ChannelSymbols:
    return _ASCII_CHANNEL_SYMBOLS if glyphs.rail == "|" else _UNICODE_CHANNEL_SYMBOLS


def _compact_count(n: int) -> str:
    if n >= 10_000:
        return f"{n // 1000}k"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


def _clamp50(line: Text) -> Text:
    if cell_len(line.plain) <= INSPECT_WIDTH:
        return line
    return truncate_text_cells(line, INSPECT_WIDTH)


def _section_rule(title: str, *, sym: _ChannelSymbols, no_color: bool) -> Text:
    muted_s = resolve_style("muted", no_color=no_color)
    edge_s = resolve_style("code.edge", no_color=no_color)
    line = Text()
    line.append(f"{title} ", style=muted_s)
    rem = max(1, INSPECT_WIDTH - cell_len(line.plain))
    line.append(sym.rule * rem, style=edge_s)
    return _clamp50(line)


def _kv_wrapped(
    key: str,
    value: str,
    *,
    no_color: bool,
    value_slot: str = "text",
) -> list[Text]:
    muted_s = resolve_style("muted", no_color=no_color)
    val_s = resolve_style(value_slot, no_color=no_color)
    prefix = f"{_KEY_INDENT}{key:<{_KEY_WIDTH}}  "
    avail = INSPECT_WIDTH - len(prefix)
    chunks = _wrap_cell_text(Text(value), avail) or [Text("")]
    out: list[Text] = []
    for idx, ch in enumerate(chunks):
        ln = Text()
        ln.append(prefix if idx == 0 else _CONT_INDENT, style=muted_s)
        ln.append(ch.plain, style=val_s)
        out.append(_clamp50(ln))
    return out


def _kv_parts(
    key: str,
    parts: list[tuple[str, str]],
    *,
    no_color: bool,
    sep: str = " · ",
) -> list[Text]:
    """Pack ``(text, slot)`` segments onto 50-cell key/value lines without mid-segment breaks when possible."""
    muted_s = resolve_style("muted", no_color=no_color)
    prefix = f"{_KEY_INDENT}{key:<{_KEY_WIDTH}}  "
    avail = INSPECT_WIDTH - len(prefix)
    lines: list[Text] = []
    cur = Text()
    cur.append(prefix, style=muted_s)
    cur_used = 0

    for seg_text, seg_slot in parts:
        seg_s = resolve_style(seg_slot, no_color=no_color)
        seg_w = cell_len(seg_text)
        sep_w = len(sep) if cur_used > 0 else 0
        if cur_used > 0 and cur_used + sep_w + seg_w > avail:
            lines.append(_clamp50(cur))
            cur = Text()
            cur.append(_CONT_INDENT, style=muted_s)
            cur_used = 0
            sep_w = 0
        if sep_w:
            cur.append(sep, style=muted_s)
            cur_used += sep_w
        if seg_w <= avail - cur_used:
            cur.append(seg_text, style=seg_s)
            cur_used += seg_w
        else:
            wrapped = _wrap_cell_text(Text(seg_text), max(8, avail - cur_used))
            for w_idx, w_part in enumerate(wrapped):
                if w_idx > 0:
                    lines.append(_clamp50(cur))
                    cur = Text()
                    cur.append(_CONT_INDENT, style=muted_s)
                    cur_used = 0
                cur.append(w_part.plain, style=seg_s)
                cur_used += cell_len(w_part.plain)
    if cur_used > 0 or not lines:
        lines.append(_clamp50(cur))
    return lines


def _health_word_and_slot(status: ServerStatus) -> tuple[str, str]:
    if status.is_connected is False:
        if status.error_message and "initializing" in status.error_message:
            return ("pending", "muted")
        return ("offline", "state.fail")
    if _has_transport_error(status) or status.error_message:
        return ("error", "state.fail")
    if status.protocol_era == "modern":
        if status.is_connected is True:
            return ("connected", "state.ok_tick")
        return ("idle", "muted")
    if status.ping_interval_seconds is not None:
        h = _get_health_state(status)
        slot_map = {
            "ok": "state.ok_tick",
            "connected": "state.ok_tick",
            "missed": "state.attention",
            "stale": "state.fail",
            "failed": "state.fail",
            "offline": "state.fail",
            "error": "state.fail",
            "pending": "muted",
            "disabled": "muted",
            "unknown": "muted",
        }
        label = "connected" if h.label == "ok" else h.label
        return (label, slot_map.get(h.label, "muted"))
    if status.is_connected is True:
        return ("connected", "state.ok_tick")
    return ("idle", "muted")


def _short_channel_name(label: str) -> str:
    low = label.lower()
    if low.startswith("listen"):
        return "listen"
    if low.startswith("get"):
        return "get"
    if low.startswith("post") and "sse" in low:
        return "post sse"
    if low.startswith("post") and "json" in low:
        return "post json"
    if low.startswith("post"):
        return "post"
    if low.startswith("stdio"):
        return "stdio"
    return low[:9]


def _short_dead_reason(entry: _ChannelSummaryEntry) -> str | None:
    ch = entry.channel
    if _channel_is_method_not_allowed(ch):
        return "405 not allowed"
    avail = (entry.availability or "").lower()
    if "no session" in avail:
        return "no session"
    if "legacy protocol" in avail:
        return "legacy protocol"
    if "not advertised" in avail:
        return "not advertised"
    if "not observed" in avail:
        return "not observed"
    if ch is None:
        return "not observed"
    st = strip_casefold(ch.state or "")
    if st in {"off", "disabled"}:
        return st
    return None


def _collect_attention_items(
    status: ServerStatus,
    *,
    template_expected: bool,
) -> list[tuple[bool, str, str]]:
    """Return ``(is_fail, tag, detail)`` items requiring operator attention."""
    items: list[tuple[bool, str, str]] = []
    if status.error_message:
        items.append((True, "error", status.error_message.strip()))

    for entry in _build_channel_entries(status):
        ch_err = _channel_error_entry(entry.label, entry.channel)
        if ch_err is not None:
            items.append((True, _short_channel_name(entry.label), ch_err.message))

    snap = status.transport_channels
    disc = snap.discovery if snap is not None else None
    if disc is not None and disc.state in {"legacy-fallback", "failed"}:
        det = disc.detail or "probe failed"
        if disc.state == "legacy-fallback":
            det = f"{det}; legacy fallback succeeded"
        items.append((disc.state == "failed", "discovery", det))

    if status.protocol_era != "modern" and (status.ping_interval_seconds or 0) > 0:
        misses = _compute_display_misses(status)
        max_m = status.ping_max_missed or 0
        if misses > 0:
            is_fail = bool(max_m and misses >= max_m)
            miss_txt = f"{misses}/{max_m} missed" if max_m else f"{misses} missed"
            if status.ping_last_fail_at is not None:
                miss_txt += f" · last fail {_format_relative_time(status.ping_last_fail_at)} ago"
            if status.ping_last_error:
                miss_txt += f" · {status.ping_last_error.strip()}"
            items.append((is_fail, "ping", miss_txt))

    if status.instructions_available:
        if status.instructions_enabled is False:
            items.append((True, "instructions", "disabled on server config"))
        elif not template_expected and not status.instructions_included:
            items.append(
                (
                    False,
                    "instructions",
                    "not in system prompt (add {{serverInstructions}})",
                )
            )

    if status.spoofing_enabled:
        items.append((False, "spoof", "client identity spoofing enabled"))

    if status.app_integration_config and status.app_integration_config.warnings:
        for warn_msg in status.app_integration_config.warnings:
            items.append((False, "ui", warn_msg.strip()))

    if status.mcp_events_subscriptions and status.mcp_events_subscriptions.last_error:
        items.append((True, "events", status.mcp_events_subscriptions.last_error.strip()))
    if status.mcp_tasks_summary and status.mcp_tasks_summary.last_error:
        items.append((True, "tasks", status.mcp_tasks_summary.last_error.strip()))

    return items


def _render_attention_section(
    items: list[tuple[bool, str, str]],
    *,
    sym: _ChannelSymbols,
    no_color: bool,
) -> list[Text]:
    if not items:
        return []
    lines: list[Text] = [_section_rule("attention", sym=sym, no_color=no_color)]
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    for is_fail, tag, msg in items:
        glyph = sym.cap_fail if is_fail else sym.cap_warn
        g_slot = "state.fail" if is_fail else "state.attention"
        g_style = resolve_style(g_slot, no_color=no_color)
        lead = f"  {glyph} {tag}  "
        avail = max(12, INSPECT_WIDTH - cell_len(lead))
        wrapped = _wrap_cell_text(Text(msg), avail) or [Text("")]
        first = Text()
        first.append(f"  {glyph} ", style=g_style)
        first.append(f"{tag}  ", style=g_style)
        first.append(wrapped[0].plain, style=g_style if is_fail else text_s)
        lines.append(_clamp50(first))
        for cont in wrapped[1:]:
            c_ln = Text()
            c_ln.append("    ", style=muted_s)
            rest_chunks = _wrap_cell_text(Text(cont.plain), INSPECT_WIDTH - 4)
            for rc in rest_chunks:
                r_ln = Text()
                r_ln.append("    ", style=muted_s)
                r_ln.append(rc.plain, style=g_style if is_fail else text_s)
                lines.append(_clamp50(r_ln))
    return lines


def _render_connection_section(
    server_name: str,
    status: ServerStatus,
    *,
    health_word: str,
    health_slot: str,
    sym: _ChannelSymbols,
    no_color: bool,
) -> list[Text]:
    lines: list[Text] = [_section_rule("connection", sym=sym, no_color=no_color)]

    srv_name = status.implementation_name or status.server_name or server_name
    srv_parts: list[tuple[str, str]] = [(srv_name, "strong")]
    if status.implementation_version:
        srv_parts.append((status.implementation_version, "text"))
    lines.extend(_kv_parts("server", srv_parts, no_color=no_color, sep=" "))

    if status.client_info_name or status.client_info_version or status.spoofing_enabled:
        cli_parts: list[tuple[str, str]] = []
        cli_label = " ".join(p for p in (status.client_info_name, status.client_info_version) if p)
        if cli_label:
            cli_parts.append((cli_label, "text"))
        if status.spoofing_enabled:
            cli_parts.append(("spoofed", "state.warn_dim"))
        if cli_parts:
            lines.extend(_kv_parts("client", cli_parts, no_color=no_color))

    proto_parts: list[tuple[str, str]] = [(status.protocol_version or "unknown", "text")]
    if status.protocol_era:
        era = (
            f"forced {status.protocol_era}"
            if status.protocol_mode == status.protocol_era
            else status.protocol_era
        )
        proto_parts.append((era, "muted"))
    if status.negotiation:
        proto_parts.append((status.negotiation, "muted"))
    lines.extend(_kv_parts("protocol", proto_parts, no_color=no_color))

    if status.protocol_era != "modern":
        if not status.session_id:
            lines.extend(
                _kv_wrapped("session", "none", no_color=no_color, value_slot="state.warn_dim")
            )
        elif status.session_id == "local":
            lines.extend(_kv_wrapped("session", "local", no_color=no_color, value_slot="role.peer"))
        else:
            short_sid = _truncate_middle(status.session_id, max_length=23, edge_length=10)
            lines.extend(
                _kv_wrapped("session", short_sid, no_color=no_color, value_slot="state.ok_tick")
            )

    health_parts: list[tuple[str, str]] = [(health_word, health_slot)]
    interval = status.ping_interval_seconds
    if status.protocol_era != "modern" and interval is not None:
        if interval <= 0:
            health_parts.append(("ping disabled", "muted"))
        else:
            health_parts.append((f"ping {interval}s", "muted"))
            misses = _compute_display_misses(status)
            max_m = status.ping_max_missed or 0
            m_str = f"{misses}/{max_m} missed" if max_m else f"{misses} missed"
            health_parts.append((m_str, "state.attention" if misses > 0 else "muted"))
            if status.ping_last_ok_at is not None:
                health_parts.append(
                    (f"last ok {_format_relative_time(status.ping_last_ok_at)}", "muted")
                )
            if status.ping_ok_count is not None or status.ping_fail_count is not None:
                health_parts.append(
                    (
                        f"{status.ping_ok_count or 0} ok / {status.ping_fail_count or 0} fail",
                        "muted",
                    )
                )

    stale_dur = format_compact_duration(status.staleness_seconds)
    shown_activity = False
    if stale_dur and not status.reconnect_count and len(health_parts) <= 2:
        health_parts.append((f"last activity {stale_dur} ago", "muted"))
        shown_activity = True
    lines.extend(_kv_parts("health", health_parts, no_color=no_color))

    if (stale_dur and not shown_activity) or status.reconnect_count > 0:
        act_parts: list[tuple[str, str]] = []
        if stale_dur:
            act_parts.append((f"last {stale_dur} ago", "muted"))
        if status.reconnect_count > 0:
            r_lbl = "reconnect" if status.reconnect_count == 1 else "reconnects"
            act_parts.append((f"{status.reconnect_count} {r_lbl}", "state.warn_dim"))
        lines.extend(_kv_parts("activity", act_parts, no_color=no_color))

    return lines


def _channel_arrow_and_slot(
    entry: _ChannelSummaryEntry,
    *,
    sym: _ChannelSymbols,
) -> tuple[str, str]:
    ch = entry.channel
    is_in = entry.arrow == "◀"
    is_out = entry.arrow == "▶"
    if not is_in and not is_out:
        has_act = bool(ch is not None and (ch.message_count > 0 or ch.request_count > 0))
        return (sym.stdio, "state.ok_tick" if has_act else "muted")

    solid = sym.in_solid if is_in else sym.out_solid
    hollow = sym.in_hollow if is_in else sym.out_hollow
    if ch is None or _channel_is_method_not_allowed(ch):
        return (hollow, "muted")
    st = strip_casefold(ch.state or "open")
    if st == "error":
        return (solid, "state.fail")
    if st in {"closed", "disabled", "idle", "off"}:
        return (hollow, "muted")
    if ch.request_count == 0 and ch.response_count == 0 and ch.notification_count == 0:
        return (solid, "text")
    return (solid, "state.ok_tick")


def _timeline_buckets_text(
    channel: ChannelSnapshot | None,
    *,
    is_stdio: bool,
    sym: _ChannelSymbols,
    no_color: bool,
    seen_kinds: set[str],
) -> Text:
    out = Text()
    raw = (
        list(channel.activity_buckets[-_TIMELINE_BUCKETS:])
        if channel and channel.activity_buckets
        else []
    )
    if len(raw) < _TIMELINE_BUCKETS:
        raw = ["none"] * (_TIMELINE_BUCKETS - len(raw)) + raw

    for bucket in raw:
        b = strip_casefold(bucket or "none")
        if b in ("none", "idle"):
            out.append(sym.idle, style=resolve_style("code.edge", no_color=no_color))
            seen_kinds.add("idle")
        elif b == "error":
            out.append(sym.err, style=resolve_style("state.fail", no_color=no_color))
            seen_kinds.add("error")
        elif b == "disabled":
            out.append(sym.disabled, style=resolve_style("muted", no_color=no_color))
            seen_kinds.add("disabled")
        elif b == "ping":
            out.append(sym.ping, style=resolve_style("mcp.ping", no_color=no_color))
            seen_kinds.add("ping")
        elif is_stdio:
            out.append(sym.stdio_act, style=resolve_style("state.ok_tick", no_color=no_color))
            seen_kinds.add("stdio_act")
        elif b == "request":
            out.append(sym.req, style=resolve_style("mcp.req", no_color=no_color))
            seen_kinds.add("req")
        elif b == "notification":
            out.append(sym.notif, style=resolve_style("mcp.notif", no_color=no_color))
            seen_kinds.add("notif")
        else:
            out.append(sym.resp, style=resolve_style("mcp.resp", no_color=no_color))
            seen_kinds.add("resp")
    return out


def _render_channels_section(
    status: ServerStatus,
    *,
    sym: _ChannelSymbols,
    no_color: bool,
) -> list[Text]:
    entries = _build_channel_entries(status)
    if not entries:
        return []

    transport_lbl = (status.transport or "channels").lower()
    is_stdio = len(entries) == 1 and entries[0].label == "STDIO"
    show_ping = not is_stdio and status.protocol_era != "modern"

    snap = status.transport_channels
    bucket_sec = (snap.activity_bucket_seconds if snap else None) or 30
    win_lbl = format_two_unit_duration(bucket_sec * _TIMELINE_BUCKETS)

    lines: list[Text] = [
        _section_rule(f"channels {sym.rule} {transport_lbl}", sym=sym, no_color=no_color)
    ]
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)

    # Scale row: 14-cell prefix ("<arrow> <11-char> "), 24-cell window ("12m ... now"), spacious counters
    scale = Text()
    scale.append(" " * 14, style=muted_s)
    pad_mid = max(1, _TIMELINE_BUCKETS - len(win_lbl) - 3)
    scale_span = f"{win_lbl}{' ' * pad_mid}now"[:_TIMELINE_BUCKETS]
    scale.append(f"{scale_span:<{_TIMELINE_BUCKETS}}", style=muted_s)
    if is_stdio:
        scale.append("   messages", style=muted_s)
    elif show_ping:
        scale.append("   req   resp  notif   ping", style=muted_s)
    else:
        scale.append("    req    resp   notif", style=muted_s)
    lines.append(_clamp50(scale))

    seen_kinds: set[str] = set()
    has_any_buckets = any(bool(e.channel and e.channel.activity_buckets) for e in entries)

    for entry in entries:
        row = Text()
        arrow_ch, arrow_slot = _channel_arrow_and_slot(entry, sym=sym)
        short_lbl = _short_channel_name(entry.label)
        dead_reason = _short_dead_reason(entry)
        lbl_slot = (
            "muted" if dead_reason else ("state.fail" if arrow_slot == "state.fail" else "text")
        )

        row.append(arrow_ch, style=resolve_style(arrow_slot, no_color=no_color))
        row.append(f" {short_lbl:<11} ", style=resolve_style(lbl_slot, no_color=no_color))
        row.append_text(
            _timeline_buckets_text(
                entry.channel,
                is_stdio=is_stdio,
                sym=sym,
                no_color=no_color,
                seen_kinds=seen_kinds,
            )
        )

        if dead_reason is not None:
            row.append(f"   {dead_reason}", style=muted_s)
        elif is_stdio:
            cnt = entry.channel.message_count if entry.channel else 0
            c_str = _compact_count(cnt) if cnt > 0 else "-"
            row.append(f"   {c_str:>8}", style=text_s if cnt > 0 else muted_s)
        elif show_ping:
            ch = entry.channel
            rq = _compact_count(ch.request_count) if ch else "0"
            rs = _compact_count(ch.response_count) if ch else "0"
            nt = _compact_count(ch.notification_count) if ch else "0"
            pg = _compact_count(ch.ping_count) if (ch and ch.ping_count) else "-"
            row.append(f"  {rq:>4}   {rs:>4}   {nt:>4}  ", style=text_s)
            row.append(f"{pg:>5}", style=text_s if pg != "-" else muted_s)
        else:
            ch = entry.channel
            rq = _compact_count(ch.request_count) if ch else "0"
            rs = _compact_count(ch.response_count) if ch else "0"
            nt = _compact_count(ch.notification_count) if ch else "0"
            row.append(f"  {rq:>5}   {rs:>5}   {nt:>5}", style=text_s)
        lines.append(_clamp50(row))

    if has_any_buckets:
        legend = Text("  ", style=muted_s)
        if is_stdio:
            legend_items: list[tuple[str, str, str]] = [
                (sym.stdio_act, "state.ok_tick", "activity"),
                (sym.idle, "code.edge", "idle"),
            ]
        else:
            legend_items = [
                (sym.req, "mcp.req", "req"),
                (sym.resp, "mcp.resp", "resp"),
                (sym.notif, "mcp.notif", "notif"),
            ]
            if show_ping and "ping" in seen_kinds:
                legend_items.append((sym.ping, "mcp.ping", "ping"))
            if "error" in seen_kinds:
                legend_items.append((sym.err, "state.fail", "err"))
            legend_items.append((sym.idle, "code.edge", "idle"))
        for idx, (lg_sym, lg_slot, lg_name) in enumerate(legend_items):
            if idx > 0:
                legend.append("  ", style=muted_s)
            legend.append(lg_sym, style=resolve_style(lg_slot, no_color=no_color))
            legend.append(f" {lg_name}", style=muted_s)
        lines.append(_clamp50(legend))

    # Evidence callouts directly below the channels table (wrapped cleanly to 50 cells)
    callout_items: list[tuple[bool, str, str]] = []
    for entry in entries:
        ch_err = _channel_error_entry(entry.label, entry.channel)
        if ch_err is not None:
            callout_items.append((True, _short_channel_name(entry.label), ch_err.message))
    disc = snap.discovery if snap is not None else None
    if disc is not None and disc.state in {"legacy-fallback", "failed"}:
        det = disc.detail or "probe failed"
        if disc.state == "legacy-fallback":
            det = f"{det}; legacy fallback"
        callout_items.append((disc.state == "failed", "discovery", det))
    if callout_items:
        lines.extend(_render_attention_section(callout_items, sym=sym, no_color=no_color)[1:])

    return lines


def _render_activity_section(
    server_name: str,
    status: ServerStatus,
    *,
    sym: _ChannelSymbols,
    no_color: bool,
) -> list[Text]:
    body: list[Text] = []
    total_calls = sum(status.call_counts.values()) if status.call_counts else 0
    call_parts: list[tuple[str, str]] = [(str(total_calls), "text" if total_calls else "muted")]
    if status.call_counts:
        ordered = sorted(status.call_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        for method_name, count in ordered:
            call_parts.append((f"{method_name} {count}", "muted"))
    body.extend(_kv_parts("calls", call_parts, no_color=no_color))

    ev = status.mcp_events_subscriptions
    if ev is not None and ev.has_subscriptions:
        ev_parts: list[tuple[str, str]] = []
        if ev.active_count > 0:
            modes: list[str] = []
            if ev.active_push_count:
                modes.append(f"{ev.active_push_count} push")
            if ev.active_poll_count:
                modes.append(f"{ev.active_poll_count} poll")
            mode_sfx = f" ({', '.join(modes)})" if modes else ""
            ev_parts.append((f"{ev.active_count} active{mode_sfx}", "state.ok_tick"))
        else:
            ev_parts.append(("0 active", "muted"))

        if ev.active_push_count > 0:
            if ev.open_push_streams == ev.active_push_count:
                p_lbl = (
                    "push stream open"
                    if ev.active_push_count == 1
                    else f"{ev.open_push_streams} push open"
                )
                ev_parts.append((p_lbl, "state.ok_tick"))
            elif ev.open_push_streams == 0:
                ev_parts.append(("push stream reconnecting", "state.attention"))
            else:
                ev_parts.append(
                    (
                        f"push {ev.open_push_streams}/{ev.active_push_count} open ({ev.reconnecting_push_count} reconn)",
                        "state.attention",
                    )
                )
        ev_parts.append(
            (f"delivered {ev.delivered_count}", "text" if ev.delivered_count else "muted")
        )
        ev_parts.append(
            (f"queued {ev.queued_count}", "state.attention" if ev.queued_count > 0 else "muted")
        )
        if ev.completed_count > 0:
            ev_parts.append((f"completed {ev.completed_count}", "muted"))
        if ev.terminated_count > 0:
            ev_parts.append((f"terminated {ev.terminated_count}", "state.fail"))
        body.extend(_kv_parts("events", ev_parts, no_color=no_color))
    elif status.mcp_events_enabled:
        body.extend(
            _kv_parts(
                "events",
                [("available", "state.ok_tick"), (f"/events list {server_name}", "role.peer")],
                no_color=no_color,
            )
        )

    tk = status.mcp_tasks_summary
    if tk is not None and tk.has_tasks:
        tk_parts: list[tuple[str, str]] = []
        if tk.active_count > 0:
            sub: list[str] = []
            if tk.working_count:
                sub.append(f"{tk.working_count} working")
            if tk.input_required_count:
                sub.append(f"{tk.input_required_count} input_required")
            tk_parts.append((f"{tk.active_count} active ({', '.join(sub)})", "state.ok_tick"))
        else:
            tk_parts.append(("0 active", "muted"))
        if tk.completed_count > 0:
            tk_parts.append((f"completed {tk.completed_count}", "muted"))
        if tk.failed_count > 0:
            tk_parts.append((f"failed {tk.failed_count}", "state.fail"))
        if tk.cancelled_count > 0:
            tk_parts.append((f"cancelled {tk.cancelled_count}", "state.warn_dim"))
        if tk.expired_count > 0:
            tk_parts.append((f"expired {tk.expired_count}", "state.fail"))
        tk_parts.append(
            (f"queued {tk.queued_count}", "state.attention" if tk.queued_count > 0 else "muted")
        )
        body.extend(_kv_parts("tasks", tk_parts, no_color=no_color))
    elif status.mcp_tasks_enabled:
        body.extend(
            _kv_parts(
                "tasks",
                [("available", "state.ok_tick"), ("/tasks", "role.peer")],
                no_color=no_color,
            )
        )

    if status.mcp_skills_enabled:
        body.extend(
            _kv_parts(
                "skills",
                [("available", "state.ok_tick"), (f"/skills registry {server_name}", "role.peer")],
                no_color=no_color,
            )
        )

    return [_section_rule("activity", sym=sym, no_color=no_color), *body]


def _build_capability_groups(
    status: ServerStatus,
    *,
    template_expected: bool,
) -> tuple[list[_CapEntry], list[_CapEntry]]:
    sc = status.server_capabilities
    tools = sc.tools if sc else None
    prompts = sc.prompts if sc else None
    resources = sc.resources if sc else None
    logging_cap = sc.logging if sc else None
    completions_cap = sc.completions if sc else None
    experimental_cap = sc.experimental if sc else None

    res_quals: list[str] = []
    if resources:
        if resources.subscribe:
            res_quals.append("subscribe")
        if resources.list_changed:
            res_quals.append("listChanged")

    instr_state_raw = _instruction_capability_state(status, template_expected=template_expected)
    if not status.instructions_available:
        instr_entry = _CapEntry("instructions", "off")
    elif instr_state_raw == "red":
        instr_entry = _CapEntry("instructions", "fail", "disabled", warn_qualifier=True)
    elif instr_state_raw == "warn":
        instr_entry = _CapEntry("instructions", "warn", "not in system prompt", warn_qualifier=True)
    else:
        instr_entry = _CapEntry("instructions", "on", "in system prompt")

    ev = status.mcp_events_subscriptions
    ev_on = bool(status.mcp_events_enabled or (ev is not None and ev.has_subscriptions))
    ev_qual = f"{ev.active_count} active" if (ev is not None and ev.active_count > 0) else ""

    tk = status.mcp_tasks_summary
    tk_on = bool(status.mcp_tasks_enabled or (tk is not None and tk.has_tasks))
    tk_qual = f"{tk.active_count} active" if (tk is not None and tk.active_count > 0) else ""

    ui_state_raw = _app_integration_capability_state(status)
    app_cfg = status.app_integration_config
    if ui_state_raw == "warn" and app_cfg is not None:
        w_n = len(app_cfg.warnings)
        ui_entry = _CapEntry(
            "ui", "warn", f"{w_n} warning{'s' if w_n != 1 else ''}", warn_qualifier=True
        )
    elif ui_state_raw:
        r_n = len(app_cfg.resources) if app_cfg else 0
        ui_entry = _CapEntry("ui", "on", f"{r_n} resource{'s' if r_n != 1 else ''}" if r_n else "")
    else:
        ui_entry = _CapEntry("ui", "off")

    server_caps = [
        _CapEntry(
            "tools",
            "on" if tools else "off",
            "listChanged" if (tools and tools.list_changed) else "",
        ),
        _CapEntry(
            "prompts",
            "on" if prompts else "off",
            "listChanged" if (prompts and prompts.list_changed) else "",
        ),
        _CapEntry("resources", "on" if resources else "off", " · ".join(res_quals)),
        _CapEntry("logging", "on" if logging_cap else "off"),
        _CapEntry("completions", "on" if completions_cap else "off"),
        _CapEntry("experimental", "on" if experimental_cap else "off"),
        instr_entry,
        _CapEntry("skills", "on" if status.mcp_skills_enabled else "off"),
        _CapEntry("events", "on" if ev_on else "off", ev_qual),
        _CapEntry("tasks", "on" if tk_on else "off", tk_qual),
        ui_entry,
    ]

    el_mode = strip_casefold(status.elicitation_mode or "")
    if not el_mode or el_mode == "none":
        el_entry = _CapEntry("elicitation", "off")
    elif el_mode == "auto-cancel":
        el_entry = _CapEntry("elicitation", "cancel", "auto-cancel", warn_qualifier=True)
    else:
        el_entry = _CapEntry("elicitation", "on", status.elicitation_mode or el_mode)

    sa_mode = strip_casefold(status.sampling_mode or "")
    if sa_mode in {"auto", "configured"}:
        sa_entry = _CapEntry("sampling", "on", sa_mode)
    else:
        sa_entry = _CapEntry("sampling", "off")

    host_caps = [
        _CapEntry(
            "roots",
            "on" if status.roots_configured else "off",
            str(status.roots_count or 0) if status.roots_configured else "",
        ),
        el_entry,
        sa_entry,
        _CapEntry(
            "spoof",
            "warn" if status.spoofing_enabled else "off",
            "client identity spoofed" if status.spoofing_enabled else "",
            warn_qualifier=bool(status.spoofing_enabled),
        ),
    ]
    return server_caps, host_caps


def _render_cap_group(
    group_label: str,
    entries: list[_CapEntry],
    *,
    sym: _ChannelSymbols,
    no_color: bool,
) -> list[Text]:
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    active = [e for e in entries if e.state != "off"]
    inactive = [e.name for e in entries if e.state == "off"]

    glyph_map: dict[str, tuple[str, str]] = {
        "on": (sym.cap_on, "state.ok_tick"),
        "warn": (sym.cap_warn, "state.attention"),
        "fail": (sym.cap_fail, "state.fail"),
        "cancel": (sym.cap_cancel, "state.fail_dim"),
    }

    lines: list[Text] = []
    prefix_first = f"  {group_label:<6}  "
    prefix_cont = " " * 10

    for idx, entry in enumerate(active):
        ln = Text()
        ln.append(prefix_first if idx == 0 else prefix_cont, style=muted_s)
        gl, gl_slot = glyph_map[entry.state]
        ln.append(f"{gl} ", style=resolve_style(gl_slot, no_color=no_color))
        ln.append(f"{entry.name:<13} ", style=text_s)
        if entry.qualifier:
            q_slot = "state.warn_dim" if entry.warn_qualifier else "muted"
            ln.append(entry.qualifier, style=resolve_style(q_slot, no_color=no_color))
        lines.append(_clamp50(ln))

    if inactive:
        off_str = " · ".join(inactive)
        avail = INSPECT_WIDTH - len(prefix_cont) - 2
        chunks = _wrap_cell_text(Text(off_str), avail) or [Text("")]
        for c_idx, ch in enumerate(chunks):
            ln = Text()
            use_first = not active and c_idx == 0
            ln.append(prefix_first if use_first else prefix_cont, style=muted_s)
            if c_idx == 0:
                ln.append(f"{sym.cap_off} {ch.plain}", style=muted_s)
            else:
                ln.append(f"  {ch.plain}", style=muted_s)
            lines.append(_clamp50(ln))

    return lines


def _render_capabilities_section(
    status: ServerStatus,
    *,
    template_expected: bool,
    sym: _ChannelSymbols,
    no_color: bool,
) -> list[Text]:
    srv_caps, host_caps = _build_capability_groups(status, template_expected=template_expected)
    lines: list[Text] = [_section_rule("capabilities", sym=sym, no_color=no_color)]
    lines.extend(_render_cap_group("server", srv_caps, sym=sym, no_color=no_color))
    lines.extend(_render_cap_group("host", host_caps, sym=sym, no_color=no_color))
    return lines


def build_mcp_inspection(
    server_name: str,
    status: ServerStatus,
    *,
    template_expected: bool = False,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> McpInspection:
    """Build a complete, strict 50-cell ``McpInspection`` for ``status``."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    sym = _channel_symbols(g)

    health_word, health_slot = _health_word_and_slot(status)
    attention_items = _collect_attention_items(status, template_expected=template_expected)
    is_failed = (
        status.is_connected is False
        or bool(status.error_message)
        or health_word in {"offline", "error", "stale", "failed"}
    )

    first_issue = ""
    if attention_items:
        _, tag, _ = attention_items[0]
        if tag == "ping":
            first_issue = "missed ping"
        elif tag == "instructions":
            first_issue = "instr warning"
        elif tag == "discovery":
            first_issue = "legacy fallback"
        else:
            first_issue = f"{tag} issue" if tag not in {"error"} else health_word

    sections: list[list[Text]] = []
    att_lines = _render_attention_section(attention_items, sym=sym, no_color=is_no_color)
    if att_lines:
        sections.append(att_lines)

    sections.append(
        _render_connection_section(
            server_name,
            status,
            health_word=health_word,
            health_slot=health_slot,
            sym=sym,
            no_color=is_no_color,
        )
    )

    ch_lines = _render_channels_section(status, sym=sym, no_color=is_no_color)
    if ch_lines:
        sections.append(ch_lines)

    sections.append(_render_activity_section(server_name, status, sym=sym, no_color=is_no_color))
    sections.append(
        _render_capabilities_section(
            status,
            template_expected=template_expected,
            sym=sym,
            no_color=is_no_color,
        )
    )

    all_lines: list[Text] = []
    anchors: list[int] = []
    for s_idx, sec in enumerate(sections):
        if s_idx > 0:
            all_lines.append(Text(""))
        anchors.append(len(all_lines))
        all_lines.extend(sec)

    transport = status.transport or "stdio"
    meta_parts = [transport]
    if status.protocol_era:
        meta_parts.append(status.protocol_era)
    meta_parts.append(health_word)

    return McpInspection(
        title=server_name,
        meta=" · ".join(meta_parts),
        lines=tuple(all_lines),
        anchors=tuple(anchors),
        health=health_word,
        health_slot=health_slot,
        attention_count=len(attention_items),
        first_issue=first_issue,
        failed=is_failed,
    )


def render_mcp_report_text(
    statuses: Mapping[str, ServerStatus],
    *,
    template_expected: bool = False,
    only: str | None = None,
    glyphs: GlyphSet | None = None,
) -> str:
    """Render plain chrome-free technical diagnostics for ``Ctrl+Y`` copy, ``p`` print, or fallback."""
    g = glyphs or resolve_glyph_set()
    sym = _channel_symbols(g)
    items = (
        [(only, statuses[only])]
        if only is not None and only in statuses
        else sorted(statuses.items())
    )
    if not items:
        return "No MCP status available"

    blocks: list[str] = []
    for srv_name, st in items:
        insp = build_mcp_inspection(
            srv_name,
            st,
            template_expected=template_expected,
            glyphs=g,
            no_color=True,
        )
        hdr = f"{sym.rule * 2} {insp.title} {sym.rule * 2} {insp.meta}"
        body = "\n".join(ln.plain.rstrip() for ln in insp.lines)
        blocks.append(f"{hdr}\n{body}")
    return "\n\n".join(blocks)


__all__ = [
    "INSPECT_WIDTH",
    "McpInspection",
    "build_mcp_inspection",
    "render_mcp_report_text",
    "template_expects_server_instructions",
]
