"""Refreshed technical inspector and diagnostics report for `/mcp` in `--live`."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from time import monotonic
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len
from rich.text import Text

from fast_agent.mcp.skills_extension import server_supports_directory_read
from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.mcp_auth import auth_parts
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
    format_mcp_activity,
)
from fast_agent.utils.count_display import format_count
from fast_agent.utils.text import strip_casefold
from fast_agent.utils.time import format_compact_duration, format_two_unit_duration

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from rich.style import Style

    from fast_agent.mcp.aggregator_status import ServerStatus
    from fast_agent.mcp.transport_tracking import ChannelSnapshot, TransportSnapshot
    from fast_agent.tools.tool_surface import ToolContextCounts
    from fast_agent.ui.mcp_display import _ChannelSummaryEntry


INSPECT_WIDTH = 70
_TIMELINE_BUCKETS = 24
_KEY_INDENT = "  "
_KEY_WIDTH = 10
_CONT_INDENT = " " * 14
_COLUMN_GAP = "    "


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
    cap_warn="▲",
    cap_fail="✗",
    cap_cancel="▲",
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
    cap_warn="!",
    cap_fail="x",
    cap_cancel="!",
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
    """Pre-rendered technical inspector for one MCP server."""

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


def _single_unit_age(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    ts = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    secs = max(0.0, (datetime.now(timezone.utc) - ts).total_seconds())
    if secs < 1.0:
        return "<1s"
    if secs < 60.0:
        return f"{int(secs)}s"
    if secs < 3600.0:
        return f"{int(secs // 60)}m"
    if secs < 86400.0:
        return f"{int(secs // 3600)}h"
    return f"{int(secs // 86400)}d"


def _clamp_w(line: Text, col_width: int = INSPECT_WIDTH) -> Text:
    if cell_len(line.plain) <= col_width:
        return line
    return truncate_text_cells(line, col_width)


def _section_rule(
    title: str,
    *,
    sym: _ChannelSymbols,
    no_color: bool,
    col_width: int = INSPECT_WIDTH,
) -> Text:
    muted_s = resolve_style("muted", no_color=no_color)
    edge_s = resolve_style("code.edge", no_color=no_color)
    line = Text()
    line.append(f"{title} ", style=muted_s)
    rem = max(1, col_width - cell_len(line.plain))
    line.append(sym.rule * rem, style=edge_s)
    return _clamp_w(line, col_width)


def _kv_wrapped(
    key: str,
    value: str,
    *,
    no_color: bool,
    value_slot: str = "text",
    col_width: int = INSPECT_WIDTH,
) -> list[Text]:
    muted_s = resolve_style("muted", no_color=no_color)
    val_s = resolve_style(value_slot, no_color=no_color)
    prefix = f"{_KEY_INDENT}{key:<{_KEY_WIDTH}}  "
    avail = max(12, col_width - len(prefix))
    chunks = _wrap_cell_text(Text(value), avail) or [Text("")]
    out: list[Text] = []
    for idx, ch in enumerate(chunks):
        ln = Text()
        ln.append(prefix if idx == 0 else _CONT_INDENT, style=muted_s)
        ln.append(ch.plain, style=val_s)
        out.append(_clamp_w(ln, col_width))
    return out


def _kv_parts(
    key: str,
    parts: list[tuple[str, str]],
    *,
    no_color: bool,
    sep: str = " · ",
    col_width: int = INSPECT_WIDTH,
) -> list[Text]:
    """Pack ``(text, slot)`` segments onto key/value lines without mid-segment breaks when possible."""
    muted_s = resolve_style("muted", no_color=no_color)
    prefix = f"{_KEY_INDENT}{key:<{_KEY_WIDTH}}  "
    avail = max(12, col_width - len(prefix))
    lines: list[Text] = []
    cur = Text()
    cur.append(prefix, style=muted_s)
    cur_used = 0

    for seg_text, seg_slot in parts:
        seg_s = resolve_style(seg_slot, no_color=no_color)
        seg_w = cell_len(seg_text)
        sep_w = len(sep) if cur_used > 0 else 0
        if cur_used > 0 and cur_used + sep_w + seg_w > avail:
            lines.append(_clamp_w(cur, col_width))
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
                    lines.append(_clamp_w(cur, col_width))
                    cur = Text()
                    cur.append(_CONT_INDENT, style=muted_s)
                    cur_used = 0
                cur.append(w_part.plain, style=seg_s)
                cur_used += cell_len(w_part.plain)
    if cur_used > 0 or not lines:
        lines.append(_clamp_w(cur, col_width))
    return lines


def _health_word_and_slot(status: ServerStatus) -> tuple[str, str]:
    if status.startup_failure:
        return ("failed", "state.fail")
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
    include_spoof: bool = True,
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

    if include_spoof and status.spoofing_enabled:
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
    col_width: int = INSPECT_WIDTH,
) -> list[Text]:
    if not items:
        return []
    lines: list[Text] = [
        _section_rule("attention", sym=sym, no_color=no_color, col_width=col_width)
    ]
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    tag_w = max(8, min(12, max(len(t) for _, t, _ in items))) if col_width > INSPECT_WIDTH else 0
    for is_fail, tag, msg in items:
        glyph = sym.cap_fail if is_fail else sym.cap_warn
        g_slot = "state.critical" if is_fail else "role.system"
        msg_slot = "state.fail" if is_fail else "text"
        g_style = resolve_style(g_slot, no_color=no_color)
        msg_style = resolve_style(msg_slot, no_color=no_color)
        tag_fmt = f"{tag:<{tag_w}}" if tag_w else tag
        lead = f"  {glyph} {tag_fmt}  "
        lead_w = cell_len(lead)
        avail = max(12, col_width - lead_w)
        wrapped = _wrap_cell_text(Text(msg), avail) or [Text("")]
        first = Text()
        first.append(f"  {glyph} ", style=g_style)
        first.append(f"{tag_fmt}  ", style=g_style)
        first.append(wrapped[0].plain, style=msg_style)
        lines.append(_clamp_w(first, col_width))
        cont_pad = " " * (lead_w if col_width > INSPECT_WIDTH else 4)
        for cont in wrapped[1:]:
            rest_chunks = _wrap_cell_text(Text(cont.plain), max(12, col_width - len(cont_pad)))
            for rc in rest_chunks:
                r_ln = Text()
                r_ln.append(cont_pad, style=muted_s)
                r_ln.append(rc.plain, style=msg_style if is_fail else text_s)
                lines.append(_clamp_w(r_ln, col_width))
    return lines


def _cache_lines(
    status: ServerStatus, *, no_color: bool, col_width: int, detailed: bool = False
) -> list[Text]:
    cache = status.tool_cache
    if cache is None:
        if not status.tool_cache_mode:
            return []
        return _kv_wrapped("cache", status.tool_cache_mode, no_color=no_color, col_width=col_width)

    now = monotonic()
    policy = [cache.policy]
    if not detailed and status.tool_cache_mode == "bypass":
        policy.append("bypass")
    if cache.scope:
        policy.append(cache.scope)
    lifetime = ["none" if cache.ttl_ms is None else f"{cache.ttl_ms}ms"]
    if cache.invalidated:
        lifetime.append("invalidated")
    elif cache.expires_at is not None:
        remaining = cache.expires_at - now
        lifetime.append(
            f"expires in {format_compact_duration(remaining)}" if remaining > 0 else "expired"
        )

    catalog = [format_count(cache.tool_count, "tool") + (" (partial)" if cache.partial else "")]
    if cache.fetched_at is not None:
        catalog.append(f"age {format_compact_duration(max(0, now - cache.fetched_at))}")
    reuse = [
        format_count(cache.model_reuses, "model reuse"),
        format_count(cache.refreshes, "refresh", "refreshes"),
    ]
    lines: list[Text] = []
    for key, values in (
        ("policy" if detailed else "cache", policy),
        ("ttlMs", lifetime),
        ("catalog", catalog),
        ("reuse", reuse),
    ):
        lines.extend(
            _kv_parts(
                key,
                [(value, "text" if i == 0 else "muted") for i, value in enumerate(values)],
                no_color=no_color,
                col_width=col_width,
            )
        )
    if cache.last_decision:
        lines.extend(
            _kv_wrapped("decision", cache.last_decision, no_color=no_color, col_width=col_width)
        )
    return lines


def _tag_lines(status: ServerStatus, *, no_color: bool, col_width: int) -> list[Text]:
    cache = status.tool_cache
    if cache is None:
        return []
    return _kv_parts(
        "tool tags",
        [
            (f"{cache.tagged_tools}/{cache.tool_count} tools", "text"),
            (format_count(cache.tagged_calls, "tagged call"), "muted"),
            (
                format_count(cache.stale_rejections, "rejection"),
                "state.warn_dim" if cache.stale_rejections else "muted",
            ),
            (
                format_count(cache.stale_signals, "stale signal"),
                "state.warn_dim" if cache.stale_signals else "muted",
            ),
        ],
        no_color=no_color,
        col_width=col_width,
    )


def _render_cache_view(
    status: ServerStatus,
    context: ToolContextCounts | None,
    *,
    sym: _ChannelSymbols,
    no_color: bool,
    col_width: int,
) -> tuple[Text, ...]:
    cache = status.tool_cache
    if cache is None:
        return (Text("No local tool catalog"),)

    lines: list[Text] = []

    def section(title: str) -> None:
        if lines:
            lines.append(Text(""))
        lines.append(_section_rule(title, sym=sym, no_color=no_color, col_width=col_width))

    def row(label: str, value: str | int) -> None:
        lines.extend(_kv_wrapped(label, str(value), no_color=no_color, col_width=col_width))

    section("Tool catalog")
    if status.tool_cache_mode:
        row("mode", status.tool_cache_mode)
    lines.extend(_cache_lines(status, no_color=no_color, col_width=col_width, detailed=True))
    persistence = {True: "stored on disk", False: "not on disk", None: "unknown"}
    row("disk entry", persistence[cache.persisted])

    section("Model context")
    if context is None:
        row("tools", "unavailable")
    else:
        row("current", context.current)
        row("changed", context.changed)
        row("unseen", context.unseen)
        if context.upfront:
            row("upfront", context.upfront)

    section("Tag activity")
    row("tagged", f"{cache.tagged_tools}/{cache.tool_count} tools")
    row("pinned", format_count(cache.tagged_calls, "call"))
    row("accepted", format_count(cache.stale_signals, "stale signal"))
    row("rejected", cache.stale_rejections)
    return tuple(lines)


def _render_connection_section(
    server_name: str,
    status: ServerStatus,
    *,
    health_word: str,
    health_slot: str,
    sym: _ChannelSymbols,
    no_color: bool,
    col_width: int = INSPECT_WIDTH,
) -> list[Text]:
    lines: list[Text] = [
        _section_rule("connection", sym=sym, no_color=no_color, col_width=col_width)
    ]

    srv_name = status.implementation_name or status.server_name or server_name
    srv_label = (
        f"{srv_name} {status.implementation_version}" if status.implementation_version else srv_name
    )
    lines.extend(
        _kv_wrapped(
            "server", srv_label, no_color=no_color, value_slot="strong", col_width=col_width
        )
    )

    if status.client_info_name or status.spoofing_enabled:
        cli_parts: list[tuple[str, str]] = []
        cli_label = " ".join(p for p in (status.client_info_name, status.client_info_version) if p)
        if cli_label:
            cli_parts.append((cli_label, "text"))
        if status.spoofing_enabled:
            cli_parts.append(("spoofed", "state.warn_dim"))
        if cli_parts:
            lines.extend(_kv_parts("client", cli_parts, no_color=no_color, col_width=col_width))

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
    lines.extend(_kv_parts("protocol", proto_parts, no_color=no_color, col_width=col_width))

    if status.protocol_era != "modern":
        if not status.session_id:
            lines.extend(
                _kv_wrapped(
                    "session",
                    "none",
                    no_color=no_color,
                    value_slot="state.warn_dim",
                    col_width=col_width,
                )
            )
        elif status.session_id == "local":
            lines.extend(
                _kv_wrapped(
                    "session",
                    "local",
                    no_color=no_color,
                    value_slot="role.peer",
                    col_width=col_width,
                )
            )
        else:
            short_sid = _truncate_middle(status.session_id, max_length=23, edge_length=10)
            lines.extend(
                _kv_wrapped(
                    "session",
                    short_sid,
                    no_color=no_color,
                    value_slot="state.ok_tick",
                    col_width=col_width,
                )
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
    lines.extend(_kv_parts("health", health_parts, no_color=no_color, col_width=col_width))

    if (stale_dur and not shown_activity) or status.reconnect_count > 0:
        act_parts: list[tuple[str, str]] = []
        if stale_dur:
            act_parts.append((f"last {stale_dur} ago", "muted"))
        if status.reconnect_count > 0:
            r_lbl = "reconnect" if status.reconnect_count == 1 else "reconnects"
            act_parts.append((f"{status.reconnect_count} {r_lbl}", "state.warn_dim"))
        lines.extend(_kv_parts("activity", act_parts, no_color=no_color, col_width=col_width))

    lines.extend(_cache_lines(status, no_color=no_color, col_width=col_width))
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
    bucket_count: int = _TIMELINE_BUCKETS,
) -> Text:
    out = Text()
    raw = (
        list(channel.activity_buckets[-bucket_count:])
        if channel and channel.activity_buckets
        else []
    )
    if len(raw) < bucket_count:
        raw = ["none"] * (bucket_count - len(raw)) + raw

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


def _append_channel_legend_and_callouts(
    lines: list[Text],
    *,
    entries: Sequence[_ChannelSummaryEntry],
    snap: TransportSnapshot | None,
    has_any_buckets: bool,
    is_stdio: bool,
    show_ping: bool,
    seen_kinds: set[str],
    sym: _ChannelSymbols,
    muted_s: Style,
    no_color: bool,
    col_width: int,
    show_direction_hint: bool = False,
    blank_before_callouts: bool = True,
) -> None:
    if has_any_buckets:
        legend = Text()
        legend.append("  ", style=muted_s)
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
                legend_items.append((sym.err, "state.critical", "err"))
            legend_items.append((sym.idle, "code.edge", "idle"))
        for idx, (lg_sym, lg_slot, lg_name) in enumerate(legend_items):
            if idx > 0:
                legend.append("  ", style=muted_s)
            legend.append(lg_sym, style=resolve_style(lg_slot, no_color=no_color))
            legend.append(f" {lg_name}", style=muted_s)
        if show_direction_hint and not is_stdio:
            legend.append(
                f"    {sym.in_solid} in  {sym.out_solid} out  {sym.in_hollow}/{sym.out_hollow} inactive",
                style=muted_s,
            )
        lines.append(_clamp_w(legend, col_width))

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
        if blank_before_callouts:
            lines.append(Text(""))
        lines.extend(
            _render_attention_section(
                callout_items, sym=sym, no_color=no_color, col_width=col_width
            )[1:]
        )


def _render_channels_section(
    status: ServerStatus,
    *,
    sym: _ChannelSymbols,
    no_color: bool,
    col_width: int = INSPECT_WIDTH,
) -> list[Text]:
    entries = _build_channel_entries(status)
    if not entries:
        return []

    transport_lbl = (status.transport or "channels").lower()
    is_stdio = len(entries) == 1 and entries[0].label == "STDIO"
    show_ping = not is_stdio and status.protocol_era != "modern"

    snap = status.transport_channels
    raw_max = (snap.activity_bucket_count if snap and snap.activity_bucket_count else None) or (
        _TIMELINE_BUCKETS if col_width <= INSPECT_WIDTH else 20
    )
    if col_width >= 60:
        bucket_count = (
            _TIMELINE_BUCKETS
            if col_width <= INSPECT_WIDTH
            else min(_TIMELINE_BUCKETS, max(8, raw_max))
        )
        lbl_w = 11
    elif col_width >= 50:
        bucket_count = min(16, max(8, raw_max))
        lbl_w = 9
    else:
        bucket_count = min(10, max(8, raw_max))
        lbl_w = 9
    prefix_w = lbl_w + 3

    bucket_sec = (snap.activity_bucket_seconds if snap else None) or 30
    win_lbl = format_two_unit_duration(bucket_sec * bucket_count)

    lines: list[Text] = [
        _section_rule(
            f"channels {sym.rule} {transport_lbl}",
            sym=sym,
            no_color=no_color,
            col_width=col_width,
        )
    ]
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)

    scale = Text()
    scale.append(" " * prefix_w, style=muted_s)
    pad_mid = max(1, bucket_count - len(win_lbl) - 3)
    scale_span = f"{win_lbl}{' ' * pad_mid}now"[:bucket_count]
    scale.append(f"{scale_span:<{bucket_count}}", style=muted_s)
    if is_stdio:
        scale.append("   messages" if col_width >= 50 else "  messages", style=muted_s)
    elif show_ping:
        if col_width >= 65:
            scale.append("   req   resp  notif   ping", style=muted_s)
        elif col_width >= 50:
            scale.append("  req  resp notif  ping", style=muted_s)
        else:
            scale.append(" req resp ntf png", style=muted_s)
    else:
        if col_width >= 60:
            scale.append("    req    resp   notif", style=muted_s)
        elif col_width >= 50:
            scale.append("   req   resp  notif", style=muted_s)
        else:
            scale.append("  req  resp notif", style=muted_s)
    lines.append(_clamp_w(scale, col_width))

    seen_kinds: set[str] = set()
    has_any_buckets = any(bool(e.channel and e.channel.activity_buckets) for e in entries)

    for entry in entries:
        row = Text()
        replies = entry.response_count
        arrow_ch, arrow_slot = _channel_arrow_and_slot(entry, sym=sym)
        short_lbl = _short_channel_name(entry.label)
        dead_reason = _short_dead_reason(entry)
        is_ch_err = arrow_slot == "state.fail"
        lbl_slot = "muted" if dead_reason else ("state.critical" if is_ch_err else "text")

        row.append(
            arrow_ch,
            style=resolve_style("state.critical" if is_ch_err else arrow_slot, no_color=no_color),
        )
        row.append(f" {short_lbl:<{lbl_w}} ", style=resolve_style(lbl_slot, no_color=no_color))
        row.append_text(
            _timeline_buckets_text(
                entry.channel,
                is_stdio=is_stdio,
                sym=sym,
                no_color=no_color,
                seen_kinds=seen_kinds,
                bucket_count=bucket_count,
            )
        )

        if dead_reason is not None:
            pad_dead = "   " if col_width >= 50 else "  "
            row.append(f"{pad_dead}{dead_reason}", style=muted_s)
        elif is_stdio:
            cnt = entry.channel.message_count if entry.channel else 0
            c_str = _compact_count(cnt) if cnt > 0 else "-"
            pad_std = "   " if col_width >= 50 else "  "
            row.append(f"{pad_std}{c_str:>8}", style=text_s if cnt > 0 else muted_s)
        elif show_ping:
            ch = entry.channel
            rq = _compact_count(ch.request_count) if ch else "0"
            rs = _compact_count(replies) if replies is not None else "-"
            nt = _compact_count(ch.notification_count) if ch else "0"
            pg = _compact_count(ch.ping_count) if (ch and ch.ping_count) else "-"
            if col_width >= 65:
                row.append(f"  {rq:>4}   {rs:>4}   {nt:>4}  ", style=text_s)
                row.append(f"{pg:>5}", style=text_s if pg != "-" else muted_s)
            elif col_width >= 50:
                row.append(f" {rq:>4}  {rs:>4}  {nt:>4} ", style=text_s)
                row.append(f"{pg:>5}", style=text_s if pg != "-" else muted_s)
            else:
                row.append(f"{rq:>4} {rs:>4} {nt:>3} ", style=text_s)
                row.append(f"{pg:>3}", style=text_s if pg != "-" else muted_s)
        else:
            ch = entry.channel
            rq = _compact_count(ch.request_count) if ch else "0"
            rs = _compact_count(replies) if replies is not None else "-"
            nt = _compact_count(ch.notification_count) if ch else "0"
            if col_width >= 60:
                row.append(f"  {rq:>5}   {rs:>5}   {nt:>5}", style=text_s)
            elif col_width >= 50:
                row.append(f" {rq:>5}  {rs:>5}  {nt:>5}", style=text_s)
            else:
                row.append(f"{rq:>5} {rs:>5} {nt:>5}", style=text_s)
        lines.append(_clamp_w(row, col_width))

    _append_channel_legend_and_callouts(
        lines,
        entries=entries,
        snap=snap,
        has_any_buckets=has_any_buckets,
        is_stdio=is_stdio,
        show_ping=show_ping,
        seen_kinds=seen_kinds,
        sym=sym,
        muted_s=muted_s,
        no_color=no_color,
        col_width=col_width,
        show_direction_hint=False,
        blank_before_callouts=has_any_buckets,
    )

    return lines


def _render_activity_section(
    server_name: str,
    status: ServerStatus,
    *,
    sym: _ChannelSymbols,
    no_color: bool,
    col_width: int = INSPECT_WIDTH,
    detailed: bool = False,
) -> list[Text]:
    body: list[Text] = []
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)

    summary = format_mcp_activity(status.tool_call_count, status.operation_count)
    if detailed and status.call_counts:
        call_hdr_parts: list[tuple[str, str]] = [(summary, "strong")]
        stale_dur = format_compact_duration(status.staleness_seconds)
        if stale_dur:
            call_hdr_parts.append((f"last {stale_dur} ago", "muted"))
        if status.reconnect_count > 0:
            r_lbl = "reconnect" if status.reconnect_count == 1 else "reconnects"
            call_hdr_parts.append((f"{status.reconnect_count} {r_lbl}", "state.warn_dim"))
        body.extend(_kv_parts("operations", call_hdr_parts, no_color=no_color, col_width=col_width))

        ordered = sorted(status.call_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        max_name_w = min(20, max(len(m) for m, _ in ordered))
        for method_name, count in ordered:
            m_disp = (
                method_name
                if len(method_name) <= max_name_w
                else f"{method_name[: max_name_w - 1]}…"
            )
            ln = Text()
            ln.append(_CONT_INDENT, style=muted_s)
            ln.append(f"{m_disp:<{max_name_w}}  ", style=muted_s)
            ln.append(f"{count:>4}", style=text_s)
            body.append(_clamp_w(ln, col_width))
    else:
        call_parts: list[tuple[str, str]] = [(summary, "text" if status.call_counts else "muted")]
        if status.call_counts:
            ordered = sorted(status.call_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            for method_name, count in ordered:
                call_parts.append((f"{method_name} {count}", "muted"))
        if detailed:
            stale_dur = format_compact_duration(status.staleness_seconds)
            if stale_dur:
                call_parts.append((f"last {stale_dur} ago", "muted"))
            if status.reconnect_count > 0:
                r_lbl = "reconnect" if status.reconnect_count == 1 else "reconnects"
                call_parts.append((f"{status.reconnect_count} {r_lbl}", "state.warn_dim"))
        body.extend(_kv_parts("operations", call_parts, no_color=no_color, col_width=col_width))

    if detailed and status.protocol_era != "modern" and status.ping_interval_seconds is not None:
        interval = status.ping_interval_seconds
        ping_parts: list[tuple[str, str]] = []
        if interval <= 0:
            ping_parts.append(("disabled", "muted"))
        else:
            ping_parts.append((f"every {interval}s", "muted"))
            misses = _compute_display_misses(status)
            max_m = status.ping_max_missed or 0
            m_str = f"{misses}/{max_m} missed" if max_m else f"{misses} missed"
            ping_parts.append((m_str, "state.attention" if misses > 0 else "muted"))
            if status.ping_ok_count is not None or status.ping_fail_count is not None:
                ping_parts.append(
                    (
                        f"{status.ping_ok_count or 0} ok / {status.ping_fail_count or 0} fail",
                        "muted",
                    )
                )
        body.extend(_kv_parts("ping", ping_parts, no_color=no_color, col_width=col_width))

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
        body.extend(_kv_parts("events", ev_parts, no_color=no_color, col_width=col_width))
    elif status.mcp_events_enabled:
        body.extend(
            _kv_parts(
                "events",
                [("available", "state.ok_tick"), (f"/events list {server_name}", "role.peer")],
                no_color=no_color,
                col_width=col_width,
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
        body.extend(_kv_parts("tasks", tk_parts, no_color=no_color, col_width=col_width))
    elif status.mcp_tasks_enabled:
        body.extend(
            _kv_parts(
                "tasks",
                [("available", "state.ok_tick"), ("/tasks", "role.peer")],
                no_color=no_color,
                col_width=col_width,
            )
        )

    if status.mcp_skills_enabled:
        skills_lbl = (
            "live · directoryRead"
            if server_supports_directory_read(status.server_capabilities)
            else "live"
        )
        body.extend(
            _kv_parts(
                "skills",
                [(skills_lbl, "state.ok_tick"), (f"/skills registry {server_name}", "role.peer")],
                no_color=no_color,
                col_width=col_width,
            )
        )

    body.extend(_tag_lines(status, no_color=no_color, col_width=col_width))
    return [_section_rule("activity", sym=sym, no_color=no_color, col_width=col_width), *body]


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

    skills_qual = ""
    if status.mcp_skills_enabled:
        skills_qual = "live · directoryRead" if server_supports_directory_read(sc) else "live"

    server_caps = [
        _CapEntry(
            "tools",
            "on" if status.has_tools else "off",
            "listChanged" if (tools and tools.list_changed) else "",
        ),
        _CapEntry(
            "prompts",
            "on" if status.has_prompts else "off",
            "listChanged" if (prompts and prompts.list_changed) else "",
        ),
        _CapEntry("resources", "on" if resources else "off", " · ".join(res_quals)),
        _CapEntry("logging", "on" if logging_cap else "off"),
        _CapEntry("completions", "on" if completions_cap else "off"),
        _CapEntry("experimental", "on" if experimental_cap else "off"),
        instr_entry,
        _CapEntry("skills", "on" if status.mcp_skills_enabled else "off", skills_qual),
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


def summarize_mcp_capabilities(
    status: ServerStatus,
    *,
    template_expected: bool = False,
) -> str:
    """Return a concise one-line summary of active server and host capabilities."""
    srv_caps, host_caps = _build_capability_groups(status, template_expected=template_expected)
    srv_active: list[str] = []
    for entry in srv_caps:
        if entry.state == "off":
            continue
        if entry.warn_qualifier and entry.qualifier:
            short_q = entry.qualifier.replace("not in system prompt", "not in prompt")
            srv_active.append(f"{entry.name} ({short_q})")
        elif entry.name == "tools" and status.tools_count is not None:
            srv_active.append(f"tools ({status.tools_count})")
        elif entry.name == "prompts" and status.prompts_count is not None:
            srv_active.append(f"prompts ({status.prompts_count})")
        elif entry.name == "skills" and status.skills_count is not None:
            srv_active.append(f"skills ({status.skills_count})")
        else:
            srv_active.append(entry.name)

    host_active: list[str] = []
    for entry in host_caps:
        if entry.state == "off":
            continue
        if entry.name == "spoof":
            host_active.append("spoofed")
        elif entry.name == "roots" and entry.qualifier:
            host_active.append(f"roots ({entry.qualifier})")
        elif entry.warn_qualifier and entry.qualifier:
            host_active.append(f"{entry.name} ({entry.qualifier})")
        else:
            host_active.append(entry.name)

    parts: list[str] = []
    if srv_active:
        parts.append(", ".join(srv_active))
    if host_active:
        parts.append(", ".join(host_active))
    return " · ".join(parts)


def _render_cap_group(
    group_label: str,
    entries: list[_CapEntry],
    *,
    sym: _ChannelSymbols,
    no_color: bool,
    col_width: int = INSPECT_WIDTH,
) -> list[Text]:
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    active = [e for e in entries if e.state != "off"]
    inactive = [e.name for e in entries if e.state == "off"]

    glyph_map: dict[str, tuple[str, str]] = {
        "on": (sym.cap_on, "state.ok_tick"),
        "warn": (sym.cap_warn, "role.system"),
        "fail": (sym.cap_fail, "state.critical"),
        "cancel": (sym.cap_cancel, "role.system"),
    }

    lines: list[Text] = []
    prefix_first = f"  {group_label:<6}  "
    prefix_cont = " " * 10
    qual_indent = " " * 26
    qual_avail = max(10, col_width - 26)

    for idx, entry in enumerate(active):
        ln = Text()
        ln.append(prefix_first if idx == 0 else prefix_cont, style=muted_s)
        gl, gl_slot = glyph_map[entry.state]
        ln.append(f"{gl} ", style=resolve_style(gl_slot, no_color=no_color))
        ln.append(f"{entry.name:<13} ", style=text_s)
        if entry.qualifier:
            q_slot = "state.warn_dim" if entry.warn_qualifier else "muted"
            q_style = resolve_style(q_slot, no_color=no_color)
            if cell_len(entry.qualifier) <= qual_avail:
                ln.append(entry.qualifier, style=q_style)
                lines.append(_clamp_w(ln, col_width))
            else:
                q_chunks = _wrap_cell_text(Text(entry.qualifier), qual_avail) or [Text("")]
                ln.append(q_chunks[0].plain, style=q_style)
                lines.append(_clamp_w(ln, col_width))
                for q_cont in q_chunks[1:]:
                    c_ln = Text()
                    c_ln.append(qual_indent, style=muted_s)
                    c_ln.append(q_cont.plain, style=q_style)
                    lines.append(_clamp_w(c_ln, col_width))
        else:
            lines.append(_clamp_w(ln, col_width))

    if inactive:
        off_str = " · ".join(inactive)
        avail = max(10, col_width - len(prefix_cont) - 2)
        chunks = _wrap_cell_text(Text(off_str), avail) or [Text("")]
        for c_idx, ch in enumerate(chunks):
            ln = Text()
            use_first = not active and c_idx == 0
            ln.append(prefix_first if use_first else prefix_cont, style=muted_s)
            if c_idx == 0:
                ln.append(f"{sym.cap_off} {ch.plain}", style=muted_s)
            else:
                ln.append(f"  {ch.plain}", style=muted_s)
            lines.append(_clamp_w(ln, col_width))

    return lines


def _render_capabilities_section(
    status: ServerStatus,
    *,
    template_expected: bool,
    sym: _ChannelSymbols,
    no_color: bool,
    col_width: int = INSPECT_WIDTH,
) -> list[Text]:
    srv_caps, host_caps = _build_capability_groups(status, template_expected=template_expected)
    lines: list[Text] = [
        _section_rule("capabilities", sym=sym, no_color=no_color, col_width=col_width)
    ]
    lines.extend(
        _render_cap_group("server", srv_caps, sym=sym, no_color=no_color, col_width=col_width)
    )
    lines.extend(
        _render_cap_group("host", host_caps, sym=sym, no_color=no_color, col_width=col_width)
    )
    return lines


def _side_by_side_columns(
    left_lines: list[Text],
    right_lines: list[Text],
    *,
    left_w: int,
    right_w: int,
    gap: str = _COLUMN_GAP,
) -> list[Text]:
    return _join_columns([(left_lines, left_w), (right_lines, right_w)], gap=gap)


def _join_columns(
    columns: list[tuple[list[Text], int]],
    *,
    gap: str = _COLUMN_GAP,
) -> list[Text]:
    if not columns:
        return []
    total_rows = max((len(col_lines) for col_lines, _ in columns), default=0)
    out: list[Text] = []
    for row_idx in range(total_rows):
        last_non_empty = -1
        for col_idx, (col_lines, _) in enumerate(columns):
            if row_idx < len(col_lines):
                last_non_empty = col_idx
        if last_non_empty < 0:
            out.append(Text(""))
            continue
        row = Text()
        for col_idx in range(last_non_empty + 1):
            if col_idx > 0:
                row.append(gap)
            col_lines, col_w = columns[col_idx]
            if row_idx < len(col_lines):
                cell_txt = truncate_text_cells(col_lines[row_idx], col_w)
                row.append_text(cell_txt)
                if col_idx < last_non_empty:
                    pad = max(0, col_w - cell_len(cell_txt.plain))
                    if pad > 0:
                        row.append(" " * pad)
            elif col_idx < last_non_empty:
                row.append(" " * col_w)
        out.append(row)
    return out


def _section_rule_with_meta(
    title: str,
    meta_parts: list[tuple[str, str]],
    *,
    sym: _ChannelSymbols,
    no_color: bool,
    col_width: int,
) -> Text:
    muted_s = resolve_style("muted", no_color=no_color)
    edge_s = resolve_style("code.edge", no_color=no_color)
    line = Text()
    line.append(f"{title} ", style=muted_s)
    if meta_parts:
        line.append(f"{sym.rule * 4} ", style=edge_s)
        for idx, (seg_txt, seg_slot) in enumerate(meta_parts):
            if idx > 0:
                line.append(" · ", style=muted_s)
            line.append(seg_txt, style=resolve_style(seg_slot, no_color=no_color))
        rem = col_width - cell_len(line.plain) - 1
        if rem >= 2:
            line.append(f" {sym.rule * rem}", style=edge_s)
    else:
        rem = max(1, col_width - cell_len(line.plain))
        line.append(sym.rule * rem, style=edge_s)
    return _clamp_w(line, col_width)


@dataclass(frozen=True, slots=True)
class _GridCapItem:
    name: str
    state: Literal["on", "warn", "fail", "cancel", "off"]
    parts: tuple[tuple[str, str], ...]


def _build_capability_grid_columns(
    status: ServerStatus,
    *,
    template_expected: bool,
    dash: str,
) -> tuple[list[_GridCapItem], list[_GridCapItem], list[_GridCapItem]]:
    sc = status.server_capabilities
    tools = sc.tools if sc else None
    prompts = sc.prompts if sc else None
    resources = sc.resources if sc else None
    logging_cap = sc.logging if sc else None
    completions_cap = sc.completions if sc else None

    # Column 1: server primitives
    if status.has_tools:
        tool_parts: list[tuple[str, str]] = []
        if status.tools_count is not None:
            tool_parts.append((str(status.tools_count), "text"))
        if tools and tools.list_changed:
            tool_parts.append(("listChanged", "muted"))
        if not tool_parts:
            tool_parts.append(("enabled", "text"))
        tools_item = _GridCapItem("tools", "on", tuple(tool_parts))
    else:
        tools_item = _GridCapItem("tools", "off", ((dash, "muted"),))

    if status.skills_policy == "disabled":
        skills_item = _GridCapItem("skills", "off", (("disabled in config", "muted"),))
    elif status.mcp_skills_enabled:
        live_lbl = f"{status.skills_count} live" if status.skills_count is not None else "live"
        sk_parts: list[tuple[str, str]] = [(live_lbl, "text")]
        if status.skills_policy == "static_only":
            sk_parts.append(("static only", "muted"))
        elif server_supports_directory_read(sc):
            sk_parts.append(("directoryRead", "muted"))
        skills_item = _GridCapItem("skills", "on", tuple(sk_parts))
    else:
        skills_item = _GridCapItem("skills", "off", ((dash, "muted"),))

    if status.has_prompts:
        pr_parts: list[tuple[str, str]] = []
        if status.prompts_count is not None:
            pr_parts.append((str(status.prompts_count), "text"))
        if prompts and prompts.list_changed:
            pr_parts.append(("listChanged", "muted"))
        if not pr_parts:
            pr_parts.append(("enabled", "text"))
        prompts_item = _GridCapItem("prompts", "on", tuple(pr_parts))
    else:
        prompts_item = _GridCapItem("prompts", "off", ((dash, "muted"),))

    if resources:
        res_parts: list[tuple[str, str]] = []
        if resources.subscribe:
            res_parts.append(("subscribe", "text"))
        if resources.list_changed:
            res_parts.append(("listChanged", "muted"))
        if not res_parts:
            res_parts.append(("enabled", "text"))
        resources_item = _GridCapItem("resources", "on", tuple(res_parts))
    else:
        resources_item = _GridCapItem("resources", "off", ((dash, "muted"),))

    col_primitives = [tools_item, skills_item, prompts_item, resources_item]

    # Column 2: extensions & features
    instr_state_raw = _instruction_capability_state(status, template_expected=template_expected)
    if not status.instructions_available:
        instr_item = _GridCapItem("instructions", "off", ((dash, "muted"),))
    elif instr_state_raw == "red":
        instr_item = _GridCapItem("instructions", "fail", (("disabled", "state.fail"),))
    elif instr_state_raw == "warn":
        instr_item = _GridCapItem("instructions", "warn", (("not in prompt", "state.warn_dim"),))
    else:
        instr_item = _GridCapItem("instructions", "on", (("in system prompt", "text"),))

    ev = status.mcp_events_subscriptions
    ev_on = bool(status.mcp_events_enabled or (ev is not None and ev.has_subscriptions))
    if ev is not None and ev.active_count > 0:
        events_item = _GridCapItem("events", "on", ((f"{ev.active_count} active", "text"),))
    elif ev_on:
        events_item = _GridCapItem("events", "on", (("available", "text"),))
    else:
        events_item = _GridCapItem("events", "off", ((dash, "muted"),))

    tk = status.mcp_tasks_summary
    tk_on = bool(status.mcp_tasks_enabled or (tk is not None and tk.has_tasks))
    if tk is not None and tk.active_count > 0:
        tasks_item = _GridCapItem("tasks", "on", ((f"{tk.active_count} active", "text"),))
    elif tk_on:
        tasks_item = _GridCapItem("tasks", "on", (("available", "text"),))
    else:
        tasks_item = _GridCapItem("tasks", "off", ((dash, "muted"),))

    ui_state_raw = _app_integration_capability_state(status)
    app_cfg = status.app_integration_config
    if ui_state_raw == "warn" and app_cfg is not None:
        w_n = len(app_cfg.warnings)
        ui_item = _GridCapItem(
            "ui",
            "warn",
            ((f"{w_n} warning{'s' if w_n != 1 else ''}", "state.warn_dim"),),
        )
    elif ui_state_raw:
        r_n = len(app_cfg.resources) if app_cfg else 0
        ui_lbl = f"{r_n} resource{'s' if r_n != 1 else ''}" if r_n else "enabled"
        ui_item = _GridCapItem("ui", "on", ((ui_lbl, "text"),))
    else:
        ui_item = _GridCapItem("ui", "off", ((dash, "muted"),))

    col_extensions: list[_GridCapItem] = [instr_item, events_item, tasks_item, ui_item]
    if logging_cap:
        col_extensions.append(_GridCapItem("logging", "on", (("enabled", "text"),)))
    if completions_cap:
        col_extensions.append(_GridCapItem("completions", "on", (("enabled", "text"),)))

    # Column 3: client policy
    el_mode = strip_casefold(status.elicitation_mode or "")
    if not el_mode or el_mode == "none":
        el_item = _GridCapItem("elicitation", "off", (("off", "muted"),))
    elif el_mode == "auto-cancel":
        el_item = _GridCapItem("elicitation", "cancel", (("auto-cancel", "state.warn_dim"),))
    else:
        el_item = _GridCapItem("elicitation", "on", ((status.elicitation_mode or el_mode, "text"),))

    sa_mode = strip_casefold(status.sampling_mode or "")
    if sa_mode in {"auto", "configured"}:
        sa_item = _GridCapItem("sampling", "on", ((sa_mode, "text"),))
    else:
        sa_item = _GridCapItem("sampling", "off", (("off", "muted"),))

    if status.roots_configured:
        roots_item = _GridCapItem(
            "roots",
            "on",
            ((f"{status.roots_count or 0} configured", "text"),),
        )
    else:
        roots_item = _GridCapItem("roots", "off", (("none", "muted"),))

    col_policy: list[_GridCapItem] = [el_item, sa_item, roots_item]
    if status.spoofing_enabled:
        col_policy.append(_GridCapItem("client id", "off", (("spoofed", "muted"),)))

    return col_primitives, col_extensions, col_policy


def _render_cap_grid_column(
    header: str | None,
    items: list[_GridCapItem],
    *,
    width: int,
    lead_indent: str,
    sym: _ChannelSymbols,
    no_color: bool,
) -> list[Text]:
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    glyph_map: dict[str, tuple[str, str]] = {
        "on": (sym.cap_on, "state.ok_tick"),
        "warn": (sym.cap_warn, "role.system"),
        "fail": (sym.cap_fail, "state.critical"),
        "cancel": (sym.cap_cancel, "role.system"),
        "off": (sym.cap_off, "muted"),
    }
    lines: list[Text] = []
    if header:
        hdr = Text()
        hdr.append(f"{lead_indent}{header}", style=muted_s)
        lines.append(_clamp_w(hdr, width))
    if not items:
        return lines

    key_w = max(len(it.name) for it in items)
    sep_pad = "  "
    prefix_w = len(lead_indent) + 2 + key_w + len(sep_pad)
    avail = max(8, width - prefix_w)
    cont_indent = " " * prefix_w

    for item in items:
        gl, gl_slot = glyph_map[item.state]
        name_s = muted_s if item.state == "off" else text_s
        cur = Text()
        cur.append(lead_indent, style=muted_s)
        cur.append(f"{gl} ", style=resolve_style(gl_slot, no_color=no_color))
        cur.append(f"{item.name:<{key_w}}{sep_pad}", style=name_s)
        cur_used = 0

        for seg_txt, seg_slot in item.parts:
            seg_s = resolve_style(seg_slot, no_color=no_color)
            seg_w = cell_len(seg_txt)
            sep_w = 3 if cur_used > 0 else 0
            if cur_used > 0 and cur_used + sep_w + seg_w > avail:
                lines.append(_clamp_w(cur, width))
                cur = Text(cont_indent, style=muted_s)
                cur_used = 0
                sep_w = 0
            if sep_w:
                cur.append(" · ", style=muted_s)
                cur_used += sep_w
            if seg_w <= avail - cur_used:
                cur.append(seg_txt, style=seg_s)
                cur_used += seg_w
            else:
                wrapped = _wrap_cell_text(Text(seg_txt), max(6, avail - cur_used))
                for w_idx, w_part in enumerate(wrapped):
                    if w_idx > 0:
                        lines.append(_clamp_w(cur, width))
                        cur = Text(cont_indent, style=muted_s)
                        cur_used = 0
                    cur.append(w_part.plain, style=seg_s)
                    cur_used += cell_len(w_part.plain)
        lines.append(_clamp_w(cur, width))
    return lines


def _render_connection_view_section(
    server_name: str,
    status: ServerStatus,
    *,
    health_word: str,
    health_slot: str,
    sym: _ChannelSymbols,
    no_color: bool,
    cols: int,
    col_width: int,
) -> list[Text]:
    lines: list[Text] = [
        _section_rule("connection", sym=sym, no_color=no_color, col_width=col_width)
    ]
    two_col = cols >= 88
    gap_w = len(_COLUMN_GAP)
    if two_col:
        usable = col_width - gap_w
        left_w = usable // 2
        right_w = usable - left_w
    else:
        left_w = col_width
        right_w = col_width

    left_kv: list[Text] = []
    srv_name = status.implementation_name or status.server_name or server_name
    srv_label = (
        f"{srv_name} {status.implementation_version}" if status.implementation_version else srv_name
    )
    left_kv.extend(
        _kv_wrapped("server", srv_label, no_color=no_color, value_slot="strong", col_width=left_w)
    )
    if status.endpoint:
        left_kv.extend(
            _kv_wrapped(
                "endpoint", status.endpoint, no_color=no_color, value_slot="text", col_width=left_w
            )
        )
    elif status.transport:
        left_kv.extend(
            _kv_wrapped(
                "transport",
                status.transport,
                no_color=no_color,
                value_slot="text",
                col_width=left_w,
            )
        )
    if status.client_info_name:
        cli_label = " ".join(p for p in (status.client_info_name, status.client_info_version) if p)
        if cli_label:
            left_kv.extend(
                _kv_wrapped(
                    "client", cli_label, no_color=no_color, value_slot="text", col_width=left_w
                )
            )
    auth_label, auth = auth_parts(status.auth_mode, oauth_succeeded=status.oauth_succeeded)
    if auth:
        left_kv.extend(_kv_parts(auth_label, auth, no_color=no_color, col_width=left_w))

    right_kv: list[Text] = []
    proto_parts: list[tuple[str, str]] = [(status.protocol_version or "unknown", "text")]
    is_forced_era = bool(status.protocol_era and status.protocol_mode == status.protocol_era)
    if status.protocol_era:
        era = f"forced {status.protocol_era}" if is_forced_era else status.protocol_era
        proto_parts.append((era, "muted"))
    if status.negotiation and not (is_forced_era and status.negotiation == "fallback"):
        proto_parts.append((status.negotiation, "muted"))
    right_kv.extend(_kv_parts("protocol", proto_parts, no_color=no_color, col_width=right_w))

    is_unhealthy = health_word in {"error", "offline", "stale", "failed"}
    if status.protocol_era != "modern":
        if not status.session_id:
            right_kv.extend(
                _kv_wrapped(
                    "session",
                    "none",
                    no_color=no_color,
                    value_slot="state.warn_dim",
                    col_width=right_w,
                )
            )
        elif status.session_id == "local":
            right_kv.extend(
                _kv_wrapped(
                    "session", "local", no_color=no_color, value_slot="role.peer", col_width=right_w
                )
            )
        else:
            short_sid = _truncate_middle(status.session_id, max_length=23, edge_length=10)
            sid_slot = "text" if is_unhealthy else "state.ok_tick"
            right_kv.extend(
                _kv_wrapped(
                    "session", short_sid, no_color=no_color, value_slot=sid_slot, col_width=right_w
                )
            )

    effective_health_slot = "state.critical" if is_unhealthy else health_slot
    health_parts: list[tuple[str, str]] = [(health_word, effective_health_slot)]
    interval = status.ping_interval_seconds
    if status.protocol_era != "modern" and interval is not None:
        if interval <= 0:
            health_parts.append(("ping disabled", "muted"))
        else:
            misses = _compute_display_misses(status)
            if misses > 0:
                max_m = status.ping_max_missed or 0
                m_str = f"ping {misses}/{max_m} missed" if max_m else f"ping {misses} missed"
                health_parts.append((m_str, "role.system"))
            else:
                health_parts.append((f"ping {interval}s", "muted"))
            ok_age = _single_unit_age(status.ping_last_ok_at)
            if ok_age:
                health_parts.append((f"ping ok {ok_age} ago", "muted"))
    stale_dur = format_compact_duration(status.staleness_seconds)
    if stale_dur:
        health_parts.append((f"last call {stale_dur} ago", "muted"))
    if status.reconnect_count > 0:
        r_lbl = "reconnect" if status.reconnect_count == 1 else "reconnects"
        health_parts.append((f"{status.reconnect_count} {r_lbl}", "state.warn_dim"))
    right_kv.extend(_kv_parts("health", health_parts, no_color=no_color, col_width=right_w))

    right_kv.extend(_cache_lines(status, no_color=no_color, col_width=right_w))

    if two_col:
        lines.extend(_side_by_side_columns(left_kv, right_kv, left_w=left_w, right_w=right_w))
    else:
        lines.extend(left_kv)
        lines.extend(right_kv)
    return lines


def _render_capabilities_grid_section(
    status: ServerStatus,
    *,
    template_expected: bool,
    sym: _ChannelSymbols,
    no_color: bool,
    cols: int,
    col_width: int,
) -> list[Text]:
    dash = "-" if sym.rule == "-" else "—"
    col_prim, col_ext, col_pol = _build_capability_grid_columns(
        status,
        template_expected=template_expected,
        dash=dash,
    )
    lines: list[Text] = [
        _section_rule("capabilities", sym=sym, no_color=no_color, col_width=col_width)
    ]

    if cols >= 104:
        gap = "  "
        usable = col_width - 2 * len(gap)
        w3 = min(31, max(27, usable // 3 - 5))
        rem12 = usable - w3
        w2 = max(32, rem12 // 2 - 2)
        w1 = rem12 - w2
        c1 = _render_cap_grid_column(
            "server primitives",
            col_prim,
            width=w1,
            lead_indent="  ",
            sym=sym,
            no_color=no_color,
        )
        c2 = _render_cap_grid_column(
            "extensions & features",
            col_ext,
            width=w2,
            lead_indent="",
            sym=sym,
            no_color=no_color,
        )
        c3 = _render_cap_grid_column(
            "client policy",
            col_pol,
            width=w3,
            lead_indent="",
            sym=sym,
            no_color=no_color,
        )
        lines.extend(_join_columns([(c1, w1), (c2, w2), (c3, w3)], gap=gap))
        return lines

    if cols >= 72:
        usable = col_width - len(_COLUMN_GAP)
        left_w = usable // 2
        right_w = usable - left_w
        c1 = _render_cap_grid_column(
            "server primitives",
            col_prim,
            width=left_w,
            lead_indent="  ",
            sym=sym,
            no_color=no_color,
        )
        c2 = _render_cap_grid_column(
            "extensions & features",
            col_ext,
            width=right_w,
            lead_indent="",
            sym=sym,
            no_color=no_color,
        )
        lines.extend(_side_by_side_columns(c1, c2, left_w=left_w, right_w=right_w))
        lines.append(Text(""))
        lines.extend(
            _render_cap_grid_column(
                "client policy",
                col_pol,
                width=col_width,
                lead_indent="  ",
                sym=sym,
                no_color=no_color,
            )
        )
        return lines

    for idx, (hdr, grp) in enumerate(
        (
            ("server primitives", col_prim),
            ("extensions & features", col_ext),
            ("client policy", col_pol),
        )
    ):
        if idx > 0:
            lines.append(Text(""))
        lines.extend(
            _render_cap_grid_column(
                hdr,
                grp,
                width=col_width,
                lead_indent="  ",
                sym=sym,
                no_color=no_color,
            )
        )
    return lines


def _spaced_timeline_buckets_text(
    channel: ChannelSnapshot | None,
    *,
    is_stdio: bool,
    sym: _ChannelSymbols,
    no_color: bool,
    seen_kinds: set[str],
    bucket_count: int,
) -> Text:
    compact = _timeline_buckets_text(
        channel,
        is_stdio=is_stdio,
        sym=sym,
        no_color=no_color,
        seen_kinds=seen_kinds,
        bucket_count=bucket_count,
    )
    if len(compact) <= 1:
        return compact
    spaced = Text()
    for idx in range(len(compact)):
        if idx > 0:
            spaced.append(" ")
        spaced.append_text(compact[idx : idx + 1])
    return spaced


def _render_channels_wide_section(
    status: ServerStatus,
    *,
    sym: _ChannelSymbols,
    no_color: bool,
    cols: int,
    col_width: int,
) -> list[Text]:
    if cols < 96:
        return _render_channels_section(status, sym=sym, no_color=no_color, col_width=col_width)

    entries = _build_channel_entries(status)
    if not entries:
        return []

    dash = "-" if sym.rule == "-" else "—"
    transport_lbl = (status.transport or "channels").lower()
    is_stdio = len(entries) == 1 and entries[0].label == "STDIO"
    show_ping = not is_stdio and status.protocol_era != "modern"

    snap = status.transport_channels
    raw_max = (snap.activity_bucket_count if snap and snap.activity_bucket_count else None) or 20
    bucket_count = min(_TIMELINE_BUCKETS if cols >= 110 else 16, max(8, raw_max))
    tl_w = 2 * bucket_count - 1
    lbl_w = 9
    prefix_w = lbl_w + 4  # arrow + " " + lbl_w + "  "
    state_w = 15

    bucket_sec = (snap.activity_bucket_seconds if snap else None) or 30
    total_sec = bucket_sec * bucket_count
    win_lbl = format_two_unit_duration(total_sec)
    mid_lbl = format_two_unit_duration(max(1, total_sec // 2))

    lines: list[Text] = [
        _section_rule(
            f"channels {sym.rule} {transport_lbl} {sym.rule} {win_lbl} window",
            sym=sym,
            no_color=no_color,
            col_width=col_width,
        )
    ]
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)

    # Scale header with start / midpoint / now over spaced timeline
    mid_pos = max(len(win_lbl) + 1, (tl_w - len(mid_lbl)) // 2)
    pad1 = max(1, mid_pos - len(win_lbl))
    pad2 = max(1, tl_w - (len(win_lbl) + pad1 + len(mid_lbl) + 3))
    scale_span = f"{win_lbl}{' ' * pad1}{mid_lbl}{' ' * pad2}now"[:tl_w]

    scale = Text()
    scale.append(" " * prefix_w, style=muted_s)
    scale.append(f"{scale_span:<{tl_w}}", style=muted_s)
    scale.append(f"  {'state':<{state_w}}", style=muted_s)
    if is_stdio:
        scale.append(f"  {'messages':>8}  {'last':>7}", style=muted_s)
    elif show_ping:
        scale.append(
            f"  {'req':>3}  {'resp':>4}  {'notif':>5}  {'ping':>4}  {'last':>7}", style=muted_s
        )
    else:
        scale.append(f"  {'req':>4}  {'resp':>5}  {'notif':>5}  {'last':>7}", style=muted_s)
    lines.append(_clamp_w(scale, col_width))

    seen_kinds: set[str] = set()
    has_any_buckets = any(bool(e.channel and e.channel.activity_buckets) for e in entries)

    for entry in entries:
        row = Text()
        ch = entry.channel
        replies = entry.response_count
        arrow_ch, arrow_slot = _channel_arrow_and_slot(entry, sym=sym)
        short_lbl = _short_channel_name(entry.label)
        dead_reason = _short_dead_reason(entry)
        is_ch_err = arrow_slot == "state.fail"
        lbl_slot = "muted" if dead_reason else ("state.critical" if is_ch_err else "text")

        row.append(
            arrow_ch,
            style=resolve_style("state.critical" if is_ch_err else arrow_slot, no_color=no_color),
        )
        row.append(f" {short_lbl:<{lbl_w}}  ", style=resolve_style(lbl_slot, no_color=no_color))
        row.append_text(
            _spaced_timeline_buckets_text(
                ch,
                is_stdio=is_stdio,
                sym=sym,
                no_color=no_color,
                seen_kinds=seen_kinds,
                bucket_count=bucket_count,
            )
        )

        if dead_reason is not None:
            st_txt, st_slot = dead_reason, "muted"
        else:
            raw_st = strip_casefold((ch.state if ch else None) or "open")
            if raw_st == "error":
                st_txt, st_slot = "error", "state.critical"
            elif raw_st == "open":
                st_txt, st_slot = "open", "state.ok_tick"
            else:
                st_txt, st_slot = raw_st, "muted"
        row.append("  ", style=muted_s)
        row.append(f"{st_txt:<{state_w}}", style=resolve_style(st_slot, no_color=no_color))

        if is_stdio:
            if dead_reason is not None:
                row.append(f"  {dash:>8}", style=muted_s)
            else:
                cnt = ch.message_count if ch else 0
                c_str = _compact_count(cnt) if cnt > 0 else dash
                row.append(f"  {c_str:>8}", style=text_s if cnt > 0 else muted_s)
        elif show_ping:
            if dead_reason is not None:
                row.append(f"  {dash:>3}  {dash:>4}  {dash:>5}  {dash:>4}", style=muted_s)
            else:
                rq = _compact_count(ch.request_count) if ch else "0"
                rs = _compact_count(replies) if replies is not None else dash
                nt = _compact_count(ch.notification_count) if ch else "0"
                pg = _compact_count(ch.ping_count) if (ch and ch.ping_count) else dash
                row.append(f"  {rq:>3}  {rs:>4}  {nt:>5}", style=text_s)
                row.append(f"  {pg:>4}", style=text_s if pg != dash else muted_s)
        else:
            if dead_reason is not None:
                row.append(f"  {dash:>4}  {dash:>5}  {dash:>5}", style=muted_s)
            else:
                rq = _compact_count(ch.request_count) if ch else "0"
                rs = _compact_count(replies) if replies is not None else dash
                nt = _compact_count(ch.notification_count) if ch else "0"
                row.append(f"  {rq:>4}  {rs:>5}  {nt:>5}", style=text_s)

        last_dt = ch.last_message_at if (ch is not None and dead_reason is None) else None
        age_str = _single_unit_age(last_dt)
        last_str = f"{age_str} ago" if age_str else dash
        row.append(f"  {last_str:>7}", style=muted_s)
        lines.append(_clamp_w(row, col_width))

    _append_channel_legend_and_callouts(
        lines,
        entries=entries,
        snap=snap,
        has_any_buckets=has_any_buckets,
        is_stdio=is_stdio,
        show_ping=show_ping,
        seen_kinds=seen_kinds,
        sym=sym,
        muted_s=muted_s,
        no_color=no_color,
        col_width=col_width,
        show_direction_hint=True,
        blank_before_callouts=True,
    )

    return lines


def _render_method_subtable(
    rows: list[tuple[str, int, int]],
    *,
    width: int,
    lead_indent: str,
    sym: _ChannelSymbols,
    no_color: bool,
) -> list[Text]:
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    edge_s = resolve_style("code.edge", no_color=no_color)
    bar_s = resolve_style("role.peer", no_color=no_color)
    elide = "..." if sym.rule == "-" else "…"
    show_bar = width >= 44
    bar_w = 6 if show_bar else 0
    fixed_cols = len(lead_indent) + 14 + (bar_w + 2 if show_bar else 0)
    name_w = max(14, min(20, width - fixed_cols))
    fill_ch = "#" if sym.rule == "-" else "▪"
    empty_ch = "." if sym.rule == "-" else "·"

    hdr = Text()
    if show_bar:
        hdr.append(
            f"{lead_indent}{'method':<{name_w}}  {'count':>5}  {'share':>{5 + 2 + bar_w}}",
            style=muted_s,
        )
    else:
        hdr.append(f"{lead_indent}{'method':<{name_w}}  {'count':>5}  {'share':>5}", style=muted_s)
    out: list[Text] = [_clamp_w(hdr, width)]

    for method_name, count, pct in rows:
        m_disp = (
            method_name
            if len(method_name) <= name_w
            else f"{method_name[: name_w - len(elide)]}{elide}"
        )
        ln = Text()
        ln.append(lead_indent, style=muted_s)
        ln.append(f"{m_disp:<{name_w}}  ", style=text_s)
        ln.append(f"{_compact_count(count):>5}  ", style=text_s)
        if show_bar:
            filled = max(1 if pct > 0 else 0, round(pct * bar_w / 100))
            filled = min(bar_w, filled)
            ln.append(fill_ch * filled, style=bar_s)
            ln.append(empty_ch * (bar_w - filled), style=edge_s)
            ln.append("  ", style=muted_s)
        ln.append(f"{f'{pct}%':>5}", style=muted_s)
        out.append(_clamp_w(ln, width))
    return out


def _render_activity_table_section(
    status: ServerStatus,
    *,
    sym: _ChannelSymbols,
    no_color: bool,
    cols: int,
    col_width: int,
) -> list[Text]:
    dash = "-" if sym.rule == "-" else "—"
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)

    total_ops = status.operation_count
    summary = format_mcp_activity(status.tool_call_count, total_ops)
    headline_parts: list[tuple[str, str]] = [(summary, "strong" if total_ops else "muted")]
    if status.discovery_count and col_width >= 60:
        headline_parts.append((f"{status.discovery_count} discovery", "muted"))
    stale_dur = format_compact_duration(status.staleness_seconds)
    if stale_dur:
        headline_parts.append((f"last {stale_dur} ago", "muted"))
    if status.reconnect_count > 0:
        r_lbl = "reconnect" if status.reconnect_count == 1 else "reconnects"
        headline_parts.append((f"{status.reconnect_count} {r_lbl}", "state.warn_dim"))

    lines: list[Text] = [
        _section_rule_with_meta(
            "activity",
            headline_parts,
            sym=sym,
            no_color=no_color,
            col_width=col_width,
        )
    ]

    if total_ops > 0:
        ordered = sorted(status.call_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        method_rows = [(m_name, cnt, round(cnt * 100 / total_ops)) for m_name, cnt in ordered]
        if cols >= 88 and len(method_rows) >= 2:
            gutter = "      "
            usable = col_width - len(gutter)
            left_w = usable // 2
            right_w = usable - left_w
            mid = (len(method_rows) + 1) // 2
            left_tbl = _render_method_subtable(
                method_rows[:mid], width=left_w, lead_indent="  ", sym=sym, no_color=no_color
            )
            right_tbl = _render_method_subtable(
                method_rows[mid:], width=right_w, lead_indent="", sym=sym, no_color=no_color
            )
            lines.extend(_join_columns([(left_tbl, left_w), (right_tbl, right_w)], gap=gutter))
        else:
            lines.extend(
                _render_method_subtable(
                    method_rows,
                    width=min(col_width, 56),
                    lead_indent="  ",
                    sym=sym,
                    no_color=no_color,
                )
            )
    else:
        lines.append(_clamp_w(Text("  no RPC calls recorded yet", style=muted_s), col_width))

    lines.extend(_tag_lines(status, no_color=no_color, col_width=col_width))

    # Live subsystem table — only when runtime subsystems have active state
    sub_rows: list[
        tuple[str, tuple[str, str], tuple[str, str], tuple[str, str], tuple[str, str]]
    ] = []

    if status.protocol_era != "modern" and status.ping_interval_seconds is not None:
        interval = status.ping_interval_seconds
        if interval <= 0:
            sub_rows.append(
                ("ping", ("disabled", "muted"), (dash, "muted"), (dash, "muted"), (dash, "muted"))
            )
        else:
            misses = _compute_display_misses(status)
            max_m = status.ping_max_missed or 0
            ok_n = status.ping_ok_count or 0
            fail_n = status.ping_fail_count or 0
            is_ping_crit = bool(max_m and misses >= max_m)
            p_state = (
                ("stale", "state.critical")
                if is_ping_crit
                else (("missed", "role.system") if misses > 0 else ("ok", "state.ok_tick"))
            )
            p_active = (f"every {interval}s", "muted")
            p_proc = (f"{ok_n} ok", "text" if ok_n > 0 else "muted")
            if misses > 0 or fail_n > 0 or status.ping_last_error:
                p_iss: list[str] = []
                if misses > 0:
                    p_iss.append(f"{misses}/{max_m} missed" if max_m else f"{misses} missed")
                elif fail_n > 0:
                    p_iss.append(f"{fail_n} fail")
                if status.ping_last_error:
                    p_iss.append(status.ping_last_error.strip())
                iss_slot = "state.critical" if is_ping_crit else "role.system"
                p_issues = (" · ".join(p_iss), iss_slot)
            else:
                p_issues = (dash, "muted")
            sub_rows.append(("ping", p_state, p_active, p_proc, p_issues))

    ev = status.mcp_events_subscriptions
    if ev is not None and ev.has_subscriptions:
        if ev.active_push_count > 0:
            if ev.open_push_streams == ev.active_push_count:
                ev_state = ("push open", "state.ok_tick")
            elif ev.open_push_streams == 0:
                ev_state = ("reconnecting", "role.system")
            else:
                ev_state = (
                    f"{ev.open_push_streams}/{ev.active_push_count} push open",
                    "role.system",
                )
        elif ev.active_poll_count > 0:
            ev_state = ("polling", "state.ok_tick")
        elif ev.terminated_count > 0:
            ev_state = ("terminated", "state.critical")
        else:
            ev_state = ("idle", "muted")

        if ev.active_count > 0:
            modes: list[str] = []
            if ev.active_push_count:
                modes.append(f"{ev.active_push_count} push")
            if ev.active_poll_count:
                modes.append(f"{ev.active_poll_count} poll")
            mode_sfx = f" ({', '.join(modes)})" if modes else ""
            ev_active = (f"{ev.active_count}{mode_sfx}", "text")
        else:
            ev_active = ("0", "muted")

        ev_proc_parts = [f"{ev.delivered_count} delivered"]
        if ev.queued_count > 0:
            ev_proc_parts.append(f"{ev.queued_count} queued")
        if ev.completed_count > 0:
            ev_proc_parts.append(f"{ev.completed_count} done")
        ev_proc = (" · ".join(ev_proc_parts), "text" if ev.delivered_count > 0 else "muted")

        ev_iss_parts: list[str] = []
        if ev.terminated_count > 0:
            ev_iss_parts.append(f"{ev.terminated_count} terminated")
        if ev.last_error:
            ev_iss_parts.append(ev.last_error.strip())
        ev_issues = (
            (" · ".join(ev_iss_parts), "state.critical") if ev_iss_parts else (dash, "muted")
        )
        sub_rows.append(("events", ev_state, ev_active, ev_proc, ev_issues))

    tk = status.mcp_tasks_summary
    if tk is not None and tk.has_tasks:
        if tk.active_count > 0:
            tk_state = (
                ("input_required", "role.system")
                if tk.input_required_count
                else ("running", "state.ok_tick")
            )
        elif tk.failed_count > 0 or tk.expired_count > 0:
            tk_state = ("degraded", "role.system")
        else:
            tk_state = ("idle", "muted")

        if tk.active_count > 0:
            sub_modes: list[str] = []
            if tk.working_count:
                sub_modes.append(f"{tk.working_count} working")
            if tk.input_required_count:
                sub_modes.append(f"{tk.input_required_count} input")
            tk_active = (
                f"{tk.active_count} ({', '.join(sub_modes)})"
                if sub_modes
                else str(tk.active_count),
                "text",
            )
        else:
            tk_active = ("0", "muted")

        tk_proc_parts = [f"{tk.completed_count} completed"]
        if tk.cancelled_count > 0:
            tk_proc_parts.append(f"{tk.cancelled_count} cancelled")
        if tk.queued_count > 0:
            tk_proc_parts.append(f"{tk.queued_count} queued")
        tk_proc = (" · ".join(tk_proc_parts), "text" if tk.completed_count > 0 else "muted")

        tk_iss_parts: list[str] = []
        if tk.failed_count > 0:
            tk_iss_parts.append(f"{tk.failed_count} failed")
        if tk.expired_count > 0:
            tk_iss_parts.append(f"{tk.expired_count} expired")
        if tk.last_error:
            tk_iss_parts.append(tk.last_error.strip())
        tk_issues = (
            (" · ".join(tk_iss_parts), "state.critical") if tk_iss_parts else (dash, "muted")
        )
        sub_rows.append(("tasks", tk_state, tk_active, tk_proc, tk_issues))

    if sub_rows:
        lines.append(Text(""))
        lines.append(_section_rule("subsystems", sym=sym, no_color=no_color, col_width=col_width))
        if col_width >= 96:
            sub_w = 11
            st_w = 14
            act_w = 19
            proc_w = 22
            hdr = Text()
            hdr.append(
                f"  {'subsystem':<{sub_w}}  {'state':<{st_w}}  {'active':<{act_w}}  "
                f"{'processed':<{proc_w}}  issues",
                style=muted_s,
            )
            lines.append(_clamp_w(hdr, col_width))
            for s_name, (st_t, st_s), (ac_t, ac_s), (pr_t, pr_s), (is_t, is_s) in sub_rows:
                r_ln = Text()
                r_ln.append(f"  {s_name:<{sub_w}}  ", style=text_s)
                r_ln.append(
                    f"{st_t[:st_w]:<{st_w}}  ", style=resolve_style(st_s, no_color=no_color)
                )
                r_ln.append(
                    f"{ac_t[:act_w]:<{act_w}}  ", style=resolve_style(ac_s, no_color=no_color)
                )
                r_ln.append(
                    f"{pr_t[:proc_w]:<{proc_w}}  ", style=resolve_style(pr_s, no_color=no_color)
                )
                r_ln.append(is_t, style=resolve_style(is_s, no_color=no_color))
                lines.append(_clamp_w(r_ln, col_width))
        else:
            for s_name, st_seg, ac_seg, pr_seg, is_seg in sub_rows:
                segs: list[tuple[str, str]] = [st_seg]
                if ac_seg[0] != dash:
                    ac_lbl = ac_seg[0] if ac_seg[0].startswith("every ") else f"{ac_seg[0]} active"
                    segs.append((ac_lbl, ac_seg[1]))
                if pr_seg[0] != dash:
                    segs.append(pr_seg)
                if is_seg[0] != dash:
                    segs.append(is_seg)
                lines.extend(_kv_parts(s_name, segs, no_color=no_color, col_width=col_width))

    return lines


def _startup_failure_lines(
    summary: str | None,
    details: str,
    *,
    sym: _ChannelSymbols,
    no_color: bool,
    col_width: int = INSPECT_WIDTH,
) -> tuple[Text, ...]:
    # The redacted diagnostic usually already includes the short list message.
    if summary and summary not in details:
        details = f"{summary}\n{details}"
    body = Text(details, style=resolve_style("text", no_color=no_color))
    body.stylize(resolve_style("state.fail", no_color=no_color), 0, len(details.partition("\n")[0]))
    return (
        _section_rule("connection failed", sym=sym, no_color=no_color, col_width=col_width),
        *_wrap_cell_text(body, col_width),
    )


def build_mcp_view_lines(
    server_name: str,
    status: ServerStatus,
    *,
    tab: Literal["connection", "activity", "cache"],
    context: ToolContextCounts | None = None,
    cols: int = 120,
    template_expected: bool = False,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> tuple[Text, ...]:
    """Render responsive detail lines for the server inspector."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    sym = _channel_symbols(g)
    avail_w = max(32, cols - 3)

    if tab == "connection" and status.startup_failure:
        return _startup_failure_lines(
            status.startup_failure.summary,
            status.startup_failure.details,
            sym=sym,
            no_color=is_no_color,
            col_width=avail_w,
        )
    if tab == "cache":
        return _render_cache_view(status, context, sym=sym, no_color=is_no_color, col_width=avail_w)

    health_word, health_slot = _health_word_and_slot(status)
    attention_items = _collect_attention_items(
        status,
        template_expected=template_expected,
        include_spoof=False,
    )

    if tab == "connection":
        out: list[Text] = []
        if attention_items:
            out.extend(
                _render_attention_section(
                    attention_items,
                    sym=sym,
                    no_color=is_no_color,
                    col_width=avail_w,
                )
            )
            out.append(Text(""))
        out.extend(
            _render_connection_view_section(
                server_name,
                status,
                health_word=health_word,
                health_slot=health_slot,
                sym=sym,
                no_color=is_no_color,
                cols=cols,
                col_width=avail_w,
            )
        )
        out.append(Text(""))
        out.extend(
            _render_capabilities_grid_section(
                status,
                template_expected=template_expected,
                sym=sym,
                no_color=is_no_color,
                cols=cols,
                col_width=avail_w,
            )
        )
        return tuple(out)

    # tab == "activity"
    out = []
    ch_lines = _render_channels_wide_section(
        status,
        sym=sym,
        no_color=is_no_color,
        cols=cols,
        col_width=avail_w,
    )
    if ch_lines:
        out.extend(ch_lines)
        out.append(Text(""))
    out.extend(
        _render_activity_table_section(
            status,
            sym=sym,
            no_color=is_no_color,
            cols=cols,
            col_width=avail_w,
        )
    )
    return tuple(out)


def build_mcp_inspection(
    server_name: str,
    status: ServerStatus,
    *,
    template_expected: bool = False,
    glyphs: GlyphSet | None = None,
    no_color: bool | None = None,
) -> McpInspection:
    """Build a complete, strict 70-cell ``McpInspection`` for ``status``."""
    is_no_color = no_color_enabled() if no_color is None else no_color
    g = glyphs or resolve_glyph_set()
    sym = _channel_symbols(g)

    health_word, health_slot = _health_word_and_slot(status)
    if status.startup_failure:
        return McpInspection(
            title=server_name,
            meta=f"{status.transport or 'stdio'} · {health_word}",
            lines=_startup_failure_lines(
                status.startup_failure.summary,
                status.startup_failure.details,
                sym=sym,
                no_color=is_no_color,
            ),
            anchors=(0,),
            health=health_word,
            health_slot=health_slot,
            attention_count=1,
            first_issue=health_word,
            failed=True,
        )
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
    items = [
        (st.server_key or name, st)
        for name, st in sorted(statuses.items())
        if only is None or (st.server_key or name) == only
    ]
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
        hdr = f"{sym.rule * 2} {st.server_name} {sym.rule * 2} {insp.meta}"
        body = "\n".join(ln.plain.rstrip() for ln in insp.lines)
        blocks.append(f"{hdr}\n{body}")
    return "\n\n".join(blocks)


__all__ = [
    "INSPECT_WIDTH",
    "McpInspection",
    "build_mcp_inspection",
    "build_mcp_view_lines",
    "render_mcp_report_text",
    "summarize_mcp_capabilities",
    "template_expects_server_instructions",
]
