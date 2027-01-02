"""Interactive live domain sheets for ``/tools``, ``/events``, and ``/mcp``."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit

from rich.text import Text

from fast_agent.commands.handlers.events import EventsPickerResult
from fast_agent.commands.mcp_command_intents import (
    ToolsCacheQuery,
    configured_connect_command,
    mcp_server_command,
)
from fast_agent.mcp.common import SEP
from fast_agent.tools.tool_surface import LARGE_STUB_TOKENS
from fast_agent.ui.events_picker import (
    SUBSCRIBED_GROUP,
    EventsPickerController,
    EventsPickerItem,
    EventsPickerManager,
    format_event_detail_text,
)
from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.mcp_auth import auth_line
from fast_agent.ui.live.sheet_host import (
    FilterListNav,
    FilterListNavMixin,
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetDetail,
    SheetFrame,
    SheetHint,
    SheetRow,
    SheetStep,
    SheetTab,
    TextEvent,
    apply_single_line_edit_key,
    compact_viewport,
    detail_scroll_delta,
    is_space_event,
    step_list_cursor,
    step_tab_index,
)
from fast_agent.ui.live.styles import (
    highlight_python_ansi16,
    resolve_glyph_set,
    resolve_style,
    sanitize_display_text,
)
from fast_agent.ui.prompt.attachment_tokens import restage_tool_mentions
from fast_agent.ui.sheet_hints import (
    PRIO_ACTION,
    PRIO_LOW,
    PRIO_NAV,
    action_hint,
    esc_hint,
    esc_step_hint,
    list_hints,
    scroll_hint,
    space_hint,
)
from fast_agent.ui.tool_capabilities import (
    Tier,
    ToolCapabilityModel,
    ToolEntry,
    ToolGroup,
    ToolStagingResult,
    format_stub_for_width,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from fast_agent.mcp.aggregator_status import ServerStatus
    from fast_agent.mcp.definition_tags import ServerToolCacheMode, ServerToolCacheState
    from fast_agent.mcp.events_extension import EventDescriptor
    from fast_agent.mcp.events_subscriptions import EventServerSnapshot
    from fast_agent.mcp.server_config import McpConfig, McpServerConfig
    from fast_agent.mcp.stdio_startup import StdioStartupProgress
    from fast_agent.skills.mcp_registry import McpRegistrySkill
    from fast_agent.skills.mcp_runtime import McpSkillListSkillsResult
    from fast_agent.tools.tool_surface import ToolContextCounts


_PAGE_STEP = 8
_DETAIL_LINE_STEP = 3
_DETAIL_PAGE_STEP = 10
_TIER_ORDER: tuple[Tier, ...] = ("sent", "callable", "searchable", "provider")


def _smart_space_should_toggle(query: str, focus: Literal["filter", "list"]) -> bool:
    """Return True when Space should toggle the current row instead of inserting a space."""
    return not query or focus == "list" or query.endswith(" ")


def _events_status_kind(message: str) -> Literal["info", "warning", "error"]:
    """Classify an ``EventsPickerController`` / ``EventsPickerSheet`` status line."""
    low = message.lower()
    if low.startswith(("error:", "cannot poll ")) or "failed:" in low:
        return "error"
    if "not subscribable" in low or "not found" in low or "wait for active turn" in low:
        return "warning"
    return "info"


def _compact_tokens(tokens: int) -> str:
    if tokens >= 1000:
        return f"{tokens / 1000:.1f}k"
    return str(tokens)


def _format_age(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    return f"{seconds // 3600}h"


def _cache_age_seconds(fetched_at: float) -> int:
    ref = time.time() if fetched_at > 1_000_000_000 else time.monotonic()
    return max(0, int(ref - fetched_at))


def _mcp_cache_badge(cache: ServerToolCacheState | None) -> str:
    if cache is None:
        return ""
    if cache.mode == "bypass":
        return "live"
    expires_at = cache.expires_at
    if cache.invalidated or (expires_at is not None and time.monotonic() >= expires_at):
        return "◆ stale"
    if cache.is_partial:
        return "◆ partial"
    if cache.fetched_at is not None:
        age = _cache_age_seconds(cache.fetched_at)
        return f"catalog {_format_age(age)}"
    return cache.mode


@dataclass(frozen=True, slots=True)
class _DisplayRow:
    """One visible row in ``ToolCapabilitySheet``: either a group header or a leaf entry."""

    group: ToolGroup
    entry: ToolEntry | None
    matching_count: int = 0
    matching_tokens: int = 0


class _ToolFilter(StrEnum):
    ALL = "all"
    SHOWN = "in context"
    HIDDEN = "not shown"
    CALLED = "called"

    def matches(self, entry: ToolEntry) -> bool:
        if self == self.ALL:
            return True
        if self == self.CALLED:
            return bool(entry.call_count)
        return entry.stageable and entry.stub_in_context == (self == self.SHOWN)

    def advance(self) -> _ToolFilter:
        states = list(_ToolFilter)
        return states[(states.index(self) + 1) % len(states)]

    def hint(self) -> SheetHint:
        return action_hint("ctrl+f", f"state: {self}", priority=PRIO_ACTION)


_ACTIVITY_TABS = {"called": _ToolFilter.CALLED, "context": _ToolFilter.SHOWN}


def _tool_summary(entries: Sequence[ToolEntry], summary: str, width: int) -> str:
    stubs = [entry for entry in entries if entry.stageable]
    if not stubs:
        return summary
    glyphs = resolve_glyph_set()
    shown = sum(entry.stub_in_context for entry in stubs)
    called = len({entry.name for entry in entries if entry.call_count})
    calls = "1 tool called" if called == 1 else f"{called} tools called"
    legend = (
        f"Stubs: {glyphs.idle} {len(stubs) - shown} not shown  "
        f"{glyphs.done_dot} {shown} in context   {calls}"
    )
    if len(legend) > width:
        legend = f"{glyphs.idle} {len(stubs) - shown}  {glyphs.done_dot} {shown}  {called} called"
    combined = f"{summary}    {legend}"
    return combined if len(combined) <= width else legend


def _tool_row(
    entry: ToolEntry,
    *,
    group_key: str,
    depth: int = 0,
    code_tool: str | None = None,
    marked: bool | None = None,
    removing: bool = False,
) -> SheetRow:
    label = entry.python_name or entry.name
    badge = ""
    badge_slot = "muted"
    trail = ""
    trail_slot = "muted"

    prefix: list[tuple[str, str]] = []
    if not entry.enabled:
        badge = "off"
    elif entry.tier == "provider":
        badge = entry.provider_status or "provider"
        trail = "·"
    else:
        # Calls and stub visibility are independent: code can call a function by name.
        if entry.call_count:
            prefix.append((f"×{entry.call_count:,}  ", "state.attention"))
        if entry.tier == "sent":
            badge = "sandbox" if entry.name == code_tool else entry.direct_reason or "API"
            trail = _compact_tokens(entry.context_tokens)
            if entry.call_count:
                trail = f"{trail:>8}"
        else:
            if removing:
                badge = "- remove"
                badge_slot = "state.attention"
            elif entry.in_draft:
                badge = "in draft"
                badge_slot = "focus"
            elif entry.direct_reason:
                badge = "API + code"
            if entry.changed:
                badge = f"{badge} · changed" if badge else "changed"
                badge_slot = "state.attention"
            glyphs = resolve_glyph_set()
            if entry.stub_in_context:
                prefix.append((glyphs.done_dot, "focus"))
            else:
                prefix.append((glyphs.idle, "muted"))
            trail = f"+{entry.net_tokens}".rjust(7)
            if entry.net_tokens >= LARGE_STUB_TOKENS:
                trail_slot = "state.attention"

    return SheetRow(
        key=f"entry:{group_key}:{entry.tier}:{label}",
        label=label,
        meta="",
        badge=badge,
        badge_slot=badge_slot,
        depth=depth,
        folded=None,
        marked=marked,
        square_mark=True,
        trail_prefix=tuple(prefix),
        dim=not entry.enabled,
        trail=trail,
        trail_slot=trail_slot,
    )


def _tool_detail(entry: ToolEntry, *, scroll: int, code_tool: str | None = None) -> SheetDetail:
    muted_s = resolve_style("muted")
    title = f"^tool:{entry.python_name}" if entry.stageable and entry.python_name else entry.name
    tier = {"sent": "API", "callable": "late" if entry.late else "upfront"}.get(
        entry.tier, entry.tier
    )
    meta_parts = [tier] if entry.source == entry.tier else [entry.source, tier]
    if entry.stageable:
        meta_parts.append(f"+{entry.net_tokens} tok")
    elif entry.tier == "sent" and entry.context_tokens:
        meta_parts.append(f"{_compact_tokens(entry.context_tokens)} tok/turn")
    elif entry.tier == "provider" and entry.provider_status:
        meta_parts.append(entry.provider_status)

    lines: list[Text] = []
    if entry.tier != "provider" and entry.enabled:
        if entry.name == code_tool:
            lines.append(
                Text("API tool · upfront stubs are part of its description", style=muted_s)
            )
        if entry.discovered:
            lines.append(Text("Discovered: search_tools returned the definition", style=muted_s))
        if entry.changed:
            lines.append(Text("Definition changed since it was shown to the model", style=muted_s))
        elif entry.deferred or entry.late:
            signature = (
                "In context: model has the signature"
                if entry.seen
                else "Not in context: model lacks the signature"
            )
            lines.append(Text(signature, style=muted_s))
        elif entry.stub_in_context:
            lines.append(
                Text("In context: stub included in the sandbox description", style=muted_s)
            )
        lines.append(Text(f"Called ×{entry.call_count:,} in retained history", style=muted_s))
        lines.append(Text(""))
    if entry.python_name and entry.name != entry.python_name:
        lines.append(Text(f"tool  {entry.name}", style=muted_s))
        lines.append(Text(""))
    if entry.direct_reason:
        lines.append(Text(f"direct: {entry.direct_reason}", style=muted_s))

    reflowed = format_stub_for_width(entry.stub, 68)
    if reflowed.strip():
        hl = highlight_python_ansi16(reflowed)
        lines.extend(hl.split("\n"))
    if entry.description and entry.description not in entry.stub:
        lines.append(Text(""))
        for para in entry.description.splitlines():
            stripped = para.strip()
            if not stripped:
                lines.append(Text(""))
                continue
            for chunk in _wrap_cell_text(Text(stripped), 64):
                lines.append(Text(chunk.plain, style=muted_s))

    return SheetDetail(
        lines=tuple(lines),
        title=title,
        meta=" · ".join(meta_parts),
        scroll=scroll,
    )


@dataclass(frozen=True, slots=True)
class ToolSheetFollowup:
    """Follow-up slash command requested from ``ToolCapabilitySheet`` (e.g. jump to ``/helpers``)."""

    command: str


class ToolCapabilitySheet(FilterListNavMixin):
    """Unified interactive sheet for ``/tools``, ``/tools select``, and ``Alt+T`` staging."""

    def __init__(
        self,
        model: ToolCapabilityModel,
        *,
        intent: Literal["explore", "stage"] = "explore",
        draft: str = "",
        caret: int | None = None,
        initial_query: str = "",
        replace_partial: tuple[int, int] | None = None,
        on_toggle_plugin_tools: Callable[[str, bool], Awaitable[ToolCapabilityModel | str | None]]
        | None = None,
        on_refresh_mcp_cache: Callable[
            [str],
            Awaitable[
                ToolCapabilityModel | str | None | tuple[bool, ToolCapabilityModel | None, str]
            ],
        ]
        | None = None,
        is_turn_active: Callable[[], bool] | None = None,
        helper_count: int = 0,
    ) -> None:
        self._model = model
        self._intent: Literal["explore", "stage"] = intent
        self._draft = draft
        self._caret = len(draft) if caret is None else max(0, min(caret, len(draft)))
        self._replace_partial = replace_partial
        self._on_toggle_plugin_tools = on_toggle_plugin_tools
        self._on_refresh_mcp_cache = on_refresh_mcp_cache
        self._is_turn_active = is_turn_active
        self._helper_count = max(0, helper_count)

        self._tool_filter = _ToolFilter.ALL
        self._initial_staged: frozenset[str] = frozenset(
            entry.python_name
            for group in model.groups
            for entry in group.entries
            if entry.in_draft and entry.stageable and entry.python_name
        )
        self._staged: set[str] = set(self._initial_staged)
        # When opened from a partial ^tool: mention (Alt+T), start with list focus so
        # Space immediately stages the top match while typing still appends to _query.
        initial_focus: Literal["filter", "list"] = (
            "filter" if (initial_query and replace_partial is None) else "list"
        )
        self._nav = FilterListNav(
            query=initial_query,
            focus=initial_focus,
            page_step=_PAGE_STEP,
        )
        self._show_detail = True
        self._folded_groups: set[str] = {
            group.key
            for group in model.groups
            if group.kind == "plugin" and group.plugin is not None and not group.plugin.enabled
        }
        self._status = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"

        tabs = self._tabs()
        self._active_tab: str = self._default_tab_key(tabs)
        self._nav.cursor = self._first_leaf_index(self._visible_rows())

    @property
    def focus(self) -> Literal["filter", "list"]:
        """Current Smart-Space focus (``"filter"`` while typing, ``"list"`` while browsing)."""
        return self._focus

    def focus_tool(self, entry: ToolEntry) -> None:
        """Select the corresponding row when arriving from the server inspector."""
        for index, row in enumerate(self._visible_rows()):
            if row.entry and (row.entry.name, row.entry.tier) == (entry.name, entry.tier):
                self._cursor = index
                return

    @property
    def has_stageable_tools(self) -> bool:
        """True if at least one tool in the current model can be staged into a draft."""
        return any(
            entry.stageable and bool(entry.python_name)
            for group in self._model.groups
            for entry in group.entries
        )

    @property
    def replace_partial(self) -> tuple[int, int] | None:
        """Character range of the partial ``^tool:`` token captured on open, if any."""
        return self._replace_partial

    @property
    def partial_token_text(self) -> str | None:
        """Exact substring at ``replace_partial`` in the captured draft, if set."""
        if self._replace_partial is None:
            return None
        start, end = self._replace_partial
        if 0 <= start <= end <= len(self._draft):
            return self._draft[start:end]
        return None

    def _turn_active(self) -> bool:
        return bool(self._is_turn_active()) if self._is_turn_active is not None else False

    def _can_jump_helpers(self) -> bool:
        return (
            self._helper_count > 0
            and self._intent == "explore"
            and self._staged == self._initial_staged
        )

    def _entry_by_python_name(self) -> dict[str, ToolEntry]:
        mapping: dict[str, ToolEntry] = {}
        for group in self._model.groups:
            for entry in group.entries:
                if entry.python_name:
                    mapping[entry.python_name] = entry
        return mapping

    def _tabs(self) -> tuple[tuple[str, int], ...]:
        entries = self._model.entries
        counts: dict[str, int] = dict.fromkeys(_TIER_ORDER, 0)
        for entry in entries:
            counts[entry.tier] += 1
        for key, state in _ACTIVITY_TABS.items():
            counts[key] = sum(map(state.matches, entries))
        tabs = [("all", len(entries))]
        tabs.extend((key, count) for key, count in counts.items() if count)
        return tuple(tabs)

    def _default_tab_key(self, tabs: Sequence[tuple[str, int]]) -> str:
        keys = [k for k, _ in tabs]
        if self._intent == "stage":
            if "searchable" in keys and self._model.has_deferred:
                return "searchable"
            if "callable" in keys and self._model.has_callable:
                return "callable"
        return keys[0] if keys else "all"

    def _active_tab_key(self, tabs: Sequence[tuple[str, int]] | None = None) -> str:
        resolved = self._tabs() if tabs is None else tabs
        if not resolved:
            return "all"
        keys = [k for k, _ in resolved]
        if self._active_tab in keys:
            return self._active_tab
        return keys[0]

    def _active_tab_index(self, tabs: Sequence[tuple[str, int]]) -> int:
        if not tabs:
            return 0
        active_key = self._active_tab_key(tabs)
        for idx, (k, _) in enumerate(tabs):
            if k == active_key:
                return idx
        return 0

    def _visible_rows(self) -> list[_DisplayRow]:
        tab = self._active_tab_key()
        activity = _ACTIVITY_TABS.get(tab)
        query = self._query.strip()
        rows: list[_DisplayRow] = []

        for group in self._model.groups:
            matching = [
                entry
                for entry in group.entries
                if (activity.matches(entry) if activity else tab == "all" or entry.tier == tab)
                and self._tool_filter.matches(entry)
                and (not query or entry.matches(query))
            ]
            # Always show configured plugin groups even if their tools are not yet on the surface
            empty_plugin_group = (
                not matching
                and self._tool_filter == _ToolFilter.ALL
                and group.kind == "plugin"
                and group.plugin is not None
                and tab in ("all", "searchable")
                and (not query or query.casefold() in group.key.casefold())
            )
            if not matching and not empty_plugin_group:
                continue

            tok_sum = sum(
                entry.context_tokens if group.kind == "sent" else entry.stub_tokens
                for entry in matching
            )
            rows.append(
                _DisplayRow(
                    group=group,
                    entry=None,
                    matching_count=len(matching),
                    matching_tokens=tok_sum,
                )
            )
            if group.key not in self._folded_groups:
                for entry in matching:
                    rows.append(_DisplayRow(group=group, entry=entry))

        return rows

    @staticmethod
    def _first_leaf_index(rows: Sequence[_DisplayRow]) -> int:
        for idx, item in enumerate(rows):
            if item.entry is not None:
                return idx
        return 0

    def _clamped_cursor(self, rows: Sequence[_DisplayRow]) -> int:
        if not rows:
            return 0
        return max(0, min(self._cursor, len(rows) - 1))

    def _current_display_row(self, rows: Sequence[_DisplayRow] | None = None) -> _DisplayRow | None:
        visible = self._visible_rows() if rows is None else rows
        if not visible:
            return None
        return visible[self._clamped_cursor(visible)]

    def _net_token_delta(self) -> int:
        by_py = self._entry_by_python_name()
        added = self._staged - self._initial_staged
        removed = self._initial_staged - self._staged
        add_tok = sum(by_py[name].net_tokens for name in added if name in by_py)
        rem_tok = sum(by_py[name].net_tokens for name in removed if name in by_py)
        return add_tok - rem_tok

    def _format_group_meta(self, item: _DisplayRow) -> str:
        group = item.group
        if group.kind == "sent":
            return f"{item.matching_count} · {_compact_tokens(item.matching_tokens)} tok/turn"
        if group.kind == "mcp":
            parts = ["mcp", f"{item.matching_count} fn"]
            badge = _mcp_cache_badge(group.cache)
            if badge:
                parts.append(badge)
            return " · ".join(parts)
        if group.kind == "plugin":
            n_fn = (
                len(group.plugin.tool_names)
                if group.plugin is not None and item.matching_count == 0
                else item.matching_count
            )
            state_lbl = (
                "● tools on" if (group.plugin is None or group.plugin.enabled) else "○ tools off"
            )
            return f"plugin · {n_fn} fn · {state_lbl}"
        if group.kind == "provider":
            return f"{item.matching_count} provider"
        return f"{item.matching_count} fn · {_compact_tokens(item.matching_tokens)} tok"

    def _to_sheet_row(self, item: _DisplayRow) -> SheetRow:
        if item.entry is None:
            group = item.group
            is_disabled_plugin = (
                group.kind == "plugin" and group.plugin is not None and not group.plugin.enabled
            )
            return SheetRow(
                key=f"group:{group.kind}:{group.key}",
                label="API tools" if group.kind == "sent" else group.key,
                meta=self._format_group_meta(item),
                depth=0,
                folded=group.key in self._folded_groups,
                marked=None,
                dim=is_disabled_plugin,
            )

        entry = item.entry
        return _tool_row(
            entry,
            group_key=f"{item.group.kind}:{item.group.key}",
            depth=1,
            code_tool=self._model.code_tool,
            marked=entry.python_name in self._staged if entry.stageable else None,
            removing=entry.python_name in self._initial_staged
            and entry.python_name not in self._staged,
        )

    def _build_detail(self, item: _DisplayRow | None) -> SheetDetail | None:
        if not self._show_detail or item is None:
            return None

        if item.entry is not None:
            return _tool_detail(
                item.entry, scroll=self._detail_scroll, code_tool=self._model.code_tool
            )

        muted_s = resolve_style("muted")
        text_s = resolve_style("text")
        strong_s = resolve_style("strong")

        group = item.group
        if group.kind == "plugin":
            p_state = group.plugin
            enabled = p_state.enabled if p_state is not None else True
            tool_names = (
                p_state.tool_names
                if p_state is not None
                else tuple(e.python_name or e.name for e in group.entries)
            )
            status_txt = "● tools on" if enabled else "○ tools off"
            lines = [
                Text(f"{status_txt} · {len(tool_names)} functions", style=strong_s),
                Text(""),
            ]
            if p_state is not None and p_state.config_path is not None:
                lines.append(
                    Text(
                        f"config   {p_state.config_path}  (plugins.{group.key}.tools)",
                        style=muted_s,
                    )
                )
            if tool_names:
                for chunk in _wrap_cell_text(Text(f"provides {' · '.join(tool_names)}"), 64):
                    lines.append(Text(chunk.plain, style=text_s))
            lines.append(Text(""))
            action_word = "disables" if enabled else "enables"
            lines.append(
                Text(f"ctrl+e {action_word} plugin tools (saved to config).", style=muted_s)
            )
            return SheetDetail(
                lines=tuple(lines),
                title=f"{group.key} · plugin",
                meta=status_txt,
                scroll=self._detail_scroll,
            )

        if group.kind == "mcp":
            cache = group.cache
            lines = [Text(f"MCP server · {item.matching_count} functions", style=strong_s)]
            if cache is not None:
                lines.append(Text(""))
                lines.append(Text(f"mode       {cache.mode}", style=text_s))
                if cache.ttl_ms is not None:
                    lines.append(Text(f"ttl        {cache.ttl_ms} ms", style=text_s))
                if cache.fetched_at is not None:
                    age = _cache_age_seconds(cache.fetched_at)
                    lines.append(Text(f"catalog    {_format_age(age)} old", style=text_s))
                lines.append(
                    Text(
                        f"refreshes  {cache.refreshes} · stale rejections {cache.stale_rejections}",
                        style=muted_s,
                    )
                )
                if cache.last_event:
                    lines.append(Text(f"last       {cache.last_event}", style=muted_s))
            lines.append(Text(""))
            lines.append(Text("ctrl+r refreshes this server's tool cache.", style=muted_s))
            return SheetDetail(
                lines=tuple(lines),
                title=f"{group.key} · mcp",
                meta=_mcp_cache_badge(cache),
                scroll=self._detail_scroll,
            )

        title = "API tools" if group.kind == "sent" else group.key
        lines = [
            Text(
                f"{title} · {item.matching_count} tools · {_compact_tokens(item.matching_tokens)} tok",
                style=text_s,
            )
        ]
        if group.kind == "sent":
            lines.append(Text(""))
            lines.append(Text("Calls use the names recorded in retained history.", style=muted_s))
            lines.append(
                Text("Direct MCP aliases may not match the listed tool name.", style=muted_s)
            )
        if group.kind == "builtin":
            lines.append(Text(""))
            lines.append(
                Text("Use /image-gen to configure built-in image generation tools.", style=muted_s)
            )
        return SheetDetail(
            lines=tuple(lines),
            title=title,
            meta="" if group.kind == "sent" else group.kind,
            scroll=self._detail_scroll,
        )

    def _build_summary(self, cols: int) -> str:
        staging_active = self._intent == "stage" or self._staged != self._initial_staged
        if staging_active:
            net = self._net_token_delta()
            sign = "+" if net >= 0 else "-"
            before = self._model.surface_tokens
            after = max(0, before + net)
            new_count = len(self._staged - self._initial_staged)
            if new_count > 0 and new_count != len(self._staged):
                staged_lbl = f"staged {len(self._staged)} ({new_count} new)"
            else:
                staged_lbl = f"staged {len(self._staged)}"
            parts = [staged_lbl, f"{sign}{abs(net)} tok"]
            if before > 0 or after > 0:
                parts.append(f"turn surface {_compact_tokens(before)} → {_compact_tokens(after)}")
            if net >= LARGE_STUB_TOKENS:
                parts.append("◆ large definitions")
            return " · ".join(parts)

        entries = self._model.entries
        parts = [] if self._model.code_tool else [f"{len(entries)} tools"]
        sent_group_tokens = sum(
            entry.context_tokens
            for g in self._model.groups
            if g.kind == "sent"
            for entry in g.entries
        )
        sent_tokens = sent_group_tokens or self._model.surface_tokens
        if sent_tokens:
            parts.append(f"API {_compact_tokens(sent_tokens)} tok/turn")
        if self._model.searchable_tokens:
            parts.append(f"{_compact_tokens(self._model.searchable_tokens)} on demand")
        return _tool_summary(entries, " · ".join(parts), cols - 15)

    def _build_echo(self) -> str | None:
        if not self._draft and self._staged == self._initial_staged:
            return None
        added = tuple(sorted(self._staged - self._initial_staged))
        removed = tuple(sorted(self._initial_staged - self._staged))
        preview, _ = restage_tool_mentions(
            self._draft,
            self._caret,
            added=added,
            removed=removed,
            replace_partial=self._replace_partial,
        )
        return preview or None

    def _enter_inspects(self, cur: _DisplayRow | None) -> bool:
        return (
            self._intent == "explore"
            and self._staged == self._initial_staged
            and (cur is None or (cur.entry is not None and not cur.entry.stageable))
        )

    def _build_hints(self, cur: _DisplayRow | None) -> tuple[SheetHint, ...]:
        on_group = cur is not None and cur.entry is None
        non_stageable_explore = self._enter_inspects(cur)
        turn_active = self._turn_active()

        if on_group:
            enter_verb = "fold"
        elif non_stageable_explore:
            enter_verb = "detail"
        else:
            enter_verb = "apply"

        space_item: SheetHint | None = None
        if cur is not None and (on_group or not non_stageable_explore):
            verb = "fold" if on_group else "toggle"
            space_item = (
                space_hint(verb)
                if _smart_space_should_toggle(self._query, self._focus)
                else action_hint("ctrl+space", verb, priority=PRIO_ACTION)
            )
        actions: list[SheetHint] = []
        if self._model.code_tool:
            actions.append(self._tool_filter.hint())
        if self._can_jump_helpers():
            actions.append(action_hint("ctrl+o", f"helpers ({self._helper_count})"))
        if cur is not None:
            if cur.entry is not None:
                actions.append(action_hint("ctrl+y", "copy definition"))
            if cur.group.kind == "plugin":
                enabled = cur.group.plugin.enabled if cur.group.plugin is not None else True
                actions.append(
                    action_hint(
                        "ctrl+e",
                        "after turn"
                        if turn_active
                        else ("disable tools" if enabled else "enable tools"),
                    )
                )
            elif cur.group.kind == "mcp":
                actions.append(
                    action_hint("ctrl+r", "after turn" if turn_active else "refresh cache")
                )
        return list_hints(
            enter=enter_verb,
            space=space_item,
            actions=actions,
            detail=True,
            show_scroll=self._show_detail,
            has_query=bool(self._query),
        )

    def frame(self, *, cols: int = 120) -> SheetFrame:
        visible = self._visible_rows()
        cursor = self._clamped_cursor(visible)
        self._cursor = cursor
        cur = visible[cursor] if visible else None

        raw_tabs = self._tabs()
        labels = {"sent": "API", **_ACTIVITY_TABS}
        if not any(e.late and e.tier == "callable" for e in self._model.entries):
            labels["callable"] = "upfront"
        tabs = tuple(SheetTab(label=labels.get(k, k), badge=str(cnt), key=k) for k, cnt in raw_tabs)
        active_tab = self._active_tab_index(raw_tabs)
        detail = self._build_detail(cur)

        return SheetFrame(
            title="tools · stage" if self._intent == "stage" else "tools",
            summary=self._build_summary(cols),
            rows=tuple(self._to_sheet_row(item) for item in visible),
            cursor=cursor,
            query=self._query,
            query_label="filter"
            if self._tool_filter == _ToolFilter.ALL
            else f"filter · {self._tool_filter}",
            query_placeholder="type to filter tools…",
            status=self._status,
            status_kind=self._status_kind,
            hints=self._build_hints(cur),
            enter_inspects=self._enter_inspects(cur),
            empty_message="no matching tools",
            tabs=tabs,
            active_tab=active_tab,
            detail=detail,
            echo=self._build_echo(),
            echo_label="draft",
            tall=True,
            fill_height=True,
        )

    def _toggle_current(self) -> None:
        visible = self._visible_rows()
        cur = self._current_display_row(visible)
        if cur is None:
            return
        if cur.entry is None:
            key = cur.group.key
            if key in self._folded_groups:
                self._folded_groups.discard(key)
            else:
                self._folded_groups.add(key)
            self._focus = "list"
            return

        entry = cur.entry
        if not entry.stageable or not entry.python_name:
            if not entry.enabled:
                self._status = f"{entry.name} is disabled · ctrl+e on {entry.source} to enable"
            elif entry.tier == "provider":
                self._status = f"{entry.name} is a provider-hosted tool"
            else:
                self._status = f"{entry.name} is already sent directly to the model"
            self._status_kind = "info"
            self._focus = "list"
            return

        py_name = entry.python_name
        if py_name in self._staged:
            self._staged.remove(py_name)
            self._status = f"{py_name} unstaged"
        else:
            self._staged.add(py_name)
            self._status = f"{py_name} staged · +{entry.net_tokens} tok"
        self._status_kind = "info"
        self._focus = "list"

    def _handle_space(self) -> None:
        if _smart_space_should_toggle(self._query, self._focus):
            self._toggle_current()
        else:
            self._query += " "
            self._focus = "filter"
            self._cursor = self._first_leaf_index(self._visible_rows())
            self._detail_scroll = 0

    def handle(self, event: InputEvent) -> SheetStep[ToolStagingResult | ToolSheetFollowup | None]:
        self._status = ""

        if isinstance(event, PasteEvent):
            clean = " ".join(event.text.splitlines()).strip()
            if self._nav.append_query(clean):
                self._cursor = self._first_leaf_index(self._visible_rows())
            return SheetStep()

        if isinstance(event, TextEvent):
            for ch in event.text:
                if ch == "?" and not self._query:
                    self._show_detail = not self._show_detail
                    self._detail_scroll = 0
                elif ch == " ":
                    self._handle_space()
                elif ch.isprintable() and self._nav.append_query(ch):
                    self._cursor = self._first_leaf_index(self._visible_rows())
            return SheetStep()

        if not isinstance(event, KeyEvent):
            return SheetStep()

        name = event.name
        if name == "ctrl_c":
            return SheetStep(done=True, result=None)
        if name == "ctrl_d":
            if self._query:
                return SheetStep()
            return SheetStep(done=True, result=None)
        if name == "escape":
            if self._nav.clear_query():
                self._cursor = self._first_leaf_index(self._visible_rows())
                return SheetStep()
            return SheetStep(done=True, result=None)
        if name == "f1":
            self._show_detail = not self._show_detail
            self._detail_scroll = 0
            return SheetStep()

        if name == "ctrl_f" and self._model.code_tool:
            self._tool_filter = self._tool_filter.advance()
            self._cursor = self._first_leaf_index(self._visible_rows())
            self._detail_scroll = 0
            return SheetStep()

        if name == "ctrl_o" and self._can_jump_helpers():
            return SheetStep(done=True, result=ToolSheetFollowup("/helpers"))

        if name == "ctrl_space":
            self._toggle_current()
            return SheetStep()

        if name == "space":
            self._handle_space()
            return SheetStep()

        tabs = self._tabs()
        if (next_tab := step_tab_index(self._active_tab_index(tabs), len(tabs), event)) is not None:
            self._active_tab = tabs[next_tab][0]
            self._cursor = self._first_leaf_index(self._visible_rows())
            self._detail_scroll = 0
            return SheetStep()

        scroll_delta = detail_scroll_delta(
            event,
            line_step=_DETAIL_LINE_STEP,
            page_step=_DETAIL_PAGE_STEP,
        )
        if scroll_delta is not None:
            self._detail_scroll = max(0, self._detail_scroll + scroll_delta)
            return SheetStep()

        visible = self._visible_rows()
        if self._nav.handle_nav_key(name, len(visible), row_index=event.row_index):
            return SheetStep()

        handled, mutated = self._nav.handle_filter_key(name)
        if handled:
            if mutated:
                self._cursor = self._first_leaf_index(self._visible_rows())
            return SheetStep()

        if name == "ctrl_y":
            from fast_agent.ui.live.clipboard import copy_text_with_fallback_file

            cur = self._current_display_row(visible)
            if cur is not None and cur.entry is not None:
                ok, msg = copy_text_with_fallback_file(
                    cur.entry.stub or cur.entry.name, label="tool definition"
                )
                self._status = msg
                self._status_kind = "info" if ok or msg.startswith("saved to ") else "error"
            return SheetStep()

        if name == "ctrl_e":
            cur = self._current_display_row(visible)
            if cur is None:
                return SheetStep()
            if cur.group.kind == "plugin" and cur.group.plugin is not None:
                if self._turn_active():
                    self._status = "wait for active turn to finish"
                    self._status_kind = "info"
                    return SheetStep()
                plugin_name = cur.group.plugin.plugin_name
                target_enabled = not cur.group.plugin.enabled
                toggle_cb = self._on_toggle_plugin_tools
                if toggle_cb is None:
                    self._status = f"plugin tools toggle unavailable for {plugin_name}"
                    self._status_kind = "info"
                    return SheetStep()

                async def _toggle_effect() -> None:
                    res = await toggle_cb(plugin_name, target_enabled)
                    state_word = "enabled" if target_enabled else "disabled"
                    if isinstance(res, ToolCapabilityModel):
                        self._model = res
                        if target_enabled:
                            self._folded_groups.discard(plugin_name)
                        else:
                            self._folded_groups.add(plugin_name)
                        self._status = f"{plugin_name} tools {state_word}"
                    elif isinstance(res, str):
                        self._status = res
                    else:
                        self._status = f"{plugin_name} tools {state_word}"
                    self._status_kind = "info"

                return SheetStep(effect=_toggle_effect)
            if cur.group.kind == "mcp":
                self._status = "MCP tools follow the server · use /mcp to detach"
                self._status_kind = "info"
                return SheetStep()
            return SheetStep()

        if name == "ctrl_r":
            cur = self._current_display_row(visible)
            if cur is None or cur.group.kind != "mcp":
                return SheetStep()
            if self._turn_active():
                self._status = "wait for active turn to finish"
                self._status_kind = "info"
                return SheetStep()
            server_name = cur.group.key
            refresh_cb = self._on_refresh_mcp_cache
            if refresh_cb is None:
                self._status = f"cache refresh unavailable for {server_name}"
                self._status_kind = "info"
                return SheetStep()

            async def _refresh_effect() -> None:
                res = await refresh_cb(server_name)
                if isinstance(res, tuple) and len(res) == 3:
                    ok, updated_model, msg = res
                    if isinstance(updated_model, ToolCapabilityModel):
                        self._model = updated_model
                    self._status = msg or (
                        f"{server_name} tools refreshed" if ok else f"{server_name} refresh failed"
                    )
                    self._status_kind = "info" if ok else "error"
                elif isinstance(res, ToolCapabilityModel):
                    self._model = res
                    self._status = f"{server_name} tools refreshed"
                    self._status_kind = "info"
                elif isinstance(res, str):
                    self._status = res
                    self._status_kind = "info"
                else:
                    self._status = f"{server_name} tools refreshed"
                    self._status_kind = "info"

            return SheetStep(effect=_refresh_effect)

        if name == "enter":
            cur = self._current_display_row(visible)
            if cur is not None and cur.entry is None:
                self._toggle_current()
                return SheetStep()
            if (
                self._staged == self._initial_staged
                and cur is not None
                and cur.entry is not None
                and cur.entry.stageable
                and cur.entry.python_name
            ):
                self._staged.add(cur.entry.python_name)
            added = tuple(sorted(self._staged - self._initial_staged))
            removed = tuple(sorted(self._initial_staged - self._staged))
            if self._intent == "stage" or added or removed:
                return SheetStep(done=True, result=ToolStagingResult(added=added, removed=removed))
            self._show_detail = not self._show_detail
            self._detail_scroll = 0
            return SheetStep()

        return SheetStep()


def _event_row(item: EventsPickerItem, *, marked: bool, scoped: bool = False) -> SheetRow:
    label = item.name if scoped else f"{item.server_name}/{item.name}"
    sub = item.subscription
    if sub is not None:
        mode = "wake" if sub.wake else "passive"
        meta = f"{mode} · {sub.delivered} delivered · {sub.status}"
        if scoped and sub.arguments:
            label += f" ({item.arguments_text})"
        return SheetRow(
            key=item.row_key,
            label=label,
            marked=marked,
            meta=meta,
            dim=item.is_dimmed,
            trail=sub.delivery if scoped else "",
        )
    req = item.required_args
    req_txt = f"({', '.join(f'{a}*' for a in req)})" if req else ""
    delivery = "/".join(item.descriptor.delivery) if item.descriptor else ""
    desc = (item.descriptor.description or "").strip() if item.descriptor else ""
    return SheetRow(
        key=item.row_key,
        label=label,
        marked=marked,
        meta=" · ".join(p for p in (req_txt, delivery, desc) if p),
        dim=item.is_dimmed,
    )


class EventsPickerSheet:
    """Interactive live sheet for ``/events`` and ``/events select``."""

    def __init__(
        self,
        *,
        manager: EventsPickerManager,
        descriptors_by_server: Mapping[str, Sequence[EventDescriptor]],
        is_turn_active: Callable[[], bool] | None = None,
    ) -> None:
        self.controller = EventsPickerController(
            manager=manager,
            descriptors_by_server=descriptors_by_server,
        )
        self.state = self.controller.state
        self._show_preview = False
        self._compact = False
        self._focus: Literal["filter", "list"] = "list"
        self._is_turn_active = is_turn_active
        self._finish_callback: Callable[[EventsPickerResult | None], None] | None = None

    def _turn_active(self) -> bool:
        return bool(self._is_turn_active()) if self._is_turn_active is not None else False

    def set_viewport(self, cols: int, rows: int) -> None:
        self._compact = compact_viewport(cols, rows)

    def _guard_mutation(self) -> bool:
        if self._turn_active():
            self.state.status_message = "wait for active turn to finish"
            return True
        return False

    def set_finish_callback(self, cb: Callable[[EventsPickerResult | None], None]) -> None:
        self._finish_callback = cb

    def on_effect_error(self, exc: Exception) -> None:
        self.state.status_message = f"Error: {exc}"

    def _build_hints(self) -> tuple[SheetHint, ...]:
        st, cur = self.state, self.state.current
        turn_active = self._turn_active()
        enter_verb: str | None = None
        if cur is None or cur.is_subscribed:
            enter_verb = "close"
        elif cur.is_subscribable:
            if cur.prefill_command():
                enter_verb = "prefill"
            elif not turn_active:
                enter_verb = "subscribe"

        space_verb = (
            None
            if turn_active
            else (
                "unsub"
                if (cur is not None and cur.is_active and cur.subscription is not None)
                else (
                    "sub"
                    if (
                        cur is not None
                        and cur.kind == "available"
                        and cur.is_subscribable
                        and not cur.prefill_command()
                    )
                    else None
                )
            )
        )
        space_item = (
            (
                space_hint(space_verb)
                if _smart_space_should_toggle(st.query, self._focus)
                else action_hint("ctrl+space", space_verb, priority=PRIO_ACTION)
            )
            if space_verb is not None
            else None
        )
        actions: list[SheetHint] = []
        if (
            not turn_active
            and not st.query
            and cur is not None
            and cur.is_subscribed
            and cur.subscription is not None
            and cur.is_active
        ):
            actions.append(action_hint("w", "wake"))
            if cur.is_pollable or cur.descriptor is None:
                actions.append(action_hint("p", "poll"))
        return list_hints(
            enter=enter_verb,
            space=space_item,
            actions=actions,
            detail=True,
            has_query=bool(st.query),
        )

    def frame(self) -> SheetFrame:
        st = self.state
        tabs = tuple(
            SheetTab(
                label=g,
                badge=str(
                    len(
                        st.subscriptions
                        if g == SUBSCRIBED_GROUP
                        else st.available_by_server.get(g, ())
                    )
                ),
                key=g,
            )
            for g in st.groups
        )
        active_tab = st.group_index % len(st.groups) if st.groups else 0
        visible = st.visible
        rows = tuple(_event_row(item, marked=st.is_item_subscribed(item)) for item in visible)

        preview: tuple[Text, ...] = ()
        detail = None
        if (self._compact or self._show_preview) and st.current is not None:
            muted_s = resolve_style("muted")
            detail_lines = [
                Text(ln.rstrip(), style=muted_s)
                for ln in format_event_detail_text(st.current).splitlines()
                if ln.strip()
            ]
            if self._compact:
                detail = SheetDetail(lines=detail_lines)
            else:
                preview = tuple(detail_lines[:6])

        empty_msg = (
            "no subscriptions yet — press tab to browse server events"
            if st.group == SUBSCRIBED_GROUP and not st.query
            else "no matching events"
        )
        return SheetFrame(
            title="events",
            summary=f"{len(visible)} shown",
            tabs=tabs,
            active_tab=active_tab,
            query=st.query,
            query_placeholder="type to filter events…",
            rows=rows,
            cursor=st.cursor,
            preview=preview,
            detail=detail,
            status=st.status_message or (st.current.argument_hint if st.current else ""),
            status_kind=_events_status_kind(st.status_message),
            hints=self._build_hints(),
            empty_message=empty_msg,
            fill_height=True,
        )

    def _space_step(self, item: EventsPickerItem) -> SheetStep[EventsPickerResult | None]:
        if item.is_active and item.subscription is not None:
            if self._guard_mutation():
                return SheetStep()
            sub_key = item.subscription.key
            return SheetStep(effect=lambda: self.controller.unsubscribe_item(sub_key))
        if item.kind == "available":
            if not item.is_subscribable:
                self.state.status_message = f"{item.name} is not subscribable"
                return SheetStep()
            if item.prefill_command():
                self.state.status_message = (
                    "" if item.argument_hint else "press enter to fill required arguments in prompt"
                )
                return SheetStep()
            if self._guard_mutation():
                return SheetStep()

            async def _sub() -> None:
                await self.controller.subscribe_item(item)

            return SheetStep(effect=_sub)
        return SheetStep()

    def _handle_space(self) -> SheetStep[EventsPickerResult | None]:
        st = self.state
        if _smart_space_should_toggle(st.query, self._focus):
            self._focus = "list"
            return self._space_step(st.current) if st.current is not None else SheetStep()
        st.type_text(" ")
        self._focus = "filter"
        return SheetStep()

    def handle(self, event: InputEvent) -> SheetStep[EventsPickerResult | None] | None:
        st = self.state
        if isinstance(event, PasteEvent):
            clean = " ".join(event.text.splitlines()).strip()
            if clean:
                st.type_text(clean)
                self._focus = "filter"
            return SheetStep()

        if isinstance(event, TextEvent):
            for ch in event.text:
                if ch == "?" and not st.query:
                    self._show_preview = not self._show_preview
                elif ch == " ":
                    step = self._handle_space()
                    if step.effect is not None or step.done:
                        return step
                elif (
                    not st.query
                    and st.current is not None
                    and st.current.is_subscribed
                    and st.current.subscription is not None
                    and ch in ("x", "w", "p")
                ):
                    sub = st.current.subscription
                    if ch == "x":
                        if self._guard_mutation():
                            return SheetStep()
                        return SheetStep(effect=lambda: self.controller.unsubscribe_item(sub.key))
                    if st.current.is_active:
                        if self._guard_mutation():
                            return SheetStep()
                        if ch == "w":
                            return SheetStep(effect=lambda: self.controller.toggle_wake_item(sub))
                        self.controller.poll_item(sub)
                        return SheetStep()
                elif ch.isprintable() and not ch.isspace():
                    st.type_text(ch)
                    self._focus = "filter"
            return SheetStep()

        name = event.name
        if name == "ctrl_c":
            return SheetStep(done=True, result=None)
        if name == "ctrl_d":
            if st.query:
                return SheetStep()
            return SheetStep(done=True, result=None)
        if name == "escape":
            if st.query:
                st.clear_query()
                self._focus = "list"
                return SheetStep()
            return SheetStep(done=True, result=None)
        if name == "f1":
            self._show_preview = not self._show_preview
            return SheetStep()
        if name == "enter":
            action, payload = st.enter_action()
            if action == "close":
                return SheetStep(done=True, result=EventsPickerResult())
            if action == "prefill" and payload is not None:
                return SheetStep(done=True, result=EventsPickerResult(buffer_prefill=payload))
            if action == "subscribe" and st.current is not None:
                if self._guard_mutation():
                    return SheetStep()
                target = st.current

                async def _sub_and_finish() -> None:
                    res = await self.controller.subscribe_item(target)
                    if res is not None and self._finish_callback is not None:
                        self._finish_callback(res)

                return SheetStep(effect=_sub_and_finish)
            return SheetStep()
        if name == "ctrl_space":
            self._focus = "list"
            return self._space_step(st.current) if st.current is not None else SheetStep()
        if name == "space":
            return self._handle_space()
        if name == "delete":
            if st.current and st.current.is_subscribed and st.current.subscription:
                if self._guard_mutation():
                    return SheetStep()
                sub_key = st.current.subscription.key
                return SheetStep(effect=lambda: self.controller.unsubscribe_item(sub_key))
            return SheetStep()
        cur_tab = st.group_index % len(st.groups) if st.groups else 0
        if (next_tab := step_tab_index(cur_tab, len(st.groups), event)) is not None:
            st.group_index = next_tab
            st.cursor = 0
            self._focus = "list"
            return SheetStep()
        new_cursor = step_list_cursor(
            st.cursor, len(st.visible), name, page_step=_PAGE_STEP, row_index=event.row_index
        )
        if new_cursor is not None:
            st.move_to(new_cursor)
            self._focus = "list"
            return SheetStep()
        if name == "backspace":
            st.backspace()
            self._focus = "filter" if st.query else "list"
            return SheetStep()
        if name == "ctrl_u":
            st.clear_query()
            self._focus = "list"
            return SheetStep()
        if name == "ctrl_w":
            edited = apply_single_line_edit_key(st.query, len(st.query), "ctrl_w")
            if edited is not None:
                new_q, _, _ = edited
                if new_q != st.query:
                    st.clear_query()
                    if new_q:
                        st.type_text(new_q)
            self._focus = "filter" if st.query else "list"
            return SheetStep()
        return SheetStep()


@dataclass(frozen=True, slots=True)
class _McpPromptEntry:
    name: str
    title: str = ""
    description: str = ""
    required_args: tuple[str, ...] = ()
    optional_args: tuple[str, ...] = ()
    arg_details: tuple[tuple[str, str, bool], ...] = ()


@dataclass(frozen=True, slots=True)
class _McpResourceEntry:
    uri: str
    name: str = ""
    description: str = ""
    mime_type: str = ""
    size: int | None = None
    is_template: bool = False


def _clean_single_line(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _normalize_mcp_prompt(raw: Any) -> _McpPromptEntry | None:
    if isinstance(raw, dict):
        name = _clean_single_line(raw.get("name"))
        title = _clean_single_line(raw.get("title"))
        description = _clean_single_line(raw.get("description"))
        raw_args = raw.get("arguments")
    else:
        name = _clean_single_line(getattr(raw, "name", None))
        title = _clean_single_line(getattr(raw, "title", None))
        description = _clean_single_line(getattr(raw, "description", None))
        raw_args = getattr(raw, "arguments", None)
    if not name:
        return None
    req: list[str] = []
    opt: list[str] = []
    details: list[tuple[str, str, bool]] = []
    if isinstance(raw_args, (list, tuple)):
        for arg in raw_args:
            if isinstance(arg, dict):
                a_name = _clean_single_line(arg.get("name"))
                a_desc = _clean_single_line(arg.get("description"))
                a_req = bool(arg.get("required"))
            else:
                a_name = _clean_single_line(getattr(arg, "name", None))
                a_desc = _clean_single_line(getattr(arg, "description", None))
                a_req = bool(getattr(arg, "required", False))
            if not a_name:
                continue
            if a_req:
                req.append(a_name)
            else:
                opt.append(a_name)
            details.append((a_name, a_desc, a_req))
    return _McpPromptEntry(
        name=name,
        title=title,
        description=description,
        required_args=tuple(req),
        optional_args=tuple(opt),
        arg_details=tuple(details),
    )


def _normalize_mcp_resource(raw: Any) -> _McpResourceEntry | None:
    if isinstance(raw, str):
        uri = raw.strip()
        return _McpResourceEntry(uri=uri) if uri else None
    if isinstance(raw, dict):
        uri_tmpl = raw.get("uri_template") or raw.get("uriTemplate")
        raw_uri = raw.get("uri")
        name = _clean_single_line(raw.get("name") or raw.get("title"))
        description = _clean_single_line(raw.get("description"))
        mime_type = _clean_single_line(raw.get("mime_type") or raw.get("mimeType"))
        raw_size = raw.get("size")
    else:
        uri_tmpl = getattr(raw, "uri_template", None) or getattr(raw, "uriTemplate", None)
        raw_uri = getattr(raw, "uri", None)
        name = _clean_single_line(getattr(raw, "name", None) or getattr(raw, "title", None))
        description = _clean_single_line(getattr(raw, "description", None))
        mime_type = _clean_single_line(
            getattr(raw, "mime_type", None) or getattr(raw, "mimeType", None)
        )
        raw_size = getattr(raw, "size", None)
    is_template = bool(uri_tmpl)
    uri = str(uri_tmpl if is_template else (raw_uri if raw_uri is not None else "")).strip()
    if not uri:
        return None
    size = raw_size if isinstance(raw_size, int) and not isinstance(raw_size, bool) else None
    return _McpResourceEntry(
        uri=uri,
        name=name,
        description=description,
        mime_type=mime_type,
        size=size,
        is_template=is_template,
    )


def _format_byte_size(size: int | None) -> str:
    if size is None or size < 0:
        return ""
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _format_prompt_trail(entry: _McpPromptEntry) -> str:
    req = len(entry.required_args)
    opt = len(entry.optional_args)
    if req and opt:
        return f"{req} req · {opt} opt"
    if req:
        return f"{req} req"
    if opt:
        return f"{opt} opt"
    return ""


def _server_has_resources(status: ServerStatus) -> bool:
    sc = status.server_capabilities
    return bool(sc is not None and sc.resources is not None)


@dataclass(slots=True)
class _McpToolList:
    catalog: tuple[ToolEntry, ...] = ()
    state: _ToolFilter = _ToolFilter.ALL
    loaded: bool = False
    empty_message: str = "loading…"

    @property
    def entries(self) -> tuple[ToolEntry, ...]:
        if self.state == _ToolFilter.ALL:
            return self.catalog
        return tuple(e for e in self.catalog if self.state.matches(e))

    @property
    def filterable(self) -> bool:
        return any(e.stageable for e in self.catalog)


@dataclass(slots=True)
class _McpSkillList:
    """One load of one server's skills and previews.

    A reload replaces the object, so results from an older load are discarded with it.
    """

    entries: tuple[McpRegistrySkill, ...] = ()
    loading: bool = True
    list_failed: bool = False
    error: str = ""
    open_uri: str | None = None
    previews: dict[str, str] = field(default_factory=dict)
    preview_errors: dict[str, str] = field(default_factory=dict)
    preview_requests: dict[str, object] = field(default_factory=dict)

    @property
    def empty_message(self) -> str:
        if self.loading:
            return "loading…"
        if self.error:
            return f"error loading skills: {sanitize_display_text(self.error[:500])}"
        if self.list_failed:
            return "server failed to list its skills — ctrl+r to retry"
        return "no skills"


@dataclass(slots=True)
class _McpEventList:
    controller: EventsPickerController | None = None
    error: str = ""
    selected: EventsPickerItem | None = None

    def reconcile(self) -> tuple[tuple[EventsPickerItem, ...], int]:
        """Follow the selected subscription, not its position in the live list."""
        if self.controller is None:
            return (), -1
        items = self.controller.server_items()
        cursor = 0
        if self.selected is not None:
            key = self.selected.row_key
            for index, item in enumerate(items):
                if item.row_key == key:
                    cursor = index
                    break
                # A toggle replaces the offer with its default subscription
                # (or vice versa), never with a different argument set.
                if item.name == self.selected.name and (
                    item.subscription is None
                    or (item.is_active and not item.subscription.arguments)
                ):
                    cursor = index
        self.selected = items[cursor] if items else None
        return items, cursor if items else -1

    @property
    def empty_message(self) -> str:
        if self.error:
            return f"error loading events: {sanitize_display_text(self.error[:500])}"
        return "loading…" if self.controller is None else "no events"


type _McpItemTab = Literal["tools", "prompts", "resources", "events", "skills"]
type _McpView = Literal["list", "connection", "activity", "cache"] | _McpItemTab
_ITEM_TABS: tuple[_McpItemTab, ...] = ("tools", "prompts", "resources", "events", "skills")
# SKILL.md is untrusted and re-wrapped every frame, so bound what a preview holds.
_SKILL_PREVIEW_MAX_CHARS = 40_000
_SKILL_PREVIEW_MAX_LINES = 1_000


def _bounded_skill_preview(text: str) -> str:
    # Sanitize before counting lines: it turns carriage returns into newlines.
    clean = sanitize_display_text(text[:_SKILL_PREVIEW_MAX_CHARS])
    lines = clean.split("\n")
    preview = "\n".join(lines[:_SKILL_PREVIEW_MAX_LINES])
    if len(text) > _SKILL_PREVIEW_MAX_CHARS or len(lines) > _SKILL_PREVIEW_MAX_LINES:
        preview += "\n… preview truncated"
    return preview


_CACHE_MODES: dict[str, ServerToolCacheMode] = {"t": "ttl", "o": "optimistic", "b": "bypass"}


def _statuses_by_key(statuses: Mapping[str, ServerStatus]) -> dict[str, ServerStatus]:
    return {status.server_key or name: status for name, status in statuses.items()}


class McpServerSheet:
    """Server list and tabbed inspector for ``/mcp`` and ``/mcp cache``."""

    def __init__(
        self,
        statuses: Mapping[str, ServerStatus],
        *,
        config: McpConfig | None = None,
        open_config: Callable[[str | None], Awaitable[str | None]] | None = None,
        refresh_status: Callable[[], Awaitable[dict[str, ServerStatus]]] | None = None,
        reconnect_server: Callable[[str], Awaitable[str | None]] | None = None,
        read_startups: Callable[[], tuple[StdioStartupProgress, ...]] | None = None,
        cache_action: Callable[[ToolsCacheQuery], Awaitable[str]] | None = None,
        read_context: Callable[[], Awaitable[dict[str, ToolContextCounts]]] | None = None,
        read_tools: Callable[[str], Awaitable[tuple[ToolEntry, ...]]] | None = None,
        list_prompts: Callable[[str], Awaitable[Sequence[Any]]] | None = None,
        list_resources: Callable[[str], Awaitable[Sequence[Any]]] | None = None,
        load_events: Callable[[str], Awaitable[EventsPickerController]] | None = None,
        event_snapshot: Callable[[str], EventServerSnapshot | None] | None = None,
        list_skills: Callable[[str, bool], Awaitable[McpSkillListSkillsResult]] | None = None,
        preview_skill: Callable[[str, str], Awaitable[str]] | None = None,
        is_skill_active: Callable[[str, str], bool] | None = None,
        template_expected: bool = False,
        copy_fn: Callable[[str, str], tuple[bool, str]] | None = None,
        is_turn_active: Callable[[], bool] | None = None,
    ) -> None:
        self._statuses = _statuses_by_key(statuses)
        self._config = config
        self._open_config = open_config
        self._ctrl_x_pending = False
        self._shortcuts = self._available_shortcuts()
        self._stale_cache: dict[str, str] = {}
        self._refresh_status = refresh_status
        self._reconnect_server = reconnect_server
        self._read_startups = read_startups
        self._cache_action = cache_action
        self._read_context = read_context
        self._context: dict[str, ToolContextCounts] = {}
        self._choosing_mode = False
        self._read_tools = read_tools
        self._tools = _McpToolList()
        self._show_tool_detail = True
        self._list_prompts = list_prompts
        self._list_resources = list_resources
        self._load_events = load_events
        self._event_snapshot = event_snapshot
        self._events: dict[str, _McpEventList] = {}
        self._event_mutations: set[str] = set()
        self._list_skills = list_skills
        self._preview_skill = preview_skill
        self._is_skill_active = is_skill_active
        self._template_expected = template_expected
        self._copy_fn = copy_fn
        self._is_turn_active = is_turn_active
        self._cursor = 0
        self._view: _McpView = "list"
        self._detail_scroll = 0
        self._item_cursor = 0
        self._show_item_detail = False
        self._item_detail_scroll = 0
        self._prompts_cache: dict[str, tuple[_McpPromptEntry, ...]] = {}
        self._prompts_loading: set[str] = set()
        self._prompts_error: dict[str, str] = {}
        self._resources_cache: dict[str, tuple[_McpResourceEntry, ...]] = {}
        self._resources_loading: set[str] = set()
        self._resources_error: dict[str, str] = {}
        self._skills: dict[str, _McpSkillList] = {}
        self._last_cols = 120
        self._compact = False
        self._status_msg = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"

    def _turn_active(self) -> bool:
        return bool(self._is_turn_active()) if self._is_turn_active is not None else False

    def _guard_mutation(self) -> bool:
        if self._turn_active():
            self._status_msg = "wait for active turn to finish"
            self._status_kind = "warning"
            return True
        return False

    def _available_shortcuts(self) -> tuple[McpServerConfig, ...]:
        if self._statuses or self._config is None:
            return ()
        return tuple(server for server in self._config.servers() if server.target_editable)

    def _landing_frame(self) -> SheetFrame:
        busy = self._turn_active()
        actions = []
        if not busy:
            actions.append(
                action_hint(
                    "c", "other target" if self._shortcuts else "connect", priority=PRIO_ACTION
                )
            )
        if self._open_config:
            actions.append(action_hint("f5", "MCP Config", priority=PRIO_ACTION))
        prompt = "No MCP servers connected."
        rows: list[SheetRow] = []
        preview: list[Text] = []
        if self._shortcuts:
            assert self._config is not None
            if not busy:
                prompt += " Enter prepares /connect with options."
            for index, server in enumerate(self._shortcuts):
                display = self._config.connection_display(server)
                rows.append(
                    SheetRow(
                        server.key,
                        server.label,
                        badge=server.launcher or server.transport or "",
                        meta=display.host or server.description or "",
                        trail=server.state,
                    )
                )
                if index == self._cursor and (auth := auth_line(display)):
                    preview = _wrap_cell_text(auth, max(1, self._last_cols - 4))
        else:
            rows.append(
                SheetRow(
                    "connect",
                    "Connect after this turn" if busy else "Connect now",
                    meta="URL, npx, uvx or server name",
                    trail="" if busy else "c",
                    dim=busy,
                )
            )
            if self._open_config:
                rows.append(
                    SheetRow("config", "MCP Config", meta="Add or edit saved servers", trail="F5")
                )
        return SheetFrame(
            title="mcp servers",
            summary=f"{len(rows)} configured" if self._shortcuts else "",
            rows=rows,
            cursor=self._cursor,
            prompt=prompt,
            preview=preview,
            status=self._status_msg or ("Turn in progress · inspect only" if busy else ""),
            status_kind=self._status_kind,
            hints=list_hints(
                move=len(rows) > 1,
                enter=None if busy else "prepare" if self._shortcuts else "open",
                actions=actions,
            ),
            tall=True,
            fill_height=True,
        )

    def _config_step(self) -> SheetStep[str | None]:
        open_config = self._open_config
        if open_config is None:
            return SheetStep()
        key = self._shortcuts[self._cursor].key if self._shortcuts else self._current_server_name()

        async def visit() -> None:
            selected = await open_config(key) or key
            # F5 can add, hide or connect a server. Refresh only the local inventory,
            # not the parent tab's tools, events or other lazily loaded data.
            await self._refresh_connections(preferred=selected)

        return SheetStep(effect=visit)

    def _landing_input(self, event: InputEvent) -> SheetStep[str | None]:
        if isinstance(event, TextEvent):
            return self._handle_common_letter(event.text.lower())
        if not isinstance(event, KeyEvent):
            return SheetStep()
        if event.name == "escape":
            return SheetStep(done=True)
        if event.name == "enter":
            if not self._shortcuts:
                return self._config_step() if self._cursor else self._handle_common_letter("c")
            if self._guard_mutation():
                return SheetStep()
            # /connect also accepts ad-hoc commands. Don't stage a vanished shortcut.
            selected = self._shortcuts[self._cursor]
            current = self._available_shortcuts()
            if selected not in current:
                self._shortcuts = current
                self._cursor = 0
                self._status_msg = "Configuration changed. Choose a server again."
                self._status_kind = "warning"
                return SheetStep()
            # As with /events, advance to the next token to reveal optional flags.
            return SheetStep(
                done=True, result=f"@prefill:{configured_connect_command(selected.key)} "
            )
        count = len(self._shortcuts) or (2 if self._open_config else 1)
        cursor = step_list_cursor(self._cursor, count, event.name, row_index=event.row_index)
        if cursor is not None:
            self._cursor = cursor
        return SheetStep()

    def _server_names(self) -> list[str]:
        return list(self._statuses.keys())

    def _current_server_name(self) -> str | None:
        names = self._server_names()
        if not names:
            return None
        return names[max(0, min(self._cursor, len(names) - 1))]

    def _set_view(self, view: _McpView) -> None:
        self._view = view
        self._choosing_mode = False
        self._detail_scroll = 0
        self._item_cursor = 0
        self._item_detail_scroll = 0

    def _select_server_by_name(self, srv: str, *, preserve_position: bool = False) -> None:
        """Reconcile the tab immediately, before another key can target the new server."""
        self._cursor = self._server_names().index(srv)
        if self._view != "list" and not any(
            tab.key == self._view for tab in self._detail_tabs_for(srv)
        ):
            self._set_view("connection")
        elif not preserve_position:
            self._set_view(self._view)

    async def _refresh_connections(self, *, preferred: str | None = None) -> None:
        updated = (
            _statuses_by_key(await self._refresh_status())
            if self._refresh_status
            else self._statuses
        )
        # Effects run asynchronously; preserve the selection at completion.
        selected = self._current_server_name()
        self._statuses = updated
        self._shortcuts = self._available_shortcuts()
        self._stale_cache.clear()
        if preferred in updated and preferred != selected:
            if self._view != "list":
                self._set_view("connection")
            self._select_server_by_name(preferred)
        elif selected is not None and selected in updated:
            self._select_server_by_name(selected, preserve_position=True)
        elif updated or self._shortcuts or selected or preferred:
            self._cursor = next(
                (i for i, row in enumerate(self._shortcuts) if row.key == preferred), 0
            )
            self._set_view("list")

    async def _reload_status(self) -> None:
        await self._refresh_connections()
        if self._view == "cache":
            await self._load_context()
        elif self._view == "tools" and (srv := self._current_server_name()) is not None:
            reload_tools = self._tools_loader(srv, refresh=True)
            await reload_tools()
        elif (
            self._view in ("events", "skills")
            and (srv := self._current_server_name()) is not None
            and (effect := self._maybe_fetch_tab(srv, self._view).effect) is not None
        ):
            await effect()

    def _detail_tabs_for(self, srv: str) -> tuple[SheetTab, ...]:
        tabs: list[SheetTab] = [
            SheetTab("connection", key="connection"),
            SheetTab("activity", key="activity"),
        ]
        st = self._statuses.get(srv)
        if st is not None and not st.startup_failure:
            if st.tool_cache is not None or srv in self._stale_cache:
                tabs.append(SheetTab("cache", key="cache"))
            count = st.tools_count
            if count is None and st.tool_cache is not None:
                count = st.tool_cache.tool_count
            if self._read_tools is not None and st.has_tools:
                if self._view == "tools" and self._tools.loaded:
                    count = len(self._tools.entries)
                badge = str(count) if count is not None else ""
                if self._view == "tools" and self._tools.state != _ToolFilter.ALL:
                    badge += f"/{len(self._tools.catalog)} · {self._tools.state}"
                tabs.append(SheetTab("tools", key="tools", badge=badge))
            if self._list_prompts is not None and st.has_prompts:
                if srv in self._prompts_cache:
                    p_badge = str(len(self._prompts_cache[srv]))
                elif st.prompts_count is not None:
                    p_badge = str(st.prompts_count)
                else:
                    p_badge = ""
                tabs.append(SheetTab("prompts", key="prompts", badge=p_badge))
            if self._list_resources is not None and _server_has_resources(st):
                r_badge = (
                    str(len(self._resources_cache[srv])) if srv in self._resources_cache else ""
                )
                tabs.append(SheetTab("resources", key="resources", badge=r_badge))
            if self._load_events is not None and st.mcp_events_enabled:
                events = self._events.get(srv)
                badge = ""
                if events and events.controller:
                    badge = str(len(events.controller.state.available_by_server[srv]))
                tabs.append(SheetTab("events", key="events", badge=badge))
            if self._list_skills is not None and st.mcp_skills_enabled:
                skills = self._skills.get(srv)
                s_count = st.skills_count
                if skills is not None and not skills.loading:
                    failed = skills.error or skills.list_failed
                    s_count = None if failed and not skills.entries else len(skills.entries)
                s_badge = str(s_count) if s_count is not None else ""
                tabs.append(SheetTab("skills", key="skills", badge=s_badge))
        return tuple(tabs)

    def _tools_loader(self, srv: str, *, refresh: bool = False) -> Callable[[], Awaitable[None]]:
        # Keep the list visible on refresh, never across server changes. Each load gets
        # a distinct snapshot so an older effect cannot overwrite a newer selection.
        snapshot = self._tools = replace(self._tools) if refresh else _McpToolList()

        async def load() -> None:
            assert self._read_tools is not None
            try:
                entries = await self._read_tools(srv)
            except Exception as exc:
                snapshot.catalog = ()
                snapshot.state = _ToolFilter.ALL
                snapshot.loaded = False
                snapshot.empty_message = f"error loading tools: {exc}"
                return
            if snapshot is not self._tools:
                return
            selected = self.current_tool()
            snapshot.catalog = entries
            if not snapshot.filterable:
                snapshot.state = _ToolFilter.ALL
            snapshot.loaded = True
            snapshot.empty_message = "no tools available to this agent"
            if selected is not None:
                for index, entry in enumerate(snapshot.entries):
                    if entry.name == selected.name:
                        self._item_cursor = index
                        break
                else:
                    self._item_detail_scroll = 0

        return load

    def _skills_loader(self, srv: str, *, refresh: bool) -> Callable[[], Awaitable[None]]:
        list_skills = self._list_skills
        assert list_skills is not None
        state = self._skills[srv] = _McpSkillList()

        async def load() -> None:
            try:
                result = await list_skills(srv, refresh)
                state.entries = result.skills
                state.list_failed = result.list_failed
            except Exception as exc:
                state.error = str(exc) or type(exc).__name__
            finally:
                state.loading = False

        return load

    def _maybe_fetch_tab(
        self,
        srv: str,
        tab: _McpItemTab,
        *,
        force: bool = False,
    ) -> SheetStep[str | None]:
        if tab == "tools":
            return SheetStep(effect=self._tools_loader(srv))
        if tab == "events":
            load_events = self._load_events
            if load_events is None or (not force and srv in self._events):
                return SheetStep()
            # Replacing the state isolates late responses after refresh/reconnect.
            previous = self._events.get(srv)
            events = self._events[srv] = _McpEventList(
                selected=previous.selected if previous else None
            )

            async def load() -> None:
                try:
                    events.controller = await load_events(srv)
                    events.reconcile()
                except Exception as exc:
                    events.error = str(exc) or type(exc).__name__

            return SheetStep(effect=load)
        if tab == "skills":
            if self._list_skills is None or (not force and srv in self._skills):
                return SheetStep()
            return SheetStep(effect=self._skills_loader(srv, refresh=force))
        if tab == "prompts":
            if self._list_prompts is None:
                return SheetStep()
            if not force and (srv in self._prompts_cache or srv in self._prompts_loading):
                return SheetStep()
            fn = self._list_prompts
            target_srv = srv
            self._prompts_loading.add(target_srv)
            self._prompts_error.pop(target_srv, None)
            if force:
                self._prompts_cache.pop(target_srv, None)

            async def _load_prompts() -> None:
                try:
                    raw = await fn(target_srv)
                    entries = tuple(
                        e for item in (raw or ()) if (e := _normalize_mcp_prompt(item)) is not None
                    )
                    self._prompts_cache[target_srv] = entries
                    self._prompts_error.pop(target_srv, None)
                except Exception as exc:
                    self._prompts_error[target_srv] = str(exc) or type(exc).__name__
                finally:
                    self._prompts_loading.discard(target_srv)

            return SheetStep(effect=_load_prompts)

        if self._list_resources is None:
            return SheetStep()
        if not force and (srv in self._resources_cache or srv in self._resources_loading):
            return SheetStep()
        fn = self._list_resources
        target_srv = srv
        self._resources_loading.add(target_srv)
        self._resources_error.pop(target_srv, None)
        if force:
            self._resources_cache.pop(target_srv, None)

        async def _load_resources() -> None:
            try:
                raw = await fn(target_srv)
                entries = tuple(
                    e for item in (raw or ()) if (e := _normalize_mcp_resource(item)) is not None
                )
                self._resources_cache[target_srv] = entries
                self._resources_error.pop(target_srv, None)
            except Exception as exc:
                self._resources_error[target_srv] = str(exc) or type(exc).__name__
            finally:
                self._resources_loading.discard(target_srv)

        return SheetStep(effect=_load_resources)

    async def open_cache(self) -> None:
        """Start /mcp cache at the first server with a local catalog."""
        for name, status in self._statuses.items():
            if status.tool_cache is not None and not status.startup_failure:
                self._select_server_by_name(name)
                self._set_view("cache")
                await self._load_context()
                return
        self._status_msg = "No local tool catalogs"

    async def _load_context(self) -> None:
        if self._read_context is not None:
            self._context = await self._read_context()

    def _switch_detail_tab(self, tab: _McpView) -> SheetStep[str | None]:
        srv = self._current_server_name()
        if srv is None or tab == self._view:
            return SheetStep()
        self._set_view(tab)
        if tab == "cache":
            return SheetStep(effect=self._load_context)
        if tab in _ITEM_TABS:
            return self._maybe_fetch_tab(srv, tab)
        return SheetStep()

    def _cycle_server(self, delta: int) -> SheetStep[str | None]:
        names = self._server_names()
        if len(names) <= 1:
            return SheetStep()
        srv = names[(self._cursor + delta) % len(names)]
        self._select_server_by_name(srv)
        if self._view in _ITEM_TABS:
            return self._maybe_fetch_tab(srv, self._view)
        return SheetStep()

    def _move_cursor(self, new_idx: int) -> None:
        names = self._server_names()
        if not names:
            self._cursor = 0
            self._detail_scroll = 0
            return
        clamped = max(0, min(len(names) - 1, new_idx))
        if clamped != self._cursor:
            self._cursor = clamped
            self._detail_scroll = 0

    def _build_inspections(self, glyphs: Any) -> dict[str, Any]:
        from fast_agent.ui.live.mcp_inspector import build_mcp_inspection

        return {
            name: build_mcp_inspection(
                name,
                st,
                template_expected=self._template_expected,
                glyphs=glyphs,
            )
            for name, st in self._statuses.items()
        }

    def _current_view_lines(self, srv: str, *, cols: int, glyphs: Any = None) -> tuple[Text, ...]:
        from fast_agent.ui.live.mcp_inspector import build_mcp_view_lines

        assert self._view in ("connection", "activity", "cache")
        if self._view == "cache" and srv in self._stale_cache:
            return (Text(self._stale_cache[srv]), Text("Reopen /mcp cache to reload diagnostics."))
        return build_mcp_view_lines(
            srv,
            self._statuses[srv],
            tab=self._view,
            context=self._context.get(srv),
            cols=cols,
            template_expected=self._template_expected,
            glyphs=glyphs,
        )

    def _scroll_detail(self, delta: int) -> None:
        srv = self._current_server_name()
        if (
            srv is None
            or srv not in self._statuses
            or self._view not in ("connection", "activity", "cache")
        ):
            return
        view_lines = self._current_view_lines(srv, cols=self._last_cols)
        max_scroll = max(0, len(view_lines) - 1)
        self._detail_scroll = max(0, min(max_scroll, self._detail_scroll + delta))

    def current_tool(self) -> ToolEntry | None:
        entries = self._tools.entries
        if self._view != "tools" or not entries:
            return None
        return entries[min(self._item_cursor, len(entries) - 1)]

    def _current_prompt_entry(self, srv: str) -> _McpPromptEntry | None:
        entries = self._prompts_cache.get(srv, ())
        if not entries:
            return None
        idx = max(0, min(self._item_cursor, len(entries) - 1))
        return entries[idx]

    def _current_resource_entry(self, srv: str) -> _McpResourceEntry | None:
        entries = self._resources_cache.get(srv, ())
        if not entries:
            return None
        idx = max(0, min(self._item_cursor, len(entries) - 1))
        return entries[idx]

    def _event_step(self, srv: str, *, inspect: bool = False) -> SheetStep[str | None]:
        events = self._events.get(srv)
        if events is None or events.controller is None or events.selected is None:
            return SheetStep()
        controller = events.controller
        item = events.selected
        if prefill := item.prefill_command():
            return SheetStep(done=True, result=f"@prefill:{prefill}")
        if inspect:
            self._toggle_item_detail()
            return SheetStep()
        if self._guard_mutation() or srv in self._event_mutations:
            return SheetStep()
        if item.subscription is None and not item.is_subscribable:
            self._status_msg = f"{item.name} is not subscribable"
            self._status_kind = "warning"
            return SheetStep()

        async def toggle() -> None:
            try:
                # Never turn a stale subscribe into an update of a subscription
                # created elsewhere, or act on a different row after a refresh.
                if self._events.get(srv) is not events or self._guard_mutation():
                    return
                key = item.row_key
                if not any(row.row_key == key for row in controller.server_items()):
                    self._status_msg = "subscriptions changed — check selection"
                    self._status_kind = "warning"
                    return
                if item.subscription is not None:
                    await controller.unsubscribe_item(item.subscription.key)
                else:
                    await controller.subscribe_item(item)
            finally:
                self._event_mutations.discard(srv)
            if current := self._events.get(srv):
                current.reconcile()
            if self._event_snapshot and srv in self._statuses:
                self._statuses[srv] = self._statuses[srv].model_copy(
                    update={"mcp_events_subscriptions": self._event_snapshot(srv)}
                )
            if self._current_server_name() == srv and self._view == "events":
                self._status_msg = controller.state.status_message
                self._status_kind = _events_status_kind(self._status_msg)

        # The guard must survive Ctrl+R replacing this server's controller.
        self._event_mutations.add(srv)
        return SheetStep(effect=toggle)

    def _current_skill_entry(self, srv: str) -> McpRegistrySkill | None:
        state = self._skills.get(srv)
        if state is None or not state.entries:
            return None
        return state.entries[max(0, min(self._item_cursor, len(state.entries) - 1))]

    def _toggle_skill_preview(self, srv: str) -> SheetStep[str | None]:
        """Open or close SKILL.md for the current row, fetching it on first use."""
        entry = self._current_skill_entry(srv)
        preview_skill = self._preview_skill
        if entry is None or preview_skill is None:
            return SheetStep()
        state = self._skills[srv]
        uri = entry.uri
        self._item_detail_scroll = 0
        if state.open_uri == uri:
            state.open_uri = None
            return SheetStep()
        state.open_uri = uri
        # Ask again on every open: the runtime caches, and knows when text is outdated.
        state.preview_errors.pop(uri, None)
        state.previews.pop(uri, None)
        request = state.preview_requests[uri] = object()

        async def load() -> None:
            try:
                text = await preview_skill(srv, uri)
            except Exception as exc:
                if state.preview_requests[uri] is request:
                    error = _bounded_skill_preview(str(exc) or type(exc).__name__)
                    state.preview_errors[uri] = error
            else:
                if state.preview_requests[uri] is request:
                    state.previews[uri] = _bounded_skill_preview(text)

        return SheetStep(effect=load)

    def close_inspection(self) -> None:
        """The compact view left its inspector; the next Enter must reopen the preview."""
        if self._view == "skills" and (srv := self._current_server_name()) in self._skills:
            self._skills[srv].open_uri = None

    def _build_skill_detail(self, state: _McpSkillList, entry: McpRegistrySkill) -> SheetDetail:
        if (text := state.previews.get(entry.uri)) is not None:
            body = Text(text or "(empty SKILL.md)", style=resolve_style("text"))
        elif (error := state.preview_errors.get(entry.uri)) is not None:
            body = Text(
                f"error loading SKILL.md: {error}",
                style=resolve_style("state.fail"),
            )
        else:
            body = Text("loading SKILL.md…", style=resolve_style("muted"))
        return self._wrapped_detail(body, title=entry.name, meta="SKILL.md")

    def _wrapped_detail(self, body: Text, *, title: str = "", meta: str = "") -> SheetDetail:
        # Match the host's split pane when wide, or its full-width drawer otherwise.
        width = int(self._last_cols * 0.56) - 6 if self._last_cols >= 96 else self._last_cols - 4
        lines = _wrap_cell_text(body, max(20, width))
        self._item_detail_scroll = max(0, min(len(lines) - 1, self._item_detail_scroll))
        return SheetDetail(
            lines=tuple(lines),
            title=title,
            meta=meta,
            scroll=self._item_detail_scroll,
        )

    def _build_prompt_detail(self, srv: str, entry: _McpPromptEntry) -> SheetDetail:
        muted = resolve_style("muted")
        text_s = resolve_style("text")
        warn_s = resolve_style("state.warn_dim")
        lines: list[Text] = []
        if entry.description:
            lines.extend(_wrap_cell_text(Text(entry.description, style=text_s), 60))
        if entry.arg_details:
            if lines:
                lines.append(Text(""))
            lines.append(Text("arguments", style=muted))
            for a_name, a_desc, a_req in entry.arg_details:
                ln = Text("  ")
                ln.append(a_name, style=text_s)
                ln.append(
                    " (required)" if a_req else " (optional)", style=warn_s if a_req else muted
                )
                if a_desc:
                    ln.append(f" · {a_desc}", style=muted)
                lines.append(ln)
        if not lines:
            lines.append(Text("no description or arguments", style=muted))
        lines.append(Text(""))
        cmd_ln = Text("command  ", style=muted)
        cmd_ln.append(f"/prompt {srv}{SEP}{entry.name}", style=text_s)
        lines.append(cmd_ln)
        clamped_scroll = max(0, min(max(0, len(lines) - 1), self._item_detail_scroll))
        meta = (
            entry.title
            if entry.title and entry.title != entry.name
            else _format_prompt_trail(entry)
        )
        return SheetDetail(
            lines=tuple(lines),
            title=entry.name,
            meta=meta,
            scroll=clamped_scroll,
        )

    def _build_resource_detail(self, srv: str, entry: _McpResourceEntry) -> SheetDetail:
        muted = resolve_style("muted")
        text_s = resolve_style("text")
        lines: list[Text] = []
        uri_ln = Text("uri      ", style=muted)
        uri_ln.append(entry.uri, style=text_s)
        lines.append(uri_ln)
        if entry.mime_type:
            mime_ln = Text("mime     ", style=muted)
            mime_ln.append(entry.mime_type, style=text_s)
            lines.append(mime_ln)
        size_str = _format_byte_size(entry.size)
        if size_str:
            size_ln = Text("size     ", style=muted)
            size_ln.append(size_str, style=text_s)
            lines.append(size_ln)
        if entry.description:
            lines.append(Text(""))
            lines.extend(_wrap_cell_text(Text(entry.description, style=text_s), 60))
        mention = f"^{srv}:{entry.uri}{{" if entry.is_template else f"^{srv}:{entry.uri}"
        lines.append(Text(""))
        m_ln = Text("mention  ", style=muted)
        m_ln.append(mention, style=text_s)
        lines.append(m_ln)
        clamped_scroll = max(0, min(max(0, len(lines) - 1), self._item_detail_scroll))
        return SheetDetail(
            lines=tuple(lines),
            title=entry.name or entry.uri,
            meta="template" if entry.is_template else "resource",
            scroll=clamped_scroll,
        )

    def _copy_text(self, payload: str, label: str) -> SheetStep[str | None]:
        from fast_agent.ui.live.clipboard import copy_text_with_fallback_file

        if self._copy_fn is not None:
            ok, msg = self._copy_fn(payload, label)
        else:
            ok, msg = copy_text_with_fallback_file(payload, label=label)
        self._status_msg = msg
        self._status_kind = "info" if ok or msg.startswith("saved to ") else "error"
        return SheetStep()

    def _copy_diagnostics(self) -> SheetStep[str | None]:
        srv = self._current_server_name()
        if srv is None or srv not in self._statuses:
            return SheetStep()
        if self._view == "cache":
            lines = self._current_view_lines(srv, cols=self._last_cols)
            return self._copy_text("\n".join(line.plain for line in lines), f"{srv} cache")
        if self._view == "tools":
            tool = self.current_tool()
            if tool is None:
                return SheetStep()
            return self._copy_text(tool.stub or tool.name, f"{srv} tool definition")
        if self._view == "resources":
            entry = self._current_resource_entry(srv)
            if entry is not None:
                return self._copy_text(entry.uri, f"{srv} resource URI")
        from fast_agent.ui.live.mcp_inspector import render_mcp_report_text

        report = render_mcp_report_text(
            self._statuses,
            template_expected=self._template_expected,
            only=srv,
        )
        return self._copy_text(report, f"{srv} diagnostics")

    async def _reload_after_change(self, srv: str, message: str | None) -> None:
        """A failed diagnostic read must not replace the result of a mutation."""
        try:
            await self._reload_status()
        except Exception as exc:
            status = self._statuses.get(srv)
            if status is not None and status.tool_cache is not None:
                self._statuses[srv] = status.model_copy(
                    update={"tool_cache": None, "tool_cache_mode": None}
                )
                self._stale_cache[srv] = f"Cache diagnostics unavailable: {exc}"
            if message is not None:
                self._status_msg = f"{message}; diagnostics refresh failed"
                self._status_kind = "warning"
        else:
            if message is not None:
                self._status_msg = message
                self._status_kind = "info"

    def _reconnect_step(self) -> SheetStep[str | None]:
        srv = self._current_server_name()
        if srv is None:
            return SheetStep()
        if self._guard_mutation():
            return SheetStep()
        label = self._statuses[srv].server_name
        if self._reconnect_server is None:
            return SheetStep(done=True, result=mcp_server_command("reconnect", label))
        target_srv: str = srv
        retry = bool(self._statuses[srv].startup_failure)
        if retry:
            self._detail_scroll = 0
        self._status_msg = f"retrying {label}…" if retry else f"reconnecting {label}…"
        self._status_kind = "info"

        async def _do_reconnect() -> None:
            assert self._reconnect_server is not None
            self._prompts_cache.pop(target_srv, None)
            self._resources_cache.pop(target_srv, None)
            self._events.pop(target_srv, None)
            self._skills.pop(target_srv, None)
            message = None
            try:
                msg = await self._reconnect_server(target_srv)
                message = msg or f"reconnected {label}"
            finally:
                # Cancellation can invalidate an attachment just like a failed retry.
                self._status_msg = ""
                await self._reload_after_change(target_srv, message)

        return SheetStep(effect=_do_reconnect)

    def _cache_step(self, query: ToolsCacheQuery) -> SheetStep[str | None]:
        srv = query.server_name
        if not srv or self._cache_action is None or self._guard_mutation():
            return SheetStep()
        self._status_msg = f"{self._statuses[srv].server_name}: updating tool cache…"
        self._status_kind = "info"

        async def _apply() -> None:
            assert self._cache_action is not None
            if self._guard_mutation():
                return
            message = None
            try:
                message = await self._cache_action(query)
            finally:
                # Even a failed refresh can invalidate the catalog.
                await self._reload_after_change(srv, message)

        return SheetStep(effect=_apply)

    def _refresh_step(self) -> SheetStep[str | None]:
        srv = self._current_server_name()
        if self._view == "tools" and srv is not None:
            return SheetStep(effect=self._tools_loader(srv, refresh=True))
        if self._view == "prompts" and srv is not None and self._list_prompts is not None:
            self._status_msg = "refreshing prompts…"
            self._status_kind = "info"
            return self._maybe_fetch_tab(srv, "prompts", force=True)
        if self._view == "resources" and srv is not None and self._list_resources is not None:
            self._status_msg = "refreshing resources…"
            self._status_kind = "info"
            return self._maybe_fetch_tab(srv, "resources", force=True)
        if self._view in ("events", "skills") and srv is not None:
            return self._maybe_fetch_tab(srv, self._view, force=True)
        if self._refresh_status is None:
            return SheetStep()
        self._status_msg = "refreshing…"
        self._status_kind = "info"

        async def _do_refresh() -> None:
            self._prompts_cache.clear()
            self._resources_cache.clear()
            self._events.clear()
            self._skills.clear()
            await self._reload_status()
            self._status_msg = "refreshed"
            self._status_kind = "info"

        return SheetStep(effect=_do_refresh)

    def on_effect_error(self, exc: Exception) -> None:
        self._status_msg = f"Action failed: {exc}"
        self._status_kind = "error"

    def set_viewport(self, cols: int, rows: int) -> None:
        self._compact = compact_viewport(cols, rows)

    def frame(self, *, cols: int = 120) -> SheetFrame:
        frame = self._server_frame(cols)
        if self._read_startups and (pending := self._read_startups()):
            from fast_agent.ui.live.status_bar import format_stdio_retry_status

            if progress := format_stdio_retry_status(pending, cols=cols):
                return replace(frame, status=progress, status_kind="info")
        return frame

    def _server_frame(self, cols: int) -> SheetFrame:
        self._last_cols = cols
        if not self._statuses:
            return self._landing_frame()
        g = resolve_glyph_set()
        names = self._server_names()
        inspections = self._build_inspections(g)
        cur_srv = self._current_server_name()
        startup_failed = cur_srv is not None and bool(self._statuses[cur_srv].startup_failure)
        connection_actions = (
            (action_hint("r", "retry", priority=PRIO_ACTION), action_hint("d", "dismiss"))
            if startup_failed
            else (action_hint("r", "reconnect"),)
        )

        # Tabbed server detail view
        if self._view != "list" and cur_srv is not None and cur_srv in inspections:
            tabs = self._detail_tabs_for(cur_srv)
            tab_keys = [t.key for t in tabs]
            active_tab = tab_keys.index(self._view)
            cur_insp = inspections[cur_srv]
            pos_prefix = (
                f"server {names.index(cur_srv) + 1}/{len(names)} · " if len(names) > 1 else ""
            )
            turn_active = self._turn_active()

            if self._view == "tools":
                title = f"mcp · {self._statuses[cur_srv].server_name}"
                tool_rows = tuple(
                    _tool_row(entry, group_key=f"mcp:{cur_srv}") for entry in self._tools.entries
                )
                self._item_cursor = max(0, min(self._item_cursor, len(tool_rows) - 1))
                tool = self.current_tool()
                tool_detail = (
                    _tool_detail(tool, scroll=self._item_detail_scroll)
                    if self._show_tool_detail and tool is not None
                    else None
                )
                tool_actions = [action_hint("t", "/tools", priority=PRIO_ACTION)]
                if self._tools.filterable:
                    tool_actions.insert(0, self._tools.state.hint())
                if len(names) > 1:
                    tool_actions.append(action_hint("[ ]", "server"))
                tool_actions.append(action_hint("ctrl+r", "reload local"))
                if tool:
                    tool_actions.append(action_hint("ctrl+y", "copy"))
                return SheetFrame(
                    title=title,
                    summary=_tool_summary(
                        self._tools.catalog,
                        f"{pos_prefix}{cur_insp.meta}",
                        cols - 10 - len(title),
                    ),
                    rows=tool_rows,
                    cursor=self._item_cursor if tool_rows else -1,
                    tabs=tabs,
                    active_tab=active_tab,
                    detail=tool_detail,
                    enter_inspects=True,
                    tall=True,
                    fill_height=True,
                    status=self._status_msg,
                    status_kind=self._status_kind,
                    hints=list_hints(
                        move=bool(tool_rows),
                        enter="inspect" if tool_rows and self._compact else None,
                        actions=tool_actions,
                        detail=bool(tool_rows),
                        show_scroll=tool_detail is not None,
                        in_subview=True,
                    ),
                    empty_message="no matching tools"
                    if self._tools.catalog
                    else self._tools.empty_message,
                )

            if self._view == "prompts":
                entries = self._prompts_cache.get(cur_srv, ())
                if entries:
                    self._item_cursor = max(0, min(self._item_cursor, len(entries) - 1))
                else:
                    self._item_cursor = 0
                prompt_rows = tuple(
                    SheetRow(
                        key=f"prompt:{cur_srv}:{entry.name}",
                        label=entry.name,
                        meta=entry.description
                        or (entry.title if entry.title != entry.name else ""),
                        trail=_format_prompt_trail(entry),
                    )
                    for entry in entries
                )
                if cur_srv in self._prompts_loading:
                    p_empty = "loading…"
                elif cur_srv in self._prompts_error:
                    p_empty = f"error loading prompts: {self._prompts_error[cur_srv]}"
                else:
                    p_empty = "no prompts"
                cur_prompt = self._current_prompt_entry(cur_srv)
                p_detail = (
                    self._build_prompt_detail(cur_srv, cur_prompt)
                    if self._show_item_detail and cur_prompt is not None
                    else None
                )
                p_actions: list[SheetHint] = []
                if len(names) > 1:
                    p_actions.append(action_hint("[ ]", "server"))
                p_actions.append(action_hint("ctrl+r", "refresh"))
                p_hints = list_hints(
                    move=bool(prompt_rows),
                    enter="load" if (prompt_rows and not turn_active) else None,
                    actions=p_actions,
                    detail=bool(prompt_rows),
                    show_scroll=p_detail is not None,
                    in_subview=True,
                )
                return SheetFrame(
                    title=f"mcp · {self._statuses[cur_srv].server_name}",
                    summary=f"{pos_prefix}{cur_insp.meta}",
                    rows=prompt_rows,
                    cursor=self._item_cursor if prompt_rows else -1,
                    tabs=tabs,
                    active_tab=active_tab,
                    detail=p_detail,
                    tall=True,
                    fill_height=True,
                    status=self._status_msg,
                    status_kind=self._status_kind,
                    hints=p_hints,
                    empty_message=p_empty,
                )

            if self._view == "resources":
                r_entries = self._resources_cache.get(cur_srv, ())
                if r_entries:
                    self._item_cursor = max(0, min(self._item_cursor, len(r_entries) - 1))
                else:
                    self._item_cursor = 0
                res_rows: list[SheetRow] = []
                for entry in r_entries:
                    label = entry.name or entry.uri
                    meta_parts: list[str] = []
                    if entry.name and entry.name != entry.uri:
                        meta_parts.append(entry.uri)
                    if entry.mime_type:
                        meta_parts.append(entry.mime_type)
                    size_str = _format_byte_size(entry.size)
                    if size_str:
                        meta_parts.append(size_str)
                    kind = "template" if entry.is_template else "resource"
                    res_rows.append(
                        SheetRow(
                            key=f"{kind}:{cur_srv}:{entry.uri}",
                            label=label,
                            badge="tmpl" if entry.is_template else "",
                            badge_slot="muted",
                            meta=" · ".join(meta_parts),
                        )
                    )
                if cur_srv in self._resources_loading:
                    r_empty = "loading…"
                elif cur_srv in self._resources_error:
                    r_empty = f"error loading resources: {self._resources_error[cur_srv]}"
                else:
                    r_empty = "no resources"
                cur_res = self._current_resource_entry(cur_srv)
                r_detail = (
                    self._build_resource_detail(cur_srv, cur_res)
                    if self._show_item_detail and cur_res is not None
                    else None
                )
                r_actions: list[SheetHint] = []
                if len(names) > 1:
                    r_actions.append(action_hint("[ ]", "server"))
                elif not res_rows:
                    r_actions.append(action_hint("ctrl+r", "refresh"))
                if res_rows:
                    r_actions.append(action_hint("ctrl+y", "copy"))
                    if len(names) <= 1:
                        r_actions.append(action_hint("ctrl+r", "refresh"))
                r_hints = list_hints(
                    move=bool(res_rows),
                    enter="attach" if res_rows else None,
                    actions=r_actions,
                    detail=bool(res_rows),
                    show_scroll=r_detail is not None,
                    in_subview=True,
                )
                return SheetFrame(
                    title=f"mcp · {self._statuses[cur_srv].server_name}",
                    summary=f"{pos_prefix}{cur_insp.meta}",
                    rows=tuple(res_rows),
                    cursor=self._item_cursor if res_rows else -1,
                    tabs=tabs,
                    active_tab=active_tab,
                    detail=r_detail,
                    tall=True,
                    fill_height=True,
                    status=self._status_msg,
                    status_kind=self._status_kind,
                    hints=r_hints,
                    empty_message=r_empty,
                )

            if self._view == "events":
                events = self._events.get(cur_srv)
                items, cursor = events.reconcile() if events else ((), -1)
                current = items[cursor] if items else None
                event_detail = None
                enter = space = None
                if current:
                    if self._show_item_detail or self._compact:
                        display = replace(current, server_name=self._statuses[cur_srv].server_name)
                        body = sanitize_display_text(format_event_detail_text(display))
                        event_detail = self._wrapped_detail(Text(body))
                    if current.prefill_command():
                        enter = "prefill"
                    elif not turn_active and cur_srv not in self._event_mutations:
                        if current.subscription:
                            space = "unsubscribe" if current.is_active else "remove"
                        elif current.is_subscribable:
                            space = "subscribe"
                actions = [action_hint("ctrl+r", "refresh"), action_hint("e", "all events")]
                if len(names) > 1:
                    actions.insert(0, action_hint("[ ]", "server"))
                return SheetFrame(
                    title=f"mcp · {self._statuses[cur_srv].server_name}",
                    summary=f"{pos_prefix}{cur_insp.meta}",
                    rows=tuple(
                        _event_row(item, marked=item.is_active, scoped=True) for item in items
                    ),
                    cursor=cursor,
                    tabs=tabs,
                    active_tab=active_tab,
                    detail=event_detail,
                    tall=True,
                    fill_height=True,
                    status=self._status_msg or (current.argument_hint if current else ""),
                    status_kind=self._status_kind,
                    hints=list_hints(
                        move=bool(items),
                        enter=enter,
                        space=space,
                        actions=actions,
                        detail=bool(items),
                        show_scroll=event_detail is not None,
                        in_subview=True,
                    ),
                    empty_message=events.empty_message
                    if events
                    else "events not loaded — ctrl+r to load",
                )

            if self._view == "skills":
                loaded = self._skills.get(cur_srv)
                state = loaded or _McpSkillList()
                self._item_cursor = max(0, min(self._item_cursor, len(state.entries) - 1))
                skill_rows: list[SheetRow] = []
                for skill in state.entries:
                    active = self._is_skill_active is not None and self._is_skill_active(
                        cur_srv, skill.uri
                    )
                    skill_rows.append(
                        SheetRow(
                            key=f"skill:{cur_srv}:{skill.uri}",
                            label=skill.name,
                            meta=_clean_single_line(sanitize_display_text(skill.description)),
                            state_glyph=g.done_dot if active else g.idle,
                            state_slot="state.ok_tick" if active else "muted",
                            trail="active" if active else "",
                        )
                    )
                cur_skill = self._current_skill_entry(cur_srv)
                s_detail = (
                    self._build_skill_detail(state, cur_skill)
                    if cur_skill is not None and state.open_uri == cur_skill.uri
                    else None
                )
                s_status, s_status_kind = self._status_msg, self._status_kind
                if not s_status and state.list_failed and skill_rows:
                    s_status = "server failed to list its skills — showing the previous list"
                    s_status_kind = "warning"
                s_actions = [action_hint("s", "/skills")]
                if len(names) > 1:
                    s_actions.append(action_hint("[ ]", "server"))
                s_actions.append(action_hint("ctrl+r", "refresh"))
                return SheetFrame(
                    title=f"mcp · {self._statuses[cur_srv].server_name}",
                    summary=f"{pos_prefix}{cur_insp.meta}",
                    rows=tuple(skill_rows),
                    cursor=self._item_cursor if skill_rows else -1,
                    tabs=tabs,
                    active_tab=active_tab,
                    detail=s_detail,
                    enter_inspects=True,
                    tall=True,
                    fill_height=True,
                    status=s_status,
                    status_kind=s_status_kind,
                    hints=list_hints(
                        move=bool(skill_rows),
                        enter=("hide" if s_detail else "preview") if skill_rows else None,
                        actions=s_actions,
                        detail="preview" if skill_rows else False,
                        show_scroll=s_detail is not None,
                        in_subview=True,
                    ),
                    empty_message=loaded.empty_message
                    if loaded
                    else "skills not loaded — ctrl+r to load",
                )

            view_lines = self._current_view_lines(cur_srv, cols=cols, glyphs=g)
            clamped_scroll = max(0, min(max(0, len(view_lines) - 1), self._detail_scroll))
            can_scroll = len(view_lines) > (1 if self._compact else 16) or clamped_scroll > 0
            actions: list[SheetHint] = []
            if self._view == "cache":
                if not turn_active and self._cache_action is not None:
                    actions.extend(
                        (
                            action_hint(
                                "ctrl+r",
                                "fetch" if cols < 66 else "refresh catalog",
                                priority=PRIO_ACTION,
                            ),
                            action_hint("ctrl+d", "clear disk", priority=PRIO_ACTION),
                            action_hint("m", "mode", priority=PRIO_ACTION),
                        )
                    )
            else:
                if not turn_active:
                    actions.extend(connection_actions)
                if self._open_config:
                    actions.append(action_hint("f5", "MCP Config"))
                actions.append(action_hint("ctrl+r", "refresh status"))
            detail_hints = (
                *actions,
                *((scroll_hint(full_pane=True, priority=PRIO_NAV),) if can_scroll else ()),
                *((action_hint("[ ]", "server"),) if len(names) > 1 else ()),
                action_hint("ctrl+y", "copy"),
                esc_step_hint(in_subview=True),
            )
            if self._choosing_mode:
                detail_hints = (
                    *(action_hint(key, mode) for key, mode in _CACHE_MODES.items()),
                    esc_hint("cancel"),
                )
            return SheetFrame(
                title=f"mcp · {self._statuses[cur_srv].server_name}",
                summary=f"{pos_prefix}{cur_insp.meta}",
                rows=(),
                cursor=-1,
                tabs=tabs,
                active_tab=active_tab,
                detail=SheetDetail(
                    lines=view_lines,
                    title="",
                    meta="",
                    scroll=clamped_scroll,
                    keep_at_narrow=True,
                ),
                tall=True,
                fill_height=True,
                status=self._status_msg,
                status_kind=self._status_kind,
                hints=detail_hints,
                empty_message="",
            )

        total_n = len(self._statuses)
        connected_n = sum(1 for st in self._statuses.values() if st.is_connected is not False)
        failed_n = sum(1 for st in self._statuses.values() if st.startup_failure)
        offline_n = total_n - connected_n - failed_n
        error_n = sum(
            1
            for name, insp in inspections.items()
            if self._statuses[name].is_connected is not False and insp.failed
        )
        attention_n = sum(
            1
            for name, insp in inspections.items()
            if self._statuses[name].is_connected is not False
            and not insp.failed
            and insp.attention_count > 0
        )

        sum_parts = [f"{connected_n}/{total_n} connected"]
        if failed_n:
            sum_parts.append(f"{failed_n} failed")
        if error_n:
            sum_parts.append(f"{error_n} {'error' if error_n == 1 else 'errors'}")
        if attention_n:
            sum_parts.append(f"{attention_n} attention")
        if offline_n:
            sum_parts.append(f"{offline_n} offline")
        summary = " · ".join(sum_parts)

        rows: list[SheetRow] = []
        for srv_name, st in self._statuses.items():
            insp = inspections[srv_name]
            if insp.failed:
                glyph = g.fail
                slot = "state.critical"
                meta_slot = "state.fail"
            elif insp.attention_count > 0:
                glyph = g.needs_you
                slot = "role.system"
                meta_slot = "state.warn_dim"
            elif st.is_connected is True:
                glyph = g.done_dot
                slot = "state.ok_tick"
                meta_slot = "muted"
            else:
                glyph = g.idle
                slot = "muted"
                meta_slot = "muted"

            transport = st.transport or "stdio"
            err_text = (st.error_message or "").strip()
            wrap_meta = False
            if insp.failed:
                meta_parts = [insp.health]
                if st.reconnect_count:
                    r_w = "reconnect" if st.reconnect_count == 1 else "reconnects"
                    meta_parts.append(f"{st.reconnect_count} {r_w}")
                if err_text:
                    meta_parts.append(err_text)
                    wrap_meta = True
                row_meta = " · ".join(meta_parts)
            elif insp.attention_count > 0:
                lead_issue = insp.first_issue or insp.health
                extra = f" · +{insp.attention_count - 1}" if insp.attention_count > 1 else ""
                row_meta = f"{lead_issue}{extra}"
            else:
                meta_parts = [insp.health]
                if st.oauth_succeeded:
                    meta_parts.append("OAuth")
                if st.endpoint and st.transport in ("http", "sse"):
                    meta_parts.append(urlsplit(st.endpoint).netloc)
                if st.operation_count:
                    from fast_agent.ui.mcp_display import format_mcp_activity

                    meta_parts.append(format_mcp_activity(st.tool_call_count, st.operation_count))
                if st.reconnect_count:
                    r_w = "reconnect" if st.reconnect_count == 1 else "reconnects"
                    meta_parts.append(f"{st.reconnect_count} {r_w}")
                row_meta = " · ".join(meta_parts)

            rows.append(
                SheetRow(
                    key=f"srv:{srv_name}",
                    label=st.server_name,
                    state_glyph=glyph,
                    state_slot=slot,
                    badge=f"{transport:<5}",
                    badge_slot="muted",
                    meta=row_meta,
                    meta_slot=meta_slot,
                    wrap_meta=wrap_meta,
                )
            )

        list_status = self._status_msg
        list_status_kind = self._status_kind
        if not list_status and cur_srv is not None and not startup_failed:
            cur_err = (self._statuses[cur_srv].error_message or "").strip()
            if cur_err:
                list_status = f"{cur_srv}: {cur_err}"
                list_status_kind = "error"

        turn_active = self._turn_active()
        list_actions: list[SheetHint] = []
        if not self._open_config or (cols >= 96 and not startup_failed):
            list_actions.append(action_hint("a", "activity"))
        if not turn_active:
            list_actions.extend(connection_actions)
            list_actions.append(
                action_hint("c", "connect", priority=PRIO_LOW if connected_n else PRIO_ACTION)
            )
        if self._open_config:
            list_actions.append(action_hint("f5", "MCP Config", priority=PRIO_ACTION))
        frame_hints = list_hints(
            enter="details" if startup_failed else "open",
            actions=list_actions,
        )
        return SheetFrame(
            title="mcp servers",
            summary=summary,
            rows=tuple(rows),
            cursor=self._cursor,
            status=list_status,
            status_kind=list_status_kind,
            hints=frame_hints,
            tall=True,
            fill_height=True,
        )

    def _handle_common_letter(self, ch: str) -> SheetStep[str | None]:
        if ch == "r":
            return self._reconnect_step()
        if ch == "c":
            if self._guard_mutation():
                return SheetStep()
            return SheetStep(done=True, result="/connect")
        if ch == "t":
            return SheetStep(done=True, result="/tools")
        if ch == "e":
            return SheetStep(done=True, result="/events select")
        srv = self._current_server_name()
        if ch == "d":
            if not srv or self._guard_mutation():
                return SheetStep()
            return SheetStep(
                done=True, result=mcp_server_command("disconnect", self._statuses[srv].server_name)
            )
        if ch == "p":
            if not srv:
                return SheetStep()
            if self._guard_mutation():
                return SheetStep()
            return SheetStep(done=True, result=f"@print:{srv}")
        if ch == "s":
            if srv and self._statuses.get(srv) and self._statuses[srv].mcp_skills_enabled:
                return SheetStep(done=True, result=f"/skills available --registry {srv}")
            return SheetStep(done=True, result="/skills")
        return SheetStep()

    def _toggle_item_detail(self) -> None:
        if self._view == "tools":
            self._show_tool_detail = not self._show_tool_detail
        else:
            self._show_item_detail = not self._show_item_detail
        self._item_detail_scroll = 0

    def _handle_item_key(self, cur_srv: str, event: KeyEvent) -> SheetStep[str | None]:
        """Item list actions after shared tab navigation."""
        name = event.name
        if self._view == "events" and name == "enter":
            return self._event_step(cur_srv, inspect=True)
        if self._view == "skills" and name in ("f1", "enter"):
            return self._toggle_skill_preview(cur_srv)
        if name == "ctrl_f" and self._view == "tools" and self._tools.filterable:
            self._tools.state = self._tools.state.advance()
            self._item_cursor = self._item_detail_scroll = 0
            return SheetStep()
        if name == "f1" or (self._view == "tools" and name == "enter"):
            self._toggle_item_detail()
            return SheetStep()
        if name == "enter":
            if self._view == "prompts":
                entry = self._current_prompt_entry(cur_srv)
                if entry is None:
                    return SheetStep()
                if self._guard_mutation():
                    return SheetStep()
                return SheetStep(done=True, result=f"/prompt {cur_srv}{SEP}{entry.name}")
            res_entry = self._current_resource_entry(cur_srv)
            if res_entry is None:
                return SheetStep()
            mention = (
                f"^{cur_srv}:{res_entry.uri}{{"
                if res_entry.is_template
                else f"^{cur_srv}:{res_entry.uri} "
            )
            return SheetStep(done=True, result=f"@prefill:{mention}")
        if (
            delta := detail_scroll_delta(
                event, line_step=_DETAIL_LINE_STEP, page_step=_DETAIL_PAGE_STEP
            )
        ) is not None:
            showing = self._show_tool_detail if self._view == "tools" else self._show_item_detail
            if showing or self._view == "skills":
                self._item_detail_scroll = max(0, self._item_detail_scroll + delta)
            return SheetStep()
        if self._view == "events":
            events = self._events.get(cur_srv)
            if events is not None:
                items, cursor = events.reconcile()
                target = step_list_cursor(
                    cursor, len(items), name, page_step=_PAGE_STEP, row_index=event.row_index
                )
                if items and target is not None:
                    events.selected = items[target]
                    self._item_detail_scroll = 0
            return SheetStep()
        if self._view == "tools":
            count = len(self._tools.entries)
        elif self._view == "prompts":
            count = len(self._prompts_cache.get(cur_srv, ()))
        elif self._view == "skills":
            count = len(self._skills[cur_srv].entries) if cur_srv in self._skills else 0
        else:
            count = len(self._resources_cache.get(cur_srv, ()))
        new_cursor = step_list_cursor(
            self._item_cursor, count, name, page_step=_PAGE_STEP, row_index=event.row_index
        )
        if new_cursor is not None:
            self._item_cursor = new_cursor
            self._item_detail_scroll = 0
        return SheetStep()

    def _handle_cache_input(self, event: InputEvent) -> SheetStep[str | None] | None:
        srv = self._current_server_name()
        if self._choosing_mode:
            if isinstance(event, KeyEvent) and event.name in ("escape", "ctrl_c"):
                self._choosing_mode = False
                self._status_msg = ""
            elif isinstance(event, TextEvent) and (mode := _CACHE_MODES.get(event.text.lower())):
                self._choosing_mode = False
                return self._cache_step(ToolsCacheQuery("mode", mode=mode, server_name=srv))
            return SheetStep()

        if isinstance(event, KeyEvent):
            if event.name == "ctrl_r":
                return self._cache_step(ToolsCacheQuery("refresh", server_name=srv))
            if event.name == "ctrl_d":
                return self._cache_step(ToolsCacheQuery("clear", server_name=srv))
        if isinstance(event, TextEvent):
            if event.text.lower() == "d":
                # A missed Ctrl on the disk-clear shortcut must not disconnect the server.
                return SheetStep()
            if event.text.lower() == "m":
                if self._cache_action is not None and not self._guard_mutation():
                    self._choosing_mode = True
                    self._status_msg = "Choose cache mode: [t]tl, [o]ptimistic or [b]ypass"
                    self._status_kind = "info"
                return SheetStep()
        return None

    def handle(self, event: InputEvent) -> SheetStep[str | None] | None:
        if not self._choosing_mode:
            self._status_msg = ""
            # Sheets own their input, including the laptop equivalent of F5.
            if self._ctrl_x_pending:
                self._ctrl_x_pending = False
                if event in (TextEvent("5"), KeyEvent("5")):
                    return self._config_step()
                if event not in (KeyEvent("ctrl_c"), KeyEvent("ctrl_d"), KeyEvent("f5")):
                    return SheetStep()
            if self._open_config and event == KeyEvent("ctrl_x"):
                self._ctrl_x_pending = True
                self._status_msg = "Ctrl+X · 5 MCP Config · Esc cancel"
                self._status_kind = "info"
                return SheetStep()
        if self._view == "cache" and (step := self._handle_cache_input(event)) is not None:
            return step
        if isinstance(event, KeyEvent):
            if event.name in ("ctrl_c", "ctrl_d"):
                return SheetStep(done=True, result=None)
            if event.name == "ctrl_y":
                return self._copy_diagnostics()
            if event.name == "ctrl_r":
                return self._refresh_step()
            if event.name == "f5":
                return self._config_step()

        if not self._statuses:
            return self._landing_input(event)
        if self._view != "list":
            cur_srv = self._current_server_name()
            item_tab = self._view in _ITEM_TABS
            if (
                self._view == "skills"
                and cur_srv is not None
                and (is_space_event(event) or (isinstance(event, TextEvent) and event.text == "?"))
            ):
                return self._toggle_skill_preview(cur_srv)
            if is_space_event(event):
                if self._view == "events" and cur_srv is not None:
                    return self._event_step(cur_srv)
                if self._view in ("tools", "resources"):
                    self._toggle_item_detail()
                elif not item_tab:
                    self._scroll_detail(_DETAIL_PAGE_STEP)
                return SheetStep()
            if isinstance(event, TextEvent):
                if event.text in ("[", "]"):
                    return self._cycle_server(-1 if event.text == "[" else 1)
                if event.text == "?" and item_tab:
                    self._toggle_item_detail()
                    return SheetStep()
                ch = event.text.lower()
                if ch == "q":
                    return self._switch_detail_tab("list")
                if ch in ("a", "i"):
                    return self._switch_detail_tab("activity" if ch == "a" else "connection")
                return self._handle_common_letter(ch)
            if isinstance(event, KeyEvent):
                name = event.name
                if name in ("escape", "backspace"):
                    return self._switch_detail_tab("list")
                assert cur_srv is not None
                tabs = self._detail_tabs_for(cur_srv)
                index = [tab.key for tab in tabs].index(self._view)
                if (next_tab := step_tab_index(index, len(tabs), event)) is not None:
                    key = tabs[next_tab].key
                    if key in ("connection", "activity", "cache", *_ITEM_TABS):
                        return self._switch_detail_tab(cast("_McpView", key))

                if item_tab:
                    return self._handle_item_key(cur_srv, event)

                scroll_deltas = {
                    "down": 1,
                    "ctrl_n": 1,
                    "up": -1,
                    "ctrl_p": -1,
                    "pagedown": _DETAIL_PAGE_STEP,
                    "pageup": -_DETAIL_PAGE_STEP,
                    "end": 10_000,
                }
                if name == "home":
                    self._detail_scroll = 0
                elif name in scroll_deltas:
                    self._scroll_detail(scroll_deltas[name])
                elif (
                    delta := detail_scroll_delta(
                        event, line_step=_DETAIL_LINE_STEP, page_step=_DETAIL_PAGE_STEP
                    )
                ) is not None:
                    self._scroll_detail(delta)
            return SheetStep()

        if is_space_event(event) or (isinstance(event, KeyEvent) and event.name == "enter"):
            return self._switch_detail_tab("connection")

        if isinstance(event, TextEvent):
            ch = event.text.lower()
            if ch in ("a", "i"):
                return self._switch_detail_tab("activity" if ch == "a" else "connection")
            return self._handle_common_letter(ch)

        if isinstance(event, KeyEvent):
            name = event.name
            if name == "escape":
                return SheetStep(done=True, result=None)
            if (
                new_cursor := step_list_cursor(
                    self._cursor,
                    len(self._server_names()),
                    name,
                    page_step=_PAGE_STEP,
                    row_index=event.row_index,
                )
            ) is not None:
                self._move_cursor(new_cursor)
        return SheetStep()
