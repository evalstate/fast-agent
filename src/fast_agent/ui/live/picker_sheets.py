"""Interactive live domain sheets for ``/tools``, ``/events``, and ``/mcp``."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from rich.text import Text

from fast_agent.commands.handlers.events import EventsPickerResult
from fast_agent.commands.tool_summaries import (
    ToolsListing,
    format_token_estimate,
)
from fast_agent.tools.tool_surface import LARGE_STUB_TOKENS
from fast_agent.ui.events_picker import (
    SUBSCRIBED_GROUP,
    EventsPickerController,
    EventsPickerItem,
    EventsPickerManager,
    format_event_detail_text,
)
from fast_agent.ui.live.sheet_host import (
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetDetail,
    SheetFrame,
    SheetRow,
    SheetStep,
    SheetTab,
    TextEvent,
)
from fast_agent.ui.live.styles import (
    highlight_python_ansi16,
    resolve_glyph_set,
    resolve_style,
)
from fast_agent.ui.prompt.attachment_tokens import restage_tool_mentions
from fast_agent.ui.tool_capabilities import (
    Tier,
    ToolCapabilityModel,
    ToolEntry,
    ToolGroup,
    ToolStagingResult,
    build_tool_capability_model,
    format_stub_for_width,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence

    from fast_agent.mcp.aggregator_status import ServerStatus
    from fast_agent.mcp.definition_tags import ServerToolCacheState
    from fast_agent.mcp.events_extension import EventDescriptor
    from fast_agent.tools.tool_surface import ToolSurface


_PAGE_STEP = 8
_DETAIL_LINE_STEP = 3
_DETAIL_PAGE_STEP = 10
_TIER_ORDER: tuple[Tier, ...] = ("sent", "callable", "searchable", "provider")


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


def _mcp_cache_badge(cache: ServerToolCacheState | None) -> str:
    if cache is None:
        return ""
    if cache.mode == "bypass":
        return "live"
    if cache.stale_rejections > 0 or cache.stale_signals > 0:
        return "◆ stale"
    if cache.is_partial:
        return "◆ partial"
    if cache.fetched_at is not None:
        age = max(0, int(time.time() - cache.fetched_at))
        return f"warm {_format_age(age)}"
    return cache.mode


@dataclass(frozen=True, slots=True)
class _DisplayRow:
    """One visible row in ``ToolCapabilitySheet``: either a group header or a leaf entry."""

    group: ToolGroup
    entry: ToolEntry | None
    matching_count: int = 0
    matching_tokens: int = 0


class ToolCapabilitySheet:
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
        _legacy_mode: bool = False,
    ) -> None:
        self._model = model
        self._intent: Literal["explore", "stage"] = intent
        self._draft = draft
        self._caret = len(draft) if caret is None else max(0, min(caret, len(draft)))
        self._replace_partial = replace_partial
        self._on_toggle_plugin_tools = on_toggle_plugin_tools
        self._on_refresh_mcp_cache = on_refresh_mcp_cache
        self._is_turn_active = is_turn_active
        self._legacy_mode = _legacy_mode

        self._initial_staged: frozenset[str] = frozenset(
            entry.python_name
            for group in model.groups
            for entry in group.entries
            if entry.in_draft and entry.stageable and entry.python_name
        )
        self._staged: set[str] = set(self._initial_staged)
        self._query = initial_query
        # When opened from a partial ^tool: mention (Alt+T), start with list focus so
        # Space immediately stages the top match while typing still appends to _query.
        self._focus: Literal["filter", "list"] = (
            "filter" if (initial_query and replace_partial is None) else "list"
        )
        self._show_detail = True
        self._detail_scroll = 0
        self._folded_groups: set[str] = {
            group.key
            for group in model.groups
            if group.kind == "plugin" and group.plugin is not None and not group.plugin.enabled
        }
        self._status = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"

        tabs = self._tabs()
        self._active_tab: str = self._default_tab_key(tabs)
        self._cursor = self._first_leaf_index(self._visible_rows())

    @property
    def focus(self) -> Literal["filter", "list"]:
        """Current Smart-Space focus (``"filter"`` while typing, ``"list"`` while browsing)."""
        return self._focus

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

    def _entry_by_python_name(self) -> dict[str, ToolEntry]:
        mapping: dict[str, ToolEntry] = {}
        for group in self._model.groups:
            for entry in group.entries:
                if entry.python_name:
                    mapping[entry.python_name] = entry
        return mapping

    def _tier_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {"all": 0}
        for tier in _TIER_ORDER:
            counts[tier] = 0
        for group in self._model.groups:
            for entry in group.entries:
                counts["all"] += 1
                counts[entry.tier] += 1
        return counts

    def _tabs(self) -> tuple[tuple[str, int], ...]:
        counts = self._tier_counts()
        tabs: list[tuple[str, int]] = [("all", counts["all"])]
        for tier in _TIER_ORDER:
            if counts[tier] > 0:
                tabs.append((tier, counts[tier]))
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
        query = self._query.strip()
        rows: list[_DisplayRow] = []

        for group in self._model.groups:
            matching = [
                entry
                for entry in group.entries
                if (tab == "all" or entry.tier == tab) and (not query or entry.matches(query))
            ]
            # Always show configured plugin groups even if their tools are not yet on the surface
            empty_plugin_group = (
                not matching
                and group.kind == "plugin"
                and group.plugin is not None
                and tab in ("all", "searchable")
                and (not query or query.casefold() in group.key.casefold())
            )
            if not matching and not empty_plugin_group:
                continue

            if self._legacy_mode:
                for entry in matching:
                    rows.append(_DisplayRow(group=group, entry=entry))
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
                label="sent to model" if group.kind == "sent" else group.key,
                meta=self._format_group_meta(item),
                depth=0,
                folded=group.key in self._folded_groups,
                marked=None,
                dim=is_disabled_plugin,
            )

        entry = item.entry
        label = entry.python_name or entry.name
        badge = ""
        badge_slot = "muted"
        trail = ""
        trail_slot = "muted"

        if not entry.enabled:
            badge = "off"
            badge_slot = "muted"
        elif entry.tier == "sent":
            badge = entry.direct_reason or (
                "code tool" if entry.name == self._model.code_tool else "sent"
            )
            trail = _compact_tokens(entry.context_tokens)
        elif entry.tier == "provider":
            badge = entry.provider_status or "provider"
            trail = "·"
        else:
            if entry.python_name and entry.python_name in (self._initial_staged - self._staged):
                badge = "- remove"
                badge_slot = "state.attention"
            elif entry.discovered:
                badge = "◂ found"
                badge_slot = "state.ok"
            elif entry.in_draft:
                badge = "in draft"
                badge_slot = "focus"
            elif entry.seen:
                badge = "seen"
                badge_slot = "muted"
            net = entry.net_tokens
            trail = f"+{net}"
            if net >= LARGE_STUB_TOKENS:
                trail_slot = "state.attention"

        marked: bool | None = (entry.python_name in self._staged) if entry.stageable else None
        meta = ""
        if self._legacy_mode:
            tok_lbl = format_token_estimate(
                entry.context_tokens if entry.tier == "sent" else entry.stub_tokens
            )
            meta = f"{entry.source} · {tok_lbl}"
            if entry.description:
                meta = f"{meta} · {entry.description}"

        return SheetRow(
            key=f"entry:{entry.tier}:{label}",
            label=label,
            meta=meta,
            badge=badge,
            badge_slot=badge_slot,
            depth=0 if self._legacy_mode else 1,
            folded=None,
            marked=marked,
            dim=not entry.enabled,
            trail="" if self._legacy_mode else trail,
            trail_slot=trail_slot,
        )

    def _build_detail(self, item: _DisplayRow | None) -> SheetDetail | None:
        if not self._show_detail or item is None:
            return None

        muted_s = resolve_style("muted")
        text_s = resolve_style("text")
        strong_s = resolve_style("strong")

        if item.entry is not None:
            entry = item.entry
            title = (
                f"^tool:{entry.python_name}"
                if entry.stageable and entry.python_name
                else entry.name
            )
            meta_parts = (
                [entry.source] if entry.source == entry.tier else [entry.source, entry.tier]
            )
            if entry.stageable:
                meta_parts.append(f"+{entry.net_tokens} tok")
            elif entry.tier == "sent" and entry.context_tokens:
                meta_parts.append(f"{_compact_tokens(entry.context_tokens)} tok/turn")
            elif entry.tier == "provider" and entry.provider_status:
                meta_parts.append(entry.provider_status)
            if entry.discovered:
                meta_parts.append("◂ found by search_tools")

            lines: list[Text] = []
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
                lines.append(Text(entry.description, style=muted_s))

            return SheetDetail(
                lines=tuple(lines),
                title=title,
                meta=" · ".join(meta_parts),
                scroll=self._detail_scroll,
            )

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
                lines.append(Text(f"provides {' · '.join(tool_names)}", style=text_s))
            lines.append(Text(""))
            action_word = "disables" if enabled else "enables"
            lines.append(
                Text(f"Ctrl+E {action_word} plugin tools (saved to config).", style=muted_s)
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
                if cache.list_tag:
                    lines.append(Text(f"list_tag   {cache.list_tag}", style=text_s))
                if cache.fetched_at is not None:
                    age = max(0, int(time.time() - cache.fetched_at))
                    lines.append(Text(f"fetched    {_format_age(age)} ago", style=text_s))
                lines.append(
                    Text(
                        f"refreshes  {cache.refreshes} · stale rejections {cache.stale_rejections}",
                        style=muted_s,
                    )
                )
                if cache.last_event:
                    lines.append(Text(f"last       {cache.last_event}", style=muted_s))
            lines.append(Text(""))
            lines.append(Text("Ctrl+R refreshes this server's tool cache.", style=muted_s))
            return SheetDetail(
                lines=tuple(lines),
                title=f"{group.key} · mcp",
                meta=_mcp_cache_badge(cache),
                scroll=self._detail_scroll,
            )

        lines = [
            Text(
                f"{group.key} · {item.matching_count} tools · {_compact_tokens(item.matching_tokens)} tok",
                style=text_s,
            )
        ]
        return SheetDetail(
            lines=tuple(lines),
            title=group.key,
            meta=group.kind,
            scroll=self._detail_scroll,
        )

    def _build_summary(self) -> str:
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

        total = sum(len(g.entries) for g in self._model.groups)
        parts = [f"{total} tools"]
        sent_group_tokens = sum(
            entry.context_tokens
            for g in self._model.groups
            if g.kind == "sent"
            for entry in g.entries
        )
        sent_tokens = sent_group_tokens or self._model.surface_tokens
        if sent_tokens:
            parts.append(f"sent {_compact_tokens(sent_tokens)} tok/turn")
        if self._model.searchable_tokens:
            parts.append(f"searchable {_compact_tokens(self._model.searchable_tokens)} on demand")
        return " · ".join(parts)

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

    def _build_hints(self, cur: _DisplayRow | None) -> str:
        space_will_toggle = self._query == "" or self._focus == "list" or self._query.endswith(" ")
        on_group = cur is not None and cur.entry is None
        non_stageable_explore = (
            self._intent == "explore"
            and self._staged == self._initial_staged
            and cur is not None
            and cur.entry is not None
            and not cur.entry.stageable
        )
        turn_active = self._turn_active()

        parts: list[str] = []
        if on_group:
            parts.append("Space/Enter fold")
        elif not non_stageable_explore:
            if space_will_toggle:
                parts.append("Space toggle")
            else:
                parts.append("Space ␣ next word")
                parts.append("Ctrl+Space toggle")
        parts.append("↑↓ move")
        parts.append("←→ tier")
        parts.append("? pane" if self._show_detail else "? inspect")
        if self._show_detail:
            parts.append("Alt+↑↓ scroll")
        if cur is not None:
            if cur.group.kind == "plugin":
                if turn_active:
                    parts.append("Ctrl+E after turn")
                else:
                    enabled = cur.group.plugin.enabled if cur.group.plugin is not None else True
                    parts.append("Ctrl+E disable tools" if enabled else "Ctrl+E enable tools")
            elif cur.group.kind == "mcp":
                parts.append("Ctrl+R after turn" if turn_active else "Ctrl+R refresh cache")
        if on_group:
            pass
        elif non_stageable_explore:
            parts.append("Enter close")
        else:
            parts.append("Enter apply")
        if self._query:
            parts.append("Esc clear")
        else:
            parts.append("Esc")
        return " · ".join(parts)

    def frame(self) -> SheetFrame:
        visible = self._visible_rows()
        cursor = self._clamped_cursor(visible)
        self._cursor = cursor
        cur = visible[cursor] if visible else None

        raw_tabs = self._tabs()
        tabs = tuple(SheetTab(label=f"{k} {cnt}", key=k) for k, cnt in raw_tabs)
        active_tab = self._active_tab_index(raw_tabs)
        detail = self._build_detail(cur)

        preview: tuple[Text, ...] = ()
        frame_detail: SheetDetail | None = detail
        if self._legacy_mode:
            preview = tuple(detail.lines[:5]) if detail is not None else ()
            frame_detail = None

        return SheetFrame(
            title="tools · stage" if self._intent == "stage" else "tools",
            summary=self._build_summary(),
            rows=tuple(self._to_sheet_row(item) for item in visible),
            cursor=cursor,
            query=self._query,
            query_placeholder="type to filter tools…",
            preview=preview,
            status=self._status,
            status_kind=self._status_kind,
            hints=self._build_hints(cur),
            empty_message="no matching tools",
            tabs=tabs,
            active_tab=active_tab,
            detail=frame_detail,
            echo=self._build_echo(),
            echo_label="draft",
            focus=cast("Any", self._focus),
            tall=True,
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
                self._status = f"{entry.name} is disabled · Ctrl+E on {entry.source} to enable"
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

    def _should_space_toggle(self) -> bool:
        return self._query == "" or self._focus == "list" or self._query.endswith(" ")

    def _handle_space(self) -> None:
        if self._should_space_toggle():
            self._toggle_current()
        else:
            self._query += " "
            self._focus = "filter"
            self._cursor = self._first_leaf_index(self._visible_rows())
            self._detail_scroll = 0

    def _finalize_result(self, result: ToolStagingResult | None) -> Any:
        if not self._legacy_mode or result is None:
            return result
        return result.added if result.added else None

    def handle(self, event: InputEvent) -> SheetStep[Any]:
        self._status = ""

        if isinstance(event, PasteEvent):
            clean = " ".join(event.text.splitlines()).strip()
            if clean:
                self._query += clean
                self._focus = "filter"
                self._cursor = self._first_leaf_index(self._visible_rows())
                self._detail_scroll = 0
            return SheetStep()

        if isinstance(event, TextEvent):
            for ch in event.text:
                if ch == "?":
                    self._show_detail = not self._show_detail
                    self._detail_scroll = 0
                elif ch == " ":
                    self._handle_space()
                elif ch.isprintable():
                    self._query += ch
                    self._focus = "filter"
                    self._cursor = self._first_leaf_index(self._visible_rows())
                    self._detail_scroll = 0
            return SheetStep()

        if not isinstance(event, KeyEvent):
            return SheetStep()

        name = event.name
        if name in ("escape", "ctrl_c", "ctrl_d"):
            if name == "escape" and self._query:
                self._query = ""
                self._focus = "list"
                self._cursor = self._first_leaf_index(self._visible_rows())
                self._detail_scroll = 0
                return SheetStep()
            return SheetStep(done=True, result=None)

        if name == "ctrl_space":
            self._toggle_current()
            return SheetStep()

        if name == "space":
            if self._legacy_mode:
                self._toggle_current()
            else:
                self._handle_space()
            return SheetStep()

        if name in ("tab", "right"):
            tabs = self._tabs()
            if tabs:
                cur_idx = self._active_tab_index(tabs)
                self._active_tab = tabs[(cur_idx + 1) % len(tabs)][0]
                self._cursor = self._first_leaf_index(self._visible_rows())
                self._detail_scroll = 0
            return SheetStep()

        if name in ("shift_tab", "left"):
            tabs = self._tabs()
            if tabs:
                cur_idx = self._active_tab_index(tabs)
                self._active_tab = tabs[(cur_idx - 1) % len(tabs)][0]
                self._cursor = self._first_leaf_index(self._visible_rows())
                self._detail_scroll = 0
            return SheetStep()

        if name == "alt_up":
            self._detail_scroll = max(0, self._detail_scroll - _DETAIL_LINE_STEP)
            return SheetStep()
        if name == "alt_down":
            self._detail_scroll += _DETAIL_LINE_STEP
            return SheetStep()
        if name in ("alt_pageup", "alt_page_up"):
            self._detail_scroll = max(0, self._detail_scroll - _DETAIL_PAGE_STEP)
            return SheetStep()
        if name in ("alt_pagedown", "alt_page_down"):
            self._detail_scroll += _DETAIL_PAGE_STEP
            return SheetStep()

        visible = self._visible_rows()
        if name in ("up", "ctrl_p"):
            if visible:
                self._cursor = max(0, self._clamped_cursor(visible) - 1)
            self._detail_scroll = 0
            self._focus = "list"
            return SheetStep()
        if name in ("down", "ctrl_n"):
            if visible:
                self._cursor = min(len(visible) - 1, self._clamped_cursor(visible) + 1)
            self._detail_scroll = 0
            self._focus = "list"
            return SheetStep()
        if name in ("pageup", "page_up"):
            if visible:
                self._cursor = max(0, self._clamped_cursor(visible) - _PAGE_STEP)
            self._detail_scroll = 0
            self._focus = "list"
            return SheetStep()
        if name in ("pagedown", "page_down"):
            if visible:
                self._cursor = min(len(visible) - 1, self._clamped_cursor(visible) + _PAGE_STEP)
            self._detail_scroll = 0
            self._focus = "list"
            return SheetStep()
        if name == "home":
            self._cursor = 0
            self._detail_scroll = 0
            self._focus = "list"
            return SheetStep()
        if name == "end":
            if visible:
                self._cursor = len(visible) - 1
            self._detail_scroll = 0
            self._focus = "list"
            return SheetStep()

        if name == "backspace":
            if self._query:
                self._query = self._query[:-1]
                self._cursor = self._first_leaf_index(self._visible_rows())
                self._detail_scroll = 0
            self._focus = "filter" if self._query else "list"
            return SheetStep()

        if name == "ctrl_u":
            self._query = ""
            self._focus = "list"
            self._cursor = self._first_leaf_index(self._visible_rows())
            self._detail_scroll = 0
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
            if self._legacy_mode and self._intent == "explore" and not self._staged:
                return SheetStep(done=True, result=None)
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
                staging = ToolStagingResult(added=added, removed=removed)
                return SheetStep(done=True, result=self._finalize_result(staging))
            self._show_detail = not self._show_detail
            self._detail_scroll = 0
            return SheetStep()

        return SheetStep()


class ToolPickerSheet(ToolCapabilitySheet):
    """Backward-compatible wrapper around ``ToolCapabilitySheet`` for legacy callers."""

    @classmethod
    def from_surface(
        cls,
        surface: ToolSurface,
        *,
        discovered_tools: Collection[str] = (),
    ) -> ToolPickerSheet:
        model = build_tool_capability_model(None, surface, discovered=discovered_tools)
        return cls(model, intent="stage", _legacy_mode=True)

    @classmethod
    def from_listing(
        cls,
        listing: ToolsListing,
        *,
        surface: ToolSurface | None = None,
        discovered_tools: Collection[str] = (),
    ) -> ToolPickerSheet:
        model = build_tool_capability_model(listing, surface, discovered=discovered_tools)
        return cls(model, intent="explore", _legacy_mode=True)


class EventsPickerSheet:
    """Interactive live sheet for ``/events`` and ``/events select``."""

    def __init__(
        self,
        *,
        manager: EventsPickerManager,
        descriptors_by_server: Mapping[str, Sequence[EventDescriptor]],
    ) -> None:
        self.controller = EventsPickerController(
            manager=manager,
            descriptors_by_server=descriptors_by_server,
        )
        self.state = self.controller.state
        self._show_preview = False
        self._finish_callback: Callable[[EventsPickerResult | None], None] | None = None

    def set_finish_callback(self, cb: Callable[[EventsPickerResult | None], None]) -> None:
        self._finish_callback = cb

    def on_effect_error(self, exc: Exception) -> None:
        self.state.status_message = f"Error: {exc}"

    def frame(self) -> SheetFrame:
        st = self.state
        tabs = " ".join(
            f"[{g}]" if idx == (st.group_index % len(st.groups)) else g
            for idx, g in enumerate(st.groups)
        )
        visible = st.visible
        rows: list[SheetRow] = []
        for idx, item in enumerate(visible):
            is_sub = st.is_item_subscribed(item)
            if item.kind == "subscribed" and item.subscription is not None:
                sub = item.subscription
                mode = "wake" if sub.wake else "passive"
                meta = f"{mode} · {sub.delivered} delivered · {sub.status}"
                rows.append(
                    SheetRow(
                        key=f"sub:{sub.key}:{idx}",
                        label=f"{item.server_name}/{item.name}",
                        folded=None,
                        marked=item.is_active,
                        meta=meta,
                        dim=item.is_dimmed,
                    )
                )
            else:
                req = item.required_args
                req_txt = f"({', '.join(f'{a}*' for a in req)})" if req else ""
                delivery = "/".join(item.descriptor.delivery) if item.descriptor else ""
                desc = (item.descriptor.description or "").strip() if item.descriptor else ""
                meta_parts = [p for p in (req_txt, delivery, desc) if p]
                rows.append(
                    SheetRow(
                        key=f"avail:{item.server_name}:{item.name}:{idx}",
                        label=f"{item.server_name}/{item.name}",
                        folded=None,
                        marked=is_sub,
                        meta=" · ".join(meta_parts),
                        dim=item.is_dimmed,
                    )
                )

        preview: tuple[Text, ...] = ()
        if self._show_preview and st.current is not None:
            muted_s = resolve_style("muted")
            detail_lines = [
                Text(ln.rstrip(), style=muted_s)
                for ln in format_event_detail_text(st.current).splitlines()
                if ln.strip()
            ]
            preview = tuple(detail_lines[:6])

        empty_msg = (
            "no subscriptions yet — press Tab to browse server events"
            if st.group == SUBSCRIBED_GROUP and not st.query
            else "no matching events"
        )
        return SheetFrame(
            title="events",
            summary=f"{tabs} · {len(visible)} shown",
            query=st.query,
            query_placeholder="type to filter events…",
            rows=tuple(rows),
            cursor=st.cursor,
            preview=preview,
            status=st.status_message,
            hints="↑↓ move · Tab group · Space sub/unsub · w wake · p poll · ? detail · Enter · Esc",
            empty_message=empty_msg,
        )

    def _space_step(self, item: EventsPickerItem) -> SheetStep[EventsPickerResult | None]:
        if item.is_active and item.subscription is not None:
            sub_key = item.subscription.key
            return SheetStep(effect=lambda: self.controller.unsubscribe_item(sub_key))
        if item.kind == "available":
            if not item.is_subscribable:
                self.state.status_message = f"{item.name} is not subscribable"
                return SheetStep()
            if item.required_args:
                self.state.status_message = "press Enter to fill required arguments in prompt"
                return SheetStep()

            async def _sub() -> None:
                await self.controller.subscribe_item(item)

            return SheetStep(effect=_sub)
        return SheetStep()

    def handle(self, event: InputEvent) -> SheetStep[EventsPickerResult | None] | None:
        st = self.state
        if isinstance(event, PasteEvent):
            clean = " ".join(event.text.splitlines()).strip()
            if clean:
                st.type_text(clean)
            return SheetStep()

        if isinstance(event, TextEvent):
            ch = event.text
            if ch == "?":
                self._show_preview = not self._show_preview
                return SheetStep()
            if ch == " ":
                if st.current is not None:
                    return self._space_step(st.current)
                return SheetStep()
            if (
                not st.query
                and st.current is not None
                and st.current.is_subscribed
                and st.current.subscription is not None
            ):
                sub = st.current.subscription
                if ch == "x":
                    return SheetStep(effect=lambda: self.controller.unsubscribe_item(sub.key))
                if st.current.is_active:
                    if ch == "w":
                        return SheetStep(effect=lambda: self.controller.toggle_wake_item(sub))
                    if ch == "p":
                        self.controller.poll_item(sub)
                        return SheetStep()
            if ch.isprintable() and not ch.isspace():
                st.type_text(ch)
            return SheetStep()

        name = event.name
        if name in ("escape", "ctrl_c", "ctrl_d"):
            if name == "escape" and st.query:
                st.clear_query()
                return SheetStep()
            return SheetStep(done=True, result=None)
        if name == "enter":
            action, payload = st.enter_action()
            if action == "close":
                return SheetStep(done=True, result=EventsPickerResult())
            if action == "prefill" and payload is not None:
                return SheetStep(done=True, result=EventsPickerResult(buffer_prefill=payload))
            if action == "subscribe" and st.current is not None:
                target = st.current

                async def _sub_and_finish() -> None:
                    res = await self.controller.subscribe_item(target)
                    if res is not None and self._finish_callback is not None:
                        self._finish_callback(res)

                return SheetStep(effect=_sub_and_finish)
            return SheetStep()
        if name == "space":
            if st.current is not None:
                return self._space_step(st.current)
            return SheetStep()
        if name == "delete":
            if (
                st.current is not None
                and st.current.is_subscribed
                and st.current.subscription is not None
            ):
                sub_key = st.current.subscription.key
                return SheetStep(effect=lambda: self.controller.unsubscribe_item(sub_key))
            return SheetStep()
        if name in ("tab", "right"):
            if name == "tab" or not st.query:
                st.cycle_group(1)
            return SheetStep()
        if name in ("shift_tab", "left"):
            if name == "shift_tab" or not st.query:
                st.cycle_group(-1)
            return SheetStep()
        if name == "up":
            st.move(-1)
            return SheetStep()
        if name == "down":
            st.move(1)
            return SheetStep()
        if name == "pageup":
            st.move(-_PAGE_STEP)
            return SheetStep()
        if name == "pagedown":
            st.move(_PAGE_STEP)
            return SheetStep()
        if name == "home":
            st.move_to(0)
            return SheetStep()
        if name == "end":
            st.move_to(max(0, len(st.visible) - 1))
            return SheetStep()
        if name == "backspace":
            st.backspace()
            return SheetStep()
        if name == "ctrl_u":
            st.clear_query()
            return SheetStep()
        return SheetStep()


def _server_detail_lines(status: ServerStatus) -> list[tuple[str, str]]:
    """Build compact ``(label, meta)`` child rows when a server row is unfolded in the menu."""
    details: list[tuple[str, str]] = []
    if status.error_message:
        details.append(("error", status.error_message.strip()))

    impl_parts: list[str] = []
    if status.implementation_name:
        impl = status.implementation_name
        if status.implementation_version:
            impl = f"{impl} {status.implementation_version}"
        impl_parts.append(impl)
    if status.protocol_version:
        impl_parts.append(f"mcp {status.protocol_version}")
    if status.session_id and status.protocol_era != "modern":
        short_sid = status.session_id[:14] + ("…" if len(status.session_id) > 14 else "")
        impl_parts.append(f"session {short_sid}")
    if impl_parts:
        details.append(("server", " · ".join(impl_parts)))

    total_calls = sum(status.call_counts.values()) if status.call_counts else 0
    health_parts: list[str] = [f"calls: {total_calls}"]
    if status.call_counts:
        top_methods = sorted(status.call_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:2]
        health_parts.append(", ".join(f"{m} {c}" for m, c in top_methods))
    if status.reconnect_count:
        health_parts.append(f"reconnects: {status.reconnect_count}")
    if status.protocol_era != "modern" and (
        (status.ping_ok_count or 0) > 0 or (status.ping_fail_count or 0) > 0
    ):
        ok_n = status.ping_ok_count or 0
        fail_n = status.ping_fail_count or 0
        health_parts.append(f"ping: {ok_n} ok / {fail_n} fail")
    details.append(("activity", " · ".join(health_parts)))

    policy_parts: list[str] = []
    if status.instructions_available:
        state_w = (
            "included" if status.instructions_included or status.instructions_enabled else "off"
        )
        policy_parts.append(f"instructions: {state_w}")
    if status.roots_configured:
        policy_parts.append(f"roots: {status.roots_count or 0}")
    if status.elicitation_mode and status.elicitation_mode != "none":
        policy_parts.append(f"elicitation: {status.elicitation_mode}")
    if status.sampling_mode and status.sampling_mode != "none":
        policy_parts.append(f"sampling: {status.sampling_mode}")
    if policy_parts:
        details.append(("client", " · ".join(policy_parts)))

    if (
        status.mcp_events_subscriptions is not None
        and status.mcp_events_subscriptions.has_subscriptions
    ):
        ev = status.mcp_events_subscriptions
        details.append(("events", f"{ev.active_count} active subscription(s)"))
    elif status.mcp_events_enabled:
        details.append(("events", "available"))

    return details


class McpServerSheet:
    """Calm full-width ``/mcp`` server menu with ``a`` / ``activity`` full-pane technical view."""

    def __init__(
        self,
        statuses: Mapping[str, ServerStatus],
        *,
        refresh_status: Callable[[], Awaitable[dict[str, ServerStatus]]] | None = None,
        reconnect_server: Callable[[str], Awaitable[str | None]] | None = None,
        template_expected: bool = False,
        copy_fn: Callable[[str, str], tuple[bool, str]] | None = None,
    ) -> None:
        self._statuses: dict[str, ServerStatus] = dict(statuses)
        self._refresh_status = refresh_status
        self._reconnect_server = reconnect_server
        self._template_expected = template_expected
        self._copy_fn = copy_fn
        self._expanded: set[str] = {
            name
            for name, st in self._statuses.items()
            if st.is_connected is False or bool(st.error_message)
        }
        self._cursor = 0
        self._view: Literal["list", "activity"] = "list"
        self._detail_scroll = 0
        self._status_msg = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"

    def _visible_entries(self) -> list[tuple[str, ServerStatus, tuple[str, str] | None]]:
        out: list[tuple[str, ServerStatus, tuple[str, str] | None]] = []
        for name, st in self._statuses.items():
            out.append((name, st, None))
            if name in self._expanded:
                for det in _server_detail_lines(st):
                    out.append((name, st, det))
        return out

    def _current_entry(self) -> tuple[str, ServerStatus, tuple[str, str] | None] | None:
        entries = self._visible_entries()
        if not entries:
            return None
        idx = max(0, min(self._cursor, len(entries) - 1))
        return entries[idx]

    def _current_server_name(self) -> str | None:
        entry = self._current_entry()
        return entry[0] if entry is not None else None

    def _select_server_by_name(self, srv: str) -> None:
        for idx, (s_name, _, det) in enumerate(self._visible_entries()):
            if s_name == srv and det is None:
                self._cursor = idx
                self._detail_scroll = 0
                return

    def _cycle_server(self, delta: int) -> None:
        names = list(self._statuses.keys())
        if len(names) <= 1:
            return
        cur = self._current_server_name()
        cur_idx = names.index(cur) if cur in names else 0
        nxt_srv = names[(cur_idx + delta) % len(names)]
        self._select_server_by_name(nxt_srv)

    def _move_cursor(self, new_idx: int) -> None:
        entries = self._visible_entries()
        if not entries:
            self._cursor = 0
            self._detail_scroll = 0
            return
        prev_srv = self._current_server_name()
        self._cursor = max(0, min(len(entries) - 1, new_idx))
        if self._current_server_name() != prev_srv:
            self._detail_scroll = 0

    def _open_activity_view(self) -> None:
        if self._current_server_name() is not None:
            self._view = "activity"
            self._detail_scroll = 0

    def _collapse_server(self, srv: str) -> None:
        if srv in self._expanded:
            self._expanded.remove(srv)
            self._select_server_by_name(srv)

    def _toggle_server(self, srv: str) -> None:
        if srv in self._expanded:
            self._collapse_server(srv)
        else:
            self._expanded.add(srv)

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

    def _scroll_detail(self, delta: int) -> None:
        srv = self._current_server_name()
        if srv is None or srv not in self._statuses:
            return
        from fast_agent.ui.live.mcp_inspector import build_mcp_inspection

        insp = build_mcp_inspection(
            srv,
            self._statuses[srv],
            template_expected=self._template_expected,
        )
        max_scroll = max(0, len(insp.lines) - 1)
        self._detail_scroll = max(0, min(max_scroll, self._detail_scroll + delta))

    def _jump_section(self, direction: int) -> None:
        srv = self._current_server_name()
        if srv is None or srv not in self._statuses:
            return
        from fast_agent.ui.live.mcp_inspector import build_mcp_inspection

        insp = build_mcp_inspection(
            srv,
            self._statuses[srv],
            template_expected=self._template_expected,
        )
        anchors = insp.anchors
        if not anchors:
            return
        if direction > 0:
            nxt = [a for a in anchors if a > self._detail_scroll]
            self._detail_scroll = nxt[0] if nxt else anchors[0]
        else:
            prv = [a for a in anchors if a < self._detail_scroll]
            self._detail_scroll = prv[-1] if prv else anchors[-1]

    def _copy_diagnostics(self) -> SheetStep[str | None]:
        srv = self._current_server_name()
        if srv is None or srv not in self._statuses:
            return SheetStep()
        from fast_agent.ui.live.clipboard import copy_text_with_fallback_file
        from fast_agent.ui.live.mcp_inspector import render_mcp_report_text

        report = render_mcp_report_text(
            self._statuses,
            template_expected=self._template_expected,
            only=srv,
        )
        label = f"{srv} diagnostics"
        if self._copy_fn is not None:
            ok, msg = self._copy_fn(report, label)
        else:
            ok, msg = copy_text_with_fallback_file(report, label=label)
        self._status_msg = msg
        self._status_kind = "info" if ok or msg.startswith("saved to ") else "error"
        return SheetStep()

    def _reconnect_step(self) -> SheetStep[str | None]:
        srv = self._current_server_name()
        if srv is None:
            return SheetStep()
        if self._reconnect_server is None:
            return SheetStep(done=True, result=f"/mcp reconnect {srv}")
        target_srv: str = srv
        self._status_msg = f"reconnecting {target_srv}…"
        self._status_kind = "info"

        async def _do_reconnect() -> None:
            assert self._reconnect_server is not None
            msg = await self._reconnect_server(target_srv)
            if self._refresh_status is not None:
                self._statuses = await self._refresh_status()
            self._status_msg = msg or f"reconnected {target_srv}"
            self._status_kind = "info"

        return SheetStep(effect=_do_reconnect)

    def _refresh_step(self) -> SheetStep[str | None]:
        if self._refresh_status is None:
            return SheetStep()
        self._status_msg = "refreshing…"
        self._status_kind = "info"

        async def _do_refresh() -> None:
            assert self._refresh_status is not None
            self._statuses = await self._refresh_status()
            self._status_msg = "refreshed"
            self._status_kind = "info"

        return SheetStep(effect=_do_refresh)

    def on_effect_error(self, exc: Exception) -> None:
        self._status_msg = f"Action failed: {exc}"
        self._status_kind = "error"

    def frame(self) -> SheetFrame:
        g = resolve_glyph_set()
        entries = self._visible_entries()
        if entries:
            self._cursor = max(0, min(self._cursor, len(entries) - 1))
        else:
            self._cursor = 0
            self._view = "list"

        inspections = self._build_inspections(g)
        cur_srv = self._current_server_name()

        # Full-pane activity & technical diagnostics view (uses 100% of sheet width)
        if self._view == "activity" and cur_srv is not None and cur_srv in inspections:
            cur_insp = inspections[cur_srv]
            clamped_scroll = max(0, min(max(0, len(cur_insp.lines) - 1), self._detail_scroll))
            names = list(self._statuses.keys())
            pos_prefix = f"{names.index(cur_srv) + 1}/{len(names)} · " if len(names) > 1 else ""
            srv_hint = " · [ ] server" if len(names) > 1 else ""
            return SheetFrame(
                title=f"mcp · {cur_srv}",
                summary=f"{pos_prefix}{cur_insp.meta}",
                rows=(),
                cursor=-1,
                detail=SheetDetail(
                    lines=cur_insp.lines,
                    title="",
                    meta="",
                    scroll=clamped_scroll,
                    keep_at_narrow=True,
                ),
                tall=True,
                status=self._status_msg,
                status_kind=self._status_kind,
                hints=(
                    f"↑↓ scroll · Tab section{srv_hint} · r reconnect · Ctrl+R refresh "
                    "· Ctrl+Y copy · p print · a/Esc back"
                ),
                empty_message="",
            )

        total_n = len(self._statuses)
        connected_n = sum(1 for st in self._statuses.values() if st.is_connected is not False)
        offline_n = sum(1 for st in self._statuses.values() if st.is_connected is False)
        attention_n = sum(
            1
            for name, insp in inspections.items()
            if self._statuses[name].is_connected is not False and insp.attention_count > 0
        )

        if not total_n:
            summary = "no servers"
        else:
            sum_parts = [f"{connected_n}/{total_n} connected"]
            if attention_n:
                sum_parts.append(f"{attention_n} attention")
            if offline_n:
                sum_parts.append(f"{offline_n} offline")
            summary = " · ".join(sum_parts)

        arrow_r = "->" if g.rail == "|" else "→"
        rows: list[SheetRow] = []
        for idx, (srv_name, st, det) in enumerate(entries):
            if det is None:
                is_exp = srv_name in self._expanded
                insp = inspections[srv_name]
                if insp.failed:
                    glyph = g.fail
                    slot = "state.fail"
                    meta_slot = "state.fail"
                elif insp.attention_count > 0:
                    glyph = g.needs_you
                    slot = "state.attention"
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
                total_calls = sum(st.call_counts.values()) if st.call_counts else 0
                if insp.failed:
                    if st.reconnect_count:
                        r_w = "reconnect" if st.reconnect_count == 1 else "reconnects"
                        row_meta = f"{insp.health} · {st.reconnect_count} {r_w}"
                    else:
                        row_meta = insp.health
                elif insp.attention_count > 0:
                    lead_issue = insp.first_issue or insp.health
                    extra = f" · +{insp.attention_count - 1}" if insp.attention_count > 1 else ""
                    row_meta = f"{lead_issue}{extra}"
                else:
                    c_sfx = (
                        f" · {total_calls} call{'s' if total_calls != 1 else ''}"
                        if total_calls > 0
                        else ""
                    )
                    row_meta = f"{insp.health}{c_sfx}"

                rows.append(
                    SheetRow(
                        key=f"srv:{srv_name}",
                        label=srv_name,
                        folded=not is_exp,
                        state_glyph=glyph,
                        state_slot=slot,
                        badge=transport,
                        badge_slot="muted",
                        meta=row_meta,
                        meta_slot=meta_slot,
                    )
                )
            else:
                d_lbl, d_meta = det
                is_err = d_lbl == "error"
                is_act = d_lbl == "activity"
                rows.append(
                    SheetRow(
                        key=f"srv:{srv_name}:det:{idx}",
                        label=d_lbl,
                        depth=1,
                        folded=None,
                        meta=d_meta,
                        state_glyph=g.fail if is_err else "",
                        state_slot="state.fail" if is_err else "muted",
                        dim=not is_err,
                        wrap_meta=is_err,
                        trail=f"a {arrow_r}" if is_act else "",
                    )
                )

        return SheetFrame(
            title="mcp servers",
            summary=summary,
            rows=tuple(rows),
            cursor=self._cursor,
            status=self._status_msg,
            status_kind=self._status_kind,
            hints=(
                "↑↓ move · Enter fold · a activity · r reconnect · d disconnect "
                "· t tools · e events · c connect · Ctrl+Y copy · Esc close"
            ),
            empty_message="no MCP servers attached — press c to /connect one",
        )

    def handle(self, event: InputEvent) -> SheetStep[str | None] | None:
        self._status_msg = ""
        entries = self._visible_entries()

        # Full-pane activity view keybindings
        if self._view == "activity":
            if isinstance(event, TextEvent):
                raw_ch = event.text
                if raw_ch == "[":
                    self._cycle_server(-1)
                    return SheetStep()
                if raw_ch == "]":
                    self._cycle_server(1)
                    return SheetStep()
                ch = raw_ch.lower()
                if ch in ("a", "q"):
                    self._view = "list"
                    return SheetStep()
                if ch == "r":
                    return self._reconnect_step()
                if ch == "d":
                    srv = self._current_server_name()
                    if srv is not None:
                        return SheetStep(done=True, result=f"/mcp disconnect {srv}")
                    return SheetStep()
                if ch == "p":
                    srv = self._current_server_name()
                    if srv is not None:
                        return SheetStep(done=True, result=f"@print:{srv}")
                    return SheetStep()
                if ch == "t":
                    return SheetStep(done=True, result="/tools")
                if ch == "s":
                    srv = self._current_server_name()
                    if (
                        srv is not None
                        and self._statuses.get(srv)
                        and self._statuses[srv].mcp_skills_enabled
                    ):
                        return SheetStep(done=True, result=f"/skills available --registry {srv}")
                    return SheetStep(done=True, result="/skills")
                if ch == "e":
                    return SheetStep(done=True, result="/events select")
                return SheetStep()

            if isinstance(event, KeyEvent):
                name = event.name
                if name in ("ctrl_c", "ctrl_d"):
                    return SheetStep(done=True, result=None)
                if name in ("escape", "backspace", "left"):
                    self._view = "list"
                    return SheetStep()
                if name == "ctrl_y":
                    return self._copy_diagnostics()
                if name == "ctrl_r":
                    return self._refresh_step()
                if name == "tab":
                    self._jump_section(1)
                    return SheetStep()
                if name == "shift_tab":
                    self._jump_section(-1)
                    return SheetStep()
                if name == "down":
                    self._scroll_detail(1)
                    return SheetStep()
                if name == "up":
                    self._scroll_detail(-1)
                    return SheetStep()
                if name == "alt_down":
                    self._scroll_detail(_DETAIL_LINE_STEP)
                    return SheetStep()
                if name == "alt_up":
                    self._scroll_detail(-_DETAIL_LINE_STEP)
                    return SheetStep()
                if name in ("pagedown", "alt_pagedown", "space"):
                    self._scroll_detail(_DETAIL_PAGE_STEP)
                    return SheetStep()
                if name in ("pageup", "alt_pageup"):
                    self._scroll_detail(-_DETAIL_PAGE_STEP)
                    return SheetStep()
                if name == "home":
                    self._detail_scroll = 0
                    return SheetStep()
                if name == "end":
                    self._scroll_detail(10_000)
                    return SheetStep()
            return SheetStep()

        # Normal menu keybindings
        if isinstance(event, TextEvent):
            ch = event.text.lower()
            if ch == " ":
                cur_ent = self._current_entry()
                if cur_ent is not None:
                    srv, _, det = cur_ent
                    if det is not None:
                        self._open_activity_view()
                    else:
                        self._toggle_server(srv)
                return SheetStep()
            if ch == "a":
                self._open_activity_view()
                return SheetStep()
            if ch == "t":
                return SheetStep(done=True, result="/tools")
            if ch == "s":
                srv = self._current_server_name()
                if (
                    srv is not None
                    and self._statuses.get(srv)
                    and self._statuses[srv].mcp_skills_enabled
                ):
                    return SheetStep(done=True, result=f"/skills available --registry {srv}")
                return SheetStep(done=True, result="/skills")
            if ch == "e":
                return SheetStep(done=True, result="/events select")
            if ch == "c":
                return SheetStep(done=True, result="/connect")
            if ch == "d":
                srv = self._current_server_name()
                if srv is not None:
                    return SheetStep(done=True, result=f"/mcp disconnect {srv}")
                return SheetStep()
            if ch == "p":
                srv = self._current_server_name()
                if srv is not None:
                    return SheetStep(done=True, result=f"@print:{srv}")
                return SheetStep()
            if ch == "r":
                return self._reconnect_step()
            return SheetStep()

        if isinstance(event, KeyEvent):
            name = event.name
            if name in ("escape", "ctrl_c", "ctrl_d"):
                return SheetStep(done=True, result=None)
            if name == "ctrl_y":
                return self._copy_diagnostics()
            if name == "ctrl_r":
                return self._refresh_step()
            if name in ("enter", "space"):
                cur_ent = self._current_entry()
                if cur_ent is not None:
                    srv, _, det = cur_ent
                    if det is not None:
                        self._open_activity_view()
                    else:
                        self._toggle_server(srv)
                return SheetStep()
            if name == "right":
                cur_ent = self._current_entry()
                if cur_ent is not None:
                    srv, _, det = cur_ent
                    if det is not None:
                        self._open_activity_view()
                    else:
                        self._expanded.add(srv)
                return SheetStep()
            if name == "left":
                srv = self._current_server_name()
                if srv is not None:
                    self._collapse_server(srv)
                return SheetStep()
            if name == "up" and entries:
                self._move_cursor(self._cursor - 1)
                return SheetStep()
            if name == "down" and entries:
                self._move_cursor(self._cursor + 1)
                return SheetStep()
            if name == "home":
                self._move_cursor(0)
                return SheetStep()
            if name == "end" and entries:
                self._move_cursor(len(entries) - 1)
                return SheetStep()
        return SheetStep()
