"""Interactive live domain sheets for ``/tools``, ``/events``, and ``/mcp``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rich.text import Text

from fast_agent.commands.handlers.events import EventsPickerResult
from fast_agent.commands.tool_summaries import (
    ProviderToolSummary,
    ToolsListing,
    ToolSummary,
    format_token_estimate,
    provider_tool_status_label,
)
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
    SheetFrame,
    SheetRow,
    SheetStep,
    TextEvent,
)
from fast_agent.ui.live.styles import (
    highlight_python_ansi16,
    resolve_glyph_set,
    resolve_style,
)
from fast_agent.ui.tool_picker import (
    ALL_SOURCES_LABEL,
    ToolPickerItem,
    ToolPickerState,
    tool_picker_items,
)
from fast_agent.utils.count_display import format_count

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence

    from fast_agent.mcp.aggregator_status import ServerStatus
    from fast_agent.mcp.events_extension import EventDescriptor
    from fast_agent.tools.tool_surface import ToolSurface


_PAGE_STEP = 8


def _stub_preview_texts(stub: str, description: str) -> tuple[Text, ...]:
    out: list[Text] = []
    stub_clean = "\n".join(ln for ln in stub.splitlines() if ln.strip())
    if stub_clean:
        hl = highlight_python_ansi16(stub_clean)
        for ln in hl.split("\n")[:4]:
            out.append(ln)
    if description and description not in stub:
        out.append(Text(description, style=resolve_style("muted")))
    return tuple(out[:5])


@dataclass(frozen=True, slots=True)
class _ExplorerEntry:
    """Unified tool row across ``sent``, ``callable``, and ``searchable`` tiers."""

    tier: Literal["sent", "callable", "searchable"]
    name: str
    python_name: str | None
    source: str
    description: str
    stub: str
    tokens: int
    seen: bool = False
    selectable: bool = False

    def matches(self, query: str) -> bool:
        needle = query.casefold()
        fields = (
            self.name.casefold(),
            (self.python_name or "").casefold(),
            self.source.casefold(),
            self.tier.casefold(),
            self.description.casefold(),
        )
        if any(needle in f for f in fields):
            return True
        terms = [
            t
            for t in query.casefold().replace("_", " ").replace("-", " ").replace("/", " ").split()
            if t
        ]
        words = [
            w
            for f in fields
            for w in f.replace("_", " ").replace("-", " ").replace("/", " ").split()
            if w
        ]
        return bool(terms) and all(any(w.startswith(t) for w in words) for t in terms)


class ToolPickerSheet:
    """Interactive live sheet for ``/tools select`` and 3-tier ``/tools`` inspection."""

    def __init__(
        self,
        *,
        mode: Literal["select", "explore"],
        picker_state: ToolPickerState | None = None,
        explorer_entries: Sequence[_ExplorerEntry] = (),
        discovered_tools: Collection[str] = (),
    ) -> None:
        self._mode = mode
        self._picker_state = picker_state
        self._explorer_entries = tuple(explorer_entries)
        self._discovered = set(discovered_tools)
        self._query = ""
        self._tab_index = 0
        self._cursor = 0
        self._selected_explore: dict[str, _ExplorerEntry] = {}
        self._show_preview = mode == "select"
        self._status = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"

    @classmethod
    def from_surface(
        cls,
        surface: ToolSurface,
        *,
        discovered_tools: Collection[str] = (),
    ) -> ToolPickerSheet:
        items = tool_picker_items(surface)
        return cls(
            mode="select",
            picker_state=ToolPickerState(items),
            discovered_tools=discovered_tools,
        )

    @classmethod
    def from_listing(
        cls,
        listing: ToolsListing,
        *,
        surface: ToolSurface | None = None,
        discovered_tools: Collection[str] = (),
    ) -> ToolPickerSheet:
        stub_by_py: dict[str, ToolPickerItem] = {}
        if surface is not None:
            for p_item in tool_picker_items(surface):
                stub_by_py[p_item.name] = p_item

        entries: list[_ExplorerEntry] = []

        def _summary_entry(
            s: ToolSummary, tier: Literal["sent", "callable", "searchable"]
        ) -> _ExplorerEntry:
            py_name = s.python_name or (s.name if tier != "sent" else None)
            p_info = stub_by_py.get(py_name or "")
            stub_txt = (
                p_info.stub
                if p_info is not None
                else (s.signature or s.template or s.name)
            )
            tok = (
                p_info.tokens
                if p_info is not None
                else (s.context_tokens if tier == "sent" else s.stub_tokens) or 0
            )
            return _ExplorerEntry(
                tier=tier,
                name=s.name,
                python_name=py_name,
                source=s.source or s.group or "local",
                description=(s.description or "").strip(),
                stub=stub_txt,
                tokens=tok,
                seen=p_info.seen if p_info is not None else False,
                selectable=(tier in ("callable", "searchable") and bool(py_name)),
            )

        for s in listing.upfront:
            entries.append(_summary_entry(s, "callable"))
        for s in listing.deferred:
            entries.append(_summary_entry(s, "searchable"))
        for s in listing.model:
            entries.append(_summary_entry(s, "sent"))
        for p in listing.provider:
            if isinstance(p, ProviderToolSummary):
                st_lbl = provider_tool_status_label(p)
                entries.append(
                    _ExplorerEntry(
                        tier="sent",
                        name=p.name,
                        python_name=None,
                        source="provider",
                        description=f"{st_lbl} · {p.description}".strip(" ·"),
                        stub=f"{p.name} ({p.suffix}, {st_lbl})",
                        tokens=0,
                        selectable=False,
                    )
                )

        return cls(
            mode="explore",
            explorer_entries=entries,
            discovered_tools=discovered_tools,
        )

    def _render_select_frame(self) -> SheetFrame:
        assert self._picker_state is not None
        st = self._picker_state
        visible = st.visible
        src_tabs: list[str] = []
        for idx, src in enumerate(st.sources):
            lbl = ALL_SOURCES_LABEL if src is None else src
            src_tabs.append(f"[{lbl}]" if idx == st.source_index else lbl)
        tabs_str = " ".join(src_tabs)

        sel_count = len(st.selected)
        sel_meta = (
            f"selected: {sel_count} ({format_token_estimate(st.selected_tokens)})"
            if sel_count
            else format_count(len(visible), "function")
        )

        rows: list[SheetRow] = []
        for item in visible:
            in_found = item.name in self._discovered or item.tool_name in self._discovered
            badge = (
                "◂ found"
                if in_found
                else ("seen" if item.seen else ("searchable" if item.deferred else ""))
            )
            badge_slot = "state.ok_tick" if in_found else "muted"
            tok_txt = format_token_estimate(item.tokens) if item.tokens else ""
            meta_parts = [
                p
                for p in (item.source if st.source is None else "", tok_txt, item.description)
                if p
            ]
            rows.append(
                SheetRow(
                    key=item.name,
                    label=item.row_name if st.source is not None else item.name,
                    folded=None,
                    marked=(item.name in st.selected),
                    badge=badge,
                    badge_slot=badge_slot,
                    meta=" · ".join(meta_parts),
                    dim=item.seen and item.name not in st.selected,
                )
            )

        preview: tuple[Text, ...] = ()
        if self._show_preview and st.current is not None:
            preview = _stub_preview_texts(st.current.stub, st.current.description)

        return SheetFrame(
            title="tools select",
            summary=f"{tabs_str} · {sel_meta}",
            query=st.query,
            query_placeholder="type to filter functions…",
            rows=tuple(rows),
            cursor=st.cursor,
            preview=preview,
            status=self._status,
            status_kind=self._status_kind,
            hints="↑↓ move · Space toggle ^tool: · Tab source · ? schema · Enter attach · Esc cancel",
            empty_message="no matching functions",
        )

    def _explore_tabs(self) -> list[str]:
        tiers: list[str] = ["all"]
        for t in ("callable", "searchable", "sent"):
            if any(e.tier == t for e in self._explorer_entries):
                tiers.append(t)
        return tiers

    def _explore_visible(self) -> list[_ExplorerEntry]:
        tabs = self._explore_tabs()
        active_tab = tabs[self._tab_index % len(tabs)]
        return [
            e
            for e in self._explorer_entries
            if (active_tab == "all" or e.tier == active_tab)
            and (not self._query or e.matches(self._query))
        ]

    def _render_explore_frame(self) -> SheetFrame:
        tabs = self._explore_tabs()
        active_idx = self._tab_index % len(tabs)
        tabs_str = " ".join(f"[{t}]" if i == active_idx else t for i, t in enumerate(tabs))
        visible = self._explore_visible()
        if visible:
            self._cursor = max(0, min(self._cursor, len(visible) - 1))
        else:
            self._cursor = 0

        sel_count = len(self._selected_explore)
        sel_tok = sum(e.tokens for e in self._selected_explore.values())
        meta_right = (
            f"staged: {sel_count} ({format_token_estimate(sel_tok)})"
            if sel_count
            else f"{len(visible)}/{len(self._explorer_entries)} tools"
        )

        rows: list[SheetRow] = []
        for e in visible:
            py = e.python_name or ""
            in_found = bool(py and py in self._discovered) or (e.name in self._discovered)
            badge = "◂ found" if in_found else e.tier
            badge_slot = "state.ok_tick" if in_found else "muted"
            tok_txt = format_token_estimate(e.tokens) if e.tokens else ""
            meta_parts = [p for p in (e.source, tok_txt, e.description) if p]
            rows.append(
                SheetRow(
                    key=f"{e.tier}:{e.name}",
                    label=py or e.name,
                    folded=None,
                    marked=(py in self._selected_explore) if e.selectable else None,
                    badge=badge,
                    badge_slot=badge_slot,
                    meta=" · ".join(meta_parts),
                )
            )

        preview: tuple[Text, ...] = ()
        if self._show_preview and visible:
            cur = visible[self._cursor]
            preview = _stub_preview_texts(cur.stub, cur.description)

        enter_hint = "Enter attach ^tool:" if sel_count else "Enter/Esc close"
        return SheetFrame(
            title="tools",
            summary=f"{tabs_str} · {meta_right}",
            query=self._query,
            query_placeholder="type to filter tools…",
            rows=tuple(rows),
            cursor=self._cursor,
            preview=preview,
            status=self._status,
            status_kind=self._status_kind,
            hints=f"↑↓ move · Tab tier · Space stage ^tool: · ? schema · {enter_hint}",
            empty_message="no matching tools",
        )

    def frame(self) -> SheetFrame:
        if self._mode == "select":
            return self._render_select_frame()
        return self._render_explore_frame()

    def handle(self, event: InputEvent) -> SheetStep[tuple[str, ...] | None] | None:
        self._status = ""
        if self._mode == "select":
            return self._handle_select_event(event)
        return self._handle_explore_event(event)

    def _handle_select_event(self, event: InputEvent) -> SheetStep[tuple[str, ...] | None]:
        assert self._picker_state is not None
        st = self._picker_state
        if isinstance(event, PasteEvent):
            clean = " ".join(event.text.splitlines()).strip()
            if clean:
                st.type_text(clean)
            return SheetStep()
        if isinstance(event, TextEvent):
            if event.text == "?":
                self._show_preview = not self._show_preview
                return SheetStep()
            if event.text == " ":
                st.toggle()
                return SheetStep()
            if event.text.isprintable():
                st.type_text(event.text)
            return SheetStep()

        name = event.name
        if name in ("escape", "ctrl_c", "ctrl_d"):
            if name == "escape" and st.query:
                st.clear_query()
                return SheetStep()
            return SheetStep(done=True, result=None)
        if name == "enter":
            chosen = st.chosen_names()
            return SheetStep(done=True, result=chosen if chosen else None)
        if name == "space":
            st.toggle()
            return SheetStep()
        if name in ("tab", "right"):
            if name == "tab" or not st.query:
                st.cycle_source(1)
            return SheetStep()
        if name in ("shift_tab", "left"):
            if name == "shift_tab" or not st.query:
                st.cycle_source(-1)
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

    def _toggle_explore_current(self) -> None:
        visible = self._explore_visible()
        if not visible:
            return
        cur = visible[max(0, min(self._cursor, len(visible) - 1))]
        if not cur.selectable or not cur.python_name:
            self._status = f"{cur.name} is already sent directly to the model"
            self._status_kind = "info"
            return
        if self._selected_explore.pop(cur.python_name, None) is None:
            self._selected_explore[cur.python_name] = cur

    def _handle_explore_event(self, event: InputEvent) -> SheetStep[tuple[str, ...] | None]:
        if isinstance(event, PasteEvent):
            clean = " ".join(event.text.splitlines()).strip()
            if clean:
                self._query += clean
                self._cursor = 0
            return SheetStep()
        if isinstance(event, TextEvent):
            if event.text == "?":
                self._show_preview = not self._show_preview
                return SheetStep()
            if event.text == " ":
                self._toggle_explore_current()
                return SheetStep()
            if event.text.isprintable():
                self._query += event.text
                self._cursor = 0
            return SheetStep()

        name = event.name
        if name in ("escape", "ctrl_c", "ctrl_d"):
            if name == "escape" and self._query:
                self._query = ""
                self._cursor = 0
                return SheetStep()
            return SheetStep(done=True, result=None)
        if name == "enter":
            if self._selected_explore:
                return SheetStep(done=True, result=tuple(self._selected_explore))
            return SheetStep(done=True, result=None)
        if name == "space":
            self._toggle_explore_current()
            return SheetStep()
        if name == "tab":
            self._tab_index = (self._tab_index + 1) % len(self._explore_tabs())
            self._cursor = 0
            return SheetStep()
        if name == "shift_tab":
            self._tab_index = (self._tab_index - 1) % len(self._explore_tabs())
            self._cursor = 0
            return SheetStep()
        visible = self._explore_visible()
        if name == "up" and visible:
            self._cursor = max(0, self._cursor - 1)
            return SheetStep()
        if name == "down" and visible:
            self._cursor = min(len(visible) - 1, self._cursor + 1)
            return SheetStep()
        if name == "pageup" and visible:
            self._cursor = max(0, self._cursor - _PAGE_STEP)
            return SheetStep()
        if name == "pagedown" and visible:
            self._cursor = min(len(visible) - 1, self._cursor + _PAGE_STEP)
            return SheetStep()
        if name == "home":
            self._cursor = 0
            return SheetStep()
        if name == "end" and visible:
            self._cursor = len(visible) - 1
            return SheetStep()
        if name == "backspace" and self._query:
            self._query = self._query[:-1]
            self._cursor = 0
            return SheetStep()
        if name == "ctrl_u" and self._query:
            self._query = ""
            self._cursor = 0
            return SheetStep()
        return SheetStep()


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


def _plain_server_capabilities(status: ServerStatus) -> list[str]:
    """Translate ``ServerStatus`` capabilities into plain words (never cryptic ``Sch✓`` codes)."""
    caps: list[str] = []
    sc = status.server_capabilities
    if sc is not None:
        if getattr(sc, "tools", None) is not None:
            caps.append("tools")
        if getattr(sc, "resources", None) is not None:
            caps.append("resources")
        if getattr(sc, "prompts", None) is not None:
            caps.append("prompts")
        if getattr(sc, "logging", None) is not None:
            caps.append("logs")
    if status.mcp_events_enabled:
        caps.append("events")
    if status.mcp_tasks_enabled:
        caps.append("tasks")
    if status.mcp_skills_enabled:
        caps.append("skills")
    return caps


def _server_detail_lines(status: ServerStatus) -> list[tuple[str, str]]:
    """Build ``(label, meta)`` child detail rows for an expanded ``ServerStatus``."""
    details: list[tuple[str, str]] = []
    impl_parts: list[str] = []
    if status.implementation_name:
        impl = status.implementation_name
        if status.implementation_version:
            impl = f"{impl} {status.implementation_version}"
        impl_parts.append(impl)
    if status.protocol_version:
        impl_parts.append(f"mcp {status.protocol_version}")
    if status.session_id:
        short_sid = status.session_id[:14] + ("…" if len(status.session_id) > 14 else "")
        impl_parts.append(f"session {short_sid}")
    if impl_parts:
        details.append(("server", " · ".join(impl_parts)))

    total_calls = sum(status.call_counts.values()) if status.call_counts else 0
    health_parts: list[str] = [f"calls: {total_calls}"]
    if status.reconnect_count:
        health_parts.append(f"reconnects: {status.reconnect_count}")
    if status.ping_ok_count is not None or status.ping_fail_count is not None:
        ok_n = status.ping_ok_count or 0
        fail_n = status.ping_fail_count or 0
        health_parts.append(f"ping: {ok_n} ok / {fail_n} fail")
    details.append(("activity", " · ".join(health_parts)))

    policy_parts: list[str] = []
    if status.instructions_available:
        state_w = "included" if status.instructions_included or status.instructions_enabled else "off"
        policy_parts.append(f"instructions: {state_w}")
    if status.roots_configured:
        policy_parts.append(f"roots: {status.roots_count or 0}")
    if status.elicitation_mode and status.elicitation_mode != "none":
        policy_parts.append(f"elicitation: {status.elicitation_mode}")
    if status.sampling_mode and status.sampling_mode != "none":
        policy_parts.append(f"sampling: {status.sampling_mode}")
    if policy_parts:
        details.append(("client", " · ".join(policy_parts)))

    if status.mcp_events_subscriptions is not None:
        ev = status.mcp_events_subscriptions
        active_ev = getattr(ev, "active_count", None)
        if active_ev is not None:
            details.append(("events", f"{active_ev} active subscription(s)"))

    if status.error_message:
        details.append(("error", status.error_message.strip()))

    return details


class McpServerSheet:
    """Foldable ``fx``-style live ``/mcp`` inspector sheet."""

    def __init__(
        self,
        statuses: Mapping[str, ServerStatus],
        *,
        refresh_status: Callable[[], Awaitable[dict[str, ServerStatus]]] | None = None,
        reconnect_server: Callable[[str], Awaitable[str | None]] | None = None,
    ) -> None:
        self._statuses: dict[str, ServerStatus] = dict(statuses)
        self._refresh_status = refresh_status
        self._reconnect_server = reconnect_server
        self._expanded: set[str] = {
            name
            for name, st in self._statuses.items()
            if st.is_connected is False or bool(st.error_message)
        }
        self._cursor = 0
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

    def _current_server_name(self) -> str | None:
        entries = self._visible_entries()
        if not entries:
            return None
        idx = max(0, min(self._cursor, len(entries) - 1))
        return entries[idx][0]

    def _collapse_server(self, srv: str) -> None:
        if srv in self._expanded:
            self._expanded.remove(srv)
            for i, (s_name, _, det) in enumerate(self._visible_entries()):
                if s_name == srv and det is None:
                    self._cursor = i
                    break

    def _toggle_server(self, srv: str) -> None:
        if srv in self._expanded:
            self._collapse_server(srv)
        else:
            self._expanded.add(srv)

    def on_effect_error(self, exc: Exception) -> None:
        self._status_msg = f"Reconnect failed: {exc}"
        self._status_kind = "error"

    def frame(self) -> SheetFrame:
        g = resolve_glyph_set()
        entries = self._visible_entries()
        if entries:
            self._cursor = max(0, min(self._cursor, len(entries) - 1))
        else:
            self._cursor = 0

        connected_n = sum(1 for st in self._statuses.values() if st.is_connected is not False)
        total_n = len(self._statuses)
        summary = f"{connected_n}/{total_n} connected" if total_n else "no servers"

        rows: list[SheetRow] = []
        for idx, (srv_name, st, det) in enumerate(entries):
            if det is None:
                is_exp = srv_name in self._expanded
                if st.is_connected is False or st.error_message:
                    glyph = g.fail
                    slot = "state.fail"
                elif st.is_connected is True:
                    glyph = g.done_dot
                    slot = "state.ok_tick"
                else:
                    glyph = g.idle
                    slot = "muted"
                transport = st.transport or "stdio"
                caps = _plain_server_capabilities(st)
                if caps:
                    caps_txt = " ".join(caps)
                elif st.is_connected is False:
                    caps_txt = "disconnected"
                elif st.is_connected is True:
                    caps_txt = "connected"
                else:
                    caps_txt = "idle"
                rows.append(
                    SheetRow(
                        key=f"srv:{srv_name}",
                        label=srv_name,
                        folded=not is_exp,
                        state_glyph=glyph,
                        state_slot=slot,
                        badge=transport,
                        badge_slot="muted",
                        meta=caps_txt,
                    )
                )
            else:
                d_lbl, d_meta = det
                is_err = d_lbl == "error"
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
                    )
                )

        return SheetFrame(
            title="mcp servers",
            summary=summary,
            rows=tuple(rows),
            cursor=self._cursor,
            status=self._status_msg,
            status_kind=self._status_kind,
            hints="↑↓ move · Enter/Space fold · r reconnect · t tools · e events · c connect · Esc close",
            empty_message="no MCP servers attached — press c to /connect one",
        )

    def handle(self, event: InputEvent) -> SheetStep[str | None] | None:
        self._status_msg = ""
        entries = self._visible_entries()

        if isinstance(event, TextEvent):
            ch = event.text.lower()
            if ch == " ":
                srv = self._current_server_name()
                if srv is not None:
                    self._toggle_server(srv)
                return SheetStep()
            if ch == "a":
                if len(self._expanded) < len(self._statuses):
                    self._expanded = set(self._statuses.keys())
                else:
                    self._expanded.clear()
                return SheetStep()
            if ch == "t":
                return SheetStep(done=True, result="/tools")
            if ch == "e":
                return SheetStep(done=True, result="/events select")
            if ch == "c":
                return SheetStep(done=True, result="/connect")
            if ch == "r":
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
            return SheetStep()

        if isinstance(event, KeyEvent):
            name = event.name
            if name in ("escape", "ctrl_c", "ctrl_d"):
                return SheetStep(done=True, result=None)
            if name in ("enter", "space"):
                srv = self._current_server_name()
                if srv is not None:
                    self._toggle_server(srv)
                return SheetStep()
            if name == "right":
                srv = self._current_server_name()
                if srv is not None:
                    self._expanded.add(srv)
                return SheetStep()
            if name == "left":
                srv = self._current_server_name()
                if srv is not None:
                    self._collapse_server(srv)
                return SheetStep()
            if name == "up" and entries:
                self._cursor = max(0, self._cursor - 1)
                return SheetStep()
            if name == "down" and entries:
                self._cursor = min(len(entries) - 1, self._cursor + 1)
                return SheetStep()
            if name == "home":
                self._cursor = 0
                return SheetStep()
            if name == "end" and entries:
                self._cursor = len(entries) - 1
                return SheetStep()
        return SheetStep()
