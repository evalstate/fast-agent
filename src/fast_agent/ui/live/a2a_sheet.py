"""Interactive live bottom sheet for ``/a2a`` with detail tabs and inline connect form."""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rich.text import Text

from fast_agent.a2a.connect import A2AConnectRequest, parse_a2a_connect_arguments
from fast_agent.commands.handlers.a2a import A2AAgentSummary, default_a2a_agent_name
from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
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
    step_list_cursor,
    step_tab_index,
)
from fast_agent.ui.live.styles import resolve_glyph_set, resolve_style
from fast_agent.ui.sheet_hints import (
    PRIO_ACTION,
    PRIO_CHROME,
    PRIO_NAV,
    action_hint,
    enter_hint,
    esc_hint,
    esc_step_hint,
    list_hints,
    scroll_hint,
    space_hint,
    tab_fields_hint,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

_PAGE_STEP = 8

type A2ADetailView = Literal["overview", "tasks", "card", "transport"]
type A2ASheetMode = Literal["browse", "detail", "connect"]

_DETAIL_TABS: tuple[A2ADetailView, ...] = ("overview", "tasks", "card", "transport")
_DETAIL_SHORTCUTS: dict[str, A2ADetailView] = {"t": "tasks", "c": "card", "x": "transport"}
_FORM_FIELDS: tuple[str, ...] = ("url", "name", "transport", "auth_token")
_TRANSPORT_CHOICES: tuple[str, ...] = ("auto", "jsonrpc", "http+json")


@dataclass(frozen=True, slots=True)
class A2ASheetResult:
    """Result emitted when ``A2AAgentSheet`` finishes with an action."""

    action: Literal["switch_agent", "connected"]
    agent_name: str


@dataclass(frozen=True, slots=True)
class A2AConnectFormInput:
    """Validated payload submitted from the inline ``a2a · connect`` form."""

    url: str
    name: str
    transport: str | None
    auth_token: str | None
    request: A2AConnectRequest


def _short_id(value: str | None, *, limit: int = 12) -> str:
    if not value:
        return "-"
    return value if len(value) <= limit else f"{value[: limit - 1]}…"


def _format_interfaces(summary: A2AAgentSummary) -> str:
    return " · ".join(
        f"{i.protocol_binding} {i.protocol_version}".strip() for i in summary.interfaces
    )


def _agent_detail_facts(
    summary: A2AAgentSummary,
    view: A2ADetailView,
) -> list[tuple[str, str, bool]]:
    """Build ``(label, value, wrap)`` fact entries for one A2A detail tab."""
    if view == "tasks":
        facts: list[tuple[str, str, bool]] = [
            ("tasks", f"{summary.done_count} finished, {summary.pending_count} pending", False),
            ("context", summary.context_id or "-", False),
            ("task", summary.last_task_id or "-", False),
            ("state", summary.last_task_state or "-", False),
            ("event", summary.last_event_kind or "-", False),
        ]
        if summary.pending_task_ids:
            facts.append(("pending", ", ".join(summary.pending_task_ids), True))
        return facts

    if view == "card":
        if not summary.card_resolved:
            return [("card", "remote card not resolved yet", False)]
        remote = summary.remote_title or "-"
        if summary.version:
            remote = f"{remote} v{summary.version}"
        facts = [("remote", remote, False)]
        if summary.description:
            facts.append(("description", summary.description, True))
        if summary.skills_summary:
            facts.append(("skills", ", ".join(summary.skills_summary), True))
        if summary.interfaces:
            facts.append(("interfaces", _format_interfaces(summary), False))
        return facts

    if view == "transport":
        facts = [
            ("requested", summary.requested_transport or "auto", False),
            ("client", summary.selected_transport_class or "uninitialized", False),
        ]
        if summary.interfaces:
            for iface in summary.interfaces:
                binding = f"{iface.protocol_binding} {iface.protocol_version}".strip()
                facts.append(("interface", f"{binding}: {iface.url}", False))
        else:
            facts.append(("interfaces", "none advertised", False))
        return facts

    ctx_parts = [
        p
        for p in (
            _short_id(summary.context_id) if summary.context_id else "",
            f"task {_short_id(summary.last_task_id)}" if summary.last_task_id else "",
            summary.last_task_state or "",
            f"last event {summary.last_event_kind}" if summary.last_event_kind else "",
        )
        if p
    ]
    facts = [
        ("url", summary.url, False),
        ("context", " · ".join(ctx_parts) if ctx_parts else "-", False),
    ]
    if summary.interfaces:
        facts.append(("interfaces", _format_interfaces(summary), False))
    else:
        facts.append(("transport", summary.requested_transport or "auto", False))
    return facts


def _agent_detail_lines(
    summary: A2AAgentSummary,
    view: A2ADetailView,
    *,
    cols: int = 120,
    wrap_all: bool = False,
) -> tuple[Text, ...]:
    """Render one A2A agent detail tab as styled full-pane lines."""
    muted_s = resolve_style("muted")
    text_s = resolve_style("text")
    label_w = 12
    # The sheet uses one cell of right margin and two cells of full-pane indentation.
    value_w = max(1, cols - 3 - (label_w + 1)) if wrap_all else max(20, cols - 2 - (label_w + 1))
    lines: list[Text] = []
    for label, value, wrap in _agent_detail_facts(summary, view):
        text = Text(value or "-", style=text_s)
        chunks = _wrap_cell_text(text, value_w) if wrap or wrap_all else [text]
        for idx, chunk in enumerate(chunks):
            line = Text()
            line.append(f"{label:<{label_w}} " if idx == 0 else " " * (label_w + 1), style=muted_s)
            line.append_text(chunk)
            lines.append(line)
    return tuple(lines)


class A2AAgentSheet:
    """Live ``/a2a`` inspector sheet with drill-in detail tabs and inline connect form."""

    def __init__(
        self,
        summaries: Sequence[A2AAgentSummary],
        *,
        refresh_summaries: Callable[[], Awaitable[Sequence[A2AAgentSummary]]] | None = None,
        reset_fn: Callable[[str], Awaitable[str | None]] | None = None,
        connect_fn: Callable[[A2AConnectFormInput], Awaitable[str | None]] | None = None,
        is_turn_active: Callable[[], bool] | None = None,
        open_connect: bool = False,
        initial_view: A2ADetailView | None = None,
        initial_agent: str | None = None,
    ) -> None:
        self._summaries: list[A2AAgentSummary] = list(summaries)
        self._refresh_summaries = refresh_summaries
        self._reset_fn = reset_fn
        self._connect_fn = connect_fn
        self._is_turn_active = is_turn_active
        self._cursor = 0
        self._active_tab = 0
        self._detail_scroll = 0
        self._last_cols = 120
        self._compact = False
        self._status_msg = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"
        self._armed_reset_agent: str | None = None

        if initial_agent and self._summaries:
            needle = initial_agent.strip().lstrip("@")
            needle_cf = needle.casefold()
            for idx, summary in enumerate(self._summaries):
                if summary.name == needle:
                    self._cursor = idx
                    break
            else:
                for idx, summary in enumerate(self._summaries):
                    if summary.name.casefold() == needle_cf:
                        self._cursor = idx
                        break

        self._mode: A2ASheetMode = "connect" if open_connect else "browse"
        self._opened_in_connect = open_connect
        if not open_connect and initial_view is not None and self._summaries:
            self._open_detail(initial_view)
        self._connecting = False
        self._form_focus = 0
        self._form_values: dict[str, str] = {
            "url": "",
            "name": "",
            "transport": "auto",
            "auth_token": "",
        }
        self._form_carets: dict[str, int] = {"url": 0, "name": 0, "auth_token": 0}
        self._finish_callback: Callable[..., None] | None = None
        self.last_result: A2ASheetResult | None = None

    def set_finish_callback(self, callback: Callable[..., None]) -> None:
        """Bind ``SheetHost.finish`` so async effects can close the sheet with a result."""
        self._finish_callback = callback

    def on_effect_error(self, exc: Exception) -> None:
        """Surface async reset/connect errors in the sheet status line."""
        self._connecting = False
        self._set_status(f"A2A action failed: {exc}", "error")

    def _set_status(self, msg: str, kind: Literal["info", "warning", "error"] = "info") -> None:
        self._status_msg = msg
        self._status_kind = kind

    def _current_summary(self) -> A2AAgentSummary | None:
        if not self._summaries:
            self._cursor = 0
            return None
        self._cursor = max(0, min(self._cursor, len(self._summaries) - 1))
        return self._summaries[self._cursor]

    def _open_detail(self, view: A2ADetailView) -> None:
        if self._current_summary() is None:
            return
        self._active_tab = _DETAIL_TABS.index(view)
        self._detail_scroll = 0
        self._mode = "detail"

    def _turn_active(self) -> bool:
        return bool(self._is_turn_active()) if self._is_turn_active is not None else False

    def set_viewport(self, cols: int, rows: int) -> None:
        self._compact = compact_viewport(cols, rows)

    def _detail_lines(self, summary: A2AAgentSummary) -> tuple[Text, ...]:
        return _agent_detail_lines(
            summary,
            _DETAIL_TABS[self._active_tab],
            cols=self._last_cols,
            wrap_all=self._compact,
        )

    def _browse_frame(self) -> SheetFrame:
        g = resolve_glyph_set()
        self._current_summary()

        total_agents = len(self._summaries)
        total_pending = sum(s.pending_count for s in self._summaries)
        summary_txt = f"{total_agents} {'remote agent' if total_agents == 1 else 'remote agents'}"
        if total_pending > 0:
            task_w = "pending task" if total_pending == 1 else "pending tasks"
            summary_txt = f"{summary_txt} · {total_pending} {task_w}"

        rows: list[SheetRow] = []
        for summary in self._summaries:
            if summary.ready:
                title = summary.remote_title or "ready"
                meta_txt = (
                    f"ready · {title} v{summary.version}" if summary.version else f"ready · {title}"
                )
            else:
                meta_txt = "card unresolved"

            if summary.done_count == 0 and summary.pending_count == 0:
                trail_txt = "0 tasks"
            elif summary.pending_count > 0:
                trail_txt = f"{summary.done_count} done · {summary.pending_count} pending"
            else:
                trail_txt = f"{summary.done_count} done"

            rows.append(
                SheetRow(
                    key=f"a2a:{summary.name}",
                    label=summary.name,
                    state_glyph=g.done_dot if summary.ready else g.idle,
                    state_slot="state.ok_tick" if summary.ready else "muted",
                    badge=(summary.active_transport or "auto").lower(),
                    meta=meta_txt,
                    trail=trail_txt,
                    trail_slot="state.attention" if summary.pending_count > 0 else "muted",
                )
            )

        turn_active = self._turn_active()
        actions: list[SheetHint] = []
        if self._summaries:
            actions.extend(
                [action_hint("t", "tasks"), action_hint("c", "card"), action_hint("x", "transport")]
            )
            if not turn_active:
                actions.append(action_hint("n", "connect", priority=PRIO_CHROME))
                if self._reset_fn is not None:
                    actions.append(action_hint("r", "reset"))
        elif not turn_active:
            actions.append(action_hint("n", "connect", priority=PRIO_ACTION))
        return SheetFrame(
            title="a2a",
            summary=summary_txt,
            rows=tuple(rows),
            cursor=self._cursor,
            status=self._status_msg,
            status_kind=self._status_kind,
            hints=list_hints(
                move=bool(self._summaries),
                enter=("switch (next turn)" if turn_active else "switch")
                if self._summaries
                else None,
                space="detail" if self._summaries else None,
                actions=actions,
            ),
            empty_message="(no A2A remote agents registered — press n to connect)",
            fill_height=True,
        )

    def _detail_frame(self) -> SheetFrame:
        summary = self._current_summary()
        if summary is None:
            self._mode = "browse"
            return self._browse_frame()

        detail_lines = self._detail_lines(summary)
        clamped_scroll = max(0, min(max(0, len(detail_lines) - 1), self._detail_scroll))
        can_scroll = len(detail_lines) > (1 if self._compact else 16) or clamped_scroll > 0

        transport = (summary.active_transport or "auto").lower()
        state_txt = "ready" if summary.ready else "card unresolved"
        pos_prefix = (
            f"agent {self._cursor + 1}/{len(self._summaries)} · "
            if len(self._summaries) > 1
            else ""
        )

        turn_active = self._turn_active()
        detail_hints: list[SheetHint] = []
        if can_scroll:
            detail_hints.append(scroll_hint(full_pane=True, priority=PRIO_NAV))
        detail_hints.append(enter_hint("switch (next turn)" if turn_active else "switch"))
        if len(self._summaries) > 1:
            detail_hints.append(action_hint("[ ]", "agent"))
        if not turn_active and self._reset_fn is not None:
            detail_hints.append(action_hint("r", "reset"))
        detail_hints.append(esc_step_hint(in_subview=True))

        tabs = (
            SheetTab("overview", key="overview"),
            SheetTab(
                "tasks",
                key="tasks",
                badge=str(summary.pending_count) if summary.pending_count > 0 else "",
                badge_slot="state.attention",
            ),
            SheetTab("card", key="card"),
            SheetTab("transport", key="transport"),
        )
        return SheetFrame(
            title=f"a2a · {summary.name}",
            summary=f"{pos_prefix}{state_txt} · {transport}",
            rows=(),
            cursor=-1,
            tabs=tabs,
            active_tab=self._active_tab,
            detail=SheetDetail(lines=detail_lines, scroll=clamped_scroll, keep_at_narrow=True),
            tall=True,
            fill_height=True,
            status=self._status_msg,
            status_kind=self._status_kind,
            hints=tuple(detail_hints),
            empty_message="",
        )

    def _format_text_field(self, field_name: str, *, focused: bool, mask: bool = False) -> str:
        raw = self._form_values[field_name]
        display = "•" * len(raw) if mask else raw
        caret = max(0, min(self._form_carets.get(field_name, len(raw)), len(raw)))
        return f"{display[:caret]}{CARET_SENTINEL}{display[caret:]}" if focused else display

    def _connect_frame(self) -> SheetFrame:
        auto_name = default_a2a_agent_name({s.name for s in self._summaries})
        placeholders = {
            "url": ("url *", "https://agents.example.com", False),
            "name": ("name", f"(auto: {auto_name})", False),
            "auth_token": ("auth_token", "(optional bearer token)", True),
        }
        rows: list[SheetRow] = []
        for idx, fld in enumerate(_FORM_FIELDS):
            focused = idx == self._form_focus
            if fld == "transport":
                cur = self._form_values["transport"]
                rows.append(
                    SheetRow(
                        key="form:transport",
                        label="transport",
                        meta=f"◀ {cur} ▶" if focused else cur,
                    )
                )
            else:
                label, placeholder, mask = placeholders[fld]
                has_val = bool(self._form_values[fld])
                meta = self._format_text_field(fld, focused=focused, mask=mask)
                if not has_val and not focused:
                    meta = placeholder
                rows.append(
                    SheetRow(
                        key=f"form:{fld}",
                        label=label,
                        meta=meta,
                        dim=not has_val and not focused,
                    )
                )

        if self._connecting:
            connect_hints: tuple[SheetHint, ...] = (esc_hint("cancel"),)
        else:
            in_subview = not (self._opened_in_connect and not self._summaries)
            items: list[SheetHint] = [tab_fields_hint(), enter_hint("connect")]
            if _FORM_FIELDS[self._form_focus] == "transport":
                items.append(space_hint("transport"))
            items.append(esc_step_hint(in_subview=in_subview, blocking=True))
            connect_hints = tuple(items)
        return SheetFrame(
            title="a2a · connect",
            summary="connecting…" if self._connecting else "new remote agent",
            rows=tuple(rows),
            cursor=self._form_focus,
            status=self._status_msg,
            status_kind=self._status_kind,
            hints=connect_hints,
            fill_height=True,
        )

    def frame(self, *, cols: int = 120) -> SheetFrame:
        self._last_cols = cols
        if self._mode == "connect":
            return self._connect_frame()
        if self._mode == "detail":
            return self._detail_frame()
        return self._browse_frame()

    def _cycle_transport(self, step: int) -> None:
        cur = self._form_values["transport"]
        idx = _TRANSPORT_CHOICES.index(cur) if cur in _TRANSPORT_CHOICES else 0
        self._form_values["transport"] = _TRANSPORT_CHOICES[(idx + step) % len(_TRANSPORT_CHOICES)]

    def _insert_form_text(self, field_name: str, text: str) -> None:
        cleaned = "".join(ch for ch in text if ch >= " " and ch != "")
        if not cleaned:
            return
        val = self._form_values[field_name]
        caret = max(0, min(self._form_carets.get(field_name, len(val)), len(val)))
        self._form_values[field_name] = val[:caret] + cleaned + val[caret:]
        self._form_carets[field_name] = caret + len(cleaned)

    def _handle_form_text_key(self, field_name: str, key: str) -> bool:
        val = self._form_values[field_name]
        caret = max(0, min(self._form_carets.get(field_name, len(val)), len(val)))
        edited = apply_single_line_edit_key(val, caret, key)
        if edited is None:
            return False
        self._form_values[field_name], self._form_carets[field_name], _ = edited
        return True

    def _submit_connect_form(self) -> SheetStep[A2ASheetResult | None]:
        raw_url = self._form_values["url"].strip()
        raw_name = self._form_values["name"].strip()
        raw_transport = self._form_values["transport"].strip().lower()
        raw_token = self._form_values["auth_token"].strip()

        parts: list[str] = []
        if raw_url:
            parts.append(shlex.quote(raw_url))
        if raw_name:
            parts.extend(["--name", shlex.quote(raw_name)])
        if raw_transport and raw_transport != "auto":
            parts.extend(["--transport", shlex.quote(raw_transport)])

        try:
            parsed_request, error = parse_a2a_connect_arguments(" ".join(parts))
        except ValueError as exc:
            self._set_status(f"Invalid URL: {exc}", "error")
            return SheetStep()
        if error or parsed_request is None:
            self._set_status(error or "Invalid A2A connection settings.", "error")
            return SheetStep()

        existing_names = {s.name for s in self._summaries}
        target_name = parsed_request.name or default_a2a_agent_name(existing_names)
        if target_name in existing_names:
            self._set_status(
                f"Agent '{target_name}' already exists. Choose a different name.", "error"
            )
            return SheetStep()
        if self._connect_fn is None:
            self._set_status("Connect callback unavailable in this runtime.", "error")
            return SheetStep()

        payload = A2AConnectFormInput(
            url=parsed_request.url,
            name=target_name,
            transport=parsed_request.transport,
            auth_token=raw_token or None,
            request=parsed_request,
        )
        self._connecting = True
        self._set_status(f"Connecting to {payload.url}…")

        async def _do_connect() -> None:
            assert self._connect_fn is not None
            connected_name = await self._connect_fn(payload)
            self._connecting = False
            final_name = connected_name or payload.name
            if self._refresh_summaries is not None:
                self._summaries = list(await self._refresh_summaries())
            result = A2ASheetResult(action="connected", agent_name=final_name)
            self.last_result = result
            if self._finish_callback is not None:
                self._finish_callback(result, receipt=f"a2a {final_name} connected")

        return SheetStep(effect=_do_connect)

    def _handle_reset_press(self) -> SheetStep[A2ASheetResult | None]:
        summary = self._current_summary()
        if summary is None:
            return SheetStep()
        agent_name = summary.name
        if self._turn_active():
            self._armed_reset_agent = None
            self._set_status("wait for active turn to finish")
            return SheetStep()
        if self._reset_fn is None:
            self._armed_reset_agent = None
            self._set_status(f"Reset unavailable for {agent_name}", "warning")
            return SheetStep()
        if self._armed_reset_agent != agent_name:
            self._armed_reset_agent = agent_name
            self._set_status(
                f"press r again to reset {agent_name} (clears context & tasks)", "warning"
            )
            return SheetStep()
        self._armed_reset_agent = None
        target_agent: str = agent_name
        self._set_status(f"Resetting a2a state for {target_agent}…")

        async def _do_reset() -> None:
            assert self._reset_fn is not None
            msg = await self._reset_fn(target_agent)
            if self._refresh_summaries is not None:
                self._summaries = list(await self._refresh_summaries())
            cleaned = msg.lstrip("●○ ").strip() if msg else ""
            self._set_status(cleaned or f"reset a2a state for {target_agent}")

        return SheetStep(effect=_do_reset)

    def _handle_connect_event(self, event: InputEvent) -> SheetStep[A2ASheetResult | None]:
        if self._connecting:
            if isinstance(event, KeyEvent) and event.name in ("escape", "ctrl_c", "ctrl_d"):
                return SheetStep(done=True, result=None)
            return SheetStep()

        self._status_msg = ""
        current_field = _FORM_FIELDS[self._form_focus]

        if isinstance(event, PasteEvent):
            if current_field != "transport":
                single_line = event.text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
                self._insert_form_text(current_field, single_line)
            return SheetStep()

        if isinstance(event, TextEvent):
            if current_field == "transport":
                if event.text == " ":
                    self._cycle_transport(1)
                return SheetStep()
            self._insert_form_text(current_field, event.text)
            return SheetStep()

        if isinstance(event, KeyEvent):
            name = event.name
            if name == "focus_row":
                if event.row_index is not None and 0 <= event.row_index < len(_FORM_FIELDS):
                    self._form_focus = event.row_index
                return SheetStep()
            if name == "ctrl_c":
                return SheetStep(done=True, result=None)
            if name == "ctrl_d":
                if current_field != "transport" and self._handle_form_text_key(current_field, name):
                    return SheetStep()
                return SheetStep(done=True, result=None)
            if name == "escape":
                if self._opened_in_connect and not self._summaries:
                    return SheetStep(done=True, result=None)
                self._mode = "browse"
                return SheetStep()
            if name in ("tab", "down"):
                self._form_focus = (self._form_focus + 1) % len(_FORM_FIELDS)
                return SheetStep()
            if name in ("shift_tab", "up"):
                self._form_focus = (self._form_focus - 1) % len(_FORM_FIELDS)
                return SheetStep()
            if name == "enter":
                return self._submit_connect_form()
            if current_field == "transport":
                if name in ("space", "right"):
                    self._cycle_transport(1)
                elif name == "left":
                    self._cycle_transport(-1)
                return SheetStep()
            self._handle_form_text_key(current_field, name)
            return SheetStep()

        return SheetStep()

    def handle(self, event: InputEvent) -> SheetStep[A2ASheetResult | None]:
        """Process one input event and always return a ``SheetStep``."""
        if self._mode == "connect":
            return self._handle_connect_event(event)

        self._status_msg = ""
        if not (isinstance(event, TextEvent) and event.text.lower() == "r"):
            self._armed_reset_agent = None

        in_detail = self._mode == "detail"
        if in_detail:
            new_tab = step_tab_index(self._active_tab, len(_DETAIL_TABS), event)
            if new_tab is not None:
                self._active_tab = new_tab
                self._detail_scroll = 0
                return SheetStep()

        if isinstance(event, TextEvent):
            ch = event.text.lower()
            if ch in _DETAIL_SHORTCUTS:
                self._open_detail(_DETAIL_SHORTCUTS[ch])
                return SheetStep()
            if ch == "r":
                return self._handle_reset_press()
            if in_detail:
                if event.text in ("[", "]") and len(self._summaries) > 1:
                    step = -1 if event.text == "[" else 1
                    self._cursor = (self._cursor + step) % len(self._summaries)
                    self._detail_scroll = 0
                elif ch in ("j", "k") and (summary := self._current_summary()) is not None:
                    lines = self._detail_lines(summary)
                    self._detail_scroll = max(
                        0,
                        min(max(0, len(lines) - 1), self._detail_scroll + (1 if ch == "j" else -1)),
                    )
                return SheetStep()
            if ch in ("j", "k") and self._summaries:
                self._cursor = max(
                    0, min(len(self._summaries) - 1, self._cursor + (1 if ch == "j" else -1))
                )
            elif ch == " ":
                self._open_detail("overview")
            elif ch == "n":
                if self._turn_active():
                    self._set_status("wait for active turn to finish")
                else:
                    self._mode = "connect"
                    self._connecting = False
                    self._form_focus = 0
                    self._set_status("")
            return SheetStep()

        if isinstance(event, KeyEvent):
            name = event.name
            if name in ("ctrl_c", "ctrl_d"):
                return SheetStep(done=True, result=None)
            if name == "escape":
                if in_detail:
                    self._mode = "browse"
                    self._detail_scroll = 0
                    return SheetStep()
                return SheetStep(done=True, result=None)
            if name == "enter":
                summary = self._current_summary()
                if summary is not None:
                    return SheetStep(
                        done=True,
                        result=A2ASheetResult(action="switch_agent", agent_name=summary.name),
                    )
                return SheetStep()
            if in_detail:
                if (summary := self._current_summary()) is not None:
                    lines = self._detail_lines(summary)
                    new_scroll = step_list_cursor(
                        self._detail_scroll,
                        len(lines),
                        name.removeprefix("shift_"),
                        page_step=_PAGE_STEP,
                    )
                    if new_scroll is not None:
                        self._detail_scroll = new_scroll
                return SheetStep()
            if name == "space":
                self._open_detail("overview")
                return SheetStep()
            new_cursor = step_list_cursor(
                self._cursor,
                len(self._summaries),
                name,
                page_step=_PAGE_STEP,
                row_index=event.row_index,
            )
            if new_cursor is not None:
                self._cursor = new_cursor
            return SheetStep()

        return SheetStep()


__all__ = [
    "A2AAgentSheet",
    "A2AConnectFormInput",
    "A2ADetailView",
    "A2ASheetMode",
    "A2ASheetResult",
]
