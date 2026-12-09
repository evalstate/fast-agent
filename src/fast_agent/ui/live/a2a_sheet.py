"""Interactive live bottom sheet for ``/a2a`` with inline connect form."""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fast_agent.a2a.connect import A2AConnectRequest, parse_a2a_connect_arguments
from fast_agent.commands.handlers.a2a import A2AAgentSummary, default_a2a_agent_name
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetFrame,
    SheetRow,
    SheetStep,
    TextEvent,
)
from fast_agent.ui.live.styles import resolve_glyph_set

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

_PAGE_STEP = 8

type A2ADetailView = Literal["overview", "tasks", "card", "transport"]
type A2ASheetMode = Literal["browse", "connect"]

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
    if len(value) <= limit:
        return value
    return f"{value[: limit - 1]}…"


def _agent_detail_rows(
    summary: A2AAgentSummary,
    view: A2ADetailView,
) -> list[tuple[str, str, bool]]:
    """Build indented ``(label, meta, wrap_meta)`` fact rows for one A2A agent."""
    if view == "tasks":
        rows: list[tuple[str, str, bool]] = [
            ("tasks", f"{summary.done_count} finished, {summary.pending_count} pending", False),
            ("context", summary.context_id or "-", False),
            ("task", summary.last_task_id or "-", False),
            ("state", summary.last_task_state or "-", False),
            ("event", summary.last_event_kind or "-", False),
        ]
        if summary.pending_task_ids:
            rows.append(("pending", ", ".join(summary.pending_task_ids), True))
        return rows

    if view == "card":
        if not summary.card_resolved:
            return [("card", "remote card not resolved yet", False)]
        remote_label = summary.remote_title or "-"
        if summary.version:
            remote_label = f"{remote_label} v{summary.version}"
        rows = [("remote", remote_label, False)]
        if summary.description:
            rows.append(("description", summary.description, True))
        if summary.skills_summary:
            rows.append(("skills", ", ".join(summary.skills_summary), True))
        if summary.interfaces:
            iface_summary = " · ".join(
                f"{iface.protocol_binding} {iface.protocol_version}".strip()
                for iface in summary.interfaces
            )
            rows.append(("interfaces", iface_summary, False))
        return rows

    if view == "transport":
        rows = [
            ("requested", summary.requested_transport or "auto", False),
            ("client", summary.selected_transport_class or "uninitialized", False),
        ]
        if summary.interfaces:
            for iface in summary.interfaces:
                binding = f"{iface.protocol_binding} {iface.protocol_version}".strip()
                rows.append(("interface", f"{binding}: {iface.url}", False))
        else:
            rows.append(("interfaces", "none advertised", False))
        return rows

    # Default "overview" facts
    rows = [("url", summary.url, False)]
    ctx_parts: list[str] = []
    if summary.context_id:
        ctx_parts.append(_short_id(summary.context_id))
    if summary.last_task_id:
        ctx_parts.append(f"task {_short_id(summary.last_task_id)}")
    if summary.last_task_state:
        ctx_parts.append(summary.last_task_state)
    if summary.last_event_kind:
        ctx_parts.append(f"last event {summary.last_event_kind}")
    rows.append(("context", " · ".join(ctx_parts) if ctx_parts else "-", False))
    if summary.interfaces:
        iface_str = " · ".join(
            f"{iface.protocol_binding} {iface.protocol_version}".strip()
            for iface in summary.interfaces
        )
        rows.append(("interfaces", iface_str, False))
    else:
        rows.append(("transport", summary.requested_transport or "auto", False))
    return rows


class A2AAgentSheet:
    """Foldable live ``/a2a`` inspector sheet with an inline connect form."""

    def __init__(
        self,
        summaries: Sequence[A2AAgentSummary],
        *,
        refresh_summaries: Callable[[], Awaitable[Sequence[A2AAgentSummary]]] | None = None,
        reset_fn: Callable[[str], Awaitable[str | None]] | None = None,
        connect_fn: Callable[[A2AConnectFormInput], Awaitable[str | None]] | None = None,
        is_turn_active: Callable[[], bool] | None = None,
        open_connect: bool = False,
    ) -> None:
        self._summaries: list[A2AAgentSummary] = list(summaries)
        self._refresh_summaries = refresh_summaries
        self._reset_fn = reset_fn
        self._connect_fn = connect_fn
        self._is_turn_active = is_turn_active
        self._expanded: set[str] = set()
        self._detail_views: dict[str, A2ADetailView] = {}
        self._cursor = 0
        self._status_msg = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"
        self._armed_reset_agent: str | None = None

        self._mode: A2ASheetMode = "connect" if open_connect else "browse"
        self._opened_in_connect = open_connect
        self._connecting = False
        self._form_focus = 0
        self._form_values: dict[str, str] = {
            "url": "",
            "name": "",
            "transport": "auto",
            "auth_token": "",
        }
        self._form_carets: dict[str, int] = {
            "url": 0,
            "name": 0,
            "auth_token": 0,
        }
        self._finish_callback: Callable[..., None] | None = None
        self.last_result: A2ASheetResult | None = None

    def set_finish_callback(self, callback: Callable[..., None]) -> None:
        """Bind ``SheetHost.finish`` so async effects can close the sheet with a result."""
        self._finish_callback = callback

    def on_effect_error(self, exc: Exception) -> None:
        """Surface async reset/connect errors in the sheet status line."""
        self._connecting = False
        self._status_msg = f"A2A action failed: {exc}"
        self._status_kind = "error"

    def _visible_entries(
        self,
    ) -> list[tuple[A2AAgentSummary, tuple[str, str, bool] | None]]:
        out: list[tuple[A2AAgentSummary, tuple[str, str, bool] | None]] = []
        for summary in self._summaries:
            out.append((summary, None))
            if summary.name in self._expanded:
                view = self._detail_views.get(summary.name, "overview")
                for det in _agent_detail_rows(summary, view):
                    out.append((summary, det))
        return out

    def _current_agent_name(self) -> str | None:
        entries = self._visible_entries()
        if not entries:
            return None
        idx = max(0, min(self._cursor, len(entries) - 1))
        return entries[idx][0].name

    def _select_agent_row(self, agent_name: str) -> None:
        for i, (summary, det) in enumerate(self._visible_entries()):
            if summary.name == agent_name and det is None:
                self._cursor = i
                return

    def _collapse_agent(self, agent_name: str) -> None:
        if agent_name in self._expanded:
            self._expanded.remove(agent_name)
            self._select_agent_row(agent_name)

    def _toggle_agent(self, agent_name: str) -> None:
        if agent_name in self._expanded:
            self._collapse_agent(agent_name)
        else:
            self._expanded.add(agent_name)

    def _turn_active(self) -> bool:
        return bool(self._is_turn_active()) if self._is_turn_active is not None else False

    def _enter_connect_form(self) -> None:
        self._mode = "connect"
        self._connecting = False
        self._form_focus = 0
        self._status_msg = ""
        self._status_kind = "info"

    def _browse_frame(self) -> SheetFrame:
        g = resolve_glyph_set()
        entries = self._visible_entries()
        if entries:
            self._cursor = max(0, min(self._cursor, len(entries) - 1))
        else:
            self._cursor = 0

        total_agents = len(self._summaries)
        total_pending = sum(s.pending_count for s in self._summaries)
        agent_word = "remote agent" if total_agents == 1 else "remote agents"
        if total_pending > 0:
            task_word = "pending task" if total_pending == 1 else "pending tasks"
            summary_txt = f"{total_agents} {agent_word} · {total_pending} {task_word}"
        else:
            summary_txt = f"{total_agents} {agent_word}"

        rows: list[SheetRow] = []
        for idx, (summary, det) in enumerate(entries):
            if det is None:
                is_exp = summary.name in self._expanded
                glyph = g.done_dot if summary.ready else g.idle
                state_slot = "state.ok_tick" if summary.ready else "muted"

                if summary.ready:
                    title_part = summary.remote_title or "ready"
                    if summary.version:
                        title_part = f"{title_part} v{summary.version}"
                    meta_txt = f"ready · {title_part}"
                else:
                    meta_txt = "card unresolved"

                if summary.done_count == 0 and summary.pending_count == 0:
                    trail_txt = "0 tasks"
                elif summary.pending_count > 0:
                    trail_txt = f"{summary.done_count} done · {summary.pending_count} pending"
                else:
                    trail_txt = f"{summary.done_count} done"

                transport_badge = (summary.active_transport or "auto").lower()
                if is_exp:
                    active_view = self._detail_views.get(summary.name, "overview")
                    badge_txt = f"{transport_badge} · {active_view}"
                else:
                    badge_txt = transport_badge
                rows.append(
                    SheetRow(
                        key=f"a2a:{summary.name}",
                        label=summary.name,
                        folded=not is_exp,
                        state_glyph=glyph,
                        state_slot=state_slot,
                        badge=badge_txt,
                        badge_slot="muted",
                        meta=meta_txt,
                        trail=trail_txt,
                        trail_slot="state.attention" if summary.pending_count > 0 else "muted",
                    )
                )
            else:
                d_lbl, d_meta, wrap_meta = det
                rows.append(
                    SheetRow(
                        key=f"a2a:{summary.name}:det:{idx}",
                        label=d_lbl,
                        depth=1,
                        folded=None,
                        meta=d_meta,
                        dim=True,
                        wrap_meta=wrap_meta,
                    )
                )

        if self._turn_active():
            hints = (
                "Enter switch (next turn) · t tasks · c card · x transport · "
                "Space fold · Esc"
            )
        else:
            hints = (
                "Enter switch · t tasks · c card · n connect · Space fold · "
                "x transport · r reset · Esc"
            )
        return SheetFrame(
            title="a2a",
            summary=summary_txt,
            rows=tuple(rows),
            cursor=self._cursor,
            status=self._status_msg,
            status_kind=self._status_kind,
            hints=hints,
            empty_message="(no A2A remote agents registered — press n to connect)",
        )

    def _format_text_field(self, field_name: str, *, focused: bool, mask: bool = False) -> str:
        raw = self._form_values[field_name]
        display = "•" * len(raw) if mask else raw
        caret = max(0, min(self._form_carets.get(field_name, len(raw)), len(raw)))
        if focused:
            return f"{display[:caret]}{CARET_SENTINEL}{display[caret:]}"
        return display

    def _connect_frame(self) -> SheetFrame:
        existing_names = {s.name for s in self._summaries}
        auto_name = default_a2a_agent_name(existing_names)

        rows: list[SheetRow] = []
        for idx, fld in enumerate(_FORM_FIELDS):
            focused = idx == self._form_focus
            if fld == "url":
                meta = self._format_text_field("url", focused=focused)
                if not self._form_values["url"] and not focused:
                    meta = "https://agents.example.com"
                rows.append(
                    SheetRow(
                        key="form:url",
                        label="url *",
                        folded=None,
                        meta=meta,
                        dim=not self._form_values["url"] and not focused,
                    )
                )
            elif fld == "name":
                meta = self._format_text_field("name", focused=focused)
                if not self._form_values["name"] and not focused:
                    meta = f"(auto: {auto_name})"
                rows.append(
                    SheetRow(
                        key="form:name",
                        label="name",
                        folded=None,
                        meta=meta,
                        dim=not self._form_values["name"] and not focused,
                    )
                )
            elif fld == "transport":
                cur = self._form_values["transport"]
                meta = f"◀ {cur} ▶" if focused else cur
                rows.append(
                    SheetRow(
                        key="form:transport",
                        label="transport",
                        folded=None,
                        meta=meta,
                    )
                )
            else:
                has_token = bool(self._form_values["auth_token"])
                meta = self._format_text_field("auth_token", focused=focused, mask=True)
                if not has_token and not focused:
                    meta = "(optional bearer token)"
                rows.append(
                    SheetRow(
                        key="form:auth_token",
                        label="auth_token",
                        folded=None,
                        meta=meta,
                        dim=not has_token and not focused,
                    )
                )

        hints = (
            "Esc cancel connect"
            if self._connecting
            else "Tab/↑↓ move · Space/←→ transport · Enter connect · Esc back"
        )
        return SheetFrame(
            title="a2a · connect",
            summary="connecting…" if self._connecting else "new remote agent",
            rows=tuple(rows),
            cursor=self._form_focus,
            status=self._status_msg,
            status_kind=self._status_kind,
            hints=hints,
        )

    def frame(self) -> SheetFrame:
        if self._mode == "connect":
            return self._connect_frame()
        return self._browse_frame()

    def _cycle_transport(self, step: int) -> None:
        cur = self._form_values["transport"]
        idx = _TRANSPORT_CHOICES.index(cur) if cur in _TRANSPORT_CHOICES else 0
        self._form_values["transport"] = _TRANSPORT_CHOICES[(idx + step) % len(_TRANSPORT_CHOICES)]

    def _insert_form_text(self, field_name: str, text: str) -> None:
        cleaned = "".join(ch for ch in text if ch >= " " and ch != "\x7f")
        if not cleaned:
            return
        val = self._form_values[field_name]
        caret = max(0, min(self._form_carets.get(field_name, len(val)), len(val)))
        self._form_values[field_name] = val[:caret] + cleaned + val[caret:]
        self._form_carets[field_name] = caret + len(cleaned)

    def _handle_form_text_key(self, field_name: str, key: str) -> bool:
        val = self._form_values[field_name]
        caret = max(0, min(self._form_carets.get(field_name, len(val)), len(val)))
        if key == "left":
            self._form_carets[field_name] = max(0, caret - 1)
            return True
        if key == "right":
            self._form_carets[field_name] = min(len(val), caret + 1)
            return True
        if key in ("home", "ctrl_a"):
            self._form_carets[field_name] = 0
            return True
        if key in ("end", "ctrl_e"):
            self._form_carets[field_name] = len(val)
            return True
        if key == "backspace":
            if caret > 0:
                self._form_values[field_name] = val[: caret - 1] + val[caret:]
                self._form_carets[field_name] = caret - 1
            return True
        if key == "delete":
            if caret < len(val):
                self._form_values[field_name] = val[:caret] + val[caret + 1 :]
            return True
        if key == "ctrl_u":
            self._form_values[field_name] = val[caret:]
            self._form_carets[field_name] = 0
            return True
        if key == "ctrl_k":
            self._form_values[field_name] = val[:caret]
            return True
        if key == "ctrl_w":
            before = val[:caret].rstrip()
            idx = before.rfind(" ")
            new_before = before[: idx + 1] if idx != -1 else ""
            self._form_values[field_name] = new_before + val[caret:]
            self._form_carets[field_name] = len(new_before)
            return True
        return False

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
            self._status_msg = f"Invalid URL: {exc}"
            self._status_kind = "error"
            return SheetStep()
        if error or parsed_request is None:
            self._status_msg = error or "Invalid A2A connection settings."
            self._status_kind = "error"
            return SheetStep()

        existing_names = {s.name for s in self._summaries}
        target_name = parsed_request.name or default_a2a_agent_name(existing_names)
        if target_name in existing_names:
            self._status_msg = f"Agent '{target_name}' already exists. Choose a different name."
            self._status_kind = "error"
            return SheetStep()

        if self._connect_fn is None:
            self._status_msg = "Connect handler is not configured."
            self._status_kind = "error"
            return SheetStep()

        form_input = A2AConnectFormInput(
            url=parsed_request.url,
            name=target_name,
            transport=parsed_request.transport,
            auth_token=raw_token or None,
            request=parsed_request,
        )
        self._connecting = True
        self._status_msg = f"Connecting a2a {target_name}…"
        self._status_kind = "info"

        async def _do_connect() -> None:
            assert self._connect_fn is not None
            connected_name = await self._connect_fn(form_input) or target_name
            if self._refresh_summaries is not None:
                self._summaries = list(await self._refresh_summaries())
            self._connecting = False
            result = A2ASheetResult(action="connected", agent_name=connected_name)
            self.last_result = result
            receipt = f"a2a {connected_name} connected"
            if self._finish_callback is not None:
                self._finish_callback(result, receipt=receipt)
            else:
                self._mode = "browse"
                self._select_agent_row(connected_name)
                self._status_msg = receipt
                self._status_kind = "info"

        return SheetStep(effect=_do_connect)

    def _handle_connect_event(self, event: InputEvent) -> SheetStep[A2ASheetResult | None]:
        if self._connecting:
            if isinstance(event, KeyEvent) and event.name in ("escape", "ctrl_c", "ctrl_d"):
                self._connecting = False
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
            if name in ("ctrl_c", "ctrl_d"):
                return SheetStep(done=True, result=None)
            if name == "escape":
                if self._opened_in_connect and not self._summaries:
                    return SheetStep(done=True, result=None)
                self._mode = "browse"
                self._status_msg = ""
                return SheetStep()
            if name in ("tab", "down"):
                self._form_focus = (self._form_focus + 1) % len(_FORM_FIELDS)
                return SheetStep()
            if name in ("shift_tab", "backtab", "up"):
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

    def _handle_browse_event(self, event: InputEvent) -> SheetStep[A2ASheetResult | None]:
        self._status_msg = ""
        is_reset_press = isinstance(event, TextEvent) and event.text.lower() == "r"
        if not is_reset_press:
            self._armed_reset_agent = None
        entries = self._visible_entries()

        if isinstance(event, TextEvent):
            ch = event.text.lower()
            if ch == "j" and entries:
                self._cursor = min(len(entries) - 1, self._cursor + 1)
                return SheetStep()
            if ch == "k" and entries:
                self._cursor = max(0, self._cursor - 1)
                return SheetStep()
            if ch == " ":
                agent_name = self._current_agent_name()
                if agent_name is not None:
                    self._toggle_agent(agent_name)
                return SheetStep()
            if ch in ("t", "c", "x"):
                agent_name = self._current_agent_name()
                if agent_name is not None:
                    view_map: dict[str, A2ADetailView] = {
                        "t": "tasks",
                        "c": "card",
                        "x": "transport",
                    }
                    target_view = view_map[ch]
                    if (
                        agent_name in self._expanded
                        and self._detail_views.get(agent_name) == target_view
                    ):
                        self._collapse_agent(agent_name)
                    else:
                        self._detail_views[agent_name] = target_view
                        self._expanded.add(agent_name)
                        self._select_agent_row(agent_name)
                return SheetStep()
            if ch == "n":
                if self._turn_active():
                    self._status_msg = "wait for active turn to finish"
                    self._status_kind = "info"
                    return SheetStep()
                self._enter_connect_form()
                return SheetStep()
            if ch == "r":
                agent_name = self._current_agent_name()
                if agent_name is None:
                    return SheetStep()
                if self._turn_active():
                    self._armed_reset_agent = None
                    self._status_msg = "wait for active turn to finish"
                    self._status_kind = "info"
                    return SheetStep()
                if self._reset_fn is None:
                    self._armed_reset_agent = None
                    self._status_msg = f"Reset unavailable for {agent_name}"
                    self._status_kind = "warning"
                    return SheetStep()
                if self._armed_reset_agent != agent_name:
                    self._armed_reset_agent = agent_name
                    self._status_msg = (
                        f"press r again to reset {agent_name} (clears context & tasks)"
                    )
                    self._status_kind = "warning"
                    return SheetStep()
                self._armed_reset_agent = None
                target_agent: str = agent_name
                self._status_msg = f"Resetting a2a state for {target_agent}…"
                self._status_kind = "info"

                async def _do_reset() -> None:
                    assert self._reset_fn is not None
                    msg = await self._reset_fn(target_agent)
                    if self._refresh_summaries is not None:
                        self._summaries = list(await self._refresh_summaries())
                    cleaned = msg.lstrip("●○ ").strip() if msg else ""
                    self._status_msg = cleaned or f"reset a2a state for {target_agent}"
                    self._status_kind = "info"

                return SheetStep(effect=_do_reset)
            return SheetStep()

        if isinstance(event, KeyEvent):
            name = event.name
            if name in ("escape", "ctrl_c", "ctrl_d"):
                return SheetStep(done=True, result=None)
            if name == "enter":
                agent_name = self._current_agent_name()
                if agent_name is not None:
                    return SheetStep(
                        done=True,
                        result=A2ASheetResult(action="switch_agent", agent_name=agent_name),
                    )
                return SheetStep()
            if name == "space":
                agent_name = self._current_agent_name()
                if agent_name is not None:
                    self._toggle_agent(agent_name)
                return SheetStep()
            if name == "right":
                agent_name = self._current_agent_name()
                if agent_name is not None:
                    self._expanded.add(agent_name)
                return SheetStep()
            if name == "left":
                agent_name = self._current_agent_name()
                if agent_name is not None:
                    self._collapse_agent(agent_name)
                return SheetStep()
            if name in ("up", "ctrl_p") and entries:
                self._cursor = max(0, self._cursor - 1)
                return SheetStep()
            if name in ("down", "ctrl_n") and entries:
                self._cursor = min(len(entries) - 1, self._cursor + 1)
                return SheetStep()
            if name in ("page_up", "pageup") and entries:
                self._cursor = max(0, self._cursor - _PAGE_STEP)
                return SheetStep()
            if name in ("page_down", "pagedown") and entries:
                self._cursor = min(len(entries) - 1, self._cursor + _PAGE_STEP)
                return SheetStep()
            if name == "home":
                self._cursor = 0
                return SheetStep()
            if name == "end" and entries:
                self._cursor = len(entries) - 1
                return SheetStep()
            return SheetStep()

        return SheetStep()

    def handle(self, event: InputEvent) -> SheetStep[A2ASheetResult | None]:
        """Process one input event and always return a ``SheetStep``."""
        if self._mode == "connect":
            return self._handle_connect_event(event)
        return self._handle_browse_event(event)


__all__ = [
    "A2AAgentSheet",
    "A2AConnectFormInput",
    "A2ADetailView",
    "A2ASheetMode",
    "A2ASheetResult",
]
