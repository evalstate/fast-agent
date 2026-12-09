"""ANSI-16 inline bottom-sheet widgets for MCP Elicitation, command pickers, and pure copy."""

from __future__ import annotations

import urllib.parse
import webbrowser
from typing import TYPE_CHECKING, Any, ClassVar

from rich.text import Text
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import Checkbox, Input, Select, Static

from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.ui.live.model import (
    ElicitationFieldSpec,
    ElicitationResponsePayload,
    ElicitationSheetRequest,
)
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetHost,
    TextEvent,
    layout_frame,
)
from fast_agent.ui.live.styles import resolve_glyph_set, resolve_style

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual import events
    from textual.app import ComposeResult


def _app_handle_hc_paste(widget: Widget, raw_text: str) -> bool:
    handler = getattr(widget.app, "handle_hc_paste", None)
    if callable(handler):
        handler(raw_text)
        return True
    return False


def _app_consume_suppressed_hc_enter(widget: Widget) -> bool:
    checker = getattr(widget.app, "consume_suppressed_hc_enter", None)
    if callable(checker):
        return bool(checker())
    return False


class _SheetChrome(Static):
    """Non-selectable chrome line inside a bottom sheet."""

    ALLOW_SELECT = False


class _SheetInput(Input):
    """Borderless 1-row sheet input that never swallows `<hc>` peer pastes or their trailing CR."""

    def _on_paste(self, event: events.Paste) -> None:
        if is_hc_message(event.text):
            event.prevent_default()
            event.stop()
            _app_handle_hc_paste(self, event.text)
            return
        event.stop()

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter" and _app_consume_suppressed_hc_enter(self):
            event.prevent_default()
            event.stop()
            return
        await super()._on_key(event)


class ElicitationSheet(Widget):
    """Inline ANSI-16 bottom sheet for MCP Elicitation forms and URL-consent prompts."""

    can_focus = True

    DEFAULT_CSS = """
    ElicitationSheet {
        dock: bottom;
        height: auto;
        max-height: 20;
        width: 100%;
        background: ansi_default;
        border-top: solid ansi_yellow;
        padding: 0 1;
    }
    ElicitationSheet .sheet-header {
        width: 100%;
        height: 1;
        background: ansi_default;
    }
    ElicitationSheet .sheet-message {
        width: 100%;
        height: auto;
        background: ansi_default;
        color: ansi_default;
    }
    ElicitationSheet .sheet-url {
        width: 100%;
        height: auto;
        background: ansi_default;
        color: ansi_blue;
    }
    ElicitationSheet .sheet-fields {
        width: 100%;
        height: auto;
        max-height: 12;
        background: ansi_default;
    }
    ElicitationSheet .field-label {
        width: 100%;
        height: 1;
        background: ansi_default;
    }
    ElicitationSheet .field-hint {
        width: 100%;
        height: auto;
        background: ansi_default;
        color: ansi_bright_black;
    }
    ElicitationSheet .sheet-error {
        width: 100%;
        height: auto;
        background: ansi_default;
        color: ansi_red;
    }
    ElicitationSheet .sheet-footer {
        width: 100%;
        height: 1;
        background: ansi_default;
        color: ansi_bright_black;
    }
    ElicitationSheet Input {
        width: 100%;
        height: 1;
        background: ansi_default;
        border: none;
        padding: 0;
    }
    ElicitationSheet Input:focus {
        border: none;
        background: ansi_default;
        text-style: reverse;
    }
    ElicitationSheet Select {
        width: 100%;
        background: ansi_default;
    }
    ElicitationSheet Checkbox {
        width: auto;
        background: ansi_default;
    }
    """

    BINDINGS: ClassVar[list[Binding | tuple[str, str] | tuple[str, str, str]]] = [
        Binding("alt+enter", "submit", "Submit", show=False, priority=True),
        Binding("ctrl+enter", "submit", "Submit", show=False, priority=True),
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
        Binding("ctrl+d", "decline", "Decline", show=False, priority=True),
        Binding("ctrl+o", "open_url", "Open URL", show=False, priority=True),
    ]

    def __init__(
        self,
        request: ElicitationSheetRequest,
        *,
        on_resolve: Callable[[ElicitationResponsePayload], None] | None = None,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id or "elicitation-sheet")
        self.request = request
        self._on_resolve = on_resolve
        self._resolved = False
        self._field_widgets: dict[str, Any] = {}
        self._multi_checkboxes: dict[str, list[tuple[str, Checkbox]]] = {}

    def compose(self) -> ComposeResult:
        g = resolve_glyph_set()
        header = Text()
        header.append(f" {g.needs_you} ", style=resolve_style("needs_you"))
        header.append(
            f" {self.request.server_name} needs input ",
            style=resolve_style("state.attention"),
        )
        header.append(f"({self.request.agent_name})", style=resolve_style("muted"))
        yield _SheetChrome(header, classes="sheet-header")

        if self.request.message:
            yield _SheetChrome(Text(self.request.message), classes="sheet-message")

        if self.request.mode == "url" and self.request.url:
            url_text = Text()
            url_text.append(f"  {g.ext_link} ", style=resolve_style("role.user"))
            url_text.append(self.request.url, style=resolve_style("link"))
            yield _SheetChrome(url_text, classes="sheet-url")

        with VerticalScroll(classes="sheet-fields"):
            for idx, field_spec in enumerate(self.request.fields):
                label_text = Text()
                label_text.append(field_spec.title, style=resolve_style("strong"))
                if field_spec.required:
                    label_text.append(" *", style=resolve_style("state.attention"))
                if field_spec.minimum is not None or field_spec.maximum is not None:
                    bounds: list[str] = []
                    if field_spec.minimum is not None:
                        bounds.append(f"min={field_spec.minimum:g}")
                    if field_spec.maximum is not None:
                        bounds.append(f"max={field_spec.maximum:g}")
                    label_text.append(f" ({', '.join(bounds)})", style=resolve_style("muted"))
                yield _SheetChrome(label_text, classes="field-label")

                widget_id = f"elicit-field-{idx}"
                if field_spec.kind == "boolean":
                    cb = Checkbox(
                        field_spec.description or field_spec.title,
                        value=bool(field_spec.default) if field_spec.default is not None else False,
                        id=widget_id,
                    )
                    self._field_widgets[field_spec.name] = cb
                    yield cb
                elif field_spec.kind == "enum" and field_spec.options:
                    select_options = [(label, val) for val, label in field_spec.options]
                    default_val: Any = Select.BLANK
                    if field_spec.default is not None:
                        default_str = str(field_spec.default)
                        if any(val == default_str for val, _ in field_spec.options):
                            default_val = default_str
                    elif field_spec.required and field_spec.options:
                        default_val = field_spec.options[0][0]
                    sel: Select[str] = Select(
                        select_options,
                        value=default_val,
                        allow_blank=not field_spec.required,
                        id=widget_id,
                    )
                    self._field_widgets[field_spec.name] = sel
                    yield sel
                elif field_spec.kind == "multi_enum" and field_spec.options:
                    defaults = (
                        {str(v) for v in field_spec.default}
                        if isinstance(field_spec.default, list)
                        else set()
                    )
                    boxes: list[tuple[str, Checkbox]] = []
                    with Vertical():
                        for opt_idx, (val, label) in enumerate(field_spec.options):
                            box = Checkbox(
                                label,
                                value=val in defaults,
                                id=f"{widget_id}-opt-{opt_idx}",
                            )
                            boxes.append((val, box))
                            yield box
                    self._multi_checkboxes[field_spec.name] = boxes
                else:
                    initial = "" if field_spec.default is None else str(field_spec.default)
                    inp = _SheetInput(
                        value=initial,
                        placeholder="" if field_spec.description else field_spec.title,
                        id=widget_id,
                    )
                    self._field_widgets[field_spec.name] = inp
                    yield inp

                if field_spec.description and field_spec.kind != "boolean":
                    yield _SheetChrome(
                        Text(field_spec.description, style=resolve_style("muted")),
                        classes="field-hint",
                    )

        yield _SheetChrome("", id="elicit-error", classes="sheet-error")

        footer_parts = ["Enter/Alt+Enter submit", "Ctrl+D decline", "Esc cancel"]
        if self.request.mode == "url" and self.request.url:
            footer_parts.insert(0, "Ctrl+O open URL")
        yield _SheetChrome(
            Text(" · ".join(footer_parts), style=resolve_style("muted")),
            classes="sheet-footer",
        )

    def on_mount(self) -> None:
        for field_spec in self.request.fields:
            widget = self._field_widgets.get(field_spec.name)
            if widget is not None:
                widget.focus()
                return
            boxes = self._multi_checkboxes.get(field_spec.name)
            if boxes:
                boxes[0][1].focus()
                return
        self.focus()

    def on_paste(self, event: events.Paste) -> None:
        if is_hc_message(event.text):
            event.prevent_default()
            event.stop()
            _app_handle_hc_paste(self, event.text)

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter" and _app_consume_suppressed_hc_enter(self):
            event.prevent_default()
            event.stop()
            return
        await super()._on_key(event)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if _app_consume_suppressed_hc_enter(self):
            return
        self.action_submit()

    def on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            if _app_consume_suppressed_hc_enter(self):
                event.prevent_default()
                event.stop()
                return
            if not isinstance(self.app.focused, (Checkbox, Select)):
                event.stop()
                self.action_submit()

    def _collect_and_validate(self) -> tuple[dict[str, Any] | None, str | None]:
        data: dict[str, Any] = {}
        for field_spec in self.request.fields:
            err = self._extract_field_value(field_spec, data)
            if err is not None:
                return None, err
        return data, None

    def _extract_field_value(
        self,
        field_spec: ElicitationFieldSpec,
        data: dict[str, Any],
    ) -> str | None:
        if field_spec.kind == "boolean":
            cb = self._field_widgets.get(field_spec.name)
            data[field_spec.name] = bool(cb.value) if isinstance(cb, Checkbox) else False
            return None

        if field_spec.kind == "enum":
            sel = self._field_widgets.get(field_spec.name)
            val = sel.value if isinstance(sel, Select) else Select.BLANK
            if val is Select.BLANK or val is None:
                if field_spec.required:
                    return f"{field_spec.title}: selection is required"
                return None
            data[field_spec.name] = str(val)
            return None

        if field_spec.kind == "multi_enum":
            boxes = self._multi_checkboxes.get(field_spec.name, [])
            selected = [val for val, box in boxes if box.value]
            if not selected and field_spec.required:
                return f"{field_spec.title}: select at least one option"
            data[field_spec.name] = selected
            return None

        inp = self._field_widgets.get(field_spec.name)
        raw = inp.value.strip() if isinstance(inp, Input) else ""
        if not raw:
            if field_spec.required:
                return f"{field_spec.title}: value is required"
            return None

        if field_spec.kind == "integer":
            try:
                int_val = int(raw)
            except ValueError:
                return f"{field_spec.title}: must be an integer"
            if field_spec.minimum is not None and int_val < field_spec.minimum:
                return f"{field_spec.title}: must be >= {field_spec.minimum:g}"
            if field_spec.maximum is not None and int_val > field_spec.maximum:
                return f"{field_spec.title}: must be <= {field_spec.maximum:g}"
            data[field_spec.name] = int_val
            return None

        if field_spec.kind == "number":
            try:
                num_val = float(raw)
            except ValueError:
                return f"{field_spec.title}: must be a number"
            if field_spec.minimum is not None and num_val < field_spec.minimum:
                return f"{field_spec.title}: must be >= {field_spec.minimum:g}"
            if field_spec.maximum is not None and num_val > field_spec.maximum:
                return f"{field_spec.title}: must be <= {field_spec.maximum:g}"
            data[field_spec.name] = num_val
            return None

        data[field_spec.name] = raw
        return None

    def _finish(self, payload: ElicitationResponsePayload) -> None:
        if self._resolved:
            return
        self._resolved = True
        if self.request.future is not None and not self.request.future.done():
            self.request.future.set_result(payload)
        if self._on_resolve is not None:
            self._on_resolve(payload)
        self.remove()

    def action_submit(self) -> None:
        if self.request.mode == "url" and not self.request.fields:
            self._finish(ElicitationResponsePayload(action="accept", data={}))
            return
        data, error = self._collect_and_validate()
        if error is not None:
            err_widget = self.query_one("#elicit-error", _SheetChrome)
            err_widget.update(Text(error, style=resolve_style("state.fail")))
            return
        self._finish(ElicitationResponsePayload(action="accept", data=data or {}))

    def action_cancel(self) -> None:
        self._finish(ElicitationResponsePayload(action="cancel", data=None))

    def action_decline(self) -> None:
        self._finish(ElicitationResponsePayload(action="decline", data=None))

    def action_disable_server(self) -> None:
        self._finish(ElicitationResponsePayload(action="disable_server", data=None))

    def action_open_url(self) -> None:
        if self.request.mode == "url" and self.request.url:
            parsed = urllib.parse.urlparse(self.request.url.strip())
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                err_widget = self.query_one("#elicit-error", _SheetChrome)
                err_widget.update(
                    Text("Blocked URL: only http:// and https:// links can be opened.", style=resolve_style("state.fail"))
                )
                return
            try:
                webbrowser.open(self.request.url.strip())
            except Exception:
                pass


_TEXTUAL_SPECIAL_KEYS: dict[str, str] = {
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "tab": "tab",
    "shift+tab": "shift_tab",
    "enter": "enter",
    "escape": "escape",
    "backspace": "backspace",
    "delete": "delete",
    "home": "home",
    "end": "end",
    "pageup": "pageup",
    "pagedown": "pagedown",
    "ctrl+space": "ctrl_space",
    "ctrl+@": "ctrl_space",
    "ctrl_at": "ctrl_space",
    "alt+up": "alt_up",
    "alt+down": "alt_down",
    "alt+enter": "alt_enter",
}


def textual_key_to_input_event(event: events.Key) -> InputEvent | None:
    """Convert a Textual ``events.Key`` into a unified ``InputEvent``."""
    k = event.key
    if k == "space":
        return TextEvent(" ")
    mapped = _TEXTUAL_SPECIAL_KEYS.get(k)
    if mapped is not None:
        return KeyEvent(mapped)
    if k.startswith(("ctrl+", "alt+")):
        return KeyEvent(k.replace("+", "_"))
    if event.is_printable and event.character:
        return TextEvent(event.character)
    return KeyEvent(k.replace("+", "_"))


def render_caret_text_for_textual(line: Text, *, no_color: bool = False) -> Text:
    """Replace inline ``CARET_SENTINEL`` with an ANSI-16 inverse block cell for Textual."""
    plain = line.plain
    idx = plain.find(CARET_SENTINEL)
    if idx == -1:
        return line
    cursor_s = resolve_style("row.cursor", no_color=no_color)
    left = line[:idx]
    right = line[idx + 1 :]
    out = Text()
    out.append_text(left)
    if len(right) > 0:
        ch = right[:1].plain
        out.append(ch, style=cursor_s)
        out.append_text(right[1:])
    else:
        out.append(" ", style=cursor_s)
    return out


class _SheetBodyStatic(Static):
    """Non-selectable chrome body inside ``WorkbenchSheetWidget``."""

    ALLOW_SELECT = False


class WorkbenchSheetWidget(Widget):
    """Single docked bottom-sheet widget hosting any ``SheetHost`` in ``WorkbenchApp``."""

    can_focus = True
    ALLOW_SELECT = False

    DEFAULT_CSS = """
    WorkbenchSheetWidget {
        dock: bottom;
        height: auto;
        max-height: 28;
        width: 100%;
        background: ansi_default;
        padding: 0;
    }
    WorkbenchSheetWidget > #wb-sheet-body {
        width: 100%;
        height: auto;
        background: ansi_default;
    }
    """

    def __init__(self, host: SheetHost[Any], *, id: str | None = None) -> None:
        super().__init__(id=id or "workbench-sheet")
        self.host = host

    def compose(self) -> ComposeResult:
        yield _SheetBodyStatic(self._build_sheet_content(), id="wb-sheet-body")

    def on_mount(self) -> None:
        self.focus()
        self.refresh_sheet()

    def on_resize(self, _event: events.Resize) -> None:
        self.refresh_sheet()

    def _build_sheet_content(self) -> Text:
        cols = max(
            24,
            self.content_size.width
            or self.size.width
            or (self.app.size.width if self.app else 80)
            or 80,
        )
        app_h = (self.app.size.height if self.app else 30) or 30
        frame = self.host.frame()
        cap = 26 if frame.tall else 18
        max_rows = min(cap, max(5, app_h - 6))
        lines = layout_frame(frame, cols, max_rows)
        out = Text()
        for idx, (ln, has_caret) in enumerate(lines):
            if idx > 0:
                out.append("\n")
            out.append_text(render_caret_text_for_textual(ln) if has_caret else ln)
        return out

    def refresh_sheet(self) -> None:
        if not self.is_mounted:
            return
        self.query_one("#wb-sheet-body", _SheetBodyStatic).update(self._build_sheet_content())

    def action_cancel(self) -> None:
        self.host.handle_event(KeyEvent("escape"))

    def on_paste(self, event: events.Paste) -> None:
        if is_hc_message(event.text):
            event.prevent_default()
            event.stop()
            _app_handle_hc_paste(self, event.text)
            return
        event.prevent_default()
        event.stop()
        self.host.handle_event(PasteEvent(event.text))

    def on_key(self, event: events.Key) -> None:
        if event.key == "enter" and _app_consume_suppressed_hc_enter(self):
            event.prevent_default()
            event.stop()
            return
        ev = textual_key_to_input_event(event)
        if ev is not None:
            event.prevent_default()
            event.stop()
            self.host.handle_event(ev)
