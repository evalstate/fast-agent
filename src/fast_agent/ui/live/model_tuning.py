"""Live picker tuning for a draft model spec; never changes the selected route itself."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import cached_property
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, quote, unquote_plus

from fast_agent.config import CompactionSettings
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.compaction_support import (
    DEFAULT_COMPACTION_THRESHOLD,
    CompactAt,
    safe_window_ceiling,
)
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import parse_reasoning_setting
from fast_agent.ui.compaction_display import context_bar
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    InteractiveSheet,
    KeyEvent,
    SheetStep,
    apply_single_line_edit_key,
)
from fast_agent.ui.live.styles import sanitize_display_text
from fast_agent.ui.sheet_hints import action_hint, enter_hint, esc_hint, tab_fields_hint
from fast_agent.ui.sheet_primitives import SheetFrame, SheetRow

if TYPE_CHECKING:
    from collections.abc import Mapping

    from rich.text import Text

    from fast_agent.llm.resolved_model import ResolvedModelSpec
    from fast_agent.ui.live.sheet_host import InputEvent
    from fast_agent.ui.model_picker_common import ModelCapabilities


_ENDPOINT_PROVIDERS = {Provider.GENERIC, Provider.OPENRESPONSES}
_LABELS = {
    "reasoning": "Reasoning",
    "context_window": "Context window",
    "compact_at": "Compaction point",
    "profile": "Model profile",
}


def _query_options(spec: str) -> dict[str, str]:
    return dict(parse_qsl(spec.partition("?")[2], keep_blank_values=True))


def _update_query(spec: str, updates: dict[str, str | None]) -> str:
    if not updates:
        return spec
    base, _, query = spec.partition("?")
    pending = updates.copy()
    parts = []
    # Edit the last effective occurrence, leaving other query bytes unchanged.
    for part in reversed(query.split("&") if query else []):
        key = part.partition("=")[0]
        field = unquote_plus(key)
        if field in pending:
            value = pending.pop(field)
            if value is not None:
                parts.append(f"{key}={quote(value, safe='/')}")
        elif field in updates and updates[field] is None:
            continue  # Clearing a setting must also remove earlier occurrences.
        else:
            parts.append(part)
    parts.reverse()
    parts.extend(
        f"{key}={quote(value, safe='/')}" for key, value in pending.items() if value is not None
    )
    return f"{base}?{'&'.join(parts)}" if any(parts) else base


def _reasoning_value(raw: str) -> str:
    # Capability defaults use display labels (e.g. "effort=medium" or "enabled").
    value = raw.strip().casefold().removeprefix("effort=").removeprefix("budget=")
    setting = parse_reasoning_setting(value)
    if setting is None:
        return value
    if setting.kind == "toggle":
        return "on" if setting.value else "off"
    return str(setting.value)


def _step_effort(levels: tuple[str, ...], current: str, direction: int) -> str:
    stride = 1 if direction > 0 else -1
    choices = tuple(_reasoning_value(level) for level in levels)
    value = _reasoning_value(current)
    if value == "none" and "none" not in choices:
        value = "off"
    if value not in choices:
        return levels[0 if stride > 0 else -1]
    return levels[(choices.index(value) + stride) % len(levels)]


def _resolve(spec: str, endpoint: Provider | None) -> ResolvedModelSpec:
    try:
        return ModelFactory.resolve_model_spec(spec)
    except ModelConfigError as exc:
        base = spec.partition("?")[0]
        if (
            endpoint is None
            or not exc.message.startswith("Unknown model or provider")
            or not base
            or any(ch.isspace() for ch in base)
        ):
            raise
        # An unsaved endpoint row may only have a wire ID. Qualify a copy for
        # validation, without rewriting the selected text or registering anything.
        return ModelFactory.resolve_model_spec(f"{endpoint.config_name}.{spec}")


def _effective_effort(resolved: ResolvedModelSpec | None, default: str) -> str:
    setting = resolved.model_config.reasoning_effort if resolved is not None else None
    if setting is None:
        return _reasoning_value(default)
    if setting.kind == "toggle":
        return "on" if setting.value else "off"
    return str(setting.value)


def cycle_effort(spec: str, caps: ModelCapabilities | None, direction: int = 1) -> str:
    """Step once in the requested direction, wrapping the model's effort choices."""
    if caps is None or not caps.reasoning_values or direction == 0:
        return spec
    options = _query_options(spec)
    if "instant" in options:  # This query setting is mutually exclusive with reasoning.
        return spec
    current = options.get("reasoning")
    resolved = None
    if current is None:
        try:
            resolved = _resolve(spec, None)
        except (ModelConfigError, ValueError):
            pass
        current = _effective_effort(resolved, caps.default_reasoning)
    level = _step_effort(caps.reasoning_values, current, direction)
    if _reasoning_value(level) == _reasoning_value(current):
        return spec
    candidate = _update_query(spec, {"reasoning": level})
    if resolved is not None:
        try:
            _resolve(candidate, None)
        except (ModelConfigError, ValueError):
            return spec  # For example, an overlay may fix instant mode.
    return candidate


@dataclass
class _Field:
    original: str
    value: str
    caret: int

    @classmethod
    def starting(cls, value: str) -> _Field:
        return cls(value, value, len(value))


@dataclass(frozen=True)
class _Preview:
    spec: str | None
    resolved: ResolvedModelSpec | None
    status: str
    gauge: Text | None = None


def _percent_override(value: str) -> str | None:
    if not value or value.casefold() == "auto":
        return None
    try:
        percent = Decimal(value.removesuffix("%"))
    except InvalidOperation:
        percent = Decimal("NaN")
    if not percent.is_finite() or not 1 <= percent <= 95:
        raise ValueError("Compaction point must be Auto or a percentage from 1 to 95.")
    return format(percent / 100, "f")


class ModelTuning(InteractiveSheet[str | None]):
    """Edit a model spec in a nested sheet and return it only on Apply."""

    def __init__(
        self,
        spec: str,
        caps: ModelCapabilities | None,
        *,
        config_payload: Mapping[str, object] | None = None,
        allow_profile: bool = False,
        inherited_profile: str | None = None,
        allow_save: bool = False,
    ) -> None:
        self._spec = spec
        self._inherited_profile = inherited_profile
        self._allow_save = allow_save
        self._caps = caps
        provider = caps.provider if caps is not None else None
        self._endpoint = provider if provider in _ENDPOINT_PROVIDERS else None
        if self._endpoint is None and (allow_profile or caps is None):
            self._endpoint = Provider.GENERIC
        # Setup can be repairing an invalid model reference. Use the selected
        # project's compaction settings without reloading the rest of its config.
        self._compaction = CompactionSettings.model_validate(
            (config_payload or {}).get("compaction", {})
        )
        options = _query_options(spec)
        try:
            initial = _resolve(spec, self._endpoint)
        except (ModelConfigError, ValueError):
            initial = None
        self._initial = initial
        self._levels = (
            caps.reasoning_values if caps is not None and "instant" not in options else ()
        )
        self._starting_effort = _effective_effort(
            initial, options.get("reasoning", caps.default_reasoning if caps is not None else "")
        )
        if self._starting_effort == "none" and "none" not in self._levels and "off" in self._levels:
            self._starting_effort = "off"
        self._effort = self._starting_effort
        names = ("context_window", "compact_at")
        if allow_profile:
            names += ("profile",)
        self._inputs = {name: _Field.starting(options.get(name, "")) for name in names}
        compact_at = initial.model_config.compact_at if initial is not None else None
        if initial and initial.model_config.context_window and "context_window" not in options:
            self._inputs["context_window"] = _Field.starting(
                str(initial.model_config.context_window)
            )
        if compact_at is not None and compact_at.fraction is not None:
            percent = Decimal(str(compact_at.fraction)) * 100
            self._inputs["compact_at"] = _Field.starting(format(percent.normalize(), "f"))
        self._rows = ("reasoning", *names)
        self._cursor = 0 if self._levels else 1

    def _draft(self) -> tuple[str, ResolvedModelSpec]:
        updates: dict[str, str | None] = {}
        if self._effort != self._starting_effort:
            updates["reasoning"] = self._effort
        for name, field in self._inputs.items():
            if field.value != field.original:
                value = field.value.strip()
                if name == "compact_at":
                    updates[name] = _percent_override(value)
                elif name == "profile" and value.casefold() == "auto":
                    updates[name] = None
                else:
                    updates[name] = value or None
        spec = _update_query(self._spec, updates)
        resolved = _resolve(spec, self._endpoint)
        limit = self._context_limit(resolved)
        override = resolved.model_config.context_window
        if "context_window" in updates and override is not None and limit and override > limit:
            raise ValueError(f"Context window exceeds the model limit of {limit:,} tokens.")
        return spec, resolved

    def _context_limit(self, resolved: ResolvedModelSpec) -> int | None:
        params = resolved.model_params
        if params is not None:
            return max(params.context_window, resolved.long_context_window or 0)
        if self._caps is not None and self._initial is not None:
            if self._initial.model_config.context_window is None:
                return self._caps.long_context_window or self._caps.context_window
        return None

    def _context_window(self, resolved: ResolvedModelSpec) -> int | None:
        window = resolved.model_config.context_window or resolved.context_window
        if window is None and self._caps is not None:
            if self._initial is None or self._initial.model_config.context_window is None:
                return self._caps.context_window
        return window

    def _compaction_preview(self, resolved: ResolvedModelSpec) -> tuple[str, Text | None]:
        window = self._context_window(resolved)
        override = resolved.model_config.compact_at
        if not self._compaction.auto:
            return "Automatic compaction is off in settings.", None
        threshold = self._compaction.threshold
        default_tokens = (
            resolved.model_params.compaction_trigger_tokens if resolved.model_params else None
        )
        point = override or (
            CompactAt(fraction=threshold)
            if threshold is not None
            else CompactAt(tokens=default_tokens)
            if default_tokens is not None
            else CompactAt(fraction=DEFAULT_COMPACTION_THRESHOLD)
        )
        trigger = point.trigger_tokens(window)
        if trigger is None:
            assert point.fraction is not None
            return (
                f"Compacts at {point.describe(window)}; set a context window to see tokens.",
                context_bar(round(point.fraction * 1_000), 1_000, width=12),
            )
        if window and (trigger >= window or (override is None and threshold is None)):
            trigger = min(trigger, safe_window_ceiling(window))
        suffix = " (Auto)" if override is None else ""
        gauge = context_bar(trigger, window, width=12) if window else None
        return f"Compacts at {trigger:,} tokens{suffix}.", gauge

    @cached_property
    def _preview(self) -> _Preview:
        try:
            spec, resolved = self._draft()
            status, gauge = self._compaction_preview(resolved)
            return _Preview(spec, resolved, status, gauge)
        except (ModelConfigError, ValueError) as exc:
            return _Preview(None, self._initial, str(exc))

    def frame(self) -> SheetFrame:
        spec, resolved = self._preview.spec, self._preview.resolved
        rows = []
        for idx, name in enumerate(self._rows):
            trail = badge = ""
            if name == "reasoning":
                if self._levels:
                    if self._effort not in {"", "unset"}:
                        badge = f"[{self._effort}]"
                    meta = "  ".join(level for level in self._levels if level != self._effort)
                else:
                    meta = "Not configurable for this model"
            else:
                field = self._inputs[name]
                meta = sanitize_display_text(field.value, preserve_newlines=False).replace(
                    CARET_SENTINEL, ""
                )
                if name == "context_window":
                    window = self._context_window(resolved) if resolved is not None else None
                    meta = meta or (f"Auto · {window:,} tokens" if window else "Auto · unknown")
                    limit = self._context_limit(resolved) if resolved is not None else None
                    trail = f"max {limit:,} tokens" if limit else "tokens (e.g. 128k)"
                elif name == "compact_at":
                    trail = "Auto or %"
                    meta = meta or "Auto"
                else:
                    inherited = resolved.profile_name if resolved is not None else None
                    inherited = inherited or self._inherited_profile
                    meta = meta or (f"Auto · {inherited}" if inherited else "Auto")
                    trail = "profile ID"
                if idx == self._cursor:
                    meta = f"{meta[: field.caret]}{CARET_SENTINEL}{meta[field.caret :]}"
            rows.append(
                SheetRow(
                    name, _LABELS[name], meta=meta, trail=trail, badge=badge, badge_slot="strong"
                )
            )

        return SheetFrame(
            title="tune model",
            summary=sanitize_display_text(self._spec.partition("?")[0], preserve_newlines=False),
            rows=rows,
            cursor=self._cursor,
            echo=sanitize_display_text(spec, preserve_newlines=False) if spec is not None else None,
            echo_label="spec",
            echo_break="?",
            preview=(self._preview.gauge,) if self._preview.gauge is not None else (),
            preview_selectable=False,
            status=sanitize_display_text(self._preview.status, preserve_newlines=False),
            status_kind="info" if spec is not None else "error",
            hints=(
                tab_fields_hint("field"),
                action_hint("←→", "effort")
                if self._cursor == 0
                else action_hint("ctrl+u", "clear"),
                *((action_hint("ctrl+s", "save as…"),) if self._allow_save else ()),
                enter_hint("apply"),
                esc_hint("cancel"),
            ),
            min_rows=10,
            compact_controls=True,
        )

    def handle(self, event: InputEvent) -> SheetStep[str | None] | None:
        if isinstance(event, KeyEvent):
            key = event.name
            if key in {"escape", "ctrl_c"}:
                return SheetStep(done=True)
            if key == "enter" or (key == "ctrl_s" and self._allow_save):
                spec = self._preview.spec
                return SheetStep(done=spec is not None, result=spec)
            if key in {"up", "down", "tab", "shift_tab"}:
                first = 0 if self._levels else 1
                stride = -1 if key in {"up", "shift_tab"} else 1
                self._cursor = first + (self._cursor - first + stride) % (len(self._rows) - first)
                return SheetStep()
            if key == "focus_row":
                if event.row_index is not None and 0 <= event.row_index < len(self._rows):
                    self._cursor = event.row_index
                return SheetStep()

        name = self._rows[self._cursor]
        if name == "reasoning":
            if self._levels and isinstance(event, KeyEvent) and event.name in {"left", "right"}:
                self._effort = _step_effort(
                    self._levels, self._effort, 1 if event.name == "right" else -1
                )
                self.__dict__.pop("_preview", None)
                return SheetStep()
            return None

        field = self._inputs[name]
        before = field.value
        if isinstance(event, KeyEvent):
            edit = apply_single_line_edit_key(
                field.value, field.caret, event.name, clear_all_at_zero_ctrl_u=True
            )
            if edit is None:
                return None
            field.value, field.caret, _ = edit
        else:
            text = sanitize_display_text(event.text, preserve_newlines=False).replace(
                CARET_SENTINEL, ""
            )
            field.value = field.value[: field.caret] + text + field.value[field.caret :]
            field.caret += len(text)
        if field.value != before:
            self.__dict__.pop("_preview", None)
        return SheetStep()
