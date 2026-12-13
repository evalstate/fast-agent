"""Interactive live bottom sheet for ``/image-gen``."""

from __future__ import annotations

import asyncio
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from rich.text import Text

from fast_agent.core.exceptions import AgentConfigError, FastAgentError, ProviderKeyError
from fast_agent.tools.image_gen import (
    IMAGE_GEN_AUTO_SPEC,
    ImageGenModelOption,
    ResolvedImageGenModel,
    resolve_image_gen_model,
)
from fast_agent.ui.live.model_picker_sheet import _availability_slot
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
    TextEvent,
    detail_scroll_delta,
)
from fast_agent.ui.live.styles import (
    GlyphSet,
    resolve_glyph_set,
    resolve_style,
    sanitize_display_text,
)
from fast_agent.ui.sheet_hints import (
    PRIO_ACTION,
    action_hint,
    list_hints,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

_PAGE_STEP: Final = 8
_DETAIL_LINE_STEP: Final = 3
_DETAIL_PAGE_STEP: Final = 10
_UNSET: Final = object()


@dataclass(frozen=True, slots=True)
class ImageGenSheetResult:
    """Outcome returned when ``ImageGenSheet`` closes."""

    changed: bool
    spec: str | None
    credential: str | None = None


def format_image_gen_status(
    spec: str | None,
    credential: str | None = None,
    *,
    overrides: str | None = None,
) -> str:
    """Format a single-line status summary for ``/image-gen`` outcomes."""
    if not spec:
        return "Image generation off"
    line = f"Image generation on · {spec}"
    if credential:
        line = f"{line} ({credential})"
    if overrides:
        line = f"{line} · {overrides}"
    return line


def format_image_gen_error(exc: BaseException) -> str:
    """Format an image generation error with its actionable hint when present."""
    if isinstance(exc, FastAgentError):
        msg = exc.message.strip()
        details = (exc.details or "").strip()
        return f"{msg} {details}".strip() if details else msg
    return str(exc).strip() or "Failed to update image generation setting."


def format_resolved_overrides(resolved: ResolvedImageGenModel | None) -> str | None:
    """Summarize non-default query parameters on a ``ResolvedImageGenModel``."""
    if resolved is None:
        return None
    parts: list[str] = []
    default_quality = getattr(resolved, "default_quality", None)
    if default_quality:
        parts.append(f"quality={default_quality}")
    if resolved.resolution:
        parts.append(f"resolution={resolved.resolution}")
    if resolved.complexity:
        parts.append(f"complexity={resolved.complexity}")
    return " · ".join(parts) if parts else None


def _short_error_label(error: str | None, *, ellipsis: str = "…") -> str:
    if not error:
        return "unavailable"
    cleaned = " ".join(error.strip().splitlines())
    if "OPENAI_API_KEY" in cleaned:
        return "no OPENAI_API_KEY"
    if "GOOGLE_API_KEY" in cleaned:
        return "no GOOGLE_API_KEY"
    if "Codex credentials" in cleaned:
        return "no Codex login"
    if "xAI credentials" in cleaned:
        return "no xAI credentials"
    if "No image generation credentials" in cleaned:
        return "no credentials"
    trimmed = cleaned.rstrip(".")
    if len(trimmed) <= 24:
        return trimmed
    return f"{trimmed[:23].rstrip()}{ellipsis}"


def _kv_line(
    key: str,
    value: str,
    *,
    value_slot: str = "text",
    key_width: int = 12,
) -> Text:
    row = Text()
    row.append(f"{key:<{key_width}} ", style=resolve_style("muted"))
    row.append(
        sanitize_display_text(value, preserve_newlines=False),
        style=resolve_style(value_slot),
    )
    return row


def _kv_wrapped_lines(
    key: str,
    value: str,
    *,
    value_slot: str = "text",
    key_width: int = 12,
    width: int = 58,
) -> list[Text]:
    cleaned = sanitize_display_text(value, preserve_newlines=False).strip()
    wrapped = textwrap.wrap(cleaned, width=max(16, width - key_width - 1)) or [cleaned]
    muted_s = resolve_style("muted")
    val_s = resolve_style(value_slot)
    out: list[Text] = []
    for idx, chunk in enumerate(wrapped):
        line = Text()
        prefix = f"{key:<{key_width}} " if idx == 0 else (" " * (key_width + 1))
        line.append(prefix, style=muted_s)
        line.append(chunk, style=val_s)
        out.append(line)
    return out


class ImageGenSheet(FilterListNavMixin):
    """Interactive live bottom sheet for browsing and toggling ``/image-gen`` models."""

    def __init__(
        self,
        agent: Any = None,
        *,
        options: Sequence[ImageGenModelOption] | None = None,
        current_model: str | None | object = _UNSET,
        set_image_gen_fn: Callable[[str | None], ResolvedImageGenModel | None] | None = None,
        load_options_fn: Callable[[], Awaitable[Sequence[ImageGenModelOption]]] | None = None,
        is_turn_active: Callable[[], bool] | bool = False,
        show_detail: bool = True,
    ) -> None:
        resolved_current: str | None
        if current_model is _UNSET:
            raw_cur = getattr(agent, "image_gen_model", None) if agent is not None else None
            resolved_current = raw_cur if isinstance(raw_cur, str) and raw_cur else None
        else:
            resolved_current = (
                current_model if isinstance(current_model, str) and current_model else None
            )

        if set_image_gen_fn is None and agent is not None:
            cand_set = getattr(agent, "set_image_gen", None)
            if callable(cand_set):
                set_image_gen_fn = cand_set

        if options is None and load_options_fn is None and agent is not None:
            cand_opts = getattr(agent, "image_gen_model_options", None)
            if callable(cand_opts):

                async def _default_load() -> Sequence[ImageGenModelOption]:
                    return cast(
                        "Sequence[ImageGenModelOption]",
                        await asyncio.to_thread(cand_opts),
                    )

                load_options_fn = _default_load

        self._nav = FilterListNav(page_step=_PAGE_STEP)
        self._current_model: str | None = resolved_current
        self._last_pinned_spec: str | None = resolved_current
        self._set_image_gen_fn = set_image_gen_fn
        self._load_options_fn = load_options_fn
        self._is_turn_active = is_turn_active
        self._show_detail = show_detail
        self._options: tuple[ImageGenModelOption, ...] = ()
        self._loading: bool = options is None and load_options_fn is not None
        self._mutated: bool = False
        self._status: str = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"

        if options is not None:
            self._apply_loaded_options(options, initial=True)

    def _turn_active(self) -> bool:
        if callable(self._is_turn_active):
            return bool(self._is_turn_active())
        return bool(self._is_turn_active)

    def initial_effect(self) -> Callable[[], Awaitable[None]] | None:
        """Load model availability off the event loop when opened without preloaded options."""
        if not self._loading or self._load_options_fn is None:
            return None
        load_fn = self._load_options_fn
        self._status = "loading models…"
        self._status_kind = "info"

        async def _load() -> None:
            try:
                loaded = await load_fn()
            except Exception as exc:
                self._loading = False
                self._status = format_image_gen_error(exc)
                self._status_kind = "error"
                return
            self._loading = False
            self._apply_loaded_options(loaded, initial=True)
            if self._status == "loading models…":
                self._status = ""

        return _load

    def _apply_loaded_options(
        self,
        loaded: Sequence[ImageGenModelOption],
        *,
        initial: bool = False,
    ) -> None:
        opts = list(loaded)
        if self._current_model is not None and not any(
            not o.is_auto and o.spec == self._current_model for o in opts
        ):
            custom_resolved: ResolvedImageGenModel | None = None
            try:
                custom_resolved = resolve_image_gen_model(
                    self._current_model,
                    validate_credentials=False,
                )
            except Exception:
                custom_resolved = None
            custom_opt = ImageGenModelOption(
                spec=self._current_model,
                resolved=custom_resolved,
                credential="configured",
                error=None,
                hint=None,
            )
            insert_at = 1 if (opts and opts[0].is_auto) else 0
            opts.insert(insert_at, custom_opt)

        self._options = tuple(opts)
        if initial and not self._query and self._current_model is not None:
            visible = self._visible_options()
            for idx, opt in enumerate(visible):
                if not opt.is_auto and opt.spec == self._current_model:
                    self._cursor = idx
                    break

    def _is_current_option(self, opt: ImageGenModelOption) -> bool:
        if self._current_model is None or opt.is_auto:
            return False
        return opt.spec == self._current_model

    def _credential_for_spec(self, spec: str | None) -> str | None:
        if not spec:
            return None
        for opt in self._options:
            if not opt.is_auto and opt.spec == spec and opt.credential:
                return opt.credential
        for opt in self._options:
            if opt.resolved is not None and opt.resolved.spec == spec and opt.credential:
                return opt.credential
        return None

    def _matches_query(self, opt: ImageGenModelOption, query: str) -> bool:
        needle = query.casefold().strip()
        if not needle:
            return True
        fields: list[str] = [opt.spec]
        if opt.resolved is not None:
            fields.extend((opt.resolved.spec, opt.resolved.backend, opt.resolved.model))
        if opt.credential:
            fields.append(opt.credential)
        if self._is_current_option(opt):
            fields.append("current")
        fields.append("ready available" if opt.available else (opt.error or "unavailable"))
        haystack = " ".join(fields).casefold()
        return all(term in haystack for term in needle.split())

    def _visible_options(self) -> list[ImageGenModelOption]:
        if not self._query.strip():
            return list(self._options)
        return [opt for opt in self._options if self._matches_query(opt, self._query)]

    def _row_label(self, opt: ImageGenModelOption, glyphs: GlyphSet) -> str:
        if opt.is_auto:
            if opt.resolved is not None:
                return f"{IMAGE_GEN_AUTO_SPEC} {glyphs.arrow_right} {opt.resolved.spec}"
            return IMAGE_GEN_AUTO_SPEC
        return opt.spec

    def _to_sheet_row(self, opt: ImageGenModelOption, glyphs: GlyphSet) -> SheetRow:
        is_current = self._is_current_option(opt)
        availability: Literal["active", "attention", "inactive"] = (
            "active" if opt.available else "inactive"
        )
        if opt.available:
            trail = opt.credential or "ready"
            trail_slot = "muted"
        else:
            trail = _short_error_label(opt.error, ellipsis=glyphs.ellipsis)
            trail_slot = _availability_slot("attention")

        return SheetRow(
            key=f"image-gen:{opt.spec}",
            label=self._row_label(opt, glyphs),
            folded=None,
            marked=is_current,
            state_glyph=glyphs.done if opt.available else glyphs.fail,
            state_slot=_availability_slot(availability),
            dim=not opt.available,
            trail=trail,
            trail_slot=trail_slot,
        )

    def _build_detail(
        self,
        opt: ImageGenModelOption | None,
        glyphs: GlyphSet,
    ) -> SheetDetail | None:
        if not self._show_detail or opt is None:
            return None

        muted_s = resolve_style("muted")
        ok_slot = _availability_slot("active")
        attn_slot = _availability_slot("attention")

        resolved = opt.resolved
        lines: list[Text] = []
        if resolved is not None:
            lines.append(_kv_line("backend", resolved.backend, value_slot="strong"))
            lines.append(_kv_line("model", resolved.model, value_slot="strong"))
        else:
            lines.append(_kv_line("backend", "unresolved", value_slot="muted"))

        if opt.available:
            cred_text = f"{glyphs.done} {opt.credential or 'ready'}"
            lines.append(_kv_line("credentials", cred_text, value_slot=ok_slot))
        else:
            cred_text = f"{glyphs.fail} {_short_error_label(opt.error, ellipsis=glyphs.ellipsis)}"
            lines.append(_kv_line("credentials", cred_text, value_slot=attn_slot))

        if resolved is not None:
            lines.append(Text(""))
            feat_line = Text()
            feat_line.append(f"{'features':<12} ", style=muted_s)
            features = (
                ("transparent", resolved.supports_transparent),
                ("mask", resolved.supports_mask),
                ("svg/gif", resolved.supports_svg_gif),
            )
            for idx, (fname, supported) in enumerate(features):
                if idx > 0:
                    feat_line.append(glyphs.dot_sep, style=muted_s)
                glyph = glyphs.done if supported else glyphs.fail
                slot = ok_slot if supported else "muted"
                feat_line.append(f"{glyph} {fname}", style=resolve_style(slot))
            lines.append(feat_line)

            if resolved.supports_quality and resolved.quality_values:
                qual_txt = " · ".join(resolved.quality_values)
                default_q = getattr(resolved, "default_quality", None)
                if default_q:
                    qual_txt = f"{qual_txt} (default {default_q})"
                lines.extend(_kv_wrapped_lines("quality", qual_txt, value_slot="text"))
            else:
                lines.append(_kv_line("quality", "fixed", value_slot="muted"))

            if resolved.aspect_ratio_values:
                ratios_txt = " · ".join(resolved.aspect_ratio_values)
                lines.extend(_kv_wrapped_lines("ratios", ratios_txt, value_slot="text"))

            lines.append(
                _kv_line(
                    "resolution",
                    resolved.resolution or "default",
                    value_slot="strong" if resolved.resolution else "muted",
                )
            )
            lines.append(
                _kv_line(
                    "complexity",
                    resolved.complexity or "default",
                    value_slot="strong" if resolved.complexity else "muted",
                )
            )

        if not opt.available and (opt.error or opt.hint):
            lines.append(Text(""))
            if opt.error:
                lines.extend(_kv_wrapped_lines("error", opt.error, value_slot=attn_slot))
            if opt.hint:
                lines.extend(_kv_wrapped_lines("hint", opt.hint, value_slot="focus"))

        meta_parts: list[str] = []
        if self._is_current_option(opt):
            meta_parts.append("current")
        meta_parts.append("ready" if opt.available else "unavailable")

        return SheetDetail(
            title=self._row_label(opt, glyphs),
            meta=" · ".join(meta_parts),
            lines=tuple(lines),
            scroll=self._detail_scroll,
        )

    def _build_hints(self, cur: ImageGenModelOption | None) -> tuple[SheetHint, ...]:
        turn_active = self._turn_active()
        if turn_active:
            enter_verb: str | None = "after turn"
        elif cur is not None and not cur.available:
            enter_verb = "why unavailable"
        else:
            enter_verb = "use model"

        toggle_verb = (
            "after turn"
            if turn_active
            else ("turn off" if self._current_model is not None else "turn on")
        )
        actions = [action_hint("ctrl+space", toggle_verb, priority=PRIO_ACTION)]
        return list_hints(
            enter=enter_verb if cur is not None else None,
            actions=actions,
            detail=True,
            show_scroll=self._show_detail,
            has_query=bool(self._query),
        )

    def _build_title(self) -> str:
        if self._current_model:
            return f"Image generation · on · {self._current_model}"
        return "Image generation · off"

    def _build_summary(self) -> str:
        if self._loading:
            return "checking credentials…"
        concrete = [o for o in self._options if not o.is_auto]
        if not concrete:
            return ""
        ready = sum(1 for o in concrete if o.available)
        return f"{ready}/{len(concrete)} ready"

    def frame(self) -> SheetFrame:
        glyphs = resolve_glyph_set()
        visible = self._visible_options()
        cursor = self._nav.clamp_cursor(len(visible))
        cur = visible[cursor] if visible else None
        rows = tuple(self._to_sheet_row(opt, glyphs) for opt in visible)

        empty_msg = (
            "Checking image generation credentials…"
            if self._loading
            else "(no matching image models)"
        )

        return SheetFrame(
            title=self._build_title(),
            summary=self._build_summary(),
            rows=rows,
            cursor=cursor if rows else -1,
            query=self._query,
            query_placeholder="type to filter image models…",
            status=self._status,
            status_kind=self._status_kind,
            hints=self._build_hints(cur),
            empty_message=empty_msg,
            detail=self._build_detail(cur, glyphs),
            tall=True,
            fill_height=True,
        )

    def _close_result(self) -> ImageGenSheetResult:
        return ImageGenSheetResult(
            changed=self._mutated,
            spec=self._current_model,
            credential=self._credential_for_spec(self._current_model),
        )

    def _handle_toggle_on_off(self) -> SheetStep[ImageGenSheetResult | None]:
        if self._loading:
            self._status = "loading models…"
            self._status_kind = "info"
            return SheetStep()
        if self._turn_active():
            self._status = "wait for active turn to finish"
            self._status_kind = "info"
            return SheetStep()
        if self._set_image_gen_fn is None:
            self._status = "image generation configuration unavailable"
            self._status_kind = "error"
            return SheetStep()

        if self._current_model is not None:
            previous = self._current_model
            try:
                self._set_image_gen_fn(None)
            except (ProviderKeyError, ValueError, AgentConfigError) as exc:
                self._status = format_image_gen_error(exc)
                self._status_kind = "error"
                return SheetStep()
            self._last_pinned_spec = previous
            self._current_model = None
            self._mutated = True
            self._status = "Image generation off"
            self._status_kind = "info"
            return SheetStep()

        target = self._last_pinned_spec or IMAGE_GEN_AUTO_SPEC
        try:
            resolved = self._set_image_gen_fn(target)
        except (ProviderKeyError, ValueError, AgentConfigError) as exc:
            self._status = format_image_gen_error(exc)
            self._status_kind = "warning"
            return SheetStep()
        new_spec = resolved.spec if resolved is not None else target
        self._current_model = new_spec
        self._last_pinned_spec = new_spec
        self._mutated = True
        cred = self._credential_for_spec(new_spec)
        self._status = format_image_gen_status(new_spec, cred)
        self._status_kind = "info"
        return SheetStep()

    def _handle_enter(
        self,
        visible: Sequence[ImageGenModelOption],
    ) -> SheetStep[ImageGenSheetResult | None]:
        if self._loading:
            self._status = "loading models…"
            self._status_kind = "info"
            return SheetStep()
        if not visible:
            return SheetStep()
        opt = visible[self._nav.clamp_cursor(len(visible))]
        if self._turn_active():
            self._status = "wait for active turn to finish"
            self._status_kind = "info"
            return SheetStep()
        if not opt.available:
            parts = [p.strip() for p in (opt.error, opt.hint) if p and p.strip()]
            self._status = " ".join(parts) if parts else f"{opt.spec} is unavailable."
            self._status_kind = "warning"
            return SheetStep()
        if self._set_image_gen_fn is None:
            self._status = "image generation configuration unavailable"
            self._status_kind = "error"
            return SheetStep()

        try:
            resolved = self._set_image_gen_fn(opt.spec)
        except (ProviderKeyError, ValueError, AgentConfigError) as exc:
            self._status = format_image_gen_error(exc)
            self._status_kind = "error"
            return SheetStep()

        new_spec = (
            resolved.spec
            if resolved is not None
            else (opt.resolved.spec if opt.resolved is not None else opt.spec)
        )
        self._current_model = new_spec
        self._last_pinned_spec = new_spec
        self._mutated = True
        cred = opt.credential or self._credential_for_spec(new_spec)
        return SheetStep(
            done=True,
            result=ImageGenSheetResult(
                changed=True,
                spec=new_spec,
                credential=cred,
            ),
        )

    def handle(self, event: InputEvent) -> SheetStep[ImageGenSheetResult | None]:
        self._status = ""

        if isinstance(event, PasteEvent):
            clean = " ".join(event.text.splitlines()).strip()
            if self._nav.append_query(clean):
                self._cursor = 0
            return SheetStep()

        if isinstance(event, TextEvent):
            for ch in event.text:
                if ch == "?" and not self._query:
                    self._show_detail = not self._show_detail
                    self._detail_scroll = 0
                elif ch.isprintable() and self._nav.append_query(ch):
                    self._cursor = 0
            return SheetStep()

        if not isinstance(event, KeyEvent):
            return SheetStep()

        name = event.name
        if name == "ctrl_c":
            return SheetStep(done=True, result=self._close_result())
        if name == "ctrl_d":
            if self._query:
                return SheetStep()
            return SheetStep(done=True, result=self._close_result())
        if name == "escape":
            if self._nav.clear_query():
                self._cursor = 0
                return SheetStep()
            return SheetStep(done=True, result=self._close_result())
        if name == "f1":
            self._show_detail = not self._show_detail
            self._detail_scroll = 0
            return SheetStep()
        if name == "ctrl_space":
            return self._handle_toggle_on_off()
        if name == "space":
            if self._nav.append_query(" "):
                self._cursor = 0
            return SheetStep()

        scroll_delta = detail_scroll_delta(
            event,
            line_step=_DETAIL_LINE_STEP,
            page_step=_DETAIL_PAGE_STEP,
        )
        if scroll_delta is not None:
            self._detail_scroll = max(0, self._detail_scroll + scroll_delta)
            return SheetStep()

        visible = self._visible_options()
        if self._nav.handle_nav_key(name, len(visible), row_index=event.row_index):
            return SheetStep()

        handled, mutated = self._nav.handle_filter_key(name)
        if handled:
            if mutated:
                self._cursor = 0
            return SheetStep()

        if name == "enter":
            return self._handle_enter(visible)

        return SheetStep()


__all__ = [
    "ImageGenSheet",
    "ImageGenSheetResult",
    "format_image_gen_error",
    "format_image_gen_status",
    "format_resolved_overrides",
]
