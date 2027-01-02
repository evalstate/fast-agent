"""Live sheet for choosing a local llama.cpp model and, when requested, its launch action."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len
from rich.text import Text

from fast_agent.ui.live.sheet_host import (
    FilterListNav,
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetStep,
    TextEvent,
)
from fast_agent.ui.live.styles import resolve_style, sanitize_display_text
from fast_agent.ui.sheet_hints import action_hint, list_hints
from fast_agent.ui.sheet_primitives import SheetFrame, SheetRow

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fast_agent.llm.llamacpp_discovery import LlamaCppModelListing

type LlamaCppPickerAction = Literal["start_now", "start_now_with_shell", "generate_overlay"]
type LlamaCppPickerMode = Literal["choose", "launch"]


@dataclass(frozen=True)
class LlamaCppModelPickerResult:
    action: LlamaCppPickerAction
    model_id: str


@dataclass(frozen=True)
class LlamaCppModelPickerContext:
    runtime_context_window: int | None
    training_context_window: int | None = None


type _ContextLoader = Callable[[str], Awaitable[LlamaCppModelPickerContext | int | None]]


@dataclass(frozen=True)
class _Action:
    key: LlamaCppPickerAction
    label: str
    summary: str


_ACTIONS = (
    _Action("start_now", "Start now", "Save the overlay and launch fast-agent go."),
    _Action(
        "start_now_with_shell",
        "Start now (with shell)",
        "Save the overlay and launch fast-agent go -x with shell access.",
    ),
    _Action(
        "generate_overlay",
        "Write overlay only",
        "Save the overlay for later and return to the shell.",
    ),
)


def _model_row(model: LlamaCppModelListing) -> SheetRow:
    return SheetRow(
        key=model.model_id,
        label=sanitize_display_text(model.model_id, preserve_newlines=False),
        trail=model.status if model.status in ("loaded", "loading", "unloaded") else "",
        trail_slot="state.ok_tick" if model.status == "loaded" else "text",
    )


class LlamaCppModelPickerSheet:
    def __init__(
        self,
        models: tuple[LlamaCppModelListing, ...],
        runtime_context_loader: _ContextLoader | None = None,
        *,
        mode: LlamaCppPickerMode = "launch",
    ) -> None:
        if not models:
            raise ValueError("The llama.cpp model picker requires at least one model.")
        self._models = {model.model_id: model for model in models}
        self._search_text = {
            _model_row(model): " ".join((model.model_id, *model.aliases)).casefold()
            for model in models
        }
        self._rows = tuple(self._search_text)
        self._mode = mode
        self._nav = FilterListNav(wrap=True)
        self._action_nav = FilterListNav(wrap=True)
        self._actions = False
        self._loader = runtime_context_loader
        self._contexts: dict[str, LlamaCppModelPickerContext] = {}
        self._loading: set[str] = set()
        self._failed: set[str] = set()

    def initial_effect(self) -> Callable[[], Awaitable[None]] | None:
        """The sheet host owns probe cancellation and redraw, including on first paint."""
        loader = self._loader
        if loader is None or not self._rows:
            return None
        model_id = self._rows[self._nav.cursor].key
        if model_id in self._contexts or model_id in self._loading:
            return None
        self._loading.add(model_id)

        async def load() -> None:
            try:
                context = await loader(model_id)
                self._contexts[model_id] = (
                    context
                    if isinstance(context, LlamaCppModelPickerContext)
                    else LlamaCppModelPickerContext(context)
                )
                self._failed.discard(model_id)
            except Exception:
                self._failed.add(model_id)
            finally:
                self._loading.discard(model_id)

        return load

    def _context(self, model: LlamaCppModelListing, cols: int) -> tuple[Text, ...]:
        context = self._contexts.get(model.model_id)
        runtime = (
            context.runtime_context_window if context else None
        ) or model.runtime_context_window
        training = (
            context.training_context_window if context else None
        ) or model.training_context_window
        if runtime is not None:
            value = f"{runtime:,} tokens"
        elif model.model_id in self._loading:
            value = "checking…"
        elif model.model_id in self._failed:
            value = "unavailable"
        else:
            value = "unknown"
        muted = resolve_style("muted")
        parts = [Text.assemble(("Runtime ", muted), value)]
        if model.configured_context_window is not None:
            parts.append(
                Text.assemble(("Configured ", muted), f"{model.configured_context_window:,}")
            )
        parts.append(
            Text.assemble(
                ("Training ", muted), f"{training:,}" if training is not None else "unknown"
            )
        )
        # Keep each count with its label when the preview wraps.
        line = Text(" · ", style=muted).join(parts)
        return (line,) if line.cell_len <= cols - 3 else tuple(parts)

    def frame(self, *, cols: int = 80) -> SheetFrame:
        if not self._rows:
            return SheetFrame(
                title="llama.cpp models",
                query=self._nav.query,
                cursor=-1,
                empty_message="No matching models.",
                hints=list_hints(move=False, has_query=True),
            )
        model = self._rows[self._nav.cursor]
        actions = ()
        if self._actions:
            rows = tuple(SheetRow(key=a.key, label=a.label) for a in _ACTIONS)
            cursor = self._action_nav.cursor
            current = _ACTIONS[cursor]
            title = "llama.cpp actions"
            verb = "save" if current.key == "generate_overlay" else "run"
            status = current.summary
            actions = (action_hint("←", "models"),)
        else:
            rows = self._rows
            cursor = self._nav.cursor
            title = "llama.cpp models"
            if self._mode == "choose":
                verb = "use"
                status = "Use this model for this session only."
            else:
                verb = "next"
                status = "All actions save a reusable overlay."
                actions = (action_hint("→", "actions"),)
        clipped = cell_len(model.label) + len(model.trail) + 5 > cols
        return SheetFrame(
            title=title,
            summary=f"{cursor + 1} of {len(rows)}",
            rows=rows,
            cursor=cursor,
            query=None if self._actions else self._nav.query,
            query_placeholder="type to search…",
            fit_rows=True,
            preview=self._context(self._models[model.key], cols),
            preview_share=0.45,
            echo=model.label if self._actions or clipped else None,
            echo_label="Model" if self._actions and not clipped else "",
            status=status,
            hints=list_hints(
                enter=verb,
                actions=actions,
                has_query=not self._actions and bool(self._nav.query),
                esc="cancel",
                move=len(rows) > 1,
            ),
        )

    def _refilter(self) -> SheetStep[LlamaCppModelPickerResult]:
        terms = self._nav.query.casefold().split()
        self._rows = tuple(
            row for row, text in self._search_text.items() if all(term in text for term in terms)
        )
        self._nav.cursor = 0
        return SheetStep(effect=self.initial_effect())

    def handle(self, event: InputEvent) -> SheetStep[LlamaCppModelPickerResult]:
        if isinstance(event, PasteEvent):
            text = sanitize_display_text(event.text, preserve_newlines=False).strip()
            if not self._actions and self._nav.append_query(text):
                return self._refilter()
            return SheetStep()
        key = event.name if isinstance(event, KeyEvent) else event.text
        if not self._actions:
            if isinstance(event, TextEvent) or key == "space":
                self._nav.append_query(event.text if isinstance(event, TextEvent) else " ")
                return self._refilter()
            elif key == "escape" and self._nav.clear_query():
                return self._refilter()
            elif self._nav.handle_filter_key(key)[1]:
                return self._refilter()
        if key in ("escape", "ctrl_c", "ctrl_d") or (self._actions and key == "q"):
            return SheetStep(done=True)
        if not self._rows:
            return SheetStep()
        if self._mode == "launch":
            if key in ("left", "h", "shift_tab"):
                self._actions = False
                return SheetStep()
            if key in ("right", "l", "tab") or (key == "enter" and not self._actions):
                self._actions = True
                return SheetStep()
        if key == "enter":
            return SheetStep(
                done=True,
                result=LlamaCppModelPickerResult(
                    action=_ACTIONS[self._action_nav.cursor].key,
                    model_id=self._rows[self._nav.cursor].key,
                ),
            )
        nav = self._action_nav if self._actions else self._nav
        moved = nav.handle_nav_key(
            key,
            len(_ACTIONS) if self._actions else len(self._rows),
            row_index=event.row_index if isinstance(event, KeyEvent) else None,
            extra_up=("k",),
            extra_down=("j",),
        )
        return SheetStep(effect=self.initial_effect() if moved and not self._actions else None)


async def run_llamacpp_model_picker_async(
    models: tuple[LlamaCppModelListing, ...],
    runtime_context_loader: _ContextLoader | None = None,
    *,
    mode: LlamaCppPickerMode = "launch",
) -> LlamaCppModelPickerResult | None:
    """Run the interactive llama.cpp model picker."""
    from fast_agent.ui.live.standalone import run_standalone_sheet

    return await run_standalone_sheet(
        LlamaCppModelPickerSheet(models, runtime_context_loader, mode=mode)
    )
