from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from prompt_toolkit.application import Application
from prompt_toolkit.data_structures import Point
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, VSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.margins import ScrollbarMargin
from prompt_toolkit.widgets import Frame

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from prompt_toolkit.formatted_text import StyleAndTextTuples

    from fast_agent.llm.llamacpp_discovery import LlamaCppModelListing
    from fast_agent.ui.model_picker_common import ModelAvailability

from fast_agent.ui.picker_theme import build_picker_style
from fast_agent.ui.single_list_picker_layout import picker_terminal_size, truncate_picker_text

type LlamaCppPickerAction = Literal[
    "start_now",
    "start_now_with_shell",
    "generate_overlay",
]


@dataclass(frozen=True)
class LlamaCppModelPickerResult:
    action: LlamaCppPickerAction
    model_id: str


@dataclass(frozen=True)
class LlamaCppModelPickerContext:
    runtime_context_window: int | None
    training_context_window: int | None = None


@dataclass(frozen=True)
class _PickerActionOption:
    key: LlamaCppPickerAction
    label: str
    summary: str


@dataclass
class _LlamaCppPickerState:
    model_index: int = 0
    action_index: int = 0
    focus: Literal["models", "actions"] = "models"


class _LlamaCppModelPicker:
    LIST_VISIBLE_ROWS = 10
    ACTION_PANEL_WIDTH = 28
    _LAUNCH_ACTION_OPTIONS: tuple[_PickerActionOption, ...] = (
        _PickerActionOption(
            key="start_now",
            label="Start now ",
            summary="Write the overlay and immediately launch fast-agent go.",
        ),
        _PickerActionOption(
            key="start_now_with_shell",
            label="Start now (with shell) ",
            summary="Write the overlay and immediately launch fast-agent go -x.",
        ),
        _PickerActionOption(
            key="generate_overlay",
            label="Write overlay only ",
            summary="Write a reusable overlay and return to the shell.",
        ),
    )

    def __init__(
        self,
        models: tuple[LlamaCppModelListing, ...],
        runtime_context_loader: Callable[[str], Awaitable[LlamaCppModelPickerContext | int | None]]
        | None = None,
    ) -> None:
        if not models:
            raise ValueError("The llama.cpp model picker requires at least one model.")

        self.models = models
        self._runtime_context_loader = runtime_context_loader
        self._runtime_context_by_model: dict[str, int | None] = {}
        self._training_context_by_model: dict[str, int | None] = {}
        self._runtime_context_loaded: set[str] = set()
        self._runtime_context_loading: set[str] = set()
        self._runtime_context_errors: set[str] = set()
        self._runtime_context_tasks: set[asyncio.Task[None]] = set()
        self.state = _LlamaCppPickerState()
        self.model_control = FormattedTextControl(
            self._render_models,
            focusable=True,
            show_cursor=False,
            get_cursor_position=self._model_cursor_position,
        )
        self.action_control = FormattedTextControl(
            self._render_actions,
            focusable=True,
            show_cursor=False,
            get_cursor_position=self._action_cursor_position,
        )
        self.details_control = FormattedTextControl(self._render_details)

        self.model_window = Window(
            self.model_control,
            wrap_lines=False,
            height=self._list_height,
            dont_extend_height=True,
            ignore_content_width=True,
            always_hide_cursor=True,
            right_margins=[ScrollbarMargin(display_arrows=False)],
        )
        self.action_window = Window(
            self.action_control,
            wrap_lines=False,
            height=self._list_height,
            dont_extend_height=True,
            ignore_content_width=True,
            always_hide_cursor=True,
        )
        details_window = Window(
            self.details_control,
            height=self._details_height,
            dont_extend_height=True,
        )
        wide = Condition(lambda: not self._is_narrow())
        models_focused = Condition(self._models_focused)
        columns = VSplit(
            [
                ConditionalContainer(
                    Frame(self.model_window, title=self._model_frame_title),
                    wide | models_focused,
                ),
                ConditionalContainer(Window(width=1), wide),
                ConditionalContainer(
                    Frame(self.action_window, title="Actions", width=self._action_frame_width),
                    wide | ~models_focused,
                ),
            ]
        )
        body = HSplit(
            [
                columns,
                Window(height=Dimension(preferred=1, max=1), char="─", style="class:muted"),
                details_window,
            ]
        )
        self.app = Application(
            layout=Layout(body, focused_element=self.model_window),
            key_bindings=self._create_key_bindings(),
            style=build_picker_style(),
            full_screen=False,
            mouse_support=False,
            erase_when_done=True,
        )

    @property
    def current_model(self) -> LlamaCppModelListing:
        return self.models[self.state.model_index]

    @property
    def current_action(self) -> _PickerActionOption:
        return self.action_options[self.state.action_index]

    @property
    def action_options(self) -> tuple[_PickerActionOption, ...]:
        return self._LAUNCH_ACTION_OPTIONS

    def _terminal_cols(self) -> int:
        return picker_terminal_size().columns

    def _is_narrow(self) -> bool:
        return self._terminal_cols() < 72

    def _details_height(self) -> Dimension:
        # Leave room for the frame, separator, and up to three list rows.
        rows = min(4 if self._is_narrow() else 7, max(0, picker_terminal_size().rows - 6))
        return Dimension(preferred=rows, max=rows)

    def _list_height(self) -> Dimension:
        available = picker_terminal_size().rows - 3 - self._details_height().preferred
        rows = min(self.LIST_VISIBLE_ROWS, max(1, available))
        return Dimension(preferred=rows, max=rows)

    def _action_frame_width(self) -> Dimension:
        return Dimension() if self._is_narrow() else Dimension.exact(self.ACTION_PANEL_WIDTH)

    def _model_frame_title(self) -> str:
        return truncate_picker_text("Discovered llama.cpp models", self._terminal_cols() - 6)

    def _model_cursor_position(self) -> Point | None:
        return Point(x=0, y=self.state.model_index)

    def _action_cursor_position(self) -> Point | None:
        return Point(x=0, y=self.state.action_index)

    def _move_models(self, delta: int) -> None:
        self.state.model_index = (self.state.model_index + delta) % len(self.models)
        self._ensure_runtime_context_loading()

    def _move_actions(self, delta: int) -> None:
        self.state.action_index = (self.state.action_index + delta) % len(self.action_options)

    def _row_style(
        self,
        *,
        selected: bool,
        availability: "ModelAvailability",
    ) -> str:
        parts: list[str] = []
        if selected:
            parts.append("class:selected")
        parts.append(f"class:{availability}")
        return " ".join(parts)

    def _focus_models(self) -> None:
        self.state.focus = "models"
        self.app.layout.focus(self.model_window)
        self._ensure_runtime_context_loading()

    def _focus_actions(self) -> None:
        self.state.focus = "actions"
        self.app.layout.focus(self.action_window)

    def _models_focused(self) -> bool:
        return self.state.focus == "models"

    def _model_panel_width(self) -> int:
        cols = self._terminal_cols()
        frame_width = cols if self._is_narrow() else cols - self.ACTION_PANEL_WIDTH - 1
        return frame_width - 5  # Frame borders, scrollbar, and cursor.

    @staticmethod
    def _training_context_label(training_context_window: int | None) -> str:
        if training_context_window is None:
            return "train ?"
        return f"train {training_context_window}"

    def _training_context_for_model(self, model: "LlamaCppModelListing") -> int | None:
        if model.model_id in self._training_context_by_model:
            return self._training_context_by_model[model.model_id]
        return model.training_context_window

    def _runtime_context_label(self, model: "LlamaCppModelListing") -> str:
        model_id = model.model_id
        runtime_context = (
            self._runtime_context_by_model.get(model_id) or model.runtime_context_window
        )
        if runtime_context is not None:
            return str(runtime_context)
        if model_id in self._runtime_context_errors:
            return "unavailable"
        if model_id in self._runtime_context_loading:
            return "loading..."
        if model_id not in self._runtime_context_loaded:
            return "not loaded"
        return "?"

    def _ensure_runtime_context_loading(self) -> None:
        model_id = self.current_model.model_id
        if self._runtime_context_loader is None:
            return
        if model_id in self._runtime_context_loaded or model_id in self._runtime_context_loading:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return

        self._runtime_context_loading.add(model_id)
        task = asyncio.create_task(self._load_runtime_context(model_id))
        self._runtime_context_tasks.add(task)
        task.add_done_callback(self._runtime_context_tasks.discard)

    async def _load_runtime_context(self, model_id: str) -> None:
        try:
            assert self._runtime_context_loader is not None
            loaded_context = await self._runtime_context_loader(model_id)
            if isinstance(loaded_context, LlamaCppModelPickerContext):
                self._runtime_context_by_model[model_id] = loaded_context.runtime_context_window
                if loaded_context.training_context_window is not None:
                    self._training_context_by_model[model_id] = (
                        loaded_context.training_context_window
                    )
            else:
                self._runtime_context_by_model[model_id] = loaded_context
            self._runtime_context_loaded.add(model_id)
            self._runtime_context_errors.discard(model_id)
        except Exception:
            self._runtime_context_errors.add(model_id)
        finally:
            self._runtime_context_loading.discard(model_id)
            with suppress(Exception):
                self.app.invalidate()

    @staticmethod
    def _model_row_label(
        model: LlamaCppModelListing,
        *,
        width: int,
    ) -> str:
        label = model.model_id
        if model.status == "loaded":
            label = f"{label} [loaded]"
        elif model.status == "unloaded":
            label = f"{label} [unloaded]"
        elif model.status == "loading":
            label = f"{label} [loading]"
        return truncate_picker_text(label, width)

    def _create_key_bindings(self) -> KeyBindings:
        kb = KeyBindings()

        @kb.add("up")
        @kb.add("k")
        def _go_up(event) -> None:
            self._go_up(event)

        @kb.add("down")
        @kb.add("j")
        def _go_down(event) -> None:
            self._go_down(event)

        @kb.add("left")
        @kb.add("h")
        def _go_left(event) -> None:
            self._go_left(event)

        @kb.add("right")
        @kb.add("l")
        @kb.add("tab")
        def _go_right(event) -> None:
            self._go_right(event)

        @kb.add("s-tab")
        def _go_back(event) -> None:
            self._go_back(event)

        @kb.add("enter")
        def _accept(event) -> None:
            self._accept(event)

        @kb.add("escape")
        @kb.add("q")
        @kb.add("c-c")
        def _cancel(event) -> None:
            self._cancel(event)

        return kb

    def _go_up(self, event) -> None:
        del event
        if self._models_focused():
            self._move_models(-1)
        else:
            self._move_actions(-1)

    def _go_down(self, event) -> None:
        del event
        if self._models_focused():
            self._move_models(1)
        else:
            self._move_actions(1)

    def _go_left(self, event) -> None:
        del event
        self._focus_models()

    def _go_right(self, event) -> None:
        del event
        self._focus_actions()

    def _go_back(self, event) -> None:
        del event
        self._focus_models()

    def _accept(self, event) -> None:
        if self._models_focused():
            self._focus_actions()
            return
        event.app.exit(
            result=LlamaCppModelPickerResult(
                action=self.current_action.key,
                model_id=self.current_model.model_id,
            )
        )

    def _cancel(self, event) -> None:
        event.app.exit(result=None)

    def _render_models(self) -> StyleAndTextTuples:
        panel_width = self._model_panel_width()
        fragments: StyleAndTextTuples = []
        for index, model in enumerate(self.models):
            selected = index == self.state.model_index
            style = self._row_style(
                selected=selected,
                availability="active",
            )
            cursor = "❯ " if selected and self._models_focused() else "  "
            fragments.append(
                (
                    style,
                    f"{cursor}{self._model_row_label(model, width=panel_width)}\n",
                )
            )
        return fragments

    def _render_actions(self) -> StyleAndTextTuples:
        fragments: StyleAndTextTuples = []
        for index, action in enumerate(self.action_options):
            selected = index == self.state.action_index
            style = self._row_style(
                selected=selected,
                availability="active",
            )
            cursor = "❯ " if selected and not self._models_focused() else "  "
            frame_width = self._terminal_cols() if self._is_narrow() else self.ACTION_PANEL_WIDTH
            label = truncate_picker_text(action.label, frame_width - 4)
            fragments.append((style, f"{cursor}{label}\n"))
        return fragments

    def _render_details(self) -> StyleAndTextTuples:
        model = self.current_model
        action = self.current_action
        training_context = self._training_context_label(
            self._training_context_for_model(model)
        ).replace(
            "train ",
            "",
        )
        runtime_context = self._runtime_context_label(model)
        configured_context = model.configured_context_window
        if self._is_narrow():
            width = self._terminal_cols()
            context_line = f"Ctx: {training_context} / {runtime_context}"
            if configured_context is not None:
                context_line = (
                    f"Ctx: cfg {configured_context} / {training_context} / {runtime_context}"
                )
            keys = (
                "Enter action · Esc quit"
                if self._models_focused()
                else "Enter run · ← back · Esc quit"
            )
            return [
                ("", truncate_picker_text(model.model_id, width) + "\n"),
                (
                    "class:focus",
                    truncate_picker_text(context_line, width) + "\n",
                ),
                ("class:muted", truncate_picker_text(action.label.rstrip(), width) + "\n"),
                ("class:muted", truncate_picker_text(keys, width)),
            ]
        focus_hint = "models" if self._models_focused() else "actions"
        context_line = f"context: training: {training_context} / runtime: {runtime_context}"
        if configured_context is not None:
            context_line += f" / configured: {configured_context}"
        return [
            ("", f"{model.model_id}\n"),
            ("class:focus", f"{context_line}\n"),
            ("class:muted", f"selected action: {action.label} — {action.summary}\n"),
            ("class:muted", "Import writes a reusable overlay for this model.\n"),
            (
                "class:muted",
                f"Focus: {focus_hint}. Left/right or Tab switches panes.\n",
            ),
            (
                "class:muted",
                "Enter on models = choose action • Enter on actions = continue • Esc/Ctrl+C = cancel",
            ),
        ]

    async def run_async(self) -> LlamaCppModelPickerResult | None:
        self._ensure_runtime_context_loading()
        try:
            result = await self.app.run_async()
        finally:
            for task in tuple(self._runtime_context_tasks):
                task.cancel()
            if self._runtime_context_tasks:
                await asyncio.gather(*self._runtime_context_tasks, return_exceptions=True)
            self._runtime_context_tasks.clear()
        if result is None:
            return None
        if isinstance(result, LlamaCppModelPickerResult):
            return result
        return None


async def run_llamacpp_model_picker_async(
    models: tuple[LlamaCppModelListing, ...],
    runtime_context_loader: Callable[[str], Awaitable[LlamaCppModelPickerContext | int | None]]
    | None = None,
) -> LlamaCppModelPickerResult | None:
    """Run the interactive llama.cpp model picker."""

    picker = _LlamaCppModelPicker(models, runtime_context_loader=runtime_context_loader)
    return await picker.run_async()
