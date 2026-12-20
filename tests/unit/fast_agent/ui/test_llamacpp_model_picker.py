from __future__ import annotations

import asyncio
import io
from typing import Any, cast

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.keys import Keys
from prompt_toolkit.output.vt100 import Vt100_Output

from fast_agent.llm.llamacpp_discovery import LlamaCppModelListing
from fast_agent.ui.llamacpp_model_picker import (
    LlamaCppModelPickerContext,
    LlamaCppModelPickerResult,
    _LlamaCppModelPicker,
)


def _enter_binding(picker: _LlamaCppModelPicker):
    return next(
        binding
        for binding in picker._create_key_bindings().bindings
        if binding.keys == (Keys.ControlM,)
    )


def test_llamacpp_picker_enter_on_actions_returns_selected_action_and_model() -> None:
    class _FakeApp:
        def __init__(self) -> None:
            self.result = None

        def exit(self, *, result) -> None:
            self.result = result

    class _FakeEvent:
        def __init__(self, app: _FakeApp) -> None:
            self.app = app

    picker = _LlamaCppModelPicker(
        (
            LlamaCppModelListing(
                model_id="unsloth/Qwen3.5-9B-GGUF",
                owned_by="llamacpp",
                training_context_window=262144,
            ),
            LlamaCppModelListing(
                model_id="meta-llama/Llama-3.2-3B-Instruct",
                owned_by="llamacpp",
                training_context_window=131072,
            ),
        )
    )
    picker.state.model_index = 1
    picker.state.action_index = 1
    picker.state.focus = "actions"

    enter_binding = _enter_binding(picker)

    app = _FakeApp()
    cast("Any", enter_binding.handler)(_FakeEvent(app))

    assert app.result is not None
    assert app.result.action == "start_now_with_shell"
    assert app.result.model_id == "meta-llama/Llama-3.2-3B-Instruct"


def test_llamacpp_picker_enter_on_models_switches_focus_to_actions() -> None:
    class _FakeApp:
        def exit(self, *, result) -> None:
            del result
            raise AssertionError("Enter on the model list should not exit immediately")

    class _FakeEvent:
        def __init__(self, app: _FakeApp) -> None:
            self.app = app

    picker = _LlamaCppModelPicker(
        (
            LlamaCppModelListing(
                model_id="unsloth/Qwen3.5-9B-GGUF",
                owned_by="llamacpp",
                training_context_window=262144,
            ),
        )
    )
    picker.state.focus = "models"

    enter_binding = _enter_binding(picker)

    cast("Any", enter_binding.handler)(_FakeEvent(_FakeApp()))

    assert picker.state.focus == "actions"


def test_llamacpp_picker_details_include_start_now_and_generate_overlay_hints() -> None:
    picker = _LlamaCppModelPicker(
        (
            LlamaCppModelListing(
                model_id="unsloth/Qwen3.5-9B-GGUF",
                owned_by="llamacpp",
                training_context_window=262144,
            ),
        )
    )

    rendered = "".join(fragment[1] for fragment in picker._render_details())

    assert "selected action: Start now" in rendered
    assert "context: training: 262144 / runtime: not loaded" in rendered
    assert "Import writes a reusable overlay for this model." in rendered
    assert "Enter on models = choose action" in rendered


def test_llamacpp_picker_hides_model_cursor_when_actions_are_focused() -> None:
    picker = _LlamaCppModelPicker(
        (
            LlamaCppModelListing(
                model_id="unsloth/Qwen3.5-9B-GGUF",
                owned_by="llamacpp",
                training_context_window=262144,
            ),
        )
    )
    picker.state.focus = "actions"

    rendered_models = "".join(fragment[1] for fragment in picker._render_models())
    rendered_actions = "".join(fragment[1] for fragment in picker._render_actions())

    assert "❯" not in rendered_models
    assert "❯ Start now" in rendered_actions


def test_llamacpp_picker_formats_model_rows_as_name_only() -> None:
    model = LlamaCppModelListing(
        model_id="meta-llama/Llama-3.2-3B-Instruct",
        owned_by="llamacpp",
        training_context_window=131072,
    )

    row = _LlamaCppModelPicker._model_row_label(model, width=60)

    assert len(row) <= 60
    assert "meta-llama/Llama-3.2-3B-Instruct" in row
    assert "llamacpp" not in row


@pytest.mark.parametrize(
    ("width", "context_text"),
    [
        (100, "context: training: 131072 / runtime: not loaded / configured: 32768"),
        (40, "Ctx: cfg 32768 / 131072"),
    ],
)
def test_llamacpp_picker_labels_configured_context_separately(
    monkeypatch: pytest.MonkeyPatch, width: int, context_text: str
) -> None:
    picker = _LlamaCppModelPicker(
        (
            LlamaCppModelListing(
                model_id="unloaded-model",
                owned_by="llamacpp",
                training_context_window=131072,
                configured_context_window=32768,
                status="unloaded",
            ),
        ),
    )
    monkeypatch.setattr(picker, "_terminal_cols", lambda: width)

    rendered = "".join(fragment[1] for fragment in picker._render_details())
    assert context_text in rendered


@pytest.mark.asyncio
async def test_llamacpp_picker_lazy_loads_runtime_context() -> None:
    async def _load_runtime_context(model_id: str) -> int | None:
        assert model_id == "unsloth/Qwen3.5-9B-GGUF"
        return 75264

    picker = _LlamaCppModelPicker(
        (
            LlamaCppModelListing(
                model_id="unsloth/Qwen3.5-9B-GGUF",
                owned_by="llamacpp",
                training_context_window=262144,
            ),
        ),
        runtime_context_loader=_load_runtime_context,
    )

    picker._ensure_runtime_context_loading()
    await asyncio.sleep(0)

    rendered = "".join(fragment[1] for fragment in picker._render_details())

    assert "context: training: 262144 / runtime: 75264" in rendered


@pytest.mark.asyncio
async def test_llamacpp_picker_lazy_load_can_upgrade_training_context() -> None:
    async def _load_runtime_context(model_id: str) -> LlamaCppModelPickerContext:
        assert model_id == "unsloth/Qwen3.5-9B-GGUF"
        return LlamaCppModelPickerContext(
            runtime_context_window=75264,
            training_context_window=262144,
        )

    picker = _LlamaCppModelPicker(
        (
            LlamaCppModelListing(
                model_id="unsloth/Qwen3.5-9B-GGUF",
                owned_by="llamacpp",
                training_context_window=None,
            ),
        ),
        runtime_context_loader=_load_runtime_context,
    )

    picker._ensure_runtime_context_loading()
    await asyncio.sleep(0)

    rendered = "".join(fragment[1] for fragment in picker._render_details())

    assert "context: training: 262144 / runtime: 75264" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize(("cols", "rows"), [(40, 14), (40, 18), (32, 16), (60, 16), (100, 24)])
async def test_llamacpp_picker_renders_and_selects_at_terminal_size(cols: int, rows: int) -> None:
    stdout = io.StringIO()
    output = Vt100_Output(stdout, lambda: Size(rows=rows, columns=cols), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        picker = _LlamaCppModelPicker(
            (
                LlamaCppModelListing(
                    model_id="example/model", owned_by="llamacpp", training_context_window=None
                ),
            )
        )
        panes: list[tuple[bool, bool]] = []

        def capture_and_advance() -> None:
            if picker.app.is_done:
                return
            visible = picker.app.layout.visible_windows
            panes.append((picker.model_window in visible, picker.action_window in visible))
            pipe.send_text("\r")

        picker.app.after_render += lambda _: capture_and_advance()
        result = await asyncio.wait_for(picker.run_async(), timeout=5)

    assert result == LlamaCppModelPickerResult(action="start_now", model_id="example/model")
    assert "Window too small" not in stdout.getvalue()
    assert "example/model" in stdout.getvalue()
    assert "Actions" in stdout.getvalue()
    assert panes[0] == (True, cols >= 72)
    assert panes[-1] == (cols >= 72, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("cols", "rows"), [(40, 16), (100, 24)])
async def test_llamacpp_picker_actions_render_separate_lines_and_select_second_action(
    cols: int, rows: int
) -> None:
    stdout = io.StringIO()
    output = Vt100_Output(stdout, lambda: Size(rows=rows, columns=cols), enable_cpr=False)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        picker = _LlamaCppModelPicker(
            (
                LlamaCppModelListing(
                    model_id="example/model", owned_by="llamacpp", training_context_window=None
                ),
            )
        )
        action_text = "".join(fragment[1] for fragment in picker._render_actions())
        assert "\\n" not in action_text
        assert len(action_text.splitlines()) == len(picker.action_options)
        details_text = "".join(fragment[1] for fragment in picker._render_details())
        assert "\\n" not in details_text

        steps = ["\r", "\x1b[B", "\r"]

        def advance() -> None:
            if picker.app.is_done or not steps:
                return
            pipe.send_text(steps.pop(0))

        picker.app.after_render += lambda _: advance()
        result = await asyncio.wait_for(picker.run_async(), timeout=5)

    assert result == LlamaCppModelPickerResult(
        action="start_now_with_shell", model_id="example/model"
    )
    assert "\\n" not in stdout.getvalue()
