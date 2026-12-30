from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from fast_agent.cli.commands.model import ModelCommandIO, _model_reference_command_io
from fast_agent.commands.results import CommandMessage
from fast_agent.config import Settings
from fast_agent.core.exceptions import ProviderKeyError
from fast_agent.llm.model_reference_diagnostics import ModelReferenceSetupItem
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.model_picker import ModelPickerResult
from fast_agent.ui.model_picker_common import (
    ProviderActivation,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_model_setup_preserves_literal_diagnostics(capsys) -> None:
    io = ModelCommandIO(config_payload={})
    await io.emit(CommandMessage(title="Setup", text="Missing key [project]", channel="warning"))
    output = capsys.readouterr().out
    assert "Setup" in output and "Missing key [project]" in output


@pytest.mark.asyncio
async def test_model_activation_reports_provider_key_error(monkeypatch, capsys) -> None:
    from fast_agent.cli.runtime.model_bootstrap import activate_picker_selection

    def fail_login() -> None:
        raise ProviderKeyError("Codex OAuth failed", "no token")

    monkeypatch.setattr("fast_agent.ui.console.ensure_blocking_console", lambda: None)
    monkeypatch.setattr(
        "fast_agent.llm.provider.openai.codex_oauth.get_codex_token_status",
        lambda: {"present": False},
    )
    monkeypatch.setattr("fast_agent.llm.provider.openai.codex_oauth.login_codex_oauth", fail_login)

    assert not await activate_picker_selection(ProviderActivation(Provider.CODEX_RESPONSES), {})
    assert "Codex OAuth failed: no token" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_prompt_model_selection_preserves_overlay_token_when_resolved_model_is_present(
    monkeypatch,
) -> None:
    io = ModelCommandIO(config_payload={})

    picker_result = ModelPickerResult(
        provider="overlays",
        selected_model="haikutiny",
        activation_action=None,
    )

    async def fake_run_model_picker_async(**kwargs):
        del kwargs
        return picker_result

    monkeypatch.setattr(
        "fast_agent.cli.commands.model.run_model_picker_async",
        fake_run_model_picker_async,
    )

    selected = await io.prompt_model_selection(initial_provider="overlays")

    assert selected == "haikutiny"


@pytest.mark.asyncio
async def test_prompt_model_selection_passes_resolved_start_path(
    monkeypatch, tmp_path: Path
) -> None:
    project_root = tmp_path / "project"
    settings = Settings(home=str(project_root / ".fast-agent"))
    io = _model_reference_command_io(settings=settings, start_path=project_root)
    captured_kwargs: dict[str, object] = {}

    async def fake_run_model_picker_async(**kwargs):
        captured_kwargs.update(kwargs)
        return ModelPickerResult(
            provider="overlays",
            selected_model="haikutiny",
            activation_action=None,
        )

    monkeypatch.setattr(
        "fast_agent.cli.commands.model.run_model_picker_async",
        fake_run_model_picker_async,
    )

    selected = await io.prompt_model_selection(initial_provider="overlays")

    assert selected == "haikutiny"
    assert captured_kwargs["start_path"] == project_root


@pytest.mark.asyncio
async def test_pick_model_reference_token_returns_picker_token(monkeypatch) -> None:
    io = ModelCommandIO(config_payload={})

    async def fake_run_model_reference_picker_async(items):
        del items
        return SimpleNamespace(action="select", token="$system.fast")

    monkeypatch.setattr(
        "fast_agent.cli.commands.model.run_model_reference_picker_async",
        fake_run_model_reference_picker_async,
    )

    selected = await io.pick_model_reference_token(
        items=(
            ModelReferenceSetupItem(
                token="$system.fast",
                priority="recommended",
                status="missing",
                current_value=None,
                summary="Fast alias",
                references=("main",),
            ),
        )
    )

    assert selected == "$system.fast"


@pytest.mark.asyncio
async def test_pick_model_reference_token_normalizes_custom_entry(monkeypatch) -> None:
    io = ModelCommandIO(config_payload={})

    async def fake_run_model_reference_picker_async(items):
        del items
        return SimpleNamespace(action="custom", token=None)

    async def fake_prompt_text(prompt: str, *, default=None, allow_empty=True):
        del prompt, default, allow_empty
        return "system.fast"

    monkeypatch.setattr(
        "fast_agent.cli.commands.model.run_model_reference_picker_async",
        fake_run_model_reference_picker_async,
    )
    monkeypatch.setattr(io, "prompt_text", fake_prompt_text)

    selected = await io.pick_model_reference_token(
        items=(
            ModelReferenceSetupItem(
                token="$system.fast",
                priority="recommended",
                status="missing",
                current_value=None,
                summary="Fast alias",
                references=("main",),
            ),
        )
    )

    assert selected == "$system.fast"
