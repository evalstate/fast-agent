"""Selection contracts across compact and wide standalone model pickers."""

from __future__ import annotations

import types

import pytest

from fast_agent.commands.context import ModelReferenceSelection
from fast_agent.llm.model_selection import CatalogModelEntry
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, TextEvent, layout_frame
from fast_agent.ui.model_picker import StandaloneModelPicker
from fast_agent.ui.model_picker_common import (
    ModelPickerSnapshot,
    ProviderActivation,
    ProviderOption,
    build_snapshot,
    model_options_for_provider,
    provider_activation_action,
)
from fast_agent.ui.model_picker_state import (
    ModelPickerController,
    ModelPickerResult,
    provider_availability,
    provider_display_name,
)


def _snapshot_with_single_provider(
    *,
    provider: Provider | None,
    active: bool,
    curated_entries: tuple[CatalogModelEntry, ...],
    key: str | None = None,
    display_name: str | None = None,
    overlay_group: bool = False,
) -> ModelPickerSnapshot:
    return ModelPickerSnapshot(
        providers=(
            ProviderOption(
                provider=provider,
                active=active,
                curated_entries=curated_entries,
                key=key,
                display_name=display_name,
                overlay_group=overlay_group,
            ),
        ),
        config_payload={},
    )


def _screen(sheet: StandaloneModelPicker, cols: int = 116, rows: int = 25) -> str:
    sheet.set_viewport(cols, rows)
    lines = layout_frame(sheet.frame(), cols, rows)
    assert len(lines) <= rows
    assert all(line.cell_len <= cols for line, _ in lines)
    return "\n".join(line.plain for line, _ in lines)


def test_inline_picker_distinguishes_openai_endpoints() -> None:
    controller = ModelPickerController.from_config(
        config_payload={"openai": {"api_key": "test-only"}}, defer_oauth=True
    )
    sheet = StandaloneModelPicker(controller)
    screen = _screen(sheet)
    assert screen.index("OpenAI ") < screen.index("OpenAI (Legacy)")
    assert controller.select_tab("responses")
    assert "responses." in _screen(sheet)
    assert controller.select_tab("openai")
    assert "openai." in _screen(sheet)


def test_provider_display_name_uses_overlays_label_for_overlay_group() -> None:
    option = ProviderOption(
        provider=None,
        active=True,
        curated_entries=(
            CatalogModelEntry(
                alias="qwen-local",
                model="openresponses.unsloth/Qwen3.5-9B-GGUF",
                local=True,
            ),
        ),
        key="overlays",
        display_name="Overlays",
        overlay_group=True,
    )

    assert provider_display_name(option) == "Overlays"


def test_codex_inactive_provider_uses_activation_option() -> None:
    snapshot = _snapshot_with_single_provider(
        provider=Provider.CODEX_RESPONSES,
        active=False,
        curated_entries=(CatalogModelEntry(alias="codexplan", model="codexresponses.o4-mini"),),
    )

    activation = ProviderActivation(Provider.CODEX_RESPONSES)
    assert provider_activation_action(snapshot, Provider.CODEX_RESPONSES) == activation

    options = model_options_for_provider(
        snapshot,
        Provider.CODEX_RESPONSES,
        source="curated",
    )

    assert len(options) == 1
    assert options[0].spec == "codexresponses.o4-mini"
    assert options[0].preset_token == "codexplan"
    assert options[0].activation_action == activation


@pytest.mark.parametrize("provider", [Provider.CODEX_RESPONSES, Provider.XAI])
def test_sign_in_preserves_the_selection_for_activation(provider: Provider) -> None:
    model = "xai.grok-4.7" if provider == Provider.XAI else "codexresponses.gpt-5.4"
    snapshot = _snapshot_with_single_provider(
        provider=provider,
        active=False,
        curated_entries=(CatalogModelEntry(alias="plan", model=model),),
    )
    controller = ModelPickerController(snapshot)
    sheet = StandaloneModelPicker(controller)
    assert controller.select_tab("not-ready")
    assert "sign in" in _screen(sheet).lower()
    selected = sheet.handle(KeyEvent("enter"))
    assert selected and selected.done and isinstance(selected.result, ModelPickerResult)
    assert selected.result.selected_model == model
    assert selected.result.activation_action == ProviderActivation(provider)
    assert selected.result.resolved_model is None


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize(
    ("provider", "alias", "model"),
    [
        (Provider.GOOGLE_VERTEX, "neon", "gemini-4-neon"),
        (Provider.ANTHROPIC_VERTEX, "sonnet", "claude-sonnet-5-6"),
    ],
)
def test_vertex_picker_only_suggests_setup_when_unavailable(
    active: bool, provider: Provider, alias: str, model: str
) -> None:
    provider_key = provider.config_name
    snapshot = _snapshot_with_single_provider(
        provider=provider,
        active=active,
        curated_entries=(
            CatalogModelEntry(alias=f"{provider_key}.{alias}", model=f"{provider_key}.{model}"),
        ),
    )
    controller = ModelPickerController(snapshot)
    sheet = StandaloneModelPicker(controller)
    assert controller.select_tab(provider_key)
    details = _screen(sheet, 120, 32)
    assert (f"fast-agent model doctor --provider {provider_key}" in details) is not active
    if active:
        assert "model access not checked" in details


@pytest.mark.parametrize(
    ("cols", "rows"), [(40, 10), (40, 14), (40, 18), (32, 16), (60, 16), (100, 10), (100, 24)]
)
def test_filter_scroll_and_select_saved_model(cols: int, rows: int) -> None:
    snapshot = _snapshot_with_single_provider(
        provider=None,
        active=True,
        curated_entries=tuple(
            CatalogModelEntry(alias=f"qwen-{i:02}", model=f"llamacpp.qwen-{i:02}", local=True)
            for i in range(35)
        ),
        key="overlays",
        display_name="Overlays",
        overlay_group=True,
    )
    controller = ModelPickerController(snapshot)
    sheet = StandaloneModelPicker(
        controller, purpose="setup", reference=ModelReferenceSelection("$team.writer")
    )
    assert "$team.writer" in _screen(sheet, cols, rows)
    sheet.handle(TextEvent("q"))
    sheet.handle(TextEvent("wen"))
    assert sheet.frame().query == "qwen"
    sheet.handle(KeyEvent("pagedown"))
    sheet.handle(KeyEvent("pagedown"))
    assert "qwen-16" in _screen(sheet, cols, rows)
    assert "qwen-00" not in _screen(sheet, cols, rows)
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.done and isinstance(step.result, ModelPickerResult)
    assert step.result.selected_model == step.result.resolved_model == "qwen-16"


@pytest.mark.parametrize("cols", [32, 42, 96])
def test_model_and_reasoning_remain_readable_when_changing_scope(cols: int) -> None:
    spec = "responses.gpt-6.3-astra?reasoning=medium"
    controller = ModelPickerController(
        _snapshot_with_single_provider(
            provider=Provider.RESPONSES,
            active=True,
            curated_entries=(CatalogModelEntry(alias="astra", model=spec),),
        )
    )
    sheet = StandaloneModelPicker(controller)
    screen = _screen(sheet, cols, 16)
    assert "responses.gpt-6.3-astra" in screen and "?reasoning=medium" in screen
    assert "alt+a all" in screen
    sheet.handle(KeyEvent("ctrl_l"))
    assert "alt+a curated" in _screen(sheet, cols, 16)
    picked = sheet.handle(KeyEvent("enter"))
    assert picked and isinstance(picked.result, ModelPickerResult)
    assert picked.result.resolved_model == spec


def test_filter_clear_catalog_and_cancel_are_distinct_steps() -> None:
    controller = ModelPickerController.from_config(config_payload={}, defer_oauth=True)
    sheet = StandaloneModelPicker(controller)
    sheet.handle(TextEvent("codex"))
    assert sheet.frame().query == "codex" and controller.source == "curated"
    sheet.handle(KeyEvent("alt_a"))
    assert sheet.frame().query == "codex" and controller.source == "all"
    sheet.handle(KeyEvent("ctrl_l"))
    assert controller.source == "curated"
    clear = sheet.handle(KeyEvent("escape"))
    assert clear and not clear.done and sheet.frame().query == ""
    cancel = sheet.handle(KeyEvent("escape"))
    assert cancel and cancel.done and cancel.result is None


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [
        (Provider.OPENROUTER, "org/model"),
        (Provider.AZURE, "my-deployment"),
        (Provider.BEDROCK, "my-model"),
    ],
)
def test_provider_without_catalog_opens_exact_entry(provider: Provider, model_id: str) -> None:
    controller = ModelPickerController(
        _snapshot_with_single_provider(
            provider=provider,
            active=True,
            curated_entries=(),
        )
    )
    assert controller.select_tab(provider.config_name)
    sheet = StandaloneModelPicker(controller)
    assert "Enter model ID" in _screen(sheet)
    start = sheet.handle(KeyEvent("enter"))
    assert start and not start.done
    assert sheet.frame().query == f"{provider.config_name}."
    assert controller.selected_result() is None
    sheet.handle(TextEvent(model_id))
    picked = sheet.handle(KeyEvent("enter"))
    assert picked and picked.done and isinstance(picked.result, ModelPickerResult)
    assert picked.result.resolved_model == f"{provider.config_name}.{model_id}"


def test_dry_run_previews_without_connecting_saving_or_signing_in() -> None:
    controller = ModelPickerController(
        ModelPickerSnapshot(
            providers=(
                ProviderOption(
                    Provider.RESPONSES,
                    True,
                    (CatalogModelEntry(alias="mini", model="responses.gpt-5.4-mini"),),
                ),
                ProviderOption(
                    Provider.COPILOT,
                    False,
                    (CatalogModelEntry(alias="plan", model="copilot.claude-sonnet-5"),),
                ),
            ),
            config_payload={},
        )
    )
    sheet = StandaloneModelPicker(
        controller, purpose="setup", reference=ModelReferenceSelection("$system.fast", dry_run=True)
    )
    assert "Preview $system.fast" in _screen(sheet)
    for event in (KeyEvent("ctrl_s"), TextEvent("+"), PasteEvent("https://example.invalid/v1")):
        step = sheet.handle(event)
        assert step and not step.done and step.effect is None
        assert "Dry run" in _screen(sheet)
        assert sheet.models.mode == "browse"

    sheet.handle(KeyEvent("f3"))
    assert sheet.models.mode == "tune"
    assert "save as" not in _screen(sheet)
    sheet.handle(KeyEvent("ctrl_s"))
    assert sheet.models.mode == "tune"
    sheet.handle(KeyEvent("escape"))

    tab = sheet.handle(KeyEvent("tab"))
    assert tab and tab.effect is None and controller.active_tab.label == "My Models"
    assert "connect" not in _screen(sheet).lower()
    sheet.handle(KeyEvent("tab"))
    assert controller.active_tab.key == "not-ready"
    assert "sign-in required" in _screen(sheet)
    selected = sheet.handle(KeyEvent("enter"))
    assert selected and selected.done and isinstance(selected.result, ModelPickerResult)
    assert selected.result.resolved_model == "copilot.claude-sonnet-5"
    assert selected.result.activation_action is None


def test_snapshot_adds_anthropic_vertex_group_when_ready(monkeypatch) -> None:
    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.vertex_config.detect_google_adc",
        lambda: types.SimpleNamespace(
            available=True,
            project_id="proj",
            credentials=object(),
        ),
    )

    snapshot = build_snapshot(
        config_payload={
            "anthropic": {
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": "global",
                }
            }
        }
    )

    option = next(
        provider
        for provider in snapshot.providers
        if provider.option_key == Provider.ANTHROPIC_VERTEX.config_name
    )

    assert option.active is True
    assert option.provider is Provider.ANTHROPIC_VERTEX
    assert option.display_name is None
    assert all(entry.model.startswith("anthropic-vertex.") for entry in option.curated_entries)


def test_snapshot_disables_anthropic_vertex_group_when_adc_missing(monkeypatch) -> None:
    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.vertex_config.detect_google_adc",
        lambda: types.SimpleNamespace(
            available=False,
            project_id=None,
            error=RuntimeError("missing"),
            credentials=None,
        ),
    )

    snapshot = build_snapshot(
        config_payload={
            "anthropic": {
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": "global",
                }
            }
        }
    )

    option = next(
        provider
        for provider in snapshot.providers
        if provider.option_key == Provider.ANTHROPIC_VERTEX.config_name
    )

    assert option.active is False
    assert option.disabled_reason == "Google ADC not found"


def test_snapshot_shows_anthropic_vertex_group_without_configuration() -> None:
    snapshot = build_snapshot(config_payload={})

    option = next(
        provider
        for provider in snapshot.providers
        if provider.option_key == Provider.ANTHROPIC_VERTEX.config_name
    )

    assert option.active is False
    assert option.disabled_reason is None
    availability = provider_availability(snapshot, option)
    assert availability.label == "not configured"
    assert availability.style == "inactive"


def test_snapshot_adds_anthropic_vertex_group_for_env_only_setup(monkeypatch) -> None:
    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.vertex_config.detect_google_adc",
        lambda: types.SimpleNamespace(
            available=True,
            project_id="proj",
            credentials=object(),
        ),
    )
    monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "proj")

    snapshot = build_snapshot(config_payload={})

    option = next(
        provider
        for provider in snapshot.providers
        if provider.option_key == Provider.ANTHROPIC_VERTEX.config_name
    )

    assert option.active is True
    assert all(entry.model.startswith("anthropic-vertex.") for entry in option.curated_entries)
