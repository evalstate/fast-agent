from pathlib import Path

from fast_agent.llm.model_selection import CatalogModelEntry
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.model_picker_common import (
    LLAMACPP_PROVIDER_KEY,
    ModelPickerSnapshot,
    OverlayPickerAccess,
    ProviderCredentialSummary,
    ProviderOption,
)
from fast_agent.ui.model_picker_state import LocalLlamaCppModel, ModelPickerController


def _provider(
    provider: Provider, active: bool, *models: tuple[str, str], pending: bool = False
) -> ProviderOption:
    return ProviderOption(
        provider,
        active,
        tuple(CatalogModelEntry(alias=alias, model=spec) for alias, spec in models),
        oauth_pending=pending,
    )


def _snapshot(*options: ProviderOption) -> ModelPickerSnapshot:
    return ModelPickerSnapshot(options, {})


def test_bare_wire_id_does_not_move_current_chat_to_metered_provider() -> None:
    wire_id = "gpt-6.2-sol"
    controller = ModelPickerController(
        _snapshot(
            _provider(Provider.RESPONSES, True, ("sol", f"responses.{wire_id}")),
            _provider(Provider.CODEX_RESPONSES, True, ("sol", f"codexresponses.{wire_id}")),
        ),
        initial_provider="codexresponses",
        initial_model_spec=wire_id,
        default_model=wire_id,
        unified=True,
    )
    current = controller.selected_row()
    assert current and current.is_current and current.provider_key == "codexresponses"
    assert controller.selection_spec(current) == f"codexresponses.{wire_id}"
    assert not any(row.is_default for row in controller.visible_rows() if row != current)


def test_unified_ready_keeps_recent_order_exact_tuning_and_initial_cursor() -> None:
    tuned = "anthropic.claude-opus-5-5?reasoning=high"
    recent = "responses.gpt-5.6-sol?reasoning=medium"
    controller = ModelPickerController(
        _snapshot(
            _provider(Provider.ANTHROPIC, True, ("opus", "claude-opus-5-5")),
            _provider(Provider.RESPONSES, True, ("sol", "responses.gpt-5.6-sol")),
            _provider(Provider.GOOGLE, False, ("gemini", "google.gemini-2.5-pro")),
        ),
        initial_model_spec=tuned,
        recent_models=(recent, tuned, "anthropic.claude-opus-5-5", "google.gemini-2.5-pro"),
        unified=True,
    )

    assert controller.unified
    assert [tab.label for tab in controller.tabs[:3]] == ["Ready", "Not ready", "My Models"]
    assert all(tab.key != "recent" for tab in controller.tabs)
    assert controller.active_tab.key == "ready"
    assert [row.is_recent for row in controller.visible_rows()] == [True, True]
    assert [controller.selection_spec(row) for row in controller.visible_rows()] == [recent, tuned]
    result = controller.selected_result()
    assert result is not None and result.resolved_model == tuned

    controller.set_query("google")
    assert not controller.visible_rows()
    assert not controller.widened_all_providers
    assert controller.select_tab("not-ready")
    assert [row.provider_key for row in controller.visible_rows()] == ["google"]
    assert not controller.select_tab("connect")


def test_unified_provider_filter_is_qualified_and_ready_search_ranks_plan_first() -> None:
    controller = ModelPickerController(
        _snapshot(
            _provider(Provider.RESPONSES, True, ("sol", "responses.gpt-5.6-sol")),
            _provider(Provider.ANTHROPIC, True, ("opus", "claude-opus-5-5")),
            _provider(Provider.CODEX_RESPONSES, True, ("codexplan", "codexresponses.gpt-5.6-sol")),
        ),
        unified=True,
    )
    assert controller.visible_rows()[0].provider_key == "codexresponses"
    controller.end()
    controller.set_query("sol")
    assert controller.cursor == 0
    assert [row.provider_key for row in controller.visible_rows()] == [
        "codexresponses",
        "responses",
    ]
    controller.end()
    controller.backspace_query()
    assert controller.cursor == 0
    controller.end()
    controller.append_query("l")
    assert controller.cursor == 0

    assert controller.select_tab("anthropic")
    assert not controller.visible_rows()
    controller.clear_query()
    result = controller.selected_result()
    assert result is not None and result.resolved_model == "anthropic.claude-opus-5-5"


def test_unified_alias_remains_a_distinct_route_and_never_shadows_a_catalog_row() -> None:
    controller = ModelPickerController(
        _snapshot(
            ProviderOption(
                None,
                True,
                (
                    CatalogModelEntry(alias="local-opus", model="anthropic.claude-opus-5-5"),
                    CatalogModelEntry(alias="responses.gpt-5.6-sol", model="generic.other"),
                ),
                key="overlays",
                overlay_group=True,
            ),
            _provider(Provider.ANTHROPIC, True, ("opus", "claude-opus-5-5")),
            _provider(Provider.RESPONSES, True, ("sol", "responses.gpt-5.6-sol")),
        ),
        initial_model_spec="local-opus?reasoning=high",
        recent_models=("local-opus?reasoning=high",),
        unified=True,
    )
    assert controller.active_tab.key == "ready"
    row = controller.selected_row()
    assert row is not None and row.is_current and row.is_overlay
    assert controller.selection_spec(row) == "local-opus?reasoning=high"
    tuned = "local-opus?reasoning=low"
    controller.set_selection_spec(row, tuned)
    assert controller.display_spec(row) == tuned
    result = controller.selected_result()
    assert result is not None and result.resolved_model == tuned
    assert any(row.provider_key == "anthropic" for row in controller.visible_rows())

    assert controller.select_tab("responses")
    assert not controller.visible_rows()
    assert controller.select_tab("overlays")
    assert all(row.is_overlay for row in controller.visible_rows())
    matched = next(
        row for row in controller.visible_rows() if row.option.preset_token == "local-opus"
    )
    assert controller.selection_spec(matched) == tuned


def test_unified_overlay_status_filters_ready_but_keeps_all_aliases_in_overlays() -> None:
    snapshot = ModelPickerSnapshot(
        (
            ProviderOption(
                None,
                True,
                (
                    CatalogModelEntry(alias="missing", model="generic.unknown"),
                    CatalogModelEntry(alias="independent", model="generic.explicit"),
                ),
                key="overlays",
                overlay_group=True,
            ),
        ),
        {},
        overlay_access={
            "missing": OverlayPickerAccess(disabled_reason="missing API key"),
            "independent": OverlayPickerAccess(credential_label="no auth"),
        },
    )
    controller = ModelPickerController(snapshot, unified=True)
    assert [row.selected_value for row in controller.visible_rows()] == ["independent"]
    assert controller.select_tab("not-ready")
    assert [row.selected_value for row in controller.visible_rows()] == ["missing"]
    assert controller.select_tab("overlays")
    assert [row.selected_value for row in controller.visible_rows()] == ["missing", "independent"]


def test_unified_deferred_oauth_follows_exact_selected_route_under_search() -> None:
    tuned = "codexresponses.gpt-5.6-sol?reasoning=medium"
    controller = ModelPickerController(
        _snapshot(
            _provider(Provider.RESPONSES, True, ("sol", "responses.gpt-5.6-sol")),
            _provider(
                Provider.CODEX_RESPONSES,
                False,
                ("codexplan", "codexresponses.gpt-5.6-sol"),
                pending=True,
            ),
        ),
        initial_model_spec=tuned,
        unified=True,
    )
    assert controller.active_tab.key == "not-ready"
    controller.set_query("sol")
    row = controller.selected_row()
    assert row is not None and row.credential_pending
    before = controller.selected_result()
    assert before is not None and before.activation_action is not None
    assert before.selected_model == tuned

    controller.apply_oauth_status(
        Provider.CODEX_RESPONSES, ProviderCredentialSummary(True, "OAuth")
    )
    assert controller.active_tab.key == "ready"
    assert controller.query == "sol"
    after = controller.selected_result()
    assert after is not None and after.activation_action is None
    assert after.resolved_model == tuned


def test_unified_copilot_probe_keeps_same_route_when_status_group_changes() -> None:
    spec = "copilot.gpt-5.6-sol"
    controller = ModelPickerController(
        _snapshot(
            _provider(Provider.GOOGLE, False, ("gemini", "google.gemini-2.5-pro")),
            _provider(Provider.COPILOT, False, ("copilot-sol", spec)),
        ),
        recent_models=(spec,),
        unified=True,
    )
    assert controller.active_tab.key == "not-ready"
    controller.end()
    before = controller.selected_result()
    assert before is not None and before.selected_model == spec
    assert controller.apply_copilot_status(True)
    assert controller.active_tab.key == "ready"
    after = controller.selected_result()
    assert after is not None and after.resolved_model == spec
    assert controller.apply_copilot_status(False)
    assert controller.active_tab.key == "not-ready"
    after = controller.selected_result()
    assert after is not None and after.selected_model == spec
    assert after.activation_action is not None


def test_unified_local_shortcuts_open_my_models_and_preserve_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "fastagent.config.yaml"
    controller = ModelPickerController(
        _snapshot(ProviderOption(None, False, (), key=LLAMACPP_PROVIDER_KEY)),
        config_path=config_path,
        start_path=tmp_path,
        unified=True,
    )
    assert controller.config_path == config_path
    assert controller.start_path == tmp_path
    assert "local" not in {tab.key for tab in controller.tabs}
    for shortcut in ("local", "llamacpp", "generic"):
        assert controller.select_tab("ready")
        assert controller.select_tab(shortcut)
        assert controller.active_tab.label == "My Models"


def test_non_unified_picker_keeps_llamacpp_discovery_on_local_tab() -> None:
    controller = ModelPickerController(
        _snapshot(ProviderOption(None, False, (), key=LLAMACPP_PROVIDER_KEY)),
        unified=False,
    )
    assert controller.select_tab("llamacpp")
    assert controller.active_tab.key == "local"
    assert "Discover local llama.cpp" in controller.visible_rows()[0].option.label
    model = LocalLlamaCppModel("Qwen", "openresponses.Qwen", status="loaded")
    controller.set_llamacpp_models([model])
    assert any(row.llamacpp_model == model for row in controller.visible_rows())
