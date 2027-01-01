from pathlib import Path

from fast_agent.llm.model_selection import CatalogModelEntry, ModelSelectionCatalog
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.model_picker_common import (
    ModelPickerSnapshot,
    OverlayPickerAccess,
    ProviderCredentialSummary,
    ProviderOption,
)
from fast_agent.ui.model_picker_state import ModelPickerController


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
    )

    assert [tab.label for tab in controller.tabs[:3]] == ["Ready", "My Models", "Not ready"]
    assert all(tab.key != "recent" for tab in controller.tabs)
    assert controller.active_tab.key == "ready"
    assert [row.is_recent for row in controller.visible_rows()] == [True, True]
    assert [controller.selection_spec(row) for row in controller.visible_rows()] == [recent, tuned]
    result = controller.selected_result()
    assert result is not None and result.resolved_model == tuned

    controller.set_query("google")
    assert not controller.visible_rows()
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
    controller.set_query(controller.query[:-1])
    assert controller.cursor == 0
    controller.end()
    controller.set_query(controller.query + "l")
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
    controller = ModelPickerController(snapshot)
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
        _snapshot(_provider(Provider.GENERIC, True)),
        config_path=config_path,
        start_path=tmp_path,
    )
    assert controller.config_path == config_path
    assert controller.start_path == tmp_path
    assert "local" not in {tab.key for tab in controller.tabs}
    for shortcut in ("local", "llamacpp", "generic"):
        assert controller.select_tab("ready")
        assert controller.select_tab(shortcut)
        assert controller.active_tab.label == "My Models"


def _catalog_provider(provider: Provider, *, active: bool = True) -> ProviderOption:
    return ProviderOption(
        provider, active, ModelSelectionCatalog.CATALOG_ENTRIES_BY_PROVIDER[provider]
    )


def test_filter_finds_alias_behind_another_providers_label() -> None:
    recent = "hf.zai-org/GLM-5.3:deepinfra?temperature=0.5"
    controller = ModelPickerController(
        _snapshot(_catalog_provider(Provider.ZAI), _catalog_provider(Provider.HUGGINGFACE)),
        recent_models=(recent,),
    )
    controller.set_query("glm53")
    result = controller.selected_result()
    assert result and result.resolved_model == "hf.zai-org/GLM-5.3:deepinfra"
    assert any(row.provider_key == "zai" for row in controller.visible_rows())
    controller.clear_query()
    assert controller.visible_rows()[0].selected_value == recent
    controller.set_query("GLM53")
    assert controller.select_tab("hf")
    assert controller.selected_result() == result


def test_filter_preserves_variants_and_merges_synonyms_with_identical_settings() -> None:
    controller = ModelPickerController(
        _snapshot(
            _catalog_provider(Provider.RESPONSES),
            _catalog_provider(Provider.CODEX_RESPONSES),
        )
    )
    base = "codexresponses.gpt-6.3-astra"
    for tab in ("ready", "codexresponses"):
        assert controller.select_tab(tab)
        controller.clear_query()
        assert [
            row.selected_value
            for row in controller.visible_rows()
            if row.selected_value.startswith(base)
        ] == [f"{base}?reasoning=high", f"{base}?reasoning=persistent"]
        controller.set_query("persistent")
        result = controller.selected_result()
        assert result and result.resolved_model == f"{base}?reasoning=persistent"
        controller.set_query("codexplan")
        result = controller.selected_result()
        assert result and result.resolved_model == f"{base}?reasoning=high"


def test_unavailable_alias_does_not_offer_a_metered_description_as_default() -> None:
    controller = ModelPickerController(
        _snapshot(
            _catalog_provider(Provider.RESPONSES),
            _catalog_provider(Provider.CODEX_RESPONSES, active=False),
        )
    )
    controller.set_query("persistent")
    row = controller.selected_row()
    assert row and row.provider_key == "codexresponses"
    assert not row.provider_available and row.option.activation_action
    assert controller.select_tab("not-ready")
    row = controller.selected_row()
    assert row and row.selected_value == "codexresponses.gpt-6.3-astra?reasoning=persistent"
    controller.apply_oauth_status(
        Provider.CODEX_RESPONSES, ProviderCredentialSummary(True, "OAuth")
    )
    assert controller.active_tab.key == "ready"
    row = controller.selected_row()
    assert row and row.provider_available


def test_variant_survives_recent_deduplication_and_auth_refresh() -> None:
    base = "codexresponses.gpt-6.3-astra"
    sustained = f"{base}?reasoning=persistent"
    ordinary = f"{base}?reasoning=high"
    controller = ModelPickerController(
        _snapshot(_catalog_provider(Provider.CODEX_RESPONSES)),
        recent_models=(sustained, ordinary),
        initial_model_spec="persistent",
        default_model="astra",
    )
    assert [r.selected_value for r in controller.visible_rows() if r.is_recent] == [sustained]
    assert [r.option.spec for r in controller.visible_rows() if r.is_current] == [sustained]
    assert [r.option.spec for r in controller.visible_rows() if r.is_default] == [ordinary]
    controller.apply_oauth_status(
        Provider.CODEX_RESPONSES, ProviderCredentialSummary(True, "OAuth")
    )
    row = controller.selected_row()
    assert row and row.option.spec == sustained
    controller.set_query("astra")
    result = controller.selected_result()
    assert result and result.resolved_model == ordinary


def test_alias_with_suffix_and_explicit_query_merges_preset_defaults_and_keeps_raw_query() -> None:
    controller = ModelPickerController(
        _snapshot(_catalog_provider(Provider.HUGGINGFACE)),
        recent_models=(
            "kimi26:fireworks-ai?reasoning=off",
            "kimi26?reasoning=off&temperature=0.70",
        ),
    )

    assert [row.selected_value for row in controller.visible_rows() if row.is_recent] == [
        "hf.moonshotai/Kimi-K2.6:fireworks-ai?temperature=1.0&top_p=0.95&reasoning=off",
        "hf.moonshotai/Kimi-K2.6:deepinfra?top_p=0.95&reasoning=off&temperature=0.70",
    ]
