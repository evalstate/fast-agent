"""
Testing notes:

- This module owns catalog-level invariants: current vs non-current aliases,
  fast-model flags, provider suggestions, and overlay/discovery interactions.
- Prefer invariant and sentinel tests over reproducing the full curated catalog
  as exact string-for-string assertions.
- A few promoted/legacy smoke tests are useful here when they validate the
  migration state users see in pickers and suggestions.
- Alias parsing semantics belong in test_model_factory.py; model capability
  lookups belong in test_model_database.py.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from fast_agent.llm.model_aliases import BUILTIN_MODEL_ALIASES
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import load_model_overlay_registry
from fast_agent.llm.model_selection import CatalogModelEntry, ModelSelectionCatalog
from fast_agent.llm.provider.anthropic.vertex_config import GoogleAdcStatus
from fast_agent.llm.provider_types import Provider
from fast_agent.utils.collections import unique_preserve_order

if TYPE_CHECKING:
    from pathlib import Path


def _write_overlay(home: "Path", name: str, *, provider: str, model: str) -> None:
    overlays_dir = home / "model-overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    (overlays_dir / f"{name}.yaml").write_text(
        "\n".join(
            [
                f"name: {name}",
                f"provider: {provider}",
                f"model: {model}",
            ]
        ),
        encoding="utf-8",
    )


def test_list_current_aliases_for_provider() -> None:
    aliases = ModelSelectionCatalog.list_current_aliases(Provider.ANTHROPIC)

    assert aliases == unique_preserve_order(aliases)
    assert {
        "fable",
        "haiku",
        "opus",
        "opus48",
        "sonnet",
    }.issubset(aliases)
    assert aliases.index("opus") < aliases.index("opus48") < aliases.index("opus46")


def test_metaai_picker_lists_standard_muse_models_in_release_order() -> None:
    assert ModelSelectionCatalog.list_current_aliases(Provider.META_AI) == [
        "Muse Spark 1.3",
        "Muse Spark 1.1",
    ]


def test_retired_routes_remain_listed_but_are_not_recommended() -> None:
    retired = {
        "openai.gpt-4.1-nano",
        "google.gemini-3.1-flash-lite-preview",
        "groq.qwen/qwen3-32b",
        "aliyun.qwen3-max",
        "aliyun.qwen-turbo",
        "copilot.grok-4.6",
        "copilot.gemini-4-argon",
        "metaai.muse-spark-1.3-contributor",
    }
    current = ModelSelectionCatalog.list_current_models()
    assert retired.isdisjoint(current)
    assert retired.isdisjoint(ModelSelectionCatalog.list_fast_models())
    assert retired <= {entry.model for entry in ModelSelectionCatalog.list_non_current_entries()}
    # Retiring a gateway or API route must not remove another provider's offer.
    assert "xai.grok-4.6" in current
    assert "google-vertex.gemini-3.1-flash-lite-preview" in current


def test_xai_picker_omits_unsupported_instant_grok() -> None:
    aliases = ModelSelectionCatalog.list_current_aliases(Provider.XAI)

    assert "Grok 4.3 (instant)" not in aliases


def test_xai_picker_promotes_grok_47() -> None:
    aliases = ModelSelectionCatalog.list_current_aliases(Provider.XAI)

    assert aliases[:2] == ["Grok 4.7", "Grok 4.7 (X Search)"]
    assert "Grok 4.7 Fast (OAuth)" in aliases
    assert "Grok 4.7 Fast (X Search, OAuth)" in aliases
    assert "Grok 4.6" in aliases
    assert "Grok 4.6 (X Search)" in aliases
    assert BUILTIN_MODEL_ALIASES["grok"] == "xai.grok-4.7"
    assert BUILTIN_MODEL_ALIASES["grok4"] == "xai.grok-4.7"
    assert BUILTIN_MODEL_ALIASES["grok47"] == "xai.grok-4.7"
    assert BUILTIN_MODEL_ALIASES["grok46"] == "xai.grok-4.6"


def test_metaai_muse_aliases_select_the_current_and_contributor_tiers() -> None:
    assert {
        alias: BUILTIN_MODEL_ALIASES[alias] for alias in ("muse", "muse-spark", "musecontrib")
    } == {
        "muse": "metaai.muse-spark-1.3",
        "muse-spark": "metaai.muse-spark-1.3",
        "musecontrib": "metaai.muse-spark-1.3-contributor",
    }


def test_codex_catalog_aliases_resolve_through_the_canonical_runtime_presets() -> None:
    expected = {
        "astra": "codexresponses.gpt-6.3-astra?reasoning=high",
        "sol": "codexresponses.gpt-6.2-sol?reasoning=high",
        "sol6": "codexresponses.gpt-6-sol?reasoning=medium",
        "luna": "codexresponses.gpt-6-luna?reasoning=high",
        "sol56": "codexresponses.gpt-5.6-sol?reasoning=high",
        "luna56": "codexresponses.gpt-5.6-luna?reasoning=medium",
        "terra": "codexresponses.gpt-6.1-terra?reasoning=high",
        "terra56": "codexresponses.gpt-5.6-terra?reasoning=high",
        "codexplan": "codexresponses.gpt-6.3-astra?reasoning=high",
    }
    entries = {
        entry.alias: entry.model
        for entry in ModelSelectionCatalog.list_entries(Provider.CODEX_RESPONSES)
        if entry.alias in expected
    }

    assert entries == expected
    for alias, model_spec in expected.items():
        assert ModelFactory.MODEL_PRESETS[alias] == model_spec
        assert ModelFactory.parse_model_string(
            alias,
            presets=ModelFactory.MODEL_PRESETS,
        ) == ModelFactory.parse_model_string(model_spec)


@pytest.mark.parametrize(
    ("name", "model", "codex_effort"),
    [
        ("astra", "gpt-6.3-astra", "high"),
        ("sol", "gpt-6.2-sol", "high"),
        ("terra", "gpt-6.1-terra", "high"),
        ("sol6", "gpt-6-sol", "medium"),
        ("luna", "gpt-6-luna", "high"),
    ],
)
def test_gpt_6_models_are_available_through_codex_and_api_routes(
    name: str, model: str, codex_effort: str
) -> None:
    assert BUILTIN_MODEL_ALIASES[name] == f"codexresponses.{model}?reasoning={codex_effort}"
    assert BUILTIN_MODEL_ALIASES[model] == f"responses.{model}?reasoning=medium"
    current = name != "sol6"
    assert (name in ModelSelectionCatalog.list_current_aliases(Provider.CODEX_RESPONSES)) == current
    assert (model in ModelSelectionCatalog.list_current_aliases(Provider.RESPONSES)) == current


@pytest.mark.parametrize(
    ("provider", "promoted", "previous"),
    [
        (Provider.RESPONSES, "gpt-6.3-astra", "gpt-6.2-astra"),
        (Provider.RESPONSES, "gpt-6.2-sol", "gpt-6.1-sol"),
        (Provider.CODEX_RESPONSES, "astra", "astra62"),
        (Provider.CODEX_RESPONSES, "sol", "sol61"),
    ],
)
def test_gpt_6_picker_promotes_successors_without_removing_predecessors(
    provider: Provider, promoted: str, previous: str
) -> None:
    current = ModelSelectionCatalog.list_current_aliases(provider)
    assert promoted in current
    assert previous not in current
    assert any(
        entry.alias == previous and entry.model == BUILTIN_MODEL_ALIASES[previous]
        for entry in ModelSelectionCatalog.list_non_current_entries(provider)
    )


def test_deepseek_catalog_exposes_native_responses_models() -> None:
    aliases = ModelSelectionCatalog.list_current_aliases(Provider.DEEPSEEK)
    assert aliases == ["DeepSeek V4.1 Flash", "DeepSeek V4 Pro"]


def test_glm54_routes_remain_distinct_in_hf_picker() -> None:
    entries = ModelSelectionCatalog.list_current_entries(Provider.HUGGINGFACE)
    default, alternative = [entry for entry in entries if entry.alias.startswith("GLM 5.4 (")]
    assert default.model == BUILTIN_MODEL_ALIASES["glm"]
    assert alternative.model == "hf.zai-org/GLM-5.4:modal"


def test_deepseek_flash_routes_are_distinct_in_hf_picker() -> None:
    entries = ModelSelectionCatalog.list_current_entries(Provider.HUGGINGFACE)
    default, alternative = [entry for entry in entries if entry.alias.startswith("deepseek-hf")]
    assert default.alias == "deepseek-hf"
    assert alternative.alias == "deepseek-hf-coreweave"
    assert default.display_label != alternative.display_label
    for entry, backend in ((default, "fireworks-ai"), (alternative, "coreweave")):
        model = ModelFactory.resolve_model_spec(entry.alias)
        assert model.provider == Provider.HUGGINGFACE
        assert model.wire_model_name == f"deepseek-ai/DeepSeek-V4.1-Flash-1214:{backend}"


def test_non_current_aliases_are_listed_but_not_current() -> None:
    for provider in Provider:
        current_aliases = ModelSelectionCatalog.list_current_aliases(provider)
        non_current_aliases = ModelSelectionCatalog.list_non_current_aliases(provider)

        assert set(current_aliases).isdisjoint(non_current_aliases)


def test_catalog_filters_and_deduplicates_without_reordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ModelSelectionCatalog,
        "CATALOG_ENTRIES_BY_PROVIDER",
        {
            Provider.ANTHROPIC: (
                CatalogModelEntry(alias="primary", model="model-a"),
                CatalogModelEntry(alias="retired", model="model-old", current=False, fast=True),
                CatalogModelEntry(alias="quick", model="model-b", fast=True),
                CatalogModelEntry(alias="alternate", model="model-a"),
                CatalogModelEntry(alias="quick", model="model-b", fast=True),
            ),
            Provider.GOOGLE: (CatalogModelEntry(alias="other-provider", model="model-c"),),
        },
    )

    assert ModelSelectionCatalog.list_current_models(Provider.ANTHROPIC) == ["model-a", "model-b"]
    assert ModelSelectionCatalog.list_current_aliases(Provider.ANTHROPIC) == [
        "primary",
        "quick",
        "alternate",
    ]
    assert ModelSelectionCatalog.list_non_current_aliases(Provider.ANTHROPIC) == ["retired"]
    assert ModelSelectionCatalog.list_fast_models(Provider.ANTHROPIC) == ["model-b"]


@pytest.mark.parametrize("provider", [Provider.GROQ, Provider.ALIYUN])
def test_current_picker_leads_with_provider_default(provider: Provider) -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.config import Settings
    from fast_agent.context import Context

    first = ModelSelectionCatalog.list_current_entries(provider)[0]
    selected = ModelFactory.resolve_model_spec(first.alias)
    context = Context(config=Settings())
    agent = LlmAgent(AgentConfig(name="picker-test"), context=context)
    default = ModelFactory.create_factory(provider.config_name)(agent=agent, context=context)
    assert selected.provider is provider
    assert selected.wire_model_name == default.default_request_params.model
    assert selected.max_output_tokens == default.default_request_params.max_tokens
    assert ModelSelectionCatalog.is_fast_model(first.alias)


def test_groq_current_aliases_exclude_retired_models() -> None:
    aliases = ModelSelectionCatalog.list_current_aliases(Provider.GROQ)

    assert "kimigroq" not in aliases
    assert "qwen3-32b" not in aliases
    assert "qwen3.6-27b" in aliases


def test_is_fast_model_normalizes_provider_prefix() -> None:
    assert ModelSelectionCatalog.is_fast_model("openai.gpt-4.1-mini")
    assert ModelSelectionCatalog.is_fast_model("gpt-4.1-mini")
    assert not ModelSelectionCatalog.is_fast_model("gpt-5")


def test_configured_providers_reads_config_keys() -> None:
    providers = ModelSelectionCatalog.configured_providers(
        {
            "anthropic": {"api_key": "sk-ant"},
            "openai": {"api_key": "sk-openai"},
        }
    )

    assert Provider.ANTHROPIC in providers
    assert Provider.OPENAI in providers
    assert Provider.RESPONSES in providers


def test_configured_providers_does_not_treat_anthropic_vertex_as_base_provider(
    monkeypatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.vertex_config.detect_google_adc",
        lambda: GoogleAdcStatus(available=True, project_id="proj", credentials=object()),
    )

    providers = ModelSelectionCatalog.configured_providers(
        {
            "anthropic": {
                "vertex_ai": {
                    "enabled": True,
                    "project_id": "proj",
                    "location": "global",
                }
            }
        }
    )

    assert Provider.ANTHROPIC not in providers


def test_configured_providers_reads_anthropic_vertex_env_only_setup(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "fast_agent.llm.provider.anthropic.vertex_config.detect_google_adc",
        lambda: GoogleAdcStatus(available=True, project_id="proj", credentials=object()),
    )
    monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "proj")

    providers = ModelSelectionCatalog.configured_providers({})

    assert Provider.ANTHROPIC_VERTEX in providers


def test_configured_providers_distinguishes_google_key_from_vertex_adc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "fast_agent.llm.provider.google.vertex_config.google_vertex_ready",
        lambda _: (True, None),
    )
    config = {"google": {"api_key": "test-google-key"}}

    assert {Provider.GOOGLE, Provider.GOOGLE_VERTEX} <= set(
        ModelSelectionCatalog.configured_providers(config)
    )
    assert Provider.GOOGLE_VERTEX not in ModelSelectionCatalog.configured_providers(
        config, defer_adc=True
    )


def test_configured_providers_reads_environment_keys() -> None:
    original = os.environ.get("OPENAI_API_KEY")

    try:
        os.environ["OPENAI_API_KEY"] = "sk-openai-env"
        providers = ModelSelectionCatalog.configured_providers({})
    finally:
        if original is not None:
            os.environ["OPENAI_API_KEY"] = original
        else:
            os.environ.pop("OPENAI_API_KEY", None)

    assert Provider.OPENAI in providers
    assert Provider.RESPONSES in providers


def test_configured_providers_reads_codex_auth_json_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setattr(
        "fast_agent.llm.provider.openai.codex_oauth.get_codex_access_token",
        lambda: "codex-token-from-auth-json",
    )

    providers = ModelSelectionCatalog.configured_providers({})

    assert Provider.CODEX_RESPONSES in providers


def test_configured_providers_does_not_treat_overlay_only_provider_as_ready(
    monkeypatch,
    tmp_path: Path,
) -> None:
    home = tmp_path / ".fast-agent"
    overlays_dir = home / "model-overlays"
    overlays_dir.mkdir(parents=True)
    (overlays_dir / "haikutiny.yaml").write_text(
        "\n".join(
            [
                "name: haikutiny",
                "provider: anthropic",
                "model: claude-haiku-4-5",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    previous_home = os.environ.get("FAST_AGENT_HOME")
    os.environ["FAST_AGENT_HOME"] = str(home)
    try:
        providers = ModelSelectionCatalog.configured_providers({})
    finally:
        empty_home = tmp_path / ".empty-fast-agent-overlay-ready"
        empty_home.mkdir(parents=True, exist_ok=True)
        load_model_overlay_registry(start_path=tmp_path, home=empty_home)
        if previous_home is None:
            os.environ.pop("FAST_AGENT_HOME", None)
        else:
            os.environ["FAST_AGENT_HOME"] = previous_home

    assert Provider.ANTHROPIC not in providers


def test_google_catalog_exposes_curated_and_fast_models() -> None:
    assert ModelSelectionCatalog.list_current_aliases(Provider.GOOGLE)
    assert "gemini3.1flashlite" in ModelSelectionCatalog.list_non_current_aliases(Provider.GOOGLE)
    assert ModelSelectionCatalog.list_current_models(Provider.GOOGLE)
    assert ModelSelectionCatalog.list_fast_models(Provider.GOOGLE)
    assert ModelSelectionCatalog.list_all_models(Provider.GOOGLE)


def test_anthropic_vertex_catalog_recommends_sonnet_first() -> None:
    entries = ModelSelectionCatalog.list_current_entries(Provider.ANTHROPIC_VERTEX)

    assert entries[0].alias == "anthropic-vertex.sonnet"
    assert entries[0].display_label == "Claude Sonnet 5.6 · Vertex"
    assert entries[0].model == "anthropic-vertex.claude-sonnet-5-6"
    assert [entry.alias for entry in entries if entry.fast] == ["anthropic-vertex.haiku"]
    for entry in entries:
        resolved = ModelFactory.resolve_model_spec(entry.alias)
        assert resolved.provider is Provider.ANTHROPIC_VERTEX
        assert f"anthropic-vertex.{resolved.wire_model_name}" == entry.model


def test_anthropic_vertex_catalog_lists_publisher_ids_not_direct_snapshots() -> None:
    models = ModelSelectionCatalog.list_all_models(Provider.ANTHROPIC_VERTEX)
    assert "anthropic-vertex.claude-haiku-4-5@20251001" in models
    assert "anthropic-vertex.claude-haiku-4-5-20251001" not in models
    for entry in ModelSelectionCatalog.list_current_entries(Provider.ANTHROPIC_VERTEX):
        assert entry.model in models


def test_vertex_default_is_neon_without_changing_developer_api() -> None:
    first = ModelSelectionCatalog.list_entries(Provider.GOOGLE_VERTEX)[0]
    assert first.alias == "google-vertex.neon"
    assert first.model == "google-vertex.gemini-4-neon"
    for alias in ("google-vertex.gemini", "google-vertex/gemini", first.alias):
        resolved = ModelFactory.resolve_model_spec(alias)
        assert resolved.provider is Provider.GOOGLE_VERTEX
        assert resolved.wire_model_name == "gemini-4-neon"
    assert ModelFactory.resolve_model_spec("gemini").wire_model_name == "gemini-helium"


def test_google_picker_leads_with_the_gemini_short_aliases() -> None:
    entries = ModelSelectionCatalog.list_entries(Provider.GOOGLE)
    current_entries = [entry for entry in entries if entry.current]

    assert [entry.alias for entry in current_entries[:4]] == ["carbon", "neon", "helium", "argon"]
    assert all(entry.alias != "hydrogen" for entry in entries)
    legacy_flash = next(entry for entry in entries if entry.alias == "gemini38flash")
    assert legacy_flash.model == "google.gemini-3.8-flash"
    assert "$0.75/M input" in (legacy_flash.description or "")
    assert "$0.375/M input" in (legacy_flash.description or "")


def test_catalog_lists_legacy_aliases_when_configured() -> None:
    current_aliases = ModelSelectionCatalog.list_current_aliases(Provider.HUGGINGFACE)
    non_current_aliases = ModelSelectionCatalog.list_non_current_aliases(Provider.HUGGINGFACE)

    assert "kimi26" in current_aliases
    assert "Kimi K3 (fireworks-ai)" in non_current_aliases
    assert "Kimi K3 (fireworks-ai)" not in current_aliases


def test_list_all_models_for_provider() -> None:
    openai_models = ModelSelectionCatalog.list_all_models(Provider.OPENAI)
    assert "gpt-4.1" in openai_models
    assert "claude-sonnet-4-6" not in openai_models


def test_cross_provider_overlay_alias_does_not_hide_curated_model(tmp_path: Path) -> None:
    home = tmp_path / ".fast-agent"
    overlays_dir = home / "model-overlays"
    overlays_dir.mkdir(parents=True)
    (overlays_dir / "sonnet.yaml").write_text(
        "\n".join(
            [
                "name: sonnet",
                "provider: openresponses",
                "model: overlay-tests/Qwen-Sonnet",
            ]
        ),
        encoding="utf-8",
    )

    previous_home = os.environ.get("FAST_AGENT_HOME")
    os.environ["FAST_AGENT_HOME"] = str(home)
    try:
        aliases = ModelSelectionCatalog.list_current_aliases(Provider.ANTHROPIC)
        assert "sonnet" in aliases
    finally:
        empty_home = tmp_path / ".empty-fast-agent"
        empty_home.mkdir(parents=True, exist_ok=True)
        load_model_overlay_registry(start_path=tmp_path, home=empty_home)
        if previous_home is None:
            os.environ.pop("FAST_AGENT_HOME", None)
        else:
            os.environ["FAST_AGENT_HOME"] = previous_home


@pytest.mark.parametrize(
    "alias", ["codexplan54", "codexplan55", "codexspark", "sol56", "terra56", "luna56"]
)
def test_demoted_codex_aliases_remain_selectable_by_name(alias: str) -> None:
    assert alias in ModelSelectionCatalog.list_non_current_aliases(Provider.CODEX_RESPONSES)
    resolved = ModelFactory.resolve_model_spec(alias)
    assert resolved.model_config == ModelFactory.parse_model_string(BUILTIN_MODEL_ALIASES[alias])


def test_openrouter_list_all_models_uses_discovery(monkeypatch) -> None:
    captured: dict[str, str | None] = {}

    def _stub_openrouter_models(*, api_key: str, base_url: str | None = None):
        captured["api_key"] = api_key
        captured["base_url"] = base_url
        return [
            "openrouter.openai/gpt-4.1-mini",
            "openrouter.anthropic/claude-sonnet-4",
        ]

    monkeypatch.setattr(
        "fast_agent.llm.openrouter_model_lookup.list_openrouter_model_specs_sync",
        _stub_openrouter_models,
    )

    models = ModelSelectionCatalog.list_all_models(
        Provider.OPENROUTER,
        config={
            "openrouter": {
                "api_key": "or-test-key",
                "base_url": "https://openrouter.ai/api/v1",
            }
        },
    )

    assert captured["api_key"] == "or-test-key"
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert "openrouter.openai/gpt-4.1-mini" in models
    assert "openrouter.anthropic/claude-sonnet-4" in models


def test_openrouter_all_models_use_discovered_models_when_no_curated(monkeypatch) -> None:
    monkeypatch.setattr(
        "fast_agent.llm.openrouter_model_lookup.list_openrouter_model_specs_sync",
        lambda **kwargs: ["openrouter.openai/gpt-4.1-mini"],
    )

    models = ModelSelectionCatalog.list_all_models(
        Provider.OPENROUTER, config={"openrouter": {"api_key": "or-test-key"}}
    )

    assert models == ["openrouter.openai/gpt-4.1-mini"]


def test_overlay_catalog_uses_explicit_environment_context(
    monkeypatch,
    tmp_path: Path,
) -> None:
    home = tmp_path / "project-env"
    ambient_home = tmp_path / "ambient-env"
    _write_overlay(
        home,
        "projectoverlay",
        provider="openresponses",
        model="overlay-tests/project",
    )
    _write_overlay(
        ambient_home,
        "ambientoverlay",
        provider="openresponses",
        model="overlay-tests/ambient",
    )

    monkeypatch.setenv("FAST_AGENT_HOME", str(ambient_home))

    models = ModelSelectionCatalog.list_all_models(
        Provider.OPENRESPONSES,
        start_path=tmp_path,
        home=home,
    )
    current_aliases = ModelSelectionCatalog.list_current_aliases(
        Provider.OPENRESPONSES,
        start_path=tmp_path,
        home=home,
    )

    assert "openresponses.overlay-tests/project" in models
    assert "openresponses.overlay-tests/ambient" not in models
    assert "projectoverlay" in current_aliases
    assert "ambientoverlay" not in current_aliases


def test_current_opus_picker_defaults_and_limits() -> None:
    anthropic = ModelSelectionCatalog.list_current_models(Provider.ANTHROPIC)
    copilot = ModelSelectionCatalog.list_current_models(Provider.COPILOT)
    assert "claude-opus-5-6" in anthropic
    assert "copilot.claude-opus-5.5" in copilot
    assert "copilot.claude-opus-5.6" in copilot
    for model in ("claude-opus-5-6", "copilot.claude-opus-5.5", "copilot.claude-opus-5.6"):
        params = ModelDatabase.get_model_params(model)
        assert params is not None
        assert params.context_window == 1_000_000
        assert params.max_output_tokens == 128_000
        assert not params.anthropic_thinking_disable_supported


def test_catalog_entries_resolve_to_known_models() -> None:
    """Every picker entry must parse and land on a known model catalog entry."""
    unresolved = []
    for entries in ModelSelectionCatalog.CATALOG_ENTRIES_BY_PROVIDER.values():
        for entry in entries:
            config = ModelFactory.parse_model_string(entry.model)
            if ModelDatabase.get_model_params(config.model_name, provider=config.provider) is None:
                unresolved.append(entry.model)

    assert unresolved == []


def test_current_sonnet_picker_defaults_and_limits() -> None:
    assert "claude-sonnet-5-6" in ModelSelectionCatalog.list_current_models(Provider.ANTHROPIC)
    copilot = ModelSelectionCatalog.list_current_models(Provider.COPILOT)
    assert "copilot.claude-sonnet-5.5" in copilot
    assert "copilot.claude-sonnet-5.6" in copilot
    for model in ("claude-sonnet-5-6", "copilot.claude-sonnet-5.6"):
        params = ModelDatabase.get_model_params(model)
        assert params is not None
        assert params.context_window == 1_000_000
        assert params.max_output_tokens == 128_000
        assert params.json_mode == "schema"
        assert params.structured_tool_policy == "always"
