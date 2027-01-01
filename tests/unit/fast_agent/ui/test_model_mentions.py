from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import TYPE_CHECKING

import pytest

from fast_agent.config import Settings
from fast_agent.constants import FAST_AGENT_RUNTIME_HOME
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import load_model_overlay_registry
from fast_agent.llm.provider_key_manager import ProviderKeyManager
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.model_mentions import ModelMention, load_model_mentions, search_model_mentions

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(FAST_AGENT_RUNTIME_HOME, str(tmp_path / ".fast-agent"))
    for provider in Provider:
        for env_var in ProviderKeyManager.get_env_key_names(provider.config_name):
            monkeypatch.delenv(env_var, raising=False)
    for env_var in (
        "ANTHROPIC_BASE_URL",
        "OPENAI_BASE_URL",
        "XAI_BASE_URL",
        "META_AI_BASE_URL",
        "GOOGLE_GEMINI_BASE_URL",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ):
        monkeypatch.delenv(env_var, raising=False)

    def no_network(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Model completion must not discover ADC, refresh credentials, or use HTTP")

    monkeypatch.setattr("fast_agent.ui.model_picker_common.google_vertex_ready", no_network)
    monkeypatch.setattr("fast_agent.ui.model_picker_common.anthropic_vertex_ready", no_network)
    monkeypatch.setattr(
        "fast_agent.llm.model_selection.ModelSelectionCatalog.configured_providers", no_network
    )
    monkeypatch.setattr("fast_agent.ui.model_picker_common.get_huggingface_hub_token", lambda: None)
    monkeypatch.setattr("fast_agent.llm.provider.openai.codex_oauth.get_codex_token_status", dict)
    monkeypatch.setattr("fast_agent.llm.provider.openai.xai_oauth.get_xai_token_status", dict)
    monkeypatch.setattr("fast_agent.ui.model_mentions.get_copilot_token_status", dict)
    monkeypatch.setattr("httpx.Client.send", no_network)
    monkeypatch.setattr("httpx.AsyncClient.send", no_network)


def test_unauthenticated_recents_and_local_models_do_not_appear() -> None:
    assert (
        load_model_mentions(
            Settings(),
            ["sol", "responses.gpt-6.2-sol", "generic.llama3", "playback", "llamacpp.__import__"],
        )
        == ()
    )


def test_plan_and_metered_specs_are_separate_and_keep_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    monkeypatch.setattr(
        "fast_agent.llm.provider.openai.codex_oauth.get_codex_token_status",
        lambda: {"present": True, "expired": False, "source": "file"},
    )
    catalogue = load_model_mentions(
        Settings(), ["sol", "gpt-6.2-sol", "codexresponses/gpt-6.2-sol?reasoning=high"]
    )
    by_spec = {row.spec: row for row in catalogue}
    plan = by_spec["codexresponses.gpt-6.2-sol?reasoning=high"]
    paid = by_spec["responses.gpt-6.2-sol?reasoning=medium"]

    assert (plan.access, plan.metered, plan.recent) == ("Plan · OAuth", False, True)
    assert plan.model == "GPT-6.2-Sol · high"
    assert plan.provider == "Codex"
    assert (paid.access, paid.metered, paid.recent) == ("$ Metered · API key", True, False)
    assert [row for row in catalogue if row.recent] == [plan]
    assert search_model_mentions(catalogue, "codex sol")[0] == plan
    assert search_model_mentions(catalogue, "gpt62sol")[0] == paid
    with pytest.raises(FrozenInstanceError):
        plan.recent = False  # ty: ignore[invalid-assignment]


def test_oauth_only_models_require_current_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    status = {"present": True, "expired": True, "source": "file"}
    monkeypatch.setattr(
        "fast_agent.llm.provider.openai.xai_oauth.get_xai_token_status", lambda: status
    )
    monkeypatch.setattr(
        "fast_agent.llm.provider.openai.codex_oauth.get_codex_token_status", lambda: status
    )
    monkeypatch.setattr("fast_agent.ui.model_mentions.get_copilot_token_status", lambda: status)
    settings = Settings.model_validate({"xai": {"api_key": "dummy-key"}})
    catalogue = load_model_mentions(settings, ["grok47fast", "astra", "copilot.astra"])

    assert search_model_mentions(catalogue, "grok 4.7")
    assert all(m.spec.startswith("xai.grok-") and m.metered and not m.recent for m in catalogue)
    assert "xai.grok-4.7-build-fast" not in {m.spec for m in catalogue}

    status.update(expired=False)
    by_spec = {m.spec: m for m in load_model_mentions(settings)}
    assert by_spec["xai.grok-4.7"].metered
    assert by_spec["xai.grok-4.7-build-fast"].access == "Plan · OAuth"
    assert by_spec["copilot.gpt-6.3-astra"].access == "Plan · OAuth"

    status.update(source="environment")
    copilot = search_model_mentions(load_model_mentions(Settings()), "github copilot")
    assert copilot
    assert all(m.access == "Plan · Token" and not m.metered for m in copilot)


def test_recent_alias_options_are_preserved_and_never_echo_unknown_data() -> None:
    settings = Settings.model_validate({"hf": {"api_key": "dummy-token"}})
    catalogue = load_model_mentions(
        settings,
        [
            "kimi26?temp=0.7&reasoning=off",
            "hf.moonshotai/Kimi-K2.6:deepinfra?reasoning=arbitrary-secret&reasoning=off",
            "hf.moonshotai/Kimi-K2.6:deepinfra?api_key=arbitrary-secret",
            "hf.moonshotai/Kimi-K2.6:private-gateway",
            "hf.unknown-secret",
            "hf.https://user:pw@intranet/v1",
        ],
    )
    (recent,) = (m for m in catalogue if m.recent)
    parsed = ModelFactory.parse_model_spec(recent.spec, presets={})
    assert recent.spec.startswith("hf.moonshotai/Kimi-K2.6:deepinfra?")
    assert parsed.reasoning_effort is not None and parsed.reasoning_effort.value is False
    assert parsed.query_overrides.temperature == 0.7
    assert parsed.query_overrides.top_p == 0.95
    assert recent.access == "$ Metered · HF token"
    assert "arbitrary-secret" not in repr(catalogue)

    suffixed_catalogue = load_model_mentions(
        settings,
        ["kimi26:deepinfra?reasoning=off"],
    )
    (suffixed_recent,) = (m for m in suffixed_catalogue if m.recent)
    suffixed_parsed = ModelFactory.parse_model_spec(suffixed_recent.spec, presets={})
    assert suffixed_recent.spec.startswith("hf.moonshotai/Kimi-K2.6:deepinfra?")
    assert suffixed_parsed.reasoning_effort is not None
    assert suffixed_parsed.reasoning_effort.value is False
    assert suffixed_parsed.query_overrides.temperature == 1.0
    assert suffixed_parsed.query_overrides.top_p == 0.95


def test_custom_endpoint_and_vertex_routes_are_not_suggested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://user:pw@private.example/v1")
    settings = Settings.model_validate(
        {
            "openai": {"api_key": "dummy-key"},
            "anthropic": {"vertex_ai": {"enabled": True, "project_id": "test-project"}},
            "google": {"api_key": "dummy-key", "vertex_ai": {"enabled": True}},
        }
    )
    assert not load_model_mentions(settings, ["gpt62sol", "google.gemini-4-neon"])


def test_vertex_settings_do_not_hide_google_key_route_or_trigger_discovery() -> None:
    settings = Settings.model_validate(
        {"google": {"api_key": "dummy-key", "vertex_ai": {"project_id": "test-project"}}}
    )
    mentions = load_model_mentions(settings, ["google-vertex.gemini-helium"])
    assert any(row.spec == "google.gemini-helium" for row in mentions)
    assert not any(row.spec.startswith("google-vertex.") for row in mentions)


def test_overlay_alias_and_wire_name_do_not_surface(tmp_path: Path) -> None:
    home = tmp_path / ".fast-agent"
    overlay = home / "model-overlays" / "private.yaml"
    overlay.parent.mkdir(parents=True)
    overlay.write_text(
        "name: private\nprovider: responses\nmodel: private-model\n"
        "connection:\n  base_url: https://user:pw@private.example/v1\n",
        encoding="utf-8",
    )
    settings = Settings.model_validate({"openai": {"api_key": "dummy-key"}})

    try:
        catalogue = load_model_mentions(settings, ["private", "responses.private-model"])
        assert catalogue
        assert not search_model_mentions(catalogue, "private")
        assert not any(row.recent for row in catalogue)
    finally:
        overlay.unlink()
        load_model_overlay_registry(start_path=tmp_path, home=home)


def test_search_uses_recent_and_billing_ties_and_matches_words_and_abbreviations() -> None:
    first = ModelMention("responses.gpt-6.2-sol", "OpenAI", "GPT-6.2 Sol", "API key", True, True)
    second = ModelMention(
        "copilot.gpt-6.2-sol", "GitHub Copilot", "GPT-6.2 Sol", "Plan", True, False
    )
    other = ModelMention("xai.grok-4.7", "xAI", "Grok 4.7", "API key", False, True)
    fuzzy_only = ModelMention(
        "generic.some-old-llama", "Local", "some-old-llama", "Local", False, False
    )
    catalogue = [other, first, second]

    assert search_model_mentions(catalogue, " ") == [first, second, other]
    assert search_model_mentions(catalogue, "copilot sol") == [second]
    assert search_model_mentions(catalogue, "gpt62s") == [first, second]
    assert search_model_mentions([*catalogue, fuzzy_only], "sol") == [first, second]
    assert search_model_mentions(catalogue, "non-model") == []
