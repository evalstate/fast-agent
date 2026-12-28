"""Unit tests for native DiscoverySettings, legacy fallback, persistence, and plugin supersession."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import pytest
import yaml

from fast_agent.command_actions.models import PluginCommandActionSpec
from fast_agent.config import (
    DEFAULT_ARD_REGISTRY_URL,
    LEGACY_EVALSTATE_HF_SPACE_PREFIX,
    DiscoverySettings,
    DiscoverySiteSettings,
    PluginsSettings,
    Settings,
    apply_isolation,
    get_settings,
    normalize_ard_service_url,
    normalize_private_origin,
    normalize_registry_search_url,
    persist_discovery_private_origins,
    persist_discovery_tools_enabled,
    resolve_effective_discovery_settings,
)
from fast_agent.config.loading import _merge_enabled_plugin_contributions
from fast_agent.plugins.models import PluginContributions, PluginToolSpec

if TYPE_CHECKING:
    from pathlib import Path


def test_default_effective_discovery_settings() -> None:
    settings = Settings()
    effective = resolve_effective_discovery_settings(settings)

    assert effective.registry_urls == (DEFAULT_ARD_REGISTRY_URL,)
    assert "huggingface.co" in effective.sites
    hf = effective.sites["huggingface.co"]
    assert hf.registry == DEFAULT_ARD_REGISTRY_URL
    assert hf.configured_not_advertised is True
    assert effective.live_search == "same-site"
    assert effective.tools_enabled is False
    assert effective.allow_local is False
    assert effective.allow_private_origins == frozenset()
    assert effective.local_registry_origins == frozenset()
    assert effective.using_legacy_plugin_config is False


def test_legacy_evalstate_url_rewrite_and_registry_normalization() -> None:
    assert (
        normalize_ard_service_url(f"{LEGACY_EVALSTATE_HF_SPACE_PREFIX}/search")
        == DEFAULT_ARD_REGISTRY_URL
    )
    assert (
        normalize_registry_search_url(LEGACY_EVALSTATE_HF_SPACE_PREFIX) == DEFAULT_ARD_REGISTRY_URL
    )
    assert (
        normalize_registry_search_url("https://registry.example.com/v1/")
        == "https://registry.example.com/v1/search"
    )
    assert (
        normalize_registry_search_url("https://registry.example.com/v1/search")
        == "https://registry.example.com/v1/search"
    )

    settings = Settings(
        discovery=DiscoverySettings(
            registries=[
                LEGACY_EVALSTATE_HF_SPACE_PREFIX,
                "http://127.0.0.1:8787",
            ],
        )
    )
    effective = resolve_effective_discovery_settings(settings)
    assert effective.registry_urls == (
        DEFAULT_ARD_REGISTRY_URL,
        "http://127.0.0.1:8787/search",
    )
    assert effective.local_registry_origins == frozenset({"http://127.0.0.1:8787"})


def test_site_defaults_merge_and_override() -> None:
    settings_add = Settings(
        discovery=DiscoverySettings(
            sites={
                "Example.COM": DiscoverySiteSettings(
                    registry="https://ard.example.com",
                    configured_not_advertised=False,
                )
            }
        )
    )
    eff_add = resolve_effective_discovery_settings(settings_add)
    assert eff_add.sites["huggingface.co"].registry == DEFAULT_ARD_REGISTRY_URL
    assert eff_add.sites["example.com"].registry == "https://ard.example.com/search"
    assert eff_add.sites["example.com"].configured_not_advertised is False

    settings_disable = Settings(
        discovery=DiscoverySettings(sites={"huggingface.co": DiscoverySiteSettings(registry=None)})
    )
    eff_disable = resolve_effective_discovery_settings(settings_disable)
    assert eff_disable.sites["huggingface.co"].registry is None


def test_legacy_plugin_config_read_only_fallback() -> None:
    settings = Settings(
        plugins=PluginsSettings(
            config={
                "discover": {
                    "urls": ["https://legacy.example.com"],
                    "include_default_urls": False,
                    "allow_local": ["http://localhost:9000/search"],
                    "allow_private_hosts": ["internal.corp:8443", "https://vpn.corp:443/path"],
                }
            },
            tools_enabled={"discover": True},
        )
    )
    effective = resolve_effective_discovery_settings(settings)

    assert effective.using_legacy_plugin_config is True
    assert effective.registry_urls == ("https://legacy.example.com/search",)
    assert effective.tools_enabled is True
    # Explicit loopback URL list in legacy allow_local does NOT widen allow_local to True
    assert effective.allow_local is False
    assert effective.local_registry_origins == frozenset({"http://localhost:9000"})
    assert effective.allow_private_origins == frozenset(
        {"https://internal.corp:8443", "https://vpn.corp"}
    )


def test_native_discovery_fields_override_legacy_without_widening_trust() -> None:
    settings = Settings(
        discovery=DiscoverySettings(
            registries=["https://native.example.com"],
            include_default_registries=False,
            tools_enabled=False,
            allow_local=False,
            allow_private_origins=[],
        ),
        plugins=PluginsSettings(
            config={
                "discover": {
                    "registries": ["https://legacy.example.com"],
                    "include_default_urls": True,
                    "allow_local": True,
                    "allow_private_origins": ["https://legacy-private.corp"],
                }
            },
            tools_enabled={"discover": True},
        ),
    )
    effective = resolve_effective_discovery_settings(settings)

    assert effective.using_legacy_plugin_config is False
    assert effective.registry_urls == ("https://native.example.com/search",)
    assert effective.tools_enabled is False
    assert effective.allow_local is False
    assert effective.allow_private_origins == frozenset()


def test_normalize_private_origin_validation() -> None:
    assert normalize_private_origin("internal.example.com") == "https://internal.example.com"
    assert (
        normalize_private_origin("https://Internal.Example.COM:443/foo")
        == "https://internal.example.com"
    )
    assert (
        normalize_private_origin("https://internal.example.com:8443/foo")
        == "https://internal.example.com:8443"
    )

    with pytest.raises(ValueError, match="empty"):
        normalize_private_origin("   ")
    with pytest.raises(ValueError, match="HTTPS"):
        normalize_private_origin("http://internal.example.com")
    with pytest.raises(ValueError, match="credentials"):
        normalize_private_origin("https://user:pass@internal.example.com")
    with pytest.raises(ValueError, match="allow_local"):
        normalize_private_origin("https://localhost:8443")
    with pytest.raises(ValueError, match="allow_local"):
        normalize_private_origin("https://127.0.0.1:8443")


@pytest.mark.parametrize("legacy", [False, True])
def test_isolation_disables_discovery_tools(legacy: bool) -> None:
    settings = Settings()
    if legacy:
        settings.plugins.enabled = ["discover"]
        settings.plugins.tools_enabled = {"discover": True}
    else:
        settings.discovery.tools_enabled = True

    assert resolve_effective_discovery_settings(settings).tools_enabled
    apply_isolation(settings)
    assert not resolve_effective_discovery_settings(settings).tools_enabled


@pytest.mark.parametrize("no_home", [False, True])
def test_discovery_settings_survive_first_config_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_home: bool
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.setattr("fast_agent.config._settings", None)
    settings = get_settings(no_home=no_home)
    path = persist_discovery_tools_enabled(settings, True)
    persist_discovery_private_origins(settings, ["https://internal.example"])

    monkeypatch.setattr("fast_agent.config._settings", None)
    reloaded = get_settings(no_home=no_home)
    assert reloaded._config_file == str(path)
    effective = resolve_effective_discovery_settings(reloaded)
    assert effective.tools_enabled
    assert effective.allow_private_origins == {"https://internal.example"}


def test_persist_discovery_settings_writes_yaml_cleanly(tmp_path: Path) -> None:
    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(
        yaml.safe_dump({"default_model": "passthrough"}, sort_keys=False),
        encoding="utf-8",
    )
    settings = Settings()
    settings._config_file = str(config_path)

    written = persist_discovery_tools_enabled(settings, True)
    assert written == config_path
    assert settings.discovery.tools_enabled is True
    assert "tools_enabled" in settings.discovery.model_fields_set

    written2 = persist_discovery_private_origins(
        settings, ["https://vpn.corp:443/api", "internal.corp:8443"]
    )
    assert written2 == config_path
    assert settings.discovery.allow_private_origins == [
        "https://internal.corp:8443",
        "https://vpn.corp",
    ]

    persisted = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert persisted["default_model"] == "passthrough"
    assert persisted["discovery"]["tools_enabled"] is True
    assert persisted["discovery"]["allow_private_origins"] == [
        "https://internal.corp:8443",
        "https://vpn.corp",
    ]

    # Clearing writes explicit empty list so native config shadows legacy plugin config
    persist_discovery_private_origins(settings, [])
    persisted_after_clear = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert persisted_after_clear["discovery"]["allow_private_origins"] == []


def test_merge_enabled_plugin_contributions_suppresses_legacy_discover_plugin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global_home = tmp_path / "global-home"
    project_home = tmp_path / "project-home"
    (global_home / "plugins" / "discover").mkdir(parents=True)
    (project_home / "plugins" / "discover").mkdir(parents=True)
    (project_home / "plugins" / "other").mkdir(parents=True)

    settings = Settings(
        plugins=PluginsSettings(
            enabled=["discover", "other"],
            tools_enabled={"discover": True, "other": True},
        )
    )
    settings._fast_agent_home = str(project_home)
    settings._fast_agent_global_plugin_home = str(global_home)

    loaded_calls: list[tuple[str, list[str]]] = []

    def fake_load_root(
        *,
        destination_root: Path,
        enabled: list[str],
        scope: str,
        tools_enabled: object = None,
        load_enabled_plugin_contributions: object = None,
    ) -> PluginContributions:
        del destination_root, tools_enabled, load_enabled_plugin_contributions
        loaded_calls.append((scope, list(enabled)))
        return PluginContributions(
            commands={"discover": PluginCommandActionSpec("discover", "Legacy", "discover.py:run")},
            post_user_turn={},
            tools={
                "discover_search": PluginToolSpec(
                    plugin_name="discover",
                    name="discover_search",
                    description="Legacy",
                    handler="discover.py:search",
                ),
                "other_tool": PluginToolSpec(
                    plugin_name="other",
                    name="other_tool",
                    description="Other tool",
                    handler="other.py:run",
                ),
            },
        )

    monkeypatch.setattr(
        "fast_agent.config.loading._load_enabled_plugin_contributions_from_root",
        fake_load_root,
    )
    monkeypatch.setattr(
        "fast_agent.config.loading._enabled_plugin_sources",
        lambda _s: type("Sources", (), {"home": ["discover"], "project": ["discover", "other"]})(),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        contributions = _merge_enabled_plugin_contributions(settings)

    # 'discover' was filtered out from both global and project roots
    assert loaded_calls == [("project", ["other"])]
    assert "other_tool" in contributions.tools
    assert "discover_search" not in contributions.tools
    assert "discover" not in contributions.commands

    # Single polite migration warning emitted, files untouched on disk
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warnings) == 1
    assert "/plugins remove discover" in str(user_warnings[0].message)
    assert (global_home / "plugins" / "discover").exists()
    assert (project_home / "plugins" / "discover").exists()


def test_failed_config_save_does_not_change_runtime_trust(tmp_path: Path) -> None:
    config = tmp_path / "fastagent.config.yaml"
    config.write_text("discovery: [bad]\n", encoding="utf-8")
    settings = Settings()
    settings._config_file = str(config)
    with pytest.raises(ValueError, match="mapping"):
        persist_discovery_private_origins(settings, ["internal.test"])
    assert not resolve_effective_discovery_settings(settings).allow_private_origins
    assert config.read_text(encoding="utf-8") == "discovery: [bad]\n"
