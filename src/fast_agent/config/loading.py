"""Configuration file discovery, YAML/env loading, plugin merging, and global settings cache."""

import os
import re
import sys
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast

from fast_agent.command_actions import PluginCommandActionSpec
from fast_agent.core.exceptions import ConfigFileError
from fast_agent.home import (
    ConfigDiscoveryResult,
    discover_config_files,
    find_config_in_directory,
    find_secrets_in_directory,
    resolve_fast_agent_home,
)
from fast_agent.plugins.models import (
    PluginContributions,
    PluginPostUserTurnSpec,
    PluginToolCallReviewSpec,
    PluginToolSpec,
    unloadable_tool_call_review,
)

from ._validation import _normalize_provider_section_aliases, deep_merge
from .mcp import MCPSettings
from .settings import Settings


def _get_cached_settings() -> Settings | None:
    return cast("Settings | None", sys.modules["fast_agent.config"].__dict__.get("_settings"))


def _set_cached_settings(value: Settings | None) -> None:
    sys.modules["fast_agent.config"].__dict__["_settings"] = value


def resolve_env_vars(config_item: Any) -> Any:
    """Recursively resolve environment variables in config data."""
    if isinstance(config_item, dict):
        return {k: resolve_env_vars(v) for k, v in config_item.items()}
    if isinstance(config_item, list):
        return [resolve_env_vars(i) for i in config_item]
    if isinstance(config_item, str):
        pattern = re.compile(r"\$\{([^}]+)\}")

        def replace_match(match: re.Match[str]) -> str:
            var_name_with_default = match.group(1)
            if ":" in var_name_with_default:
                var_name, default_value = var_name_with_default.split(":", 1)
                return os.getenv(var_name, default_value)

            var_name = var_name_with_default
            env_value = os.getenv(var_name)
            if env_value is None:
                return match.group(0)
            return env_value

        return pattern.sub(replace_match, config_item)

    return config_item


def load_yaml_mapping(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}

    import yaml  # pylint: disable=C0415

    try:
        with path.open("r", encoding="utf-8") as f:
            payload = yaml.safe_load(f) or {}
    except yaml.YAMLError as exc:
        raise ConfigFileError(f"Failed to parse YAML file: {path}", str(exc)) from exc
    if not isinstance(payload, dict):
        return {}
    return _normalize_provider_section_aliases(resolve_env_vars(payload))


def load_implicit_settings(
    *,
    start_path: Path,
    home: str | Path | None = None,
    no_home: bool = False,
) -> tuple[dict[str, Any], ConfigDiscoveryResult]:
    """Load settings from the discovered config file."""
    resolved_home = resolve_fast_agent_home(cwd=start_path, cli_override=home, no_home=no_home)
    discovery = discover_config_files(cwd=start_path, home=resolved_home)
    merged: dict[str, Any] = {}
    if discovery.config_path and discovery.config_path.exists():
        merged = load_yaml_mapping(discovery.config_path)
    return merged, discovery


@dataclass(frozen=True)
class _LoadedSettingsSources:
    merged_settings: dict[str, Any]
    discovery: ConfigDiscoveryResult
    config_file: Path | None
    secrets_file: Path | None
    config_sources: list[tuple[Path, dict[str, Any]]]


def _plugin_settings_mapping(settings: dict[str, Any]) -> dict[str, Any] | None:
    plugins = settings.get("plugins")
    if isinstance(plugins, dict):
        return plugins
    return None


def _enabled_plugin_names(*plugin_sources: dict[str, Any]) -> list[str]:
    enabled: list[str] = []
    for source in plugin_sources:
        raw_enabled = source.get("enabled")
        if not isinstance(raw_enabled, list):
            continue
        for item in raw_enabled:
            if not isinstance(item, str):
                continue
            plugin_name = item.strip()
            if plugin_name and plugin_name not in enabled:
                enabled.append(plugin_name)
    return enabled


def _is_active_config(config_path: Path, active_config_file: Path | None) -> bool:
    return active_config_file is not None and config_path.resolve() == active_config_file.resolve()


def _global_home_settings(home: Path | None, active_config_file: Path | None) -> dict[str, Any]:
    """Only plugin selections and MCP servers augment the active config."""
    if home is None:
        return {}
    config = find_config_in_directory(home)
    if config is None or _is_active_config(config, active_config_file):
        return {}
    return load_yaml_mapping(config)


def _merge_home_plugin_settings(
    settings: dict[str, Any], home_settings: dict[str, Any]
) -> dict[str, Any]:
    home_plugins = _plugin_settings_mapping(home_settings)
    if home_plugins is None:
        return settings

    merged = dict(settings)
    active_plugins = _plugin_settings_mapping(merged) or {}

    plugin_settings = deep_merge(home_plugins, active_plugins)
    enabled = _enabled_plugin_names(home_plugins, active_plugins)
    if enabled:
        plugin_settings["enabled"] = enabled

    merged["plugins"] = plugin_settings
    return merged


def _server_entries(settings: dict[str, Any]) -> dict[str, Any]:
    mcp = settings.get("mcp")
    servers = mcp.get("servers") if isinstance(mcp, dict) else None
    return servers if isinstance(servers, dict) else {}


def _merge_global_mcp_servers(
    active: MCPSettings | None, home: Path | None, home_settings: dict[str, Any]
) -> None:
    """Import global servers only after local config and secrets have been resolved."""
    if active is None or home is None:
        return

    # Never combine credentials or transport fields across the project/user boundary.
    servers = _server_entries(home_settings)
    selected = {name: entry for name, entry in servers.items() if name not in active.servers}
    if not selected:
        return
    secrets = _server_entries(load_yaml_mapping(find_secrets_in_directory(home)))
    selected = deep_merge(selected, {k: v for k, v in secrets.items() if k in selected})

    registry = MCPSettings.model_validate({"servers": selected})
    for name, server in registry.servers.items():
        if server.management == "provider":
            continue  # Provider-managed servers cannot be attached with /connect.
        # Legacy shortcuts remain detached even with an explicit load_on_start: true.
        if not server.auto_connect:
            server.load_on_start = False
        server._from_global_home = True
        active.servers[name] = server
        active.server_declarations[name] = registry.server_declarations[name]


def _expand_user_path(path: Path, *, home: Path) -> Path:
    text = str(path)
    if text == "~":
        return home
    if text.startswith("~/"):
        return home / text[2:]
    return path


def resolve_global_plugin_home_path(
    *,
    fast_agent_home: str | None,
    home: Path,
    cwd: Path,
    no_home: bool = False,
) -> Path | None:
    if no_home:
        return None

    if fast_agent_home:
        path = _expand_user_path(Path(fast_agent_home), home=home)
        if not path.is_absolute():
            path = cwd / path
        return path.resolve()

    return (home / ".fast-agent").resolve()


def _resolve_global_plugin_home(*, no_home: bool) -> Path | None:
    try:
        home = Path.home()
    except RuntimeError:
        return None
    return resolve_global_plugin_home_path(
        fast_agent_home=os.getenv("FAST_AGENT_HOME"),
        home=home,
        cwd=Path.cwd(),
        no_home=no_home,
    )


def load_layered_model_settings(
    *,
    start_path: Path,
    home: str | Path | None = None,
) -> dict[str, Any]:
    """Load layered model settings from project + env config.

    Precedence: project config < env config.
    ``model_references`` uses deep-merge semantics, while ``default_model`` uses
    scalar replacement semantics.
    """
    layered: dict[str, Any] = {}

    resolved_home = resolve_fast_agent_home(cwd=start_path, cli_override=home)
    project_config = find_config_in_directory(start_path)
    home_config = (
        find_config_in_directory(resolved_home.path) if resolved_home is not None else None
    )

    config_paths: list[Path] = []
    for config_path in (project_config, home_config):
        if config_path is not None and config_path not in config_paths:
            config_paths.append(config_path)

    for config_path in config_paths:
        model_settings = _model_settings_from_mapping(load_yaml_mapping(config_path))
        layered = _merge_model_layer(layered, model_settings)

    return layered


def _model_settings_from_mapping(settings: dict[str, Any]) -> dict[str, Any]:
    model_settings: dict[str, Any] = {}
    if "default_model" in settings:
        model_settings["default_model"] = settings["default_model"]
    if "model_references" in settings:
        model_settings["model_references"] = settings["model_references"]
    return model_settings


def _merge_model_layer(base: dict[str, Any], layer: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    if "default_model" in layer:
        merged["default_model"] = layer["default_model"]

    if "model_references" in layer:
        base_references = merged.get("model_references")
        layer_references = layer["model_references"]
        if isinstance(base_references, dict) and isinstance(layer_references, dict):
            merged["model_references"] = deep_merge(base_references, layer_references)
        else:
            merged["model_references"] = layer_references

    return merged


def _lookup_nested_mapping_value(
    mapping: dict[str, Any], path: tuple[str, ...]
) -> tuple[bool, Any]:
    """Return whether a nested mapping path exists plus its value."""
    current: Any = mapping
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return False, None
        current = current[key]
    return True, current


def _cached_settings_match_environment_request(
    settings: Settings,
    *,
    home: str | Path | None,
    no_home: bool,
) -> bool:
    if settings._fast_agent_settings_source == "manual":
        return not no_home and home is None

    if no_home:
        return settings._fast_agent_no_home

    if settings._fast_agent_no_home:
        return False

    requested_global_home = _resolve_global_plugin_home(no_home=False)
    if settings._fast_agent_global_plugin_home != (
        str(requested_global_home) if requested_global_home is not None else None
    ):
        return False

    if home is None and settings._fast_agent_home is None:
        return True

    requested_home = resolve_fast_agent_home(
        cwd=Path.cwd(),
        cli_override=home,
        no_home=False,
    )
    return (
        requested_home is not None
        and settings._fast_agent_home == str(requested_home.path)
        and (home is None or settings._fast_agent_home_source == "cli")
    )


def _home_override(home: str | os.PathLike[str] | None) -> str | Path | None:
    if home is None or isinstance(home, str):
        return home
    return Path(home)


def _resolve_explicit_config_path(config_path: str | os.PathLike[str]) -> Path:
    config_file = Path(config_path)
    if config_file.is_absolute() or config_file.exists():
        return config_file

    resolved_path = Path.cwd() / config_file.name
    if resolved_path.exists():
        return resolved_path
    return config_file


def _load_explicit_settings_sources(
    config_path: str | os.PathLike[str],
    *,
    home: str | Path | None,
    no_home: bool,
) -> _LoadedSettingsSources:
    config_file = _resolve_explicit_config_path(config_path)
    discovery = discover_config_files(
        cwd=Path.cwd(),
        home=resolve_fast_agent_home(
            cwd=Path.cwd(),
            cli_override=home,
            no_home=no_home,
        ),
        explicit_config_path=config_file,
    )
    secrets_file = discovery.secrets_path if config_file.exists() else None
    merged_settings: dict[str, Any] = {}
    config_sources: list[tuple[Path, dict[str, Any]]] = []
    if config_file.exists():
        merged_settings = load_yaml_mapping(config_file)
        config_sources.append((config_file, merged_settings))
    else:
        print(f"Warning: Specified config file does not exist: {config_file}", file=sys.stderr)

    return _LoadedSettingsSources(
        merged_settings=merged_settings,
        discovery=discovery,
        config_file=config_file,
        secrets_file=secrets_file,
        config_sources=config_sources,
    )


def _load_implicit_settings_sources(
    *,
    home: str | Path | None,
    no_home: bool,
) -> _LoadedSettingsSources:
    merged_settings, discovery = load_implicit_settings(
        start_path=Path.cwd(),
        home=home,
        no_home=no_home,
    )
    config_file = discovery.config_path
    config_sources: list[tuple[Path, dict[str, Any]]] = []
    if config_file and config_file.exists():
        config_sources.append((config_file, load_yaml_mapping(config_file)))

    return _LoadedSettingsSources(
        merged_settings=merged_settings,
        discovery=discovery,
        config_file=config_file,
        secrets_file=discovery.secrets_path,
        config_sources=config_sources,
    )


def _load_settings_sources(
    config_path: str | os.PathLike[str] | None,
    *,
    home: str | Path | None,
    no_home: bool,
) -> _LoadedSettingsSources:
    if config_path:
        return _load_explicit_settings_sources(
            config_path,
            home=home,
            no_home=no_home,
        )
    return _load_implicit_settings_sources(home=home, no_home=no_home)


def _warn_for_legacy_anthropic_reasoning_config(merged_settings: dict[str, Any]) -> None:
    legacy_keys: list[str] = []
    anthropic_settings = merged_settings.get("anthropic")
    if isinstance(anthropic_settings, dict):
        legacy_keys.extend(
            key
            for key in ("thinking_enabled", "thinking_budget_tokens")
            if key in anthropic_settings
        )
    legacy_env = [
        key
        for key in ("ANTHROPIC__THINKING_ENABLED", "ANTHROPIC__THINKING_BUDGET_TOKENS")
        if os.getenv(key) is not None
    ]
    if legacy_keys or legacy_env:
        warnings.warn(
            "Anthropic config keys 'thinking_enabled'/'thinking_budget_tokens' are deprecated and "
            "ignored. Use 'anthropic.reasoning' instead.",
            UserWarning,
            stacklevel=3,
        )


def _set_theme_file_config_path(
    settings: Settings,
    config_sources: list[tuple[Path, dict[str, Any]]],
) -> None:
    current_theme_file = settings.logger.theme_file
    if current_theme_file is None:
        return
    for source_path, source_mapping in reversed(config_sources):
        found, source_value = _lookup_nested_mapping_value(
            source_mapping,
            ("logger", "theme_file"),
        )
        if found and source_value == current_theme_file:
            settings.logger._theme_file_config_path = str(source_path)
            break


def _set_compaction_config_file_path(
    settings: Settings,
    config_sources: list[tuple[Path, dict[str, Any]]],
) -> None:
    current_prompt = settings.compaction.prompt
    if current_prompt is None:
        return
    for source_path, source_mapping in reversed(config_sources):
        found, source_value = _lookup_nested_mapping_value(
            source_mapping,
            ("compaction", "prompt"),
        )
        if found and source_value == current_prompt:
            settings.compaction._config_file = str(source_path.expanduser().resolve())
            break


def _settings_from_sources(
    sources: _LoadedSettingsSources,
    *,
    global_plugin_home: Path | None,
    no_home: bool,
) -> Settings:
    settings = Settings(**sources.merged_settings)
    settings._config_file = str(sources.config_file) if sources.config_file else None
    settings._fast_agent_home = str(sources.discovery.home.path) if sources.discovery.home else None
    settings._fast_agent_home_source = (
        sources.discovery.home.source if sources.discovery.home else None
    )
    settings._fast_agent_global_plugin_home = (
        str(global_plugin_home) if global_plugin_home is not None else None
    )
    settings._fast_agent_no_home = no_home
    settings._fast_agent_settings_source = "discovered"
    _set_theme_file_config_path(settings, sources.config_sources)
    _set_compaction_config_file_path(settings, sources.config_sources)
    plugin_contributions = _merge_enabled_plugin_contributions(settings)
    settings.commands = plugin_contributions.commands or None
    settings._plugin_post_user_turn = tuple(plugin_contributions.post_user_turn.values())
    settings._plugin_tool_call_review = tuple(plugin_contributions.tool_call_review.values())
    settings._plugin_tools = tuple(plugin_contributions.tools.values())
    return settings


def get_settings(
    config_path: str | os.PathLike[str] | None = None,
    *,
    home: str | os.PathLike[str] | None = None,
    no_home: bool = False,
) -> Settings:
    """Get settings instance, automatically loading from config file if available."""

    home_override = _home_override(home)
    cached_settings = _get_cached_settings()

    if config_path:
        _set_cached_settings(None)
    elif cached_settings and _cached_settings_match_environment_request(
        cached_settings,
        home=home_override,
        no_home=no_home,
    ):
        return cached_settings

    sources = _load_settings_sources(config_path, home=home_override, no_home=no_home)
    global_plugin_home = _resolve_global_plugin_home(no_home=no_home)
    home_settings = _global_home_settings(global_plugin_home, sources.config_file)
    merged_settings = _merge_home_plugin_settings(sources.merged_settings, home_settings)

    if sources.secrets_file and sources.secrets_file.exists():
        merged_settings = deep_merge(merged_settings, load_yaml_mapping(sources.secrets_file))

    _warn_for_legacy_anthropic_reasoning_config(merged_settings)
    loaded_settings = _settings_from_sources(
        _LoadedSettingsSources(
            merged_settings=merged_settings,
            discovery=sources.discovery,
            config_file=sources.config_file,
            secrets_file=sources.secrets_file,
            config_sources=sources.config_sources,
        ),
        global_plugin_home=global_plugin_home,
        no_home=no_home,
    )
    _merge_global_mcp_servers(loaded_settings.mcp, global_plugin_home, home_settings)
    _set_cached_settings(loaded_settings)
    return loaded_settings


def _merge_enabled_plugin_commands(settings: Settings) -> dict[str, PluginCommandActionSpec] | None:
    contributions = _merge_enabled_plugin_contributions(settings)
    return contributions.commands or None


_SUPERSEDED_BUILTIN_PLUGINS: frozenset[str] = frozenset({"discover"})


def _filter_superseded_plugin_contributions(
    contributions: PluginContributions,
) -> tuple[PluginContributions, bool]:
    """Strip any contributions belonging to superseded built-in plugins."""
    # Command specs do not carry a plugin_name; reserve the native route itself.
    commands = {
        name: spec
        for name, spec in contributions.commands.items()
        if name.casefold() not in _SUPERSEDED_BUILTIN_PLUGINS
    }
    suppressed = len(commands) != len(contributions.commands)

    post_user_turn: dict[str, PluginPostUserTurnSpec] = {}
    for key, spec in contributions.post_user_turn.items():
        if spec.plugin_name in _SUPERSEDED_BUILTIN_PLUGINS:
            suppressed = True
            continue
        post_user_turn[key] = spec

    tool_call_review: dict[str, PluginToolCallReviewSpec] = {}
    for key, spec in contributions.tool_call_review.items():
        if spec.plugin_name in _SUPERSEDED_BUILTIN_PLUGINS:
            suppressed = True
            continue
        tool_call_review[key] = spec

    tools: dict[str, PluginToolSpec] = {}
    for tool_name, tool_spec in contributions.tools.items():
        if tool_spec.plugin_name in _SUPERSEDED_BUILTIN_PLUGINS:
            suppressed = True
            continue
        tools[tool_name] = tool_spec

    return (
        PluginContributions(
            commands=commands,
            post_user_turn=post_user_turn,
            tool_call_review=tool_call_review,
            tools=tools,
        ),
        suppressed,
    )


def _merge_enabled_plugin_contributions(settings: Settings) -> PluginContributions:
    inline_commands = {
        name: spec
        for name, spec in (settings.commands or {}).items()
        if name.casefold() not in _SUPERSEDED_BUILTIN_PLUGINS
    }
    enabled_sources = _enabled_plugin_sources(settings)
    if not enabled_sources.home and not enabled_sources.project:
        return PluginContributions(commands=dict(inline_commands), post_user_turn={})

    suppressed_discover = (
        "discover" in enabled_sources.home or "discover" in enabled_sources.project
    )
    home_enabled = [
        name for name in enabled_sources.home if name not in _SUPERSEDED_BUILTIN_PLUGINS
    ]
    project_enabled = [
        name for name in enabled_sources.project if name not in _SUPERSEDED_BUILTIN_PLUGINS
    ]

    from fast_agent.paths import resolve_home_paths
    from fast_agent.plugins.operations import load_enabled_plugin_contributions

    plugin_commands: dict[str, PluginCommandActionSpec] = {}
    post_user_turn: dict[str, PluginPostUserTurnSpec] = {}
    tool_call_review: dict[str, PluginToolCallReviewSpec] = {}
    plugin_tools: dict[str, PluginToolSpec] = {}
    if home_enabled and settings._fast_agent_global_plugin_home:
        contributions = _load_enabled_plugin_contributions_from_root(
            destination_root=Path(settings._fast_agent_global_plugin_home) / "plugins",
            enabled=home_enabled,
            scope="global",
            tools_enabled=settings.plugins.tools_enabled,
            load_enabled_plugin_contributions=partial(
                load_enabled_plugin_contributions, shadowed_plugins=project_enabled
            ),
        )
        contributions, home_suppressed = _filter_superseded_plugin_contributions(contributions)
        suppressed_discover = suppressed_discover or home_suppressed
        plugin_commands.update(contributions.commands)
        post_user_turn.update(contributions.post_user_turn)
        tool_call_review.update(contributions.tool_call_review)
        plugin_tools.update(contributions.tools)

    if project_enabled:
        contributions = _load_enabled_plugin_contributions_from_root(
            destination_root=resolve_home_paths(settings).plugins,
            enabled=project_enabled,
            scope="project",
            tools_enabled=settings.plugins.tools_enabled,
            load_enabled_plugin_contributions=load_enabled_plugin_contributions,
        )
        contributions, project_suppressed = _filter_superseded_plugin_contributions(contributions)
        suppressed_discover = suppressed_discover or project_suppressed
        plugin_commands.update(contributions.commands)
        post_user_turn.update(contributions.post_user_turn)
        tool_call_review.update(contributions.tool_call_review)
        for tool_name, tool_spec in contributions.tools.items():
            existing = plugin_tools.get(tool_name)
            if existing is not None and existing.plugin_name != tool_spec.plugin_name:
                warnings.warn(
                    f"Project plugin tool '{tool_name}' from '{tool_spec.plugin_name}' conflicts with "
                    f"global plugin '{existing.plugin_name}'; keeping '{existing.plugin_name}'.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            plugin_tools[tool_name] = tool_spec

    if suppressed_discover:
        warnings.warn(
            "Native '/discover' is now built into fast-agent; the installed 'discover' plugin "
            "was skipped and can be removed with '/plugins remove discover'.",
            UserWarning,
            stacklevel=2,
        )

    merged = dict(plugin_commands)
    merged.update(inline_commands)
    return PluginContributions(
        commands=merged,
        post_user_turn=post_user_turn,
        tool_call_review=tool_call_review,
        tools=plugin_tools,
    )


def _load_enabled_plugin_contributions_from_root(
    *,
    destination_root: Path,
    enabled: list[str],
    scope: str,
    tools_enabled: Mapping[str, bool] | None = None,
    load_enabled_plugin_contributions: Callable[..., PluginContributions],
) -> PluginContributions:
    try:
        return load_enabled_plugin_contributions(
            destination_root=destination_root,
            enabled=enabled,
            tools_enabled=tools_enabled,
        )
    except Exception as exc:
        warnings.warn(
            f"Failed to load enabled fast-agent plugins from {scope}: {exc}",
            UserWarning,
            stacklevel=3,
        )
        # Any of these plugins may be a reviewer, so review fails closed for all of them.
        error = f"enabled plugins from {scope} failed to load: {exc}"
        return PluginContributions(
            commands={},
            post_user_turn={},
            tool_call_review={name: unloadable_tool_call_review(name, error) for name in enabled},
        )


@dataclass(frozen=True, slots=True)
class _EnabledPluginSources:
    home: list[str]
    project: list[str]


def _enabled_plugin_sources(settings: Settings) -> _EnabledPluginSources:
    """Return enabled plugins grouped by FAST_AGENT_HOME and active project config."""
    enabled = list(settings.plugins.enabled)
    if not enabled:
        return _EnabledPluginSources(home=[], project=[])

    global_config = _global_plugin_config_for_plugin_merge(settings)
    if global_config is None:
        return _EnabledPluginSources(home=[], project=enabled)

    home_enabled = _enabled_plugins_from_config(global_config)
    active_config = Path(settings._config_file) if settings._config_file else None
    project_enabled: list[str] = []
    if active_config is not None and active_config.exists():
        try:
            same_as_global = active_config.resolve() == global_config.resolve()
        except OSError:
            same_as_global = False
        if not same_as_global:
            project_enabled = _enabled_plugins_from_config(active_config)

    known = {*home_enabled, *project_enabled}
    project_enabled.extend(name for name in enabled if name not in known)
    return _EnabledPluginSources(home=home_enabled, project=project_enabled)


def _global_plugin_config_for_plugin_merge(settings: Settings) -> Path | None:
    if not settings._fast_agent_global_plugin_home:
        return None

    home_config = find_config_in_directory(Path(settings._fast_agent_global_plugin_home))
    if home_config is None:
        return None

    active_config = Path(settings._config_file) if settings._config_file else None
    if active_config is not None:
        try:
            if active_config.resolve() == home_config.resolve():
                return None
        except OSError:
            return None

    return home_config


def _enabled_plugins_from_config(config_path: Path) -> list[str]:
    data = load_yaml_mapping(config_path)
    plugins = data.get("plugins")
    if not isinstance(plugins, dict):
        return []

    raw_enabled = plugins.get("enabled")
    if not isinstance(raw_enabled, list):
        return []

    enabled: list[str] = []
    for item in raw_enabled:
        if isinstance(item, str):
            name = item.strip()
            if name and name not in enabled:
                enabled.append(name)
    return enabled


def apply_isolation(settings: Settings) -> None:
    """Override configuration so a run loads no extensions and records nothing.

    Config, secrets and model references stay as loaded; everything that would
    load extension code or persist conversation content is switched off.
    """
    settings.session_history = False
    settings.logger.type = "none"
    settings.otel = None
    settings.skills.directories = []
    settings.plugins.enabled = []
    settings._herdr_override = False
    settings.discovery.tools_enabled = False
    settings.commands = None
    settings._plugin_post_user_turn = ()
    settings._plugin_tools = ()
    settings._plugin_tool_call_review = ()


def update_global_settings(settings: Settings) -> None:
    """Update the global settings instance.

    This is used to propagate CLI overrides (like --skills-dir) into the
    global settings so that functions like resolve_skill_directories()
    work correctly without needing to pass settings around explicitly.
    """
    settings._fast_agent_settings_source = "manual"
    _set_cached_settings(settings)
