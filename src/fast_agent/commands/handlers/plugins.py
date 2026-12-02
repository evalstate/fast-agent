"""Shared /plugins command handlers for the interactive prompt."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from rich.text import Text

from fast_agent.command_actions.runtime import PluginToolsState
from fast_agent.commands.command_catalog import (
    command_usage_lines,
    format_unknown_command_action,
    normalize_command_action,
)
from fast_agent.commands.handlers._marketplace_argument_parsing import (
    PluginScope,
    optional_selector,
    parse_add_argument,
    parse_remove_argument,
    parse_update_argument,
    resolve_registry_argument,
)
from fast_agent.commands.handlers._text_formatting import (
    append_detail_line,
    append_heading,
    append_indexed_current_line,
    append_indexed_name_line,
    append_revision_line,
    append_status_line,
    append_warning_line,
    append_wrapped_text,
    format_display_path,
    indexed_row,
    update_status_text,
)
from fast_agent.commands.handlers.shared import (
    add_info_messages,
    prompt_selection_after_message,
    unique_selection_options,
)
from fast_agent.commands.results import CommandOutcome
from fast_agent.config import find_config_in_directory, get_settings
from fast_agent.home import PREFERRED_CONFIG_FILENAME
from fast_agent.interfaces import PluginToolsAware
from fast_agent.marketplace.formatting import (
    format_installed_revision_display,
    format_source_provenance,
)
from fast_agent.marketplace.update_status import is_update_applied
from fast_agent.paths import resolve_home_paths
from fast_agent.plugins.configuration import (
    disable_plugin_in_config,
    enable_plugin_in_config,
    enabled_plugins_by_scope,
    get_marketplace_url,
    has_plugin_tools_enabled_override_in_config,
    installed_plugin_roots,
    resolve_registries,
    set_plugin_tools_enabled_in_config,
)
from fast_agent.plugins.manifest import load_plugin_manifest
from fast_agent.plugins.operations import (
    apply_plugin_updates,
    check_plugin_updates_in_roots,
    fetch_marketplace_plugins_with_source,
    install_marketplace_plugin_sync,
    list_local_plugins,
    remove_local_plugin,
    select_local_plugin_by_name_or_index,
    select_plugin_by_name_or_index,
    select_plugin_updates,
)
from fast_agent.plugins.provenance import format_revision_short
from fast_agent.utils.action_normalization import is_help_flag
from fast_agent.utils.async_utils import run_in_thread
from fast_agent.utils.text import strip_to_none

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fast_agent.command_actions.models import PluginCommandActionSpec
    from fast_agent.commands.context import CommandContext
    from fast_agent.plugins.models import (
        LocalPlugin,
        MarketplacePlugin,
        PluginPostUserTurnSpec,
        PluginUpdateInfo,
    )


@runtime_checkable
class _PluginCommandProvider(Protocol):
    def set_plugin_commands(
        self,
        commands: dict[str, "PluginCommandActionSpec"] | None,
        *,
        base_path: Path | None,
    ) -> None: ...


@runtime_checkable
class _PluginPostUserTurnProvider(Protocol):
    def set_plugin_post_user_turn(
        self,
        specs: Sequence["PluginPostUserTurnSpec"],
        *,
        config: Mapping[str, Mapping[str, object]],
    ) -> None: ...


@runtime_checkable
class _PluginCommandCatalogProvider(Protocol):
    @property
    def plugin_commands(self) -> dict[str, "PluginCommandActionSpec"] | None: ...

    @property
    def plugin_command_base_path(self) -> Path | None: ...


@dataclass(frozen=True, slots=True)
class _PluginInstallTarget:
    scope: PluginScope
    plugins_dir: Path
    config_path: Path


def _config_path_for_settings(ctx: CommandContext) -> Path:
    settings = ctx.resolve_settings()
    if settings._config_file:
        return Path(settings._config_file)
    return resolve_home_paths(settings).root / PREFERRED_CONFIG_FILENAME


def _format_plugin_keys(entry: LocalPlugin) -> str:
    if entry.manifest is None:
        return "-"
    labels = [
        f"{name}: {key}"
        for name, spec in entry.manifest.commands.items()
        if (key := strip_to_none(spec.key)) is not None
    ]
    return ", ".join(labels) if labels else "-"


def _append_plugin_summary(content: Text, entry: LocalPlugin) -> None:
    content.append("     ", style="dim")
    content.append(f"source: {format_display_path(entry.plugin_dir)}", style="dim green")
    content.append("\n")

    if entry.manifest is None:
        content.append("     ", style="dim")
        content.append(f"manifest: invalid: {entry.manifest_error}", style="yellow")
        content.append("\n")
        return

    commands = ", ".join(entry.manifest.commands) or "-"
    content.append("     ", style="dim")
    content.append(f"commands: {commands}", style="dim")
    content.append("\n")
    keys = _format_plugin_keys(entry)
    if keys != "-":
        content.append("     ", style="dim")
        content.append(f"keys: {keys}", style="dim")
        content.append("\n")


def _version_of(entry: LocalPlugin) -> str | None:
    return strip_to_none(entry.manifest.version) if entry.manifest is not None else None


def _compare_versions(a: str | None, b: str | None) -> str | None:
    """Return '<older'|'<same'|'<newer'|None comparing ``a`` to ``b``.

    ``None`` means no meaningful ordering (a side is missing/unparseable).
    """
    if a is None or b is None or a == b:
        return None
    try:
        from packaging.version import InvalidVersion, Version

        try:
            va, vb = Version(a), Version(b)
        except InvalidVersion:
            return None
        if va < vb:
            return "<older"
        if va > vb:
            return "<newer"
        return "<same"
    except Exception:
        return "<older" if a < b else "<newer" if a > b else "<same"


def _active_scope_for(
    name: str, *, home_enabled: Sequence[str], project_enabled: Sequence[str]
) -> str | None:
    # Load order is home first, then project overrides; project wins when
    # the name is enabled in the project scope.
    if name in project_enabled:
        return "project"
    if name in home_enabled:
        return "global"
    return None


def _format_local_plugins(*, plugins_dir: Path, plugins: Sequence[LocalPlugin]) -> Text:
    content = Text()
    append_heading(content, f"Plugins in {format_display_path(plugins_dir)}:")
    if not plugins:
        content.append_text(Text("No plugins installed.", style="yellow"))
        content.append("\n")
        content.append_text(
            Text(
                "Install with /plugins add <number|name> --global|--project",
                style="dim",
            )
        )
        return content

    for entry in plugins:
        append_indexed_name_line(content, entry.index, entry.name)
        _append_plugin_summary(content, entry)

        if entry.source is None:
            provenance = (
                f"invalid metadata: {entry.metadata_error}" if entry.metadata_error else "unmanaged"
            )
            content.append("     ", style="dim")
            content.append(f"provenance: {provenance}", style="dim")
            content.append("\n\n")
            continue

        source = entry.source
        provenance = format_source_provenance(source.repo_url, source.repo_ref, source.repo_path)
        content.append("     ", style="dim")
        content.append(f"provenance: {provenance}", style="dim")
        content.append("\n")
        content.append("     ", style="dim")
        content.append(
            f"installed: {format_installed_revision_display(source.installed_at, source.installed_revision)}",
            style="dim",
        )
        content.append("\n\n")

    content.append_text(Text("Browse marketplace plugins with /plugins available", style="dim"))
    content.append("\n")
    content.append_text(Text("Remove global plugins with /plugins remove <name>", style="dim"))
    content.append("\n")
    content.append_text(
        Text("Remove project plugins with /plugins remove <name> --project", style="dim")
    )
    return content


def _format_installed_plugins(
    *,
    roots: Sequence[tuple[str, Path]],
    scoped_plugins: Sequence[tuple[str, LocalPlugin]],
    home_enabled: Sequence[str],
    project_enabled: Sequence[str],
    active_plugin_commands: Sequence["PluginCommandActionSpec"],
    active_plugin_command_base_path: Path | None,
) -> Text:
    """Format every installed plugin across project + global scopes.

    Mirrors the CLI listing: shows which scope each plugin lives in, which
    copy is actually loaded for a duplicated name (project overrides global),
    and calls out earlier/later versions across the two scopes.
    """
    content = Text()
    append_heading(content, "Installed plugins:")
    for scope, root in roots:
        append_detail_line(
            content,
            f"{scope} plugins directory",
            format_display_path(root),
            value_style="dim",
        )
    content.append("\n")

    if not scoped_plugins:
        content.append_text(Text("No plugins installed.", style="yellow"))
        content.append("\n")
        content.append_text(
            Text(
                "Install with /plugins add <number|name> --global|--project",
                style="dim",
            )
        )
        return content

    # name -> list of (scope, entry) for all installed copies, in load order.
    by_name: dict[str, list[tuple[str, LocalPlugin]]] = {}
    for scope, entry in scoped_plugins:
        if entry.manifest is None:
            continue
        by_name.setdefault(entry.name, []).append((scope, entry))

    for index, (scope, entry) in enumerate(scoped_plugins, start=1):
        name = entry.name
        copies = by_name.get(name, ())
        active_scope = _active_scope_for(
            name, home_enabled=home_enabled, project_enabled=project_enabled
        )
        # A copy is loaded iff its scope is the winning scope for this name.
        is_active = active_scope == scope
        marker = None
        if len(copies) > 1 and active_scope is not None:
            marker = "active" if is_active else f"shadowed by {active_scope}"

        row = indexed_row(index)
        row.append(name, style="bright_blue bold")
        row.append("  ", style="dim")
        row.append(scope, style="dim cyan")
        if marker:
            row.append(" • ", style="dim")
            row.append(marker, style="green" if is_active else "dim")
        content.append_text(row)
        content.append("\n")
        _append_plugin_summary(content, entry)
        if entry.manifest is not None:
            active_commands = _active_commands_for_plugin(
                entry,
                active_plugin_commands=active_plugin_commands,
                active_plugin_command_base_path=active_plugin_command_base_path,
            )
            if active_commands:
                content.append("     ", style="dim")
                content.append(
                    f"active commands: {', '.join(f'/{name}' for name in active_commands)}",
                    style="green",
                )
                content.append("\n")
            version = _version_of(entry)
            if version is not None:
                content.append("     ", style="dim")
                content.append(f"version: {version}", style="dim")
                content.append("\n")

        if entry.source is not None:
            src = entry.source
            provenance = format_source_provenance(src.repo_url, src.repo_ref, src.repo_path)
            content.append("     ", style="dim")
            content.append(f"provenance: {provenance}", style="dim")
            content.append("\n")
            content.append("     ", style="dim")
            content.append(
                f"installed: {format_installed_revision_display(src.installed_at, src.installed_revision)}",
                style="dim",
            )
            content.append("\n")

        # Version comparison across scopes, only interesting when duplicated.
        other_pair = next(
            (pair for pair in copies if pair[1].plugin_dir != entry.plugin_dir),
            None,
        )
        if other_pair is not None and entry.manifest is not None:
            other_scope, other = other_pair
            mine = _version_of(entry)
            theirs = _version_of(other)
            rel = _compare_versions(mine, theirs)
            if rel is not None and rel != "<same":
                direction = "older" if rel == "<older" else "newer"
                content.append("     ", style="dim")
                content.append(
                    f"version differs: {mine} is {direction} than {other_scope} ({theirs})",
                    style="yellow",
                )
                content.append("\n")

        content.append("\n")

    content.append_text(Text("Browse marketplace plugins with /plugins available", style="dim"))
    content.append("\n")
    content.append_text(Text("Remove global plugins with /plugins remove <name>", style="dim"))
    content.append("\n")
    content.append_text(
        Text("Remove project plugins with /plugins remove <name> --project", style="dim")
    )
    content.append("\n")
    content.append_text(Text("Update both scopes with /plugins update", style="dim"))
    content.append("\n")
    content.append_text(
        Text(
            "Filter updates with --global or --project; indices stay as shown above",
            style="dim",
        )
    )
    return content


def _active_commands_for_plugin(
    entry: LocalPlugin,
    *,
    active_plugin_commands: Sequence["PluginCommandActionSpec"],
    active_plugin_command_base_path: Path | None,
) -> list[str]:
    if entry.manifest is None:
        return []

    manifest_handlers = {
        _normalized_handler_path(command.handler, base_path=None)
        for command in entry.manifest.commands.values()
    }
    return [
        command.name
        for command in active_plugin_commands
        if _normalized_handler_path(command.handler, base_path=active_plugin_command_base_path)
        in manifest_handlers
    ]


def _normalized_handler_path(handler: str, *, base_path: Path | None) -> Path | None:
    module, separator, _func = handler.rpartition(":")
    if not separator:
        return None
    path = Path(module)
    if not path.is_absolute() and base_path is not None:
        path = base_path / path
    return path.resolve()


def _format_marketplace_plugins(plugins: Sequence[MarketplacePlugin], *, source: str) -> Text:
    content = Text()
    append_heading(content, "Marketplace plugins:")
    content.append_text(Text(f"Registry: {source}", style="dim"))
    content.append("\n\n")

    current_bundle = None
    for index, entry in enumerate(plugins, 1):
        if entry.bundle_name and entry.bundle_name != current_bundle:
            current_bundle = entry.bundle_name
            append_heading(content, entry.bundle_name)

        append_indexed_name_line(content, index, entry.name)

        if entry.description:
            append_wrapped_text(content, entry.description, indent="     ")
        if entry.source_url:
            content.append("     ", style="dim")
            content.append(f"source: {entry.source_url}", style="dim green")
            content.append("\n")
        content.append("\n")

    return content


def _add_empty_plugins_registry_warning(
    outcome: CommandOutcome, url: str, *, agent_name: str
) -> None:
    content = Text()
    content.append_text(
        Text("No plugins found in the registry; registry unchanged.", style="yellow")
    )
    content.append("\n")
    content.append_text(Text(f"Registry: {url}", style="dim"))
    outcome.add_message(
        content,
        channel="warning",
        right_info="plugins",
        agent_name=agent_name,
    )


def _plugin_selection_options(plugins: Sequence[MarketplacePlugin]) -> list[str]:
    return unique_selection_options(
        option for entry in plugins for option in (entry.name, entry.install_dir_name)
    )


def _local_plugin_selection_options(plugins: Sequence[LocalPlugin]) -> list[str]:
    return unique_selection_options(
        option for entry in plugins for option in (entry.name, entry.plugin_dir.name)
    )


def _plugin_install_targets(ctx: CommandContext) -> dict[PluginScope, _PluginInstallTarget]:
    settings = ctx.resolve_settings()
    home_paths = resolve_home_paths(settings)
    targets: dict[PluginScope, _PluginInstallTarget] = {
        "project": _PluginInstallTarget(
            scope="project",
            plugins_dir=home_paths.plugins,
            config_path=_config_path_for_settings(ctx),
        )
    }
    global_home_value = strip_to_none(settings._fast_agent_global_plugin_home)
    if global_home_value is not None:
        global_home = Path(global_home_value).expanduser()
        targets["global"] = _PluginInstallTarget(
            scope="global",
            plugins_dir=global_home / "plugins",
            config_path=(
                find_config_in_directory(global_home) or global_home / PREFERRED_CONFIG_FILENAME
            ),
        )
    return targets


def _format_plugin_install_scopes(
    plugin_name: str,
    targets: Mapping[PluginScope, _PluginInstallTarget],
) -> Text:
    content = Text()
    append_heading(content, f"Install plugin: {plugin_name}")
    global_target = targets.get("global")
    if global_target is None:
        append_warning_line(content, "global: unavailable in this environment")
    else:
        content.append("  global", style="bright_blue bold")
        content.append(" (default)", style="green")
        content.append("  available across projects", style="dim")
        content.append("\n")
        append_detail_line(
            content,
            "location",
            format_display_path(global_target.plugins_dir),
            value_style="dim green",
        )
    project_target = targets["project"]
    content.append("  project", style="bright_blue bold")
    content.append("  active project only", style="dim")
    content.append("\n")
    append_detail_line(
        content,
        "location",
        format_display_path(project_target.plugins_dir),
        value_style="dim green",
    )
    return content


async def _select_plugin_install_target(
    ctx: CommandContext,
    outcome: CommandOutcome,
    *,
    plugin_name: str,
    requested_scope: PluginScope | None,
    interactive: bool,
    agent_name: str,
) -> _PluginInstallTarget | None:
    targets = _plugin_install_targets(ctx)
    if requested_scope is not None:
        target = targets.get(requested_scope)
        if target is None:
            outcome.add_message(
                "Global plugin installs are unavailable in this environment.",
                channel="error",
            )
        return target
    if not interactive:
        return targets.get("global") or targets["project"]

    default_scope: PluginScope = "global" if "global" in targets else "project"
    selected_scope = await prompt_selection_after_message(
        ctx,
        content=_format_plugin_install_scopes(plugin_name, targets),
        right_info="plugins",
        agent_name=agent_name,
        prompt="Install scope (global/project): ",
        options=[scope for scope in ("global", "project") if scope in targets],
        allow_cancel=True,
        default=default_scope,
    )
    if selected_scope not in ("global", "project"):
        return None
    return targets.get(selected_scope)


def _format_install_result(
    plugin_name: str,
    install_path: Path,
    config_path: Path,
    *,
    scope: PluginScope,
) -> Text:
    content = Text()
    content.append(f"Installed plugin: {plugin_name}", style="green")
    content.append("\n")
    content.append(f"scope: {scope}", style="dim green")
    content.append("\n")
    content.append(f"location: {format_display_path(install_path)}", style="dim green")
    content.append("\n")
    content.append(f"enabled in: {format_display_path(config_path)}", style="dim green")
    return content


def _add_plugin_install_guidance(
    outcome: CommandOutcome,
    *,
    agent_name: str,
) -> None:
    add_info_messages(
        outcome,
        (
            "Install globally (default) with `/plugins add <number|name>`.",
            "Install for this project with `/plugins add <number|name> --project`.",
        ),
        right_info="plugins",
        agent_name=agent_name,
    )


def _format_update_results(updates: Sequence[PluginUpdateInfo], *, title: str) -> Text:
    content = Text()
    append_heading(content, title)
    if not updates:
        append_warning_line(content, "No managed plugins found.")
        return content

    for update in updates:
        append_indexed_name_line(content, update.index, update.name)

        append_detail_line(
            content,
            "source",
            format_display_path(update.plugin_dir),
            value_style="dim green",
        )

        append_revision_line(
            content,
            update.current_revision,
            update.available_revision,
            format_revision=format_revision_short,
        )

        status = update_status_text(
            update.status,
            detail=update.detail,
        )

        append_status_line(content, status)
        content.append("\n")

    return content


def _plugin_updates_for_scope(
    updates: Sequence[PluginUpdateInfo],
    roots: Sequence[tuple[str, Path]],
    scope: PluginScope | None,
) -> list[PluginUpdateInfo]:
    if scope is None:
        return list(updates)
    scope_root = next((root.resolve() for name, root in roots if name == scope), None)
    if scope_root is None:
        return []
    return [update for update in updates if update.plugin_dir.parent == scope_root]


def _plugin_update_title(title: str, scope: PluginScope | None) -> str:
    return f"{title} ({scope or 'project + global'}):"


def _refresh_provider_plugins(
    ctx: CommandContext,
    config_path: Path,
    *,
    force_reload: bool = False,
) -> None:
    home_override: str | None = None
    no_home = False
    if ctx.settings is not None:
        no_home = ctx.settings._fast_agent_no_home
        if ctx.settings._fast_agent_home_source == "cli" and ctx.settings._fast_agent_home:
            home_override = ctx.settings._fast_agent_home
    settings = get_settings(
        config_path=str(config_path),
        home=home_override,
        no_home=no_home,
    )
    if ctx.settings is not None:
        ctx.settings._plugin_tools = settings._plugin_tools
        ctx.settings._plugin_post_user_turn = settings._plugin_post_user_turn
        ctx.settings._plugin_tool_call_review = settings._plugin_tool_call_review
        ctx.settings.plugins.config = {
            name: dict(values) for name, values in settings.plugins.config.items()
        }
        ctx.settings.plugins.tools_enabled = dict(settings.plugins.tools_enabled)
    provider = ctx.agent_provider
    if isinstance(provider, _PluginCommandProvider):
        provider.set_plugin_commands(settings.commands, base_path=config_path.parent)
    if isinstance(provider, _PluginPostUserTurnProvider):
        provider.set_plugin_post_user_turn(
            settings._plugin_post_user_turn,
            config=settings.plugins.config,
        )
    for agent in provider.registered_agents().values():
        if isinstance(agent, PluginToolsAware):
            agent.set_plugin_tools(
                settings._plugin_tools,
                config=settings.plugins.config,
                force_reload=force_reload,
            )


def _resolve_enabled_plugin_manifest(
    ctx: CommandContext,
    plugin_name: str,
) -> tuple[bool, bool, bool]:
    """Return ``(is_enabled, enabled_in_project, manifest_tools_enabled)`` for a plugin."""
    settings = ctx.resolve_settings()
    home_enabled, project_enabled = enabled_plugins_by_scope(settings)
    in_project = plugin_name in project_enabled
    in_home = plugin_name in home_enabled
    if not (in_project or in_home):
        return False, False, True

    home_paths = resolve_home_paths(settings)
    roots = dict(installed_plugin_roots(settings, project_plugins=home_paths.plugins))
    search_roots: list[Path] = []
    if in_project and "project" in roots:
        search_roots.append(roots["project"])
    if in_home and "global" in roots:
        search_roots.append(roots["global"])
    for root in search_roots:
        for entry in list_local_plugins(destination_root=root):
            if entry.manifest is not None and entry.manifest.name == plugin_name:
                return True, in_project, entry.manifest.tools_enabled
    return True, in_project, True


async def get_plugin_tools_state(
    ctx: CommandContext,
    *,
    plugin_name: str,
) -> PluginToolsState:
    """Inspect whether an enabled plugin's tools are currently exposed to agents."""
    is_enabled, _in_project, manifest_default = _resolve_enabled_plugin_manifest(ctx, plugin_name)
    if not is_enabled:
        raise ValueError(f"Plugin '{plugin_name}' is not enabled.")
    settings = ctx.resolve_settings()
    effective_enabled = settings.plugins.tools_enabled.get(plugin_name, manifest_default)
    tool_names = tuple(
        spec.name for spec in settings._plugin_tools if spec.plugin_name == plugin_name
    )
    return PluginToolsState(
        plugin_name=plugin_name,
        enabled=effective_enabled,
        tool_names=tool_names,
        config_path=None,
    )


async def set_plugin_tools_enabled(
    ctx: CommandContext,
    *,
    plugin_name: str,
    enabled: bool,
) -> PluginToolsState:
    """Persist and immediately apply a plugin's tool-exposure state on live agents."""
    is_enabled, in_project, _manifest_default = _resolve_enabled_plugin_manifest(ctx, plugin_name)
    if not is_enabled:
        raise ValueError(f"Plugin '{plugin_name}' is not enabled.")

    targets = _plugin_install_targets(ctx)
    project_config = targets["project"].config_path
    global_target = targets.get("global")
    if (
        in_project
        or global_target is None
        or has_plugin_tools_enabled_override_in_config(project_config, plugin_name)
    ):
        target_config = project_config
    else:
        target_config = global_target.config_path

    set_plugin_tools_enabled_in_config(target_config, plugin_name, enabled)
    _refresh_provider_plugins(ctx, project_config, force_reload=False)

    refreshed_settings = ctx.resolve_settings()
    effective_enabled = refreshed_settings.plugins.tools_enabled.get(
        plugin_name,
        _manifest_default,
    )
    tool_names = tuple(
        spec.name for spec in refreshed_settings._plugin_tools if spec.plugin_name == plugin_name
    )
    return PluginToolsState(
        plugin_name=plugin_name,
        enabled=effective_enabled,
        tool_names=tool_names,
        config_path=target_config,
    )


async def handle_list_plugins(ctx: CommandContext, *, agent_name: str) -> CommandOutcome:
    outcome = CommandOutcome()
    settings = ctx.resolve_settings()
    home_paths = resolve_home_paths(settings)
    roots = installed_plugin_roots(settings, project_plugins=home_paths.plugins)
    scoped_plugins: list[tuple[str, LocalPlugin]] = []
    for scope, plugin_root in roots:
        for entry in list_local_plugins(destination_root=plugin_root):
            scoped_plugins.append((scope, entry))
    home_enabled, project_enabled = enabled_plugins_by_scope(settings)
    outcome.add_message(
        _format_installed_plugins(
            roots=roots,
            scoped_plugins=scoped_plugins,
            home_enabled=home_enabled,
            project_enabled=project_enabled,
            active_plugin_commands=_session_plugin_commands(ctx),
            active_plugin_command_base_path=_session_plugin_command_base_path(ctx),
        ),
        right_info="plugins",
        agent_name=agent_name,
    )
    return outcome


def _session_plugin_commands(ctx: CommandContext) -> list["PluginCommandActionSpec"]:
    provider = ctx.agent_provider
    if not isinstance(provider, _PluginCommandCatalogProvider):
        return []
    return list((provider.plugin_commands or {}).values())


def _session_plugin_command_base_path(ctx: CommandContext) -> Path | None:
    provider = ctx.agent_provider
    if not isinstance(provider, _PluginCommandCatalogProvider):
        return None
    return provider.plugin_command_base_path


def handle_plugins_help(*, agent_name: str) -> CommandOutcome:
    outcome = CommandOutcome()
    outcome.add_message(
        "\n".join(command_usage_lines("plugins")),
        right_info="plugins",
        agent_name=agent_name,
    )
    return outcome


async def handle_list_marketplace_plugins(
    ctx: CommandContext,
    *,
    agent_name: str,
) -> CommandOutcome:
    outcome = CommandOutcome()
    marketplace_url = get_marketplace_url(ctx.resolve_settings())
    try:
        plugins, source = await fetch_marketplace_plugins_with_source(marketplace_url)
    except Exception as exc:
        outcome.add_message(f"Failed to load marketplace: {exc}", channel="error")
        return outcome

    if not plugins:
        outcome.add_message("No plugins found in the marketplace.", channel="warning")
        return outcome

    outcome.add_message(
        _format_marketplace_plugins(plugins, source=source),
        right_info="plugins",
        agent_name=agent_name,
    )
    _add_plugin_install_guidance(outcome, agent_name=agent_name)
    return outcome


async def _select_plugin_for_add(
    ctx: CommandContext,
    outcome: CommandOutcome,
    *,
    plugins: Sequence[MarketplacePlugin],
    source: str,
    agent_name: str,
    argument: str | None,
    interactive: bool,
) -> str | None:
    selection = optional_selector(argument)
    if selection:
        return selection

    content = _format_marketplace_plugins(plugins, source=source)
    if not interactive:
        outcome.add_message(content, right_info="plugins", agent_name=agent_name)
        _add_plugin_install_guidance(outcome, agent_name=agent_name)
        return None

    return await prompt_selection_after_message(
        ctx,
        content=content,
        right_info="plugins",
        agent_name=agent_name,
        prompt="Install plugin by number or name (empty to cancel): ",
        options=_plugin_selection_options(plugins),
        allow_cancel=True,
    )


async def handle_add_plugin(
    ctx: CommandContext,
    *,
    agent_name: str,
    argument: str | None,
    interactive: bool = True,
) -> CommandOutcome:
    outcome = CommandOutcome()
    parsed = parse_add_argument(
        argument,
        allow_skills_dir=False,
        allow_force=False,
        allow_scope=True,
    )
    if parsed.error is not None:
        outcome.add_message(parsed.error, channel="warning")
        return outcome
    settings = ctx.resolve_settings()
    if ctx.no_home or settings._fast_agent_no_home:
        outcome.add_message(
            "Plugin installs are disabled in no_home mode.",
            channel="error",
        )
        return outcome
    active_config_path = _config_path_for_settings(ctx)
    marketplace_url = parsed.registry or get_marketplace_url(settings)

    try:
        plugins, source = await fetch_marketplace_plugins_with_source(marketplace_url)
    except Exception as exc:
        outcome.add_message(f"Failed to load marketplace: {exc}", channel="error")
        return outcome

    if not plugins:
        outcome.add_message("No plugins found in the marketplace.", channel="warning")
        return outcome

    selection = await _select_plugin_for_add(
        ctx,
        outcome,
        plugins=plugins,
        source=source,
        agent_name=agent_name,
        argument=parsed.selector,
        interactive=interactive,
    )
    if selection is None:
        return outcome

    selected = select_plugin_by_name_or_index(plugins, selection)
    if selected is None:
        outcome.add_message(f"Plugin not found: {selection}", channel="error")
        add_info_messages(
            outcome,
            ("Run `/plugins available` to browse plugins.",),
            right_info="plugins",
            agent_name=agent_name,
        )
        return outcome

    target = await _select_plugin_install_target(
        ctx,
        outcome,
        plugin_name=selected.name,
        requested_scope=parsed.scope,
        interactive=interactive,
        agent_name=agent_name,
    )
    if target is None:
        return outcome

    try:
        install_path = await run_in_thread(
            install_marketplace_plugin_sync,
            selected,
            destination_root=target.plugins_dir,
        )
        manifest = load_plugin_manifest(install_path)
        enable_plugin_in_config(target.config_path, manifest.name)
        _refresh_provider_plugins(ctx, active_config_path)
    except Exception as exc:
        outcome.add_message(f"Failed to install plugin: {exc}", channel="error")
        return outcome

    outcome.add_message(
        _format_install_result(
            manifest.name,
            install_path,
            target.config_path,
            scope=target.scope,
        ),
        right_info="plugins",
        agent_name=agent_name,
    )
    return outcome


async def handle_remove_plugin(
    ctx: CommandContext,
    *,
    agent_name: str,
    argument: str | None,
    interactive: bool = True,
) -> CommandOutcome:
    outcome = CommandOutcome()
    parsed = parse_remove_argument(argument, allow_scope=True)
    if parsed.error is not None:
        outcome.add_message(parsed.error, channel="warning")
        return outcome

    settings = ctx.resolve_settings()
    if ctx.no_home or settings._fast_agent_no_home:
        outcome.add_message(
            "Plugin removal is disabled in no_home mode.",
            channel="error",
        )
        return outcome

    targets = _plugin_install_targets(ctx)
    if parsed.scope is not None:
        target = targets.get(parsed.scope)
        if target is None:
            outcome.add_message(
                "Global plugin installs are unavailable in this environment.",
                channel="error",
            )
            return outcome
    else:
        target = targets.get("global") or targets["project"]

    active_config_path = _config_path_for_settings(ctx)
    plugins = list_local_plugins(destination_root=target.plugins_dir)

    if not plugins:
        outcome.add_message("No local plugins to remove.", channel="warning")
        return outcome

    selection = parsed.selector
    if not selection:
        content = _format_local_plugins(plugins_dir=target.plugins_dir, plugins=plugins)
        scope_flag = " --project" if target.scope == "project" else ""
        if not interactive:
            outcome.add_message(content, right_info="plugins", agent_name=agent_name)
            add_info_messages(
                outcome,
                (f"Remove with `/plugins remove <number|name>{scope_flag}`.",),
                right_info="plugins",
                agent_name=agent_name,
            )
            return outcome

        selection = await prompt_selection_after_message(
            ctx,
            content=content,
            right_info="plugins",
            agent_name=agent_name,
            prompt="Remove plugin by number or name (empty to cancel): ",
            options=_local_plugin_selection_options(plugins),
            allow_cancel=True,
        )
        if selection is None:
            return outcome

    selected = select_local_plugin_by_name_or_index(plugins, selection)
    if selected is None:
        outcome.add_message(f"Plugin not found: {selection}", channel="error")
        return outcome

    try:
        remove_local_plugin(selected.plugin_dir, destination_root=target.plugins_dir)
        disable_plugin_in_config(target.config_path, selected.name)
        _refresh_provider_plugins(ctx, active_config_path)
    except Exception as exc:
        outcome.add_message(f"Failed to remove plugin: {exc}", channel="error")
        return outcome

    add_info_messages(
        outcome,
        (f"Removed plugin: {selected.name}",),
        right_info="plugins",
        agent_name=agent_name,
    )
    return outcome


async def handle_update_plugin(
    ctx: CommandContext,
    *,
    agent_name: str,
    argument: str | None,
) -> CommandOutcome:
    outcome = CommandOutcome()

    parsed = parse_update_argument(argument, allow_scope=True)
    if parsed.error:
        outcome.add_message(parsed.error, channel="error")
        return outcome

    settings = ctx.resolve_settings()
    if ctx.no_home or settings._fast_agent_no_home:
        outcome.add_message(
            "Plugin updates are disabled in no_home mode.",
            channel="error",
        )
        return outcome

    home_paths = resolve_home_paths(settings)
    roots = installed_plugin_roots(settings, project_plugins=home_paths.plugins)
    scoped_roots = roots
    if parsed.scope is not None and all(scope != parsed.scope for scope, _ in roots):
        global_home_value = (
            strip_to_none(settings._fast_agent_global_plugin_home)
            if parsed.scope == "global"
            else None
        )
        if global_home_value is not None:
            scoped_roots = [("global", Path(global_home_value).expanduser() / "plugins")]
        else:
            outcome.add_message(
                f"Plugin {parsed.scope} scope is unavailable.",
                channel="error",
            )
            return outcome
    all_updates = await run_in_thread(
        check_plugin_updates_in_roots,
        destination_roots=[root for _, root in roots],
    )
    updates = _plugin_updates_for_scope(all_updates, scoped_roots, parsed.scope)

    if parsed.selector is not None and parsed.selector.strip().lower() != "all":
        selected = select_plugin_updates(updates, parsed.selector)
        if not selected:
            scope_suffix = f" in {parsed.scope} scope" if parsed.scope is not None else ""
            outcome.add_message(
                f"Plugin not found{scope_suffix}: {parsed.selector}",
                channel="error",
            )
            return outcome
    else:
        selected = updates

    if parsed.check:
        apply_hint = (
            "Apply with `/plugins update [<number|name|all>] [--global|--project] [--force]`."
        )
        outcome.add_message(
            _format_update_results(
                selected,
                title=_plugin_update_title("Plugin update check", parsed.scope),
            ),
            right_info="plugins",
            agent_name=agent_name,
        )
        add_info_messages(
            outcome,
            (apply_hint,),
            right_info="plugins",
            agent_name=agent_name,
        )
        return outcome

    if not selected:
        outcome.add_message(
            _format_update_results(
                [],
                title=_plugin_update_title("Plugin update results", parsed.scope),
            ),
            right_info="plugins",
            agent_name=agent_name,
        )
        return outcome

    applied = await run_in_thread(apply_plugin_updates, selected, force=parsed.force)
    outcome.add_message(
        _format_update_results(
            applied,
            title=_plugin_update_title("Plugin update results", parsed.scope),
        ),
        right_info="plugins",
        agent_name=agent_name,
    )
    if any(is_update_applied(update.status) for update in applied):
        _refresh_provider_plugins(ctx, _config_path_for_settings(ctx), force_reload=True)
    return outcome


async def handle_set_plugins_registry(
    ctx: CommandContext,
    *,
    argument: str | None,
    agent_name: str,
) -> CommandOutcome:
    outcome = CommandOutcome()
    settings = ctx.resolve_settings()
    configured_urls = resolve_registries(settings)

    registry_arg = optional_selector(argument)
    if registry_arg is None:
        current = get_marketplace_url(settings)
        content = Text()
        for index, url in enumerate(configured_urls, 1):
            append_indexed_current_line(content, index, url, is_current=url == current)
        content.append("\n")
        content.append_text(Text("Usage: /plugins registry <number|url|path>", style="dim"))
        outcome.add_message(content, right_info="plugins", agent_name=agent_name)
        return outcome

    resolved = resolve_registry_argument(registry_arg, configured_urls)
    if resolved.warning is not None:
        outcome.add_message(resolved.warning, channel="warning")
        return outcome
    if resolved.url is None:
        return outcome
    url = resolved.url

    try:
        plugins, resolved_url = await fetch_marketplace_plugins_with_source(url)
    except Exception as exc:
        outcome.add_message(f"Failed to load registry: {exc}", channel="error")
        return outcome

    if not plugins:
        _add_empty_plugins_registry_warning(outcome, url, agent_name=agent_name)
        return outcome

    plugins_settings = settings.plugins
    plugins_settings.marketplace_url = resolved_url

    content = Text()
    if resolved_url != url:
        content.append_text(Text(f"Resolved from: {url}", style="dim"))
        content.append("\n")
    content.append_text(Text(f"Registry set to: {resolved_url}", style="green"))
    content.append("\n")
    content.append_text(Text(f"Plugins discovered: {len(plugins)}", style="dim"))
    outcome.add_message(content, right_info="plugins", agent_name=agent_name)
    return outcome


type _PluginsActionHandler = Callable[
    ["CommandContext", str, str | None],
    Awaitable[CommandOutcome],
]


async def _handle_plugins_list_action(
    ctx: "CommandContext",
    agent_name: str,
    _argument: str | None,
) -> CommandOutcome:
    return await handle_list_plugins(ctx, agent_name=agent_name)


async def _handle_plugins_available_action(
    ctx: "CommandContext",
    agent_name: str,
    _argument: str | None,
) -> CommandOutcome:
    return await handle_list_marketplace_plugins(ctx, agent_name=agent_name)


async def _handle_plugins_update_action(
    ctx: "CommandContext",
    agent_name: str,
    argument: str | None,
) -> CommandOutcome:
    return await handle_update_plugin(ctx, agent_name=agent_name, argument=argument)


async def _handle_plugins_registry_action(
    ctx: "CommandContext",
    agent_name: str,
    argument: str | None,
) -> CommandOutcome:
    return await handle_set_plugins_registry(
        ctx,
        argument=argument,
        agent_name=agent_name,
    )


_PLUGINS_ACTION_HANDLERS: dict[str, _PluginsActionHandler] = {
    "list": _handle_plugins_list_action,
    "available": _handle_plugins_available_action,
    "update": _handle_plugins_update_action,
    "registry": _handle_plugins_registry_action,
}


async def handle_plugins_command(
    ctx: CommandContext,
    *,
    agent_name: str,
    action: str | None,
    argument: str | None,
    interactive: bool = True,
) -> CommandOutcome:
    normalized = normalize_command_action("plugins", action)

    if is_help_flag(action) or is_help_flag(argument):
        return handle_plugins_help(agent_name=agent_name)

    if normalized == "add":
        return await handle_add_plugin(
            ctx,
            agent_name=agent_name,
            argument=argument,
            interactive=interactive,
        )

    if normalized == "remove":
        return await handle_remove_plugin(
            ctx,
            agent_name=agent_name,
            argument=argument,
            interactive=interactive,
        )

    handler = _PLUGINS_ACTION_HANDLERS.get(normalized)
    if handler is not None:
        return await handler(ctx, agent_name, argument)

    outcome = CommandOutcome()
    outcome.add_message(
        format_unknown_command_action("plugins", normalized),
        channel="warning",
        right_info="plugins",
        agent_name=agent_name,
    )
    add_info_messages(
        outcome,
        ("\n".join(command_usage_lines("plugins")),),
        right_info="plugins",
        agent_name=agent_name,
    )
    return outcome
