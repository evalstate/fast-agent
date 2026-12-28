"""Rich tables, panels, badges, and JSON/text output renderers for CLI checks."""

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from fast_agent.cli.checks.records import (
    AgentCardEntryRecord,
    CheckSummaryReport,
    CodexOAuthCheckRecord,
    ConfigFileShowReport,
    ConfigParseDiagnostic,
    CuratedModelRow,
    EnvironmentCheckRecord,
    EnvironmentRow,
    KnownModelRow,
    McpOAuthMode,
    McpServerCheckRecord,
    McpTokenState,
    ModelSecretRequirementsReport,
    ModelsOverviewReport,
    ProviderModelCatalogReport,
    ProviderStatusRow,
    SecretsParseDiagnostic,
    SettingsTableRow,
)
from fast_agent.cli.checks.text_utils import (
    format_step_interval,
    relative_summary_path,
    truncate_summary_text,
)
from fast_agent.cli.codex_oauth_display import (
    codex_oauth_expiry_display,
    codex_oauth_source_display,
)
from fast_agent.core.keyring_utils import KeyringStatus
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.a3_headers import build_a3_section_header
from fast_agent.ui.console import console
from fast_agent.utils.count_display import plural_label


def print_section_header(
    title: str,
    color: str = "blue",
    *,
    out_console: Console = console,
) -> None:
    """Render section headers with compact a3 styling."""
    header = build_a3_section_header(title, color=color, include_dot=False)
    out_console.print()
    out_console.print(header)
    out_console.print()


def emit_config_parse_diagnostics(
    diagnostic: ConfigParseDiagnostic,
    *,
    out_console: Console = console,
) -> None:
    if diagnostic.diagnostics_warning is not None:
        out_console.print(
            "[yellow]Warning:[/yellow] Invalid mcp.diagnostics configuration; using defaults."
        )
        out_console.print(f"[yellow]Details:[/yellow] {diagnostic.diagnostics_warning}")
    if diagnostic.parse_error is not None:
        out_console.print(f"[red]Error parsing configuration file:[/red] {diagnostic.parse_error}")


def emit_secrets_parse_diagnostics(
    diagnostic: SecretsParseDiagnostic,
    *,
    out_console: Console = console,
) -> None:
    if diagnostic.parse_error is not None:
        out_console.print(
            f"[yellow]Warning:[/yellow] Error parsing secrets file: {diagnostic.parse_error}"
        )


def bool_to_symbol(value: object) -> str:
    return "[bold green]✓[/bold green]" if value else "[bold red]✗[/bold red]"


def format_keyring_status(keyring_status: KeyringStatus) -> str:
    if not keyring_status.available:
        return "[red]not available[/red]"
    if not keyring_status.writable:
        return f"[yellow]{keyring_status.name} (not writable)[/yellow]"
    return f"[green]{keyring_status.name}[/green]"


def adjacent_settings_pairs(
    rows: Sequence[SettingsTableRow],
) -> list[tuple[SettingsTableRow, SettingsTableRow | None]]:
    row_iter = iter(rows)
    return [(left, right) for left, right in zip_longest(row_iter, row_iter) if left is not None]


def split_provider_status_rows(
    api_keys: dict[str, dict[str, str]],
) -> list[tuple[ProviderStatusRow, ProviderStatusRow | None]]:
    providers = list(api_keys.items())
    mid_point = (len(providers) + 1) // 2
    return list(zip_longest(providers[:mid_point], providers[mid_point:]))


def format_provider_row(provider: str, status: Mapping[str, str]) -> tuple[str, str, str, str]:
    if status["env"] and status["config"]:
        env_status = "[yellow]✓[/yellow]"
    elif status["env"]:
        env_status = "[bold green]✓[/bold green]"
    else:
        env_status = "[dim]✗[/dim]"

    config_status = "[bold green]✓[/bold green]" if status["config"] else "[dim]✗[/dim]"

    if status["config"]:
        active = f"[bold green]{status['config']}[/bold green]"
    elif status["env"]:
        active = f"[bold green]{status['env']}[/bold green]"
    elif provider == "generic":
        active = "[green]ollama (default)[/green]"
    elif provider == "openresponses":
        active = "[green]none (default)[/green]"
    else:
        active = "[dim]Not configured[/dim]"

    display_name = Provider(provider).display_name
    return display_name, env_status, config_status, active


def format_environment_row(record: EnvironmentCheckRecord) -> EnvironmentRow:
    if record.is_config_error:
        return ("config", "-", "", f"[orange_red1]{record.error}[/orange_red1]")

    default_marker = "[green]yes[/green]" if record.is_default else ""
    if record.error is not None:
        status = f"[orange_red1]{record.error}[/orange_red1] [dim]Valid names: {record.valid_names}[/dim]"
    else:
        status = f"[green]valid[/green] ({record.runtime_detail})"
    return (record.name, record.environment_type, default_marker, status)


def _build_application_settings_rows(
    config_summary: Mapping[str, Any],
) -> list[SettingsTableRow]:
    logger = config_summary.get("logger", {})

    timeline_settings = config_summary.get("timeline", {})
    timeline_enabled = timeline_settings.get("enabled", True)
    timeline_steps = timeline_settings.get("steps", 20)
    timeline_step_seconds = timeline_settings.get("step_seconds", 30)

    return [
        ("Log Level", logger.get("level", "warning (default)")),
        ("Log Type", logger.get("type", "file (default)")),
        ("Streaming Mode", f"[green]{logger.get('streaming', 'markdown')}[/green]"),
        ("Theme File", logger.get("theme_file") or "[dim]default[/dim]"),
        ("Code Theme", f"[green]{logger.get('code_theme', 'native')}[/green]"),
        (
            "Patch Preview Lines",
            (
                "[dim]unlimited[/dim]"
                if logger.get("apply_patch_preview_max_lines") is None
                else f"[green]{logger.get('apply_patch_preview_max_lines')}[/green]"
            ),
        ),
        ("Streaming Display", bool_to_symbol(logger.get("streaming_display", True))),
        ("Syntax Fences", bool_to_symbol(logger.get("render_fences_with_syntax", True))),
        ("Wrap Code", bool_to_symbol(logger.get("code_word_wrap", True))),
        ("Progress Display", bool_to_symbol(logger.get("progress_display", True))),
        ("Show Chat", bool_to_symbol(logger.get("show_chat", True))),
        ("Show Tools", bool_to_symbol(logger.get("show_tools", True))),
        ("Truncate Tools", bool_to_symbol(logger.get("truncate_tools", True))),
        ("Enable Markup", bool_to_symbol(logger.get("enable_markup", True))),
        ("Prompt Marks", bool_to_symbol(logger.get("enable_prompt_marks", False))),
        ("MCP Diagnostics", bool_to_symbol(timeline_enabled)),
        ("Timeline Steps", f"[green]{timeline_steps}[/green]"),
        (
            "Timeline Interval",
            f"[green]{format_step_interval(timeline_step_seconds)}[/green]",
        ),
    ]


def render_environment_summary(
    report: CheckSummaryReport,
    *,
    out_console: Console = console,
) -> None:
    header_title = f"fast-agent v{report.fastagent_version} ({report.system_info['platform']})"
    print_section_header(header_title, color="blue", out_console=out_console)

    config_path = report.config_files["config"]
    secrets_path = report.config_files["secrets"]
    env_table = Table(show_header=False, box=None)
    env_table.add_column("Setting", style="white")
    env_table.add_column("Value")

    python_version = ".".join(report.system_info["python_version"].split(".")[:3])
    env_table.add_row("Python Version", f"[green]{python_version}[/green]")
    env_table.add_row("Python Path", f"[green]{report.system_info['python_path']}[/green]")

    secrets_status = report.secrets_summary.get("status", "not_found")
    if secrets_status == "not_found":
        env_table.add_row("Secrets File", "[yellow]Not found[/yellow]")
    elif secrets_status == "error":
        env_table.add_row("Secrets File", f"[orange_red1]Errors[/orange_red1] ({secrets_path})")
        env_table.add_row(
            "Secrets Error",
            f"[orange_red1]{report.secrets_summary.get('error', 'Unknown error')}[/orange_red1]",
        )
    else:
        env_table.add_row("Secrets File", f"[green]Found[/green] ({secrets_path})")

    config_status = report.config_summary.get("status", "not_found")
    if config_status == "not_found":
        env_table.add_row("Config File", "[red]Not found[/red]")
    elif config_status == "error":
        env_table.add_row("Config File", f"[orange_red1]Errors[/orange_red1] ({config_path})")
        env_table.add_row(
            "Config Error",
            f"[orange_red1]{report.config_summary.get('error', 'Unknown error')}[/orange_red1]",
        )
    else:
        env_table.add_row("Config File", f"[green]Found[/green] ({config_path})")
        default_model_value = report.config_summary.get("default_model")
        default_model_display = (
            f"[green]{default_model_value}[/green]"
            if default_model_value
            else "[yellow]Not configured[/yellow]"
        )
        env_table.add_row("Default Model", default_model_display)

    if report.effective_settings_error:
        env_table.add_row("Effective Config", "[orange_red1]Errors[/orange_red1]")
        env_table.add_row(
            "Effective Error",
            f"[orange_red1]{report.effective_settings_error}[/orange_red1]",
        )

    env_table.add_row("Keyring Backend", format_keyring_status(report.keyring_status))
    out_console.print(env_table)


def render_application_settings(
    config_summary: Mapping[str, Any],
    *,
    out_console: Console = console,
) -> None:
    logger_table = Table(show_header=True, box=None)
    logger_table.add_column("Setting", style="white", header_style="bold bright_white")
    logger_table.add_column("Value", header_style="bold bright_white")
    logger_table.add_column("Setting", style="white", header_style="bold bright_white")
    logger_table.add_column("Value", header_style="bold bright_white")

    for left_row, right_row in adjacent_settings_pairs(
        _build_application_settings_rows(config_summary)
    ):
        left_setting, left_value = left_row
        if left_setting in {"Log Level", "Log Type"}:
            left_value = f"[green]{left_value}[/green]"

        if right_row is not None:
            right_setting, right_value = right_row
            if right_setting in {"Log Level", "Log Type"}:
                right_value = f"[green]{right_value}[/green]"
            logger_table.add_row(left_setting, left_value, right_setting, right_value)
        else:
            logger_table.add_row(left_setting, left_value, "", "")

    print_section_header("Application Settings", color="blue", out_console=out_console)
    out_console.print(logger_table)


def render_environments_panel(
    report: CheckSummaryReport,
    *,
    out_console: Console = console,
) -> None:
    print_section_header("Environments", color="blue", out_console=out_console)
    table = Table(show_header=True, header_style="bold")
    table.add_column("Name", style="cyan")
    table.add_column("Type")
    table.add_column("Default")
    table.add_column("Status")

    for record in report.environments:
        table.add_row(*format_environment_row(record))

    out_console.print(table)


def render_model_overlay_notices(
    report: CheckSummaryReport,
    *,
    out_console: Console = console,
) -> None:
    if not report.overlay_preset_collision_messages:
        return

    print_section_header("Model Overlays", color="blue", out_console=out_console)
    for message in report.overlay_preset_collision_messages:
        out_console.print(f"[cyan]Info:[/cyan] {message}")


def render_api_keys_panel(
    api_keys: dict[str, dict[str, str]],
    *,
    out_console: Console = console,
) -> None:
    keys_table = Table(show_header=True, box=None)
    for title, style, justify in (
        ("Provider", "white", None),
        ("Env", None, "center"),
        ("Config", None, "center"),
        ("Active Key", "green", None),
        ("Provider", "white", None),
        ("Env", None, "center"),
        ("Config", None, "center"),
        ("Active Key", "green", None),
    ):
        if style is not None and justify is not None:
            keys_table.add_column(
                title,
                style=style,
                justify=justify,
                header_style="bold bright_white",
            )
        elif style is not None:
            keys_table.add_column(
                title,
                style=style,
                header_style="bold bright_white",
            )
        elif justify is not None:
            keys_table.add_column(
                title,
                justify=justify,
                header_style="bold bright_white",
            )
        else:
            keys_table.add_column(title, header_style="bold bright_white")

    for left_row, right_row in split_provider_status_rows(api_keys):
        left_provider, left_status = left_row
        left_data = format_provider_row(left_provider, left_status)
        if right_row is not None:
            right_provider, right_status = right_row
            right_data = format_provider_row(right_provider, right_status)
            keys_table.add_row(*left_data, *right_data)
        else:
            keys_table.add_row(*left_data, "", "", "", "")

    print_section_header("API Keys", color="blue", out_console=out_console)
    out_console.print(keys_table)
    out_console.print(
        "[dim]Use [cyan]fast-agent check models[/cyan] to see/configure models.[/dim]"
    )


def render_codex_oauth_panel(
    codex_oauth: CodexOAuthCheckRecord,
    keyring_status: KeyringStatus,
    *,
    out_console: Console = console,
) -> None:
    if not codex_oauth.available:
        return

    codex_table = Table(show_header=True, box=None)
    codex_table.add_column("Token", style="white", header_style="bold bright_white")
    codex_table.add_column("Source", style="white", header_style="bold bright_white")
    codex_table.add_column("Expires", style="white", header_style="bold bright_white")
    codex_table.add_column("Keyring", style="white", header_style="bold bright_white")

    if not codex_oauth.present:
        token_display = "[dim]Not configured[/dim]"
        source_display = "[dim]-[/dim]"
        expires_display = "[dim]-[/dim]"
    else:
        status_mapping: dict[str, object] = {
            "present": True,
            "source": codex_oauth.source,
            "expires_at": codex_oauth.expires_at,
            "expired": codex_oauth.expired,
        }
        token_display = "[bold green]OAuth token[/bold green]"
        source_display = codex_oauth_source_display(status_mapping)
        expires_display = codex_oauth_expiry_display(status_mapping, datetime_type=datetime)

    codex_table.add_row(
        token_display,
        source_display,
        expires_display,
        format_keyring_status(keyring_status),
    )
    print_section_header("Codex OAuth", color="blue", out_console=out_console)
    out_console.print(codex_table)


def _display_mcp_server_target(server: McpServerCheckRecord) -> str:
    command_url = (
        server.command if server.transport == "STDIO" else server.url
    ) or "[dim]Not configured[/dim]"
    if "Not configured" in command_url:
        return command_url
    return f"[green]{command_url}[/green]"


def _format_mcp_oauth_mode(mode: McpOAuthMode) -> str:
    if mode == "enabled":
        return "[green]on[/green]"
    if mode == "disabled":
        return "[dim]off[/dim]"
    return "[dim]-[/dim]"


def _format_mcp_token_state(state: McpTokenState) -> str:
    if state == "present":
        return "[bold green]✓[/bold green]"
    if state == "missing":
        return "[dim]✗[/dim]"
    if state == "keyring_unavailable":
        return "[red]not available[/red]"
    if state == "keyring_unwritable":
        return "[yellow]not writable[/yellow]"
    if state == "memory":
        return "[yellow]memory[/yellow]"
    return "[dim]n/a[/dim]"


def render_mcp_servers_panel(
    report: CheckSummaryReport,
    *,
    out_console: Console = console,
) -> None:
    if not report.mcp_servers:
        return

    servers_table = Table(show_header=True, box=None)
    servers_table.add_column("Name", style="white", header_style="bold bright_white")
    servers_table.add_column("Transport", style="white", header_style="bold bright_white")
    servers_table.add_column("Command/URL", header_style="bold bright_white")
    servers_table.add_column("OAuth", header_style="bold bright_white")
    servers_table.add_column("Token", header_style="bold bright_white")

    for server in report.mcp_servers:
        servers_table.add_row(
            server.name,
            server.transport,
            _display_mcp_server_target(server),
            _format_mcp_oauth_mode(server.oauth_mode),
            _format_mcp_token_state(server.token_state),
        )

    print_section_header("MCP Servers", color="blue", out_console=out_console)
    out_console.print(servers_table)


def render_skills_panel(
    report: CheckSummaryReport,
    *,
    out_console: Console = console,
) -> None:
    print_section_header("Agent Skills", color="blue", out_console=out_console)
    if not report.skills_dirs:
        out_console.print(
            "[dim]Agent Skills not configured. Go to https://fast-agent.ai/agents/skills/[/dim]"
        )
        return

    if len(report.skills_dirs) == 1:
        directory_display = relative_summary_path(report.search_root, report.skills_dirs[0])
        out_console.print(f"Directory: [green]{directory_display}[/green]")
    else:
        out_console.print("Directories:")
        for directory in report.skills_dirs:
            relative = relative_summary_path(report.search_root, directory)
            out_console.print(f"- [green]{relative}[/green]")

    if not report.skills_manifests and not report.skill_errors:
        out_console.print("[yellow]No skills found in the configured directories[/yellow]")
        return

    skills_table = Table(show_header=True, box=None)
    skills_table.add_column("Name", style="cyan", header_style="bold bright_white")
    skills_table.add_column("Description", style="white", header_style="bold bright_white")
    skills_table.add_column("Source", style="dim", header_style="bold bright_white")
    skills_table.add_column("Status", style="green", header_style="bold bright_white")

    for manifest in report.skills_manifests:
        source_display = relative_summary_path(report.search_root, manifest.path.parent)
        skills_table.add_row(
            manifest.name,
            truncate_summary_text(manifest.description or ""),
            source_display,
            "[green]ok[/green]",
        )

    for error in report.skill_errors:
        error_path_str = error.get("path", "")
        source_display = "[dim]n/a[/dim]"
        if error_path_str:
            error_path = Path(error_path_str)
            source_display = relative_summary_path(report.search_root, error_path.parent)
        message = error.get("error", "Failed to parse skill manifest")
        skills_table.add_row(
            "[red]—[/red]",
            "[red]n/a[/red]",
            source_display,
            f"[red]{truncate_summary_text(message, 60)}[/red]",
        )

    out_console.print(skills_table)


def _format_agent_card_record_status(entry: AgentCardEntryRecord) -> str:
    if entry.ignored_reason:
        return f"[dim]ignored - {entry.ignored_reason}[/dim]"
    if entry.errors:
        error_text = truncate_summary_text(entry.errors[0], 60)
        if len(entry.errors) > 1:
            error_text = f"{error_text} (+{len(entry.errors) - 1} more)"
        return f"[red]{error_text}[/red]"
    if entry.runtime_mcp_count <= 0:
        return "[green]ok[/green]"
    return (
        "[green]ok[/green] "
        f"[dim](mcp_connect: {entry.runtime_mcp_count} "
        f"{plural_label(entry.runtime_mcp_count, 'entry', 'entries')})[/dim]"
    )


def render_agent_card_panel(
    report: CheckSummaryReport,
    *,
    out_console: Console = console,
) -> None:
    print_section_header("Agent Cards", color="blue", out_console=out_console)
    cards_summary = report.agent_cards

    for directory_record in cards_summary.directories:
        relative_directory = relative_summary_path(report.search_root, directory_record.directory)
        out_console.print(
            f"{directory_record.label} Directory: [green]{relative_directory}[/green]"
        )
        if not directory_record.entries:
            out_console.print("[yellow]No AgentCards found in this directory[/yellow]")
            continue

        cards_table = Table(show_header=True, box=None)
        cards_table.add_column("Name", style="cyan", header_style="bold bright_white")
        cards_table.add_column("Type", style="white", header_style="bold bright_white")
        cards_table.add_column("Source", style="dim", header_style="bold bright_white")
        cards_table.add_column("Status", style="green", header_style="bold bright_white")

        for entry in directory_record.entries:
            cards_table.add_row(
                entry.name,
                entry.card_type,
                relative_summary_path(report.search_root, entry.path),
                _format_agent_card_record_status(entry),
            )

        out_console.print(cards_table)

    if len(cards_summary.default_agent_names) > 1:
        joined = ", ".join(cards_summary.default_agent_names)
        out_console.print(f"[yellow]Warning:[/yellow] multiple agents are set as default: {joined}")

    for warning in cards_summary.api_warning_messages:
        out_console.print(f"[yellow]{warning}[/yellow]")

    if not cards_summary.found_card_dir:
        out_console.print("[dim]No local AgentCard directories found in the fast-agent home.[/dim]")


def render_check_summary_guidance(
    report: CheckSummaryReport,
    *,
    out_console: Console = console,
) -> None:
    config_status = report.config_summary.get("status", "not_found")
    secrets_status = report.secrets_summary.get("status", "not_found")

    if config_status == "error" or secrets_status == "error" or report.effective_settings_error:
        out_console.print("\n[bold]Config File Issues:[/bold]")
        if report.effective_settings_error:
            out_console.print(f"[orange_red1]{report.effective_settings_error}[/orange_red1]")
        out_console.print("Fix the YAML syntax errors in your configuration files")
    elif config_status == "not_found" or secrets_status == "not_found":
        out_console.print("\n[bold]Setup Tips:[/bold]")
        out_console.print(
            "Run [cyan]fast-agent scaffold[/cyan] to create configuration files. Visit [cyan][link=https://fast-agent.ai]fast-agent.ai[/link][/cyan] for configuration guides. "
        )

    if all(
        not report.api_keys[provider]["env"] and not report.api_keys[provider]["config"]
        for provider in report.api_keys
    ):
        out_console.print(
            "\n[yellow]No API keys configured. Set up API keys to use LLM services:[/yellow]"
        )
        out_console.print("1. Add keys to fast-agent.secrets.yaml")
        env_vars = ", ".join(report.missing_api_key_env_vars)
        out_console.print(f"2. Or set environment variables ({env_vars})")


def render_check_summary(
    report: CheckSummaryReport,
    *,
    out_console: Console = console,
) -> None:
    """Render the complete `fast-agent check` summary from a collected report."""
    emit_config_parse_diagnostics(report.config_diagnostic, out_console=out_console)
    emit_secrets_parse_diagnostics(report.secrets_diagnostic, out_console=out_console)
    render_environment_summary(report, out_console=out_console)
    render_application_settings(report.config_summary, out_console=out_console)
    render_environments_panel(report, out_console=out_console)
    render_model_overlay_notices(report, out_console=out_console)
    render_api_keys_panel(report.api_keys, out_console=out_console)
    render_codex_oauth_panel(report.codex_oauth, report.keyring_status, out_console=out_console)
    render_mcp_servers_panel(report, out_console=out_console)
    render_skills_panel(report, out_console=out_console)
    render_agent_card_panel(report, out_console=out_console)
    render_check_summary_guidance(report, out_console=out_console)


def render_models_overview(
    report: ModelsOverviewReport,
    *,
    out_console: Console = console,
) -> None:
    """Render `fast-agent check models` overview from a collected report."""
    emit_config_parse_diagnostics(report.config_diagnostic, out_console=out_console)
    emit_secrets_parse_diagnostics(report.secrets_diagnostic, out_console=out_console)
    print_section_header("Model Catalog", color="blue", out_console=out_console)

    provider_table = Table(show_header=True, box=None)
    provider_table.add_column("Provider Arg", style="cyan", header_style="bold bright_white")
    provider_table.add_column("Scope", style="white", header_style="bold bright_white")
    provider_table.add_column("Active", justify="center", header_style="bold bright_white")

    for row in report.provider_rows:
        active_symbol = "[bold green]✓[/bold green]" if row.is_active else "[dim]✗[/dim]"
        provider_table.add_row(row.arg_name, row.scope_text, active_symbol)

    out_console.print(provider_table)

    if report.arg_aliases:
        alias_table = Table(show_header=True, box=None)
        alias_table.add_column("Arg Alias", style="cyan", header_style="bold bright_white")
        alias_table.add_column("Resolves To", style="white", header_style="bold bright_white")
        for alias, target in report.arg_aliases:
            alias_table.add_row(alias, target)
        out_console.print(alias_table)

    print_section_header("Named Model Aliases", color="blue", out_console=out_console)
    if report.named_aliases:
        named_alias_table = Table(show_header=True, box=None)
        named_alias_table.add_column("Alias", style="magenta", header_style="bold bright_white")
        named_alias_table.add_column("Resolves To", style="green", header_style="bold bright_white")

        for alias_token, model in report.named_aliases:
            named_alias_table.add_row(alias_token, model)
        out_console.print(named_alias_table)
    else:
        out_console.print("[dim]No model_references configured in fast-agent.yaml[/dim]")

    out_console.print()
    out_console.print(
        "Use [cyan]fast-agent check models <provider>[/cyan] to inspect provider models and aliases."
    )
    out_console.print(
        "Use [cyan]fast-agent check models <provider> --all[/cyan] to list every known model."
    )


def _build_curated_models_table(rows: Sequence[CuratedModelRow]) -> Table:
    curated_table = Table(show_header=True, box=None)
    curated_table.add_column("Provider", style="white", header_style="bold bright_white")
    curated_table.add_column("Alias", style="magenta", header_style="bold bright_white")
    curated_table.add_column("Tags", style="cyan", header_style="bold bright_white")
    curated_table.add_column(
        "Model",
        style="green",
        header_style="bold bright_white",
        overflow="fold",
    )

    for row in rows:
        curated_table.add_row(
            row.provider_display,
            row.alias if row.alias else "[dim]-[/dim]",
            "fast" if row.fast else "[dim]-[/dim]",
            row.model,
        )
    return curated_table


def _build_all_models_table(rows: Sequence[KnownModelRow]) -> Table:
    all_models_table = Table(show_header=True, box=None)
    all_models_table.add_column("Provider", style="white", header_style="bold bright_white")
    all_models_table.add_column("Tags", style="cyan", header_style="bold bright_white")
    all_models_table.add_column(
        "Model",
        style="green",
        header_style="bold bright_white",
        overflow="fold",
    )

    for row in rows:
        if row.model is None:
            all_models_table.add_row(row.provider_display, "[dim]-[/dim]", "[dim]-[/dim]")
            continue
        all_models_table.add_row(
            row.provider_display,
            " • ".join(row.tags) if row.tags else "[dim]-[/dim]",
            row.model,
        )
    return all_models_table


def render_provider_model_catalog(
    report: ProviderModelCatalogReport,
    *,
    out_console: Console = console,
) -> None:
    """Render `fast-agent check models <provider>` from a collected report."""
    mode = "curated + all models" if report.show_all else "curated"
    print_section_header(
        f"{report.scope.display_name} model catalog ({mode})",
        color="blue",
        out_console=out_console,
    )

    if not report.curated_rows:
        out_console.print("[yellow]No curated models found for this provider scope.[/yellow]")
    else:
        out_console.print(_build_curated_models_table(report.curated_rows))

    if not report.show_all:
        if report.has_additional_models:
            out_console.print(
                f"[dim]More models are available. Run [cyan]fast-agent check models {report.provider_name} --all[/cyan] "
                "for the complete catalog.[/dim]"
            )
        return

    print_section_header("All known models", color="blue", out_console=out_console)
    if report.all_model_rows:
        out_console.print(_build_all_models_table(report.all_model_rows))


def render_model_secret_requirements_table(
    *,
    resolved_entries: Sequence[Mapping[str, Any]],
    unique_secret_envs: Sequence[str],
    out_console: Console = console,
) -> None:
    print_section_header("Model secret requirements", color="blue", out_console=out_console)

    results_table = Table(show_header=True, box=None)
    results_table.add_column("Input", style="cyan", header_style="bold bright_white")
    results_table.add_column("Provider", style="white", header_style="bold bright_white")
    results_table.add_column("Resolved Model", style="green", header_style="bold bright_white")
    results_table.add_column("Required Env", style="magenta", header_style="bold bright_white")
    results_table.add_column("Local Key Status", style="yellow", header_style="bold bright_white")

    for entry in resolved_entries:
        if entry.get("error"):
            results_table.add_row(
                entry.get("input", "?"),
                "[red]unresolved[/red]",
                "[red]-[/red]",
                "[red]-[/red]",
                f"[red]{entry['error']}[/red]",
            )
            continue

        local_bits: list[str] = []
        if entry.get("local_env_present"):
            local_bits.append("env")
        if entry.get("local_config_present"):
            local_bits.append("config")
        local_status = " + ".join(local_bits) if local_bits else "missing"

        results_table.add_row(
            entry["input"],
            entry["provider_display"],
            entry["resolved_model"],
            entry["required_env"],
            local_status,
        )

    out_console.print(results_table)

    if unique_secret_envs:
        out_console.print()
        out_console.print(
            "[bold]Candidate secret env var names:[/bold] " + ", ".join(unique_secret_envs)
        )

    out_console.print()
    out_console.print(
        "[bold yellow]IMPORTANT:[/bold yellow] Never pass secret values through command arguments. "
        "Forward secret [bold]names[/bold] only via secure secret stores (for example: "
        "[cyan]hf jobs ... --secrets OPENAI_API_KEY[/cyan])."
    )


def render_model_secret_requirements(
    report: ModelSecretRequirementsReport,
    *,
    json_output: bool = False,
    out_console: Console = console,
) -> None:
    """Render `fast-agent check models --for-model` in JSON or Rich table format."""
    emit_config_parse_diagnostics(report.config_diagnostic, out_console=out_console)
    emit_secrets_parse_diagnostics(report.secrets_diagnostic, out_console=out_console)

    if json_output:
        out_console.print(
            json.dumps(report.payload, indent=2, sort_keys=True),
            soft_wrap=True,
            markup=False,
            highlight=False,
        )
        return

    render_model_secret_requirements_table(
        resolved_entries=report.resolved_entries,
        unique_secret_envs=report.unique_secret_envs,
        out_console=out_console,
    )


def render_config_file_show(
    report: ConfigFileShowReport,
    *,
    out_console: Console = console,
) -> None:
    """Render `fast-agent check show` validation status and raw file content."""
    out_console.print(
        f"\n[bold]{report.file_type.capitalize()} file:[/bold] {report.config_path}\n"
    )

    if report.parse_error is not None:
        out_console.print(f"[red]Error parsing {report.file_type} file:[/red] {report.parse_error}")
        return

    out_console.print("[green]YAML syntax is valid[/green]")
    if report.is_empty:
        out_console.print("[yellow]Warning: File is empty or contains only comments[/yellow]\n")
    else:
        out_console.print(f"[green]Successfully parsed {report.root_key_count} root keys[/green]\n")

    out_console.print(report.content)
