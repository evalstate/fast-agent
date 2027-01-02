"""Configuration command for fast-agent settings."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import typer
from ruamel.yaml import YAML

from fast_agent.cli.command_support import get_settings_or_exit
from fast_agent.cli.mcp_config_migration import (
    MCPConfigMigrationError,
    load_and_migrate_mcp,
    unified_mcp_diff,
    write_mcp_migration,
)
from fast_agent.config import (
    SHELL_WRITE_TEXT_FILE_MODES,
    LoggerSettings,
    ShellSettings,
    load_implicit_settings,
    normalize_shell_write_text_file_mode,
)
from fast_agent.constants import (
    MAX_FOREGROUND_AUTO_AWAIT_SECONDS,
    MAX_PROCESS_POLL_WAIT_SECONDS,
)
from fast_agent.home import (
    PREFERRED_CONFIG_FILENAME,
    discover_config_files,
    resolve_fast_agent_home,
)
from fast_agent.human_input.form_fields import FormSchema, boolean, choice, integer, string
from fast_agent.human_input.simple_form import form_sync
from fast_agent.types.streaming import STREAMING_MODES, normalize_streaming_mode
from fast_agent.utils.numeric import nonnegative_int_or_none, positive_int_or_none
from fast_agent.utils.path_display import format_relative_path
from fast_agent.utils.text import strip_to_none

if TYPE_CHECKING:
    from collections.abc import Callable

app = typer.Typer(help="Configure fast-agent settings interactively.", add_completion=False)

SHELL_FORM_POSITIVE_INTEGER_FIELDS = (
    "timeout_seconds",
    "warning_interval_seconds",
    "retained_output_max_bytes",
    "durable_output_max_bytes",
    "process_poll_max_wait_seconds",
)

SHELL_FORM_NONNEGATIVE_INTEGER_FIELDS = ("foreground_auto_await_max_seconds",)

# Use round-trip mode to preserve comments and formatting
_yaml = YAML()
_yaml.preserve_quotes = True

# Common option for specifying config file path
ConfigOption = Annotated[
    Path | None,
    typer.Option(
        "--config",
        "-c",
        help="Path to config file (default: environment-dir fast-agent.yaml)",
        exists=False,  # Allow non-existent files (will be created)
    ),
]


def _default_config_file() -> Path:
    """Return the discovered implicit config path, or the default env path if none exist."""
    cwd = Path.cwd()
    home = resolve_fast_agent_home(cwd=cwd)
    discovery = discover_config_files(cwd=cwd, home=home)
    if discovery.config_path is not None:
        return discovery.config_path
    if home is not None:
        return home.path / PREFERRED_CONFIG_FILENAME
    return cwd / PREFERRED_CONFIG_FILENAME


def _load_config(config_path: Path | None = None) -> tuple[dict[str, Any], Path]:
    """Read the selected file, leaving a missing path untouched until submission."""
    path = (config_path or _default_config_file()).resolve()
    if not path.exists():
        return {}, path
    with path.open(encoding="utf-8") as f:
        return _yaml.load(f) or {}, path


def _load_effective_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the effective settings used to prefill interactive forms."""
    if config_path is not None:
        return _load_config(config_path)[0]

    discovered_config, _ = load_implicit_settings(start_path=Path.cwd())
    return discovered_config


@app.command("show-mcp")
def show_mcp_config(
    config: Path | None = typer.Argument(None, exists=True, dir_okay=False),
    view: Literal["source", "effective"] = typer.Option(
        "source",
        "--view",
        help="Show source declarations or effective runtime settings.",
    ),
) -> None:
    """Show redacted MCP server configuration."""
    settings = get_settings_or_exit(config)
    mcp = settings.mcp
    payload = (
        {}
        if mcp is None
        else mcp.source_view()
        if view == "source"
        else {"servers": mcp.effective_server_view()}
    )
    # A custom HTTP header may carry an environment secret under any name.
    # Keep the names for diagnostics, never print the resolved values.
    for server in payload.get("servers", {}).values():
        if headers := server.get("headers"):
            server["headers"] = dict.fromkeys(headers, "[REDACTED]")
    output = YAML()
    output.default_flow_style = False
    output.dump({"mcp": payload}, sys.stdout)


def _update_config_section(
    config_data: dict[str, Any],
    *,
    section_name: str,
    edited_fields: set[str],
    section_updates: dict[str, Any],
) -> None:
    """Update only form fields, leaving other settings and their YAML comments intact."""
    current_section = config_data.get(section_name)
    if not isinstance(current_section, dict):
        current_section = {}
        config_data[section_name] = current_section
    for key in edited_fields - section_updates.keys():
        current_section.pop(key, None)
    current_section.update(section_updates)
    if not current_section:
        config_data.pop(section_name, None)


def _save_config(config: dict[str, Any], config_path: Path) -> None:
    """Save config to file, preserving comments."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as f:
        _yaml.dump(config, f)


def _field_title(field_name: str) -> str:
    return field_name.replace("_", " ").title()


def _build_shell_form(current: ShellSettings) -> FormSchema:
    """Build form schema for shell settings from ShellSettings model."""
    # Build form dynamically using descriptions from model fields
    fields: dict[str, Any] = {}
    current_values = current.model_dump()

    for name, field_info in ShellSettings.model_fields.items():
        # Skip internal fields
        schema_extra = field_info.json_schema_extra
        if (
            name in ("model_config", "interactive_use_pty")
            or isinstance(schema_extra, dict)
            and schema_extra.get("internal") is True
        ):
            continue

        desc = field_info.description or ""
        current_value = current_values[name]
        annotation = field_info.annotation

        if name == "write_text_file_mode":
            fields[name] = choice(
                list(SHELL_WRITE_TEXT_FILE_MODES),
                title=_field_title(name),
                description="Select local file editing tools. Auto follows the model's preferences.",
                default=str(current_value or "auto"),
            )
            continue

        # Determine field type and build appropriate form field
        if annotation is bool:
            fields[name] = boolean(
                title=_field_title(name),
                description=desc,
                default=current_value,
            )
        elif annotation is int:
            if name in {"retained_output_max_bytes", "durable_output_max_bytes"}:
                maximum = 1024 * 1024 * 1024
            elif name == "process_poll_max_wait_seconds":
                maximum = MAX_PROCESS_POLL_WAIT_SECONDS
            elif name == "foreground_auto_await_max_seconds":
                maximum = MAX_FOREGROUND_AUTO_AWAIT_SECONDS
            elif "timeout" in name or "interval" in name:
                maximum = 3600
            else:
                maximum = 300
            fields[name] = integer(
                title=_field_title(name),
                description=desc,
                default=current_value,
                minimum=(0 if name in SHELL_FORM_NONNEGATIVE_INTEGER_FIELDS else 1),
                maximum=maximum,
            )
        elif name == "output_display_lines":
            fields[name] = integer(
                title=_field_title(name),
                description="Number of lines to display (-1 = show all, 0 = show none).",
                default=current_value if current_value is not None else -1,
                minimum=-1,
            )
        elif name == "output_byte_limit":
            # An omitted limit allows the catalog to override the global default.
            fields[name] = integer(
                title=_field_title(name),
                description="Leave blank for the model catalog or use 0 for automatic sizing.",
                default=(
                    None if current.output_byte_limit_selection == "default" else current_value or 0
                ),
                minimum=0,
            )
        elif name == "running_output_byte_limit":
            fields[name] = integer(
                title=_field_title(name),
                description="Preview bytes for running commands. Leave blank to use the normal preview.",
                default=current_value,
                minimum=256,
            )

    return FormSchema(**fields).required("write_text_file_mode")


def _build_display_form(current: LoggerSettings) -> FormSchema:
    """Build form schema for display-related logger settings."""
    return FormSchema(
        theme_file=string(
            title="Theme File",
            description="Path to a Rich theme file, relative to the config file. Leave blank for the default.",
            default=current.theme_file or "",
            max_length=240,
            multiline=False,
        ),
        code_theme=string(
            title="Code Theme",
            description="Syntax highlighting theme, e.g. ansi_dark or native. Leave blank for the default.",
            default=current.code_theme,
            max_length=80,
            multiline=False,
        ),
        streaming=choice(
            list(STREAMING_MODES),
            title="Streaming Mode",
            description="Choose how the console displays a reply as it arrives.",
            default=current.streaming,
        ),
        render_fences_with_syntax=boolean(
            title="Syntax Fences",
            description="Apply syntax highlighting to fenced code blocks.",
            default=current.render_fences_with_syntax,
        ),
        code_word_wrap=boolean(
            title="Wrap Code",
            description="Wrap long lines in code blocks to fit the terminal.",
            default=current.code_word_wrap,
        ),
        apply_patch_preview_max_lines=integer(
            title="Apply Patch Preview Lines",
            description="Limit the number of lines in patch and write previews. Use 0 for all lines.",
            default=current.apply_patch_preview_max_lines
            if current.apply_patch_preview_max_lines is not None
            else 0,
            minimum=0,
            maximum=10000,
        ),
        progress_display=boolean(
            title="Progress Display",
            description="Show progress while the agent is working.",
            default=current.progress_display,
        ),
        show_chat=boolean(
            title="Show Chat",
            description="Show your messages and assistant replies in the console.",
            default=current.show_chat,
        ),
        stream_reprint_banner=boolean(
            title="Stream Reprint Banner",
            description="Show a banner when the console prints the finished reply again.",
            default=current.stream_reprint_banner,
        ),
        show_tools=boolean(
            title="Show Tools",
            description="Show tool calls and their results.",
            default=current.show_tools,
        ),
        truncate_tools=boolean(
            title="Truncate Tools",
            description="Shorten long tool calls in the console.",
            default=current.truncate_tools,
        ),
        enable_markup=boolean(
            title="Enable Markup",
            description="Interpret Rich formatting tags in console output.",
            default=current.enable_markup,
        ),
        enable_prompt_marks=boolean(
            title="Prompt Marks",
            description="Add prompt markers in terminals that support OSC 133.",
            default=current.enable_prompt_marks,
        ),
    ).required("streaming")


def _normalize_shell_updates(result: dict[str, Any]) -> dict[str, Any]:
    """Translate the editor's sentinel values to the shell settings schema."""
    updates = result.copy()
    for key in SHELL_FORM_POSITIVE_INTEGER_FIELDS:
        if positive_int_or_none(result.get(key)) is None:
            updates.pop(key, None)
    for key in SHELL_FORM_NONNEGATIVE_INTEGER_FIELDS:
        if nonnegative_int_or_none(result.get(key)) is None:
            updates.pop(key, None)

    if result.get("output_display_lines") == -1:
        updates["output_display_lines"] = None
    if result.get("output_byte_limit") == 0:
        updates["output_byte_limit"] = None
    # An empty running preview field explicitly disables the separate running limit.
    updates.setdefault("running_output_byte_limit", None)
    mode = normalize_shell_write_text_file_mode(result.get("write_text_file_mode"))
    updates["write_text_file_mode"] = mode or "auto"
    return updates


def _normalize_display_updates(result: dict[str, Any]) -> dict[str, Any]:
    """Remove blank theme overrides and translate the unlimited preview setting."""
    updates = result.copy()
    for name in ("theme_file", "code_theme"):
        value = strip_to_none(result.get(name))
        if value is None:
            updates.pop(name, None)
        else:
            updates[name] = value
    updates["streaming"] = normalize_streaming_mode(result.get("streaming", "markdown"))
    if result.get("apply_patch_preview_max_lines") == 0:
        updates["apply_patch_preview_max_lines"] = None
    return updates


def _edit_settings[T: (LoggerSettings, ShellSettings)](
    config: Path | None,
    *,
    section: str,
    label: str,
    settings: type[T],
    build_form: Callable[[T], FormSchema],
    normalize: Callable[[dict[str, Any]], dict[str, Any]],
) -> None:
    from fast_agent.ui.console import rich_print as rprint

    config_data, config_path = _load_config(config)
    effective = config_data if config is not None else _load_effective_config()
    schema = build_form(settings(**(effective.get(section) or {})))
    result = form_sync(
        schema,
        message=f"Editing {format_relative_path(config_path)}",
        title=f"{label} Settings",
    )
    if result is None:
        rprint("[yellow]Configuration cancelled.[/yellow]")
        raise typer.Exit(0)

    updates = normalize(result)
    if config is None and not config_path.exists():
        # Compare editor defaults so typing an explicit 16000-byte limit differs
        # from leaving the limit blank for catalog selection.
        defaults = build_form(settings()).fields
        updates = {k: v for k, v in updates.items() if result.get(k) != defaults[k].default}

    _update_config_section(
        config_data,
        section_name=section,
        edited_fields=set(schema.fields),
        section_updates=updates,
    )
    _save_config(config_data, config_path)
    rprint(f"[green]{label} settings saved to {config_path}[/green]")


@app.command("shell")
def config_shell(config: ConfigOption = None) -> None:
    """Configure shell execution settings interactively."""
    _edit_settings(
        config,
        section="shell_execution",
        label="Shell",
        settings=ShellSettings,
        build_form=_build_shell_form,
        normalize=_normalize_shell_updates,
    )


@app.command("display")
def config_display(config: ConfigOption = None) -> None:
    """Configure display and markdown rendering settings interactively."""
    _edit_settings(
        config,
        section="logger",
        label="Display",
        settings=LoggerSettings,
        build_form=_build_display_form,
        normalize=_normalize_display_updates,
    )


@app.command("migrate-mcp")
def migrate_mcp(
    path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
            help="Configuration YAML file to migrate.",
        ),
    ],
    write: Annotated[
        bool,
        typer.Option("--write", help="Replace PATH and save the exact original as PATH.bak."),
    ] = False,
) -> None:
    """Migrate legacy MCP configuration to the canonical nested schema."""
    try:
        original, migrated, changed = load_and_migrate_mcp(path)
        if not changed:
            typer.echo("No MCP migration needed.")
            return
        if write:
            write_mcp_migration(path, original, migrated)
            typer.echo(f"Migrated {path}; backup saved to {path}.bak")
        else:
            typer.echo(unified_mcp_diff(path, original, migrated), nl=False)
    except (MCPConfigMigrationError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.callback(invoke_without_command=True)
def config_main(ctx: typer.Context) -> None:
    """Configure fast-agent settings interactively.

    Use subcommands to configure specific areas:
      - shell: Shell execution settings (timeout, output limits, etc.)
      - display: Console display and markdown rendering
      - migrate-mcp: Migrate legacy MCP configuration
    """
    if ctx.invoked_subcommand is None:
        # Show help if no subcommand
        from rich.table import Table

        from fast_agent.ui.console import rich_print as rprint

        rprint("\n[bold]fast-agent config[/bold] - Interactive configuration\n")

        table = Table(show_header=True, box=None)
        table.add_column("Subcommand", style="green")
        table.add_column("Description")

        table.add_row("shell", "Configure shell execution settings")
        table.add_row("display", "Configure display and markdown rendering")
        table.add_row("migrate-mcp", "Migrate legacy MCP configuration")

        rprint(table)
        rprint("\nExample: [cyan]fast-agent config shell[/cyan]")
