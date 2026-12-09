"""Command to check FastAgent configuration."""

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import typer

from fast_agent.cli.checks.config_checks import (
    collect_config_summary,
    collect_secrets_summary,
    effective_home_override,
    extract_skills_directories,
    find_config_files,
    get_fastagent_version,
    get_system_info,
    inspect_config_file_for_show,
)
from fast_agent.cli.checks.model_checks import (
    PROVIDER_CATALOG_SCOPE_ALIASES,
    PROVIDER_CATALOG_SCOPES_BY_KEY,
    PROVIDER_CATALOG_VISIBLE_CHOICES,
    collect_model_secret_requirements,
    collect_models_overview,
    collect_provider_model_catalog,
    resolve_provider_catalog_scope,
)
from fast_agent.cli.checks.provider_checks import (
    check_api_keys,
    should_warn_for_provider,
)
from fast_agent.cli.checks.records import (
    CheckSummaryReport,
    ConfigFileKind,
    EnvironmentRow,
    ProviderCatalogScope,
    ProviderStatusRow,
    SettingsTableRow,
)
from fast_agent.cli.checks.renderers import (
    adjacent_settings_pairs,
    emit_config_parse_diagnostics,
    emit_secrets_parse_diagnostics,
    format_environment_row,
    format_provider_row,
    render_check_summary,
    render_config_file_show,
    render_model_secret_requirements,
    render_models_overview,
    render_provider_model_catalog,
    split_provider_status_rows,
)
from fast_agent.cli.checks.summary_checks import (
    collect_check_summary,
    collect_environment_checks,
)
from fast_agent.cli.checks.text_utils import (
    STEP_INTERVAL_UNITS,
    format_step_interval,
    split_model_specs,
    truncate_server_display,
    truncate_summary_text,
)
from fast_agent.cli.home_helpers import resolve_home_option
from fast_agent.cli.shared_options import (
    CommonAgentOptions,
    fold_model_profile_into_spec,
    validate_model_profile_option,
)
from fast_agent.cli.update_check import (
    check_for_update_notice,
    default_plugin_roots,
    should_run_update_check,
)
from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.provider.openai.openresponses import DEFAULT_OPENRESPONSES_BASE_URL
from fast_agent.llm.provider_key_manager import API_KEY_HINT_TEXT
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.console import console
from fast_agent.utils.async_utils import run_coroutine

app = typer.Typer(
    help="Check and diagnose FastAgent configuration",
    no_args_is_help=False,  # Allow showing our custom help instead
    add_completion=False,
)
logger = get_logger(__name__)

# Compatibility aliases for existing private helper and constant seams
_CheckSummaryContext = CheckSummaryReport
_PROVIDER_CATALOG_SCOPES_BY_KEY = PROVIDER_CATALOG_SCOPES_BY_KEY
_PROVIDER_CATALOG_SCOPE_ALIASES = PROVIDER_CATALOG_SCOPE_ALIASES
_PROVIDER_CATALOG_VISIBLE_CHOICES = PROVIDER_CATALOG_VISIBLE_CHOICES
_STEP_INTERVAL_UNITS = STEP_INTERVAL_UNITS
_resolve_provider_catalog_scope = resolve_provider_catalog_scope
_adjacent_settings_pairs = adjacent_settings_pairs
_effective_home_override = effective_home_override
_extract_skills_directories = extract_skills_directories
_format_provider_row = format_provider_row
_format_step_interval = format_step_interval
_should_warn_for_provider = should_warn_for_provider
_split_model_specs = split_model_specs
_split_provider_status_rows = split_provider_status_rows
_truncate_server_display = truncate_server_display
_truncate_summary_text = truncate_summary_text


def _collect_environment_rows(
    *,
    cwd: Path,
    config_files: Mapping[str, Path | None],
    home_override: str | Path,
) -> tuple[EnvironmentRow, ...]:
    records = collect_environment_checks(
        cwd=cwd,
        config_files=config_files,
        home_override=home_override,
    )
    return tuple(format_environment_row(record) for record in records)


def get_secrets_summary(secrets_path: Path | None) -> dict[str, Any]:
    """Extract information from the secrets file."""
    diagnostic = collect_secrets_summary(secrets_path)
    emit_secrets_parse_diagnostics(diagnostic, out_console=console)
    return diagnostic.summary


def get_config_summary(config_path: Path | None) -> dict[str, Any]:
    """Extract key information from the configuration file."""
    diagnostic = collect_config_summary(config_path)
    emit_config_parse_diagnostics(diagnostic, out_console=console)
    return diagnostic.summary


def show_models_overview(home: Path | None = None) -> None:
    """Show providers accepted by `fast-agent check models <provider>` and alias status."""
    report = collect_models_overview(
        home=home,
        find_config_files_fn=find_config_files,
        get_config_summary_fn=get_config_summary,
        get_secrets_summary_fn=get_secrets_summary,
        check_api_keys_fn=check_api_keys,
    )
    render_models_overview(report, out_console=console)


def show_provider_model_catalog(
    provider_name: str,
    *,
    show_all: bool = False,
    home: Path | None = None,
) -> None:
    """Show provider model catalog with curated entries first."""
    report = collect_provider_model_catalog(
        provider_name,
        show_all=show_all,
        home=home,
    )
    render_provider_model_catalog(report, out_console=console)


def show_model_secret_requirements(
    models: str,
    *,
    home: Path | None = None,
    json_output: bool = False,
) -> None:
    """Show provider + secret-env requirements for one or more model specs."""
    report = collect_model_secret_requirements(
        models,
        home=home,
        find_config_files_fn=find_config_files,
        get_config_summary_fn=get_config_summary,
        get_secrets_summary_fn=get_secrets_summary,
        check_api_keys_fn=check_api_keys,
    )
    render_model_secret_requirements(
        report,
        json_output=json_output,
        out_console=console,
    )


def show_check_summary(home: Path | None = None) -> None:
    """Show a summary of checks with colorful styling."""
    report = collect_check_summary(
        home=home,
        find_config_files_fn=find_config_files,
        get_config_summary_fn=get_config_summary,
        get_secrets_summary_fn=get_secrets_summary,
        check_api_keys_fn=check_api_keys,
        get_system_info_fn=get_system_info,
        get_fastagent_version_fn=get_fastagent_version,
    )
    render_check_summary(report, out_console=console)


@app.command()
def show(
    path: str | None = typer.Argument(None, help="Path to configuration file to display"),
    secrets: bool = typer.Option(
        False, "--secrets", "-s", help="Show secrets file instead of config"
    ),
) -> None:
    """Display the configuration file content or search for it."""
    file_type: ConfigFileKind = "secrets" if secrets else "config"

    if path:
        config_path = Path(path).resolve()
        if not config_path.exists():
            console.print(
                f"[red]Error:[/red] {file_type.capitalize()} file not found at {config_path}"
            )
            raise typer.Exit(1)
    else:
        config_files = find_config_files(Path.cwd())
        config_path = config_files[file_type]
        if not config_path:
            console.print(
                f"[yellow]No {file_type} file found in current directory or parents[/yellow]"
            )
            console.print("Run [cyan]fast-agent scaffold[/cyan] to create configuration files")
            raise typer.Exit(1)

    report = inspect_config_file_for_show(config_path, file_type=file_type)
    render_config_file_show(report, out_console=console)


def _context_home(ctx: typer.Context) -> Path | None:
    payload = ctx.obj
    if not isinstance(payload, dict):
        return None

    home = payload.get("home")
    if isinstance(home, Path):
        return home
    return None


def _resolve_check_update_notice(
    ctx: typer.Context,
    home: Path | None,
) -> str | None:
    if ctx.invoked_subcommand is not None:
        return None

    payload = ctx.obj
    no_update_check = False
    if isinstance(payload, dict):
        raw_no_update_check = payload.get("no_update_check")
        if isinstance(raw_no_update_check, bool):
            no_update_check = raw_no_update_check

    if not should_run_update_check(disabled=no_update_check):
        return None

    return check_for_update_notice(home=home, plugin_roots=default_plugin_roots(home))


@app.command("models")
def models(
    ctx: typer.Context,
    provider: str | None = typer.Argument(
        None,
        help=(
            "Provider scope to inspect. Omit to list available providers, key status, "
            "and configured named aliases."
        ),
    ),
    all_models: bool = typer.Option(
        False,
        "--all",
        help="Show all known models after curated entries (requires a provider argument)",
    ),
    for_model: str | None = typer.Option(
        None,
        "--for-model",
        help="Resolve one or more model specs (comma-separated) to provider and secret env requirements.",
    ),
    model_profile: str | None = CommonAgentOptions.model_profile(),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit JSON output (supported with --for-model).",
    ),
) -> None:
    """Show model catalog provider guidance or provider-specific model entries."""
    home = _context_home(ctx)
    model_profile = validate_model_profile_option(
        model_profile,
        model=for_model,
        require_target_hint="Requires --for-model.",
    )
    if model_profile is not None and for_model is not None:
        for_model = fold_model_profile_into_spec(for_model, model_profile)

    if for_model is not None:
        if provider is not None:
            raise typer.BadParameter("Do not pass a provider argument with --for-model.")
        if all_models:
            raise typer.BadParameter("Do not combine --all with --for-model.")
        try:
            show_model_secret_requirements(for_model, home=home, json_output=json_output)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--for-model") from exc
        return

    if json_output:
        raise typer.BadParameter("--json currently requires --for-model.")

    if provider is None:
        if all_models:
            console.print(
                "[yellow]Tip:[/yellow] Pass a provider name with [cyan]--all[/cyan], "
                "for example: [cyan]fast-agent check models openai --all[/cyan]"
            )
        show_models_overview(home=home)
        return

    try:
        show_provider_model_catalog(
            provider,
            show_all=all_models,
            home=home,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="provider") from exc


@app.command("structured-tools")
def structured_tools(
    models: str = typer.Option(
        ...,
        "--models",
        "--model",
        help="Model id, alias, or comma-separated list of models to probe.",
    ),
    model_profile: str | None = CommonAgentOptions.model_profile(),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
    structured_tool_policy: str = typer.Option(
        "auto",
        "--structured-tool-policy",
        help="Policy to probe: auto, always, defer, or no_tools.",
    ),
) -> None:
    """Probe structured output compatibility when tools are available."""
    model_profile = validate_model_profile_option(
        model_profile,
        model=models,
        require_target_hint="Requires --models.",
    )
    if model_profile is not None:
        models = fold_model_profile_into_spec(models, model_profile)
    _run_structured_output_probe(
        models=models,
        json_output=json_output,
        structured_tool_policy=structured_tool_policy,
        mode="tools",
    )


@app.command("structured")
@app.command("structured-output")
def structured_output(
    models: str = typer.Option(
        ...,
        "--models",
        "--model",
        help="Model id, alias, or comma-separated list of models to probe.",
    ),
    model_profile: str | None = CommonAgentOptions.model_profile(),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
    mode: str = typer.Option(
        "all",
        "--mode",
        help=(
            "Probe mode: direct, pydantic, tools, both, or all. "
            "Default runs direct JSON Schema, direct Pydantic, then tools."
        ),
    ),
    structured_tool_policy: str = typer.Option(
        "auto",
        "--structured-tool-policy",
        help="Tool policy for --mode tools/both/all: auto, always, defer, or no_tools.",
    ),
) -> None:
    """Probe direct structured output, Pydantic structured output, and tools."""
    model_profile = validate_model_profile_option(
        model_profile,
        model=models,
        require_target_hint="Requires --models.",
    )
    if model_profile is not None:
        models = fold_model_profile_into_spec(models, model_profile)
    _run_structured_output_probe(
        models=models,
        json_output=json_output,
        structured_tool_policy=structured_tool_policy,
        mode=mode,
    )


def _run_structured_output_probe(
    *,
    models: str,
    json_output: bool,
    structured_tool_policy: str,
    mode: str,
) -> None:
    if structured_tool_policy not in {"auto", "always", "defer", "no_tools"}:
        raise typer.BadParameter(
            "structured tool policy must be 'auto', 'always', 'defer', or 'no_tools'",
            param_hint="--structured-tool-policy",
        )
    if mode not in {"direct", "pydantic", "tools", "both", "all"}:
        raise typer.BadParameter(
            "mode must be 'direct', 'pydantic', 'tools', 'both', or 'all'",
            param_hint="--mode",
        )

    model_names = _split_model_specs(models)
    if not model_names:
        raise typer.BadParameter("At least one model is required.", param_hint="--models")

    from fast_agent.cli.checks.structured_tools_probe import (
        StructuredProbeMode,
        _print_text_summary,
        run_probe_suite,
    )

    modes = {
        "both": ["direct", "tools"],
        "all": ["direct", "pydantic", "tools"],
    }.get(mode, [cast("StructuredProbeMode", mode)])
    results = run_coroutine(
        run_probe_suite(
            model_names,
            structured_tool_policy=structured_tool_policy,
            modes=cast("list[StructuredProbeMode]", modes),
        )
    )
    if json_output:
        console.print_json(json.dumps([asdict(result) for result in results]))
    else:
        _print_text_summary(results)

    if not all(result.passed for result in results):
        raise typer.Exit(1)


@app.command("terminal")
def terminal(
    ctx: typer.Context,
    image: bool = typer.Option(False, "--image", help="Render a local resolution test chart."),
    json_output: bool = typer.Option(
        False, "--json", help="Print JSON without active terminal probes."
    ),
) -> None:
    """Inspect terminal graphics, status eligibility and image-paste support."""
    from fast_agent.cli.checks.terminal import run_terminal_check

    run_terminal_check(home=_context_home(ctx), image=image, json_output=json_output)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    home: Path | None = typer.Option(None, "--home", help="Override the base fast-agent home"),
) -> None:
    """Check and diagnose FastAgent configuration."""
    home = resolve_home_option(ctx, home)
    if isinstance(ctx.obj, dict):
        ctx.obj["home"] = home
    else:
        ctx.obj = {"home": home}

    update_notice = _resolve_check_update_notice(ctx, home)
    if update_notice:
        console.print(update_notice)

    if ctx.invoked_subcommand is None:
        show_check_summary(home=home)


__all__ = [
    "API_KEY_HINT_TEXT",
    "DEFAULT_OPENRESPONSES_BASE_URL",
    "Provider",
    "ProviderCatalogScope",
    "ProviderStatusRow",
    "SettingsTableRow",
    "app",
    "check_api_keys",
    "find_config_files",
    "get_config_summary",
    "get_fastagent_version",
    "get_secrets_summary",
    "get_system_info",
    "main",
    "models",
    "show",
    "show_check_summary",
    "show_model_secret_requirements",
    "show_models_overview",
    "show_provider_model_catalog",
    "structured_output",
    "structured_tools",
    "terminal",
]
