"""Configuration, secrets, home, and system diagnostic collectors."""

import os
import platform
import sys
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml

from fast_agent.cli.checks.records import (
    ConfigFileKind,
    ConfigFileShowReport,
    ConfigParseDiagnostic,
    GetSummaryFn,
    SecretsParseDiagnostic,
)
from fast_agent.cli.checks.text_utils import clean_string_values, truncate_server_display
from fast_agent.cli.commands.url_parser import parse_server_url
from fast_agent.config import (
    MCPDiagnosticsSettings,
    Settings,
    deep_merge,
    load_implicit_settings,
    load_yaml_mapping,
)
from fast_agent.constants import DEFAULT_HOME_DIR
from fast_agent.home import discover_config_files, resolve_fast_agent_home
from fast_agent.utils.text import strip_str_to_none


def find_config_files(start_path: Path, home: Path | None = None) -> dict[str, Path | None]:
    """Find FastAgent configuration files using home then cwd discovery."""
    resolved_home = resolve_fast_agent_home(cwd=start_path, cli_override=home)
    discovery = discover_config_files(cwd=start_path, home=resolved_home)
    return {
        "config": discovery.config_path,
        "secrets": discovery.secrets_path,
    }


def get_system_info() -> dict[str, str]:
    """Get system information including Python version, OS, etc."""
    return {
        "platform": platform.system(),
        "platform_version": platform.version(),
        "python_version": sys.version,
        "python_path": sys.executable,
    }


def get_fastagent_version() -> str:
    """Get the installed version of FastAgent."""
    try:
        return version("fast-agent-mcp")
    except Exception:
        return "unknown"


def collect_secrets_summary(secrets_path: Path | None) -> SecretsParseDiagnostic:
    """Parse the secrets file into a summary record without Rich/console rendering."""
    result: dict[str, Any] = {
        "status": "not_found",
        "error": None,
        "secrets": {},
    }

    if not secrets_path or not secrets_path.exists():
        return SecretsParseDiagnostic(summary=result)

    try:
        with secrets_path.open("r", encoding="utf-8") as handle:
            secrets = yaml.safe_load(handle)

        result["status"] = "parsed"
        result["secrets"] = secrets or {}
        return SecretsParseDiagnostic(summary=result)
    except Exception as exc:
        error_text = str(exc)
        result["status"] = "error"
        result["error"] = error_text
        return SecretsParseDiagnostic(summary=result, parse_error=error_text)


def _default_logger_summary(default_settings: Settings) -> dict[str, Any]:
    return {
        "level": default_settings.logger.level,
        "type": default_settings.logger.type,
        "streaming": default_settings.logger.streaming,
        "theme_file": default_settings.logger.theme_file,
        "code_theme": default_settings.logger.code_theme,
        "apply_patch_preview_max_lines": default_settings.logger.apply_patch_preview_max_lines,
        "render_fences_with_syntax": default_settings.logger.render_fences_with_syntax,
        "code_word_wrap": default_settings.logger.code_word_wrap,
        "progress_display": default_settings.logger.progress_display,
        "show_chat": default_settings.logger.show_chat,
        "show_tools": default_settings.logger.show_tools,
        "truncate_tools": default_settings.logger.truncate_tools,
        "enable_markup": default_settings.logger.enable_markup,
        "enable_prompt_marks": default_settings.logger.enable_prompt_marks,
    }


def _build_default_config_summary(default_settings: Settings) -> dict[str, Any]:
    diagnostics = (
        default_settings.mcp.diagnostics
        if default_settings.mcp is not None
        else MCPDiagnosticsSettings()
    )
    return {
        "status": "not_found",
        "error": None,
        "default_model": default_settings.default_model,
        "logger": _default_logger_summary(default_settings),
        "timeline": {
            "enabled": diagnostics.enabled,
            "steps": diagnostics.timeline.steps,
            "step_seconds": diagnostics.timeline.step_seconds,
        },
        "mcp_servers": [],
        "skills_directories": None,
    }


def _build_logger_summary(
    logger_config: Mapping[str, Any],
    *,
    default_settings: Settings,
) -> dict[str, Any]:
    return {
        "level": logger_config.get("level", default_settings.logger.level),
        "type": logger_config.get("type", default_settings.logger.type),
        "streaming": logger_config.get("streaming", default_settings.logger.streaming),
        "theme_file": logger_config.get("theme_file", default_settings.logger.theme_file),
        "code_theme": logger_config.get("code_theme", default_settings.logger.code_theme),
        "apply_patch_preview_max_lines": logger_config.get(
            "apply_patch_preview_max_lines",
            default_settings.logger.apply_patch_preview_max_lines,
        ),
        "render_fences_with_syntax": logger_config.get(
            "render_fences_with_syntax",
            default_settings.logger.render_fences_with_syntax,
        ),
        "code_word_wrap": logger_config.get(
            "code_word_wrap",
            default_settings.logger.code_word_wrap,
        ),
        "progress_display": logger_config.get(
            "progress_display",
            default_settings.logger.progress_display,
        ),
        "show_chat": logger_config.get("show_chat", default_settings.logger.show_chat),
        "show_tools": logger_config.get("show_tools", default_settings.logger.show_tools),
        "truncate_tools": logger_config.get(
            "truncate_tools",
            default_settings.logger.truncate_tools,
        ),
        "enable_markup": logger_config.get(
            "enable_markup",
            default_settings.logger.enable_markup,
        ),
        "enable_prompt_marks": logger_config.get(
            "enable_prompt_marks",
            default_settings.logger.enable_prompt_marks,
        ),
    }


def _resolve_timeline_summary(
    config: Mapping[str, Any],
    *,
    default_settings: Settings,
) -> tuple[dict[str, Any], str | None]:
    default_diagnostics = (
        default_settings.mcp.diagnostics
        if default_settings.mcp is not None
        else MCPDiagnosticsSettings()
    )
    timeline: dict[str, Any] = {
        "enabled": default_diagnostics.enabled,
        "steps": default_diagnostics.timeline.steps,
        "step_seconds": default_diagnostics.timeline.step_seconds,
    }
    raw_mcp = config.get("mcp")
    if not isinstance(raw_mcp, dict):
        return timeline, None
    raw_diagnostics = raw_mcp.get("diagnostics")
    if not isinstance(raw_diagnostics, dict):
        return timeline, None

    try:
        diagnostics = MCPDiagnosticsSettings(**raw_diagnostics)
    except Exception as exc:  # pragma: no cover - defensive
        return timeline, str(exc)

    return (
        {
            "enabled": diagnostics.enabled,
            "steps": diagnostics.timeline.steps,
            "step_seconds": diagnostics.timeline.step_seconds,
        },
        None,
    )


def _resolve_mcp_server_transport(server_config: Mapping[str, Any]) -> tuple[str, str]:
    url = str(server_config.get("url", "") or "")
    if not url:
        return "STDIO", ""

    try:
        _, transport_type, _ = parse_server_url(url)
        transport = transport_type.upper()
    except Exception:
        transport = "HTTP"
    return transport, truncate_server_display(url)


def _resolve_mcp_server_command(server_config: Mapping[str, Any]) -> str:
    command = str(server_config.get("command", "") or "")
    if not command:
        return ""

    args = server_config.get("args", [])
    if not args:
        return command

    args_str = " ".join(str(arg) for arg in args)
    return truncate_server_display(f"{command} {args_str}")


def _build_mcp_server_summaries(config: Mapping[str, Any]) -> list[dict[str, str]]:
    mcp_config = config.get("mcp")
    if not isinstance(mcp_config, dict):
        return []

    servers_config = mcp_config.get("servers")
    if not isinstance(servers_config, dict):
        return []

    server_summaries: list[dict[str, str]] = []
    for server_name, server_config in servers_config.items():
        if not isinstance(server_name, str) or not isinstance(server_config, dict):
            continue
        transport, url = _resolve_mcp_server_transport(server_config)
        server_summaries.append(
            {
                "name": server_name,
                "transport": transport,
                "command": _resolve_mcp_server_command(server_config),
                "url": url,
            }
        )
    return server_summaries


def extract_skills_directories(config: Mapping[str, Any]) -> list[str] | None:
    skills_cfg = config.get("skills")
    if not isinstance(skills_cfg, dict):
        return None

    directory_value = skills_cfg.get("directories")
    if not isinstance(directory_value, list):
        return None

    cleaned = clean_string_values(directory_value)
    return cleaned or None


def collect_config_summary(config_path: Path | None) -> ConfigParseDiagnostic:
    """Parse the configuration file into a summary record without Rich/console rendering."""
    default_settings = Settings()
    result = _build_default_config_summary(default_settings)

    if not config_path or not config_path.exists():
        return ConfigParseDiagnostic(summary=result)

    diagnostics_warning: str | None = None
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)

        result["status"] = "parsed"
        result["config"] = config

        if not config or not isinstance(config, dict):
            return ConfigParseDiagnostic(summary=result)

        if "default_model" in config:
            result["default_model"] = config["default_model"]
        logger_config = config.get("logger")
        if isinstance(logger_config, dict):
            result["logger"] = _build_logger_summary(
                logger_config,
                default_settings=default_settings,
            )
        timeline, diagnostics_warning = _resolve_timeline_summary(
            config,
            default_settings=default_settings,
        )
        result["timeline"] = timeline
        result["mcp_servers"] = _build_mcp_server_summaries(config)
        result["skills_directories"] = extract_skills_directories(config)
        return ConfigParseDiagnostic(
            summary=result,
            diagnostics_warning=diagnostics_warning,
        )
    except Exception as exc:
        error_text = str(exc)
        result["status"] = "error"
        result["error"] = error_text
        return ConfigParseDiagnostic(summary=result, parse_error=error_text)


def resolve_config_and_secrets_diagnostics(
    config_files: Mapping[str, Path | None],
    *,
    get_config_summary_fn: GetSummaryFn | None = None,
    get_secrets_summary_fn: GetSummaryFn | None = None,
) -> tuple[ConfigParseDiagnostic, SecretsParseDiagnostic]:
    """Resolve config and secrets summaries via pure collectors or injected callables."""
    if get_config_summary_fn is None:
        config_diagnostic = collect_config_summary(config_files.get("config"))
    else:
        config_diagnostic = ConfigParseDiagnostic(
            summary=get_config_summary_fn(config_files.get("config"))
        )

    if get_secrets_summary_fn is None:
        secrets_diagnostic = collect_secrets_summary(config_files.get("secrets"))
    else:
        secrets_diagnostic = SecretsParseDiagnostic(
            summary=get_secrets_summary_fn(config_files.get("secrets"))
        )

    return config_diagnostic, secrets_diagnostic


def load_catalog_config(
    home: Path | None,
    *,
    cwd: Path | None = None,
) -> dict[str, Any] | None:
    start_path = cwd if cwd is not None else Path.cwd()
    config_payload, _ = load_implicit_settings(start_path=start_path, home=home)
    return config_payload or None


def effective_home_override(
    *,
    home: Path | None,
    config_summary: Mapping[str, Any],
) -> str | Path:
    if home is not None:
        return home

    home_override = os.getenv("FAST_AGENT_HOME")
    normalized_home_override = strip_str_to_none(home_override)
    if normalized_home_override is not None:
        return normalized_home_override

    config_payload = config_summary.get("config")
    if isinstance(config_payload, dict):
        configured_home = config_payload.get("home")
        normalized_configured_home = strip_str_to_none(configured_home)
        if normalized_configured_home is not None:
            return normalized_configured_home

    return DEFAULT_HOME_DIR


def validate_effective_settings(
    *,
    cwd: Path,
    config_files: Mapping[str, Path | None],
    home_override: str | Path,
) -> str | None:
    try:
        merged_settings, discovery = load_implicit_settings(start_path=cwd, home=home_override)

        secrets_path = discovery.secrets_path or config_files.get("secrets")
        if isinstance(secrets_path, Path):
            merged_settings = deep_merge(merged_settings, load_yaml_mapping(secrets_path))

        Settings(**merged_settings)
    except Exception as exc:
        return str(exc)

    return None


def build_server_names_from_config(
    config_summary: Mapping[str, Any],
) -> set[str] | None:
    if config_summary.get("status") != "parsed":
        return None

    mcp_servers = config_summary.get("mcp_servers", [])
    if not isinstance(mcp_servers, list):
        return None

    return {
        server.get("name", "")
        for server in mcp_servers
        if isinstance(server, dict) and server.get("name")
    }


def inspect_config_file_for_show(
    config_path: Path,
    *,
    file_type: ConfigFileKind,
) -> ConfigFileShowReport:
    """Read and validate YAML syntax for `fast-agent check show`."""
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            content = handle.read()

        parsed = yaml.safe_load(content)
        if parsed is None:
            return ConfigFileShowReport(
                file_type=file_type,
                config_path=config_path,
                content=content,
                is_empty=True,
                root_key_count=0,
            )

        root_keys = len(parsed) if isinstance(parsed, dict) else 0
        return ConfigFileShowReport(
            file_type=file_type,
            config_path=config_path,
            content=content,
            is_empty=False,
            root_key_count=root_keys,
        )
    except Exception as exc:
        return ConfigFileShowReport(
            file_type=file_type,
            config_path=config_path,
            parse_error=str(exc),
        )
