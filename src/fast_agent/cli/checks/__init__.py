"""Diagnostic collectors, typed records, and Rich/JSON renderers for `fast-agent check`."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "fast_agent.cli.checks.records": (
        "AgentCardDirectoryRecord",
        "AgentCardEntryRecord",
        "AgentCardScanSummary",
        "CheckApiKeysFn",
        "CheckSummaryReport",
        "CodexOAuthCheckRecord",
        "ConfigFileKind",
        "ConfigFileShowReport",
        "ConfigParseDiagnostic",
        "CuratedModelRow",
        "EnvironmentCheckRecord",
        "EnvironmentRow",
        "FindConfigFilesFn",
        "GetSummaryFn",
        "GetSystemInfoFn",
        "GetVersionFn",
        "KnownModelRow",
        "McpOAuthMode",
        "McpServerCheckRecord",
        "McpTokenState",
        "ModelSecretRequirementsReport",
        "ModelsOverviewReport",
        "ProviderCatalogScope",
        "ProviderModelCatalogReport",
        "ProviderOverviewRow",
        "ProviderStatusRow",
        "SecretsParseDiagnostic",
        "SettingsTableRow",
        "SkillCheckRecord",
    ),
    "fast_agent.cli.checks.text_utils": (
        "clean_string_values",
        "format_step_interval",
        "relative_summary_path",
        "split_model_specs",
        "truncate_server_display",
        "truncate_summary_text",
    ),
    "fast_agent.cli.checks.config_checks": (
        "collect_config_summary",
        "collect_secrets_summary",
        "effective_home_override",
        "extract_skills_directories",
        "find_config_files",
        "get_fastagent_version",
        "get_system_info",
        "inspect_config_file_for_show",
        "resolve_config_and_secrets_diagnostics",
        "validate_effective_settings",
    ),
    "fast_agent.cli.checks.provider_checks": (
        "check_api_keys",
        "collect_codex_oauth_check",
        "missing_api_key_env_vars",
        "should_warn_for_provider",
    ),
    "fast_agent.cli.checks.model_checks": (
        "PROVIDER_CATALOG_SCOPES_BY_KEY",
        "PROVIDER_CATALOG_SCOPE_ALIASES",
        "PROVIDER_CATALOG_VISIBLE_CHOICES",
        "collect_model_secret_requirements",
        "collect_models_overview",
        "collect_provider_model_catalog",
        "resolve_provider_catalog_scope",
    ),
    "fast_agent.cli.checks.summary_checks": (
        "collect_agent_cards_check",
        "collect_check_summary",
        "collect_environment_checks",
        "collect_mcp_server_checks",
        "collect_overlay_preset_collision_messages",
    ),
    "fast_agent.cli.checks.renderers": (
        "adjacent_settings_pairs",
        "emit_config_parse_diagnostics",
        "emit_secrets_parse_diagnostics",
        "format_environment_row",
        "format_keyring_status",
        "format_provider_row",
        "print_section_header",
        "render_check_summary",
        "render_config_file_show",
        "render_model_secret_requirements",
        "render_models_overview",
        "render_provider_model_catalog",
        "split_provider_status_rows",
    ),
}

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    name: (module_name, name) for module_name, names in _MODULE_EXPORTS.items() for name in names
}
__all__ = sorted(_LAZY_EXPORTS)

if TYPE_CHECKING:
    from .config_checks import collect_config_summary as collect_config_summary
    from .config_checks import collect_secrets_summary as collect_secrets_summary
    from .config_checks import effective_home_override as effective_home_override
    from .config_checks import extract_skills_directories as extract_skills_directories
    from .config_checks import find_config_files as find_config_files
    from .config_checks import get_fastagent_version as get_fastagent_version
    from .config_checks import get_system_info as get_system_info
    from .config_checks import inspect_config_file_for_show as inspect_config_file_for_show
    from .config_checks import (
        resolve_config_and_secrets_diagnostics as resolve_config_and_secrets_diagnostics,
    )
    from .config_checks import validate_effective_settings as validate_effective_settings
    from .model_checks import PROVIDER_CATALOG_SCOPE_ALIASES as PROVIDER_CATALOG_SCOPE_ALIASES
    from .model_checks import PROVIDER_CATALOG_SCOPES_BY_KEY as PROVIDER_CATALOG_SCOPES_BY_KEY
    from .model_checks import PROVIDER_CATALOG_VISIBLE_CHOICES as PROVIDER_CATALOG_VISIBLE_CHOICES
    from .model_checks import collect_model_secret_requirements as collect_model_secret_requirements
    from .model_checks import collect_models_overview as collect_models_overview
    from .model_checks import collect_provider_model_catalog as collect_provider_model_catalog
    from .model_checks import resolve_provider_catalog_scope as resolve_provider_catalog_scope
    from .provider_checks import check_api_keys as check_api_keys
    from .provider_checks import collect_codex_oauth_check as collect_codex_oauth_check
    from .provider_checks import missing_api_key_env_vars as missing_api_key_env_vars
    from .provider_checks import should_warn_for_provider as should_warn_for_provider
    from .records import AgentCardDirectoryRecord as AgentCardDirectoryRecord
    from .records import AgentCardEntryRecord as AgentCardEntryRecord
    from .records import AgentCardScanSummary as AgentCardScanSummary
    from .records import CheckApiKeysFn as CheckApiKeysFn
    from .records import CheckSummaryReport as CheckSummaryReport
    from .records import CodexOAuthCheckRecord as CodexOAuthCheckRecord
    from .records import ConfigFileKind as ConfigFileKind
    from .records import ConfigFileShowReport as ConfigFileShowReport
    from .records import ConfigParseDiagnostic as ConfigParseDiagnostic
    from .records import CuratedModelRow as CuratedModelRow
    from .records import EnvironmentCheckRecord as EnvironmentCheckRecord
    from .records import EnvironmentRow as EnvironmentRow
    from .records import FindConfigFilesFn as FindConfigFilesFn
    from .records import GetSummaryFn as GetSummaryFn
    from .records import GetSystemInfoFn as GetSystemInfoFn
    from .records import GetVersionFn as GetVersionFn
    from .records import KnownModelRow as KnownModelRow
    from .records import McpOAuthMode as McpOAuthMode
    from .records import McpServerCheckRecord as McpServerCheckRecord
    from .records import McpTokenState as McpTokenState
    from .records import ModelSecretRequirementsReport as ModelSecretRequirementsReport
    from .records import ModelsOverviewReport as ModelsOverviewReport
    from .records import ProviderCatalogScope as ProviderCatalogScope
    from .records import ProviderModelCatalogReport as ProviderModelCatalogReport
    from .records import ProviderOverviewRow as ProviderOverviewRow
    from .records import ProviderStatusRow as ProviderStatusRow
    from .records import SecretsParseDiagnostic as SecretsParseDiagnostic
    from .records import SettingsTableRow as SettingsTableRow
    from .records import SkillCheckRecord as SkillCheckRecord
    from .renderers import adjacent_settings_pairs as adjacent_settings_pairs
    from .renderers import emit_config_parse_diagnostics as emit_config_parse_diagnostics
    from .renderers import emit_secrets_parse_diagnostics as emit_secrets_parse_diagnostics
    from .renderers import format_environment_row as format_environment_row
    from .renderers import format_keyring_status as format_keyring_status
    from .renderers import format_provider_row as format_provider_row
    from .renderers import print_section_header as print_section_header
    from .renderers import render_check_summary as render_check_summary
    from .renderers import render_config_file_show as render_config_file_show
    from .renderers import render_model_secret_requirements as render_model_secret_requirements
    from .renderers import render_models_overview as render_models_overview
    from .renderers import render_provider_model_catalog as render_provider_model_catalog
    from .renderers import split_provider_status_rows as split_provider_status_rows
    from .summary_checks import collect_agent_cards_check as collect_agent_cards_check
    from .summary_checks import collect_check_summary as collect_check_summary
    from .summary_checks import collect_environment_checks as collect_environment_checks
    from .summary_checks import collect_mcp_server_checks as collect_mcp_server_checks
    from .summary_checks import (
        collect_overlay_preset_collision_messages as collect_overlay_preset_collision_messages,
    )
    from .text_utils import clean_string_values as clean_string_values
    from .text_utils import format_step_interval as format_step_interval
    from .text_utils import relative_summary_path as relative_summary_path
    from .text_utils import split_model_specs as split_model_specs
    from .text_utils import truncate_server_display as truncate_server_display
    from .text_utils import truncate_summary_text as truncate_summary_text


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = vars(import_module(module_name))[attr_name]
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
