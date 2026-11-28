"""Diagnostic collectors, typed records, and Rich/JSON renderers for `fast-agent check`."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__ = [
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
    "PROVIDER_CATALOG_SCOPES_BY_KEY",
    "PROVIDER_CATALOG_SCOPE_ALIASES",
    "PROVIDER_CATALOG_VISIBLE_CHOICES",
    "ProviderCatalogScope",
    "ProviderModelCatalogReport",
    "ProviderOverviewRow",
    "ProviderStatusRow",
    "SecretsParseDiagnostic",
    "SettingsTableRow",
    "SkillCheckRecord",
    "adjacent_settings_pairs",
    "check_api_keys",
    "clean_string_values",
    "collect_agent_cards_check",
    "collect_check_summary",
    "collect_codex_oauth_check",
    "collect_config_summary",
    "collect_environment_checks",
    "collect_mcp_server_checks",
    "collect_model_secret_requirements",
    "collect_models_overview",
    "collect_overlay_preset_collision_messages",
    "collect_provider_model_catalog",
    "collect_secrets_summary",
    "effective_home_override",
    "emit_config_parse_diagnostics",
    "emit_secrets_parse_diagnostics",
    "extract_skills_directories",
    "find_config_files",
    "format_environment_row",
    "format_keyring_status",
    "format_provider_row",
    "format_step_interval",
    "get_fastagent_version",
    "get_system_info",
    "inspect_config_file_for_show",
    "missing_api_key_env_vars",
    "print_section_header",
    "relative_summary_path",
    "render_check_summary",
    "render_config_file_show",
    "render_model_secret_requirements",
    "render_models_overview",
    "render_provider_model_catalog",
    "resolve_config_and_secrets_diagnostics",
    "resolve_provider_catalog_scope",
    "should_warn_for_provider",
    "split_model_specs",
    "split_provider_status_rows",
    "truncate_server_display",
    "truncate_summary_text",
    "validate_effective_settings",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AgentCardDirectoryRecord": ("fast_agent.cli.checks.records", "AgentCardDirectoryRecord"),
    "AgentCardEntryRecord": ("fast_agent.cli.checks.records", "AgentCardEntryRecord"),
    "AgentCardScanSummary": ("fast_agent.cli.checks.records", "AgentCardScanSummary"),
    "CheckApiKeysFn": ("fast_agent.cli.checks.records", "CheckApiKeysFn"),
    "CheckSummaryReport": ("fast_agent.cli.checks.records", "CheckSummaryReport"),
    "CodexOAuthCheckRecord": ("fast_agent.cli.checks.records", "CodexOAuthCheckRecord"),
    "ConfigFileKind": ("fast_agent.cli.checks.records", "ConfigFileKind"),
    "ConfigFileShowReport": ("fast_agent.cli.checks.records", "ConfigFileShowReport"),
    "ConfigParseDiagnostic": ("fast_agent.cli.checks.records", "ConfigParseDiagnostic"),
    "CuratedModelRow": ("fast_agent.cli.checks.records", "CuratedModelRow"),
    "EnvironmentCheckRecord": ("fast_agent.cli.checks.records", "EnvironmentCheckRecord"),
    "EnvironmentRow": ("fast_agent.cli.checks.records", "EnvironmentRow"),
    "FindConfigFilesFn": ("fast_agent.cli.checks.records", "FindConfigFilesFn"),
    "GetSummaryFn": ("fast_agent.cli.checks.records", "GetSummaryFn"),
    "GetSystemInfoFn": ("fast_agent.cli.checks.records", "GetSystemInfoFn"),
    "GetVersionFn": ("fast_agent.cli.checks.records", "GetVersionFn"),
    "KnownModelRow": ("fast_agent.cli.checks.records", "KnownModelRow"),
    "McpOAuthMode": ("fast_agent.cli.checks.records", "McpOAuthMode"),
    "McpServerCheckRecord": ("fast_agent.cli.checks.records", "McpServerCheckRecord"),
    "McpTokenState": ("fast_agent.cli.checks.records", "McpTokenState"),
    "ModelSecretRequirementsReport": (
        "fast_agent.cli.checks.records",
        "ModelSecretRequirementsReport",
    ),
    "ModelsOverviewReport": ("fast_agent.cli.checks.records", "ModelsOverviewReport"),
    "ProviderCatalogScope": ("fast_agent.cli.checks.records", "ProviderCatalogScope"),
    "ProviderModelCatalogReport": ("fast_agent.cli.checks.records", "ProviderModelCatalogReport"),
    "ProviderOverviewRow": ("fast_agent.cli.checks.records", "ProviderOverviewRow"),
    "ProviderStatusRow": ("fast_agent.cli.checks.records", "ProviderStatusRow"),
    "SecretsParseDiagnostic": ("fast_agent.cli.checks.records", "SecretsParseDiagnostic"),
    "SettingsTableRow": ("fast_agent.cli.checks.records", "SettingsTableRow"),
    "SkillCheckRecord": ("fast_agent.cli.checks.records", "SkillCheckRecord"),
    "clean_string_values": ("fast_agent.cli.checks.text_utils", "clean_string_values"),
    "format_step_interval": ("fast_agent.cli.checks.text_utils", "format_step_interval"),
    "relative_summary_path": ("fast_agent.cli.checks.text_utils", "relative_summary_path"),
    "split_model_specs": ("fast_agent.cli.checks.text_utils", "split_model_specs"),
    "truncate_server_display": ("fast_agent.cli.checks.text_utils", "truncate_server_display"),
    "truncate_summary_text": ("fast_agent.cli.checks.text_utils", "truncate_summary_text"),
    "collect_config_summary": ("fast_agent.cli.checks.config_checks", "collect_config_summary"),
    "collect_secrets_summary": ("fast_agent.cli.checks.config_checks", "collect_secrets_summary"),
    "effective_home_override": ("fast_agent.cli.checks.config_checks", "effective_home_override"),
    "extract_skills_directories": (
        "fast_agent.cli.checks.config_checks",
        "extract_skills_directories",
    ),
    "find_config_files": ("fast_agent.cli.checks.config_checks", "find_config_files"),
    "get_fastagent_version": ("fast_agent.cli.checks.config_checks", "get_fastagent_version"),
    "get_system_info": ("fast_agent.cli.checks.config_checks", "get_system_info"),
    "inspect_config_file_for_show": (
        "fast_agent.cli.checks.config_checks",
        "inspect_config_file_for_show",
    ),
    "resolve_config_and_secrets_diagnostics": (
        "fast_agent.cli.checks.config_checks",
        "resolve_config_and_secrets_diagnostics",
    ),
    "validate_effective_settings": (
        "fast_agent.cli.checks.config_checks",
        "validate_effective_settings",
    ),
    "check_api_keys": ("fast_agent.cli.checks.provider_checks", "check_api_keys"),
    "collect_codex_oauth_check": (
        "fast_agent.cli.checks.provider_checks",
        "collect_codex_oauth_check",
    ),
    "missing_api_key_env_vars": (
        "fast_agent.cli.checks.provider_checks",
        "missing_api_key_env_vars",
    ),
    "should_warn_for_provider": (
        "fast_agent.cli.checks.provider_checks",
        "should_warn_for_provider",
    ),
    "PROVIDER_CATALOG_SCOPES_BY_KEY": (
        "fast_agent.cli.checks.model_checks",
        "PROVIDER_CATALOG_SCOPES_BY_KEY",
    ),
    "PROVIDER_CATALOG_SCOPE_ALIASES": (
        "fast_agent.cli.checks.model_checks",
        "PROVIDER_CATALOG_SCOPE_ALIASES",
    ),
    "PROVIDER_CATALOG_VISIBLE_CHOICES": (
        "fast_agent.cli.checks.model_checks",
        "PROVIDER_CATALOG_VISIBLE_CHOICES",
    ),
    "collect_model_secret_requirements": (
        "fast_agent.cli.checks.model_checks",
        "collect_model_secret_requirements",
    ),
    "collect_models_overview": ("fast_agent.cli.checks.model_checks", "collect_models_overview"),
    "collect_provider_model_catalog": (
        "fast_agent.cli.checks.model_checks",
        "collect_provider_model_catalog",
    ),
    "resolve_provider_catalog_scope": (
        "fast_agent.cli.checks.model_checks",
        "resolve_provider_catalog_scope",
    ),
    "collect_agent_cards_check": (
        "fast_agent.cli.checks.summary_checks",
        "collect_agent_cards_check",
    ),
    "collect_check_summary": ("fast_agent.cli.checks.summary_checks", "collect_check_summary"),
    "collect_environment_checks": (
        "fast_agent.cli.checks.summary_checks",
        "collect_environment_checks",
    ),
    "collect_mcp_server_checks": (
        "fast_agent.cli.checks.summary_checks",
        "collect_mcp_server_checks",
    ),
    "collect_overlay_preset_collision_messages": (
        "fast_agent.cli.checks.summary_checks",
        "collect_overlay_preset_collision_messages",
    ),
    "adjacent_settings_pairs": ("fast_agent.cli.checks.renderers", "adjacent_settings_pairs"),
    "emit_config_parse_diagnostics": (
        "fast_agent.cli.checks.renderers",
        "emit_config_parse_diagnostics",
    ),
    "emit_secrets_parse_diagnostics": (
        "fast_agent.cli.checks.renderers",
        "emit_secrets_parse_diagnostics",
    ),
    "format_environment_row": ("fast_agent.cli.checks.renderers", "format_environment_row"),
    "format_keyring_status": ("fast_agent.cli.checks.renderers", "format_keyring_status"),
    "format_provider_row": ("fast_agent.cli.checks.renderers", "format_provider_row"),
    "print_section_header": ("fast_agent.cli.checks.renderers", "print_section_header"),
    "render_check_summary": ("fast_agent.cli.checks.renderers", "render_check_summary"),
    "render_config_file_show": ("fast_agent.cli.checks.renderers", "render_config_file_show"),
    "render_model_secret_requirements": (
        "fast_agent.cli.checks.renderers",
        "render_model_secret_requirements",
    ),
    "render_models_overview": ("fast_agent.cli.checks.renderers", "render_models_overview"),
    "render_provider_model_catalog": (
        "fast_agent.cli.checks.renderers",
        "render_provider_model_catalog",
    ),
    "split_provider_status_rows": ("fast_agent.cli.checks.renderers", "split_provider_status_rows"),
}

if TYPE_CHECKING:
    from fast_agent.cli.checks.config_checks import (
        collect_config_summary as collect_config_summary,
    )
    from fast_agent.cli.checks.config_checks import (
        collect_secrets_summary as collect_secrets_summary,
    )
    from fast_agent.cli.checks.config_checks import (
        effective_home_override as effective_home_override,
    )
    from fast_agent.cli.checks.config_checks import (
        extract_skills_directories as extract_skills_directories,
    )
    from fast_agent.cli.checks.config_checks import find_config_files as find_config_files
    from fast_agent.cli.checks.config_checks import get_fastagent_version as get_fastagent_version
    from fast_agent.cli.checks.config_checks import get_system_info as get_system_info
    from fast_agent.cli.checks.config_checks import (
        inspect_config_file_for_show as inspect_config_file_for_show,
    )
    from fast_agent.cli.checks.config_checks import (
        resolve_config_and_secrets_diagnostics as resolve_config_and_secrets_diagnostics,
    )
    from fast_agent.cli.checks.config_checks import (
        validate_effective_settings as validate_effective_settings,
    )
    from fast_agent.cli.checks.model_checks import (
        PROVIDER_CATALOG_SCOPE_ALIASES as PROVIDER_CATALOG_SCOPE_ALIASES,
    )
    from fast_agent.cli.checks.model_checks import (
        PROVIDER_CATALOG_SCOPES_BY_KEY as PROVIDER_CATALOG_SCOPES_BY_KEY,
    )
    from fast_agent.cli.checks.model_checks import (
        PROVIDER_CATALOG_VISIBLE_CHOICES as PROVIDER_CATALOG_VISIBLE_CHOICES,
    )
    from fast_agent.cli.checks.model_checks import (
        collect_model_secret_requirements as collect_model_secret_requirements,
    )
    from fast_agent.cli.checks.model_checks import (
        collect_models_overview as collect_models_overview,
    )
    from fast_agent.cli.checks.model_checks import (
        collect_provider_model_catalog as collect_provider_model_catalog,
    )
    from fast_agent.cli.checks.model_checks import (
        resolve_provider_catalog_scope as resolve_provider_catalog_scope,
    )
    from fast_agent.cli.checks.provider_checks import check_api_keys as check_api_keys
    from fast_agent.cli.checks.provider_checks import (
        collect_codex_oauth_check as collect_codex_oauth_check,
    )
    from fast_agent.cli.checks.provider_checks import (
        missing_api_key_env_vars as missing_api_key_env_vars,
    )
    from fast_agent.cli.checks.provider_checks import (
        should_warn_for_provider as should_warn_for_provider,
    )
    from fast_agent.cli.checks.records import AgentCardDirectoryRecord as AgentCardDirectoryRecord
    from fast_agent.cli.checks.records import AgentCardEntryRecord as AgentCardEntryRecord
    from fast_agent.cli.checks.records import AgentCardScanSummary as AgentCardScanSummary
    from fast_agent.cli.checks.records import CheckApiKeysFn as CheckApiKeysFn
    from fast_agent.cli.checks.records import CheckSummaryReport as CheckSummaryReport
    from fast_agent.cli.checks.records import CodexOAuthCheckRecord as CodexOAuthCheckRecord
    from fast_agent.cli.checks.records import ConfigFileKind as ConfigFileKind
    from fast_agent.cli.checks.records import ConfigFileShowReport as ConfigFileShowReport
    from fast_agent.cli.checks.records import ConfigParseDiagnostic as ConfigParseDiagnostic
    from fast_agent.cli.checks.records import CuratedModelRow as CuratedModelRow
    from fast_agent.cli.checks.records import EnvironmentCheckRecord as EnvironmentCheckRecord
    from fast_agent.cli.checks.records import EnvironmentRow as EnvironmentRow
    from fast_agent.cli.checks.records import FindConfigFilesFn as FindConfigFilesFn
    from fast_agent.cli.checks.records import GetSummaryFn as GetSummaryFn
    from fast_agent.cli.checks.records import GetSystemInfoFn as GetSystemInfoFn
    from fast_agent.cli.checks.records import GetVersionFn as GetVersionFn
    from fast_agent.cli.checks.records import KnownModelRow as KnownModelRow
    from fast_agent.cli.checks.records import McpOAuthMode as McpOAuthMode
    from fast_agent.cli.checks.records import McpServerCheckRecord as McpServerCheckRecord
    from fast_agent.cli.checks.records import McpTokenState as McpTokenState
    from fast_agent.cli.checks.records import (
        ModelSecretRequirementsReport as ModelSecretRequirementsReport,
    )
    from fast_agent.cli.checks.records import ModelsOverviewReport as ModelsOverviewReport
    from fast_agent.cli.checks.records import ProviderCatalogScope as ProviderCatalogScope
    from fast_agent.cli.checks.records import (
        ProviderModelCatalogReport as ProviderModelCatalogReport,
    )
    from fast_agent.cli.checks.records import ProviderOverviewRow as ProviderOverviewRow
    from fast_agent.cli.checks.records import ProviderStatusRow as ProviderStatusRow
    from fast_agent.cli.checks.records import SecretsParseDiagnostic as SecretsParseDiagnostic
    from fast_agent.cli.checks.records import SettingsTableRow as SettingsTableRow
    from fast_agent.cli.checks.records import SkillCheckRecord as SkillCheckRecord
    from fast_agent.cli.checks.renderers import adjacent_settings_pairs as adjacent_settings_pairs
    from fast_agent.cli.checks.renderers import (
        emit_config_parse_diagnostics as emit_config_parse_diagnostics,
    )
    from fast_agent.cli.checks.renderers import (
        emit_secrets_parse_diagnostics as emit_secrets_parse_diagnostics,
    )
    from fast_agent.cli.checks.renderers import format_environment_row as format_environment_row
    from fast_agent.cli.checks.renderers import format_keyring_status as format_keyring_status
    from fast_agent.cli.checks.renderers import format_provider_row as format_provider_row
    from fast_agent.cli.checks.renderers import print_section_header as print_section_header
    from fast_agent.cli.checks.renderers import render_check_summary as render_check_summary
    from fast_agent.cli.checks.renderers import render_config_file_show as render_config_file_show
    from fast_agent.cli.checks.renderers import (
        render_model_secret_requirements as render_model_secret_requirements,
    )
    from fast_agent.cli.checks.renderers import render_models_overview as render_models_overview
    from fast_agent.cli.checks.renderers import (
        render_provider_model_catalog as render_provider_model_catalog,
    )
    from fast_agent.cli.checks.renderers import (
        split_provider_status_rows as split_provider_status_rows,
    )
    from fast_agent.cli.checks.summary_checks import (
        collect_agent_cards_check as collect_agent_cards_check,
    )
    from fast_agent.cli.checks.summary_checks import collect_check_summary as collect_check_summary
    from fast_agent.cli.checks.summary_checks import (
        collect_environment_checks as collect_environment_checks,
    )
    from fast_agent.cli.checks.summary_checks import (
        collect_mcp_server_checks as collect_mcp_server_checks,
    )
    from fast_agent.cli.checks.summary_checks import (
        collect_overlay_preset_collision_messages as collect_overlay_preset_collision_messages,
    )
    from fast_agent.cli.checks.text_utils import clean_string_values as clean_string_values
    from fast_agent.cli.checks.text_utils import format_step_interval as format_step_interval
    from fast_agent.cli.checks.text_utils import relative_summary_path as relative_summary_path
    from fast_agent.cli.checks.text_utils import split_model_specs as split_model_specs
    from fast_agent.cli.checks.text_utils import truncate_server_display as truncate_server_display
    from fast_agent.cli.checks.text_utils import truncate_summary_text as truncate_summary_text


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'") from exc
    value = vars(import_module(module_name))[attr_name]
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
