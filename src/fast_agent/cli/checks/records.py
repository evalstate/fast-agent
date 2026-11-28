"""Typed diagnostic records and shared data models for CLI checks."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TypeAlias

from fast_agent.core.keyring_utils import KeyringStatus
from fast_agent.llm.provider_types import Provider
from fast_agent.paths import HomePaths

SettingsTableRow: TypeAlias = tuple[str, str]
ProviderStatusRow: TypeAlias = tuple[str, dict[str, str]]
EnvironmentRow: TypeAlias = tuple[str, str, str, str]


class FindConfigFilesFn(Protocol):
    """Callable contract for discovering config and secrets paths."""

    def __call__(
        self,
        start_path: Path,
        home: Path | None = None,
    ) -> dict[str, Path | None]: ...


GetSummaryFn: TypeAlias = Callable[[Path | None], dict[str, Any]]
CheckApiKeysFn: TypeAlias = Callable[
    [Mapping[str, Any], Mapping[str, Any]],
    dict[str, dict[str, str]],
]
GetSystemInfoFn: TypeAlias = Callable[[], dict[str, str]]
GetVersionFn: TypeAlias = Callable[[], str]

ConfigFileKind: TypeAlias = Literal["config", "secrets"]
McpOAuthMode: TypeAlias = Literal["not_applicable", "enabled", "disabled"]
McpTokenState: TypeAlias = Literal[
    "not_applicable",
    "present",
    "missing",
    "keyring_unavailable",
    "keyring_unwritable",
    "memory",
]


@dataclass(frozen=True)
class ProviderCatalogScope:
    """A CLI provider scope for model catalog inspection."""

    display_name: str
    providers: tuple[Provider, ...]


@dataclass(frozen=True)
class ConfigParseDiagnostic:
    """Parsed configuration summary plus any parse or diagnostics validation messages."""

    summary: dict[str, Any]
    parse_error: str | None = None
    diagnostics_warning: str | None = None


@dataclass(frozen=True)
class SecretsParseDiagnostic:
    """Parsed secrets summary plus any parse warning."""

    summary: dict[str, Any]
    parse_error: str | None = None


@dataclass(frozen=True)
class ConfigFileShowReport:
    """Result of reading and validating a config or secrets file for `check show`."""

    file_type: ConfigFileKind
    config_path: Path
    content: str = ""
    is_empty: bool = False
    root_key_count: int = 0
    parse_error: str | None = None


@dataclass(frozen=True)
class EnvironmentCheckRecord:
    """Diagnostic status of a configured execution environment or config-load failure."""

    name: str
    environment_type: str
    is_default: bool
    runtime_detail: str | None = None
    error: str | None = None
    valid_names: str | None = None
    is_config_error: bool = False


@dataclass(frozen=True)
class CodexOAuthCheckRecord:
    """Diagnostic status of Codex OAuth token availability."""

    available: bool
    present: bool = False
    source: str | None = None
    expires_at: int | float | None = None
    expired: bool = False


@dataclass(frozen=True)
class McpServerCheckRecord:
    """Diagnostic status of a configured MCP server and its OAuth/keyring state."""

    name: str
    transport: str
    command: str
    url: str
    oauth_mode: McpOAuthMode
    token_state: McpTokenState


@dataclass(frozen=True)
class SkillCheckRecord:
    """Diagnostic record for a discovered Agent Skill manifest."""

    name: str
    description: str | None
    path: Path


@dataclass(frozen=True)
class AgentCardEntryRecord:
    """Diagnostic status of a single scanned AgentCard or ToolCard entry."""

    name: str
    card_type: str
    path: Path
    ignored_reason: str | None = None
    errors: tuple[str, ...] = ()
    runtime_mcp_count: int = 0


@dataclass(frozen=True)
class AgentCardDirectoryRecord:
    """Diagnostic scan result for one AgentCard or ToolCard directory."""

    label: str
    directory: Path
    entries: tuple[AgentCardEntryRecord, ...]


@dataclass(frozen=True)
class AgentCardScanSummary:
    """Aggregated AgentCard/ToolCard scan results and cross-card warnings."""

    found_card_dir: bool
    directories: tuple[AgentCardDirectoryRecord, ...]
    default_agent_names: tuple[str, ...]
    api_warning_messages: tuple[str, ...]


@dataclass(frozen=True)
class CheckSummaryReport:
    """Complete diagnostic snapshot for `fast-agent check`."""

    cwd: Path
    search_root: Path
    config_files: dict[str, Path | None]
    system_info: dict[str, str]
    config_diagnostic: ConfigParseDiagnostic
    secrets_diagnostic: SecretsParseDiagnostic
    config_summary: dict[str, Any]
    secrets_summary: dict[str, Any]
    api_keys: dict[str, dict[str, str]]
    missing_api_key_env_vars: tuple[str, ...]
    fastagent_version: str
    home_override: str | Path
    effective_settings_error: str | None
    keyring_status: KeyringStatus
    codex_oauth: CodexOAuthCheckRecord
    mcp_servers: tuple[McpServerCheckRecord, ...]
    skills_dirs: list[Path]
    skills_manifests: tuple[SkillCheckRecord, ...]
    skill_errors: list[dict[str, str]]
    home_paths: HomePaths
    server_names: set[str] | None
    agent_cards: AgentCardScanSummary
    overlay_preset_collision_messages: tuple[str, ...]
    environments: tuple[EnvironmentCheckRecord, ...]


@dataclass(frozen=True)
class ProviderOverviewRow:
    """One row in `fast-agent check models` provider overview."""

    arg_name: str
    scope_text: str
    is_active: bool


@dataclass(frozen=True)
class ModelsOverviewReport:
    """Diagnostic snapshot for `fast-agent check models`."""

    provider_rows: tuple[ProviderOverviewRow, ...]
    arg_aliases: tuple[tuple[str, str], ...]
    named_aliases: tuple[tuple[str, str], ...]
    config_diagnostic: ConfigParseDiagnostic
    secrets_diagnostic: SecretsParseDiagnostic


@dataclass(frozen=True)
class CuratedModelRow:
    """One curated model entry in a provider catalog."""

    provider_display: str
    alias: str | None
    fast: bool
    model: str


@dataclass(frozen=True)
class KnownModelRow:
    """One model entry in the full known-models table."""

    provider_display: str
    tags: tuple[str, ...]
    model: str | None


@dataclass(frozen=True)
class ProviderModelCatalogReport:
    """Diagnostic snapshot for `fast-agent check models <provider>`."""

    provider_name: str
    scope: ProviderCatalogScope
    show_all: bool
    curated_rows: tuple[CuratedModelRow, ...]
    all_model_rows: tuple[KnownModelRow, ...]
    has_additional_models: bool


@dataclass(frozen=True)
class ModelSecretRequirementsReport:
    """Diagnostic snapshot for `fast-agent check models --for-model`."""

    specs: list[str]
    resolved_entries: list[dict[str, Any]]
    unique_secret_envs: list[str]
    payload: dict[str, Any]
    config_diagnostic: ConfigParseDiagnostic
    secrets_diagnostic: SecretsParseDiagnostic
