"""Full environment, MCP, skills, overlays, and AgentCard diagnostic collectors."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.cli.checks.config_checks import (
    build_server_names_from_config,
    effective_home_override,
    find_config_files,
    get_fastagent_version,
    get_system_info,
    resolve_config_and_secrets_diagnostics,
    validate_effective_settings,
)
from fast_agent.cli.checks.provider_checks import (
    check_api_keys,
    collect_codex_oauth_check,
    missing_api_key_env_vars,
    should_warn_for_provider,
)
from fast_agent.cli.checks.records import (
    AgentCardDirectoryRecord,
    AgentCardEntryRecord,
    AgentCardScanSummary,
    CheckApiKeysFn,
    CheckSummaryReport,
    EnvironmentCheckRecord,
    FindConfigFilesFn,
    GetSummaryFn,
    GetSystemInfoFn,
    GetVersionFn,
    McpOAuthMode,
    McpServerCheckRecord,
    McpTokenState,
    SkillCheckRecord,
)
from fast_agent.config import (
    MCPServerSettings,
    Settings,
    deep_merge,
    load_implicit_settings,
    load_yaml_mapping,
)
from fast_agent.core.agent_card_validation import AgentCardScanResult, scan_agent_card_directory
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.core.keyring_utils import KeyringStatus, get_keyring_status
from fast_agent.core.logging.logger import get_logger
from fast_agent.home import resolve_fast_agent_home
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import load_model_overlay_registry
from fast_agent.llm.model_selection import ModelSelectionCatalog
from fast_agent.paths import HomePaths, default_skill_paths, resolve_home_paths
from fast_agent.skills import SkillRegistry
from fast_agent.tools.environment_config import LocalEnvironmentSpec
from fast_agent.tools.environment_factory import build_environment
from fast_agent.utils.transports import uses_mcp_remote_transport

logger = get_logger(__name__)


def _load_optional_keyring_module() -> Any | None:  # Optional runtime keyring backend module
    try:
        import keyring as keyring_module

        return keyring_module
    except Exception:
        return None


def collect_environment_checks(
    *,
    cwd: Path,
    config_files: Mapping[str, Path | None],
    home_override: str | Path,
) -> tuple[EnvironmentCheckRecord, ...]:
    """Inspect configured execution environments without rendering Rich markup."""
    try:
        merged_settings, discovery = load_implicit_settings(start_path=cwd, home=home_override)
        secrets_path = discovery.secrets_path or config_files.get("secrets")
        if isinstance(secrets_path, Path):
            merged_settings = deep_merge(merged_settings, load_yaml_mapping(secrets_path))
        settings = Settings(**merged_settings)
    except Exception as exc:
        return (
            EnvironmentCheckRecord(
                name="config",
                environment_type="-",
                is_default=False,
                error=str(exc),
                is_config_error=True,
            ),
        )

    environment_specs = dict(settings.environments)
    environment_specs.setdefault("local", LocalEnvironmentSpec())
    valid_names = ", ".join(sorted(environment_specs))
    records: list[EnvironmentCheckRecord] = []
    for name, spec in sorted(environment_specs.items(), key=lambda item: item[0]):
        is_default = name == settings.default_environment
        try:
            environment = build_environment(
                spec,
                settings=settings,
                workspace_root=cwd,
                name=name,
            )
            runtime_info = environment.runtime_info()
            detail = runtime_info.provider or runtime_info.kind
            records.append(
                EnvironmentCheckRecord(
                    name=name,
                    environment_type=spec.type,
                    is_default=is_default,
                    runtime_detail=detail,
                )
            )
        except Exception as exc:
            records.append(
                EnvironmentCheckRecord(
                    name=name,
                    environment_type=spec.type,
                    is_default=is_default,
                    error=str(exc),
                    valid_names=valid_names,
                )
            )
    return tuple(records)


def _built_in_preset_sources() -> dict[str, str]:
    sources = dict.fromkeys(ModelFactory.MODEL_PRESETS, "built-in model preset")
    for provider_entries in ModelSelectionCatalog.CATALOG_ENTRIES_BY_PROVIDER.values():
        for entry in provider_entries:
            sources.setdefault(entry.alias, "curated model alias")
    return sources


def collect_overlay_preset_collision_messages(
    *,
    start_path: Path,
    home: str | Path | None,
) -> tuple[str, ...]:
    preset_sources = _built_in_preset_sources()
    overlay_registry = load_model_overlay_registry(start_path=start_path, home=home)

    messages: list[str] = []
    for overlay in overlay_registry.overlays:
        source = preset_sources.get(overlay.name)
        if source is None:
            continue
        message = (
            f'Local model overlay "{overlay.name}" overrides existing {source} "{overlay.name}".'
        )
        messages.append(message)
        logger.info(
            "Local model overlay overrides existing preset",
            overlay_name=overlay.name,
            source=source,
            overlay_path=str(overlay.manifest_path),
        )

    return tuple(messages)


def _build_mcp_server_settings(server: Mapping[str, str]) -> MCPServerSettings | None:
    try:
        return MCPServerSettings(
            name=server["name"],
            transport="sse"
            if server["transport"] == "SSE"
            else ("stdio" if server["transport"] == "STDIO" else "http"),
            url=(server.get("url") or None),
        )
    except Exception:
        return None


def _resolve_oauth_enabled(cfg: MCPServerSettings) -> bool:
    auth = cfg.auth
    if auth is None:
        return True
    return bool(auth.oauth)


def _resolve_oauth_persist_mode(cfg: MCPServerSettings) -> str:
    auth = cfg.auth
    if auth is None:
        return "keyring"
    return auth.persist or "keyring"


def _resolve_mcp_token_state(
    *,
    keyring_module: Any | None,
    keyring_status: KeyringStatus,
    cfg: MCPServerSettings,
    compute_server_identity: Callable[[MCPServerSettings], str],
    oauth_enabled: bool,
    persist: str,
) -> McpTokenState:
    if not oauth_enabled:
        return "not_applicable"
    if keyring_module is not None and keyring_status.writable and persist == "keyring":
        identity = compute_server_identity(cfg)
        token_key = f"oauth:tokens:{identity}"
        try:
            has_token = keyring_module.get_password("fast-agent-mcp", token_key) is not None
        except Exception:
            has_token = False
        return "present" if has_token else "missing"
    if persist == "keyring" and not keyring_status.available:
        return "keyring_unavailable"
    if persist == "keyring" and not keyring_status.writable:
        return "keyring_unwritable"
    if persist == "memory":
        return "memory"
    return "not_applicable"


def _resolve_mcp_oauth_state(
    *,
    keyring_module: Any | None,
    keyring_status: KeyringStatus,
    cfg: MCPServerSettings | None,
    compute_server_identity: Callable[[MCPServerSettings], str],
) -> tuple[McpOAuthMode, McpTokenState]:
    if cfg is None or not uses_mcp_remote_transport(cfg.transport):
        return "not_applicable", "not_applicable"

    oauth_enabled = _resolve_oauth_enabled(cfg)
    oauth_mode: McpOAuthMode = "enabled" if oauth_enabled else "disabled"
    token_state = _resolve_mcp_token_state(
        keyring_module=keyring_module,
        keyring_status=keyring_status,
        cfg=cfg,
        compute_server_identity=compute_server_identity,
        oauth_enabled=oauth_enabled,
        persist=_resolve_oauth_persist_mode(cfg),
    )
    return oauth_mode, token_state


def collect_mcp_server_checks(
    *,
    config_summary: Mapping[str, Any],
    keyring_module: Any | None,
    keyring_status: KeyringStatus,
) -> tuple[McpServerCheckRecord, ...]:
    """Inspect configured MCP servers and their OAuth/keyring token states."""
    if config_summary.get("status") != "parsed":
        return ()

    mcp_servers = config_summary.get("mcp_servers", [])
    if not isinstance(mcp_servers, list) or not mcp_servers:
        return ()

    from fast_agent.mcp.oauth_client import compute_server_identity

    records: list[McpServerCheckRecord] = []
    for server in mcp_servers:
        if not isinstance(server, dict):
            continue
        cfg = _build_mcp_server_settings(server)
        oauth_mode, token_state = _resolve_mcp_oauth_state(
            keyring_module=keyring_module,
            keyring_status=keyring_status,
            cfg=cfg,
            compute_server_identity=compute_server_identity,
        )
        records.append(
            McpServerCheckRecord(
                name=server["name"],
                transport=server["transport"],
                command=server["command"],
                url=server["url"],
                oauth_mode=oauth_mode,
                token_state=token_state,
            )
        )
    return tuple(records)


def _collect_card_directories(home_paths: HomePaths) -> list[tuple[str, Path]]:
    return [
        ("Agent Cards", home_paths.agent_cards),
        ("Tool Cards", home_paths.tool_cards),
    ]


def _collect_all_card_names(
    card_directories: list[tuple[str, Path]],
    *,
    server_names: set[str] | None,
) -> tuple[bool, set[str]]:
    found_card_dir = False
    all_card_names: set[str] = set()
    for _, directory in card_directories:
        if not directory.is_dir():
            continue
        found_card_dir = True
        entries = scan_agent_card_directory(directory, server_names=server_names)
        for entry in entries:
            if entry.name != "—" and entry.ignored_reason is None:
                all_card_names.add(entry.name)
    return found_card_dir, all_card_names


def _load_agent_cards_for_status(entry: AgentCardScanResult) -> list[Any]:
    try:
        from fast_agent.core.agent_card_loader import load_agent_cards

        return load_agent_cards(entry.path)
    except Exception:
        return []


def _update_default_agent_tracking(
    *,
    card_name: str,
    config: AgentConfig | None,
    default_agent_names: list[str],
    default_agent_seen: set[str],
) -> None:
    if config is None or not config.default:
        return
    if card_name in default_agent_seen:
        return
    default_agent_names.append(card_name)
    default_agent_seen.add(card_name)


def _runtime_mcp_entry_count(config: AgentConfig | None) -> int:
    if config is None:
        return 0
    return len(config.mcp_connect or [])


def _record_missing_api_key_warning(
    *,
    card_name: str,
    model: str | None,
    api_keys: Mapping[str, Mapping[str, str]],
    config_summary: Mapping[str, Any],
    warned_cards: set[str],
    api_warning_messages: list[str],
) -> None:
    if not model:
        return
    try:
        model_config = ModelFactory.parse_model_string(model)
    except ModelConfigError:
        return

    provider = model_config.provider
    if not should_warn_for_provider(provider, config_summary):
        return

    key_status = api_keys.get(provider.config_name)
    if not key_status or key_status.get("env") or key_status.get("config"):
        return

    api_warning_messages.append(
        f'Warning: Card "{card_name}" uses model "{model}" '
        f"({provider.display_name}) but no API key configured."
    )
    warned_cards.add(card_name)


def _collect_agent_card_entry_record(
    entry: AgentCardScanResult,
    *,
    api_keys: Mapping[str, Mapping[str, str]],
    config_summary: Mapping[str, Any],
    warned_cards: set[str],
    api_warning_messages: list[str],
    default_agent_names: list[str],
    default_agent_seen: set[str],
) -> AgentCardEntryRecord:
    if entry.errors or entry.ignored_reason is not None or entry.name in warned_cards:
        return AgentCardEntryRecord(
            name=entry.name,
            card_type=entry.type,
            path=entry.path,
            ignored_reason=entry.ignored_reason,
            errors=tuple(entry.errors),
            runtime_mcp_count=0,
        )

    runtime_mcp_count = 0
    cards = _load_agent_cards_for_status(entry)
    for card in cards:
        raw_config = card.agent_data.get("config")
        config = raw_config if isinstance(raw_config, AgentConfig) else None
        runtime_mcp_count += _runtime_mcp_entry_count(config)
        _update_default_agent_tracking(
            card_name=card.name,
            config=config,
            default_agent_names=default_agent_names,
            default_agent_seen=default_agent_seen,
        )
        _record_missing_api_key_warning(
            card_name=card.name,
            model=config.model if config else None,
            api_keys=api_keys,
            config_summary=config_summary,
            warned_cards=warned_cards,
            api_warning_messages=api_warning_messages,
        )

    return AgentCardEntryRecord(
        name=entry.name,
        card_type=entry.type,
        path=entry.path,
        ignored_reason=entry.ignored_reason,
        errors=tuple(entry.errors),
        runtime_mcp_count=runtime_mcp_count,
    )


def collect_agent_cards_check(
    *,
    home_paths: HomePaths,
    server_names: set[str] | None,
    api_keys: Mapping[str, Mapping[str, str]],
    config_summary: Mapping[str, Any],
) -> AgentCardScanSummary:
    """Scan local AgentCard/ToolCard directories and collect cross-card diagnostics."""
    card_directories = _collect_card_directories(home_paths)
    found_card_dir, all_card_names = _collect_all_card_names(
        card_directories,
        server_names=server_names,
    )

    api_warning_messages: list[str] = []
    warned_cards: set[str] = set()
    default_agent_names: list[str] = []
    default_agent_seen: set[str] = set()
    directory_records: list[AgentCardDirectoryRecord] = []

    for label, directory in card_directories:
        if not directory.is_dir():
            continue

        entries = scan_agent_card_directory(
            directory,
            server_names=server_names,
            extra_agent_names=all_card_names,
        )
        entry_records = tuple(
            _collect_agent_card_entry_record(
                entry,
                api_keys=api_keys,
                config_summary=config_summary,
                warned_cards=warned_cards,
                api_warning_messages=api_warning_messages,
                default_agent_names=default_agent_names,
                default_agent_seen=default_agent_seen,
            )
            for entry in entries
        )
        directory_records.append(
            AgentCardDirectoryRecord(
                label=label,
                directory=directory,
                entries=entry_records,
            )
        )

    return AgentCardScanSummary(
        found_card_dir=found_card_dir,
        directories=tuple(directory_records),
        default_agent_names=tuple(default_agent_names),
        api_warning_messages=tuple(api_warning_messages),
    )


def collect_check_summary(
    home: Path | None = None,
    *,
    cwd: Path | None = None,
    find_config_files_fn: FindConfigFilesFn = find_config_files,
    get_config_summary_fn: GetSummaryFn | None = None,
    get_secrets_summary_fn: GetSummaryFn | None = None,
    check_api_keys_fn: CheckApiKeysFn = check_api_keys,
    get_system_info_fn: GetSystemInfoFn = get_system_info,
    get_fastagent_version_fn: GetVersionFn = get_fastagent_version,
) -> CheckSummaryReport:
    """Collect the complete `fast-agent check` diagnostic snapshot without console rendering."""
    workspace_cwd = cwd if cwd is not None else Path.cwd()
    resolved_home = resolve_fast_agent_home(cwd=workspace_cwd, cli_override=home)
    search_root = resolved_home.path if resolved_home is not None else workspace_cwd
    config_files = find_config_files_fn(workspace_cwd, home=home)
    system_info = get_system_info_fn()
    config_diagnostic, secrets_diagnostic = resolve_config_and_secrets_diagnostics(
        config_files,
        get_config_summary_fn=get_config_summary_fn,
        get_secrets_summary_fn=get_secrets_summary_fn,
    )
    config_summary = config_diagnostic.summary
    secrets_summary = secrets_diagnostic.summary
    api_keys = check_api_keys_fn(secrets_summary, config_summary)
    fastagent_version = get_fastagent_version_fn()
    home_override = effective_home_override(
        home=home,
        config_summary=config_summary,
    )
    effective_settings_error = validate_effective_settings(
        cwd=workspace_cwd,
        config_files=config_files,
        home_override=home_override,
    )
    keyring_module = _load_optional_keyring_module()
    keyring_status = get_keyring_status()
    codex_oauth = collect_codex_oauth_check()
    mcp_servers = collect_mcp_server_checks(
        config_summary=config_summary,
        keyring_module=keyring_module,
        keyring_status=keyring_status,
    )

    skills_override = config_summary.get("skills_directories")
    override_directories = (
        [Path(entry).expanduser() for entry in skills_override]
        if isinstance(skills_override, list)
        else None
    )
    default_directories = (
        default_skill_paths(cwd=search_root, override=home_override)
        if override_directories is None
        else None
    )
    skills_registry = SkillRegistry(
        base_dir=search_root,
        directories=override_directories
        if override_directories is not None
        else default_directories,
    )
    skills_dirs = list(skills_registry.directories)
    raw_manifests, skill_errors = skills_registry.load_manifests_with_errors()
    skills_manifests = tuple(
        SkillCheckRecord(
            name=manifest.name,
            description=manifest.description,
            path=manifest.path,
        )
        for manifest in raw_manifests
    )
    home_paths = resolve_home_paths(cwd=workspace_cwd, override=home_override)
    server_names = build_server_names_from_config(config_summary)
    agent_cards = collect_agent_cards_check(
        home_paths=home_paths,
        server_names=server_names,
        api_keys=api_keys,
        config_summary=config_summary,
    )
    overlay_preset_collision_messages = collect_overlay_preset_collision_messages(
        start_path=workspace_cwd,
        home=home_override,
    )
    environments = collect_environment_checks(
        cwd=workspace_cwd,
        config_files=config_files,
        home_override=home_override,
    )

    return CheckSummaryReport(
        cwd=workspace_cwd,
        search_root=search_root,
        config_files=config_files,
        system_info=system_info,
        config_diagnostic=config_diagnostic,
        secrets_diagnostic=secrets_diagnostic,
        config_summary=config_summary,
        secrets_summary=secrets_summary,
        api_keys=api_keys,
        missing_api_key_env_vars=missing_api_key_env_vars(),
        fastagent_version=fastagent_version,
        home_override=home_override,
        effective_settings_error=effective_settings_error,
        keyring_status=keyring_status,
        codex_oauth=codex_oauth,
        mcp_servers=mcp_servers,
        skills_dirs=skills_dirs,
        skills_manifests=skills_manifests,
        skill_errors=skill_errors,
        home_paths=home_paths,
        server_names=server_names,
        agent_cards=agent_cards,
        overlay_preset_collision_messages=overlay_preset_collision_messages,
        environments=environments,
    )
