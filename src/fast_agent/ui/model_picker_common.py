from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qsl

from fast_agent.config import get_settings
from fast_agent.constants import DEFAULT_HOME_DIR, FAST_AGENT_RUNTIME_HOME
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.model_overlays import load_model_overlay_registry, resolve_model_overlay_paths
from fast_agent.llm.model_selection import CatalogModelEntry, ModelSelectionCatalog
from fast_agent.llm.provider.anthropic.vertex_config import anthropic_vertex_ready
from fast_agent.llm.provider.google.vertex_config import (
    google_vertex_legacy_enabled,
    google_vertex_ready,
)
from fast_agent.llm.provider_key_manager import ProviderKeyManager
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import available_reasoning_values, format_reasoning_setting
from fast_agent.paths import resolve_config_base
from fast_agent.utils.huggingface_hub import get_huggingface_hub_token, get_huggingface_profile
from fast_agent.utils.text import strip_str_to_none

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from fast_agent.llm.compaction_support import CompactAt
    from fast_agent.llm.model_overlays import LoadedModelOverlay

ModelSource = Literal["curated", "all"]
ModelAvailability = Literal["active", "attention", "inactive"]


NO_HOME_SAVE_MESSAGE = "Saving models is disabled with --no-home."

PICKER_PROVIDER_ORDER: tuple[Provider, ...] = (
    Provider.RESPONSES,
    Provider.OPENRESPONSES,
    Provider.CODEX_RESPONSES,
    Provider.COPILOT,
    Provider.ANTHROPIC,
    Provider.HUGGINGFACE,
    Provider.GOOGLE,
    Provider.GOOGLE_VERTEX,
    Provider.XAI,
    Provider.META_AI,
    Provider.DEEPSEEK,
    Provider.ZAI,
    Provider.MOONSHOT,
    Provider.GENERIC,
    Provider.ANTHROPIC_VERTEX,
    Provider.OPENAI,
    Provider.GROQ,
    Provider.AZURE,
    Provider.BEDROCK,
    Provider.ALIYUN,
    Provider.OPENROUTER,
    Provider.FAST_AGENT,
)

MANUAL_MODEL_PROVIDERS: tuple[Provider, ...] = (
    Provider.OPENROUTER,
    Provider.AZURE,
    Provider.BEDROCK,
)

VERTEX_DOCTOR_COMMANDS = {
    provider.config_name: f"fast-agent model doctor --provider {provider.config_name}"
    for provider in (Provider.GOOGLE_VERTEX, Provider.ANTHROPIC_VERTEX)
}
PROVIDER_PREFIX_DELIMITERS = ("/", ".")


@dataclass(frozen=True)
class ProviderActivation:
    provider: Provider


@dataclass(frozen=True)
class ProviderOption:
    provider: Provider | None
    active: bool
    curated_entries: tuple[CatalogModelEntry, ...]
    key: str | None = None
    display_name: str | None = None
    overlay_group: bool = False
    disabled_reason: str | None = None
    credential_label: str | None = None
    oauth_pending: bool = False
    oauth_ready: bool = False

    @property
    def option_key(self) -> str:
        if self.key is not None:
            return self.key
        if self.provider is None:
            raise ValueError("Provider option requires key when provider is unset")
        return self.provider.config_name


@dataclass(frozen=True)
class ModelOption:
    spec: str
    label: str
    preset_token: str | None = None
    fast: bool = False
    activation_action: ProviderActivation | None = None


@dataclass(frozen=True)
class ModelCapabilities:
    provider: Provider
    model_name: str
    reasoning_values: tuple[str, ...]
    default_reasoning: str
    web_search_supported: bool
    context_window: int | None
    supports_long_context: bool
    long_context_enabled: bool
    long_context_window: int | None
    cache_ttl_default: str | None
    compact_at: CompactAt | None = None


@dataclass(frozen=True)
class OverlayPickerAccess:
    inherited_provider: Provider | None = None
    credential_label: str | None = None
    disabled_reason: str | None = None
    session_bearer: bool = False


@dataclass(frozen=True)
class ModelPickerSnapshot:
    providers: tuple[ProviderOption, ...]
    config_payload: dict[str, Any]
    overlay_access: dict[str, OverlayPickerAccess] = field(default_factory=dict)
    overlay_home: Path | None = None


def _azure_default_credential_is_active(config_payload: dict[str, Any]) -> bool:
    azure_cfg = config_payload.get("azure")
    if not isinstance(azure_cfg, dict):
        return False
    use_default = bool(azure_cfg.get("use_default_azure_credential"))
    base_url = azure_cfg.get("base_url")
    normalized_base_url = strip_str_to_none(base_url)
    return use_default and normalized_base_url is not None


def _huggingface_hub_is_active(_config_payload: dict[str, Any]) -> bool:
    # Local token presence only (matches ProviderKeyManager); the picker must not
    # make a network round-trip to the Hub on every open.
    return get_huggingface_hub_token() is not None


@dataclass(frozen=True, slots=True)
class ProviderCredentialSummary:
    active: bool
    label: str | None = None
    disabled_reason: str | None = None


async def preflight_copilot_auth(config_payload: dict[str, object]) -> bool:
    """Check Copilot credentials without starting login or inference."""
    from fast_agent.config import CopilotSettings
    from fast_agent.llm.provider.copilot.broker import CopilotBroker

    try:
        settings = CopilotSettings.model_validate(config_payload.get("copilot") or {})
        return await CopilotBroker(settings).has_credentials(timeout=2.0)
    except Exception:
        # Selection retains the activation flow and its actionable setup/auth errors.
        return False


def provider_credential_summary(
    provider: Provider,
    config_payload: dict[str, Any],
    *,
    copilot_authenticated: bool = False,
    defer_oauth: bool = False,
) -> ProviderCredentialSummary:
    """Return whether a provider is usable and a short credential source label."""
    if provider == Provider.COPILOT:
        # Rendering uses only the async preflight result, never stored credentials.
        return ProviderCredentialSummary(
            active=copilot_authenticated,
            label=("env" if "COPILOT_GITHUB_TOKEN" in os.environ else "OAuth")
            if copilot_authenticated
            else None,
        )

    if provider in {Provider.ANTHROPIC_VERTEX, Provider.GOOGLE_VERTEX}:
        readiness = (
            google_vertex_ready if provider is Provider.GOOGLE_VERTEX else anthropic_vertex_ready
        )
        ready, reason = readiness(config_payload)
        return ProviderCredentialSummary(
            active=ready, label="ADC" if ready else None, disabled_reason=reason
        )

    if provider == Provider.GOOGLE and google_vertex_legacy_enabled(config_payload):
        return ProviderCredentialSummary(active=True, label="Vertex")

    if ProviderKeyManager.get_config_file_key(provider.config_name, config_payload):
        return ProviderCredentialSummary(active=True, label="api key")

    if ProviderKeyManager.get_env_var(provider.config_name):
        return ProviderCredentialSummary(active=True, label="env")

    if provider in {Provider.CODEX_RESPONSES, Provider.XAI}:
        return (
            ProviderCredentialSummary(False) if defer_oauth else oauth_credential_summary(provider)
        )

    if provider == Provider.HUGGINGFACE and _huggingface_hub_is_active(config_payload):
        return ProviderCredentialSummary(
            active=True, label="hf profile" if get_huggingface_profile() else "hf login"
        )

    if provider == Provider.AZURE and _azure_default_credential_is_active(config_payload):
        return ProviderCredentialSummary(active=True, label="Azure default")

    if provider in {Provider.FAST_AGENT, Provider.GENERIC}:
        return ProviderCredentialSummary(active=True, label="local")

    return ProviderCredentialSummary(active=False)


def oauth_credential_summary(provider: Provider) -> ProviderCredentialSummary:
    """Probe stored credentials separately from any API key (xAI Fast requires OAuth)."""
    if provider == Provider.CODEX_RESPONSES:
        from fast_agent.cli.codex_oauth_display import codex_oauth_source_label
        from fast_agent.llm.provider.openai.codex_oauth import get_codex_token_status

        status = get_codex_token_status()
        if bool(status.get("present")) and not bool(status.get("expired")):
            return ProviderCredentialSummary(
                active=True,
                label=codex_oauth_source_label(status.get("source")),
            )
        return ProviderCredentialSummary(active=False)

    if provider == Provider.XAI:
        from fast_agent.llm.provider.openai.xai_oauth import get_xai_token_status

        status = get_xai_token_status()
        if bool(status.get("present")) and not bool(status.get("expired")):
            source = status.get("source")
            if source == "keyring":
                label = "OAuth keyring"
            elif source == "file":
                label = "OAuth file"
            else:
                label = "OAuth"
            return ProviderCredentialSummary(active=True, label=label)
        return ProviderCredentialSummary(active=False)

    raise ValueError(f"Unsupported OAuth provider: {provider}")


def _catalog_options_from_entries(
    entries: tuple[CatalogModelEntry, ...],
    *,
    provider: Provider,
    source: ModelSource,
    filter_current: bool = True,
) -> list[ModelOption]:
    entry_options: list[ModelOption] = []
    for entry in entries:
        spec = entry.model
        entry_options.append(
            ModelOption(
                spec=spec,
                label=format_catalog_model_entry_label(entry, spec=spec),
                preset_token=entry.alias,
                fast=entry.fast,
            )
        )

    if source == "curated":
        if not filter_current:
            return entry_options
        return [
            option for entry, option in zip(entries, entry_options, strict=True) if entry.current
        ]

    seen_identities: set[tuple[Provider, str]] = set()
    options: list[ModelOption] = list(entry_options)
    for option in entry_options:
        identity = model_identity(option.spec)
        if identity is not None:
            seen_identities.add(identity)

    for spec in _static_provider_models(provider):
        identity = model_identity(spec)
        if identity is not None and identity in seen_identities:
            continue
        if identity is not None:
            seen_identities.add(identity)
        options.append(ModelOption(spec=spec, label=f"{spec} (catalog)"))

    return options


def catalog_model_entry_tags(entry: CatalogModelEntry) -> tuple[str, ...]:
    tags: list[str] = []
    if entry.local:
        tags.append("local")
    if entry.fast:
        tags.append("fast")
    if not entry.current:
        tags.append("legacy")
    return tuple(tags)


def format_catalog_model_entry_label(entry: CatalogModelEntry, *, spec: str | None = None) -> str:
    resolved_spec = spec or entry.model
    tags = catalog_model_entry_tags(entry)
    suffix = f" ({', '.join(tags)})" if tags else ""
    label = f"{(entry.display_label or entry.alias):<19} → {resolved_spec}{suffix}"
    if entry.description:
        label = f"{label} — {entry.description}"
    return label


def model_options_for_option(
    option: ProviderOption,
    *,
    source: ModelSource,
) -> list[ModelOption]:
    provider = option.provider
    if provider in MANUAL_MODEL_PROVIDERS:
        return [ModelOption(spec=f"{provider.config_name}.", label="Enter model ID…")]
    if option.overlay_group:
        return _catalog_options_from_entries(
            option.curated_entries,
            provider=Provider.ANTHROPIC,
            source="curated",
            filter_current=False,
        )

    if provider is None:
        raise ValueError(f"Provider option '{option.option_key}' has no model provider")
    return _catalog_options_from_entries(
        option.curated_entries,
        provider=provider,
        source=source,
    )


def build_snapshot(
    config_path: str | Path | None = None,
    *,
    config_payload: dict[str, Any] | None = None,
    start_path: Path | None = None,
    copilot_authenticated: bool = False,
    defer_oauth: bool = False,
    defer_adc: bool = False,
) -> ModelPickerSnapshot:
    if config_payload is None:
        settings = get_settings(str(config_path) if config_path else None)
        config_payload = settings.model_dump()

    credential_by_provider = {
        provider: (
            ProviderCredentialSummary(False, disabled_reason="ADC not checked")
            if defer_adc and provider.config_name in VERTEX_DOCTOR_COMMANDS
            else provider_credential_summary(
                provider,
                config_payload,
                copilot_authenticated=copilot_authenticated,
                defer_oauth=defer_oauth or provider == Provider.XAI,
            )
        )
        for provider in PICKER_PROVIDER_ORDER
    }
    # Fast requires OAuth even when ordinary Grok models have an API key.
    # Check once per snapshot so exact entries and catalog rows agree.
    xai_oauth = (
        ProviderCredentialSummary(False) if defer_oauth else oauth_credential_summary(Provider.XAI)
    )
    if not credential_by_provider[Provider.XAI].active:
        credential_by_provider[Provider.XAI] = xai_oauth
    providers: list[ProviderOption] = []
    overlay_home = resolve_picker_home(
        config_path=config_path, start_path=start_path, home=config_payload.get("home")
    )
    overlay_registry = load_model_overlay_registry(home=overlay_home)
    providers.append(_overlay_group(overlay_registry.overlays))
    for provider in PICKER_PROVIDER_ORDER:
        entries = tuple(
            entry
            for entry in ModelSelectionCatalog.list_entries(
                provider,
                overlay_registry=overlay_registry,
            )
            if not entry.local
        )
        has_special_picker_flow = provider in MANUAL_MODEL_PROVIDERS or provider == Provider.GENERIC
        if not entries and not has_special_picker_flow:
            continue
        summary = credential_by_provider[provider]
        providers.append(
            ProviderOption(
                provider=provider,
                active=summary.active,
                curated_entries=entries,
                disabled_reason=summary.disabled_reason,
                credential_label=summary.label,
                oauth_ready=provider == Provider.XAI and xai_oauth.active,
                oauth_pending=defer_oauth
                and (
                    provider == Provider.XAI
                    or (provider == Provider.CODEX_RESPONSES and not summary.active)
                ),
            )
        )

    return ModelPickerSnapshot(
        providers=sorted_provider_options(providers),
        config_payload=config_payload,
        overlay_home=overlay_home,
        overlay_access={
            overlay.name: _overlay_picker_access(overlay) for overlay in overlay_registry.overlays
        },
    )


def _overlay_group(overlays: Sequence[LoadedModelOverlay]) -> ProviderOption:
    overlay_entries = tuple(
        CatalogModelEntry(
            alias=overlay.name,
            model=overlay.compiled_model_spec,
            current=overlay.current,
            fast=overlay.fast,
            local=True,
            display_label=overlay.display_label,
            description=overlay.description,
        )
        for overlay in overlays
    )
    overlay_group_active = bool(overlay_entries)
    return ProviderOption(
        provider=None,
        active=overlay_group_active,
        curated_entries=overlay_entries,
        key="overlays",
        display_name="Overlays",
        overlay_group=True,
    )


def snapshot_with_saved_model(
    snapshot: ModelPickerSnapshot, overlay: LoadedModelOverlay
) -> ModelPickerSnapshot:
    """Publish a newly saved entry without rerunning provider credential checks."""
    added = _overlay_group([overlay])
    others = []
    for option in snapshot.providers:
        if option.overlay_group:
            added = replace(
                added, curated_entries=(*added.curated_entries, *option.curated_entries)
            )
        else:
            others.append(option)
    return replace(
        snapshot,
        providers=(added, *others),
        overlay_access={**snapshot.overlay_access, overlay.name: _overlay_picker_access(overlay)},
    )


def _overlay_picker_access(overlay: LoadedModelOverlay) -> OverlayPickerAccess:
    auth = overlay.manifest.connection.auth_mode()
    if auth is None and overlay.override_api_key is None:
        return OverlayPickerAccess(inherited_provider=overlay.provider)
    try:
        overlay.resolved_api_key()
    except ModelConfigError as exc:
        return OverlayPickerAccess(disabled_reason=str(exc))
    return OverlayPickerAccess(
        session_bearer=overlay.override_api_key is not None,
        credential_label={
            "none": "no auth",
            "env": "env",
            "secret_ref": "secret",
        }.get(auth, "token"),
    )


def sorted_provider_options(options: Sequence[ProviderOption]) -> tuple[ProviderOption, ...]:
    """Keep saved models first and fast-agent last, preserving order within each group."""
    return tuple(
        sorted(
            options,
            key=lambda o: (not o.overlay_group, o.provider == Provider.FAST_AGENT, not o.active),
        )
    )


def resolve_picker_home(
    *, config_path: str | Path | None, start_path: Path | None, home: str | Path | None
) -> Path:
    """Use the same directory for browsing models and saving the first one."""
    from pathlib import Path

    home = home or os.getenv(FAST_AGENT_RUNTIME_HOME) or os.getenv("FAST_AGENT_HOME")
    if config_path is not None:
        start_path = resolve_config_base(
            Path(config_path).expanduser().resolve().parent,
            relative_home=home,
            workspace=start_path,
        )
    if home is None and start_path is not None:
        home = DEFAULT_HOME_DIR
    return resolve_model_overlay_paths(start_path=start_path, home=home).home_root


def find_provider(snapshot: ModelPickerSnapshot, provider_name: str) -> ProviderOption:
    for option in snapshot.providers:
        if option.option_key == provider_name:
            return option
    raise ValueError(f"Unknown provider: {provider_name}")


def has_explicit_provider_prefix(model_spec: str) -> bool:
    provider_names = {provider.config_name for provider in Provider}
    for delimiter in PROVIDER_PREFIX_DELIMITERS:
        prefix, separator, rest = model_spec.partition(delimiter)
        if prefix and separator and rest and prefix in provider_names:
            return True
    return False


def builtin_preset_default_query_pairs(
    model_spec: str,
    explicit_pairs: Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Return built-in alias defaults not already present in the explicit query."""
    from fast_agent.llm.model_factory import ModelFactory

    preset_base = model_spec.rsplit(":", 1)[0]
    defaults = ModelFactory.MODEL_PRESETS.get(preset_base, "").partition("?")[2]
    explicit_keys = {key for key, _ in explicit_pairs}
    return [
        pair for pair in parse_qsl(defaults, keep_blank_values=True) if pair[0] not in explicit_keys
    ]


def infer_initial_picker_provider(model_spec: str | None) -> str | None:
    if model_spec is None:
        return None

    normalized = model_spec.strip()
    if not normalized:
        return None

    from fast_agent.llm.model_factory import ModelFactory

    try:
        parsed = ModelFactory.parse_model_string(
            normalized,
            presets=ModelFactory.MODEL_PRESETS,
        )
    except Exception:
        return None

    config_name = parsed.provider.config_name.strip()
    return config_name or None


def provider_activation_action(
    snapshot: ModelPickerSnapshot,
    provider: Provider,
    model_name: str | None = None,
) -> ProviderActivation | None:
    option = find_provider(snapshot, provider.config_name)
    if provider == Provider.XAI and model_name is not None:
        from fast_agent.llm.provider.openai.xai_oauth import XAI_OAUTH_ONLY_MODELS

        if model_name in XAI_OAUTH_ONLY_MODELS and not option.oauth_ready:
            return ProviderActivation(provider)
    if provider in {Provider.CODEX_RESPONSES, Provider.XAI, Provider.COPILOT} and not option.active:
        return ProviderActivation(provider)
    return None


def model_identity(model_spec: str) -> tuple[Provider, str] | None:
    from fast_agent.llm.model_factory import ModelFactory

    try:
        parsed = ModelFactory.parse_model_string(model_spec)
    except Exception:
        return None
    return parsed.provider, parsed.model_name


def _static_provider_models(provider: Provider) -> list[str]:
    return [
        f"{provider.config_name}.{model}"
        for model in ModelSelectionCatalog.static_model_ids(provider)
        # Keep these IDs directly addressable without reintroducing them in "All".
        if (provider, model)
        not in {
            (Provider.GOOGLE, "gemini-4-hydrogen"),
            (Provider.HUGGINGFACE, "tencent/hy4-flash"),
        }
    ]


def model_options_for_provider(
    snapshot: ModelPickerSnapshot,
    provider: Provider,
    *,
    source: ModelSource,
) -> list[ModelOption]:
    provider_option = find_provider(snapshot, provider.config_name)
    activation_action = provider_activation_action(snapshot, provider)
    options = model_options_for_option(provider_option, source=source)
    if provider == Provider.XAI:
        return [
            replace(
                option,
                activation_action=provider_activation_action(snapshot, *identity)
                if (identity := model_identity(option.spec)) is not None
                else activation_action,
            )
            for option in options
        ]
    return [replace(option, activation_action=activation_action) for option in options]


def model_capabilities(model_spec: str) -> ModelCapabilities:
    from fast_agent.llm.model_factory import ModelFactory
    from fast_agent.llm.provider.copilot.models import get_copilot_model

    resolved = ModelFactory.resolve_model_spec(model_spec)
    parsed = resolved.model_config
    reasoning_spec = resolved.reasoning_effort_spec
    reasoning_values = tuple(available_reasoning_values(reasoning_spec))
    default_reasoning = format_reasoning_setting(
        reasoning_spec.default if reasoning_spec is not None else None
    )
    long_context_window = resolved.long_context_window
    cache_ttl_default = resolved.cache_ttl

    return ModelCapabilities(
        provider=parsed.provider,
        model_name=parsed.model_name,
        reasoning_values=reasoning_values,
        default_reasoning=default_reasoning,
        web_search_supported=(
            parsed.provider in {Provider.RESPONSES, Provider.CODEX_RESPONSES, Provider.XAI}
            or (
                parsed.provider == Provider.COPILOT
                and get_copilot_model(parsed.model_name).supports_web_search
            )
            or (
                parsed.provider == Provider.ANTHROPIC
                and resolved.anthropic_web_search_version is not None
            )
        ),
        context_window=resolved.context_window,
        compact_at=parsed.compact_at,
        supports_long_context=long_context_window is not None and parsed.context_window is None,
        long_context_enabled=parsed.long_context,
        long_context_window=long_context_window,
        cache_ttl_default=cache_ttl_default,
    )
