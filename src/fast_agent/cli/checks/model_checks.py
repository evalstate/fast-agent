"""Model catalog scopes, overview, catalog entries, and secret requirement collectors."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fast_agent.cli.checks.config_checks import (
    find_config_files,
    load_catalog_config,
    resolve_config_and_secrets_diagnostics,
)
from fast_agent.cli.checks.provider_checks import check_api_keys
from fast_agent.cli.checks.records import (
    CheckApiKeysFn,
    CuratedModelRow,
    FindConfigFilesFn,
    GetSummaryFn,
    KnownModelRow,
    ModelSecretRequirementsReport,
    ModelsOverviewReport,
    ProviderCatalogScope,
    ProviderModelCatalogReport,
    ProviderOverviewRow,
)
from fast_agent.cli.checks.text_utils import split_model_specs
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import ModelOverlayRegistry, load_model_overlay_registry
from fast_agent.llm.model_selection import ModelSelectionCatalog
from fast_agent.llm.provider_key_manager import ProviderKeyManager
from fast_agent.llm.provider_types import Provider
from fast_agent.utils.name_normalization import normalize_provider_key

PROVIDER_CATALOG_SCOPES_BY_KEY: dict[str, ProviderCatalogScope] = {
    "openai": ProviderCatalogScope(
        display_name="OpenAI",
        providers=(
            Provider.OPENAI,
            Provider.RESPONSES,
            Provider.CODEX_RESPONSES,
        ),
    ),
    "responses": ProviderCatalogScope(
        display_name="Responses",
        providers=(Provider.RESPONSES,),
    ),
    "codexresponses": ProviderCatalogScope(
        display_name="Codex Responses",
        providers=(Provider.CODEX_RESPONSES,),
    ),
    "anthropic": ProviderCatalogScope(
        display_name="Anthropic",
        providers=(Provider.ANTHROPIC,),
    ),
    "anthropic-vertex": ProviderCatalogScope(
        display_name="Anthropic (Vertex)",
        providers=(Provider.ANTHROPIC_VERTEX,),
    ),
    "google": ProviderCatalogScope(
        display_name="Google",
        providers=(Provider.GOOGLE,),
    ),
    "google-vertex": ProviderCatalogScope(
        display_name="Google (Vertex)",
        providers=(Provider.GOOGLE_VERTEX,),
    ),
    "deepseek": ProviderCatalogScope(
        display_name="DeepSeek",
        providers=(Provider.DEEPSEEK,),
    ),
    "zai": ProviderCatalogScope(
        display_name="Z.ai",
        providers=(Provider.ZAI,),
    ),
    "moonshot": ProviderCatalogScope(
        display_name="Moonshot",
        providers=(Provider.MOONSHOT,),
    ),
    "aliyun": ProviderCatalogScope(
        display_name="Aliyun",
        providers=(Provider.ALIYUN,),
    ),
    "huggingface": ProviderCatalogScope(
        display_name="HuggingFace",
        providers=(Provider.HUGGINGFACE,),
    ),
    "xai": ProviderCatalogScope(
        display_name="xAI",
        providers=(Provider.XAI,),
    ),
    "metaai": ProviderCatalogScope(
        display_name="MetaAI",
        providers=(Provider.META_AI,),
    ),
    "openrouter": ProviderCatalogScope(
        display_name="OpenRouter",
        providers=(Provider.OPENROUTER,),
    ),
}

PROVIDER_CATALOG_SCOPE_ALIASES: dict[str, str] = {
    "hf": "huggingface",
    "codex-responses": "codexresponses",
    "codex_responses": "codexresponses",
    "anthropicvertex": "anthropic-vertex",
    "googlevertex": "google-vertex",
}

PROVIDER_CATALOG_VISIBLE_CHOICES: tuple[str, ...] = (
    "openai",
    "anthropic",
    "anthropic-vertex",
    "google",
    "google-vertex",
    "deepseek",
    "zai",
    "aliyun",
    "huggingface",
    "xai",
    "metaai",
    "openrouter",
    "responses",
    "codexresponses",
)


def _build_provider_catalog_scope_lookup() -> dict[str, ProviderCatalogScope]:
    lookup: dict[str, ProviderCatalogScope] = {}
    for name, scope in PROVIDER_CATALOG_SCOPES_BY_KEY.items():
        lookup[normalize_provider_key(name)] = scope

    for alias, canonical_name in PROVIDER_CATALOG_SCOPE_ALIASES.items():
        normalized_alias = normalize_provider_key(alias)
        canonical_scope = PROVIDER_CATALOG_SCOPES_BY_KEY.get(canonical_name)
        if canonical_scope is None:
            continue
        lookup[normalized_alias] = canonical_scope

    return lookup


PROVIDER_CATALOG_SCOPE_LOOKUP = _build_provider_catalog_scope_lookup()


def resolve_provider_catalog_scope(provider_name: str) -> ProviderCatalogScope:
    normalized_name = normalize_provider_key(provider_name)
    scope = PROVIDER_CATALOG_SCOPE_LOOKUP.get(normalized_name)
    if scope is not None:
        return scope

    choices = ", ".join(PROVIDER_CATALOG_VISIBLE_CHOICES)
    raise ValueError(f"Unknown provider '{provider_name}'. Choose one of: {choices}")


def get_named_alias_rows(config_payload: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    if not isinstance(config_payload, Mapping):
        return []

    references_payload = config_payload.get("model_references")
    if not isinstance(references_payload, dict):
        return []

    rows: list[tuple[str, str]] = []
    for namespace, entries in sorted(references_payload.items(), key=lambda item: str(item[0])):
        if not isinstance(namespace, str) or not isinstance(entries, dict):
            continue
        for alias_name, model in sorted(entries.items(), key=lambda item: str(item[0])):
            if not isinstance(alias_name, str) or not isinstance(model, str):
                continue
            alias_token = f"${namespace}.{alias_name}"
            rows.append((alias_token, model))
    return rows


def resolve_active_model_providers(
    *,
    api_keys: Mapping[str, Mapping[str, str]],
    config_payload: dict[str, Any] | None,
    start_path: Path,
    home: Path | None,
) -> set[Provider]:
    active_providers: set[Provider] = set()

    for provider_name, status in api_keys.items():
        if not status.get("env") and not status.get("config"):
            continue
        try:
            active_providers.add(Provider(provider_name))
        except ValueError:
            continue

    config_mapping: dict[str, Any] = config_payload if isinstance(config_payload, dict) else {}
    active_providers.update(
        ModelSelectionCatalog.configured_providers(
            config_mapping,
            start_path=start_path,
            home=home,
        )
    )
    return active_providers


def collect_models_overview(
    home: Path | None = None,
    *,
    cwd: Path | None = None,
    find_config_files_fn: FindConfigFilesFn = find_config_files,
    get_config_summary_fn: GetSummaryFn | None = None,
    get_secrets_summary_fn: GetSummaryFn | None = None,
    check_api_keys_fn: CheckApiKeysFn = check_api_keys,
) -> ModelsOverviewReport:
    """Collect provider overview and configured alias data for `check models`."""
    start_path = cwd if cwd is not None else Path.cwd()
    config_files = find_config_files_fn(start_path, home=home)
    config_diagnostic, secrets_diagnostic = resolve_config_and_secrets_diagnostics(
        config_files,
        get_config_summary_fn=get_config_summary_fn,
        get_secrets_summary_fn=get_secrets_summary_fn,
    )
    api_keys = check_api_keys_fn(secrets_diagnostic.summary, config_diagnostic.summary)
    config_payload = load_catalog_config(home, cwd=start_path)
    active_providers = resolve_active_model_providers(
        api_keys=api_keys,
        config_payload=config_payload,
        start_path=start_path,
        home=home,
    )

    provider_rows: list[ProviderOverviewRow] = []
    for scope_name in PROVIDER_CATALOG_VISIBLE_CHOICES:
        scope = PROVIDER_CATALOG_SCOPES_BY_KEY.get(scope_name)
        if scope is None:
            continue
        if len(scope.providers) > 1:
            scope_label = ", ".join(provider.display_name for provider in scope.providers)
            scope_text = f"{scope_label} (family)"
        elif scope_name in {"responses", "codexresponses"}:
            scope_text = f"{scope.providers[0].display_name} (direct)"
        else:
            scope_text = scope.providers[0].display_name
        is_active = any(provider in active_providers for provider in scope.providers)
        provider_rows.append(
            ProviderOverviewRow(
                arg_name=scope_name,
                scope_text=scope_text,
                is_active=is_active,
            )
        )

    return ModelsOverviewReport(
        provider_rows=tuple(provider_rows),
        arg_aliases=tuple(sorted(PROVIDER_CATALOG_SCOPE_ALIASES.items())),
        named_aliases=tuple(get_named_alias_rows(config_payload)),
        config_diagnostic=config_diagnostic,
        secrets_diagnostic=secrets_diagnostic,
    )


def _load_all_models_by_provider(
    scope: ProviderCatalogScope,
    *,
    config_payload: dict[str, Any] | None,
    overlay_registry: ModelOverlayRegistry,
) -> dict[Provider, list[str]]:
    return {
        provider: ModelSelectionCatalog.list_all_models(
            provider,
            config=config_payload,
            overlay_registry=overlay_registry,
        )
        for provider in scope.providers
    }


def _collect_curated_model_rows(
    scope: ProviderCatalogScope,
    *,
    overlay_registry: ModelOverlayRegistry,
) -> tuple[tuple[CuratedModelRow, ...], dict[Provider, set[str]]]:
    rows: list[CuratedModelRow] = []
    curated_models_by_provider: dict[Provider, set[str]] = {}
    for provider in scope.providers:
        provider_entries = ModelSelectionCatalog.list_current_entries(
            provider,
            overlay_registry=overlay_registry,
        )
        curated_models_by_provider[provider] = {entry.model for entry in provider_entries}
        for entry in provider_entries:
            rows.append(
                CuratedModelRow(
                    provider_display=provider.display_name,
                    alias=entry.alias or None,
                    fast=bool(entry.fast),
                    model=entry.model,
                )
            )

    return tuple(rows), curated_models_by_provider


def _has_additional_provider_models(
    *,
    all_models_by_provider: Mapping[Provider, Sequence[str]],
    curated_models_by_provider: Mapping[Provider, set[str]],
) -> bool:
    return any(
        any(model not in curated_models_by_provider.get(provider, set()) for model in all_models)
        for provider, all_models in all_models_by_provider.items()
    )


def _collect_all_model_rows(
    scope: ProviderCatalogScope,
    *,
    all_models_by_provider: Mapping[Provider, Sequence[str]],
    curated_models_by_provider: Mapping[Provider, set[str]],
) -> tuple[KnownModelRow, ...]:
    rows: list[KnownModelRow] = []
    for provider in scope.providers:
        models = all_models_by_provider.get(provider, ())
        curated_models = curated_models_by_provider.get(provider, set())
        if not models:
            rows.append(
                KnownModelRow(
                    provider_display=provider.display_name,
                    tags=(),
                    model=None,
                )
            )
            continue

        for model in models:
            labels: list[str] = []
            if ModelSelectionCatalog.is_fast_model(model):
                labels.append("fast")
            if model in curated_models:
                labels.append("catalog")
            rows.append(
                KnownModelRow(
                    provider_display=provider.display_name,
                    tags=tuple(labels),
                    model=model,
                )
            )

    return tuple(rows)


def collect_provider_model_catalog(
    provider_name: str,
    *,
    show_all: bool = False,
    home: Path | None = None,
    cwd: Path | None = None,
) -> ProviderModelCatalogReport:
    """Collect curated and known model catalog entries for a provider scope."""
    start_path = cwd if cwd is not None else Path.cwd()
    scope = resolve_provider_catalog_scope(provider_name)
    config_payload = load_catalog_config(home, cwd=start_path)
    overlay_registry = load_model_overlay_registry(start_path=start_path, home=home)
    all_models_by_provider = _load_all_models_by_provider(
        scope,
        config_payload=config_payload,
        overlay_registry=overlay_registry,
    )
    curated_rows, curated_models_by_provider = _collect_curated_model_rows(
        scope,
        overlay_registry=overlay_registry,
    )
    has_additional_models = _has_additional_provider_models(
        all_models_by_provider=all_models_by_provider,
        curated_models_by_provider=curated_models_by_provider,
    )
    all_model_rows = (
        _collect_all_model_rows(
            scope,
            all_models_by_provider=all_models_by_provider,
            curated_models_by_provider=curated_models_by_provider,
        )
        if show_all
        else ()
    )
    return ProviderModelCatalogReport(
        provider_name=provider_name,
        scope=scope,
        show_all=show_all,
        curated_rows=curated_rows,
        all_model_rows=all_model_rows,
        has_additional_models=has_additional_models,
    )


def build_model_references(config_payload: Mapping[str, Any] | None) -> dict[str, str]:
    aliases = ModelFactory.get_runtime_presets()

    if not isinstance(config_payload, Mapping):
        return aliases

    alias_tree = config_payload.get("model_references")
    if not isinstance(alias_tree, dict):
        return aliases

    for namespace, entries in alias_tree.items():
        if not isinstance(namespace, str) or not isinstance(entries, dict):
            continue
        for alias_name, model_spec in entries.items():
            if not isinstance(alias_name, str) or not isinstance(model_spec, str):
                continue
            token = f"${namespace}.{alias_name}"
            aliases[token] = model_spec
            aliases[f"{namespace}.{alias_name}"] = model_spec

    return aliases


def resolve_model_secret_entry(
    spec: str,
    *,
    aliases: dict[str, str],
    api_keys: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, Any], str | None]:
    parsed = ModelFactory.parse_model_string(spec, presets=aliases)
    provider = parsed.provider
    provider_key = provider.config_name
    env_var_value = ProviderKeyManager.get_env_key_name(provider_key)
    env_var = env_var_value if isinstance(env_var_value, str) else None
    provider_status = api_keys.get(provider_key, {})
    return (
        {
            "input": spec,
            "resolved_model": parsed.model_name,
            "provider": provider_key,
            "provider_display": provider.display_name,
            "required_env": env_var,
            "local_env_present": bool(provider_status.get("env")),
            "local_config_present": bool(provider_status.get("config")),
        },
        env_var,
    )


def resolve_model_secret_entries(
    specs: Sequence[str],
    *,
    aliases: dict[str, str],
    api_keys: Mapping[str, Mapping[str, str]],
) -> tuple[list[dict[str, Any]], list[str]]:
    resolved_entries: list[dict[str, Any]] = []
    unique_secret_envs: list[str] = []

    for spec in specs:
        try:
            entry, env_var = resolve_model_secret_entry(
                spec,
                aliases=aliases,
                api_keys=api_keys,
            )
            resolved_entries.append(entry)
            if env_var is not None and env_var not in unique_secret_envs:
                unique_secret_envs.append(env_var)
        except Exception as exc:
            resolved_entries.append({"input": spec, "error": str(exc)})

    return resolved_entries, unique_secret_envs


def build_model_secret_payload(
    *,
    specs: list[str],
    resolved_entries: list[dict[str, Any]],
    unique_secret_envs: list[str],
) -> dict[str, Any]:
    return {
        "models": specs,
        "resolved": resolved_entries,
        "candidate_secret_env_vars": unique_secret_envs,
        "safety_rule": (
            "Pass secret names only; never pass secret values via CLI arguments. "
            "Use secure job secret references (for example --secrets ENV_VAR_NAME)."
        ),
    }


def collect_model_secret_requirements(
    models: str,
    *,
    home: Path | None = None,
    cwd: Path | None = None,
    find_config_files_fn: FindConfigFilesFn = find_config_files,
    get_config_summary_fn: GetSummaryFn | None = None,
    get_secrets_summary_fn: GetSummaryFn | None = None,
    check_api_keys_fn: CheckApiKeysFn = check_api_keys,
) -> ModelSecretRequirementsReport:
    """Collect provider and secret-env requirements for one or more model specs."""
    specs = split_model_specs(models)
    if not specs:
        raise ValueError("No model values provided. Pass one or more model specs.")

    start_path = cwd if cwd is not None else Path.cwd()
    config_files = find_config_files_fn(start_path, home=home)
    config_diagnostic, secrets_diagnostic = resolve_config_and_secrets_diagnostics(
        config_files,
        get_config_summary_fn=get_config_summary_fn,
        get_secrets_summary_fn=get_secrets_summary_fn,
    )
    api_keys = check_api_keys_fn(secrets_diagnostic.summary, config_diagnostic.summary)
    config_payload = load_catalog_config(home, cwd=start_path)
    aliases = build_model_references(config_payload)
    resolved_entries, unique_secret_envs = resolve_model_secret_entries(
        specs,
        aliases=aliases,
        api_keys=api_keys,
    )
    payload = build_model_secret_payload(
        specs=specs,
        resolved_entries=resolved_entries,
        unique_secret_envs=unique_secret_envs,
    )
    return ModelSecretRequirementsReport(
        specs=specs,
        resolved_entries=resolved_entries,
        unique_secret_envs=unique_secret_envs,
        payload=payload,
        config_diagnostic=config_diagnostic,
        secrets_diagnostic=secrets_diagnostic,
    )
