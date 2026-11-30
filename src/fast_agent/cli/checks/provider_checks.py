"""Provider API key, credential, OAuth, and warning diagnostic collectors."""

import os
from collections.abc import Mapping
from typing import Any

from fast_agent.cli.checks.records import CodexOAuthCheckRecord
from fast_agent.cli.codex_oauth_display import codex_oauth_source_label
from fast_agent.llm.provider.openai.openresponses import DEFAULT_OPENRESPONSES_BASE_URL
from fast_agent.llm.provider_key_manager import API_KEY_HINT_TEXT, ProviderKeyManager
from fast_agent.llm.provider_types import Provider
from fast_agent.utils.huggingface_hub import is_huggingface_hub_logged_in
from fast_agent.utils.text import strip_str_to_none


def _empty_api_key_results() -> dict[str, dict[str, str]]:
    return {
        provider.config_name: {"env": "", "config": ""}
        for provider in Provider
        if provider not in {Provider.FAST_AGENT, Provider.ANTHROPIC_VERTEX}
    }


def _mask_configured_secret(secret_value: str) -> str:
    if len(secret_value) > 5:
        return f"...{secret_value[-5:]}"
    return "...***"


def _parsed_main_config(config_summary: Mapping[str, Any]) -> dict[str, Any]:
    if config_summary.get("status") != "parsed":
        return {}
    config_payload = config_summary.get("config")
    return config_payload if isinstance(config_payload, dict) else {}


def _resolve_azure_key_source(
    *,
    secrets_status: object,
    secrets: Mapping[str, Any],
    config_azure: dict[str, Any],
) -> dict[str, Any]:
    if secrets_status == "parsed" and "azure" in secrets:
        azure_cfg = secrets.get("azure", {})
        return azure_cfg if isinstance(azure_cfg, dict) else {}
    return config_azure


def _resolve_azure_default_credential_label(
    provider_name: str,
    *,
    secrets_status: object,
    secrets: Mapping[str, Any],
    config_azure: dict[str, Any],
) -> str | None:
    if provider_name != "azure":
        return None

    azure_cfg = _resolve_azure_key_source(
        secrets_status=secrets_status,
        secrets=secrets,
        config_azure=config_azure,
    )
    use_default_cred = azure_cfg.get("use_default_azure_credential", False)
    base_url = azure_cfg.get("base_url")
    if use_default_cred and base_url:
        return "DefaultAzureCredential"
    return None


def _resolve_google_vertex_label(
    provider_name: str,
    *,
    main_config: Mapping[str, Any],
) -> str | None:
    if provider_name != Provider.GOOGLE.config_name:
        return None

    google_payload = main_config.get("google", {})
    google_cfg = google_payload if isinstance(google_payload, dict) else {}
    vertex_payload = google_cfg.get("vertex_ai", {})
    vertex_cfg = vertex_payload if isinstance(vertex_payload, dict) else {}
    if vertex_cfg.get("enabled") is True:
        return "Vertex AI ADC"
    return None


def _resolve_provider_config_key(
    provider_name: str,
    *,
    secrets_status: object,
    secrets: dict[str, Any],
    main_config: dict[str, Any],
) -> str | None:
    config_key: str | None = None
    if secrets_status == "parsed":
        config_key = ProviderKeyManager.get_config_file_key(provider_name, secrets)

    if main_config and (not config_key or config_key == API_KEY_HINT_TEXT):
        config_key = ProviderKeyManager.get_config_file_key(provider_name, main_config)

    if not config_key or config_key == API_KEY_HINT_TEXT:
        return None
    return _mask_configured_secret(config_key)


def _resolve_huggingface_login_label(provider_name: str) -> str | None:
    if provider_name not in {Provider.HUGGINGFACE.config_name, "huggingface"}:
        return None

    return "Hub login" if is_huggingface_hub_logged_in() else None


def _resolve_codex_oauth_label(provider_name: str) -> str | None:
    if provider_name != Provider.CODEX_RESPONSES.config_name:
        return None

    codex_check = collect_codex_oauth_check()
    if not codex_check.available or not codex_check.present:
        return None

    source_label = codex_oauth_source_label(codex_check.source)
    if codex_check.expired:
        return f"Expired {source_label}"
    return source_label


def _resolve_anthropic_sdk_credentials_label(provider_name: str) -> str | None:
    if provider_name != Provider.ANTHROPIC.config_name:
        return None

    try:
        from anthropic import AsyncAnthropic
    except Exception:
        return None

    try:
        client = AsyncAnthropic()
    except Exception:
        return None

    if client.auth_token is not None:
        return "ANTHROPIC_AUTH_TOKEN"
    if client.credentials is not None:
        return "Anthropic SDK credentials"
    return None


def check_api_keys(
    secrets_summary: Mapping[str, Any],
    config_summary: Mapping[str, Any],
) -> dict[str, dict[str, str]]:
    """Check if API keys or credentials are configured in secrets, config, or environment."""
    results = _empty_api_key_results()
    secrets_payload = secrets_summary.get("secrets", {})
    secrets = secrets_payload if isinstance(secrets_payload, dict) else {}
    secrets_status = secrets_summary.get("status", "not_found")
    main_config = _parsed_main_config(config_summary)
    config_azure_payload = main_config.get("azure", {})
    config_azure = config_azure_payload if isinstance(config_azure_payload, dict) else {}

    for provider_name, status in results.items():
        env_key_value = ProviderKeyManager.get_env_var(provider_name)
        if env_key_value:
            status["env"] = _mask_configured_secret(env_key_value)

        azure_label = _resolve_azure_default_credential_label(
            provider_name,
            secrets_status=secrets_status,
            secrets=secrets,
            config_azure=config_azure,
        )
        if azure_label is not None:
            status["config"] = azure_label
            continue

        google_vertex_label = _resolve_google_vertex_label(
            provider_name,
            main_config=main_config,
        )
        if google_vertex_label is not None:
            status["config"] = google_vertex_label
            continue

        config_key = _resolve_provider_config_key(
            provider_name,
            secrets_status=secrets_status,
            secrets=secrets,
            main_config=main_config,
        )
        if config_key is not None:
            status["config"] = config_key

        if status["env"] or status["config"]:
            continue

        anthropic_sdk_label = _resolve_anthropic_sdk_credentials_label(provider_name)
        if anthropic_sdk_label is not None:
            status["config"] = anthropic_sdk_label
            continue

        huggingface_label = _resolve_huggingface_login_label(provider_name)
        if huggingface_label is not None:
            status["config"] = huggingface_label
            continue

        codex_label = _resolve_codex_oauth_label(provider_name)
        if codex_label is not None:
            status["config"] = codex_label

    return results


def collect_codex_oauth_check() -> CodexOAuthCheckRecord:
    """Inspect Codex OAuth token status without rendering."""
    try:
        from fast_agent.llm.provider.openai.codex_oauth import get_codex_token_status

        codex_status = get_codex_token_status()
    except Exception:
        return CodexOAuthCheckRecord(available=False)

    if not codex_status.get("present"):
        return CodexOAuthCheckRecord(available=True, present=False)

    raw_source = codex_status.get("source")
    source = raw_source if isinstance(raw_source, str) else None
    raw_expires = codex_status.get("expires_at")
    expires_at = (
        raw_expires
        if isinstance(raw_expires, int | float) and not isinstance(raw_expires, bool)
        else None
    )
    return CodexOAuthCheckRecord(
        available=True,
        present=True,
        source=source,
        expires_at=expires_at,
        expired=bool(codex_status.get("expired")),
    )


def should_warn_for_provider(
    provider: Provider,
    config_summary: Mapping[str, Any],
) -> bool:
    if provider in {Provider.FAST_AGENT, Provider.GENERIC}:
        return False
    if provider == Provider.OPENRESPONSES:
        cfg = config_summary.get("config") if config_summary.get("status") == "parsed" else {}
        openresponses_cfg = cfg.get("openresponses", {}) if isinstance(cfg, dict) else {}
        configured_base_url = None
        if isinstance(openresponses_cfg, dict):
            raw_base_url = openresponses_cfg.get("base_url")
            configured_base_url = strip_str_to_none(raw_base_url)
        if configured_base_url is None:
            env_base_url = os.getenv("OPENRESPONSES_BASE_URL")
            configured_base_url = strip_str_to_none(env_base_url)
        if configured_base_url is None:
            return False
        return configured_base_url.rstrip("/") != DEFAULT_OPENRESPONSES_BASE_URL.rstrip("/")
    if provider == Provider.GOOGLE:
        cfg = config_summary.get("config") if config_summary.get("status") == "parsed" else {}
        google_cfg = cfg.get("google", {}) if isinstance(cfg, dict) else {}
        vertex_cfg = google_cfg.get("vertex_ai", {}) if isinstance(google_cfg, dict) else {}
        if isinstance(vertex_cfg, dict) and vertex_cfg.get("enabled") is True:
            return False
    return provider != Provider.ANTHROPIC_VERTEX


def missing_api_key_env_vars() -> tuple[str, ...]:
    """Return ordered candidate environment variable names for provider API keys."""
    names: list[str] = []
    for provider in Provider:
        if provider == Provider.FAST_AGENT:
            continue
        env_name = ProviderKeyManager.get_env_key_name(provider.config_name)
        if env_name:
            names.append(env_name)
    return tuple(names)
