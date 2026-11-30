"""Declarative provider profiles for OpenAI-compatible and Responses providers."""

import os
from dataclasses import dataclass
from typing import Any, Literal

from fast_agent.llm.provider_types import Provider

ResponsesTransport = Literal["sse", "websocket", "auto"]


@dataclass(frozen=True, slots=True)
class OpenAIProviderProfile:
    """Declarative defaults for OpenAI-compatible Chat Completions providers."""

    provider: Provider
    default_model: str | None = None
    default_base_url: str | None = None
    base_url_env: str | None = None
    base_url_env_ignore_empty: bool = False
    config_section: str | None = None
    parallel_tool_calls: bool = True
    use_model_db_max_tokens: bool = True
    inherit_openai_reasoning_config: bool = True
    extra_body_sampling_keys: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ResponsesProviderProfile:
    """Declarative defaults for OpenAI Responses-compatible providers."""

    provider: Provider
    default_model: str | None = None
    default_base_url: str | None = None
    base_url_env: str | None = None
    config_section: str | None = None
    config_fallback_sections: tuple[str, ...] = ("openai",)
    default_transport: ResponsesTransport | None = None
    web_search_supported: bool = True
    service_tier_supported: bool | None = None


def resolve_profile_base_url(
    provider_config: Any | None,
    *,
    default_base_url: str | None,
    base_url_env: str | None = None,
    base_url_env_ignore_empty: bool = False,
) -> str | None:
    """Resolve provider base URL with precedence: config -> env -> profile default."""
    config_base_url = getattr(provider_config, "base_url", None) if provider_config else None
    if isinstance(config_base_url, str) and config_base_url:
        return config_base_url
    if base_url_env:
        env_base_url = os.getenv(base_url_env)
        if env_base_url is not None and (env_base_url or not base_url_env_ignore_empty):
            return env_base_url
    return default_base_url


def move_sampling_fields_to_extra_body(
    arguments: dict[str, Any],
    keys: tuple[str, ...],
) -> None:
    """Move provider-extended sampling fields into ``arguments['extra_body']``."""
    extra_body_raw = arguments.get("extra_body")
    extra_body = dict(extra_body_raw) if isinstance(extra_body_raw, dict) else {}
    for key in keys:
        value = arguments.pop(key, None)
        if value is not None:
            extra_body[key] = value
    if extra_body:
        arguments["extra_body"] = extra_body
