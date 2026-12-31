"""Declarative provider profiles for OpenAI-compatible and Responses providers."""

import os
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from fast_agent.llm.fastagent_llm import FastAgentLLM
    from fast_agent.llm.provider.prompt_image_limits import PromptImageLimits
    from fast_agent.llm.reasoning_effort import ReasoningEffortSetting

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
    *,
    copy_body: bool = True,
) -> None:
    """Move provider-extended sampling fields into ``arguments['extra_body']``."""
    extra_body_raw = arguments.get("extra_body")
    extra_body = extra_body_raw if isinstance(extra_body_raw, dict) else {}
    if copy_body:
        extra_body = dict(extra_body)
    for key in keys:
        value = arguments.pop(key, None)
        if value is not None:
            extra_body[key] = value
    if extra_body:
        arguments["extra_body"] = extra_body


class ProfiledOpenAIProvider:
    config_section: str | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        profile = cls.__dict__.get("provider_profile")
        if profile is not None and profile.config_section is not None:
            cls.config_section = profile.config_section

    @cached_property
    def _prompt_image_limits(self) -> "PromptImageLimits":
        from fast_agent.llm.provider.prompt_image_limits import PromptImageLimits

        return PromptImageLimits()

    def _default_provider_base_url(self) -> str | None:
        return os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"


def resolve_openai_reasoning_effort(
    llm: "FastAgentLLM", setting: "ReasoningEffortSetting | None", default: str, family: str
) -> str | None:
    if setting is not None:
        if setting.kind == "effort":
            return str(setting.value)
        if setting.kind == "toggle" and setting.value is False:
            return None
        if setting.kind == "budget":
            llm.logger.warning(f"Ignoring budget reasoning setting for {family} models.")
    return default


def apply_endpoint_effort(llm: "FastAgentLLM", arguments: dict[str, Any]) -> bool:
    """Apply an endpoint's explicit effort contract ahead of profile-based shaping.

    The response format (e.g. reasoning_content) does not determine whether
    the template accepts effort. Leave an unset selection to the server.
    """
    overlay = llm.resolved_model.overlay
    if overlay is None or arguments.get("model") != overlay.model_name:
        return False
    contract = overlay.manifest.metadata.reasoning_effort_spec
    if contract is None or (contract is not False and contract.kind != "effort"):
        return False

    arguments.pop("reasoning_effort", None)
    setting = llm.reasoning_effort
    if contract is False or setting is None:
        return True
    # The shared controls also accept "off" for a contract with a "none" level.
    effort = "none" if setting.kind == "toggle" and setting.value is False else setting.value
    if llm.provider == Provider.OPENRESPONSES:
        arguments["reasoning"] = {"effort": effort}
    else:
        arguments["reasoning_effort"] = effort
    return True
