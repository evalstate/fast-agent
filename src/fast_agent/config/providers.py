"""LLM provider and remote server-tool configuration models."""

import os
import re
import warnings
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fast_agent.llm.reasoning_effort import ReasoningEffortSetting
from fast_agent.llm.structured_output_mode import StructuredOutputMode
from fast_agent.llm.task_budget import parse_task_budget_tokens, validate_task_budget_tokens
from fast_agent.llm.text_verbosity import TextVerbosityLevel
from fast_agent.utils.collections import unique_preserve_order
from fast_agent.utils.text import strip_casefold, strip_str_to_none

from ._validation import _reject_bool_integer_field

MOONSHOT_DEFAULT_MODEL = "kimi-k3.1-pro"
TENCENT_EVAL_DEFAULT_MODEL = "hy4-flash-dev"
HUGGINGFACE_DEFAULT_MODEL = "moonshotai/Kimi-K3.1-Pro:together"
DEFAULT_HUGGINGFACE_MAX_REQUEST_BYTES: Final = 10_485_760


def _default_hf_max_request_bytes() -> int | None:
    raw = os.getenv("HF_MAX_REQUEST_BYTES")
    if raw is None or not raw.strip():
        return DEFAULT_HUGGINGFACE_MAX_REQUEST_BYTES
    normalized = raw.strip().casefold()
    if normalized in {"none", "null", "off", "0"}:
        return None
    try:
        parsed = int(normalized)
    except ValueError:
        warnings.warn(
            f"Ignoring invalid HF_MAX_REQUEST_BYTES={raw!r}; "
            f"using default {DEFAULT_HUGGINGFACE_MAX_REQUEST_BYTES}",
            stacklevel=2,
        )
        return DEFAULT_HUGGINGFACE_MAX_REQUEST_BYTES
    if parsed < 1:
        warnings.warn(
            f"Ignoring non-positive HF_MAX_REQUEST_BYTES={raw!r}; "
            f"using default {DEFAULT_HUGGINGFACE_MAX_REQUEST_BYTES}",
            stacklevel=2,
        )
        return DEFAULT_HUGGINGFACE_MAX_REQUEST_BYTES
    return parsed


# OpenAI provider-native compaction (``native_compaction``) on supported routes. Also
# applies when a route has no config section.
NATIVE_COMPACTION_DEFAULT = True

_DOMAIN_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _validate_domain_list(domains: list[str] | None) -> list[str] | None:
    if domains is None:
        return None

    normalized: list[str] = []
    for raw_domain in domains:
        domain_value = strip_str_to_none(raw_domain)
        if domain_value is None:
            raise ValueError("Domain entries must be non-empty strings.")
        domain = strip_casefold(domain_value)
        if "://" in domain:
            raise ValueError("Domain entries must not include URL schemes.")
        if any(char in domain for char in ("/", "?", "#", "@", " ")):
            raise ValueError("Domain entries must be hostnames without paths or credentials.")

        wildcard = False
        if domain.startswith("*."):
            wildcard = True
            domain = domain[2:]

        labels = [label for label in domain.split(".") if label]
        if len(labels) < 2:
            raise ValueError("Domain entries must include a TLD (e.g., example.com).")
        if not all(_DOMAIN_LABEL_RE.match(label) for label in labels):
            raise ValueError(f"Invalid domain entry: '{raw_domain}'.")

        normalized_domain = f"*.{domain}" if wildcard else domain
        normalized.append(normalized_domain)

    return unique_preserve_order(normalized)


def _validate_domain_list_limit(
    domains: list[str] | None,
    *,
    max_count: int,
    error_message: str,
) -> list[str] | None:
    normalized = _validate_domain_list(domains)
    if normalized is not None and len(normalized) > max_count:
        raise ValueError(error_message)
    return normalized


def _validate_mutually_exclusive_domain_filters(
    first: list[str] | None,
    second: list[str] | None,
    *,
    error_message: str,
) -> None:
    if first and second:
        raise ValueError(error_message)


class AnthropicUserLocationSettings(BaseModel):
    """Approximate user location for Anthropic web search tool requests."""

    type: Literal["approximate"] = "approximate"
    city: str | None = None
    country: str | None = None
    region: str | None = None
    timezone: str | None = None


class AnthropicWebSearchSettings(BaseModel):
    """Anthropic built-in web_search server tool settings."""

    enabled: bool = False
    max_uses: int | None = None
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None
    user_location: AnthropicUserLocationSettings | None = None

    @field_validator("max_uses", mode="before")
    @classmethod
    def _reject_bool_max_uses(cls, value: Any) -> Any:
        return _reject_bool_integer_field(value, field_name="max_uses")

    @field_validator("max_uses")
    @classmethod
    def _validate_max_uses(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("max_uses must be greater than zero when provided.")
        return value

    @field_validator("allowed_domains", "blocked_domains")
    @classmethod
    def _validate_domains(cls, value: list[str] | None) -> list[str] | None:
        return _validate_domain_list(value)

    @model_validator(mode="after")
    def _validate_domain_xor(self) -> "AnthropicWebSearchSettings":
        _validate_mutually_exclusive_domain_filters(
            self.allowed_domains,
            self.blocked_domains,
            error_message="allowed_domains and blocked_domains are mutually exclusive.",
        )
        return self


class AnthropicWebFetchSettings(BaseModel):
    """Anthropic built-in web_fetch server tool settings."""

    enabled: bool = False
    max_uses: int | None = None
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None
    citations_enabled: bool = False
    max_content_tokens: int | None = None

    @field_validator("max_uses", mode="before")
    @classmethod
    def _reject_bool_max_uses(cls, value: Any) -> Any:
        return _reject_bool_integer_field(value, field_name="max_uses")

    @field_validator("max_content_tokens", mode="before")
    @classmethod
    def _reject_bool_max_content_tokens(cls, value: Any) -> Any:
        return _reject_bool_integer_field(value, field_name="max_content_tokens")

    @field_validator("max_uses", "max_content_tokens")
    @classmethod
    def _validate_positive_limits(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("Tool limits must be greater than zero when provided.")
        return value

    @field_validator("allowed_domains", "blocked_domains")
    @classmethod
    def _validate_domains(cls, value: list[str] | None) -> list[str] | None:
        return _validate_domain_list(value)

    @model_validator(mode="after")
    def _validate_domain_xor(self) -> "AnthropicWebFetchSettings":
        _validate_mutually_exclusive_domain_filters(
            self.allowed_domains,
            self.blocked_domains,
            error_message="allowed_domains and blocked_domains are mutually exclusive.",
        )
        return self


class AnthropicVertexSettings(BaseModel):
    """Anthropic-on-Vertex configuration."""

    enabled: bool = False
    project_id: str | None = None
    location: str | None = None
    base_url: str | None = None


class CopilotSettings(BaseModel):
    """Native Copilot gateway and request settings."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://api.githubcopilot.com"
    integration_id: str = Field(
        default="copilot-sdk",
        min_length=1,
        pattern=r"^[!-~]+$",
        description="Copilot integration routing identity sent on every inference request",
    )

    runtime_timeout_seconds: float = Field(default=30.0, gt=0)
    native_compaction: bool = Field(
        default=NATIVE_COMPACTION_DEFAULT,
        description=(
            "Compact GPT (Responses) model history into OpenAI's provider-native "
            "checkpoint instead of fast-agent's summary. Override per model with "
            "?compaction=native|client. Claude models use server-side threshold "
            "compaction unless the model string sets compaction=client"
        ),
    )
    cache_mode: Literal["off", "prompt", "auto"] = Field(
        default="auto",
        description=(
            "Messages caching: off (disabled), prompt (cache tools+system and prompt templates), "
            "auto (also advance through recent conversation turns)"
        ),
    )
    cache_ttl: Literal["5m", "1h"] | None = Field(
        default=None,
        description="Messages cache TTL override; null uses the model default",
    )

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        from urllib.parse import urlsplit

        message = (
            "Copilot base_url must be an HTTPS origin without credentials, path, query or fragment."
        )
        try:
            url = urlsplit(value)
            port = url.port
        except ValueError:
            raise ValueError(message) from None
        if (
            any(character.isspace() or ord(character) < 32 for character in value)
            or url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.path not in ("", "/")
            or "?" in value
            or "#" in value
            or "\\" in value
            or (port is None and url.netloc.endswith(":"))
        ):
            raise ValueError(message)
        return value.rstrip("/")


class AnthropicSettings(BaseModel):
    """Settings for using Anthropic models in the fast-agent application."""

    api_key: str | None = Field(default=None, description="Anthropic API key")
    base_url: str | None = Field(default=None, description="Override API endpoint")
    default_model: str | None = Field(
        default=None,
        description="Default model when Anthropic provider is selected without an explicit model",
    )
    default_headers: dict[str, str] | None = Field(
        default=None, description="Custom headers to pass with every request"
    )
    cache_mode: Literal["off", "prompt", "auto"] = Field(
        default="auto",
        description=(
            "Caching mode: off (disabled), prompt (cache tools+system), "
            "auto (also advance through recent conversation turns)"
        ),
    )
    cache_ttl: Literal["5m", "1h"] = Field(
        default="5m",
        description="Cache TTL: 5m (standard) or 1h (extended, additional cost)",
    )
    cache_diagnostics: bool = Field(
        default=False,
        description=(
            "Enable first-party Anthropic cache-miss diagnosis for debugging. "
            "Adds a beta request field and provider diagnostics to responses."
        ),
    )
    reasoning: ReasoningEffortSetting | str | int | bool | None = Field(
        default=None,
        description=(
            "Reasoning setting. Supports effort strings (for adaptive models), budget tokens "
            "(int), or toggle (bool). Use 0 or false to disable."
        ),
    )
    task_budget: int | str | None = Field(
        default=None,
        description=(
            "Anthropic task budget for agentic loops. Supports raw token counts or shorthand "
            "like 20k/128k. Use off/default to disable."
        ),
    )
    structured_output_mode: StructuredOutputMode | Literal["auto"] = Field(
        default="auto",
        description="Structured output mode: auto, json, or tool_use",
    )
    vertex_ai: AnthropicVertexSettings = Field(default_factory=AnthropicVertexSettings)
    web_search: AnthropicWebSearchSettings = Field(default_factory=AnthropicWebSearchSettings)
    web_fetch: AnthropicWebFetchSettings = Field(default_factory=AnthropicWebFetchSettings)

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    @field_validator("task_budget", mode="before")
    @classmethod
    def _coerce_task_budget(cls, value: Any) -> int | None | Any:
        if value is None:
            return None
        if isinstance(value, int):
            return validate_task_budget_tokens(value)
        if isinstance(value, str):
            parsed = parse_task_budget_tokens(value)
            return validate_task_budget_tokens(parsed)
        return value


class OpenAIUserLocationSettings(BaseModel):
    """Approximate user location for OpenAI web search tool requests."""

    type: Literal["approximate"] = "approximate"
    city: str | None = None
    country: str | None = None
    region: str | None = None
    timezone: str | None = None


class OpenAIWebSearchSettings(BaseModel):
    """OpenAI Responses web_search tool settings."""

    enabled: bool = False
    tool_type: Literal["web_search", "web_search_preview"] = "web_search"
    search_context_size: Literal["low", "medium", "high"] | None = None
    allowed_domains: list[str] | None = None
    user_location: OpenAIUserLocationSettings | None = None
    external_web_access: bool | None = None

    @field_validator("allowed_domains")
    @classmethod
    def _validate_allowed_domains(cls, value: list[str] | None) -> list[str] | None:
        return _validate_domain_list_limit(
            value,
            max_count=100,
            error_message="allowed_domains supports at most 100 domains.",
        )


class XAIWebSearchSettings(OpenAIWebSearchSettings):
    """xAI Responses web_search tool settings."""

    tool_type: Literal["web_search"] = "web_search"  # ty: ignore[incompatible-mutable-override] -- provider restricts accepted config values; settings are not mutated after validation
    excluded_domains: list[str] | None = Field(
        default=None,
        description="Domains to exclude from xAI web search results (maximum 5).",
    )
    enable_image_understanding: bool | None = Field(
        default=None,
        description="Enable xAI image understanding for images encountered during web search.",
    )

    @field_validator("allowed_domains")
    @classmethod
    def _validate_xai_allowed_domains(cls, value: list[str] | None) -> list[str] | None:
        return _validate_domain_list_limit(
            value,
            max_count=5,
            error_message="xAI allowed_domains supports at most 5 domains.",
        )

    @field_validator("excluded_domains")
    @classmethod
    def _validate_excluded_domains(cls, value: list[str] | None) -> list[str] | None:
        return _validate_domain_list_limit(
            value,
            max_count=5,
            error_message="xAI excluded_domains supports at most 5 domains.",
        )

    @model_validator(mode="after")
    def _validate_domain_filters(self) -> "XAIWebSearchSettings":
        _validate_mutually_exclusive_domain_filters(
            self.allowed_domains,
            self.excluded_domains,
            error_message="xAI web_search cannot set both allowed_domains and excluded_domains.",
        )
        return self


class ResponsesProviderSettingsBase(BaseModel):
    """Shared settings for Responses-family providers."""

    default_model: str | None = Field(
        default=None,
        description="Default model when the provider is selected without an explicit model",
    )
    text_verbosity: TextVerbosityLevel = Field(
        default="medium",
        description="Text verbosity level: low, medium, high",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )
    transport: Literal["sse", "websocket", "auto"] | None = Field(
        default=None,
        description=(
            "Responses transport mode override: sse, websocket, or auto. "
            "When unset, OpenAI Responses and Codex Responses prefer websocket "
            "with automatic SSE fallback."
        ),
    )
    web_search: OpenAIWebSearchSettings = Field(default_factory=OpenAIWebSearchSettings)
    native_compaction: bool = Field(
        default=NATIVE_COMPACTION_DEFAULT,
        description=(
            "Compact history into OpenAI's provider-native checkpoint (compaction_trigger) "
            "instead of fast-agent's summary, under compaction.strategy 'auto'. Override "
            "per model with ?compaction=native|client. Responses and Codex Responses only"
        ),
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class OpenAISettings(ResponsesProviderSettingsBase):
    """Settings for using OpenAI models in the fast-agent application."""

    api_key: str | None = Field(default=None, description="OpenAI API key")
    base_url: str | None = Field(default=None, description="Override API endpoint")
    service_tier: Literal["fast", "flex", "ultrafast"] | None = Field(
        default=None,
        description="Responses service tier: fast (priority), ultrafast, or flex.",
    )
    reasoning: ReasoningEffortSetting | str | int | bool | None = Field(
        default=None,
        description="Unified reasoning setting (effort level or budget)",
    )
    reasoning_effort: Literal["minimal", "low", "medium", "high"] = Field(
        default="medium",
        description="Default reasoning effort: minimal, low, medium, high",
    )


class OpenResponsesSettings(BaseModel):
    """Settings for using Open Responses models in the fast-agent application."""

    api_key: str | None = Field(default=None, description="Open Responses API key")
    base_url: str | None = Field(default=None, description="Open Responses endpoint URL")
    default_model: str | None = Field(
        default=None,
        description=(
            "Default model when Open Responses provider is selected without an explicit model"
        ),
    )
    reasoning: ReasoningEffortSetting | str | int | bool | None = Field(
        default=None,
        description="Unified reasoning setting (effort level or budget)",
    )
    reasoning_effort: Literal["minimal", "low", "medium", "high"] = Field(
        default="medium",
        description="Default reasoning effort: minimal, low, medium, high",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )
    transport: Literal["sse", "websocket", "auto"] = Field(
        default="sse",
        description="Responses transport mode: sse (default), websocket, or auto fallback.",
    )
    service_tier: Literal["fast", "flex", "ultrafast"] | None = Field(
        default=None,
        description="Responses service tier: fast (priority), ultrafast, or flex.",
    )
    web_search: OpenAIWebSearchSettings = Field(default_factory=OpenAIWebSearchSettings)

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class CodexResponsesSettings(ResponsesProviderSettingsBase):
    """Settings for using Codex Responses via ChatGPT OAuth tokens."""

    api_key: str | None = Field(default=None, description="Codex Responses API key")
    base_url: str | None = Field(default=None, description="Override API endpoint")
    service_tier: Literal["fast", "ultrafast"] | None = Field(
        default=None,
        description="Codex Responses service tier: fast (priority), ultrafast, or unset (standard).",
    )


class DeepSeekSettings(BaseModel):
    """Settings for using DeepSeek's Responses API."""

    api_key: str | None = Field(default=None, description="DeepSeek API key")
    base_url: str | None = Field(default=None, description="Override API endpoint")
    default_model: str | None = Field(
        default=None,
        description="Default model when DeepSeek provider is selected without an explicit model",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )
    reasoning: ReasoningEffortSetting | str | int | bool | None = Field(
        default=None,
        description="DeepSeek reasoning effort: none, low, high, or max",
    )
    web_search: OpenAIWebSearchSettings = Field(default_factory=OpenAIWebSearchSettings)

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class ZaiSettings(BaseModel):
    """Settings for using Z.ai models in the fast-agent application."""

    api_key: str | None = Field(default=None, description="Z.ai API key")
    base_url: str | None = Field(default=None, description="Override API endpoint")
    default_model: str | None = Field(
        default=None,
        description="Default model when Z.ai provider is selected without an explicit model",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class MoonshotSettings(BaseModel):
    """Settings for using Moonshot models in the fast-agent application."""

    api_key: str | None = Field(default=None, description="Moonshot API key")
    base_url: str | None = Field(default=None, description="Override API endpoint")
    default_model: str | None = Field(
        default=MOONSHOT_DEFAULT_MODEL,
        description="Default model when Moonshot provider is selected without an explicit model",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class TencentEvalSettings(BaseModel):
    """Settings for using Tencent Eval models in the fast-agent application."""

    api_key: str | None = Field(default=None, description="Tencent Eval API key")
    base_url: str | None = Field(default=None, description="Override API endpoint")
    default_model: str | None = Field(
        default=TENCENT_EVAL_DEFAULT_MODEL,
        description="Default model when Tencent Eval provider is selected without an explicit model",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class GoogleSettings(BaseModel):
    """Settings for using Google models in the fast-agent application."""

    api_key: str | None = Field(default=None, description="Google API key")
    base_url: str | None = Field(default=None, description="Override API endpoint")
    default_model: str | None = Field(
        default=None,
        description="Default model when Google provider is selected without an explicit model",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )
    service_tier: Literal["flex"] | None = Field(
        default=None,
        description="Gemini service tier: flex or unset for standard.",
    )
    transport: Literal["sse", "websocket", "auto"] | None = Field(
        default=None,
        description="Responses transport mode override: sse, websocket, or auto fallback.",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class XAISettings(BaseModel):
    """Settings for using xAI Grok models via the Responses API."""

    api_key: str | None = Field(default=None, description="xAI API key")
    base_url: str | None = Field(
        default="https://api.x.ai/v1",
        description="xAI API endpoint (default: https://api.x.ai/v1)",
    )
    default_model: str | None = Field(
        default=None,
        description="Default model when xAI provider is selected without an explicit model",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )
    web_search: XAIWebSearchSettings = Field(default_factory=XAIWebSearchSettings)
    x_search: bool = Field(default=False, description="Enable xAI X Search remote tool.")
    reasoning_summary: Literal["concise"] | None = Field(
        default=None,
        description="Request experimental concise reasoning summaries from Grok 4.5/4.6.",
    )
    stream_tool_calls: bool = Field(
        default=False,
        description="Stream experimental function-call argument deltas from Grok 4.5/4.6.",
    )
    native_compaction: bool = Field(
        default=NATIVE_COMPACTION_DEFAULT,
        description=(
            "Compact history into xAI's provider-native checkpoint (/responses/compact) "
            "instead of fast-agent's summary, under compaction.strategy 'auto'. Override "
            "per model with ?compaction=native|client"
        ),
    )
    image_upload_mode: Literal["inline", "public_url"] = Field(
        default="public_url",
        description=(
            "Image transport (default: public_url): inline base64, or temporary xAI Files URLs. "
            "Public URLs are accessible without authentication until they expire."
        ),
    )
    image_upload_ttl_seconds: int = Field(
        default=86_400,
        ge=3_600,
        le=2_592_000,
        description="Lifetime for xAI image files and public URLs (1 hour to 30 days).",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class MetaAIWebSearchSettings(OpenAIWebSearchSettings):
    """MetaAI Responses web_search (search grounding) settings."""

    tool_type: Literal["web_search"] = "web_search"  # ty: ignore[incompatible-mutable-override] -- provider restricts accepted config values; settings are not mutated after validation


class MetaAISettings(BaseModel):
    """Settings for using MetaAI Muse models via the Responses API."""

    api_key: str | None = Field(default=None, description="MetaAI API key")
    base_url: str | None = Field(
        default="https://api.meta.ai/v1",
        description="MetaAI API endpoint (default: https://api.meta.ai/v1)",
    )
    default_model: str | None = Field(
        default=None,
        description="Default model when MetaAI provider is selected without an explicit model",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )
    web_search: MetaAIWebSearchSettings = Field(default_factory=MetaAIWebSearchSettings)

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class GenericSettings(BaseModel):
    """Settings for using generic OpenAI-compatible models (e.g., Ollama)."""

    api_key: str | None = Field(default=None, description="API key (default: 'ollama' for Ollama)")
    base_url: str | None = Field(
        default=None,
        description="API endpoint (default: http://localhost:11434/v1 for Ollama)",
    )
    default_model: str | None = Field(
        default=None,
        description="Default model when generic provider is selected without an explicit model",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class OpenRouterSettings(BaseModel):
    """Settings for using OpenRouter models via its OpenAI-compatible API."""

    api_key: str | None = Field(default=None, description="OpenRouter API key")
    base_url: str | None = Field(
        default=None,
        description="Override API endpoint (default: https://openrouter.ai/api/v1)",
    )
    default_model: str | None = Field(
        default=None,
        description=(
            "Default model when OpenRouter provider is selected without an explicit model"
        ),
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class AzureSettings(BaseModel):
    """Settings for using Azure OpenAI Service in the fast-agent application."""

    api_key: str | None = Field(default=None, description="Azure OpenAI API key")
    resource_name: str | None = Field(
        default=None,
        description="Azure resource name (do not use with base_url)",
    )
    azure_deployment: str | None = Field(
        default=None,
        description="Azure deployment name (required)",
    )
    api_version: str | None = Field(default=None, description="API version (e.g., 2023-05-15)")
    base_url: str | None = Field(
        default=None,
        description="Full endpoint URL (do not use with resource_name)",
    )
    default_model: str | None = Field(
        default=None,
        description=(
            "Default deployment/model when Azure provider is selected without an explicit model"
        ),
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class GroqSettings(BaseModel):
    """Settings for using Groq models in the fast-agent application."""

    api_key: str | None = Field(default=None, description="Groq API key")
    base_url: str | None = Field(
        default="https://api.groq.com/openai/v1",
        description="Groq API endpoint",
    )
    default_model: str | None = Field(
        default=None,
        description="Default model when Groq provider is selected without an explicit model",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class TensorZeroSettings(BaseModel):
    """Settings for using TensorZero LLM gateway."""

    base_url: str | None = Field(
        default=None,
        description="TensorZero endpoint (default: http://localhost:3000)",
    )
    default_model: str | None = Field(
        default=None,
        description=(
            "Default function name when TensorZero provider is selected without an explicit model"
        ),
    )
    api_key: str | None = Field(default=None, description="TensorZero API key (if required)")
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class BedrockSettings(BaseModel):
    """Settings for using AWS Bedrock models in the fast-agent application."""

    region: str | None = Field(default=None, description="AWS region for Bedrock (e.g., us-east-1)")
    profile: str | None = Field(
        default=None,
        description="AWS profile for authentication (default: 'default')",
    )
    default_model: str | None = Field(
        default=None,
        description="Default model when Bedrock provider is selected without an explicit model",
    )
    reasoning: ReasoningEffortSetting | str | int | bool | None = Field(
        default=None,
        description="Unified reasoning setting (effort level or legacy mapped budget)",
    )
    reasoning_effort: Literal["minimal", "low", "medium", "high", "xhigh", "max"] = Field(
        default="minimal",
        description="Default reasoning effort: minimal, low, medium, high, xhigh, max",
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class HuggingFaceSettings(BaseModel):
    """Settings for HuggingFace Inference Providers."""

    api_key: str | None = Field(default=None, description="HuggingFace token (HF_TOKEN)")
    base_url: str | None = Field(
        default=None,
        description="Override router endpoint (default: https://router.huggingface.co/v1)",
    )
    default_model: str | None = Field(
        default=HUGGINGFACE_DEFAULT_MODEL,
        description=(
            "Default model when HuggingFace provider is selected without an explicit model"
        ),
    )
    default_provider: str | None = Field(
        default=None,
        description="Default inference provider (e.g., groq, fireworks-ai, cerebras)",
    )
    default_headers: dict[str, str] | None = Field(
        default=None,
        description="Custom headers for all API requests",
    )
    max_request_bytes: int | None = Field(
        default_factory=_default_hf_max_request_bytes,
        ge=1,
        description=(
            "Request body budget (bytes, default 10 MiB; also configurable via "
            "HF_MAX_REQUEST_BYTES). If inline images exceed this budget, the oldest are "
            "replaced with a placeholder. Null disables the budget."
        ),
    )
    image_max_dimension: int | None = Field(
        default=2048,
        ge=1,
        description="Downscale inline images to this longest side (pixels). Null disables.",
    )
    image_reencode_min_bytes: int | None = Field(
        default=300_000,
        ge=1,
        description=(
            "Re-encode inline images larger than this (bytes) when JPEG or their own format "
            "is smaller. Null disables."
        ),
    )

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)
