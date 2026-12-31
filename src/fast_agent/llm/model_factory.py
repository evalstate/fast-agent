import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from importlib import import_module
from typing import Any, ClassVar, Literal, Protocol, Self
from urllib.parse import parse_qsl

from pydantic import BaseModel

from fast_agent.constants import (
    MAX_PROCESS_POLL_WAIT_SECONDS,
    MIN_PROCESS_POLL_WAIT_SECONDS,
)
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.interfaces import AgentProtocol, FastAgentLLMProtocol, LLMFactoryProtocol
from fast_agent.llm.compaction_support import CompactAt, CompactionMode
from fast_agent.llm.model_aliases import BUILTIN_MODEL_ALIASES, RETIRED_HF_PICKER_NAMES
from fast_agent.llm.model_database import GPT_63_ASTRA_MODEL, ModelDatabase
from fast_agent.llm.model_overlays import (
    LoadedModelOverlay,
    load_model_overlay_registry,
    resolve_profile_model_params,
)
from fast_agent.llm.provider.copilot.models import get_copilot_model
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import (
    PERSISTENT_REQUIREMENT,
    ReasoningEffortSetting,
    parse_reasoning_setting,
    validate_reasoning_setting,
)
from fast_agent.llm.request_params import is_structured_tool_policy
from fast_agent.llm.resolved_model import ResolvedModelSpec, resolve_base_model_params
from fast_agent.llm.structured_output_mode import (
    StructuredOutputMode,
    parse_structured_output_mode,
)
from fast_agent.llm.task_budget import parse_task_budget_tokens, validate_task_budget_tokens
from fast_agent.llm.text_verbosity import TextVerbosityLevel, parse_text_verbosity
from fast_agent.ptc.vocabulary import PtcFunctionNames
from fast_agent.types import RequestParams, StructuredToolPolicy
from fast_agent.utils.action_normalization import parse_boolean_alias
from fast_agent.utils.count_display import plural_label
from fast_agent.utils.text import strip_casefold


class LLMClass(Protocol):
    """Constructor for an LLM implementation."""

    @property
    def __name__(self) -> str: ...

    def __call__(self, **kwargs: Any) -> FastAgentLLMProtocol: ...


@dataclass(frozen=True, slots=True)
class RunModelEndpointLLMFactory:
    llm_factory: LLMFactoryProtocol
    agent_name: str
    base_url: str

    def __call__(self, agent: AgentProtocol, **kwargs: Any) -> FastAgentLLMProtocol:
        if agent.name == self.agent_name:
            kwargs["base_url"] = self.base_url
            kwargs["run_model_base_url"] = self.base_url
        return self.llm_factory(agent, **kwargs)


def with_run_model_endpoint(
    llm_factory: LLMFactoryProtocol,
    *,
    agent_name: str,
    base_url: str,
) -> LLMFactoryProtocol:
    return RunModelEndpointLLMFactory(
        llm_factory=llm_factory,
        agent_name=agent_name,
        base_url=base_url,
    )


TransportSetting = Literal["sse", "websocket", "auto"]
ServiceTierSetting = Literal["fast", "flex", "ultrafast"]
ModelQueryPairs = Sequence[tuple[str, str]]
_TRANSPORT_QUERY_VALUES: dict[str, TransportSetting] = {
    "ws": "websocket",
    "websocket": "websocket",
    "sse": "sse",
    "auto": "auto",
}
_SERVICE_TIER_QUERY_VALUES: dict[str, ServiceTierSetting] = {
    "fast": "fast",
    "flex": "flex",
    "ultrafast": "ultrafast",
}
_WEBSOCKET_TRANSPORT_PROVIDERS = (
    Provider.CODEX_RESPONSES,
    Provider.RESPONSES,
    Provider.XAI,
)
_RESPONSES_SERVICE_TIER_MODEL_CHECK_PROVIDERS = (
    Provider.RESPONSES,
    Provider.OPENRESPONSES,
)
_SINGLE_VALUE_MODEL_QUERY_KEYS = (
    "profile",
    "reasoning",
    "replay_reasoning",
    "verbosity",
    "structured",
    "instant",
    "context",
    "long_context",
    "transport",
    "service_tier",
    "streaming_timeout",
    "lite",
    "ptc",
    "ptc_names",
    "compaction",
    "compact_at",
    "context_window",
)
_STRUCTURED_TOOL_QUERY_KEYS = (
    "structured_tools",
    "structuredToolPolicy",
    "structured_tool_policy",
)
_WEB_TOOL_QUERY_KEYS = ("web_search", "x_search", "web_fetch")
_TASK_BUDGET_QUERY_KEYS = ("task_budget", "taskBudget")
_MAX_TOKENS_QUERY_KEYS = ("max_tokens", "maxTokens")
_POLL_PERIOD_QUERY_KEYS = ("poll_period",)
_SAMPLING_QUERY_KEYS = {
    "temperature": ("temperature", "temp"),
    "top_p": ("top_p", "topP"),
    "top_k": ("top_k", "topK"),
    "min_p": ("min_p", "minP"),
    "presence_penalty": ("presence_penalty", "presencePenalty"),
    "repetition_penalty": ("repetition_penalty", "repetitionPenalty"),
}
SUPPORTED_MODEL_QUERY_KEYS = frozenset(
    (
        *_SINGLE_VALUE_MODEL_QUERY_KEYS,
        *_STRUCTURED_TOOL_QUERY_KEYS,
        *_WEB_TOOL_QUERY_KEYS,
        *_TASK_BUDGET_QUERY_KEYS,
        *_MAX_TOKENS_QUERY_KEYS,
        *_POLL_PERIOD_QUERY_KEYS,
        *(key for key_group in _SAMPLING_QUERY_KEYS.values() for key in key_group),
    )
)
_PROVIDER_CLASS_PATHS: dict[Provider, tuple[str, str]] = {
    Provider.FAST_AGENT: ("fast_agent.llm.internal.passthrough", "PassthroughLLM"),
    Provider.ANTHROPIC: ("fast_agent.llm.provider.anthropic.llm_anthropic", "AnthropicLLM"),
    Provider.ANTHROPIC_VERTEX: (
        "fast_agent.llm.provider.anthropic.llm_anthropic_vertex",
        "AnthropicVertexLLM",
    ),
    Provider.OPENAI: ("fast_agent.llm.provider.openai.llm_openai", "OpenAILLM"),
    Provider.DEEPSEEK: (
        "fast_agent.llm.provider.openai.llm_deepseek",
        "DeepSeekResponsesLLM",
    ),
    Provider.ZAI: ("fast_agent.llm.provider.openai.llm_zai", "ZaiLLM"),
    Provider.MOONSHOT: ("fast_agent.llm.provider.openai.llm_moonshot", "MoonshotLLM"),
    Provider.TENCENT_EVAL: (
        "fast_agent.llm.provider.openai.llm_tencent_eval",
        "TencentEvalLLM",
    ),
    Provider.GENERIC: ("fast_agent.llm.provider.openai.llm_generic", "GenericLLM"),
    Provider.GOOGLE: ("fast_agent.llm.provider.google.llm_google_native", "GoogleNativeLLM"),
    Provider.GOOGLE_VERTEX: ("fast_agent.llm.provider.google.llm_google_native", "GoogleVertexLLM"),
    Provider.HUGGINGFACE: (
        "fast_agent.llm.provider.openai.llm_huggingface",
        "HuggingFaceLLM",
    ),
    Provider.XAI: ("fast_agent.llm.provider.openai.xai_responses", "XAIResponsesLLM"),
    Provider.META_AI: (
        "fast_agent.llm.provider.openai.metaai_responses",
        "MetaAIResponsesLLM",
    ),
    Provider.OPENROUTER: ("fast_agent.llm.provider.openai.llm_openrouter", "OpenRouterLLM"),
    Provider.TENSORZERO: (
        "fast_agent.llm.provider.openai.llm_tensorzero_openai",
        "TensorZeroOpenAILLM",
    ),
    Provider.AZURE: ("fast_agent.llm.provider.openai.llm_azure", "AzureOpenAILLM"),
    Provider.ALIYUN: ("fast_agent.llm.provider.openai.llm_aliyun", "AliyunLLM"),
    Provider.BEDROCK: ("fast_agent.llm.provider.bedrock.llm_bedrock", "BedrockLLM"),
    Provider.GROQ: ("fast_agent.llm.provider.openai.llm_groq", "GroqLLM"),
    Provider.RESPONSES: ("fast_agent.llm.provider.openai.responses", "ResponsesLLM"),
    Provider.CODEX_RESPONSES: (
        "fast_agent.llm.provider.openai.codex_responses",
        "CodexResponsesLLM",
    ),
    Provider.OPENRESPONSES: (
        "fast_agent.llm.provider.openai.openresponses",
        "OpenResponsesLLM",
    ),
}
_MODEL_SPECIFIC_CLASS_PATHS: dict[str, tuple[str, str]] = {
    "playback": ("fast_agent.llm.internal.playback", "PlaybackLLM"),
    "silent": ("fast_agent.llm.internal.silent", "SilentLLM"),
    "slow": ("fast_agent.llm.internal.slow", "SlowLLM"),
}


class ModelConfig(BaseModel):
    """Configuration for a specific model"""

    provider: Provider
    model_name: str
    profile: str | None = None
    reasoning_effort: ReasoningEffortSetting | None = None
    replay_reasoning: bool | None = None
    text_verbosity: TextVerbosityLevel | None = None
    structured_output_mode: StructuredOutputMode | None = None
    structured_tool_policy: StructuredToolPolicy | None = None
    long_context: bool = False
    lite: bool | None = None
    ptc: bool | None = None
    # ptc-vocab-v0: temporary route-level matched comparison override.
    ptc_names: PtcFunctionNames | None = None
    compaction: CompactionMode | None = None
    compact_at: CompactAt | None = None
    context_window: int | None = None
    transport: TransportSetting | None = None
    service_tier: ServiceTierSetting | None = None
    web_search: bool | None = None
    x_search: bool | None = None
    web_fetch: bool | None = None
    task_budget_tokens: int | None = None
    task_budget_configured: bool = False
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    process_poll_default_wait_seconds: int | None = None
    streaming_timeout: float | None = None
    streaming_timeout_configured: bool = False


@dataclass(frozen=True, slots=True)
class ModelQueryOverrides:
    """Typed query overrides parsed from a model spec query string."""

    profile: str | None = None
    reasoning_effort: ReasoningEffortSetting | None = None
    replay_reasoning: bool | None = None
    instant: bool | None = None
    text_verbosity: TextVerbosityLevel | None = None
    structured_output_mode: StructuredOutputMode | None = None
    structured_tool_policy: StructuredToolPolicy | None = None
    long_context: bool | None = None
    lite: bool | None = None
    ptc: bool | None = None
    # ptc-vocab-v0: temporary route-level matched comparison override.
    ptc_names: PtcFunctionNames | None = None
    compaction: CompactionMode | None = None
    compact_at: CompactAt | None = None
    context_window: int | None = None
    transport: TransportSetting | None = None
    service_tier: ServiceTierSetting | None = None
    web_search: bool | None = None
    x_search: bool | None = None
    web_fetch: bool | None = None
    task_budget_tokens: int | None = None
    task_budget_configured: bool = False
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    process_poll_default_wait_seconds: int | None = None
    streaming_timeout: float | None = None
    streaming_timeout_configured: bool = False

    def with_defaults(self, defaults: Self) -> "ModelQueryOverrides":
        """Return a copy with unset values filled from defaults."""

        values = {
            field.name: getattr(defaults, field.name)
            if (value := getattr(self, field.name)) is None
            else value
            for field in fields(ModelQueryOverrides)
        }
        # These settings can be explicitly cleared, so None alone is not a sentinel.
        for name, flag in (
            ("task_budget_tokens", "task_budget_configured"),
            ("streaming_timeout", "streaming_timeout_configured"),
        ):
            configured = getattr(self, flag)
            values[name] = getattr(self if configured else defaults, name)
            values[flag] = configured or getattr(defaults, flag)
        return ModelQueryOverrides(**values)


@dataclass(frozen=True, slots=True)
class ParsedModelSpec:
    """Canonical parsed representation of a model specification string."""

    raw_input: str
    expanded_input: str
    provider: Provider
    model_name: str
    reasoning_effort: ReasoningEffortSetting | None
    query_overrides: ModelQueryOverrides

    def to_model_config(self) -> ModelConfig:
        """Convert the parsed spec into the public ModelConfig object."""
        overrides = self.query_overrides
        # instant is query syntax; its effect is already in the resolved reasoning setting.
        values = {
            field.name: getattr(overrides, field.name)
            for field in fields(ModelQueryOverrides)
            if field.name not in {"instant", "reasoning_effort", "long_context"}
        }
        return ModelConfig(
            provider=self.provider,
            model_name=self.model_name,
            reasoning_effort=self.reasoning_effort,
            long_context=overrides.long_context or False,
            **values,
        )


@dataclass(frozen=True, slots=True)
class _ExpandedModelPreset:
    model_spec: str
    query_defaults: ModelQueryOverrides


def _collect_query_values(
    query_params: ModelQueryPairs,
    keys: tuple[str, ...],
) -> list[str]:
    key_set = set(keys)
    return [value for key, value in query_params if key in key_set]


def _has_query_key(query_params: ModelQueryPairs, key: str) -> bool:
    return any(query_key == key for query_key, _ in query_params)


def _has_any_query_key(query_params: ModelQueryPairs, keys: tuple[str, ...]) -> bool:
    key_set = set(keys)
    return any(query_key in key_set for query_key, _ in query_params)


def _parse_transport_query_value(value: str) -> TransportSetting | None:
    return _TRANSPORT_QUERY_VALUES.get(strip_casefold(value))


def _parse_service_tier_query_value(value: str) -> ServiceTierSetting | None:
    return _SERVICE_TIER_QUERY_VALUES.get(strip_casefold(value))


def _provider_values_text(providers: tuple[Provider, ...]) -> str:
    provider_values = tuple(provider.config_name for provider in providers)
    if not provider_values:
        return ""
    if len(provider_values) == 1:
        return provider_values[0]
    return f"{', '.join(provider_values[:-1])}, and {provider_values[-1]}"


def _parse_float_query(
    query_params: ModelQueryPairs,
    model_spec: str,
    *,
    keys: tuple[str, ...],
    label: str,
) -> float | None:
    values = _collect_query_values(query_params, keys)
    if not values:
        return None

    raw_value = values[-1]
    try:
        parsed_value = float(raw_value)
    except ValueError as exc:
        raise ModelConfigError(
            f"Invalid {label} query value: '{raw_value}' in '{model_spec}'"
        ) from exc

    if not math.isfinite(parsed_value):
        raise ModelConfigError(f"Invalid {label} query value: '{raw_value}' in '{model_spec}'")

    return parsed_value


def _parse_int_query(
    query_params: ModelQueryPairs,
    model_spec: str,
    *,
    keys: tuple[str, ...],
    label: str,
) -> int | None:
    values = _collect_query_values(query_params, keys)
    if not values:
        return None

    raw_value = values[-1]
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ModelConfigError(
            f"Invalid {label} query value: '{raw_value}' in '{model_spec}'"
        ) from exc


def _parse_positive_int_query(
    query_params: ModelQueryPairs,
    model_spec: str,
    *,
    keys: tuple[str, ...],
    label: str,
) -> int | None:
    value = _parse_int_query(query_params, model_spec, keys=keys, label=label)
    if value is None:
        return None
    if value <= 0:
        raw_value = _collect_query_values(query_params, keys)[-1]
        raise ModelConfigError(
            f"Invalid {label} query value: '{raw_value}' in '{model_spec}'. Use a positive integer."
        )
    return value


def _parse_poll_period_query(
    query_params: ModelQueryPairs,
    model_spec: str,
) -> int | None:
    values = _collect_query_values(query_params, _POLL_PERIOD_QUERY_KEYS)
    if not values:
        return None

    raw_value = values[-1]
    try:
        value = int(raw_value)
    except ValueError:
        value = None
    if (
        value is None
        or value < MIN_PROCESS_POLL_WAIT_SECONDS
        or value > MAX_PROCESS_POLL_WAIT_SECONDS
    ):
        raise ModelConfigError(
            f"Invalid poll_period query value: '{raw_value}' in '{model_spec}'. "
            f"Use an integer from {MIN_PROCESS_POLL_WAIT_SECONDS} through "
            f"{MAX_PROCESS_POLL_WAIT_SECONDS}."
        )
    return value


def _parse_bool_query(raw_value: str, query_key: str, model_spec: str) -> bool:
    parsed_boolean = parse_boolean_alias(raw_value)
    if parsed_boolean is not None:
        return parsed_boolean
    raise ModelConfigError(
        f"Invalid {query_key} query value: '{raw_value}' in '{model_spec}'. "
        "Use on/off (or true/false, 1/0)."
    )


def _raise_for_unsupported_query_keys(
    query_params: ModelQueryPairs,
    model_spec: str,
) -> None:
    unsupported_keys = sorted({key for key, _ in query_params} - SUPPORTED_MODEL_QUERY_KEYS)
    if unsupported_keys:
        joined = ", ".join(f"'{key}'" for key in unsupported_keys)
        parameter_label = plural_label(len(unsupported_keys), "parameter")
        raise ModelConfigError(
            f"Unsupported model query {parameter_label} {joined} in '{model_spec}'"
        )


def _parse_profile_query(query_params: ModelQueryPairs, model_spec: str) -> str | None:
    if not _has_query_key(query_params, "profile"):
        return None
    raw_value = _collect_query_values(query_params, ("profile",))[-1]
    stripped = raw_value.strip()
    if not stripped or "?" in stripped:
        raise ModelConfigError(f"Invalid profile query value: '{raw_value}' in '{model_spec}'.")
    return stripped


def _parse_reasoning_query(
    query_params: ModelQueryPairs, model_spec: str
) -> ReasoningEffortSetting | None:
    if _has_query_key(query_params, "reasoning"):
        raw_value = _collect_query_values(query_params, ("reasoning",))[-1]
        parsed_reasoning = parse_reasoning_setting(raw_value)
        if parsed_reasoning is None:
            raise ModelConfigError(
                f"Invalid reasoning query value: '{raw_value}' in '{model_spec}'"
            )
        return parsed_reasoning
    return None


def _parse_verbosity_query(
    query_params: ModelQueryPairs, model_spec: str
) -> TextVerbosityLevel | None:
    if _has_query_key(query_params, "verbosity"):
        raw_value = _collect_query_values(query_params, ("verbosity",))[-1]
        parsed_verbosity = parse_text_verbosity(raw_value)
        if parsed_verbosity is None:
            raise ModelConfigError(
                f"Invalid verbosity query value: '{raw_value}' in '{model_spec}'"
            )
        return parsed_verbosity
    return None


def _parse_structured_query(
    query_params: ModelQueryPairs, model_spec: str
) -> StructuredOutputMode | None:
    if _has_query_key(query_params, "structured"):
        raw_value = _collect_query_values(query_params, ("structured",))[-1]
        parsed_structured = parse_structured_output_mode(raw_value)
        if parsed_structured is None:
            raise ModelConfigError(
                f"Invalid structured query value: '{raw_value}' in '{model_spec}'"
            )
        return parsed_structured
    return None


def _parse_structured_tool_query(
    query_params: ModelQueryPairs, model_spec: str
) -> StructuredToolPolicy | None:
    if not _has_any_query_key(query_params, _STRUCTURED_TOOL_QUERY_KEYS):
        return None
    raw_value = strip_casefold(_collect_query_values(query_params, _STRUCTURED_TOOL_QUERY_KEYS)[-1])
    if not is_structured_tool_policy(raw_value):
        raise ModelConfigError(
            f"Invalid structured_tools query value: '{raw_value}' in '{model_spec}'"
        )
    return raw_value


def _parse_replay_reasoning_query(query_params: ModelQueryPairs, model_spec: str) -> bool | None:
    if _has_query_key(query_params, "replay_reasoning"):
        raw_value = _collect_query_values(query_params, ("replay_reasoning",))[-1]
        return _parse_bool_query(raw_value, "replay_reasoning", model_spec)
    return None


def _parse_instant_query(query_params: ModelQueryPairs, model_spec: str) -> bool | None:
    if _has_query_key(query_params, "instant"):
        raw_value = _collect_query_values(query_params, ("instant",))[-1]
        return _parse_bool_query(raw_value, "instant", model_spec)
    return None


def _parse_web_tool_queries(
    query_params: ModelQueryPairs,
    model_spec: str,
) -> dict[str, bool | None]:
    return {
        query_key: (
            _parse_bool_query(
                _collect_query_values(query_params, (query_key,))[-1],
                query_key,
                model_spec,
            )
            if _has_query_key(query_params, query_key)
            else None
        )
        for query_key in _WEB_TOOL_QUERY_KEYS
    }


def _parse_context_query(query_params: ModelQueryPairs, model_spec: str) -> bool | None:
    if _has_query_key(query_params, "long_context"):
        if _has_query_key(query_params, "context"):
            raise ModelConfigError(f"Multiple long context settings provided for '{model_spec}'.")
        raw_value = _collect_query_values(query_params, ("long_context",))[-1]
        return _parse_bool_query(raw_value, "long_context", model_spec)
    if _has_query_key(query_params, "context"):
        normalized_value = strip_casefold(_collect_query_values(query_params, ("context",))[-1])
        if normalized_value == "1m":
            return True
        raise ModelConfigError(
            f"Invalid context query value: '{normalized_value}' — only '1m' is supported"
        )
    return None


# ptc-vocab-v0: remove the temporary route selector after matched rollout.
def _parse_ptc_names_query(
    query_params: ModelQueryPairs, model_spec: str
) -> PtcFunctionNames | None:
    if not _has_query_key(query_params, "ptc_names"):
        return None
    value = strip_casefold(_collect_query_values(query_params, ("ptc_names",))[-1])
    if value in {"canonical", "profile"}:
        return value
    raise ModelConfigError(
        f"Invalid ptc_names query value: '{value}' in '{model_spec}'. Use 'canonical' or 'profile'."
    )


def _parse_ptc_query(query_params: ModelQueryPairs, model_spec: str) -> bool | None:
    if _has_query_key(query_params, "ptc"):
        raw_value = _collect_query_values(query_params, ("ptc",))[-1]
        return _parse_bool_query(raw_value, "ptc", model_spec)
    return None


def _parse_lite_query(query_params: ModelQueryPairs, model_spec: str) -> bool | None:
    if _has_query_key(query_params, "lite"):
        raw_value = _collect_query_values(query_params, ("lite",))[-1]
        return _parse_bool_query(raw_value, "lite", model_spec)
    return None


def _parse_transport_query(
    query_params: ModelQueryPairs, model_spec: str
) -> TransportSetting | None:
    if _has_query_key(query_params, "transport"):
        raw_value = _collect_query_values(query_params, ("transport",))[-1]
        normalized_transport = _parse_transport_query_value(raw_value)
        if normalized_transport is None:
            normalized_value = strip_casefold(raw_value)
            raise ModelConfigError(
                f"Invalid transport query value: '{normalized_value}' in '{model_spec}'"
            )
        return normalized_transport
    return None


def _parse_service_tier_query(
    query_params: ModelQueryPairs, model_spec: str
) -> ServiceTierSetting | None:
    if _has_query_key(query_params, "service_tier"):
        raw_value = _collect_query_values(query_params, ("service_tier",))[-1]
        normalized_service_tier = _parse_service_tier_query_value(raw_value)
        if normalized_service_tier is None:
            normalized_value = strip_casefold(raw_value)
            raise ModelConfigError(
                f"Invalid service_tier query value: '{normalized_value}' in '{model_spec}'"
            )
        return normalized_service_tier
    return None


def _parse_streaming_timeout_query(
    query_params: ModelQueryPairs,
    model_spec: str,
) -> tuple[float | None, bool]:
    if not _has_query_key(query_params, "streaming_timeout"):
        return None, False

    raw_value = _collect_query_values(query_params, ("streaming_timeout",))[-1]
    if strip_casefold(raw_value) == "none":
        return None, True

    timeout = _parse_float_query(
        query_params,
        model_spec,
        keys=("streaming_timeout",),
        label="streaming_timeout",
    )
    if timeout is None or not math.isfinite(timeout) or timeout <= 0:
        raise ModelConfigError(
            f"Invalid streaming_timeout query value: '{raw_value}' in '{model_spec}'. "
            "Use a positive number of seconds or 'none'."
        )
    return timeout, True


def _parse_task_budget_query(
    query_params: ModelQueryPairs, model_spec: str
) -> tuple[int | None, bool]:
    if not _has_any_query_key(query_params, _TASK_BUDGET_QUERY_KEYS):
        return None, False
    raw_value = _collect_query_values(query_params, _TASK_BUDGET_QUERY_KEYS)[-1]
    try:
        return validate_task_budget_tokens(parse_task_budget_tokens(raw_value)), True
    except ValueError as exc:
        raise ModelConfigError(
            f"Invalid task_budget query value: '{raw_value}' in '{model_spec}'"
        ) from exc


def _parse_query_overrides(
    query_params: ModelQueryPairs,
    model_spec: str,
) -> ModelQueryOverrides:
    _raise_for_unsupported_query_keys(query_params, model_spec)
    task_budget_tokens, task_budget_configured = _parse_task_budget_query(query_params, model_spec)
    streaming_timeout, streaming_timeout_configured = _parse_streaming_timeout_query(
        query_params,
        model_spec,
    )
    web_tool_overrides = _parse_web_tool_queries(query_params, model_spec)

    def floating(name: str) -> float | None:
        return _parse_float_query(
            query_params, model_spec, keys=_SAMPLING_QUERY_KEYS[name], label=name
        )

    return ModelQueryOverrides(
        profile=_parse_profile_query(query_params, model_spec),
        reasoning_effort=_parse_reasoning_query(query_params, model_spec),
        replay_reasoning=_parse_replay_reasoning_query(query_params, model_spec),
        instant=_parse_instant_query(query_params, model_spec),
        text_verbosity=_parse_verbosity_query(query_params, model_spec),
        structured_output_mode=_parse_structured_query(query_params, model_spec),
        structured_tool_policy=_parse_structured_tool_query(query_params, model_spec),
        long_context=_parse_context_query(query_params, model_spec),
        lite=_parse_lite_query(query_params, model_spec),
        ptc=_parse_ptc_query(query_params, model_spec),
        ptc_names=_parse_ptc_names_query(query_params, model_spec),
        compaction=_parse_compaction_query(query_params, model_spec),
        compact_at=_parse_compact_at_query(query_params, model_spec),
        context_window=_parse_context_window_query(query_params, model_spec),
        transport=_parse_transport_query(query_params, model_spec),
        service_tier=_parse_service_tier_query(query_params, model_spec),
        web_search=web_tool_overrides["web_search"],
        x_search=web_tool_overrides["x_search"],
        web_fetch=web_tool_overrides["web_fetch"],
        task_budget_tokens=task_budget_tokens,
        task_budget_configured=task_budget_configured,
        max_tokens=_parse_positive_int_query(
            query_params,
            model_spec,
            keys=_MAX_TOKENS_QUERY_KEYS,
            label="max_tokens",
        ),
        temperature=floating("temperature"),
        top_p=floating("top_p"),
        top_k=_parse_int_query(
            query_params, model_spec, keys=_SAMPLING_QUERY_KEYS["top_k"], label="top_k"
        ),
        min_p=floating("min_p"),
        presence_penalty=floating("presence_penalty"),
        repetition_penalty=floating("repetition_penalty"),
        process_poll_default_wait_seconds=_parse_poll_period_query(
            query_params,
            model_spec,
        ),
        streaming_timeout=streaming_timeout,
        streaming_timeout_configured=streaming_timeout_configured,
    )


def _split_model_spec_and_query(model_string: str) -> tuple[str, ModelQueryOverrides]:
    if "?" not in model_string:
        return model_string, ModelQueryOverrides()

    model_spec, _, query = model_string.partition("?")
    return model_spec, _parse_query_overrides(
        parse_qsl(query, keep_blank_values=True),
        model_spec,
    )


def _split_model_suffix(model_spec: str) -> tuple[str, str | None]:
    if ":" not in model_spec:
        return model_spec, None

    base, suffix = model_spec.rsplit(":", 1)
    if not base:
        return model_spec, None
    return base, suffix


def _selection_overlay(model_string: str) -> LoadedModelOverlay | None:
    registry = load_model_overlay_registry()
    overlay = registry.resolve_model_string(model_string)
    if overlay is not None:
        return overlay

    # Expanding an overlay as a plain preset loses its endpoint and auth.
    base, suffix = _split_model_suffix(model_string.partition("?")[0].strip())
    if suffix is not None and registry.resolve_model_string(base) is not None:
        raise ModelConfigError(
            f"Cannot override the backend of model overlay '{base}' with a suffix. "
            "Configure the served model in the overlay instead."
        )
    return None


def _expand_model_preset(
    model_spec: str,
    presets: Mapping[str, str],
) -> _ExpandedModelPreset:
    expanded = presets.get(model_spec, model_spec)
    if "?" not in expanded:
        return _ExpandedModelPreset(model_spec=expanded, query_defaults=ModelQueryOverrides())

    expanded_spec, _, preset_query = expanded.partition("?")
    return _ExpandedModelPreset(
        model_spec=expanded_spec,
        query_defaults=_parse_query_overrides(
            parse_qsl(preset_query, keep_blank_values=True),
            expanded_spec,
        ),
    )


def resolve_model_query_overrides(model_string: str) -> ModelQueryOverrides:
    """Read harness query policy before provider binding, including preset defaults."""
    model_spec, explicit = _split_model_spec_and_query(model_string)
    model_spec, _ = _split_model_suffix(model_spec)
    preset = _expand_model_preset(model_spec, ModelFactory.get_runtime_presets())
    return explicit.with_defaults(preset.query_defaults)


def _reject_deprecated_reasoning_suffix(model_spec: str) -> None:
    parts = model_spec.split(".")
    if len(parts) <= 1:
        return

    suffix_setting = parse_reasoning_setting(strip_casefold(parts[-1]))
    if suffix_setting is None or suffix_setting.kind != "effort":
        return

    raise ModelConfigError(
        f"Reasoning suffix syntax is no longer supported for '{model_spec}'. "
        "Use '?reasoning=<value>' instead."
    )


def _provider_from_value(value: str) -> Provider | None:
    try:
        return Provider(value)
    except ValueError:
        return None


def _split_slash_provider_override(model_spec: str) -> tuple[Provider | None, str]:
    if "/" not in model_spec:
        return None, model_spec
    prefix, rest = model_spec.split("/", 1)
    if not prefix or not rest:
        return None, model_spec
    provider = _provider_from_value(prefix)
    if provider is None:
        return None, model_spec
    return provider, rest


def _split_dotted_provider_prefix(model_spec: str) -> tuple[Provider | None, str]:
    parts = model_spec.split(".")
    for provider_part_count in (2, 1):
        if len(parts) < provider_part_count:
            continue
        provider = _provider_from_value(".".join(parts[:provider_part_count]))
        if provider is not None:
            return provider, ".".join(parts[provider_part_count:])
    return None, model_spec


def _default_provider_for_model(
    model_name: str,
    *,
    bedrock_pattern_matches: Callable[[str], bool],
) -> Provider | None:
    provider = ModelDatabase.get_default_provider(model_name)
    if provider is not None:
        return provider
    if bedrock_pattern_matches(model_name):
        return Provider.BEDROCK
    return None


def _resolve_provider_and_model_name(
    model_spec: str,
    *,
    bedrock_pattern_matches: Callable[[str], bool],
) -> tuple[Provider, str]:
    provider, model_name = _split_slash_provider_override(model_spec)
    if provider is None:
        provider, model_name = _split_dotted_provider_prefix(model_name)

    if provider is None:
        provider = _default_provider_for_model(
            model_name,
            bedrock_pattern_matches=bedrock_pattern_matches,
        )
    if provider is None:
        if replacement := RETIRED_HF_PICKER_NAMES.get(model_spec):
            raise ModelConfigError(
                f"The Hugging Face picker name '{model_spec}' was retired. "
                f"Use '{replacement}' for the current route or specify an explicit hf.model:provider."
            )
        raise ModelConfigError(
            f"Unknown model or provider for: {model_spec}. Model name parsed as '{model_name}'"
        )

    if provider == Provider.TENSORZERO and not model_name:
        raise ModelConfigError(
            f"TensorZero provider requires a function name after the provider "
            f"(e.g., tensorzero.my-function), got: {model_spec}"
        )

    if provider == Provider.COPILOT:
        get_copilot_model(model_name)
    elif provider in {Provider.ANTHROPIC_VERTEX, Provider.GOOGLE_VERTEX}:
        # Also resolve aliases in slash-prefixed routes and expanded user presets.
        prefix = f"{provider.config_name}."
        alias = BUILTIN_MODEL_ALIASES.get(f"{prefix}{strip_casefold(model_name)}")
        if alias is not None:
            model_name = alias.removeprefix(prefix)

    return provider, model_name


def _validate_transport_constraints(
    provider: Provider,
    model_name: str,
    transport: TransportSetting | None,
) -> None:
    if provider == Provider.COPILOT:
        spec = get_copilot_model(model_name)
        requested = "websocket" if transport == "auto" else transport
        if requested is not None and requested not in spec.transports:
            raise ModelConfigError(
                f"Transport '{transport}' is not supported for Copilot model '{model_name}'."
            )
        return

    if transport not in {"websocket", "auto"}:
        return

    if provider not in _WEBSOCKET_TRANSPORT_PROVIDERS:
        raise ModelConfigError(
            "WebSocket transport is experimental and currently supported only for "
            f"the {_provider_values_text(_WEBSOCKET_TRANSPORT_PROVIDERS)} providers."
        )

    supports_transport = ModelDatabase.supports_response_transport(model_name, "websocket")
    if supports_transport is False:
        raise ModelConfigError(
            f"Transport '{transport}' is not supported for model '{model_name}'."
        )

    supports_provider = ModelDatabase.supports_response_websocket_provider(model_name, provider)
    if supports_provider is False:
        raise ModelConfigError(
            f"Transport '{transport}' is not supported for model '{model_name}' "
            f"with provider '{provider.config_name}'."
        )


def _validate_service_tier_constraints(
    provider: Provider,
    model_name: str,
    service_tier: ServiceTierSetting | None,
) -> None:
    if provider == Provider.COPILOT:
        if service_tier is not None:
            raise ModelConfigError("Copilot does not support service_tier selection; omit it.")
        return

    if provider in {Provider.GOOGLE, Provider.GOOGLE_VERTEX}:
        if service_tier is None:
            return
        if service_tier != "flex":
            raise ModelConfigError(
                f"Provider '{provider.config_name}' supports only service_tier=flex "
                "or unset (standard)."
            )
        if not ModelDatabase.supports_google_service_tier(
            model_name, "flex", vertex=provider == Provider.GOOGLE_VERTEX
        ):
            raise ModelConfigError(
                f"Model '{model_name}' does not support service_tier=flex "
                f"with provider '{provider.config_name}'."
            )
        return

    if provider == Provider.CODEX_RESPONSES:
        if service_tier == "flex":
            raise ModelConfigError(
                "Provider 'codexresponses' does not support service_tier=flex. "
                "Allowed values are fast, ultrafast, or unset (standard)."
            )
        if service_tier in ("fast", "ultrafast") and (
            ModelDatabase.supports_response_service_tier(
                model_name, service_tier, provider=provider
            )
            is not True
        ):
            raise ModelConfigError(
                f"Model '{model_name}' does not support service_tier={service_tier} "
                "with provider 'codexresponses'."
            )
        return

    if service_tier is None:
        return

    if provider not in _RESPONSES_SERVICE_TIER_MODEL_CHECK_PROVIDERS:
        if service_tier == "ultrafast":
            raise ModelConfigError(
                f"Provider '{provider.config_name}' does not support service_tier=ultrafast."
            )
        return

    supports_tier = ModelDatabase.supports_response_service_tier(
        model_name, service_tier, provider=provider
    )
    if supports_tier is False or (service_tier == "ultrafast" and supports_tier is not True):
        allowed_tiers = ModelDatabase.get_response_service_tiers(model_name, provider=provider)
        if allowed_tiers is None:
            allowed_tiers = ("fast", "flex")
        allowed_text = ", ".join(allowed_tiers) or "unset (standard)"
        if allowed_tiers:
            allowed_text = f"{allowed_text}, or unset (standard)"
        raise ModelConfigError(
            f"Model '{model_name}' does not support service_tier={service_tier} "
            f"with provider '{provider.config_name}'. Allowed values are {allowed_text}."
        )


def _validate_lite_constraints(provider: Provider, model_name: str, lite: bool | None) -> None:
    if not lite:
        return
    if provider != Provider.CODEX_RESPONSES:
        raise ModelConfigError(
            f"lite=on is supported only with provider 'codexresponses', not '{provider.config_name}'."
        )
    if not ModelDatabase.supports_codex_responses_lite(model_name, provider=provider):
        raise ModelConfigError(
            f"Model '{model_name}' does not support Codex Responses Lite (lite=on)."
        )


def _parse_compaction_query(
    query_params: ModelQueryPairs, model_spec: str
) -> CompactionMode | None:
    if not _has_query_key(query_params, "compaction"):
        return None
    raw_value = _collect_query_values(query_params, ("compaction",))[-1]
    match raw_value.strip().lower():
        case "native":
            return "native"
        case "client":
            return "client"
    raise ModelConfigError(
        f"Invalid compaction query value: '{raw_value}' in '{model_spec}'. "
        "Use native (provider-native compaction) or client (fast-agent's summary)."
    )


def _parse_compact_at_query(query_params: ModelQueryPairs, model_spec: str) -> CompactAt | None:
    if not _has_query_key(query_params, "compact_at"):
        return None
    raw_value = _collect_query_values(query_params, ("compact_at",))[-1]
    try:
        return CompactAt.parse(raw_value)
    except ValueError as exc:
        raise ModelConfigError(f"{exc} in '{model_spec}'.") from exc


_CONTEXT_WINDOW_QUERY_RE = re.compile(r"(\d+)(ki|mi|k|m)?")
_CONTEXT_WINDOW_MULTIPLIERS = {
    None: 1,
    "k": 1_000,
    "m": 1_000_000,
    "ki": 1_024,
    "mi": 1_048_576,
}


def _parse_context_window_query(query_params: ModelQueryPairs, model_spec: str) -> int | None:
    if not _has_query_key(query_params, "context_window"):
        return None
    raw_value = _collect_query_values(query_params, ("context_window",))[-1]
    cleaned = raw_value.strip().lower().replace("_", "")
    match = _CONTEXT_WINDOW_QUERY_RE.fullmatch(cleaned)
    if match:
        tokens = int(match.group(1)) * _CONTEXT_WINDOW_MULTIPLIERS[match.group(2)]
        if tokens >= 1_000:
            return tokens
    raise ModelConfigError(
        f"Invalid context_window value '{raw_value}' in '{model_spec}'. "
        "Use a token count of at least 1,000 (e.g. 128k, 256ki, 1m, 262144)."
    )


def _validate_compaction_constraints(
    provider: Provider, model_name: str, compaction: CompactionMode | None
) -> None:
    """``compaction=native`` only where the route has verified native compaction."""
    if compaction != "native":
        return
    if provider in (Provider.RESPONSES, Provider.CODEX_RESPONSES, Provider.XAI):
        return
    if provider == Provider.COPILOT:
        spec = get_copilot_model(model_name)
        if spec.supports_native_compaction or spec.supports_threshold_compaction:
            return
        raise ModelConfigError(
            f"Copilot model '{model_name}' does not support native compaction "
            "(compaction=native); use compaction=client or omit it."
        )
    raise ModelConfigError(
        "compaction=native is supported with providers 'responses', 'codexresponses', "
        f"'copilot' and 'xai', not '{provider.config_name}'."
    )


def _validate_max_tokens_constraints(
    provider: Provider,
    max_tokens: int | None,
) -> None:
    if provider != Provider.CODEX_RESPONSES:
        return
    if max_tokens is not None:
        raise ModelConfigError(
            "Provider 'codexresponses' does not support max_tokens: "
            "the Codex Responses endpoint does not accept max_output_tokens."
        )


def _validate_profile_constraint(
    provider: Provider,
    profile: str | None,
    model_spec: str,
) -> None:
    if profile is not None and resolve_profile_model_params(profile, provider=provider) is None:
        raise ModelConfigError(
            f"Unknown model profile '{profile}' in '{model_spec}': not found in ModelDatabase."
        )


def _instant_model_candidates(model_name: str, effective_profile: str | None) -> set[str]:
    if effective_profile:
        candidates = {strip_casefold(effective_profile)}
        normalized_profile = ModelDatabase.normalize_model_name(effective_profile)
        if normalized_profile:
            candidates.add(strip_casefold(normalized_profile))
        return candidates
    return {
        strip_casefold(model_name),
        strip_casefold(model_name.rsplit(":", 1)[0]),
    }


def _validation_model_name(
    provider: Provider,
    model_name: str,
    effective_profile: str | None,
) -> str:
    # Copilot and Vertex tier support is determined by the actual wire model.
    if provider not in {Provider.COPILOT, Provider.GOOGLE_VERTEX} and effective_profile:
        return ModelDatabase.normalize_model_name(effective_profile) or effective_profile
    return model_name


def _validate_query_constraints(
    provider: Provider, model_name: str, overrides: ModelQueryOverrides
) -> None:
    if (
        overrides.reasoning_effort is not None
        and overrides.reasoning_effort.value == "persistent"
        and (
            provider not in {Provider.RESPONSES, Provider.CODEX_RESPONSES}
            or model_name != GPT_63_ASTRA_MODEL
        )
    ):
        raise ModelConfigError(PERSISTENT_REQUIREMENT)
    _validate_transport_constraints(provider, model_name, overrides.transport)
    _validate_service_tier_constraints(provider, model_name, overrides.service_tier)
    _validate_lite_constraints(provider, model_name, overrides.lite)
    _validate_compaction_constraints(provider, model_name, overrides.compaction)
    _validate_max_tokens_constraints(provider, overrides.max_tokens)


class ModelFactory:
    """Factory for creating LLM instances based on model specifications"""

    MODEL_PRESETS: ClassVar[dict[str, str]] = dict(BUILTIN_MODEL_ALIASES)

    @staticmethod
    def _bedrock_pattern_matches(model_name: str) -> bool:
        """Return True if model_name matches Bedrock's expected pattern, else False.

        Uses provider's helper if available; otherwise, returns False.
        """
        try:
            from fast_agent.llm.provider.bedrock.llm_bedrock import BedrockLLM

            return BedrockLLM.matches_model_pattern(model_name)
        except Exception:
            return False

    # Mapping of providers to their LLM classes
    PROVIDER_CLASSES: ClassVar[dict[Provider, LLMClass]] = {}

    # Extension point for model names that should use a custom LLM class.
    MODEL_SPECIFIC_CLASSES: ClassVar[dict[str, LLMClass]] = {}

    # Built-in model-specific classes are imported lazily to keep CLI startup light.
    MODEL_SPECIFIC_NAMES: ClassVar[set[str]] = {"playback", "silent", "slow"}

    @classmethod
    def get_runtime_presets(cls) -> dict[str, str]:
        """Return built-in and locally configured model presets."""
        presets = dict(cls.MODEL_PRESETS)
        presets.update(load_model_overlay_registry().runtime_presets())
        return presets

    @classmethod
    def parse_model_spec(
        cls,
        model_string: str,
        presets: Mapping[str, str] | None = None,
        *,
        default_profile: str | None = None,
    ) -> ParsedModelSpec:
        """Parse a model string into a canonical ParsedModelSpec.

        Args:
            model_string: The model specification string (e.g. "gpt-4.1", "kimi:groq")
            presets: Optional custom parser preset map.
        """
        if presets is None:
            overlay = _selection_overlay(model_string)
            presets = {overlay.name: overlay.compiled_model_spec} if overlay else cls.MODEL_PRESETS

        raw_input = model_string
        model_spec, explicit_overrides = _split_model_spec_and_query(model_string)
        model_spec, user_suffix = _split_model_suffix(model_spec)

        expanded_preset = _expand_model_preset(model_spec, presets)
        expanded_model_spec = expanded_preset.model_spec
        if user_suffix and ":" in expanded_model_spec:
            expanded_model_spec = expanded_model_spec.rsplit(":", 1)[0]
        if user_suffix:
            expanded_model_spec = f"{expanded_model_spec}:{user_suffix}"

        merged_overrides = explicit_overrides.with_defaults(expanded_preset.query_defaults)
        _reject_deprecated_reasoning_suffix(expanded_model_spec)

        provider, model_name = _resolve_provider_and_model_name(
            expanded_model_spec,
            bedrock_pattern_matches=cls._bedrock_pattern_matches,
        )

        if provider == Provider.COPILOT:
            merged_overrides = merged_overrides.with_defaults(
                ModelQueryOverrides(
                    transport=(
                        "websocket"
                        if "websocket" in get_copilot_model(model_name).transports
                        else "sse"
                    )
                )
            )

        _validate_profile_constraint(provider, merged_overrides.profile, raw_input)
        if merged_overrides.profile is None and default_profile is not None:
            _validate_profile_constraint(provider, default_profile, raw_input)
        effective_profile = merged_overrides.profile or default_profile

        reasoning_effort = merged_overrides.reasoning_effort
        if merged_overrides.instant is not None:
            if reasoning_effort is not None:
                raise ModelConfigError(
                    f"Multiple reasoning settings provided for '{expanded_model_spec}'."
                )
            instant_candidates = _instant_model_candidates(model_name, effective_profile)
            if not (instant_candidates & {"moonshotai/kimi-k2.5", "moonshotai/kimi-k2.6"}):
                raise ModelConfigError(
                    "Instant mode is only supported for moonshotai/kimi-k2.5 "
                    f"and moonshotai/kimi-k2.6, got '{model_name}'."
                )
            reasoning_effort = ReasoningEffortSetting(
                kind="toggle",
                value=not merged_overrides.instant,
            )

        validation_model = _validation_model_name(provider, model_name, effective_profile)
        _validate_query_constraints(provider, validation_model, merged_overrides)
        return ParsedModelSpec(
            raw_input=raw_input,
            expanded_input=expanded_model_spec,
            provider=provider,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
            query_overrides=merged_overrides,
        )

    @classmethod
    def parse_model_string(
        cls,
        model_string: str,
        presets: Mapping[str, str] | None = None,
    ) -> ModelConfig:
        """Parse a model string into a ModelConfig object.

        Args:
            model_string: The model specification string (e.g. "gpt-4.1", "kimi:groq")
            presets: Optional custom parser preset map.
        """
        return cls.parse_model_spec(model_string, presets=presets).to_model_config()

    @classmethod
    def resolve_model_spec(
        cls,
        model_string: str,
        presets: Mapping[str, str] | None = None,
    ) -> ResolvedModelSpec:
        """Hydrate a model selection into a single resolved specification."""
        selected_model_name = model_string.strip()
        selected_overlay = _selection_overlay(model_string)

        if selected_overlay is not None:
            source: Literal["overlay", "preset", "direct"] = "overlay"
            if selected_overlay.preserve_wire_model_name:
                _, explicit_overrides = _split_model_spec_and_query(model_string)
                _, default_overrides = _split_model_spec_and_query(
                    selected_overlay.compiled_placeholder_spec()
                )
                merged_overrides = explicit_overrides.with_defaults(default_overrides)
                provider = selected_overlay.provider
                model_name = selected_overlay.model_name
                _validate_profile_constraint(provider, merged_overrides.profile, model_string)
                effective_profile = merged_overrides.profile or selected_overlay.manifest.profile
                reasoning_effort = merged_overrides.reasoning_effort
                if merged_overrides.instant is not None:
                    if reasoning_effort is not None:
                        raise ModelConfigError(
                            f"Multiple reasoning settings provided for '{selected_overlay.name}'."
                        )
                    instant_candidates = _instant_model_candidates(model_name, effective_profile)
                    if not (instant_candidates & {"moonshotai/kimi-k2.5", "moonshotai/kimi-k2.6"}):
                        raise ModelConfigError(
                            "Instant mode is only supported for moonshotai/kimi-k2.5 "
                            f"and moonshotai/kimi-k2.6, got '{model_name}'."
                        )
                    reasoning_effort = ReasoningEffortSetting(
                        kind="toggle",
                        value=not merged_overrides.instant,
                    )
                validation_model = _validation_model_name(provider, model_name, effective_profile)
                _validate_query_constraints(provider, validation_model, merged_overrides)
                parsed = ParsedModelSpec(
                    raw_input=model_string,
                    expanded_input=selected_overlay.compiled_model_spec,
                    provider=provider,
                    model_name=model_name,
                    reasoning_effort=reasoning_effort,
                    query_overrides=merged_overrides,
                )
            else:
                parsed = cls.parse_model_spec(
                    model_string,
                    presets={selected_overlay.name: selected_overlay.compiled_model_spec},
                    default_profile=selected_overlay.manifest.profile,
                )
        else:
            selected_token = selected_model_name.partition("?")[0].strip()
            if presets is None:
                presets = cls.MODEL_PRESETS

            parsed = cls.parse_model_spec(model_string, presets=presets)
            source = "preset" if selected_token in presets else "direct"

        model_config = parsed.to_model_config()
        if selected_overlay is not None:
            contract = selected_overlay.manifest.metadata.reasoning_effort_spec
            if model_config.reasoning_effort is not None and contract is not None:
                if contract is False:
                    raise ModelConfigError(
                        f"'{selected_overlay.name}' does not advertise adjustable reasoning effort."
                    )
                try:
                    validated = validate_reasoning_setting(model_config.reasoning_effort, contract)
                except ValueError as exc:
                    raise ModelConfigError(str(exc)) from exc
                # Profile aliases (e.g. medium → high) must not silently replace
                # an exact request for a level the server does not advertise.
                if contract.kind == "effort" and validated != model_config.reasoning_effort:
                    raise ModelConfigError(
                        f"Unsupported reasoning effort. Choose from: {', '.join(contract.allowed_efforts or [])}."
                    )
                model_config.reasoning_effort = validated
            _validate_max_tokens_constraints(
                parsed.provider,
                selected_overlay.manifest.defaults.max_tokens,
            )

        model_params = None
        if selected_overlay is not None:
            model_params = selected_overlay.build_model_parameters(
                profile_override=parsed.query_overrides.profile
            )
        elif parsed.query_overrides.profile is not None:
            model_params = resolve_profile_model_params(
                parsed.query_overrides.profile,
                provider=parsed.provider,
            )
        if model_params is None:
            model_params = resolve_base_model_params(
                provider=parsed.provider,
                model_name=parsed.model_name,
            )
        if (
            selected_overlay is not None and selected_overlay.preserve_wire_model_name
        ) or parsed.query_overrides.profile is not None:
            wire_model_name = parsed.model_name.strip()
        else:
            wire_model_name = ModelDatabase.resolve_wire_model_name(
                provider=parsed.provider,
                model_name=parsed.model_name,
            )

        return ResolvedModelSpec(
            raw_input=model_string,
            selected_model_name=selected_model_name,
            source=source,
            model_config=model_config,
            provider=model_config.provider,
            wire_model_name=wire_model_name,
            overlay=selected_overlay,
            model_params=model_params,
        )

    @classmethod
    def create_factory(
        cls, model_string: str, presets: Mapping[str, str] | None = None
    ) -> LLMFactoryProtocol:
        """
        Creates a factory function that follows the attach_llm protocol.

        Args:
            model_string: The model specification string (e.g. "gpt-4.1")
            presets: Optional custom parser preset map.

        Returns:
            A callable that takes an agent parameter and returns an LLM instance
        """
        return cls.create_factory_for_resolved_model(
            cls.resolve_model_spec(model_string, presets=presets)
        )

    @classmethod
    def create_factory_for_resolved_model(
        cls, resolved_model: ResolvedModelSpec
    ) -> LLMFactoryProtocol:
        """Build an attachment factory using an already validated model selection."""
        config = resolved_model.model_config

        if config.provider == Provider.COPILOT:
            spec = get_copilot_model(config.model_name)
            module_name = f"fast_agent.llm.provider.copilot.{spec.wire_api}"
            class_name = {
                "messages": "CopilotMessagesLLM",
                "responses": "CopilotResponsesLLM",
                "chat_completions": "CopilotChatCompletionsLLM",
            }[spec.wire_api]
            try:
                llm_class = vars(import_module(module_name))[class_name]
            except Exception as exc:
                raise ModelConfigError(f"Copilot provider is unavailable: {exc}") from exc
        else:
            # Ensure provider is valid before trying to access PROVIDER_CLASSES with it
            # Lazily ensure provider class map is populated and supports this provider
            model_specific_class = cls.MODEL_SPECIFIC_CLASSES.get(config.model_name)
            if model_specific_class is None and config.model_name not in cls.MODEL_SPECIFIC_NAMES:
                llm_class = cls._load_provider_class(config.provider)
                # Stash for next time
                cls.PROVIDER_CLASSES[config.provider] = llm_class

            if model_specific_class is not None:
                llm_class = model_specific_class
            elif config.model_name in cls.MODEL_SPECIFIC_NAMES:
                llm_class = cls._load_model_specific_class(config.model_name)
            else:
                llm_class = cls.PROVIDER_CLASSES[config.provider]

        def factory(
            agent: AgentProtocol, request_params: RequestParams | None = None, **kwargs
        ) -> FastAgentLLMProtocol:
            effective_request_params = resolved_model.apply_request_defaults(request_params)
            llm_args = {
                "model": resolved_model.wire_model_name,
                "resolved_model_spec": resolved_model,
                "request_params": effective_request_params,
                "name": getattr(agent, "name", "fast-agent"),
                "instructions": getattr(agent, "instruction", None),
                **resolved_model.build_llm_kwargs(),
                **kwargs,
            }
            if resolved_model.llm_init_kwargs:
                llm_args = {
                    **llm_args,
                    **resolved_model.llm_init_kwargs,
                }
            if "base_url" in kwargs:
                llm_args["base_url"] = kwargs["base_url"]
            llm: FastAgentLLMProtocol = llm_class(**llm_args)
            return llm

        return factory

    @classmethod
    def _load_provider_class(cls, provider: Provider) -> LLMClass:
        """Import provider-specific LLM classes lazily to avoid heavy deps at import time."""
        class_path = _PROVIDER_CLASS_PATHS.get(provider)
        if class_path is None:
            raise ModelConfigError(f"Unsupported provider: {provider}")
        module_name, class_name = class_path
        try:
            llm_class = vars(import_module(module_name))[class_name]
        except Exception as e:
            raise ModelConfigError(
                f"Provider '{provider.value}' is unavailable or missing dependencies: {e}"
            ) from e
        return llm_class

    @classmethod
    def _load_model_specific_class(cls, model_name: str) -> LLMClass:
        """Import built-in model-specific LLM classes lazily."""
        class_path = _MODEL_SPECIFIC_CLASS_PATHS.get(model_name)
        if class_path is not None:
            module_name, class_name = class_path
            return vars(import_module(module_name))[class_name]
        raise ModelConfigError(f"Unsupported fast-agent model: {model_name}")
