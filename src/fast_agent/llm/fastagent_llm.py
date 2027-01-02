import asyncio
import inspect
import json
import os
import random
import sys
import time
import traceback
from abc import abstractmethod
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import replace
from functools import cached_property
from ssl import SSLContext
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Literal,
    Protocol,
    TypeVar,
    cast,
)

from mcp_types import GetPromptResult, Tool
from pydantic_core import from_json
from rich.text import Text

import fast_agent.trace as trace
from fast_agent.constants import CONTROL_MESSAGE_SAVE_HISTORY
from fast_agent.context_dependent import ContextDependent
from fast_agent.core.exceptions import (
    AgentConfigError,
    ModelConfigError,
    ProviderKeyError,
    ServerConfigError,
)
from fast_agent.core.logging.logger import get_logger
from fast_agent.event_progress import ProgressAction
from fast_agent.history.tool_activities import message_tool_call_count
from fast_agent.interfaces import (
    FastAgentLLMProtocol,
    ModelT,
)
from fast_agent.llm.compaction_support import (
    CompactAt,
    CompactionMode,
    CompactionSupport,
    NativeCompaction,
    is_context_length_overflow_error,
)
from fast_agent.llm.memory import Memory, SimpleMemory
from fast_agent.llm.model_database import ModelDatabase, ModelParameters
from fast_agent.llm.prompt_cache import CACHE_KEEP_WARM_MESSAGE, PromptCacheWarmError
from fast_agent.llm.provider.error_utils import (
    EmptyCompletionDiagnostics,
    EmptyCompletionError,
    protect_provider_error_details,
    provider_policy_code,
)
from fast_agent.llm.provider.streaming_timeouts import (
    StreamIdleTimeoutError,
    StreamTiming,
    stream_timing_payload,
)
from fast_agent.llm.provider.tls_errors import (
    PROVIDER_TLS_REMEDIATION,
    ProviderTLSError,
    normalize_provider_tls_error,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import (
    PERSISTENT_REQUIREMENT,
    ReasoningEffortSetting,
    ReasoningEffortSpec,
    reasoning_setting_telemetry_value,
    validate_reasoning_setting,
)
from fast_agent.llm.repetition import RepetitionError, RepetitionGuard
from fast_agent.llm.request_param_resolution import (
    apply_reasoning_streaming_timeout,
    get_provider_config,
    initialize_base_default_params,
    merge_request_params,
    normalize_model_name,
    resolve_config_default_model,
    resolve_model_references,
)
from fast_agent.llm.response_telemetry import (
    RequestTimingCapture,
    add_timing_channel,
    append_usage_channel,
    start_request_timing_capture,
)
from fast_agent.llm.retry_telemetry import (
    ProviderRetry,
    append_retry_channel,
    provider_retry,
    retry_boundary,
)
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.structured_schema import (
    validate_json_instance,
    validate_json_schema_definition,
)
from fast_agent.llm.text_verbosity import (
    TextVerbosityLevel,
    TextVerbositySpec,
    validate_text_verbosity,
)
from fast_agent.llm.usage_tracking import (
    InferenceTiming,
    TurnUsage,
    UsageAccumulator,
    current_inference,
)
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.provider_management import ProviderManagedMCPState
from fast_agent.types import LlmStopReason, PromptMessageExtended, RequestParams
from fast_agent.ui.console import error_console
from fast_agent.utils.text import casefold_text

# Define type variables locally
MessageParamT = TypeVar("MessageParamT")
MessageT = TypeVar("MessageT")

_RETRYABLE_PROVIDER_KEY_ERROR_TERMS = (
    "429",
    "503",
    "quota",
    "exhausted",
    "overloaded",
    "unavailable",
    "timeout",
)
_NON_RETRYABLE_CONTEXT_ERROR_CODES = ("context_length_exceeded",)
_NON_RETRYABLE_REQUEST_ERROR_CODES = (*_NON_RETRYABLE_CONTEXT_ERROR_CODES, "model_not_supported")
_RETRYABLE_CLIENT_ERROR_STATUSES = frozenset({408, 409, 429})

# Forward reference for type annotations
if TYPE_CHECKING:
    from fast_agent.context import Context
    from fast_agent.llm.provider.request_images import ImageFitReport, WireImageFormat, _ImageSlot
    from fast_agent.llm.resolved_model import ResolvedModelSpec
    from fast_agent.llm.usage_tracking import RequestUsage


class AttemptObserver(Protocol):
    """Optional owner of dispatch admission and per-attempt receipts, independent of tracing."""

    async def before_attempt(self, source: UsageAccumulator) -> None: ...

    def after_attempt(
        self, source: UsageAccumulator, response_id: str, turns: list[TurnUsage]
    ) -> None: ...


attempt_observer: ContextVar[AttemptObserver | None] = ContextVar("attempt_observer", default=None)


# Context variable for storing MCP metadata
_mcp_metadata_var: ContextVar[dict[str, Any] | None] = ContextVar("mcp_metadata", default=None)


class FastAgentLLM(ContextDependent, FastAgentLLMProtocol, Generic[MessageParamT, MessageT]):
    # Common parameter names used across providers
    PARAM_MESSAGES = "messages"
    PARAM_MODEL = "model"
    PARAM_MAX_TOKENS = "max_tokens"
    PARAM_SYSTEM_PROMPT = "system_prompt"
    PARAM_STOP_SEQUENCES = "stop_sequences"
    PARAM_PARALLEL_TOOL_CALLS = "parallel_tool_calls"
    PARAM_METADATA = "metadata"
    PARAM_USE_HISTORY = "use_history"
    PARAM_MAX_ITERATIONS = "max_iterations"
    PARAM_TEMPLATE_VARS = "template_vars"
    PARAM_MCP_METADATA = "mcp_metadata"
    PARAM_TOOL_HANDLER = "tool_execution_handler"
    PARAM_LOOP_PROGRESS = "emit_loop_progress"
    PARAM_TOOL_RESULT_MODE = "tool_result_mode"
    PARAM_BATCH_CONTEXT = "batch_context"
    PARAM_STREAMING_TIMEOUT = "streaming_timeout"
    PARAM_SERVICE_TIER = "service_tier"
    PARAM_STRUCTURED_SCHEMA = "structured_schema"
    PARAM_STRUCTURED_TOOL_POLICY = "structured_tool_policy"
    PARAM_SAMPLING_TOOL_CHOICE = "sampling_tool_choice"
    PARAM_MCP_TOOLS = "tools"
    PARAM_MCP_TOOL_CHOICE = "tool_choice"

    # The transport must observe raw deltas and own the replay boundary.
    _supports_repetition_guard: ClassVar[bool] = False

    # Base set of fields that should always be excluded
    BASE_EXCLUDE_FIELDS: ClassVar[set[str]] = {
        "repetition_guard",
        PARAM_METADATA,
        PARAM_TOOL_HANDLER,
        PARAM_LOOP_PROGRESS,
        PARAM_TOOL_RESULT_MODE,
        PARAM_BATCH_CONTEXT,
        PARAM_STREAMING_TIMEOUT,
        PARAM_SERVICE_TIER,
        PARAM_STRUCTURED_SCHEMA,
        PARAM_STRUCTURED_TOOL_POLICY,
        PARAM_SAMPLING_TOOL_CHOICE,
        PARAM_MCP_TOOLS,
        PARAM_MCP_TOOL_CHOICE,
    }

    """
    Implementation of the Llm Protocol - intended be subclassed for Provider
    or behaviour specific reasons. Contains convenience and template methods.
    """

    def __init__(
        self,
        provider: Provider,
        instruction: str | None = None,
        name: str | None = None,
        request_params: RequestParams | None = None,
        context: "Context | None" = None,
        model: str | None = None,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        """

        Args:
            provider: LLM API Provider
            instruction: System prompt for the LLM
            name: Name for the LLM (usually attached Agent name)
            request_params: RequestParams to configure LLM behaviour
            context: Application context
            model: Optional model name override
            **kwargs: Additional provider-specific parameters
        """
        # Extract request_params before super() call
        self._init_request_params = request_params
        self._resolved_model_spec = kwargs.pop("resolved_model_spec", None)
        self._init_base_url = kwargs.pop("base_url", None)
        self.run_model_base_url = kwargs.pop("run_model_base_url", None)
        self._init_default_headers = self._normalize_default_headers(
            kwargs.pop("default_headers", None)
        )
        # Pop long_context before passing kwargs to ContextDependent;
        # subclasses (e.g. AnthropicLLM) may pop it first for their own handling.
        long_context_requested = kwargs.pop("long_context", False)
        self._compaction_mode: CompactionMode | None = kwargs.pop("compaction", None)
        self._compact_at: CompactAt | None = kwargs.pop("compact_at", None)
        self._explicit_context_window: int | None = kwargs.pop("context_window", None)
        super().__init__(context=context, **kwargs)
        self.logger = get_logger(__name__)
        self.executor = self.context.executor
        self.name: str = name or "fast-agent"
        self.instruction = instruction
        self._provider = provider
        # memory contains provider specific API types.
        self.history: Memory[MessageParamT] = SimpleMemory[MessageParamT]()
        self._structured_tool_defer_info_logged = False

        # Initialize the display component
        from fast_agent.ui.console_display import ConsoleDisplay

        self.display = ConsoleDisplay(config=self.context.config)

        # Some providers may resolve model metadata during default param initialization
        # and require API key access in that path.
        self._init_api_key = api_key

        self.default_request_params = self._build_default_request_params(model, kwargs)
        self._model_name: str | None = self.default_request_params.model
        self._ensure_resolved_model_spec(provider)

        # Set by providers when a streaming attempt fails part-way through, so
        # retry telemetry can report how far the stream got (provider-neutral).
        self._stream_failure_events_received: int | None = None
        # Trial-local (call, attempt, max_attempts) for the attempt currently running under
        # _execute_with_retry, so per-attempt stream logs can be told apart from retries.
        self._stream_call_sequence = 0
        self._stream_attempt: tuple[int, int, int] | None = None
        # Where the current call's retries resume (for retries a provider makes itself).
        self._retry_boundary = retry_boundary(None)
        # Timing of the most recent successful stream, attached to provider diagnostics.
        self._last_stream_timing: dict[str, int | float | bool | None] | None = None

        # Reasoning effort configuration (provider-neutral)
        self._reasoning_effort: ReasoningEffortSetting | None = None
        self._reasoning_effort_spec: ReasoningEffortSpec | None = (
            self._resolved_model_spec.reasoning_effort_spec
        )

        # Text verbosity configuration (provider-neutral)
        self._text_verbosity: TextVerbosityLevel | None = None
        self._text_verbosity_spec: TextVerbositySpec | None = (
            self._resolved_model_spec.text_verbosity_spec
        )

        # Context window override — set by ?context_window=, explicit extended-context
        # opt-ins, or lazy runtime /models discovery. Defaults to None (use ModelDatabase).
        if (
            self._explicit_context_window is None
            and self._resolved_model_spec.model_config.context_window is not None
        ):
            self._explicit_context_window = self._resolved_model_spec.model_config.context_window
        self._context_window_override: int | None = self._explicit_context_window

        # Warn if long_context was requested but this provider didn't handle it
        if long_context_requested and self._context_window_override is None:
            self.logger.warning(
                f"Long context (context=1m) is not supported for provider "
                f"'{provider.value}'. Ignoring."
            )

        self.verb: str | ProgressAction | None = kwargs.get("verb")

        self._initialize_usage_tracking()
        self._stream_listeners: set[Callable[[StreamChunk], None]] = set()
        self._tool_stream_listeners: set[Callable[[str, dict[str, Any] | None], None]] = set()
        # Set while a keep-warm request runs: its reply is not part of the conversation.
        self._stream_listeners_muted = False
        self.retry_count = self._resolve_retry_count()
        self.retry_backoff_seconds: float = 10.0
        self._retry_jitter: Callable[[float, float], float] = random.uniform
        self._provider_managed_mcp_state = ProviderManagedMCPState()

    @staticmethod
    def _normalize_default_headers(raw_default_headers: Any) -> dict[str, str] | None:
        if raw_default_headers is None:
            return None
        if not isinstance(raw_default_headers, Mapping):
            raise TypeError("default_headers must be a mapping[str, str] when provided")

        normalized_headers: dict[str, str] = {}
        for key, value in raw_default_headers.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("default_headers must contain only string keys and values")
            normalized_headers[key] = value
        return normalized_headers

    def _build_default_request_params(
        self,
        model: str | None,
        kwargs: dict[str, Any],
    ) -> RequestParams:
        model_kwargs = kwargs.copy()
        if model:
            model_kwargs["model"] = model

        default_params = self._initialize_default_params(model_kwargs)
        if self._init_request_params is None:
            return default_params
        return self._merge_request_params(default_params, self._init_request_params)

    def _ensure_resolved_model_spec(self, provider: Provider) -> None:
        from fast_agent.llm.model_factory import ModelConfig
        from fast_agent.llm.resolved_model import ResolvedModelSpec, resolve_base_model_params

        spec = self._resolved_model_spec
        if spec is not None:
            if not spec.wire_model_name and self._model_name:
                # Provider-only selections ("moonshot", "hf") pick their model here;
                # hydrate its catalog metadata while keeping the selection's overrides.
                self._resolved_model_spec = replace(
                    spec,
                    wire_model_name=self._model_name,
                    model_params=spec.model_params
                    or resolve_base_model_params(provider=provider, model_name=self._model_name),
                )
            return

        fallback_model_name = self._model_name or ""
        fallback_model_config = ModelConfig(
            provider=provider,
            model_name=fallback_model_name,
        )
        self._resolved_model_spec = ResolvedModelSpec(
            raw_input=fallback_model_name,
            selected_model_name=fallback_model_name,
            source="direct",
            model_config=fallback_model_config,
            provider=provider,
            wire_model_name=fallback_model_name,
            model_params=resolve_base_model_params(
                provider=provider,
                model_name=fallback_model_name,
            )
            if fallback_model_name
            else None,
        )

    def _initialize_usage_tracking(self) -> None:
        self._usage_accumulator = UsageAccumulator()
        effective_context_window = self._context_window_override
        if effective_context_window is None and self._resolved_model_matches(self._model_name):
            effective_context_window = self._resolved_model_spec.context_window
        if effective_context_window is not None:
            self._usage_accumulator.set_context_window_size(effective_context_window)

    def _resolved_model_matches(self, model_name: str | None) -> bool:
        if not model_name:
            return False

        resolved_wire = self._resolved_model_spec.wire_model_name
        candidate_model = model_name
        overlay = self._resolved_model_spec.overlay
        if self.provider == Provider.HUGGINGFACE and not (
            overlay is not None and overlay.preserve_wire_model_name
        ):
            if ":" in resolved_wire:
                resolved_wire = resolved_wire.rsplit(":", 1)[0]
            if ":" in candidate_model:
                candidate_model = candidate_model.rsplit(":", 1)[0]

        resolved_key = ModelDatabase.normalize_model_name(resolved_wire)
        model_key = ModelDatabase.normalize_model_name(candidate_model)
        return bool(resolved_key and model_key and resolved_key == model_key)

    def _get_model_params(self, model_name: str | None) -> ModelParameters | None:
        if not model_name:
            return None

        resolved_params = self._resolved_model_spec.model_params
        if resolved_params is not None and self._resolved_model_matches(model_name):
            return resolved_params

        return ModelDatabase.get_request_model_params(model_name, request_provider=self.provider)

    def _get_model_reasoning(self, model_name: str | None) -> str | None:
        params = self._get_model_params(model_name)
        return params.reasoning if params is not None else None

    def _get_model_reasoning_effort_spec(
        self, model_name: str | None
    ) -> ReasoningEffortSpec | None:
        params = self._get_model_params(model_name)
        return params.reasoning_effort_spec if params is not None else None

    def _get_model_json_mode(self, model_name: str | None) -> str | None:
        params = self._get_model_params(model_name)
        return params.json_mode if params is not None else None

    def _get_model_structured_tool_policy(
        self, model_name: str | None
    ) -> Literal["always", "defer", "no_tools"] | None:
        params = self._get_model_params(model_name)
        return params.structured_tool_policy if params is not None else None

    def _default_structured_tool_policy(
        self, model_name: str | None
    ) -> Literal["always", "defer", "no_tools"]:
        del model_name
        return "always"

    def _resolve_structured_tool_policy(
        self,
        request_params: RequestParams,
    ) -> Literal["always", "defer", "no_tools"]:
        policy = request_params.structured_tool_policy
        if policy != "auto":
            return policy

        model_name = request_params.model or self.default_request_params.model or self._model_name
        model_policy = self._get_model_structured_tool_policy(model_name)
        if model_policy is not None:
            return model_policy
        return self._default_structured_tool_policy(model_name)

    def resolve_structured_tool_policy(
        self,
        request_params: RequestParams,
    ) -> Literal["always", "defer", "no_tools"]:
        return self._resolve_structured_tool_policy(request_params)

    def resolve_managed_process_poll_folding(
        self,
        request_params: RequestParams,
    ) -> bool:
        model_name = request_params.model or self.default_request_params.model or self._model_name
        params = self._get_model_params(model_name)
        return params is not None and params.managed_process_poll_folding is True

    def _should_defer_structured_schema_for_tools(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams,
        tools: list[Tool] | None,
    ) -> bool:
        return self._should_suppress_structured_schema_for_tools(messages, request_params, tools)

    def _has_tool_results(self, messages: list[PromptMessageExtended]) -> bool:
        return any(message.tool_results for message in messages)

    def _has_structured_intent(self, request_params: RequestParams) -> bool:
        return (
            request_params.structured_schema is not None
            or request_params.response_format is not None
        )

    def _should_suppress_structured_schema_for_tools(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams,
        tools: list[Tool] | None,
    ) -> bool:
        return (
            request_params.structured_schema is not None
            and bool(tools)
            and self._resolve_structured_tool_policy(request_params) == "defer"
            and not self._has_tool_results(messages)
        )

    def _should_suppress_tools_for_structured_final(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams,
        tools: list[Tool] | None,
    ) -> bool:
        return (
            self._has_structured_intent(request_params)
            and bool(tools)
            and (
                self._resolve_structured_tool_policy(request_params) == "no_tools"
                or (
                    self._resolve_structured_tool_policy(request_params) == "defer"
                    and self._has_tool_results(messages)
                )
            )
        )

    def _get_model_context_window(self, model_name: str | None) -> int | None:
        params = self._get_model_params(model_name)
        return params.context_window if params is not None else None

    def _get_model_long_context_window(self, model_name: str | None) -> int | None:
        params = self._get_model_params(model_name)
        return params.long_context_window if params is not None else None

    def _get_model_stream_mode(self, model_name: str | None) -> Literal["openai", "manual"]:
        params = self._get_model_params(model_name)
        return params.stream_mode if params is not None else "openai"

    def _get_model_response_transports(
        self,
        model_name: str | None,
    ) -> tuple[Literal["sse", "websocket"], ...] | None:
        params = self._get_model_params(model_name)
        return params.response_transports if params is not None else None

    def _get_model_response_websocket_providers(
        self,
        model_name: str | None,
    ) -> tuple[Provider, ...] | None:
        params = self._get_model_params(model_name)
        return params.response_websocket_providers if params is not None else None

    def _get_model_response_service_tiers(
        self,
        model_name: str | None,
    ) -> tuple[Literal["fast", "flex", "ultrafast"], ...] | None:
        params = self._get_model_params(model_name)
        return params.response_service_tiers if params is not None else None

    def _supports_codex_responses_lite(self, model_name: str | None) -> bool:
        params = self._get_model_params(model_name)
        return params.codex_responses_lite if params is not None else False

    def _get_model_anthropic_web_search_version(self, model_name: str | None) -> str | None:
        params = self._get_model_params(model_name)
        return params.anthropic_web_search_version if params is not None else None

    def _get_model_anthropic_web_fetch_version(self, model_name: str | None) -> str | None:
        params = self._get_model_params(model_name)
        return params.anthropic_web_fetch_version if params is not None else None

    def _get_model_anthropic_required_betas(self, model_name: str | None) -> tuple[str, ...] | None:
        params = self._get_model_params(model_name)
        return params.anthropic_required_betas if params is not None else None

    def _get_model_anthropic_task_budget_supported(self, model_name: str | None) -> bool:
        params = self._get_model_params(model_name)
        return bool(params.anthropic_task_budget_supported) if params is not None else False

    def _get_model_anthropic_thinking_field_required(self, model_name: str | None) -> bool:
        params = self._get_model_params(model_name)
        return params.anthropic_thinking_field_required if params is not None else True

    def _get_model_anthropic_thinking_display_supported(self, model_name: str | None) -> bool:
        params = self._get_model_params(model_name)
        return bool(params.anthropic_thinking_display_supported) if params is not None else False

    def _get_model_anthropic_thinking_prefix_binding(self, model_name: str | None) -> bool:
        params = self._get_model_params(model_name)
        return bool(params.anthropic_thinking_prefix_binding) if params is not None else False

    def _get_model_anthropic_thinking_disable_supported(self, model_name: str | None) -> bool:
        params = self._get_model_params(model_name)
        return bool(params.anthropic_thinking_disable_supported) if params is not None else False

    def set_reasoning_effort(self, setting: ReasoningEffortSetting | None) -> None:
        if (
            setting
            and setting.value == "persistent"
            and (
                self.provider not in {Provider.RESPONSES, Provider.CODEX_RESPONSES}
                or not self._reasoning_effort_spec
            )
        ):
            raise ValueError(PERSISTENT_REQUIREMENT)
        if setting is None:
            self._reasoning_effort = None
            return

        if self._reasoning_effort_spec:
            self._reasoning_effort = validate_reasoning_setting(
                setting, self._reasoning_effort_spec
            )
        else:
            self._reasoning_effort = setting

    @property
    def reasoning_effort(self) -> ReasoningEffortSetting | None:
        return self._reasoning_effort

    @property
    def reasoning_effort_spec(self) -> ReasoningEffortSpec | None:
        return self._reasoning_effort_spec

    def set_text_verbosity(self, value: TextVerbosityLevel | None) -> None:
        if value is None:
            self._text_verbosity = None
            return

        self._text_verbosity = validate_text_verbosity(value, self._text_verbosity_spec)

    @property
    def text_verbosity(self) -> TextVerbosityLevel | None:
        return self._text_verbosity

    @property
    def text_verbosity_spec(self) -> TextVerbositySpec | None:
        return self._text_verbosity_spec

    @property
    def web_search_supported(self) -> bool:
        """Whether provider-side web search is supported by this model/provider."""
        return False

    @property
    def web_search_enabled(self) -> bool:
        """Whether provider-side web search is enabled for this LLM instance."""
        return False

    def set_web_search_enabled(self, value: bool | None) -> None:
        if value is not None and not self.web_search_supported:
            raise ValueError("Current model does not support web search configuration.")

    @property
    def x_search_supported(self) -> bool:
        """Whether provider-side X Search is supported by this model/provider."""
        return False

    @property
    def x_search_enabled(self) -> bool:
        """Whether provider-side X Search is enabled for this LLM instance."""
        return False

    def set_x_search_enabled(self, value: bool | None) -> None:
        if value is not None and not self.x_search_supported:
            raise ValueError("Current model does not support X Search configuration.")

    @property
    def web_fetch_supported(self) -> bool:
        """Whether provider-side web fetch is supported by this model/provider."""
        return False

    @property
    def web_fetch_enabled(self) -> bool:
        """Whether provider-side web fetch is enabled for this LLM instance."""
        return False

    def set_web_fetch_enabled(self, value: bool | None) -> None:
        if value is not None and not self.web_fetch_supported:
            raise ValueError("Current model does not support web fetch configuration.")

    @property
    def task_budget_supported(self) -> bool:
        """Whether provider-side task_budget selection is supported."""
        return False

    @property
    def task_budget_tokens(self) -> int | None:
        """Current provider-side task_budget selection for this LLM instance."""
        return None

    def set_task_budget_tokens(self, value: int | None) -> None:
        if value is not None and not self.task_budget_supported:
            raise ValueError("Current model does not support task budget configuration.")

    @property
    def service_tier_supported(self) -> bool:
        """Whether provider-side service tier selection is supported."""
        return False

    @property
    def available_service_tiers(self) -> tuple[Literal["fast", "flex", "ultrafast"], ...]:
        """Ordered provider-side service tier options available to this LLM instance."""
        return ()

    @property
    def service_tier(self) -> Literal["fast", "flex", "ultrafast"] | None:
        """Current provider-side service tier selection for this LLM instance."""
        return None

    def set_service_tier(self, value: Literal["fast", "flex", "ultrafast"] | None) -> None:
        if value is not None and not self.service_tier_supported:
            raise ValueError("Current model does not support service tier configuration.")

    @property
    def compaction_support(self) -> CompactionSupport:
        """How this LLM can compact history; providers override for native compaction."""
        return CompactionSupport.CLIENT

    @property
    def compact_at_override(self) -> CompactAt | None:
        """The model string's ``compact_at``, which wins over ``compaction.threshold``."""
        return self._compact_at

    @property
    def default_compact_at(self) -> CompactAt | None:
        """The model's auto-compaction trigger, used when config leaves it unset."""
        params = self._get_model_params(self.default_request_params.model or self._model_name)
        tokens = params.compaction_trigger_tokens if params is not None else None
        return CompactAt(tokens=tokens) if tokens is not None else None

    @property
    def compaction_mode(self) -> CompactionMode | None:
        """The model string's ``compaction=`` override, if any."""
        return self._compaction_mode

    async def native_compaction(self, messages: list[PromptMessageExtended]) -> NativeCompaction:
        """Compact ``messages`` into a provider checkpoint (``ON_DEMAND`` providers only)."""
        del messages
        raise NotImplementedError(f"{type(self).__name__} has no provider-native compaction")

    def _get_provider_config(self) -> Any | None:
        """Return provider-specific config section when available."""
        return get_provider_config(
            context_config=getattr(self.context, "config", None),
            provider_value=getattr(self.provider, "value", None),
            config_section=getattr(self, "config_section", None),
            fallback_sections=self._provider_config_fallback_sections(),
        )

    def _provider_config_fallback_sections(self) -> tuple[str, ...]:
        return ()

    def _resolve_config_default_model(self) -> str | None:
        """Resolve optional provider-level default model from config."""
        return resolve_config_default_model(
            context_config=getattr(self.context, "config", None),
            provider_value=getattr(self.provider, "value", None),
            config_section=getattr(self, "config_section", None),
            fallback_sections=self._provider_config_fallback_sections(),
        )

    @staticmethod
    def _normalize_model_name(value: str | None) -> str | None:
        return normalize_model_name(value)

    def _resolve_model_references(self, value: str) -> str:
        return resolve_model_references(context=self.context, value=value)

    def _resolve_default_model_name(
        self,
        requested_model: str | None,
        provider_default: str | None,
    ) -> str | None:
        """Resolve model name using explicit value, then provider config, then fallback."""
        normalized_requested = self._normalize_model_name(requested_model)
        if normalized_requested:
            return self._resolve_model_references(normalized_requested)

        config_default = self._resolve_config_default_model()
        if config_default:
            return self._resolve_model_references(config_default)

        normalized_fallback = self._normalize_model_name(provider_default)
        if not normalized_fallback:
            return None

        return self._resolve_model_references(normalized_fallback)

    def _initialize_default_params_with_model_fallback(
        self,
        kwargs: dict[str, Any],
        provider_default: str | None,
    ) -> RequestParams:
        """Initialize params via shared model resolution precedence."""
        chosen_model = self._resolve_default_model_name(kwargs.get("model"), provider_default)
        resolved_kwargs = dict(kwargs)
        if chosen_model is not None:
            resolved_kwargs["model"] = chosen_model

        base_params = self._initialize_base_default_params(resolved_kwargs)
        base_params.model = chosen_model
        return base_params

    def _initialize_default_params(self, kwargs: dict[str, Any]) -> RequestParams:
        """Initialize default parameters for the LLM.
        Should be overridden by provider implementations to set provider-specific defaults."""
        return self._initialize_base_default_params(kwargs)

    def _initialize_base_default_params(self, kwargs: dict[str, Any]) -> RequestParams:
        """Provider-agnostic default request params."""
        return initialize_base_default_params(
            instruction=self.instruction,
            kwargs=kwargs,
            provider=self._provider,
            resolved_model_spec=self._resolved_model_spec,
        )

    _provider_tls_trust_env = True

    @cached_property
    def _provider_ssl_context(self) -> SSLContext:
        """One verified trust decision per provider, shared by HTTPS and WSS."""
        from fast_agent.llm.provider.tls_trust import resolve_provider_tls

        config = self.context.config
        trust = resolve_provider_tls(
            config.provider_tls_trust if config else "auto", trust_env=self._provider_tls_trust_env
        )
        if trust.fallback:
            self.logger.warning(
                "No Linux system CA store found; using certifi for verified provider TLS.",
                data={"source": trust.source},
            )
        return trust.context

    def _provider_http_options(self, base_url: str | None) -> dict[str, Any]:
        if base_url and base_url.lower().startswith("http://"):
            # Local HTTP needs no roots. Don't redirect to HTTPS with implicit trust.
            return {"follow_redirects": False}
        return {"verify": self._provider_ssl_context}

    @property
    def _classify_provider_tls_errors(self) -> bool:
        """Whether this transport uses the provider TLS error policy."""
        return False

    async def _execute_with_retry(
        self,
        func: Callable[..., Awaitable[Any]],
        *args: Any,
        on_final_error: Callable[[Exception], Awaitable[Any] | Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        Executes a function with robust retry logic for transient API errors.
        """
        # A caller may start a request while handling an unrelated TLS error.
        outer_context = sys.exception()
        retries = max(0, int(self.retry_count))
        last_error = None
        retry_records: list[ProviderRetry] = []
        boundary = retry_boundary(args[0] if args else None)
        self._retry_boundary = boundary
        self._stream_call_sequence += 1

        for attempt in range(retries + 1):
            self._stream_failure_events_received = None
            self._last_stream_timing = None
            self._stream_attempt = (self._stream_call_sequence, attempt + 1, retries + 1)
            try:
                result = await func(*args, **kwargs)
            except RepetitionError:
                # The provider already rolled back and sealed the interrupted attempt.
                raise
            except Exception as e:
                if self._classify_provider_tls_errors and (
                    tls_error := normalize_provider_tls_error(e, outer_context=outer_context)
                ):
                    last_error = tls_error
                    break  # Certificate rejection and trust setup failures are not transient.
                # A policy refusal is a terminal response, including when the SDK
                # represents it as a generic fatal BadRequestError.
                if provider_policy_code(e):
                    last_error = e
                    break
                if self._is_fatal_retry_error(
                    e,
                    provider=getattr(self, "provider", None),
                    stream_events_received=self._stream_failure_events_received,
                ):
                    # The caller can retry an overflow after compaction. Other fatal
                    # errors should leave any useful partial output visible.
                    if is_context_length_overflow_error(e):
                        self._notify_stream_listeners(StreamChunk(event="rollback"))
                    raise

                last_error = e
                if self._is_request_too_large(e):
                    break  # resending the same request can't help; report it once
                if attempt < retries:
                    request = self.usage_accumulator.current_request()
                    if request and request.guard and request.guard.prevent_transport_retry:
                        # Do not rebuild a replacement or switch its transport after failure.
                        break
                    self._notify_stream_listeners(StreamChunk(event="rollback"))
                    wait_seconds = self._retry_wait_seconds(attempt)
                    retry_records.append(
                        provider_retry(
                            e,
                            attempt=attempt + 1,
                            max_attempts=retries + 1,
                            wait_seconds=wait_seconds,
                            boundary=boundary,
                            stream_events_received=self._stream_failure_events_received,
                        )
                    )
                    request = self._close_failed_attempt(e)
                    await self._wait_before_retry(
                        e, attempt=attempt, retries=retries, wait_time=wait_seconds
                    )
                    if request:
                        # Admission is not provider work. Never classify or retry its errors.
                        if observer := attempt_observer.get():
                            await observer.before_attempt(request.source)
                        request.begin_attempt(cause="transport_retry")
            else:
                self._notify_stream_listeners(StreamChunk(event="commit"))
                self._append_retry_telemetry(result, retry_records)
                return result

        if last_error:
            self._notify_stream_listeners(StreamChunk(event="rollback"))
            if request := self.usage_accumulator.current_request():
                request.failure = last_error
            result = await self._handle_exhausted_retries(last_error, on_final_error)
            self._append_retry_telemetry(result, retry_records)
            return result

        # This line satisfies Pylance that we never implicitly return None
        raise RuntimeError("Retry loop finished without success or exception")

    def _empty_completion_retry(
        self, diagnostics: EmptyCompletionDiagnostics | None = None
    ) -> ProviderRetry:
        """Telemetry for a provider asking once more after an empty completion."""
        return provider_retry(
            EmptyCompletionError((diagnostics,) if diagnostics is not None else ()),
            attempt=1,
            max_attempts=2,
            wait_seconds=0.0,
            boundary=self._retry_boundary,
        )

    def _record_stream_failure(self, timing: StreamTiming) -> None:
        """Record how far a failed provider stream got, for retry telemetry."""
        self._stream_failure_events_received = timing.events_received

    def _record_stream_outcome(
        self,
        timing: StreamTiming | None,
        *,
        error: BaseException | None,
        model: str,
        timeout_seconds: float | None,
        **data: Any,
    ) -> None:
        """Persist one streaming attempt's timing.

        Failures (including the last attempt when retries exhaust) are logged with
        trial-local call/attempt identifiers. ``timing`` is ``None`` when the stream
        never started, which distinguishes start failures from idle established streams.
        Successful timing is kept for the provider diagnostics channel.
        """
        established = timing is not None
        timing = timing or StreamTiming(0, None, None, 0, None)
        tls_error = (
            normalize_provider_tls_error(error)
            if error is not None and self._classify_provider_tls_errors
            else None
        )
        timed_out = tls_error is None and isinstance(
            error, StreamIdleTimeoutError if established else TimeoutError
        )
        payload = stream_timing_payload(timing, timed_out=timed_out)
        call, attempt, max_attempts = self._stream_attempt or (0, 1, 1)
        outcome = {
            "phase": "stream" if established else "start",
            "timeout_seconds": timeout_seconds,
            "call": call,
            "attempt": attempt,
            "max_attempts": max_attempts,
            "stream_timing": payload,
        }
        data = {"model": model, **outcome, **data} if tls_error is None else outcome
        if error is not None:
            if established:
                self._record_stream_failure(timing)
            data["error_type"] = type(tls_error or error).__name__
            if tls_error is not None:
                data["category"] = tls_error.category
                data["remediation"] = PROVIDER_TLS_REMEDIATION[tls_error.category]
            self.logger.error("Provider stream attempt failed", data=data)
            return
        self._last_stream_timing = payload
        if timing.inter_event_waits_over_threshold:
            self.logger.warning("Provider stream observed extended inter-event gap", data=data)

    @staticmethod
    def _append_retry_telemetry(result: Any, retries: list[ProviderRetry]) -> None:
        if not retries:
            return
        if isinstance(result, PromptMessageExtended):
            append_retry_channel(result, retries)
            return
        if isinstance(result, tuple):
            for item in reversed(result):
                if isinstance(item, PromptMessageExtended):
                    append_retry_channel(item, retries)
                    return

    @staticmethod
    def _is_request_too_large(error: Exception) -> bool:
        """HTTP 413: the provider refused the request body as too large.

        The same request fails the same way, so it isn't retried, but unlike a fatal
        error it still ends in the provider's normal error response.
        """
        from fast_agent.llm.provider.openai.responses_websocket import ResponsesWebSocketError

        if isinstance(error, ResponsesWebSocketError):
            return error.status_code == 413
        exception_module_roots = {
            exception_type.__module__.partition(".")[0] for exception_type in type(error).__mro__
        }
        if "anthropic" in exception_module_roots:
            from anthropic import APIStatusError as AnthropicAPIStatusError

            return isinstance(error, AnthropicAPIStatusError) and error.status_code == 413
        if "openai" in exception_module_roots:
            from openai import APIStatusError as OpenAIAPIStatusError

            return isinstance(error, OpenAIAPIStatusError) and error.status_code == 413
        return False

    @staticmethod
    def _classify_client_http_status(
        status: int,
        *,
        provider: Provider | None = None,
        stream_events_received: int | None = None,
    ) -> bool | None:
        if status == 413:
            return False
        if status == 404:
            if provider == Provider.GENERIC and not (
                stream_events_received is not None and stream_events_received > 0
            ):
                return False
            return True
        if 400 <= status < 500:
            return status not in _RETRYABLE_CLIENT_ERROR_STATUSES
        return None

    @staticmethod
    def _is_fatal_retry_error(
        error: Exception,
        *,
        provider: Provider | None = None,
        stream_events_received: int | None = None,
    ) -> bool:
        if isinstance(
            error, (KeyboardInterrupt, AgentConfigError, ModelConfigError, ServerConfigError)
        ):
            return True

        if is_context_length_overflow_error(error):
            return True

        # Deferred: this module must stay importable without the OpenAI/WebSocket SDKs.
        from fast_agent.llm.provider.openai.responses_websocket import ResponsesWebSocketError

        if isinstance(error, ResponsesWebSocketError):
            if (
                error.error_code
                and casefold_text(error.error_code) in _NON_RETRYABLE_REQUEST_ERROR_CODES
            ):
                return True
            if error.status is not None:
                classified = FastAgentLLM._classify_client_http_status(
                    error.status,
                    provider=provider,
                    stream_events_received=stream_events_received,
                )
                if classified is True:
                    return True

        exception_module_roots = {
            exception_type.__module__.partition(".")[0] for exception_type in type(error).__mro__
        }
        if "anthropic" in exception_module_roots:
            from anthropic import APIStatusError as AnthropicAPIStatusError
            from anthropic import BadRequestError as AnthropicBadRequestError

            if isinstance(error, AnthropicBadRequestError):
                return True
            if isinstance(error, AnthropicAPIStatusError):
                classified = FastAgentLLM._classify_client_http_status(
                    error.status_code,
                    provider=provider,
                    stream_events_received=stream_events_received,
                )
                if classified is True:
                    return True

        if "openai" in exception_module_roots:
            from openai import APIError as OpenAIAPIError
            from openai import APIStatusError as OpenAIAPIStatusError
            from openai import BadRequestError as OpenAIBadRequestError

            if isinstance(error, OpenAIBadRequestError):
                return True
            if isinstance(error, OpenAIAPIError) and isinstance(error.code, str):
                code = casefold_text(error.code)
                if code in _NON_RETRYABLE_REQUEST_ERROR_CODES:
                    return True
            if isinstance(error, OpenAIAPIStatusError):
                classified = FastAgentLLM._classify_client_http_status(
                    error.status_code,
                    provider=provider,
                    stream_events_received=stream_events_received,
                )
                if classified is True:
                    return True

        status_code = getattr(error, "status_code", None)
        if not isinstance(status_code, int):
            response = getattr(error, "response", None)
            status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int):
            classified = FastAgentLLM._classify_client_http_status(
                status_code,
                provider=provider,
                stream_events_received=stream_events_received,
            )
            if classified is True:
                return True

        message = casefold_text(str(error))
        if any(code in message for code in _NON_RETRYABLE_CONTEXT_ERROR_CODES):
            return True
        if not isinstance(error, ProviderKeyError):
            return False

        return not any(term in message for term in _RETRYABLE_PROVIDER_KEY_ERROR_TERMS)

    async def _wait_before_retry(
        self,
        error: Exception,
        *,
        attempt: int,
        retries: int,
        wait_time: float | None = None,
    ) -> None:
        if wait_time is None:
            wait_time = self._retry_wait_seconds(attempt)
        is_protected = protect_provider_error_details.get()
        if not is_protected:
            self._log_retry_webdebug(error, attempt=attempt, retries=retries)
        detail = type(error).__name__ if is_protected else str(error)
        if getattr(self.display, "manages_terminal_viewport", False):
            err_preview = " ".join(detail.split())[:240]
            self.display.show_status_message(
                Text(
                    f"▲ Provider error: {err_preview} — retrying in {wait_time:g}s (attempt {attempt + 1}/{retries + 1})",
                    style="yellow",
                )
            )
        else:
            with self._paused_progress_display():
                error_console.print(f"\n[yellow]▲ Provider Error: {detail[:300]}...[/yellow]")
                error_console.print(
                    f"[dim]⟳ Retrying in {wait_time:g}s... (Attempt {attempt + 1}/{retries + 1})[/dim]"
                )

        await asyncio.sleep(wait_time)

    def _retry_wait_seconds(self, attempt: int) -> float:
        base = self.retry_backoff_seconds
        if base <= 0:
            return 0.0
        exponential = base * (2**attempt)
        return round(exponential * self._retry_jitter(0.75, 1.25), 3)

    @staticmethod
    def _log_retry_webdebug(error: Exception, *, attempt: int, retries: int) -> None:
        if not os.environ.get("FAST_AGENT_WEBDEBUG"):
            return

        print(
            "[webdebug] provider call failed "
            f"attempt={attempt + 1}/{retries + 1} "
            f"error_type={type(error).__name__}",
            file=sys.stderr,
        )
        traceback.print_exception(type(error), error, error.__traceback__)

    @staticmethod
    def _paused_progress_display() -> Any:
        try:
            from fast_agent.ui.progress_display import progress_display
        except ImportError:
            return nullcontext()
        return progress_display.paused()

    async def _handle_exhausted_retries(
        self,
        last_error: Exception,
        on_final_error: Callable[[Exception], Awaitable[Any] | Any] | None,
    ) -> Any:
        if (
            protect_provider_error_details.get()
            and getattr(last_error, "status_code", None) is not None
            and not provider_policy_code(last_error)
        ):
            # Let the remote transport issue a sanitized, actionable request error.
            raise last_error
        handler = on_final_error or self._handle_retry_failure
        handled = handler(last_error)
        if inspect.isawaitable(handled):
            handled = await handled
        if handled is not None:
            return handled
        raise last_error

    def _handle_retry_failure(self, error: Exception) -> Any | None:
        """
        Optional hook for providers to convert an exhausted retry into a user-facing response.

        Return a non-None value to short-circuit raising the final exception.
        """
        return None

    def _resolve_retry_count(self) -> int:
        """Resolve retries from config first, then env, defaulting to 2."""
        config_retries = None
        try:
            config_retries = getattr(self.context.config, "llm_retries", None)
        except Exception:
            config_retries = None

        if config_retries is not None:
            try:
                return int(config_retries)
            except (TypeError, ValueError):
                pass

        env_retries = os.getenv("FAST_AGENT_RETRIES")
        if env_retries is not None:
            try:
                return int(env_retries)
            except (TypeError, ValueError):
                pass

        return 2

    async def generate(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> PromptMessageExtended:
        """
        Generate a completion using normalized message lists.

        This is the primary LLM interface that works directly with
        list[PromptMessageExtended] for efficient internal usage.

        Args:
            messages: List of PromptMessageExtended objects
            request_params: Optional parameters to configure the LLM request
            tools: Optional list of tools available to the LLM

        Returns:
            A PromptMessageExtended containing the Assistant response

        Raises:
            asyncio.CancelledError: If the operation is cancelled via task.cancel()
        """
        # TODO -- create a "fast-agent" control role rather than magic strings

        if not messages:
            raise ValueError("generate requires at least one message")

        if messages[-1].first_text().startswith(CONTROL_MESSAGE_SAVE_HISTORY):
            parts: list[str] = messages[-1].first_text().split(" ", 1)
            if len(parts) > 1:
                filename: str = parts[1].strip()
            else:
                from datetime import datetime

                timestamp = datetime.now().strftime("%y_%m_%d_%H_%M")
                filename = f"{timestamp}-conversation.json"
            await self._save_history(filename, messages)
            return Prompt.assistant(f"History saved to {filename}")

        final_request_params = self.get_request_params(request_params)
        prepared_messages, prepared_request_params = self._prepare_structured_request(
            messages,
            final_request_params,
            tools,
        )
        prepared_tools = tools
        suppress_final_tools = self._should_suppress_tools_for_structured_final(
            prepared_messages,
            prepared_request_params,
            tools,
        )
        if suppress_final_tools:
            prepared_tools = None
        suppress_schema = self._should_suppress_structured_schema_for_tools(
            messages,
            final_request_params,
            tools,
        )
        if suppress_schema or suppress_final_tools:
            policy = self._resolve_structured_tool_policy(final_request_params)
            model_name = (
                prepared_request_params.model
                or self.default_request_params.model
                or self._model_name
            )
            if policy == "defer" and not self._structured_tool_defer_info_logged:
                self.logger.info(
                    "Model/provider does not reliably support tools and structured output "
                    "in the same request; using two-phase structured tool flow: tools first, "
                    "schema-only final answer."
                )
                self._structured_tool_defer_info_logged = True
            self.logger.debug(
                "structured_tools_policy",
                data={
                    "model": model_name,
                    "json_mode": self._get_model_json_mode(model_name),
                    "structured_tool_policy": policy,
                    "phase": "structured_final" if suppress_final_tools else "tool_selection",
                    "suppressed_schema": suppress_schema,
                    "suppressed_tools": suppress_final_tools,
                },
            )

        if observer := attempt_observer.get():
            await observer.before_attempt(self.usage_accumulator)
        with self._model_request(
            prepared_request_params,
            prepared_messages,
            prepared_tools,
            structured=final_request_params.structured_schema is not None,
        ) as finish:
            assistant_response = await self._execute_with_retry(
                self._apply_prompt_provider_specific,
                prepared_messages,
                prepared_request_params,
                prepared_tools,
            )
            finish(assistant_response)
            return assistant_response

    @contextmanager
    def _model_request(
        self,
        params: RequestParams,
        history: list[PromptMessageExtended],
        tools: list[Tool] | None = None,
        *,
        structured: bool = False,
        warming: bool = False,
    ) -> Generator[Callable[[PromptMessageExtended], TurnUsage | None]]:
        """Own response telemetry once, including requests whose output is discarded."""
        with self.usage_accumulator.capture_request(params.model or self.model_name) as request:
            if self._supports_repetition_guard:
                policy = getattr(self.context.config, "repetition_guard", None)
                if policy and policy.enabled_for_request(params.repetition_guard):
                    request.guard = RepetitionGuard(
                        max_replacements=0 if warming else policy.max_replacements,
                        recover_reasoning_exhaustion=policy.recover_reasoning_exhaustion,
                        structured=structured
                        or params.structured_schema is not None
                        or params.response_format is not None,
                    )
            trace.model_request(
                # Native Google requests use the merged parameter directly.
                system_instructions=(
                    params.system_prompt
                    if self.provider in (Provider.GOOGLE, Provider.GOOGLE_VERTEX)
                    else self.instruction or params.system_prompt
                ),
                request_id=request.request_id,
                message_count=len(history),
                history=history,
                tool_count=len(tools or ()),
                structured=structured or params.structured_schema is not None,
                warming=warming,
            )
            # A supplied assistant message can simply be replayed. Local test
            # models also have no outgoing provider call to journal in advance.
            replay = history and history[-1].role == "assistant"
            request.begin_attempt(
                dispatch=self.provider != Provider.FAST_AGENT and (warming or not replay)
            )
            if warming:
                capture = RequestTimingCapture(start_time=time.perf_counter())
                cleanup = None
            else:
                capture, cleanup = self._start_request_timing_capture()
            token = _mcp_metadata_var.set(params.mcp_metadata)

            def finish(response: PromptMessageExtended) -> TurnUsage | None:
                request.commit_pending()
                elapsed = self._record_request_timing(response, capture, request)
                if history and response is history[-1]:
                    # Providers may simply return a supplied assistant message.
                    trace.note("model.replay")
                    return None
                turn = request.current_turn
                if turn is not None:
                    turn.tool_calls = message_tool_call_count(response)
                append_usage_channel(response, request.usage, start_index=0)
                self._record_inference(request, response, request_duration_ms=elapsed)
                if response.stop_reason == LlmStopReason.CANCELLED:
                    trace.outcome("cancelled")
                elif isinstance(request.failure, ProviderTLSError):
                    trace.outcome("error", error_code=request.failure.category)
                elif request.failure is not None or response.stop_reason in (
                    LlmStopReason.TIMEOUT,
                    LlmStopReason.ERROR,
                ):
                    trace.outcome("error")
                return turn

            try:
                yield finish
            except (Exception, asyncio.CancelledError) as error:
                if isinstance(error, RepetitionError):
                    trace.outcome("error", error_code=error.code)
                    trace.note(
                        "repetition.terminated",
                        request_id=request.request_id,
                        last_rejected_id=request.guard.last_rejected_id if request.guard else None,
                        code=error.code,
                        reason=error.reason,
                        request_duration_ms=round(
                            (time.perf_counter() - capture.start_time) * 1000, 2
                        ),
                    )
                reason = (
                    LlmStopReason.CANCELLED
                    if isinstance(error, asyncio.CancelledError)
                    else LlmStopReason.ERROR
                )
                # Cancellation during retry backoff closes no additional attempt.
                if request.response_id is not None:
                    request.failure = error
                    finish(Prompt.assistant("", stop_reason=reason))
                raise
            finally:
                _mcp_metadata_var.reset(token)
                if cleanup:
                    cleanup()

    def _observe_stream_usage(self, turn: TurnUsage, *, partial: bool = False) -> None:
        """Provider boundary: observe cumulative usage before awaiting the next frame."""
        if request := self.usage_accumulator.current_request():
            request.observe(turn, partial=partial)

    def _discard_reasoning_exhaustion(
        self,
        usage: "RequestUsage",
        *,
        requested_service_tier: Literal["fast", "flex", "ultrafast"] | None = None,
    ) -> bool:
        """Seal the completed inference before issuing the sole replacement."""
        guard = usage.guard
        assert guard is not None
        # When disabled, distinguish otherwise eligible stops from policy vetoes.
        if not guard.recover_reasoning_exhaustion:
            guard.length_recovery_skip = "recovery_disabled"
            return False
        guard.exhaustion_recovery = True
        guard.prevent_transport_retry = True
        rejected_id = usage.response_id
        guard.empty_retry_used = True
        # This was a completed inference. Keep normal attribution (including
        # reasoning effort) but do not advance context or retain raw usage.
        assert usage.pending is not None
        self._finalize_turn_usage(
            usage.pending.model_copy(update={"discarded": True, "raw_usage": None}),
            requested_service_tier=requested_service_tier,
        )
        self._record_inference(usage, Prompt.assistant(stop_reason=LlmStopReason.MAX_TOKENS))
        self._notify_stream_listeners(StreamChunk(event="rollback"))
        guard.last_rejected_id = rejected_id
        guard.generation += 1
        return True

    def _close_failed_attempt(self, error: BaseException | None) -> "RequestUsage | None":
        """Seal a failed attempt before any asynchronous cleanup or backoff."""
        request = self.usage_accumulator.current_request()
        if request and request.response_id is not None:
            request.failure = error
            request.commit_pending()
            self._record_inference(request, Prompt.assistant("", stop_reason=LlmStopReason.ERROR))
        return request

    def _record_image_fit(
        self,
        report: "ImageFitReport | None",
        *,
        wire_format: "WireImageFormat",
        trigger: str = "budget",
        previous: "ImageFitReport | None" = None,
        transmitted: "list[_ImageSlot] | None" = None,
        skipped_items: int = 0,
    ) -> None:
        """Record preparation for the current attempt, not proof of provider acceptance."""
        if not trace.enabled():
            return
        request = current_inference()
        if request is None or request.response_id is None:
            return
        losses = request.converter_image_losses
        if not (losses or (report and (report.images or report.images_after)) or previous):
            return

        from fast_agent.llm.provider.image_observations import (
            combine_image_fits,
            prepared_image_evidence,
        )
        from fast_agent.llm.provider.request_images import ImageFitReport

        if report is None:
            report = ImageFitReport()
        if previous is not None:
            report = combine_image_fits(previous, report)
        count_limit = {"max_images": report.max_images} if report.max_images is not None else {}
        summary = {
            **count_limit,
            "before": report.images,
            "after": report.images_after,
            "omitted": report.omitted,
            "resized": report.resized,
            "reencoded": report.reencoded,
            "uploaded": sum(d.get("delivery") in ("url", "file") for d in report.decisions),
        }
        if transmitted is not None:
            # A stateful websocket may send only the suffix of the fitted input.
            summary["wire"] = len(transmitted)
        evidence = prepared_image_evidence(
            report, transmitted=transmitted, skipped_items=skipped_items
        )
        if losses:
            summary["converter_image_losses"] = losses
            evidence.update(coverage="partial", converter_image_losses=losses)
        request.input_images = summary
        request.image_fit = report
        trace.note(
            "model.input_transform",
            stage="provider",
            media_version=1,
            phase="prepared",
            request_id=request.request_id,
            attempt=request.attempt,
            response_id=request.response_id,
            trigger="upload_fallback"
            if report.upload_fallback and trigger == "budget"
            else trigger,
            upload_fallback=report.upload_fallback,
            wire_format=wire_format,
            images_before=summary["before"],
            images_after=summary["after"],
            wire_images=summary.get("wire", summary["after"]),
            fit_bytes_before=report.request_bytes_before or None,
            fit_bytes_after=report.request_bytes_after or None,
            over_budget=report.over_budget,
            **evidence,
            **count_limit,
        )

    def _record_provider_retry(self, error: BaseException | None = None) -> None:
        """A provider-local replacement (e.g. a stream falling back to nonstreaming)."""
        if request := self._close_failed_attempt(error):
            request.begin_attempt(cause="provider_fallback")

    def _record_retried_completion(self, response: PromptMessageExtended) -> None:
        """Identify a completed inference before the provider requests a replacement."""
        if request := self.usage_accumulator.current_request():
            request.commit_pending()
            self._record_inference(request, response)
            request.begin_attempt(cause="empty_completion")

    @staticmethod
    def _record_inference(
        request: "RequestUsage",
        response: PromptMessageExtended,
        *,
        request_duration_ms: float | None = None,
    ) -> None:
        turns = request.usage.turns
        start = request.attempt_start
        request.attempt_start = len(turns)
        response_id, request.response_id = request.response_id, None
        clock, request.attempt_clock = request.attempt_clock, None
        if response_id is None:
            return
        if (
            request.guard
            and not request.guard.dispatched
            and isinstance(request.failure, RepetitionError)
        ):
            # Preflight veto before the first byte of a replacement went out.
            return
        if observer := attempt_observer.get():
            observer.after_attempt(request.source, response_id, turns[start:])
        if not trace.enabled():
            return
        # One native step per attempt. History still holds all turns; never
        # attribute an earlier receipt to a later (possibly unmetered) response.
        start_time = request.attempt_started_at
        attempt_timing = None
        if clock is not None and len(turns) - start <= 1:
            duration = (
                request_duration_ms
                if request.attempt == 1 and request_duration_ms is not None and not request.guard
                else round((time.perf_counter() - clock.start_time) * 1000, 2)
            )
            attempt_timing = InferenceTiming(
                duration_ms=duration,
                ttft_ms=clock.ttft_ms,
                time_to_response_ms=clock.time_to_response_ms,
            )
        for i, turn in enumerate(turns[start:-1]):
            trace.model_returned(
                Prompt.assistant(""),
                model=request.model,
                response_id=response_id,
                start_time=start_time,
                end_time=request.receipt_times[i],
                input_images=request.input_images if i == 0 else None,
                usage=turn,
            )
            # Extra usage records have no separately observed dispatch time.
            start_time = None
            response_id = f"{request.request_id}:{request.attempt}:{i + 1}"
        trace.model_returned(
            response,
            model=request.model,
            response_id=response_id,
            start_time=start_time,
            attempt_timing=attempt_timing,
            request_duration_ms=request_duration_ms,
            failure=request.failure,
            input_images=request.input_images if len(turns) - start <= 1 else None,
            usage=turns[-1] if start < len(turns) else request.pending,
            partial=request.partial,
            repetition_guard=(
                request.guard.metadata(request.request_id, request.attempt, failure=request.failure)
                if request.guard and request.guard.dispatched
                else None
            ),
        )

    @property
    def cache_retention_seconds(self) -> int | None:
        """How long the provider keeps an unused prompt cache entry; None when unknown."""
        return None

    @property
    def warm_cache_reports_cache_use(self) -> bool:
        """Whether a keep-warm request's usage says how much was read from cache."""
        return True

    @property
    def warms_cache_mid_turn(self) -> bool:
        """Whether ``warm_cache`` works while the last response's tool calls are running."""
        return True

    async def warm_cache(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> TurnUsage:
        """Refresh the provider prompt cache for the conversation ``messages``.

        The reply is discarded. The request is billed and recorded like any
        inference, but it is not part of the conversation: stream listeners hear
        nothing, progress is labelled as cache warming, and the context-size
        observation is left as it was. Callers must not overlap this with
        another request on the same LLM (see ``CacheWarmer.keep_warm``).
        """
        accumulator = self.usage_accumulator
        context_tokens = accumulator.current_context_tokens
        params = self.get_request_params(request_params)
        with (
            trace.child("cache-warm", reason="other"),
            self._model_request(params, messages, tools, warming=True) as finish,
        ):
            previous_verb = self.verb
            self.verb = ProgressAction.WARMING_CACHE
            self._stream_listeners_muted = True
            try:
                await self._warm_cache_request(messages, params, tools)
            finally:
                self.verb = previous_verb
                self._stream_listeners_muted = False
                accumulator.set_context_estimate(context_tokens)
            usage = finish(Prompt.assistant(""))
            if usage is None:
                raise PromptCacheWarmError(
                    "The provider reported no usage for the keep-warm request."
                )
            return usage

    async def _warm_cache_request(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams,
        tools: list[Tool] | None,
    ) -> None:
        """Send the keep-warm request. Providers with a no-output form override this.

        This form extends the conversation with a throwaway user message, leaving
        out a final assistant message whose tool calls are still running.
        """
        conversation = list(messages)
        while conversation and conversation[-1].role == "assistant" and conversation[-1].tool_calls:
            conversation.pop()
        response = await self._apply_prompt_provider_specific(
            [*conversation, Prompt.user(CACHE_KEEP_WARM_MESSAGE)], request_params, tools
        )
        if response.stop_reason == LlmStopReason.CANCELLED:
            raise asyncio.CancelledError
        if response.stop_reason == LlmStopReason.ERROR:
            raise PromptCacheWarmError(response.last_text() or "the provider returned an error")
        if response.tool_calls:
            raise PromptCacheWarmError("The model answered the keep-warm request with a tool call.")

    def _add_timing_channel(
        self,
        response: PromptMessageExtended,
        start_time: float,
        end_time: float,
        *,
        ttft_ms: float | None = None,
        time_to_response_ms: float | None = None,
    ) -> None:
        """Add timing data to response channels if not already present.

        Preserves original timing when loading saved history.
        """
        add_timing_channel(
            response,
            start_time,
            end_time,
            ttft_ms=ttft_ms,
            time_to_response_ms=time_to_response_ms,
        )

    def _record_request_timing(
        self,
        response: PromptMessageExtended,
        capture: RequestTimingCapture,
        request: "RequestUsage",
    ) -> float:
        end_time = time.perf_counter()
        self._add_timing_channel(
            response,
            capture.start_time,
            end_time,
            ttft_ms=capture.ttft_ms,
            time_to_response_ms=capture.time_to_response_ms,
        )
        timing = InferenceTiming(
            duration_ms=round((end_time - capture.start_time) * 1000, 2),
            ttft_ms=capture.ttft_ms,
            time_to_response_ms=capture.time_to_response_ms,
        )
        request.usage.record_timing(timing, start_index=request.attempt_start)
        return timing.duration_ms

    def _start_request_timing_capture(self) -> tuple[RequestTimingCapture, Callable[[], None]]:
        return start_request_timing_capture(self)

    @abstractmethod
    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list["PromptMessageExtended"],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        """
        Provider-specific implementation of apply_prompt_template.
        This default implementation handles basic text content for any LLM type.
        Provider-specific subclasses should override this method to handle
        multimodal content appropriately.

        Args:
            multipart_messages: List of PromptMessageExtended objects parsed from the prompt template
            request_params: Optional parameters to configure the LLM request
            tools: Optional list of tools available to the LLM
            is_template: Whether this is a template application

        Returns:
            String representation of the assistant's response if generated,
            or the last assistant message in the prompt
        """

    async def structured(
        self,
        messages: list[PromptMessageExtended],
        model: type[ModelT],
        request_params: RequestParams | None = None,
    ) -> tuple[ModelT | None, PromptMessageExtended]:
        """
        Generate a structured response using normalized message lists.

        This is the primary LLM interface for structured output that works directly with
        list[PromptMessageExtended] for efficient internal usage.

        Args:
            messages: List of PromptMessageExtended objects
            model: The Pydantic model class to parse the response into
            request_params: Optional parameters to configure the LLM request

        Returns:
            Tuple of (parsed model instance or None, assistant response message)
        """

        final_request_params = self.get_request_params(request_params)
        with self._model_request(final_request_params, messages, structured=True) as finish:
            result_or_response = await self._execute_with_retry(
                self._apply_prompt_provider_specific_structured,
                messages,
                model,
                final_request_params,
                on_final_error=self._handle_retry_failure,
            )
            if isinstance(result_or_response, PromptMessageExtended):
                result, assistant_response = self._structured_from_multipart(
                    result_or_response,
                    model,
                )
            else:
                result, assistant_response = result_or_response

            finish(assistant_response)
            return result, assistant_response

    async def structured_schema(
        self,
        messages: list[PromptMessageExtended],
        schema: dict[str, Any],
        request_params: RequestParams | None = None,
    ) -> tuple[Any | None, PromptMessageExtended]:
        """
        Generate a structured response using a raw JSON Schema.

        Args:
            messages: List of PromptMessageExtended objects
            schema: JSON Schema object used to constrain and validate the response
            request_params: Optional parameters to configure the LLM request

        Returns:
            Tuple of (parsed JSON-compatible data or None, assistant response message)
        """

        normalized_schema = validate_json_schema_definition(schema)
        final_request_params = self.get_request_params(request_params).model_copy(
            update={"structured_schema": normalized_schema}
        )

        assistant_response = await self.generate(messages, final_request_params)
        return self.parse_structured_schema_response(
            assistant_response,
            normalized_schema,
        )

    def parse_structured_schema_response(
        self,
        message: PromptMessageExtended,
        schema: dict[str, Any],
    ) -> tuple[Any | None, PromptMessageExtended]:
        """Parse and validate an assistant response against a raw JSON Schema."""
        return self._structured_schema_from_multipart(message, schema)

    @staticmethod
    def model_to_response_format(
        model: type[Any],
    ) -> Any:
        """
        Convert a pydantic model to the appropriate response format schema.
        This allows for reuse in multiple provider implementations.

        Args:
            model: The pydantic model class to convert to a schema

        Returns:
            Provider-agnostic schema representation or NotGiven if conversion fails
        """
        from openai.lib import type_to_response_format_param

        return type_to_response_format_param(model)

    @staticmethod
    def model_to_schema_str(
        model: type[Any],
    ) -> str:
        """
        Convert a pydantic model to a schema string representation.
        This provides a simpler interface for provider implementations
        that need a string representation.

        Args:
            model: The pydantic model class to convert to a schema

        Returns:
            Schema as a string, or empty string if conversion fails
        """

        try:
            schema = model.model_json_schema()
            return json.dumps(schema)
        except Exception:
            return ""

    @staticmethod
    def schema_to_response_format(
        schema: dict[str, Any],
        *,
        name: str = "structured_output",
        strict: bool = True,
    ) -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": name,
                "strict": strict,
                "schema": schema,
            },
        }

    @staticmethod
    def schema_to_schema_str(
        schema: dict[str, Any],
    ) -> str:
        try:
            return json.dumps(schema)
        except Exception:
            return ""

    async def _apply_prompt_provider_specific_structured(
        self,
        multipart_messages: list[PromptMessageExtended],
        model: type[ModelT],
        request_params: RequestParams | None = None,
    ) -> tuple[ModelT | None, PromptMessageExtended]:
        """Base class attempts to parse JSON - subclasses can use provider specific functionality"""

        request_params = self.get_request_params(request_params)

        if not request_params.response_format:
            schema = self.model_to_response_format(model)
            from openai import NotGiven

            if schema is not NotGiven:
                request_params.response_format = schema

        result: PromptMessageExtended = await self._apply_prompt_provider_specific(
            multipart_messages, request_params
        )
        return self._structured_from_multipart(result, model)

    async def _apply_prompt_provider_specific_structured_schema(
        self,
        multipart_messages: list[PromptMessageExtended],
        schema: dict[str, Any],
        request_params: RequestParams | None = None,
    ) -> PromptMessageExtended | tuple[Any | None, PromptMessageExtended]:
        """Base class attempts structured JSON parsing after a normal provider call."""

        del schema
        request_params = self.get_request_params(request_params)

        if multipart_messages and multipart_messages[-1].role == "assistant":
            return multipart_messages[-1]

        return await self._apply_prompt_provider_specific(multipart_messages, request_params)

    def _structured_from_multipart(
        self, message: PromptMessageExtended, model: type[ModelT]
    ) -> tuple[ModelT | None, PromptMessageExtended]:
        """Parse the content of a PromptMessage and return the structured model and message itself"""
        try:
            text = get_text(message.content[-1]) if message.content else ""
            text = text or ""
            text = self._prepare_structured_text(text)
            json_data = from_json(text, allow_partial=True)
            validated_model = model.model_validate(json_data)
            return validated_model, message
        except ValueError as e:
            logger = get_logger(__name__)
            logger.warning(f"Failed to parse structured response: {e!s}")
            return None, message

    def _structured_schema_from_multipart(
        self,
        message: PromptMessageExtended,
        schema: dict[str, Any],
    ) -> tuple[Any | None, PromptMessageExtended]:
        """Parse and validate a JSON response against a raw JSON Schema."""
        try:
            text = ""
            if message.content:
                text = get_text(message.content[-1]) or ""
            text = self._prepare_structured_text(text)
            json_data = json.loads(text)
            validate_json_instance(json_data, schema)
            return json_data, message
        except Exception as e:
            logger = get_logger(__name__)
            logger.warning(f"Failed to parse structured response: {e!s}")
            return None, message

    def _prepare_structured_text(self, text: str) -> str:
        """Hook for subclasses to adjust structured output text before parsing."""
        return text

    def _prepare_structured_request(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams,
        tools: list[Tool] | None = None,
    ) -> tuple[list[PromptMessageExtended], RequestParams]:
        """Hook for providers to adapt structured-output intent before generation."""
        del tools
        return messages, request_params

    def chat_turn(self) -> int:
        """Return the current chat turn number"""
        return 1 + len(self._usage_accumulator.turns)

    def prepare_provider_arguments(
        self,
        base_args: dict,
        request_params: RequestParams,
        exclude_fields: set | None = None,
    ) -> dict:
        """
        Prepare arguments for provider API calls by merging request parameters.

        Args:
            base_args: Base arguments dictionary with provider-specific required parameters
            params: The RequestParams object containing all parameters
            exclude_fields: Set of field names to exclude from params. If None, uses BASE_EXCLUDE_FIELDS.

        Returns:
            Complete arguments dictionary with all applicable parameters
        """
        # Start with base arguments
        arguments = base_args.copy()

        # Combine base exclusions with provider-specific exclusions
        final_exclude_fields = self.BASE_EXCLUDE_FIELDS.copy()
        if exclude_fields:
            final_exclude_fields.update(exclude_fields)

        # Add all fields from params that aren't explicitly excluded
        # Ensure model_dump only includes set fields if that's the desired behavior,
        # or adjust exclude_unset=True/False as needed.
        # Default Pydantic v2 model_dump is exclude_unset=False
        params_dict = request_params.model_dump(exclude=final_exclude_fields)

        for key, value in params_dict.items():
            # Only add if not None and not already in base_args (base_args take precedence)
            # or if None is a valid value for the provider, this logic might need adjustment.
            if value is not None and key not in arguments:
                arguments[key] = value
            elif value is not None and key in arguments and arguments[key] is None:
                # Allow overriding a None in base_args with a set value from params
                arguments[key] = value

        # Finally, add any metadata fields as a last layer of overrides
        # This ensures metadata can override anything previously set if keys conflict.
        # Deep-copied so provider request shaping never mutates caller metadata.
        if request_params.metadata:
            arguments.update(deepcopy(request_params.metadata))

        return arguments

    def _merge_request_params(
        self, default_params: RequestParams, provided_params: RequestParams
    ) -> RequestParams:
        """Merge default and provided request parameters"""
        return merge_request_params(default_params, provided_params)

    def get_request_params(
        self,
        request_params: RequestParams | None = None,
    ) -> RequestParams:
        """
        Get request parameters with merged-in defaults and overrides.
        Args:
            request_params: The request parameters to use as overrides.
            default: The default request parameters to use as the base.
                If unspecified, self.default_request_params will be used.
        """

        resolved = (
            self._merge_request_params(self.default_request_params, request_params)
            if request_params is not None
            else self.default_request_params.model_copy()
        )
        reasoning = self.reasoning_effort
        if reasoning is None and self.reasoning_effort_spec is not None:
            reasoning = self.reasoning_effort_spec.default
        return apply_reasoning_streaming_timeout(resolved, reasoning)

    @classmethod
    def convert_message_to_message_param(
        cls, message: MessageT, **kwargs: dict[str, Any]
    ) -> MessageParamT:
        """Convert a response object to an input parameter object to allow LLM calls to be chained."""
        # Many LLM implementations will allow the same type for input and output messages
        return cast("MessageParamT", message)

    def _finalize_turn_usage(
        self,
        turn_usage: "TurnUsage",
        *,
        requested_service_tier: Literal["fast", "flex", "ultrafast"] | None = None,
    ) -> None:
        """Commit authoritative usage, not an intermediate frame copied at EOF."""
        request = self.usage_accumulator.current_request()
        if (
            request
            and request.partial
            and request.pending
            and request.pending.raw_usage is not None
            and request.pending.raw_usage == turn_usage.raw_usage
        ):
            return
        reasoning_effort = self.reasoning_effort
        turn_usage.reasoning_effort = reasoning_setting_telemetry_value(reasoning_effort)
        turn_usage.requested_service_tier = requested_service_tier
        self._usage_accumulator.add_turn(turn_usage)

    def _log_chat_progress(self, chat_turn: int | None = None, model: str | None = None) -> None:
        """Log a chat progress event"""
        act = self.verb or ProgressAction.SENDING

        data = {
            "progress_action": act,
            "model": model,
            "agent_name": self.name,
            "chat_turn": chat_turn if chat_turn is not None else None,
        }
        self.logger.debug("Chat in progress", data=data)

    def _log_upload_progress(
        self, uploaded: int, total: int, *, model: str | None, noun: str = "attachment"
    ) -> None:
        """Log an attachment upload step (``uploaded`` of ``total``) before a request."""
        self.logger.debug(
            "Uploading attachments",
            data={
                "progress_action": ProgressAction.UPLOADING,
                "model": model,
                "agent_name": self.name,
                "chat_turn": self.chat_turn(),
                "details": f"{noun} {uploaded}/{total}",
            },
        )

    def _update_streaming_progress(self, content: str, model: str, estimated_tokens: int) -> int:
        """Update streaming progress with token estimation and formatting.

        Args:
            content: The text content from the streaming event
            model: The model name
            estimated_tokens: Current token count to update

        Returns:
            Updated estimated token count
        """
        # Rough estimate: 1 token per 4 characters (OpenAI's typical ratio)
        text_length = len(content)
        additional_tokens = max(1, text_length // 4)
        new_total = estimated_tokens + additional_tokens

        # Format token count for display
        token_str = str(new_total).rjust(5)

        # Emit progress event
        data = {
            "progress_action": ProgressAction.STREAMING,
            "model": model,
            "agent_name": self.name,
            "chat_turn": self.chat_turn(),
            "details": token_str.strip(),  # Token count goes in details for STREAMING action
        }
        self.logger.info("Streaming progress", data=data)

        return new_total

    def _emit_stream_text_delta(
        self,
        *,
        text: str,
        model: str,
        estimated_tokens: int,
    ) -> int:
        """Emit a plain assistant text delta to listeners and progress tracking."""
        if not text:
            return estimated_tokens

        self._notify_stream_listeners(StreamChunk(text=text, is_reasoning=False))
        new_total = self._update_streaming_progress(text, model, estimated_tokens)
        self._notify_tool_stream_listeners("text", {"chunk": text})
        return new_total

    def add_stream_listener(self, listener: Callable[[StreamChunk], None]) -> Callable[[], None]:
        """
        Register a callback invoked with streaming text chunks.

        Args:
            listener: Callable receiving a StreamChunk emitted by the provider.

        Returns:
            A function that removes the listener when called.
        """
        self._stream_listeners.add(listener)

        def remove() -> None:
            self._stream_listeners.discard(listener)

        return remove

    def _notify_stream_listeners(self, chunk: StreamChunk) -> None:
        """Notify registered listeners with a streaming chunk."""
        if self._stream_listeners_muted or (chunk.event == "delta" and not chunk.text):
            return
        # Unlike the UI listeners, trace clocks belong to a single task and
        # restart after a retry, even if the first attempt emitted tokens.
        request = self._usage_accumulator.current_request()
        if request and request.attempt_clock:
            request.attempt_clock.observe_stream_chunk(chunk)
        for listener in list(self._stream_listeners):
            try:
                listener(chunk)
            except Exception:
                self.logger.exception("Stream listener raised an exception")

    def add_tool_stream_listener(
        self, listener: Callable[[str, dict[str, Any] | None], None]
    ) -> Callable[[], None]:
        """Register a callback invoked with tool streaming events.

        Args:
            listener: Callable receiving event_type (str) and optional info dict.

        Returns:
            A function that removes the listener when called.
        """

        self._tool_stream_listeners.add(listener)

        def remove() -> None:
            self._tool_stream_listeners.discard(listener)

        return remove

    def _notify_tool_stream_listeners(
        self, event_type: str, payload: dict[str, Any] | None = None
    ) -> None:
        """Notify listeners about tool streaming lifecycle events."""

        if self._stream_listeners_muted:
            return
        data = payload or {}
        request = self._usage_accumulator.current_request()
        if request and request.attempt_clock:
            request.attempt_clock.observe_tool_event(event_type, data)
        for listener in list(self._tool_stream_listeners):
            try:
                listener(event_type, data)
            except Exception:
                self.logger.exception("Tool stream listener raised an exception")

    def _log_chat_finished(self, model: str | None = None) -> None:
        """Log a chat finished event"""
        data = {
            "progress_action": ProgressAction.READY,
            "model": model,
            "agent_name": self.name,
        }
        self.logger.debug("Chat finished", data=data)

    def _convert_to_provider_format(
        self, messages: list[PromptMessageExtended]
    ) -> list[MessageParamT]:
        """
        Convert provided messages to provider-specific format.
        Called fresh on EVERY API call - no caching.

        Args:
            messages: List of PromptMessageExtended

        Returns:
            List of provider-specific message objects
        """
        return self._convert_extended_messages_to_provider(messages)

    @abstractmethod
    def _convert_extended_messages_to_provider(
        self, messages: list[PromptMessageExtended]
    ) -> list[MessageParamT]:
        """
        Convert PromptMessageExtended list to provider-specific format.
        Must be implemented by each provider.

        Args:
            messages: List of PromptMessageExtended objects

        Returns:
            List of provider-specific message parameter objects
        """
        raise NotImplementedError("Must be implemented by subclass")

    async def show_prompt_loaded(
        self,
        prompt_name: str,
        description: str | None = None,
        message_count: int = 0,
        arguments: dict[str, str] | None = None,
    ) -> None:
        """
        Display information about a loaded prompt template.

        Args:
            prompt_name: The name of the prompt
            description: Optional description of the prompt
            message_count: Number of messages in the prompt
            arguments: Optional dictionary of arguments passed to the prompt
        """
        await self.display.show_prompt_loaded(
            prompt_name=prompt_name,
            description=description,
            message_count=message_count,
            agent_name=self.name,
            arguments=arguments,
        )

    async def apply_prompt_template(self, prompt_result: GetPromptResult, prompt_name: str) -> str:
        """
        Apply a prompt template by adding it to the conversation history.
        If the last message in the prompt is from a user, automatically
        generate an assistant response.

        Args:
            prompt_result: The GetPromptResult containing prompt messages
            prompt_name: The name of the prompt being applied

        Returns:
            String representation of the assistant's response if generated,
            or the last assistant message in the prompt
        """
        from fast_agent.mcp.prompt_metadata import prompt_arguments
        from fast_agent.types import PromptMessageExtended

        # Check if we have any messages
        if not prompt_result.messages:
            return "Prompt contains no messages"

        arguments = prompt_arguments(prompt_result)

        # Display information about the loaded prompt
        await self.show_prompt_loaded(
            prompt_name=prompt_name,
            description=prompt_result.description,
            message_count=len(prompt_result.messages),
            arguments=arguments,
        )

        # Convert to PromptMessageExtended objects and delegate
        multipart_messages = PromptMessageExtended.parse_get_prompt_result(prompt_result)
        with self._model_request(self.get_request_params(), multipart_messages) as finish:
            result = await self._apply_prompt_provider_specific(
                multipart_messages, None, is_template=True
            )
            finish(result)
        return result.first_text()

    async def _save_history(self, filename: str, messages: list[PromptMessageExtended]) -> None:
        """
        Save the Message History to a file in a format determined by the file extension.

        Uses JSON format for .json files (MCP SDK compatible format) and
        delimited text format for other extensions.
        """
        from fast_agent.mcp.prompt_serialization import save_messages

        # Drop control messages like ***SAVE_HISTORY before persisting
        filtered = [
            msg.model_copy(deep=True)
            for msg in messages
            if not msg.first_text().startswith(CONTROL_MESSAGE_SAVE_HISTORY)
        ]

        # Save messages using the unified save function that auto-detects format
        save_messages(filtered, filename)

    @property
    def message_history(self) -> list[PromptMessageExtended]:
        """
        Return the agent's message history as PromptMessageExtended objects.

        This history can be used to transfer state between agents or for
        analysis and debugging purposes.

        Returns:
            List of PromptMessageExtended objects representing the conversation history
        """
        return []

    def pop_last_message(self) -> PromptMessageExtended | None:
        """Remove and return the most recent message from the conversation history."""
        return None

    def clear(self, *, clear_prompts: bool = False) -> None:
        """Reset stored message history while optionally retaining prompt templates."""

        self.history.clear(clear_prompts=clear_prompts)
        self._usage_accumulator.reset()

    def _requires_serve_oauth_request_token(self) -> bool:
        if self.provider is None:
            return False
        from fast_agent.llm.provider_key_manager import ProviderKeyManager

        return ProviderKeyManager.serve_oauth_requires_request_token(self.provider.config_name)

    def _api_key(self):
        if self._requires_serve_oauth_request_token():
            return self._provider_api_key()

        if self._init_api_key is not None:
            return self._init_api_key

        return self._provider_api_key()

    @property
    def has_api_key_override(self) -> bool:
        """Whether the model route has an explicitly supplied key."""
        return bool(self._init_api_key)

    def validate_provider_credentials(self) -> None:
        """Validate that this provider has a locally configured credential source."""
        if self._requires_serve_oauth_request_token():
            # Credentials are supplied per-request via the caller's forwarded
            # OAuth token; there is no local credential source to validate and
            # a request-time call would (correctly) fail closed here.
            return
        self._api_key()

    def _provider_api_key(self):
        from fast_agent.llm.provider_key_manager import ProviderKeyManager

        return ProviderKeyManager.get_api_key(self.provider.config_name, self.context.config)

    def _base_url(self) -> str | None:
        if self._init_base_url is not None:
            return self._init_base_url

        return self._provider_base_url()

    def _provider_base_url(self) -> str | None:
        return None

    def _default_provider_base_url(self) -> str | None:
        return None

    @staticmethod
    def _url_origin(url: str | None) -> tuple[str, str, int] | None:
        if not url:
            return None
        from urllib.parse import urlsplit

        try:
            parsed = urlsplit(url.strip())
            port = parsed.port
        except ValueError:
            return None
        scheme = parsed.scheme.lower()
        hostname = parsed.hostname
        if not scheme or not hostname:
            return None
        effective_port = port if port is not None else (443 if scheme == "https" else 80)
        return (scheme, hostname.rstrip(".").lower(), effective_port)

    def _should_isolate_origin_headers(self) -> bool:
        overlay = self._resolved_model_spec.overlay if self._resolved_model_spec else None
        if overlay is None:
            return False
        if overlay.isolate_origin_headers:
            return True
        if self._init_base_url is not None:
            provider_base_url = self._provider_base_url() or self._default_provider_base_url()
            if provider_base_url is None:
                return True
            return self._url_origin(self._init_base_url) != self._url_origin(provider_base_url)
        return False

    def _uses_explicit_no_auth(self) -> bool:
        if self._requires_serve_oauth_request_token():
            return False
        overlay = self._resolved_model_spec.overlay if self._resolved_model_spec else None
        return (
            overlay is not None
            and overlay.manifest.connection.auth == "none"
            and overlay.override_api_key is None
        )

    def _default_headers(self) -> dict[str, str] | None:
        if self._init_default_headers is not None:
            return dict(self._init_default_headers)
        if self._should_isolate_origin_headers():
            return {}

        return self._provider_default_headers()

    def _provider_default_headers(self) -> dict[str, str] | None:
        return None

    @property
    def usage_accumulator(self):
        return self._usage_accumulator

    @usage_accumulator.setter
    def usage_accumulator(self, value):
        self._usage_accumulator = value

    @property
    def websocket_turn_indicator(self) -> str | None:
        """Return the transport outcome glyph for the most recent transfer."""
        return None

    @property
    def provider(self) -> Provider:
        """
        Return the LLM provider type.

        Returns:
            The Provider enum value representing the LLM provider
        """
        return self._provider

    @property
    def provider_managed_mcp_state(self) -> ProviderManagedMCPState:
        return self._provider_managed_mcp_state

    def set_provider_managed_mcp_state(self, state: ProviderManagedMCPState) -> None:
        self._provider_managed_mcp_state = state

    @property
    def model_name(self) -> str | None:
        """Return the effective model name, if set."""
        return self._resolved_model_spec.wire_model_name or self._model_name

    @property
    def resolved_model(self) -> "ResolvedModelSpec":
        return self._resolved_model_spec

    @property
    def model_info(self):
        """Return resolved model information with capabilities.

        Uses a lightweight resolver backed by the ModelDatabase and provides
        text/document/vision flags, context window, etc.
        Applies context_window_override when set (e.g., Anthropic 1M beta).
        """
        return self._resolved_model_spec.build_model_info(
            context_window_override=self._context_window_override
        )
