import asyncio
import json
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Any, ClassVar, Literal
from uuid import uuid4

from mcp_types import ContentBlock, TextContent, Tool
from openai import APIError, AsyncOpenAI, AuthenticationError, DefaultAioHttpClient, Omit

import fast_agent.trace as trace
from fast_agent.config import NATIVE_COMPACTION_DEFAULT, ResponsesProviderSettingsBase
from fast_agent.constants import (
    ANTHROPIC_CITATIONS_CHANNEL,
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
    FAST_AGENT_PROVIDER_CHECKPOINT,
    OPENAI_ASSISTANT_MESSAGE_ITEMS,
    OPENAI_COMPACTION_ITEMS,
    OPENAI_COMPACTION_TRIGGER,
    OPENAI_MCP_LIST_TOOLS_ITEMS,
    OPENAI_PERSISTENT_OUTPUT,
    OPENAI_REASONING_ENCRYPTED,
    OPENAI_TOOL_CALL_METADATA,
    REASONING,
)
from fast_agent.core.exceptions import (
    ModelConfigError,
    ProviderKeyError,
)
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.queued_input import active_steering
from fast_agent.history.turns import tool_loop_message
from fast_agent.llm.compaction_support import (
    CompactionStrategy,
    CompactionSupport,
    NativeCompaction,
    provider_checkpoint_marker,
)
from fast_agent.llm.fastagent_llm import FastAgentLLM
from fast_agent.llm.model_mime_support import RESPONSES_AUDIO_MIME_TYPES
from fast_agent.llm.prompt_cache import (
    CODEX_OBSERVED_CACHE_TTL_SECONDS,
    OPENAI_MINIMUM_CACHE_TTL_SECONDS,
    PromptCacheWarmError,
    uses_openai_minimum_cache_ttl,
)
from fast_agent.llm.provider.error_utils import (
    EmptyCompletionDiagnostics,
    EmptyCompletionError,
    attach_empty_completion_diagnostics,
    build_stream_failure_response,
    empty_completion_diagnostics,
    is_empty_completion,
    provider_policy_code,
)
from fast_agent.llm.provider.image_observations import align_responses_fit, responses_image_rewrites
from fast_agent.llm.provider.openai._stream_capture import (
    save_stream_request as _save_stream_request,
)
from fast_agent.llm.provider.openai._stream_capture import (
    stream_capture_filename as _stream_capture_filename,
)
from fast_agent.llm.provider.openai.codex_steering import read_steerable, supports_steering
from fast_agent.llm.provider.openai.provider_profiles import (
    ProfiledOpenAIProvider,
    ResponsesProviderProfile,
    resolve_openai_reasoning_effort,
    resolve_profile_base_url,
)
from fast_agent.llm.provider.openai.responses_cache import (
    ASTRA_MODEL,
    CACHE_STATE_CHANNEL,
    prepare_cached_input,
    prepare_cached_request,
    read_cache_state,
    requested_astra_effort,
    requested_model,
)
from fast_agent.llm.provider.openai.responses_content import (
    ResponsesContentMixin,
    developer_message_item,
)
from fast_agent.llm.provider.openai.responses_files import ResponsesFileMixin
from fast_agent.llm.provider.openai.responses_guard import guarded_arguments
from fast_agent.llm.provider.openai.responses_output import (
    ResponsesOutputMixin,
    raw_response_output_text,
)
from fast_agent.llm.provider.openai.responses_persistent import (
    DEADLINE_EXCEEDED,
    DEADLINE_MESSAGE,
    capture_output,
    hosted_reasoning,
    is_hosted_request,
)
from fast_agent.llm.provider.openai.responses_streaming import ResponsesStreamingMixin
from fast_agent.llm.provider.openai.responses_websocket import (
    ManagedWebSocketConnection,
    ResponsesWebSocketError,
    ResponsesWebSocketKeepaliveOptions,
    ResponsesWsRequestPlanner,
    StatefulContinuationResponsesWsPlanner,
    WebSocketConnectionManager,
    WebSocketResponsesStream,
    build_ws_headers,
    connect_websocket,
    merge_headers_case_insensitive,
    resolve_responses_ws_url,
    send_response_request,
    websocket_reuse_key,
)
from fast_agent.llm.provider.openai.runtime_context_window import is_custom_openai_base_url
from fast_agent.llm.provider.openai.schema_sanitizer import (
    sanitize_tool_input_schema,
    should_strip_tool_schema_defaults,
)
from fast_agent.llm.provider.openai.structured_output import OpenAIStructuredOutputMixin
from fast_agent.llm.provider.openai.web_tools import (
    ResolvedOpenAIWebSearch,
    build_web_search_tool,
    resolve_web_search,
)
from fast_agent.llm.provider.ptc_arguments import LiteralToolMatch, literal_tool_match
from fast_agent.llm.provider.reasoning_config import reasoning_setting_from_config
from fast_agent.llm.provider.request_images import (
    ImageBudget,
    ImageFitReport,
    ResponsesRequestImageFitter,
    has_responses_images,
    image_slots,
    request_bytes,
)
from fast_agent.llm.provider.streaming_timeouts import (
    apply_extended_stream_idle_timeout,
    enter_stream_with_timeout,
    resolve_extended_stream_start_timeout,
    with_stream_idle_timeout,
)
from fast_agent.llm.provider.tls_errors import ProviderTLSError, is_tls_verification_error
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import format_reasoning_setting, parse_reasoning_setting
from fast_agent.llm.repetition import RepetitionDetected, RepetitionError, repetition_replay_allowed
from fast_agent.llm.request_params import RequestParams
from fast_agent.llm.retry_telemetry import append_retry_channel
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.text_verbosity import parse_text_verbosity
from fast_agent.llm.upload_progress import run_with_upload_progress
from fast_agent.llm.usage_tracking import TurnUsage
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.provider_management import build_openai_provider_managed_mcp_tools
from fast_agent.tools.apply_patch_tool import get_openai_responses_custom_tool_payload
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.utils.env import env_flag
from fast_agent.utils.text import strip_casefold

_logger = get_logger(__name__)

DEFAULT_RESPONSES_MODEL = "gpt-5.2"
DEFAULT_REASONING_EFFORT = "medium"
# Routes whose compaction checkpoints are only readable on the same route.
_ROUTE_BOUND_CHECKPOINT_ORIGINS = frozenset(
    {Provider.COPILOT.config_name, Provider.XAI.config_name}
)
MIN_RESPONSES_MAX_TOKENS = 16
DEFAULT_RESPONSES_BASE_URL = "https://api.openai.com/v1"
RESPONSES_DIAGNOSTICS_CHANNEL = "fast-agent-provider-diagnostics"
_RESPONSE_STARTUP_EVENTS = {"response.created", "response.in_progress", "response.queued"}
RESPONSE_INCLUDE_REASONING = "reasoning.encrypted_content"
RESPONSE_INCLUDE_WEB_SEARCH_SOURCES = "web_search_call.action.sources"
OPENAI_TOOL_SEARCH_TOOL = {"type": "tool_search", "execution": "server"}

ResponsesTransport = Literal["sse", "websocket", "auto"]
ResponsesActiveTransport = Literal["sse", "websocket"]
ResponsesServiceTier = Literal["fast", "flex", "ultrafast"]
ResponsesWsTurnOutcome = Literal["fresh", "reused", "reconnected"]

RESPONSES_TRANSPORT_SSE: ResponsesActiveTransport = "sse"
RESPONSES_TRANSPORT_WEBSOCKET: ResponsesActiveTransport = "websocket"
RESPONSES_TRANSPORT_AUTO: ResponsesTransport = "auto"
RESPONSES_WS_RECONNECT_OUTCOME: ResponsesWsTurnOutcome = "reconnected"
RESPONSES_WS_REUSED_OUTCOME: ResponsesWsTurnOutcome = "reused"
RESPONSES_WS_FRESH_OUTCOME: ResponsesWsTurnOutcome = "fresh"
RESPONSES_WS_TURN_INDICATORS: dict[ResponsesWsTurnOutcome, str] = {
    RESPONSES_WS_RECONNECT_OUTCOME: "↗",
    RESPONSES_WS_REUSED_OUTCOME: "↔",
    RESPONSES_WS_FRESH_OUTCOME: "↗",
}
RESPONSES_WS_SUPPORTED_TRANSPORTS = {
    RESPONSES_TRANSPORT_WEBSOCKET,
    RESPONSES_TRANSPORT_AUTO,
}


@dataclass(slots=True)
class _ResponsesCompletionResult:
    response: Any
    streamed_summary: list[str]
    input_items: list[dict[str, Any]]


@dataclass(slots=True)
class _ResponsesCompletionContext:
    model_name: str
    transport: ResponsesTransport
    display_model: str
    requested_service_tier: ResponsesServiceTier | None
    hosted_persistent: bool = False
    literal_tool: LiteralToolMatch | None = None


@dataclass(slots=True)
class _ResponsesSseRequest:
    arguments: dict[str, Any]
    timeout_seconds: float | None
    capture_filename: Any
    image_report: ImageFitReport | None
    image_trigger: str


@dataclass(slots=True)
class _ResponsesWsContext:
    model_name: str
    requested_service_tier: ResponsesServiceTier | None
    normalized_input: list[dict[str, Any]]
    arguments: dict[str, Any]
    capture_filename: Any
    ws_url: str
    ws_headers: dict[str, str]
    timeout: float | None
    started_at: float
    phase_timings: dict[str, float]
    image_report: ImageFitReport | None = None
    literal_tool: LiteralToolMatch | None = None

    @property
    def hosted_persistent(self) -> bool:
        return is_hosted_request(self.arguments)


@dataclass(slots=True)
class _ResponsesWsAttemptState:
    attempt: int
    connection: ManagedWebSocketConnection
    is_reusable: bool
    reused_existing_connection: bool
    planner: ResponsesWsRequestPlanner
    connection_age_at_request_start_seconds: float | None = None
    keep_connection: bool = False
    retry_after_release: bool = False
    reconnect_diagnostics: dict[str, Any] | None = None
    stream: WebSocketResponsesStream | None = None


@dataclass(frozen=True, slots=True)
class _ResponsesWsFailureDiagnostic:
    error_code: str | None
    stream_started: bool
    connection_age_at_request_start_seconds: float | None
    connection_age_at_failure_seconds: float | None
    reused_connection: bool | None
    reconnect_eligible: bool
    websocket_attempt: int
    call: int
    attempt: int
    max_attempts: int
    schema: Literal["fast-agent.responses-websocket-failure/v2"] = (
        "fast-agent.responses-websocket-failure/v2"
    )
    transport: Literal["websocket"] = "websocket"
    websocket_max_attempts: Literal[2] = 2
    # v2: how a stream ended without a completion event. Protocol-shaped values only:
    # close_kind is a fixed vocabulary, close_code an int, event types are allowlisted
    # Responses event names (others become "other"; Copilot header frames "headers").
    close_kind: str | None = None
    close_code: int | None = None
    events_seen: int | None = None
    last_event_types: list[str] | None = None
    seconds_since_request: float | None = None
    seconds_since_last_frame: float | None = None


_CLOSE_KINDS = frozenset(
    {"close_frame_received", "no_close_frame", "close_code", "no_close_code", "unknown"}
)


def _strip_omit_values(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _strip_omit_values(item)
            for key, item in value.items()
            if not isinstance(item, Omit)
        }
    if isinstance(value, list):
        return [_strip_omit_values(item) for item in value if not isinstance(item, Omit)]
    return value


def _close_snapshot_fields(
    ws_error: ResponsesWebSocketError | None, stream: Any | None
) -> dict[str, Any]:
    snapshot = ws_error.close_snapshot if ws_error is not None else None
    if snapshot is None and stream is not None:
        snapshot = getattr(stream, "close_snapshot", None)
    if not isinstance(snapshot, dict) or snapshot.get("close_kind") not in _CLOSE_KINDS:
        return {}
    return {
        "close_kind": snapshot["close_kind"],
        "close_code": snapshot.get("close_code"),
        "events_seen": snapshot.get("events_seen"),
        "last_event_types": list(snapshot.get("last_event_types") or []),
        "seconds_since_request": snapshot.get("seconds_since_request"),
        "seconds_since_last_frame": snapshot.get("seconds_since_last_frame"),
    }


def _safe_websocket_error_code(code: str | None) -> str | None:
    # A provider-controlled string may contain secrets even if short/alphanumeric.
    # Never persist arbitrary codes, truncated codes, or a hash of their contents.
    if code is None:
        return None
    if code in {
        "previous_response_not_found",
        "websocket_connection_limit_reached",
        "invalid_request_error",
        "server_error",
        "rate_limit_exceeded",
        "insufficient_quota",
        "context_length_exceeded",
        "model_not_found",
        "invalid_api_key",
    }:
        return code
    return "unknown"


class ResponsesLLM(
    ProfiledOpenAIProvider,
    OpenAIStructuredOutputMixin,
    ResponsesContentMixin,
    ResponsesFileMixin,
    ResponsesOutputMixin,
    ResponsesStreamingMixin,
    FastAgentLLM[dict[str, Any], Any],
):
    """LLM implementation for OpenAI's Responses models."""

    _supports_repetition_guard: ClassVar[bool] = True

    config_section: str | None = None
    provider_profile: ClassVar[ResponsesProviderProfile | None] = None

    NATIVE_COMPACTION_VENDOR: ClassVar[str] = "OpenAI"
    NATIVE_COMPACTION_REQUEST: ClassVar[str] = (
        "Responses request ending in a compaction_trigger input item"
    )

    RESPONSES_EXCLUDE_FIELDS: ClassVar[set[str]] = {
        FastAgentLLM.PARAM_MESSAGES,
        FastAgentLLM.PARAM_MODEL,
        FastAgentLLM.PARAM_MAX_TOKENS,
        FastAgentLLM.PARAM_SYSTEM_PROMPT,
        FastAgentLLM.PARAM_STOP_SEQUENCES,
        FastAgentLLM.PARAM_USE_HISTORY,
        FastAgentLLM.PARAM_MAX_ITERATIONS,
        FastAgentLLM.PARAM_TEMPLATE_VARS,
        FastAgentLLM.PARAM_MCP_METADATA,
        FastAgentLLM.PARAM_PARALLEL_TOOL_CALLS,
        "response_format",
    }

    def _finalize_turn_usage(
        self,
        turn_usage: TurnUsage | None = None,
        *,
        requested_service_tier: Literal["fast", "flex", "ultrafast"] | None = None,
        usage: TurnUsage | None = None,
    ) -> None:
        turn_usage = usage if usage is not None else turn_usage
        if turn_usage is None:
            raise TypeError("_finalize_turn_usage requires usage or turn_usage")
        FastAgentLLM._finalize_turn_usage(
            self,
            turn_usage,
            requested_service_tier=requested_service_tier,
        )

    def __init__(self, provider: Provider | None = None, **kwargs) -> None:
        profile = self.provider_profile
        resolved_provider = (
            provider
            if provider is not None
            else (profile.provider if profile is not None else Provider.RESPONSES)
        )
        long_context_requested = kwargs.pop("long_context", False)
        web_search_override = kwargs.pop("web_search", None)
        kwargs.pop("provider", None)
        super().__init__(provider=resolved_provider, **kwargs)
        self.logger = get_logger(f"{__name__}.{self.name}" if self.name else __name__)
        settings = self._get_provider_config()

        self._initialize_response_state(web_search_override)
        self._configure_reasoning(kwargs, settings)
        self._configure_text_verbosity(kwargs, settings)
        self._configure_service_tier(settings)
        chosen_model = self._configure_reasoning_mode()
        self._configure_transport(kwargs, settings, chosen_model)
        if long_context_requested:
            self._configure_long_context(chosen_model)

    def _configure_long_context(self, model_name: str | None) -> None:
        window = self._get_model_long_context_window(model_name)
        if self.provider in {Provider.RESPONSES, Provider.CODEX_RESPONSES} and window is not None:
            self._context_window_override = window
            self._usage_accumulator.set_context_window_size(window)
        else:
            self.logger.warning(
                f"Long context is not supported for model '{model_name}' "
                f"on provider '{self.provider.value}'. Ignoring."
            )

    def _initialize_response_state(self, web_search_override: Any) -> None:
        self._responses_prompt_cache_key = uuid4().hex
        self._tool_call_id_map: dict[str, str] = {}
        self._tool_name_map: dict[str, str] = {}
        self._tool_kind_map: dict[str, str] = {}
        self._seen_tool_call_ids: set[str] = set()
        self._tool_call_diagnostics: dict[str, Any] | None = None
        self._keep_warm_request = False
        self._last_ws_request_type: str | None = None
        self._last_ws_request_mode: Literal["create", "continuation"] | None = None
        self._last_ws_turn_outcome: ResponsesWsTurnOutcome | None = None
        self._last_ws_phase_timings_ms: dict[str, float] | None = None
        self._ws_turn_counters: dict[str, int] = {
            "total": 0,
            RESPONSES_WS_FRESH_OUTCOME: 0,
            RESPONSES_WS_REUSED_OUTCOME: 0,
            RESPONSES_WS_RECONNECT_OUTCOME: 0,
        }
        self._file_id_cache: dict[str, str] = {}
        self._image_fitter = ResponsesRequestImageFitter()
        self._transport: ResponsesTransport = self._default_transport_setting()
        self._last_transport_used: ResponsesActiveTransport | None = None
        self._ws_connections = WebSocketConnectionManager(
            idle_timeout_seconds=55 * 60.0,
            max_age_seconds=self._websocket_max_age_seconds(),
        )
        self._ws_debug_inline = env_flag("FAST_AGENT_DEBUG_RESPONSES_WS")
        self._web_search_override: bool | None = (
            bool(web_search_override) if isinstance(web_search_override, bool) else None
        )

    def _configure_reasoning(self, kwargs: dict[str, Any], settings: Any) -> None:
        raw_setting = kwargs.get("reasoning_effort")
        if settings and raw_setting is None:
            raw_setting, warn_deprecated_reasoning_effort = reasoning_setting_from_config(settings)
            if warn_deprecated_reasoning_effort:
                self.logger.warning(
                    "Responses config 'reasoning_effort' is deprecated; use 'reasoning'."
                )

        setting = parse_reasoning_setting(raw_setting)
        if setting is not None:
            try:
                self.set_reasoning_effort(setting)
            except ValueError as exc:
                if setting.value == "persistent":
                    raise ModelConfigError(str(exc)) from exc
                self.logger.warning(f"Invalid reasoning setting: {exc}")

    def _configure_text_verbosity(self, kwargs: dict[str, Any], settings: Any) -> None:
        raw_text_verbosity = kwargs.get("text_verbosity")
        if settings and raw_text_verbosity is None:
            raw_text_verbosity = getattr(settings, "text_verbosity", None)
        if raw_text_verbosity is not None:
            parsed_verbosity = parse_text_verbosity(str(raw_text_verbosity))
            if parsed_verbosity is None:
                self.logger.warning(f"Invalid text verbosity setting: {raw_text_verbosity}")
            else:
                try:
                    self.set_text_verbosity(parsed_verbosity)
                except ValueError as exc:
                    self.logger.warning(f"Invalid text verbosity setting: {exc}")

    def _configure_service_tier(self, settings: Any) -> None:
        if self.default_request_params.service_tier is None and settings is not None:
            configured_service_tier = self._normalize_service_tier(
                getattr(settings, "service_tier", None)
            )
            if configured_service_tier is not None:
                self.default_request_params.service_tier = configured_service_tier

        self.default_request_params.service_tier = self._ensure_supported_service_tier(
            self.default_request_params.service_tier,
            source="initial configuration",
        )

    def _configure_reasoning_mode(self) -> str | None:
        chosen_model = self.default_request_params.model if self.default_request_params else None
        self._reasoning_mode = self._get_model_reasoning(chosen_model)
        self._reasoning = self._reasoning_mode == "openai"
        if self._reasoning_mode:
            self.logger.info(
                f"Using Responses model '{chosen_model}' (mode='{self._reasoning_mode}') with "
                f"'{format_reasoning_setting(self.reasoning_effort)}' reasoning effort"
            )
        return chosen_model

    def _configure_transport(
        self,
        kwargs: dict[str, Any],
        settings: Any,
        chosen_model: str | None,
    ) -> None:
        self._transport = self._resolve_transport_setting(kwargs.get("transport"), settings)
        self._validate_transport_support(chosen_model, self._transport)

    @property
    def active_transport(self) -> ResponsesActiveTransport | None:
        """Return the transport used by the most recent completion call."""
        return self._last_transport_used

    @property
    def configured_transport(self) -> ResponsesTransport:
        """Return configured transport preference for this LLM instance."""
        return self._transport

    @property
    def cache_retention_seconds(self) -> int | None:
        model = self.default_request_params.model
        if not model or not uses_openai_minimum_cache_ttl(model):
            return None
        if self.provider is Provider.CODEX_RESPONSES:
            return CODEX_OBSERVED_CACHE_TTL_SECONDS
        return OPENAI_MINIMUM_CACHE_TTL_SECONDS if self.provider is Provider.RESPONSES else None

    @property
    def warm_cache_reports_cache_use(self) -> bool:
        # A request that generates nothing reports zero cached tokens either way.
        return False

    @property
    def warms_cache_mid_turn(self) -> bool:
        # Over a websocket the provider continues only from its latest response.
        # A warmup can follow one whose tool calls are still running, but the
        # tool results then cannot follow the warmup, and re-sending the whole
        # conversation instead is a full cache miss.
        return self._last_transport_used != RESPONSES_TRANSPORT_WEBSOCKET

    async def _warm_cache_request(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams,
        tools: list[Tool] | None,
    ) -> None:
        """Re-send the conversation without generating.

        Over a websocket this is a ``generate: false`` warmup chained from the
        latest response, which the next real request then continues from. Over
        SSE it is the same request with ``prompt_cache_options.prewarm``.
        """
        conversation = list(messages)
        while conversation and conversation[-1].role == "assistant" and conversation[-1].tool_calls:
            conversation.pop()
        if not conversation:
            raise PromptCacheWarmError("Nothing to keep warm: the conversation is empty.")
        self._keep_warm_request = True
        try:
            await self._apply_prompt_provider_specific(conversation, request_params, tools)
        finally:
            self._keep_warm_request = False

    @property
    def websocket_turn_indicator(self) -> str | None:
        """Small glyph representing the websocket outcome for the last turn."""
        if self._last_ws_turn_outcome is None:
            return None
        return RESPONSES_WS_TURN_INDICATORS.get(self._last_ws_turn_outcome)

    @property
    def websocket_turn_metrics(self) -> dict[str, int] | None:
        """Cumulative websocket turn counters for this LLM instance."""
        if self._ws_turn_counters["total"] <= 0:
            return None
        return dict(self._ws_turn_counters)

    def _record_ws_turn_outcome(self, outcome: ResponsesWsTurnOutcome) -> None:
        self._last_ws_turn_outcome = outcome
        self._ws_turn_counters["total"] += 1
        self._ws_turn_counters[outcome] += 1

    def _transport_diagnostics_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"transport": self._last_transport_used or "unknown"}
        if self._last_stream_timing is not None:
            payload["stream_timing"] = self._last_stream_timing
        if self._last_transport_used != RESPONSES_TRANSPORT_WEBSOCKET:
            return payload
        if self._last_ws_request_type:
            payload["websocket_request_type"] = self._last_ws_request_type
        if self._last_ws_request_mode is not None:
            payload["websocket_request_mode"] = self._last_ws_request_mode
        if self._last_ws_turn_outcome is not None:
            payload["websocket_turn_outcome"] = self._last_ws_turn_outcome
        if metrics := self.websocket_turn_metrics:
            payload["websocket_turn_metrics"] = metrics
        if self._last_ws_phase_timings_ms:
            payload["websocket_phase_ms"] = self._last_ws_phase_timings_ms
        return payload

    def _parse_service_tier(self, raw_value: Any) -> ResponsesServiceTier | None:
        if raw_value is None:
            return None

        normalized = strip_casefold(str(raw_value))
        if normalized == "fast":
            return "fast"
        if normalized == "flex":
            return "flex"
        if normalized == "ultrafast":
            return "ultrafast"

        self.logger.warning(f"Invalid service tier setting: {raw_value}")
        return None

    def _available_service_tiers_for_model(
        self, model_name: str | None
    ) -> tuple[ResponsesServiceTier, ...]:
        model_name = model_name or self.default_request_params.model
        configured_tiers = (
            self._get_model_response_service_tiers(model_name) if model_name else None
        )
        if self.provider == Provider.CODEX_RESPONSES:
            if not configured_tiers:
                return ()
            return tuple(tier for tier in configured_tiers if tier in ("fast", "ultrafast"))
        if configured_tiers is not None:
            return configured_tiers
        return ("fast", "flex")

    def _normalize_service_tier(self, raw_value: Any) -> ResponsesServiceTier | None:
        normalized = self._parse_service_tier(raw_value)
        if normalized is None:
            return None
        if normalized not in self.available_service_tiers:
            self.logger.warning(
                f"Service tier '{normalized}' is not supported for provider '{self.provider.value}'."
            )
            return None
        return normalized

    def _ensure_supported_service_tier(
        self,
        service_tier: ResponsesServiceTier | None,
        *,
        source: str,
        model_name: str | None = None,
    ) -> ResponsesServiceTier | None:
        if service_tier is None:
            return None
        available_tiers = self._available_service_tiers_for_model(model_name)
        if service_tier in available_tiers:
            return service_tier
        allowed = ", ".join(available_tiers) or "standard"
        target_model = f" for model '{model_name}'" if model_name else ""
        raise ModelConfigError(
            f"Provider '{self.provider.value}' does not support service tier '{service_tier}' "
            f"from {source}{target_model}. Allowed values: {allowed} or unset (standard)."
        )

    def _resolve_service_tier(
        self,
        request_params: RequestParams,
        model_name: str | None,
    ) -> ResponsesServiceTier | None:
        if "service_tier" in request_params.model_fields_set:
            return self._ensure_supported_service_tier(
                request_params.service_tier,
                source="request params",
                model_name=model_name,
            )
        return self._ensure_supported_service_tier(
            self.service_tier,
            source="provider defaults",
            model_name=model_name,
        )

    @staticmethod
    def _map_service_tier_to_wire_value(service_tier: ResponsesServiceTier) -> str:
        if service_tier == "fast":
            return "priority"
        return service_tier

    def _default_transport_setting(self) -> ResponsesTransport:
        profile = self.provider_profile
        if profile is not None and profile.default_transport is not None:
            return profile.default_transport
        if self.provider in {Provider.RESPONSES, Provider.CODEX_RESPONSES}:
            return RESPONSES_TRANSPORT_AUTO
        return RESPONSES_TRANSPORT_SSE

    def _resolve_transport_setting(self, raw_value: Any, settings: Any) -> ResponsesTransport:
        value = raw_value
        if value is None and settings is not None:
            model_fields_set = getattr(settings, "model_fields_set", set())
            if "transport" in model_fields_set:
                value = getattr(settings, "transport", None)
        if value is None:
            return self._default_transport_setting()

        normalized = strip_casefold(str(value))
        transport_aliases: dict[str, ResponsesTransport] = {
            "ws": RESPONSES_TRANSPORT_WEBSOCKET,
            RESPONSES_TRANSPORT_SSE: RESPONSES_TRANSPORT_SSE,
            RESPONSES_TRANSPORT_WEBSOCKET: RESPONSES_TRANSPORT_WEBSOCKET,
            RESPONSES_TRANSPORT_AUTO: RESPONSES_TRANSPORT_AUTO,
        }
        normalized_transport = transport_aliases.get(normalized)
        if normalized_transport is not None:
            return normalized_transport

        default_transport = self._default_transport_setting()
        self.logger.warning(
            f"Invalid Responses transport setting; defaulting to {default_transport}",
            data={"transport": value},
        )
        return default_transport

    def _supports_websocket_transport(self) -> bool:
        """Provider-level websocket support flag (opt-in while experimental)."""
        return True

    def _validate_transport_support(
        self,
        model_name: str | None,
        transport: ResponsesTransport,
    ) -> None:
        if transport not in RESPONSES_WS_SUPPORTED_TRANSPORTS:
            return

        model_to_check = model_name or self.default_request_params.model
        if not model_to_check:
            raise ModelConfigError("WebSocket transport requires a resolved model name.")

        if self.provider == Provider.RESPONSES:
            if not self._supports_websocket_transport():
                raise ModelConfigError(
                    "WebSocket transport is experimental and not enabled for this provider."
                )
            return

        response_transports = self._get_model_response_transports(model_to_check)
        if not response_transports or RESPONSES_TRANSPORT_WEBSOCKET not in response_transports:
            raise ModelConfigError(
                f"Transport '{transport}' is not supported for model '{model_to_check}'."
            )
        websocket_providers = self._get_model_response_websocket_providers(model_to_check)
        if websocket_providers is not None and self.provider not in websocket_providers:
            raise ModelConfigError(
                f"Transport '{transport}' is not supported for model '{model_to_check}' "
                f"with provider '{self.provider.value}'."
            )
        if not self._supports_websocket_transport():
            raise ModelConfigError(
                "WebSocket transport is experimental and not enabled for this provider."
            )

    def _effective_transport(self) -> ResponsesTransport:
        return self._transport

    def _base_responses_url(self) -> str:
        return self._base_url() or DEFAULT_RESPONSES_BASE_URL

    def _uses_extended_stream_timeouts(self) -> bool:
        if self.provider != Provider.RESPONSES:
            return False
        effective_url = self._base_url() or (os.getenv("OPENAI_BASE_URL") or "").strip() or None
        return is_custom_openai_base_url(effective_url)

    def get_request_params(self, request_params: RequestParams | None = None) -> RequestParams:
        resolved = super().get_request_params(request_params)
        if self._uses_extended_stream_timeouts():
            return apply_extended_stream_idle_timeout(resolved)
        return resolved

    def _stream_start_timeout(self, request_params: RequestParams) -> float | None:
        if self._uses_extended_stream_timeouts():
            return resolve_extended_stream_start_timeout(request_params)
        return request_params.streaming_timeout

    def _build_websocket_headers(self) -> dict[str, str]:
        return build_ws_headers(api_key=self._api_key(), default_headers=self._default_headers())

    def _prepare_websocket_arguments(self, arguments: dict[str, Any]) -> None:
        """Apply provider-specific per-request websocket metadata."""

    def _websocket_max_age_seconds(self) -> float:
        """Rotate connections at safe request boundaries before the provider lifetime limit."""
        return 55 * 60.0

    def _websocket_keepalive_options(self) -> ResponsesWebSocketKeepaliveOptions:
        return {}

    async def _create_websocket_connection(
        self,
        url: str,
        headers: dict[str, str],
        timeout_seconds: float | None,
    ) -> ManagedWebSocketConnection:
        return await connect_websocket(
            url=url,
            headers=headers,
            timeout_seconds=timeout_seconds,
            keepalive_options=self._websocket_keepalive_options(),
            ssl_context=self._provider_ssl_context if url.lower().startswith("wss://") else None,
        )

    def _new_ws_request_planner(self) -> ResponsesWsRequestPlanner:
        return StatefulContinuationResponsesWsPlanner()

    def _websocket_retry_diagnostics(
        self,
        connection: ManagedWebSocketConnection,
        error: ResponsesWebSocketError,
    ) -> dict[str, Any]:
        now = asyncio.get_running_loop().time()
        idle_age_seconds: float | None = None
        if connection.last_used_monotonic > 0.0:
            idle_age_seconds = max(0.0, now - connection.last_used_monotonic)

        websocket = connection.websocket
        close_code = getattr(websocket, "close_code", None)
        exception_obj = websocket.exception()

        diagnostics: dict[str, Any] = {
            "stream_started": error.stream_started,
            "session_closed": connection.session.closed,
            "websocket_closed": websocket.closed,
            "websocket_close_code": close_code,
            "websocket_exception": type(exception_obj).__name__ if exception_obj else None,
        }
        if idle_age_seconds is not None:
            diagnostics["idle_age_seconds"] = round(idle_age_seconds, 3)
        return diagnostics

    def _ws_input_count(self, payload: dict[str, Any]) -> int | None:
        input_items = payload.get("input")
        if not isinstance(input_items, list):
            return None
        return len(input_items)

    def _payload_size_bytes(self, payload: dict[str, Any]) -> int | None:
        try:
            compact = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        except Exception:
            return None
        return len(compact.encode("utf-8"))

    def _report_ws_request_plan(
        self,
        *,
        model_name: str,
        ws_url: str,
        planned_request: Any,
        full_arguments: dict[str, Any],
        reused_existing_connection: bool,
    ) -> None:
        continuation_id = planned_request.arguments.get("previous_response_id")
        request_mode: Literal["create", "continuation"] = (
            "continuation" if isinstance(continuation_id, str) and continuation_id else "create"
        )
        self._last_ws_request_mode = request_mode
        sent_input_count = self._ws_input_count(planned_request.arguments)
        full_input_count = self._ws_input_count(full_arguments)
        sent_payload_bytes = self._payload_size_bytes(planned_request.arguments)
        full_payload_bytes = self._payload_size_bytes(full_arguments)
        payload_saved_bytes: int | None = None
        payload_saved_ratio: float | None = None
        if sent_payload_bytes is not None and full_payload_bytes and full_payload_bytes > 0:
            payload_saved_bytes = max(0, full_payload_bytes - sent_payload_bytes)
            payload_saved_ratio = payload_saved_bytes / full_payload_bytes

        self.logger.info(
            "Responses websocket request plan",
            data={
                "model": model_name,
                "url": ws_url,
                "request_type": planned_request.event_type,
                "request_mode": request_mode,
                "reused_connection": reused_existing_connection,
                "sent_input_items": sent_input_count,
                "total_input_items": full_input_count,
                "sent_payload_bytes": sent_payload_bytes,
                "total_payload_bytes": full_payload_bytes,
                "payload_saved_bytes": payload_saved_bytes,
                "payload_saved_ratio": payload_saved_ratio,
                "uses_previous_response_id": request_mode == "continuation",
                "previous_response_id": continuation_id if request_mode == "continuation" else None,
            },
        )

        if not self._ws_debug_inline:
            return

        try:
            from rich.text import Text

            item_counts = ""
            if sent_input_count is not None and full_input_count is not None:
                item_counts = f" {sent_input_count}/{full_input_count} items"
            byte_counts = ""
            if sent_payload_bytes is not None and full_payload_bytes is not None:
                if payload_saved_bytes is not None and payload_saved_ratio is not None:
                    percent_saved = round(payload_saved_ratio * 100.0)
                    byte_counts = (
                        f" {sent_payload_bytes}/{full_payload_bytes}B ({percent_saved}% saved)"
                    )
                else:
                    byte_counts = f" {sent_payload_bytes}/{full_payload_bytes}B"
            prev_suffix = f" prev={continuation_id}" if request_mode == "continuation" else ""
            reuse_suffix = " reused-conn" if reused_existing_connection else ""
            self.display.show_status_message(
                Text.from_markup(
                    f"[dim]WS {request_mode}{item_counts}{byte_counts}{prev_suffix}{reuse_suffix}[/dim]"
                )
            )
        except Exception:
            # UI status notification should never affect completion flow.
            pass

    def _resolve_reasoning_effort(self) -> str | None:
        return resolve_openai_reasoning_effort(
            self, self.reasoning_effort, self._default_reasoning_effort(), "Responses"
        )

    def _default_reasoning_effort(self) -> str:
        """The model's route-specific default effort (shown by /model), else ``medium``."""
        spec = self.reasoning_effort_spec
        if spec is not None and spec.default is not None and spec.default.kind == "effort":
            return str(spec.default.value)
        return DEFAULT_REASONING_EFFORT

    def _initialize_default_params(self, kwargs: dict[str, Any]) -> RequestParams:
        profile = self.provider_profile
        default_model = profile.default_model if profile is not None else DEFAULT_RESPONSES_MODEL
        return self._initialize_default_params_with_model_fallback(kwargs, default_model)

    def _initialize_base_default_params(self, kwargs: dict[str, Any]) -> RequestParams:
        params = super()._initialize_base_default_params(kwargs)
        # The catalog ceiling goes on the wire, but isn't a caller-supplied limit.
        params.model_fields_set.discard("max_tokens")
        return params

    def _provider_config_fallback_sections(self) -> tuple[str, ...]:
        profile = self.provider_profile
        if profile is not None:
            return profile.config_fallback_sections
        return ("openai",)

    def _openai_settings(self):
        return self._get_provider_config()

    @property
    def web_search_supported(self) -> bool:
        """Responses-family models currently expose the web_search server tool."""
        profile = self.provider_profile
        if profile is not None:
            return profile.web_search_supported
        return True

    @property
    def web_search_enabled(self) -> bool:
        """Whether Responses web_search is enabled for this LLM instance."""
        resolved_web_search = resolve_web_search(
            self._openai_settings(),
            web_search_override=self._web_search_override,
        )
        return resolved_web_search.enabled

    def set_web_search_enabled(self, value: bool | None) -> None:
        self._web_search_override = value

    @property
    def web_fetch_supported(self) -> bool:
        """Responses-family models do not expose web_fetch."""
        return False

    @property
    def web_fetch_enabled(self) -> bool:
        """Responses-family models do not expose web_fetch."""
        return False

    def set_web_fetch_enabled(self, value: bool | None) -> None:
        super().set_web_fetch_enabled(value)

    @property
    def service_tier_supported(self) -> bool:
        """Responses-family models expose service tier selection."""
        profile = self.provider_profile
        if profile is not None and profile.service_tier_supported is not None:
            return profile.service_tier_supported
        return bool(self.available_service_tiers)

    @property
    def available_service_tiers(self) -> tuple[ResponsesServiceTier, ...]:
        return self._available_service_tiers_for_model(self.default_request_params.model)

    @property
    def service_tier(self) -> ResponsesServiceTier | None:
        return self.default_request_params.service_tier

    def set_service_tier(self, value: ResponsesServiceTier | None) -> None:
        parsed_value = self._parse_service_tier(value)
        if value is not None and parsed_value is None:
            raise ValueError("Current model does not support the requested service tier.")
        if parsed_value is not None and parsed_value not in self.available_service_tiers:
            allowed = ", ".join(self.available_service_tiers) or "standard"
            raise ValueError(
                f"Current model supports only {allowed} or unset (standard) service tier."
            )
        self.default_request_params.service_tier = parsed_value

    def _provider_base_url(self) -> str | None:
        profile = self.provider_profile
        if profile is not None:
            return resolve_profile_base_url(
                self._get_provider_config(),
                default_base_url=profile.default_base_url,
                base_url_env=profile.base_url_env,
            )
        settings = self._openai_settings()
        return settings.base_url if settings else None

    def _provider_default_headers(self) -> dict[str, str] | None:
        settings = self._openai_settings()
        return getattr(settings, "default_headers", None) if settings else None

    async def _prepare_responses_client(
        self, model: str, transport: ResponsesActiveTransport
    ) -> None:
        """Resolve request-scoped provider routing before constructing a client."""

    @property
    def _classify_provider_tls_errors(self) -> bool:
        return True

    def _responses_http_client(self, **kwargs: Any) -> DefaultAioHttpClient:
        base_url = self._base_url() or os.getenv("OPENAI_BASE_URL")
        return DefaultAioHttpClient(**self._provider_http_options(base_url), **kwargs)

    def _responses_client(self) -> AsyncOpenAI:
        from fast_agent.llm.provider.openai.llm_openai import _build_provider_client

        return _build_provider_client(self, self._responses_http_client, AsyncOpenAI)

    def _adjust_schema(self, input_schema: dict[str, Any], model_name: str) -> dict[str, Any]:
        result = (
            sanitize_tool_input_schema(input_schema)
            if should_strip_tool_schema_defaults(model_name)
            else input_schema
        )
        if "properties" in result:
            return result
        result = result.copy()
        result["properties"] = {}
        return result

    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        req_params = self.get_request_params(request_params)
        steering = active_steering(self)
        already_applied = len(steering.messages) if steering else 0
        if steering and already_applied:
            # A transport retry must include already applied user instructions.
            multipart_messages = [*multipart_messages, *steering.messages]

        last_message = multipart_messages[-1]
        if (
            last_message.role == "assistant"
            and last_message.stop_reason != LlmStopReason.CONTINUE
            and not self._keep_warm_request
        ):
            return last_message

        cache_state = None
        model = requested_model(req_params)
        if self._manages_responses_cache(model):
            input_items, cache_state, req_params = prepare_cached_request(
                multipart_messages,
                req_params,
                key=self._responses_prompt_cache_key,
                default_effort=self._resolve_reasoning_effort(),
                provider=self.provider,
                convert=partial(
                    self._convert_message_to_items, native_audio=self._supports_native_audio(model)
                ),
                text_format=self._normalize_text_format(req_params.response_format)
                if req_params.response_format
                else None,
            )
            input_items = self._dedupe_input_items(input_items)
        elif (
            self._resends_astra_effort_after_checkpoint()
            and requested_model(req_params) == ASTRA_MODEL
        ):
            # Copilot sends effort per request (no configuration updates) but must
            # still re-send the request's effort after a checkpoint, before the next
            # user message.
            input_items, _, _ = prepare_cached_input(
                multipart_messages,
                model=ASTRA_MODEL,
                key=self._responses_prompt_cache_key,
                effort=requested_astra_effort(req_params, self._resolve_reasoning_effort()),
                convert=self._convert_message_to_items,
            )
            input_items = self._dedupe_input_items(input_items)
        else:
            input_items = self._convert_to_provider_format(multipart_messages)
        if not input_items:
            input_items = [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": ""}],
                }
            ]

        try:
            response = await self._responses_completion(input_items, req_params, tools)
        finally:
            # Each automatic continuation inherits this request's settings.
            # Preserve them even if the successor disconnects and we retry.
            if steering and cache_state:
                for message in steering.messages[already_applied:]:
                    if message.role == "assistant":
                        cache_state.attach(message)
        if cache_state is not None:
            cache_state.attach(response)
        return response

    @property
    def compaction_support(self) -> CompactionSupport:
        return (
            CompactionSupport.ON_DEMAND
            if self._native_compaction_enabled()
            else CompactionSupport.CLIENT
        )

    def _supports_native_audio(self, model: object = None) -> bool:
        if self.provider not in {Provider.RESPONSES, Provider.CODEX_RESPONSES, Provider.COPILOT}:
            return False
        params = (
            self._get_model_params(model)
            if isinstance(model, str) and model != self.model_name
            else self.resolved_model.model_params
        )
        return params is not None and any(
            mime in params.tokenizes for mime in RESPONSES_AUDIO_MIME_TYPES
        )

    def _replays_native_compaction(self) -> bool:
        # Other providers also instantiate this base class directly.
        return self.provider is Provider.RESPONSES

    def _accepts_checkpoint_origin(self, origin: str | None) -> bool:
        # Verified live: Copilot's and xAI's compaction items use route-bound ids and
        # encryption that OpenAI's routes reject; Responses and Codex Responses items
        # are readable on all three OpenAI routes.
        if origin in _ROUTE_BOUND_CHECKPOINT_ORIGINS:
            return origin == self.provider.config_name
        return True

    def _manages_responses_cache(self, model: object) -> bool:
        """Routes sending a prompt cache key and configuration updates for ``model``."""
        del model
        return self.provider in {Provider.RESPONSES, Provider.CODEX_RESPONSES}

    def _resends_astra_effort_after_checkpoint(self) -> bool:
        """Routes that re-send effort without the OpenAI cache configuration contract."""
        return False

    def _native_compaction_enabled(self) -> bool:
        """Only routes verified to accept ``compaction_trigger``.

        The model string's ``compaction=`` wins over the route's ``native_compaction``
        setting, which defaults on even when the route has no config section.
        """
        if not self._replays_native_compaction():
            return False
        if self.compaction_mode is not None:
            return self.compaction_mode == "native"
        return self._native_compaction_setting()

    def _native_compaction_setting(self) -> bool:
        settings = self._get_provider_config()
        if isinstance(settings, ResponsesProviderSettingsBase):
            return settings.native_compaction
        return NATIVE_COMPACTION_DEFAULT

    async def native_compaction(self, messages: list[PromptMessageExtended]) -> NativeCompaction:
        """Compact ``messages`` with a final ``compaction_trigger`` input item.

        Runs through ``generate`` (retries, timing, usage channels, transport) with no
        tools; the API returns only opaque ``compaction`` items, no reply.
        """
        trigger = PromptMessageExtended(
            role="user",
            content=[],
            channels={
                OPENAI_COMPACTION_TRIGGER: [TextContent(type="text", text="compaction_trigger")]
            },
        )
        response = await self.generate([*messages, trigger], None, tools=None)
        channels = response.channels or {}
        items = channels.get(OPENAI_COMPACTION_ITEMS)
        if not items:
            raise RuntimeError(
                f"{self.NATIVE_COMPACTION_VENDOR} compaction returned no compaction item"
                + (f" (stop reason: {response.stop_reason})" if response.stop_reason else "")
            )
        parsed_items = self._compaction_input_items({OPENAI_COMPACTION_ITEMS: items})
        opaque_bytes = sum(len(item["encrypted_content"]) for item in parsed_items)
        checkpoint = {OPENAI_COMPACTION_ITEMS: list(items)}
        state = read_cache_state(response)
        if state and state.deadline:
            checkpoint[CACHE_STATE_CHANNEL] = list(channels[CACHE_STATE_CHANNEL])
        return NativeCompaction(
            strategy=CompactionStrategy.OPENAI_COMPACTION,
            opaque_bytes=opaque_bytes,
            request=self.NATIVE_COMPACTION_REQUEST,
            response=response,
            checkpoint_channels=checkpoint,
            description=(
                f"{self.NATIVE_COMPACTION_VENDOR} compaction checkpoint ({len(items)} encrypted item"
                f"{'s' if len(items) != 1 else ''}). The provider restores the compacted "
                "context from it; it is not human-readable."
            ),
        )

    def _build_web_search_tool(
        self,
        resolved_web_search: ResolvedOpenAIWebSearch,
    ) -> dict[str, Any] | None:
        return build_web_search_tool(resolved_web_search)

    def _build_declared_tools_payload(
        self,
        tools: list[Tool] | None,
        model: str,
    ) -> list[dict[str, Any]]:
        tools_payload: list[dict[str, Any]] = []
        for tool in tools or []:
            custom_payload = get_openai_responses_custom_tool_payload(tool)
            if custom_payload is not None:
                tools_payload.append(custom_payload)
                continue

            tools_payload.append(
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": self._adjust_schema(tool.input_schema, model),
                    "strict": False,
                }
            )
        return tools_payload

    def _tools_payload(self, base_args: dict[str, Any]) -> list[dict[str, Any]]:
        tools_payload = base_args.setdefault("tools", [])
        if not isinstance(tools_payload, list):
            tools_payload = []
            base_args["tools"] = tools_payload
        return tools_payload

    def _append_provider_managed_tools(self, base_args: dict[str, Any]) -> None:
        if not self.provider_managed_mcp_state.has_servers():
            return
        if self.provider != Provider.RESPONSES:
            raise ModelConfigError(
                "Provider-managed MCP is not supported for this Responses-family provider."
            )

        tools_payload = self._tools_payload(base_args)
        tools_payload.extend(
            build_openai_provider_managed_mcp_tools(self.provider_managed_mcp_state)
        )
        if self._needs_tool_search_for_deferred_provider_tools(tools_payload):
            tools_payload.append(dict(OPENAI_TOOL_SEARCH_TOOL))

    def _needs_tool_search_for_deferred_provider_tools(
        self,
        tools_payload: list[dict[str, Any]],
    ) -> bool:
        has_deferred_attachment = any(
            attachment.defer_loading for attachment in self.provider_managed_mcp_state.attachments
        )
        has_tool_search = any(
            isinstance(tool_payload, dict) and tool_payload.get("type") == "tool_search"
            for tool_payload in tools_payload
        )
        return has_deferred_attachment and not has_tool_search

    def _append_web_search_tool(self, base_args: dict[str, Any]) -> None:
        resolved_web_search = resolve_web_search(
            self._openai_settings(),
            web_search_override=self._web_search_override,
        )
        web_search_tool = self._build_web_search_tool(resolved_web_search)
        if web_search_tool is None:
            return

        self._tools_payload(base_args).append(web_search_tool)
        include_payload = base_args.get("include")
        if (
            isinstance(include_payload, list)
            and RESPONSE_INCLUDE_WEB_SEARCH_SOURCES not in include_payload
        ):
            include_payload.append(RESPONSE_INCLUDE_WEB_SEARCH_SOURCES)

    def _apply_response_reasoning(self, base_args: dict[str, Any]) -> None:
        if not self._reasoning:
            return

        effort = self._resolve_reasoning_effort()
        if effort:
            setting = (
                hosted_reasoning()
                if self.provider is Provider.RESPONSES and effort == "persistent"
                else {"effort": effort}
            )
            base_args["reasoning"] = {"summary": "auto", **setting}

    def _apply_response_max_tokens(
        self,
        base_args: dict[str, Any],
        request_params: RequestParams,
    ) -> None:
        if request_params.max_tokens is None:
            return

        max_tokens = request_params.max_tokens
        if max_tokens < MIN_RESPONSES_MAX_TOKENS:
            self.logger.debug(
                "Clamping max_output_tokens to Responses minimum",
                data={
                    "requested": max_tokens,
                    "minimum": MIN_RESPONSES_MAX_TOKENS,
                },
            )
            max_tokens = MIN_RESPONSES_MAX_TOKENS
        base_args["max_output_tokens"] = max_tokens

    def _apply_response_text_options(
        self,
        base_args: dict[str, Any],
        request_params: RequestParams,
    ) -> None:
        if request_params.response_format:
            base_args["text"] = {
                "format": self._normalize_text_format(request_params.response_format)
            }

        text_verbosity_spec = self.text_verbosity_spec
        if not text_verbosity_spec:
            return

        text_payload = base_args.get("text")
        if not isinstance(text_payload, dict):
            text_payload = {}
        text_payload["verbosity"] = self.text_verbosity or text_verbosity_spec.default
        base_args["text"] = text_payload

    def _apply_response_service_tier(
        self,
        base_args: dict[str, Any],
        request_params: RequestParams,
        model: str,
    ) -> None:
        service_tier = self._resolve_service_tier(request_params, model)
        if service_tier is not None:
            base_args["service_tier"] = self._map_service_tier_to_wire_value(service_tier)

    def _turn_scoped_instructions(self, model: str) -> bool:
        params = self._get_model_params(model)
        return params is not None and params.responses_turn_scoped_instructions

    def _build_response_args(
        self,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list[Tool] | None,
    ) -> dict[str, Any]:
        model = request_params.model or self.default_request_params.model or DEFAULT_RESPONSES_MODEL
        base_args: dict[str, Any] = {
            "model": model,
            "input": input_items,
            "store": False,
            "include": [RESPONSE_INCLUDE_REASONING],
            "parallel_tool_calls": request_params.parallel_tool_calls,
        }
        if self.provider in {Provider.RESPONSES, Provider.CODEX_RESPONSES}:
            base_args["prompt_cache_key"] = self._responses_prompt_cache_key

        system_prompt = self.instruction or request_params.system_prompt
        if system_prompt and self._turn_scoped_instructions(model):
            base_args["input"] = [developer_message_item(system_prompt), *input_items]
        elif system_prompt:
            base_args["instructions"] = system_prompt

        tools_payload = self._build_declared_tools_payload(tools, model)
        if tools_payload:
            base_args["tools"] = tools_payload

        if request_params.sampling_tool_choice is None:
            self._append_provider_managed_tools(base_args)
            self._append_web_search_tool(base_args)
        self._apply_response_reasoning(base_args)
        self._apply_response_max_tokens(base_args, request_params)
        self._apply_response_text_options(base_args, request_params)
        self._apply_response_service_tier(base_args, request_params, model)

        arguments = self.prepare_provider_arguments(
            base_args, request_params, self.RESPONSES_EXCLUDE_FIELDS
        )
        if self.provider is Provider.RESPONSES and is_hosted_request(arguments):
            self._tools_payload(arguments).append({"type": "clock"})
            if RESPONSE_INCLUDE_REASONING not in arguments["include"]:
                arguments["include"].append(RESPONSE_INCLUDE_REASONING)
        if request_params.sampling_tool_choice is not None and tools_payload:
            arguments["tool_choice"] = request_params.sampling_tool_choice
        return arguments

    def _responses_completion_context(
        self,
        request_params: RequestParams,
        tools: list[Tool] | None = None,
    ) -> _ResponsesCompletionContext:
        model_name = (
            request_params.model or self.default_request_params.model or DEFAULT_RESPONSES_MODEL
        )
        transport = self._effective_transport()
        self._validate_transport_support(model_name, transport)
        display_model = (
            f"{model_name} [ws]" if transport in RESPONSES_WS_SUPPORTED_TRANSPORTS else model_name
        )
        return _ResponsesCompletionContext(
            model_name=model_name,
            literal_tool=literal_tool_match(tools),
            transport=transport,
            display_model=display_model,
            requested_service_tier=self._resolve_service_tier(request_params, model_name),
            hosted_persistent=self.provider is Provider.RESPONSES
            and is_hosted_request(request_params.metadata or {}),
        )

    def _reset_responses_transport_diagnostics(self) -> None:
        self._last_ws_request_type = None
        self._last_ws_request_mode = None
        self._last_ws_turn_outcome = None
        self._last_ws_phase_timings_ms = None
        self._last_stream_timing = None

    async def _run_responses_transport(
        self,
        *,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list[Tool] | None,
        context: _ResponsesCompletionContext,
    ) -> _ResponsesCompletionResult:
        if context.transport == RESPONSES_TRANSPORT_SSE:
            response, streamed_summary, normalized_input = await self._responses_completion_sse(
                input_items=input_items,
                request_params=request_params,
                tools=tools,
                model_name=context.model_name,
            )
            self._last_transport_used = RESPONSES_TRANSPORT_SSE
            return _ResponsesCompletionResult(response, streamed_summary, normalized_input)

        # A server-created continuation can finalize a response before this call returns.
        self._last_transport_used = RESPONSES_TRANSPORT_WEBSOCKET
        try:
            response, streamed_summary, normalized_input = await self._responses_completion_ws(
                input_items=input_items,
                request_params=request_params,
                tools=tools,
                model_name=context.model_name,
            )
            return _ResponsesCompletionResult(response, streamed_summary, normalized_input)
        except ResponsesWebSocketError as error:
            if (
                context.transport != RESPONSES_TRANSPORT_AUTO
                or self._responses_replacement_pending()
                or error.stream_started
                or error.error_code == DEADLINE_EXCEEDED
                or provider_policy_code(error)
            ):
                raise
            return await self._run_responses_sse_fallback(
                input_items=input_items,
                request_params=request_params,
                tools=tools,
                context=context,
                error=error,
            )

    async def _run_responses_sse_fallback(
        self,
        *,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list[Tool] | None,
        context: _ResponsesCompletionContext,
        error: ResponsesWebSocketError,
    ) -> _ResponsesCompletionResult:
        self.logger.warning(
            "WebSocket transport failed before stream start; falling back to SSE "
            "(auto transport safeguard)",
            data={
                "model": context.model_name,
                "requested_transport": context.transport,
                "error_type": type(error).__name__,
                "status": error.status,
            },
        )
        self._show_responses_sse_fallback_status()
        self._record_provider_retry(error)
        response, streamed_summary, normalized_input = await self._responses_completion_sse(
            input_items=input_items,
            request_params=request_params,
            tools=tools,
            model_name=context.model_name,
        )
        self._last_transport_used = RESPONSES_TRANSPORT_SSE
        return _ResponsesCompletionResult(response, streamed_summary, normalized_input)

    def _show_responses_sse_fallback_status(self) -> None:
        try:
            from rich.text import Text

            self.display.show_status_message(
                Text.from_markup(
                    "[yellow]⚠ WebSocket transport unavailable for this turn; using SSE fallback.[/yellow]"
                )
            )
        except Exception:
            pass

    @staticmethod
    def _add_response_channel(
        channels: dict[str, list[ContentBlock]] | None,
        name: str,
        blocks: list[ContentBlock],
    ) -> dict[str, list[ContentBlock]] | None:
        if not blocks:
            return channels
        if channels is None:
            channels = {}
        channels[name] = blocks
        return channels

    def _responses_reasoning_channels(
        self,
        response: Any,
        streamed_summary: list[str],
    ) -> dict[str, list[ContentBlock]] | None:
        channels: dict[str, list[ContentBlock]] | None = None
        channels = self._add_response_channel(
            channels, REASONING, self._extract_reasoning_summary(response, streamed_summary)
        )
        channels = self._add_response_channel(
            channels, OPENAI_REASONING_ENCRYPTED, self._extract_encrypted_reasoning(response)
        )
        compaction_blocks = self._capture_compaction_blocks(
            response, origin=self.provider.config_name
        )
        channels = self._add_response_channel(channels, OPENAI_COMPACTION_ITEMS, compaction_blocks)
        if compaction_blocks:
            channels = self._add_response_channel(
                channels, FAST_AGENT_PROVIDER_CHECKPOINT, provider_checkpoint_marker("openai")
            )
        return channels

    def _responses_raw_item_channels(
        self,
        response: Any,
        channels: dict[str, list[ContentBlock]] | None,
    ) -> tuple[dict[str, list[ContentBlock]] | None, Any]:
        assistant_message_items, message_phase = self._extract_raw_assistant_message_items(response)
        channels = self._add_response_channel(
            channels, OPENAI_ASSISTANT_MESSAGE_ITEMS, assistant_message_items
        )
        channels = self._add_response_channel(
            channels,
            OPENAI_MCP_LIST_TOOLS_ITEMS,
            self._extract_raw_mcp_list_tools_items(response),
        )
        return channels, message_phase

    def _responses_diagnostics_channels(
        self,
        channels: dict[str, list[ContentBlock]] | None,
        *,
        end_turn: bool | None = None,
    ) -> dict[str, list[ContentBlock]] | None:
        tool_call_diagnostics = self._consume_tool_call_diagnostics()
        diagnostics_payload = dict(tool_call_diagnostics) if tool_call_diagnostics else None
        transport_diagnostics = self._transport_diagnostics_payload()
        if diagnostics_payload is not None:
            diagnostics_payload.update(transport_diagnostics)
        elif (
            self._last_transport_used == RESPONSES_TRANSPORT_WEBSOCKET
            or self._last_stream_timing is not None
        ):
            diagnostics_payload = transport_diagnostics

        if end_turn is not None:
            diagnostics_payload = diagnostics_payload or {}
            diagnostics_payload["end_turn"] = end_turn
        if not diagnostics_payload:
            return channels
        return self._add_response_channel(
            channels,
            RESPONSES_DIAGNOSTICS_CHANNEL,
            [TextContent(type="text", text=json.dumps(diagnostics_payload))],
        )

    def _responses_server_tool_channels(
        self,
        response: Any,
        channels: dict[str, list[ContentBlock]] | None,
    ) -> dict[str, list[ContentBlock]] | None:
        server_tool_payloads, citation_payloads = self._extract_server_tool_metadata(response)
        channels = self._add_response_channel(
            channels, ANTHROPIC_SERVER_TOOLS_CHANNEL, server_tool_payloads
        )
        return self._add_response_channel(channels, ANTHROPIC_CITATIONS_CHANNEL, citation_payloads)

    @staticmethod
    def _responses_content_blocks(response: Any) -> list[ContentBlock]:
        response_content_blocks: list[ContentBlock] = []
        for output_item in getattr(response, "output", []) or []:
            if getattr(output_item, "type", None) != "message":
                continue
            response_content_blocks.extend(
                TextContent(
                    type="text",
                    text=(
                        getattr(part, "refusal", "")
                        if getattr(part, "type", None) == "refusal"
                        else getattr(part, "text", "")
                    ),
                )
                for part in getattr(output_item, "content", []) or []
                if getattr(part, "type", None) in {"output_text", "refusal"}
            )

        if not response_content_blocks:
            output_text = raw_response_output_text(response)
            if output_text:
                response_content_blocks.append(TextContent(type="text", text=output_text))
        return response_content_blocks

    def _finalize_response(
        self,
        response: Any,
        streamed_summary: list[str],
        context: _ResponsesCompletionContext | _ResponsesWsContext,
    ) -> PromptMessageExtended:
        """Build the assistant message and record the receipt for one billed response."""
        channels = self._responses_reasoning_channels(response, streamed_summary)
        stop_reason = self._map_response_stop_reason(response)
        if context.hosted_persistent:
            channels = self._add_response_channel(
                channels, OPENAI_PERSISTENT_OUTPUT, capture_output(response.output)
            )
        tool_call_metadata: list[ContentBlock] = []
        tool_calls = (
            None
            if stop_reason in (LlmStopReason.SAFETY, LlmStopReason.TIMEOUT)
            else self._extract_tool_calls(
                response, replay_metadata=tool_call_metadata, literal_tool=context.literal_tool
            )
        )
        channels = self._add_response_channel(
            channels, OPENAI_TOOL_CALL_METADATA, tool_call_metadata
        )
        channels, message_phase = self._responses_raw_item_channels(response, channels)
        # end_turn is a provider extension, not a typed SDK Response field.
        end_turn = getattr(response, "end_turn", None)
        channels = self._responses_diagnostics_channels(
            channels, end_turn=end_turn if isinstance(end_turn, bool) else None
        )
        channels = self._responses_server_tool_channels(response, channels)

        if getattr(response, "usage", None):
            self._record_usage(
                response.usage,
                context.model_name,
                requested_service_tier=context.requested_service_tier,
                service_tier=getattr(response, "service_tier", None),
            )
        content = self._responses_content_blocks(response)
        if stop_reason == LlmStopReason.TIMEOUT:
            content.append(TextContent(type="text", text=DEADLINE_MESSAGE))
        return PromptMessageExtended(
            role="assistant",
            content=content,
            tool_calls=tool_calls,
            channels=channels,
            stop_reason=(LlmStopReason.TOOL_USE if tool_calls else stop_reason),
            phase=message_phase,
        )

    def _finalize_responses_completion(
        self,
        *,
        result: _ResponsesCompletionResult,
        context: _ResponsesCompletionContext,
    ) -> PromptMessageExtended:
        response = result.response
        if response is None:
            raise RuntimeError("Responses stream did not return a final response")

        self._log_chat_finished(model=context.model_name)
        message = self._finalize_response(response, result.streamed_summary, context)
        self.history.set(result.input_items)

        if is_empty_completion(message):
            usage = response.usage
            attach_empty_completion_diagnostics(
                message,
                EmptyCompletionDiagnostics(
                    finish_reason=(
                        response.incomplete_details.reason
                        if response.status == "incomplete"
                        and response.incomplete_details is not None
                        else response.status
                    ),
                    completion_tokens=usage.output_tokens if usage is not None else None,
                    reasoning_tokens=(
                        usage.output_tokens_details.reasoning_tokens
                        if usage is not None and usage.output_tokens_details is not None
                        else None
                    ),
                    reasoning_chars=(
                        sum(len(part) for part in result.streamed_summary)
                        if result.streamed_summary
                        else sum(
                            len(block.text)
                            for block in (message.channels or {}).get(REASONING, ())
                            if isinstance(block, TextContent)
                        )
                    ),
                    streamed=True,
                ),
            )
        return message

    @staticmethod
    def _is_empty_responses_completion(message: PromptMessageExtended) -> bool:
        return is_empty_completion(message)

    def _empty_responses_error(
        self,
        *,
        context: _ResponsesCompletionContext,
        attempts: tuple[EmptyCompletionDiagnostics, ...] = (),
        retry_error: Exception | None = None,
    ) -> PromptMessageExtended:
        if retry_error is None:
            error: Exception = EmptyCompletionError(attempts)
        else:
            error = RuntimeError(
                f"OpenAI Responses retry after an empty response failed: {retry_error}"
            )
        self.logger.error(
            str(error),
            data={
                "model": context.model_name,
                "transport": self._last_transport_used or "unknown",
                "empty_completion_attempts": [asdict(a) for a in attempts],
            },
        )
        return build_stream_failure_response(self.provider, error, context.model_name)

    async def _responses_completion(
        self,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list[Tool] | None = None,
    ) -> PromptMessageExtended:
        context = self._responses_completion_context(request_params, tools)
        self._log_chat_progress(self.chat_turn(), model=context.display_model)
        self._reset_responses_transport_diagnostics()
        try:
            result = await self._run_responses_transport(
                input_items=input_items,
                request_params=request_params,
                tools=tools,
                context=context,
            )
        except (ResponsesWebSocketError, APIError) as error:
            code = error.error_code if isinstance(error, ResponsesWebSocketError) else error.code
            if not context.hosted_persistent or code != DEADLINE_EXCEEDED:
                raise
            return Prompt.assistant(DEADLINE_MESSAGE, stop_reason=LlmStopReason.TIMEOUT)
        except asyncio.CancelledError:
            return Prompt.assistant(
                TextContent(type="text", text=""),
                stop_reason=LlmStopReason.CANCELLED,
            )
        message = self._finalize_responses_completion(result=result, context=context)
        if self._keep_warm_request or not self._is_empty_responses_completion(message):
            return message

        # Repeating the original input would discard an applied steer.
        steering = active_steering(self)
        if self._responses_replacement_pending() or (steering and steering.messages):
            return self._empty_responses_error(
                context=context, attempts=(empty_completion_diagnostics(message),)
            )
        self._record_retried_completion(Prompt.assistant("", stop_reason=LlmStopReason.END_TURN))
        diagnostics = empty_completion_diagnostics(message)
        self.logger.warning(
            "OpenAI Responses returned no assistant content or tool calls; retrying once",
            data={
                "model": context.model_name,
                "transport": self._last_transport_used or "unknown",
                "empty_completion": asdict(diagnostics),
            },
        )
        self._reset_responses_transport_diagnostics()
        try:
            retry_result = await self._run_responses_transport(
                input_items=input_items,
                request_params=request_params,
                tools=tools,
                context=context,
            )
        except asyncio.CancelledError:
            return Prompt.assistant(
                TextContent(type="text", text=""),
                stop_reason=LlmStopReason.CANCELLED,
            )

        retry_message = self._finalize_responses_completion(
            result=retry_result,
            context=context,
        )
        if self._is_empty_responses_completion(retry_message):
            retry_message = self._empty_responses_error(
                context=context,
                attempts=(diagnostics, empty_completion_diagnostics(retry_message)),
            )
        append_retry_channel(retry_message, [self._empty_completion_retry(diagnostics)])
        return retry_message

    def _responses_image_budget(self, *, overhead_bytes: int = 0) -> ImageBudget | None:
        del overhead_bytes
        return None

    def _responses_body_overhead(
        self,
        input_items: list[dict[str, Any]],
        request_params: RequestParams | None,
        tools: list[Tool] | None,
    ) -> int:
        if request_params is None or not has_responses_images(input_items):
            return 0
        shell_args = self._build_response_args([], request_params, tools)
        shell_args.pop("extra_headers", None)
        extra_body = shell_args.pop("extra_body", None)
        if isinstance(extra_body, Mapping):
            shell_args.update(extra_body)
        wire_shell = _strip_omit_values(shell_args)
        return max(0, request_bytes(wire_shell) - request_bytes({"input": []}))

    async def _normalize_request_files(
        self,
        client: AsyncOpenAI,
        input_items: list[dict[str, Any]],
        *,
        display_model: str,
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> tuple[list[dict[str, Any]], ImageFitReport | None]:
        normalized, uploaded = await run_with_upload_progress(
            lambda: self._normalize_input_files(client, input_items),
            partial(self._log_upload_progress, model=display_model),
        )
        if uploaded:
            # Uploads run after the Sending event here; restore it for the request.
            self._log_chat_progress(self.chat_turn(), model=display_model)
        report = None
        if self._responses_image_budget() is not None:
            overhead = self._responses_body_overhead(normalized, request_params, tools)
            budget = self._responses_image_budget(overhead_bytes=overhead)
            assert budget is not None
            fitted, report = self._image_fitter.fit({"input": normalized}, budget)
            if report.changed:
                self.logger.info(
                    "Fitted inline images to Responses request budget",
                    data={
                        "model": display_model,
                        "images": report.images,
                        "resized": report.resized,
                        "reencoded": report.reencoded,
                        "omitted": report.omitted,
                        "request_bytes_before": report.request_bytes_before,
                        "request_bytes_after": report.request_bytes_after,
                        "dimensions": report.dimensions,
                    },
                )
                normalized = fitted["input"]
        return normalized, report

    def _open_responses_sse_request(self, client: AsyncOpenAI, request: _ResponsesSseRequest):
        self.logger.debug("Responses request", data=request.arguments)
        _save_stream_request(request.capture_filename, request.arguments)
        self._record_image_fit(
            request.image_report,
            wire_format="responses",
            trigger=request.image_trigger,
        )
        return self._response_sse_stream(
            client=client,
            arguments=guarded_arguments(
                request.arguments, self.usage_accumulator.current_request()
            ),
            timeout_seconds=request.timeout_seconds,
        )

    async def _read_responses_attempt(
        self,
        stream: Any,
        model: str,
        capture_filename: Any,
        timeout: float | None,
        transport: ResponsesActiveTransport,
    ) -> tuple[Any, list[str]]:
        try:
            result = await self._process_stream(stream, model, capture_filename)
        except RepetitionDetected as hit:
            # Seal the attempt before awaiting stream shutdown. A cleanup exception
            # must not turn an intervention into a retryable transport error.
            usage = self.usage_accumulator.current_request()
            assert usage and usage.guard and usage.response_id
            rejected_id = usage.response_id
            self._close_failed_attempt(hit)
            usage.guard.last_rejected_id = rejected_id
            self._notify_stream_listeners(StreamChunk(event="rollback"))
            raise
        except Exception as error:
            self._record_stream_outcome(
                stream.timing,
                error=error,
                model=model,
                timeout_seconds=timeout,
                transport=transport,
            )
            raise
        self._record_stream_outcome(
            stream.timing, error=None, model=model, timeout_seconds=timeout, transport=transport
        )
        return result

    def _responses_replacement_pending(self) -> bool:
        usage = self.usage_accumulator.current_request()
        return bool(usage and usage.guard and usage.guard.last_rejected_id)

    async def _guarded_responses(
        self,
        send: Callable[[], Awaitable[tuple[Any, list[str]]]],
        params: RequestParams,
        model: str,
    ) -> tuple[Any, list[str]]:
        """Reuse normalized input. Each send exits its stream/connection scope before replay."""
        usage = self.usage_accumulator.current_request()
        if not usage or not (guard := usage.guard):
            return await send()

        # WebSockets flatten extra_body, so check the original overrides too.
        metadata = params.metadata or {}
        guard.catalog_output_limit = (
            params.max_tokens
            if "max_tokens" not in params.model_fields_set
            and "max_output_tokens" not in metadata
            and "max_output_tokens" not in (metadata.get("extra_body") or {})
            else None
        )
        while True:
            try:
                response, summary = await send()
            except Exception as error:
                if not isinstance(usage.failure, RepetitionDetected):
                    raise
                closed = error is usage.failure
                trace.note(
                    "repetition.cleanup",
                    response_id=guard.last_rejected_id,
                    outcome="closed" if closed else "failed",
                )
                if not closed:
                    raise RepetitionError(
                        "repetition_unsafe_replay", "stream cleanup unconfirmed"
                    ) from error
                if guard.exhaustion_recovery or guard.generation > guard.max_replacements:
                    raise RepetitionError(
                        "repetition_exhausted", "replacement limit reached"
                    ) from None
                if guard.unsafe_replay or not repetition_replay_allowed():
                    raise RepetitionError(
                        "repetition_unsafe_replay", "unsafe Responses request"
                    ) from None
                guard.generation += 1
                guard.prevent_transport_retry = True
                usage.begin_attempt(cause="repetition")
                continue

            if self._map_response_stop_reason(response) == LlmStopReason.MAX_TOKENS:
                skip = guard.length_request_skip
                if guard.unsafe_replay or not repetition_replay_allowed():
                    skip = "unsafe_replay"
                elif params.max_tokens is not None and "max_tokens" in params.model_fields_set:
                    skip = "explicit_limit"
                elif getattr(response, "usage", None) is None:
                    skip = "incomplete_receipt"
                guard.length_recovery_skip = guard.length_exclusion(usage, request_skip=skip)
                if not guard.length_recovery_skip and self._discard_reasoning_exhaustion(
                    usage, requested_service_tier=self._resolve_service_tier(params, model)
                ):
                    usage.begin_attempt(cause="reasoning_exhaustion")
                    continue
            return response, summary

    async def _responses_completion_sse(
        self,
        *,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list[Tool] | None,
        model_name: str,
    ) -> tuple[Any, list[str], list[dict[str, Any]]]:
        try:
            await self._prepare_responses_client(model_name, "sse")
            async with self._responses_client() as client:
                normalized_input, image_report = await self._normalize_request_files(
                    client,
                    input_items,
                    display_model=model_name,
                    request_params=request_params,
                    tools=tools,
                )
                arguments = self._build_response_args(normalized_input, request_params, tools)
                if self._keep_warm_request:
                    if self.provider is Provider.CODEX_RESPONSES:
                        raise PromptCacheWarmError(
                            "Codex accepts keep-warm requests over websocket only."
                        )
                    arguments["prompt_cache_options"] = {
                        **arguments.get("prompt_cache_options", {}),
                        "prewarm": True,
                    }
                capture_filename = _stream_capture_filename(self.chat_turn())
                timeout = request_params.streaming_timeout
                start_timeout = self._stream_start_timeout(request_params)
                if image_report is not None:
                    image_report = align_responses_fit(
                        image_report, normalized_input, arguments["input"]
                    )
                else:
                    # A metadata override replaces the input, not a rewrite of prior slots.
                    source = (request_params.metadata or {}).get("input", input_items)
                    if isinstance(source, list):
                        image_report = responses_image_rewrites(source, arguments["input"])
                request = _ResponsesSseRequest(
                    arguments=arguments,
                    timeout_seconds=start_timeout,
                    capture_filename=capture_filename,
                    image_report=image_report,
                    image_trigger="budget"
                    if image_report is not None and image_report.over_budget is not None
                    else "provider",
                )

                async def send() -> tuple[Any, list[str]]:
                    async with self._open_responses_sse_request(client, request) as stream:
                        timed_stream = with_stream_idle_timeout(
                            stream,
                            idle_timeout_seconds=timeout,
                            first_event_timeout_seconds=start_timeout,
                            is_startup_event=lambda event: event.type in _RESPONSE_STARTUP_EVENTS,
                        )
                        try:
                            return await self._read_responses_attempt(
                                timed_stream,
                                model_name,
                                capture_filename,
                                timeout,
                                RESPONSES_TRANSPORT_SSE,
                            )
                        except RepetitionDetected as hit:
                            # The SDK suppresses close errors during exception unwinding.
                            # Exit normally so a failed close still prevents replay.
                            rejected = hit
                    raise rejected

                response, summary = await self._guarded_responses(send, request_params, model_name)
                return response, summary, normalized_input
        except AuthenticationError as e:
            raise ProviderKeyError(
                "Invalid OpenAI API key",
                "The configured OpenAI API key was rejected.\n"
                "Please check that your API key is valid and not expired.",
            ) from e
        except APIError as error:
            if not is_tls_verification_error(error):
                self.logger.error(
                    "Streaming APIError during Responses completion",
                    data={
                        "error_type": type(error).__name__,
                        "status": getattr(error, "status_code", None),
                    },
                )
            raise

    @asynccontextmanager
    async def _response_sse_stream(
        self,
        *,
        client: AsyncOpenAI,
        arguments: dict[str, Any],
        timeout_seconds: float | None = None,
    ):
        from fast_agent.llm.provider.openai.llm_openai import _openai_streaming_timeout

        async with enter_stream_with_timeout(
            client.responses.stream(**arguments, timeout=_openai_streaming_timeout()),
            timeout_seconds=timeout_seconds,
            timeout_message=f"Responses stream did not start within {timeout_seconds} seconds.",
        ) as stream:
            yield stream

    @staticmethod
    def _record_ws_phase(
        phase_timings: dict[str, float],
        name: str,
        phase_started_at: float,
    ) -> None:
        phase_timings[name] = round((time.perf_counter() - phase_started_at) * 1000.0, 2)

    async def _responses_ws_context(
        self,
        *,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list[Tool] | None,
        model_name: str,
    ) -> _ResponsesWsContext:
        started_at = time.perf_counter()
        phase_timings: dict[str, float] = {}
        self._last_ws_phase_timings_ms = phase_timings

        await self._prepare_responses_client(model_name, "websocket")
        async with self._responses_client() as client:
            phase_started_at = time.perf_counter()
            normalized_input, image_report = await self._normalize_request_files(
                client,
                input_items,
                display_model=f"{model_name} [ws]",
                request_params=request_params,
                tools=tools,
            )
            self._record_ws_phase(phase_timings, "normalize_input", phase_started_at)

        phase_started_at = time.perf_counter()
        arguments = self._build_response_args(normalized_input, request_params, tools)
        request_headers = arguments.pop("extra_headers", None)
        # HTTP SDKs merge extra_body into the JSON body. WebSockets bypass that
        # serialization, so apply the same shallow override/omission semantics
        # before provider metadata hooks and request planning see the wire body.
        extra_body = arguments.pop("extra_body", None)
        if extra_body is not None:
            arguments.update(extra_body)
        arguments = {key: value for key, value in arguments.items() if not isinstance(value, Omit)}
        self._prepare_websocket_arguments(arguments)
        ws_headers = merge_headers_case_insensitive(
            self._build_websocket_headers(),
            request_headers if isinstance(request_headers, dict) else None,
        )
        self._record_ws_phase(phase_timings, "build_args", phase_started_at)
        self.logger.debug("Responses websocket request", data=arguments)
        capture_filename = _stream_capture_filename(self.chat_turn())
        _save_stream_request(capture_filename, arguments)

        return _ResponsesWsContext(
            model_name=model_name,
            literal_tool=literal_tool_match(tools),
            requested_service_tier=self._resolve_service_tier(request_params, model_name),
            normalized_input=normalized_input,
            arguments=arguments,
            capture_filename=capture_filename,
            ws_url=resolve_responses_ws_url(self._base_responses_url()),
            ws_headers=ws_headers,
            timeout=request_params.streaming_timeout,
            started_at=started_at,
            phase_timings=phase_timings,
            image_report=align_responses_fit(image_report, normalized_input, arguments["input"])
            if image_report is not None
            else responses_image_rewrites(input_items, arguments["input"]),
        )

    async def _acquire_responses_ws_attempt(
        self,
        *,
        attempt: int,
        context: _ResponsesWsContext,
    ) -> _ResponsesWsAttemptState:
        async def _create_connection() -> ManagedWebSocketConnection:
            return await self._create_websocket_connection(
                context.ws_url, context.ws_headers, context.timeout
            )

        phase_started_at = time.perf_counter()
        connection, is_reusable = await self._ws_connections.acquire(
            _create_connection,
            reuse_key=websocket_reuse_key(context.ws_url, context.ws_headers),
        )
        self._record_ws_phase(context.phase_timings, "acquire_connection", phase_started_at)
        reused_existing_connection = is_reusable and connection.last_used_monotonic > 0.0
        planner = connection.session_state.request_planner
        if planner is None:
            planner = self._new_ws_request_planner()
            connection.session_state.request_planner = planner
        return _ResponsesWsAttemptState(
            attempt=attempt,
            connection=connection,
            is_reusable=is_reusable,
            reused_existing_connection=reused_existing_connection,
            planner=planner,
            connection_age_at_request_start_seconds=(
                self._ws_connections.connection_age_seconds(connection)
            ),
        )

    async def _run_responses_ws_attempt(
        self,
        *,
        context: _ResponsesWsContext,
        attempt_state: _ResponsesWsAttemptState,
        reconnected: bool,
    ) -> _ResponsesCompletionResult:
        self.logger.info(
            "Using Responses websocket transport",
            data={"model": context.model_name, "url": context.ws_url},
        )
        phase_started_at = time.perf_counter()
        planned_request = attempt_state.planner.plan(
            context.arguments, warmup=self._keep_warm_request
        )
        self._record_ws_phase(context.phase_timings, "plan_request", phase_started_at)
        self._last_ws_request_type = planned_request.event_type
        self._report_ws_request_plan(
            model_name=context.model_name,
            ws_url=context.ws_url,
            planned_request=planned_request,
            full_arguments=context.arguments,
            reused_existing_connection=attempt_state.reused_existing_connection,
        )

        phase_started_at = time.perf_counter()
        usage = self.usage_accumulator.current_request()
        if trace.enabled() and (
            context.image_report is not None or (usage and usage.converter_image_losses)
        ):
            wire_input = planned_request.arguments.get("input")
            full_input = context.arguments.get("input")
            wire_items = wire_input if isinstance(wire_input, list) else []
            # The stateful planner only removes a leading prefix, including replayed
            # assistant items. Use its item offset, not a digest match or image count.
            skipped_items = len(full_input) - len(wire_items) if isinstance(full_input, list) else 0
            self._record_image_fit(
                context.image_report,
                wire_format="responses",
                trigger="reconnect"
                if reconnected
                else (
                    "budget"
                    if context.image_report is not None
                    and context.image_report.over_budget is not None
                    else "provider"
                ),
                transmitted=image_slots(wire_items, "responses"),
                skipped_items=skipped_items,
            )
        planned_request = replace(
            planned_request, arguments=guarded_arguments(planned_request.arguments, usage)
        )
        await send_response_request(attempt_state.connection.websocket, planned_request)
        self._record_ws_phase(context.phase_timings, "send_request", phase_started_at)
        attempt_state.stream = WebSocketResponsesStream(
            attempt_state.connection.websocket,
            on_failure_event=partial(
                self._observe_responses_stream_event_usage, model=context.model_name
            ),
        )
        response, streamed_summary = await self._process_responses_ws_stream(
            context, attempt_state.stream
        )
        # Don't inherit a pending steer, an expired response or a temporary
        # recovery note. Only committed history is safe on the next request.
        stop = self._map_response_stop_reason(response)
        guarded_retry = (
            usage and usage.guard and (usage.guard.hint or stop == LlmStopReason.MAX_TOKENS)
        )
        if (
            not attempt_state.stream.steer_sent
            and stop != LlmStopReason.TIMEOUT
            and not guarded_retry
        ):
            attempt_state.planner.commit(context.arguments, planned_request, response)
            attempt_state.keep_connection = True
        self._record_responses_ws_success(attempt_state, reconnected, context)
        return _ResponsesCompletionResult(
            response=response,
            streamed_summary=streamed_summary,
            input_items=context.normalized_input,
        )

    async def _process_responses_ws_stream(
        self, context: _ResponsesWsContext, stream: WebSocketResponsesStream
    ) -> tuple[Any, list[str]]:
        read = partial(self._read_responses_ws_stream, context)
        steering = active_steering(self)
        if (
            not steering
            or self._keep_warm_request
            or not supports_steering(self.provider, context.arguments["model"])
        ):
            return await read(stream)

        def record(response: Any, summary: list[str], text: str) -> None:
            assistant = self._finalize_response(response, summary, context).ensure_timestamp()
            assistant.stop_reason = LlmStopReason.CONTINUE
            self._notify_stream_listeners(StreamChunk(event="commit", completed_message=assistant))
            update = tool_loop_message(Prompt.user(text).ensure_timestamp())
            if request := self.usage_accumulator.current_request():
                self._record_inference(request, assistant)
                trace.input_message(update)
                request.begin_attempt(cause="steer")
                if request.guard:
                    request.guard.unsafe_replay = True
                request.guard_dispatched()
            steering.messages.extend([assistant, update])

        return await read_steerable(stream, reserve=steering.reserve, read=read, record=record)

    async def _read_responses_ws_stream(
        self,
        context: _ResponsesWsContext,
        stream: WebSocketResponsesStream,
    ) -> tuple[Any, list[str]]:
        stream_started_at = time.perf_counter()
        timed_stream = with_stream_idle_timeout(
            stream,
            idle_timeout_seconds=context.timeout,
        )
        response, streamed_summary = await self._read_responses_attempt(
            timed_stream,
            context.model_name,
            context.capture_filename,
            context.timeout,
            RESPONSES_TRANSPORT_WEBSOCKET,
        )
        self._record_ws_phase(context.phase_timings, "stream_total", stream_started_at)
        if stream.first_event_monotonic is not None:
            context.phase_timings["first_event"] = round(
                (stream.first_event_monotonic - context.started_at) * 1000.0,
                2,
            )
        return response, streamed_summary

    def _record_responses_ws_success(
        self,
        attempt_state: _ResponsesWsAttemptState,
        reconnected: bool,
        context: _ResponsesWsContext,
    ) -> None:
        if reconnected:
            self._record_ws_turn_outcome(RESPONSES_WS_RECONNECT_OUTCOME)
        elif attempt_state.reused_existing_connection:
            self._record_ws_turn_outcome(RESPONSES_WS_REUSED_OUTCOME)
        else:
            self._record_ws_turn_outcome(RESPONSES_WS_FRESH_OUTCOME)
        context.phase_timings["total"] = round(
            (time.perf_counter() - context.started_at) * 1000.0, 2
        )

    def _handle_responses_ws_error(
        self,
        *,
        error: ResponsesWebSocketError,
        attempt_state: _ResponsesWsAttemptState,
        context: _ResponsesWsContext,
    ) -> ResponsesWebSocketError:
        attempt_state.planner.rollback(error, stream_started=error.stream_started)
        attempt_state.retry_after_release = (
            attempt_state.attempt == 0
            and not error.stream_started
            and not error.response_failed
            and error.error_code != DEADLINE_EXCEEDED
            and not provider_policy_code(error)
            and (
                attempt_state.reused_existing_connection
                or error.error_code
                in {
                    "previous_response_not_found",
                    "websocket_connection_limit_reached",
                }
            )
        )
        if attempt_state.retry_after_release:
            attempt_state.reconnect_diagnostics = self._websocket_retry_diagnostics(
                attempt_state.connection, error
            )
            return error
        raise error

    def _handle_responses_ws_unexpected_error(
        self,
        *,
        error: Exception,
        attempt_state: _ResponsesWsAttemptState,
    ) -> ResponsesWebSocketError:
        stream_started = (
            attempt_state.stream.stream_started if attempt_state.stream is not None else False
        )
        attempt_state.planner.rollback(error, stream_started=stream_started)
        wrapped_error = ResponsesWebSocketError(str(error), stream_started=stream_started)
        attempt_state.retry_after_release = (
            attempt_state.attempt == 0
            and not stream_started
            and attempt_state.reused_existing_connection
        )
        if attempt_state.retry_after_release:
            attempt_state.reconnect_diagnostics = self._websocket_retry_diagnostics(
                attempt_state.connection,
                wrapped_error,
            )
            return wrapped_error
        raise wrapped_error from error

    async def _release_responses_ws_attempt(
        self,
        attempt_state: _ResponsesWsAttemptState,
    ) -> None:
        if not (attempt_state.is_reusable and attempt_state.keep_connection):
            attempt_state.planner.reset()
            attempt_state.connection.session_state.request_planner = None
        await self._ws_connections.release(
            attempt_state.connection,
            reusable=attempt_state.is_reusable,
            keep=attempt_state.keep_connection,
        )
        if attempt_state.connection.close_failed:
            usage = self.usage_accumulator.current_request()
            if usage and usage.guard:
                usage.guard.unsafe_replay = True
                if isinstance(usage.failure, RepetitionDetected):
                    raise RepetitionError("repetition_unsafe_replay", "WebSocket cleanup failed")

    def _log_responses_ws_retry(
        self,
        *,
        context: _ResponsesWsContext,
        attempt_state: _ResponsesWsAttemptState,
        last_error: ResponsesWebSocketError | None,
    ) -> None:
        retry_data: dict[str, Any] = {
            "model": context.model_name,
            "attempt": attempt_state.attempt + 1,
            "status": last_error.status if last_error else None,
        }
        if attempt_state.reconnect_diagnostics is not None:
            retry_data.update(attempt_state.reconnect_diagnostics)
        self.logger.info(
            "Reusable Responses websocket connection unavailable; re-establishing connection",
            data=retry_data,
        )

    def _record_responses_ws_failure(
        self,
        error: Exception,
        *,
        attempt: int,
        attempt_state: _ResponsesWsAttemptState | None,
    ) -> None:
        """Persist failures, including recovered and terminal attempts, via JSONL logging.

        Eligibility describes only the existing bounded transport reconnect, not
        outer provider retries. No provider text or request metadata is serialized.
        """
        ws_error = error if isinstance(error, ResponsesWebSocketError) else None
        stream = attempt_state.stream if attempt_state is not None else None
        call, provider_attempt, max_attempts = self._stream_attempt or (0, 1, 1)
        diagnostic = _ResponsesWsFailureDiagnostic(
            error_code=_safe_websocket_error_code(ws_error.diagnostic_error_code)
            if ws_error
            else None,
            stream_started=(
                ws_error.stream_started if ws_error else stream.stream_started if stream else False
            ),
            connection_age_at_request_start_seconds=(
                attempt_state.connection_age_at_request_start_seconds if attempt_state else None
            ),
            connection_age_at_failure_seconds=(
                self._ws_connections.connection_age_seconds(attempt_state.connection)
                if attempt_state
                else None
            ),
            reused_connection=attempt_state.reused_existing_connection if attempt_state else None,
            reconnect_eligible=attempt_state.retry_after_release if attempt_state else False,
            websocket_attempt=attempt + 1,
            call=call,
            attempt=provider_attempt,
            max_attempts=max_attempts,
            **_close_snapshot_fields(ws_error, stream),
        )
        # Match the shared stream-failure path's severity: info retry notices are
        # filtered out by error-level telemetry configurations.
        self.logger.error("Responses websocket attempt failed", data=asdict(diagnostic))

    async def _responses_completion_ws(
        self,
        *,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list[Tool] | None,
        model_name: str,
    ) -> tuple[Any, list[str], list[dict[str, Any]]]:
        context = await self._responses_ws_context(
            input_items=input_items,
            request_params=request_params,
            tools=tools,
            model_name=model_name,
        )
        response, summary = await self._guarded_responses(
            partial(self._send_responses_ws, context), request_params, model_name
        )
        return response, summary, context.normalized_input

    async def _send_responses_ws(self, context: _ResponsesWsContext) -> tuple[Any, list[str]]:
        last_error: ResponsesWebSocketError | None = None
        reconnected = False
        for attempt in range(2):
            try:
                attempt_state = await self._acquire_responses_ws_attempt(
                    attempt=attempt, context=context
                )
            except Exception as error:
                self._record_responses_ws_failure(error, attempt=attempt, attempt_state=None)
                raise
            failure: Exception | None = None
            try:
                result = await self._run_responses_ws_attempt(
                    context=context,
                    attempt_state=attempt_state,
                    reconnected=reconnected,
                )
                return result.response, result.streamed_summary
            except (RepetitionDetected, RepetitionError):
                # A policy decision is not a dropped connection. The finally block
                # retires the socket and its planner before recovery can dispatch.
                raise
            except ResponsesWebSocketError as error:
                failure = error
                last_error = self._handle_responses_ws_error(
                    error=error, attempt_state=attempt_state, context=context
                )
            except TimeoutError as error:
                failure = error
                attempt_state.planner.rollback(
                    error,
                    stream_started=(
                        attempt_state.stream.stream_started
                        if attempt_state.stream is not None
                        else False
                    ),
                )
                raise
            except Exception as exc:
                failure = exc
                last_error = self._handle_responses_ws_unexpected_error(
                    error=exc, attempt_state=attempt_state
                )
            finally:
                if failure is not None:
                    self._record_responses_ws_failure(
                        failure, attempt=attempt, attempt_state=attempt_state
                    )
                    self._close_failed_attempt(failure)
                await self._release_responses_ws_attempt(attempt_state)

            if attempt_state.retry_after_release:
                if self._responses_replacement_pending():
                    assert last_error is not None
                    raise last_error
                self._record_provider_retry(failure)
                reconnected = True
                self._log_responses_ws_retry(
                    context=context,
                    attempt_state=attempt_state,
                    last_error=last_error,
                )
                continue

        if last_error is not None:
            raise last_error

        raise ResponsesWebSocketError(
            "WebSocket transport failed without an explicit error.",
            stream_started=False,
        )

    def _handle_retry_failure(self, error: Exception) -> PromptMessageExtended | None:
        """Persist exhausted provider failures, without hiding programming/config errors."""
        if isinstance(error, (APIError, ResponsesWebSocketError, TimeoutError, ProviderTLSError)):
            model_name = self.default_request_params.model or DEFAULT_RESPONSES_MODEL
            return build_stream_failure_response(self.provider, error, model_name)
        return None

    async def close(self) -> None:
        """Release long-lived websocket resources used by Responses transport."""

        await self._ws_connections.close()

    def clear(self, *, clear_prompts: bool = False) -> None:
        super().clear(clear_prompts=clear_prompts)
        self._image_fitter.reset_watermark()
        self._responses_prompt_cache_key = uuid4().hex
        self._tool_call_id_map.clear()
        self._tool_kind_map.clear()
        self._seen_tool_call_ids.clear()
        self._tool_call_diagnostics = None
        self._last_ws_request_type = None
        self._last_ws_request_mode = None
        self._last_ws_turn_outcome = None
        self._last_ws_phase_timings_ms = None
        self._last_stream_timing = None
        self._ws_turn_counters = {
            "total": 0,
            RESPONSES_WS_FRESH_OUTCOME: 0,
            RESPONSES_WS_REUSED_OUTCOME: 0,
            RESPONSES_WS_RECONNECT_OUTCOME: 0,
        }
