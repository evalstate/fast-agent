import json
import logging
import secrets
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, cast

from google import genai
from google.auth.exceptions import DefaultCredentialsError, RefreshError
from google.genai import (
    errors,
    types,
)
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    ContentBlock,
    TextContent,
)
from mcp_types import Tool as McpTool

from fast_agent.config import GoogleSettings, GoogleVertexSettings
from fast_agent.constants import (
    DEFAULT_MAX_ITERATIONS,
    FAST_AGENT_SAFETY_DETAILS,
    GOOGLE_SIGNED_PARTS,
    REASONING,
)
from fast_agent.core.exceptions import ModelConfigError, ProviderAccessError, ProviderKeyError
from fast_agent.llm.fastagent_llm import FastAgentLLM
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.prompt_cache import (
    GOOGLE_GEMINI_OBSERVED_CACHE_TTL_SECONDS,
    uses_google_implicit_cache,
)
from fast_agent.llm.provider.google._stream_capture import (
    save_stream_chunk,
    save_stream_request,
    stream_capture_filename,
)
from fast_agent.llm.provider.google.google_converter import GoogleConverter, GoogleToolResult
from fast_agent.llm.provider.google.signed_parts import signed_layout
from fast_agent.llm.provider.google.vertex_config import (
    google_vertex_settings,
    vertex_location,
    vertex_project,
)
from fast_agent.llm.provider.streaming_timeouts import (
    await_stream_start,
    with_stream_idle_timeout,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import (
    format_reasoning_setting,
    parse_reasoning_setting,
)
from fast_agent.llm.request_params import SamplingToolChoicePolicy
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.tool_call_errors import format_incomplete_tool_call_error
from fast_agent.llm.tool_tracking import ToolCallTracker
from fast_agent.llm.usage_tracking import usage_from_google_generate_content
from fast_agent.mcp.prompt import Prompt
from fast_agent.types import PromptMessageExtended, RequestParams
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.utils.text import strip_casefold

# Suppress noisy internal warnings and AFC logs from the Google GenAI SDK
logging.getLogger("google_genai").setLevel(logging.ERROR)

# Define default model and potentially other Google-specific defaults
DEFAULT_GOOGLE_MODEL = "gemini3"
GOOGLE_FLEX_STREAMING_TIMEOUT = 900.0
_GOOGLE_FLEX_VERTEX_MAX_TIMEOUT = 1800.0
_GOOGLE_VERTEX_REQUEST_TYPE_HEADER = "X-Vertex-AI-LLM-Request-Type"
_GOOGLE_VERTEX_SHARED_REQUEST_TYPE_HEADER = "X-Vertex-AI-LLM-Shared-Request-Type"
_GOOGLE_VERTEX_PARTNER_MODEL_PREFIXES = ("claude",)
_VERTEX_DOCTOR_HINT = "Run `fast-agent model doctor --provider google-vertex` to check your setup."
_VERTEX_ACCESS_MESSAGES = {
    401: (
        "Google Vertex could not authenticate the request (401). "
        "Check Application Default Credentials (ADC)."
    ),
    403: "Google Vertex denied access (403). Check IAM permissions and model access.",
    404: (
        "Google Vertex could not find the requested resource (404). "
        "Check the model, location, and project access."
    ),
}
GoogleServiceTier = Literal["flex"]
_GOOGLE_FINISH_REASON_MAP: dict[str, LlmStopReason] = {
    "STOP": LlmStopReason.END_TURN,
    "MAX_TOKENS": LlmStopReason.MAX_TOKENS,
    "LENGTH": LlmStopReason.MAX_TOKENS,
    "CONTINUATION": LlmStopReason.MAX_TOKENS,
    "PROHIBITED_CONTENT": LlmStopReason.SAFETY,
    "SAFETY": LlmStopReason.SAFETY,
    "RECITATION": LlmStopReason.SAFETY,
    "BLOCKLIST": LlmStopReason.SAFETY,
    "SPII": LlmStopReason.SAFETY,
    "IMAGE_SAFETY": LlmStopReason.SAFETY,
    "IMAGE_PROHIBITED_CONTENT": LlmStopReason.SAFETY,
    "IMAGE_RECITATION": LlmStopReason.SAFETY,
    "MALFORMED_FUNCTION_CALL": LlmStopReason.ERROR,
    "UNEXPECTED_TOOL_CALL": LlmStopReason.ERROR,
    "TOO_MANY_TOOL_CALLS": LlmStopReason.ERROR,
    "NO_IMAGE": LlmStopReason.ERROR,
    "IMAGE_OTHER": LlmStopReason.ERROR,
}


def _google_thinking_effort_config(effort: str) -> tuple[int | None, str | None]:
    if effort == "none":
        return 0, None
    if effort == "auto":
        return -1, None

    level_map: dict[str, str] = {
        "minimal": "MINIMAL",
        "low": "LOW",
        "medium": "MEDIUM",
        "high": "HIGH",
        "xhigh": "XHIGH",
    }
    level = level_map.get(effort)
    if level is not None:
        return None, level
    return -1, None


@dataclass(slots=True)
class _GoogleTextTimelineEntry:
    text: str
    thought_signature: bytes | None = None


@dataclass(slots=True)
class _GoogleReasoningTimelineEntry:
    text: str
    thought_signature: bytes | None = None


@dataclass(slots=True)
class _GoogleToolTimelineEntry:
    tool_use_id: str


@dataclass(slots=True)
class _GoogleSignatureTimelineEntry:
    part: types.Part


@dataclass(slots=True)
class _GoogleToolBuffer:
    tool_use_id: str
    name: str
    buffer: str = ""
    provider_call_id: str | None = None
    thought_signature: bytes | None = None


@dataclass(slots=True)
class _GoogleStreamState:
    model: str
    requested_service_tier: GoogleServiceTier | None = None
    finish_reported: bool = False
    timeline: list["GoogleTimelineEntry"] = field(default_factory=list)
    tracker: ToolCallTracker = field(default_factory=ToolCallTracker)
    tool_buffers: dict[str, _GoogleToolBuffer] = field(default_factory=dict)
    active_tool_index: int | None = None
    tool_counter: int = 0
    estimated_tokens: int = 0
    usage_metadata: types.GenerateContentResponseUsageMetadata | None = None
    last_chunk: types.GenerateContentResponse | None = None


GoogleTimelineEntry = (
    _GoogleTextTimelineEntry
    | _GoogleReasoningTimelineEntry
    | _GoogleToolTimelineEntry
    | _GoogleSignatureTimelineEntry
)


def _vertex_credentials_error(exc: DefaultCredentialsError | RefreshError) -> ProviderAccessError:
    action = "refresh" if isinstance(exc, RefreshError) else "load"
    return ProviderAccessError(
        f"Google Vertex could not {action} Application Default Credentials (ADC).",
        _VERTEX_DOCTOR_HINT,
    )


class GoogleNativeLLM(FastAgentLLM[types.Content, types.Content]):
    """
    Google LLM provider using the native google.genai library.
    """

    _google_provider: ClassVar[Provider] = Provider.GOOGLE
    _google_default_model: ClassVar[str] = DEFAULT_GOOGLE_MODEL

    def __init__(self, **kwargs) -> None:
        kwargs.pop("provider", None)
        web_search_override = kwargs.pop("web_search", None)
        self._web_search_override: bool | None = (
            bool(web_search_override) if isinstance(web_search_override, bool) else None
        )
        super().__init__(provider=self._google_provider, **kwargs)
        # Initialize the converter
        self._converter = GoogleConverter()
        self._init_reasoning(kwargs)
        self._configure_service_tier()

    @property
    def cache_retention_seconds(self) -> int | None:
        model = self.default_request_params.model
        if model and uses_google_implicit_cache(model):
            return GOOGLE_GEMINI_OBSERVED_CACHE_TTL_SECONDS
        return None

    @property
    def web_search_supported(self) -> bool:
        """Whether provider-side web search is supported by this model/provider."""
        if self._resolved_model_spec is None:
            return False
        params = self._resolved_model_spec.model_params
        return bool(params and getattr(params, "google_search_supported", False))

    @property
    def web_search_enabled(self) -> bool:
        """Whether provider-side web search is enabled for this LLM instance."""
        if not self.web_search_supported:
            return False
        return self._web_search_override if self._web_search_override is not None else False

    def set_web_search_enabled(self, value: bool | None) -> None:
        if value is None:
            self._web_search_override = None
            return
        if not self.web_search_supported:
            raise ValueError("Current model does not support web search configuration.")
        self._web_search_override = value

    def _available_google_service_tiers_for_model(
        self,
        model: str | None,
    ) -> tuple[GoogleServiceTier, ...]:
        if not model:
            return ()
        model_id = model.rsplit("/models/", maxsplit=1)[-1]
        return ModelDatabase.get_google_service_tiers(model_id, vertex=self._vertex_cfg()[0])

    def _ensure_google_service_tier(
        self,
        value: Literal["fast", "flex", "ultrafast"] | None,
        *,
        model: str | None,
        source: str,
    ) -> GoogleServiceTier | None:
        if value is None:
            return None
        available = self._available_google_service_tiers_for_model(model)
        if value == "flex" and value in available:
            return value
        allowed = ", ".join(available) or "none"
        raise ModelConfigError(
            f"{self.provider.display_name} model '{model or 'unknown'}' does not support service tier '{value}' "
            f"from {source}. Allowed values: {allowed} or unset (standard)."
        )

    def _configure_service_tier(self) -> None:
        config = self._google_request_settings()
        service_tier_configured = bool(
            self._init_request_params
            and "service_tier" in self._init_request_params.model_fields_set
        )
        if (
            self.default_request_params.service_tier is None
            and config is not None
            and not service_tier_configured
        ):
            self.default_request_params.service_tier = config.service_tier
        self.default_request_params.service_tier = self._ensure_google_service_tier(
            self.default_request_params.service_tier,
            model=self.default_request_params.model,
            source="initial configuration",
        )

    @property
    def service_tier_supported(self) -> bool:
        return bool(self.available_service_tiers)

    @property
    def available_service_tiers(self) -> tuple[GoogleServiceTier, ...]:
        return self._available_google_service_tiers_for_model(self.default_request_params.model)

    @property
    def service_tier(self) -> GoogleServiceTier | None:
        value = self.default_request_params.service_tier
        return value if value == "flex" else None

    def set_service_tier(self, value: Literal["fast", "flex", "ultrafast"] | None) -> None:
        try:
            resolved = self._ensure_google_service_tier(
                value,
                model=self.default_request_params.model,
                source="runtime selection",
            )
        except ModelConfigError as exc:
            raise ValueError(str(exc)) from exc
        self.default_request_params.service_tier = resolved

    def _resolve_google_service_tier(
        self,
        request_params: RequestParams,
    ) -> GoogleServiceTier | None:
        return self._ensure_google_service_tier(
            request_params.service_tier,
            model=request_params.model,
            source="request params",
        )

    def get_request_params(
        self,
        request_params: RequestParams | None = None,
    ) -> RequestParams:
        resolved = super().get_request_params(request_params)
        service_tier = self._resolve_google_service_tier(resolved)
        if service_tier == "flex" and "streaming_timeout" not in resolved.model_fields_set:
            resolved.streaming_timeout = GOOGLE_FLEX_STREAMING_TIMEOUT
            resolved.model_fields_set.discard("streaming_timeout")
        return resolved

    def _init_reasoning(self, kwargs: dict) -> None:
        """Wire up reasoning/thinking from kwargs or config."""
        raw_setting = kwargs.get("reasoning_effort")
        model_name = self.default_request_params.model or self._google_default_model

        if raw_setting is None:
            google_cfg = getattr(getattr(self.context, "config", None), "google", None)
            if google_cfg:
                raw_setting = (
                    google_cfg.get("reasoning")
                    if isinstance(google_cfg, Mapping)
                    else getattr(google_cfg, "reasoning", None)
                )

        reasoning_mode = self._get_model_reasoning(model_name)
        spec = self._get_model_reasoning_effort_spec(model_name)

        if raw_setting is not None and reasoning_mode != "google_thinking":
            self.logger.warning(
                "Reasoning setting ignored for model without Google thinking support."
            )
            raw_setting = None

        if raw_setting is None and reasoning_mode == "google_thinking" and spec and spec.default:
            raw_setting = spec.default

        setting = parse_reasoning_setting(raw_setting)
        if setting is not None:
            try:
                self.set_reasoning_effort(setting)
            except ValueError as exc:
                self.logger.warning(f"Invalid reasoning setting: {exc}")
                if spec and spec.default:
                    self.set_reasoning_effort(spec.default)
                else:
                    self.set_reasoning_effort(None)
        else:
            self.set_reasoning_effort(None)

        if reasoning_mode == "google_thinking":
            self.logger.info(
                f"Google reasoning resolved: {format_reasoning_setting(self.reasoning_effort)}"
            )

    def _resolve_thinking_config(self) -> tuple[int | None, str | None]:
        """Resolve thinking config from reasoning_effort setting.

        Returns:
            (thinking_budget, thinking_level) tuple where:
            - thinking_budget: None if not configured, 0 to disable, -1 for auto,
              or a positive token count for explicit budgets.
            - thinking_level: SDK ThinkingLevel name (MINIMAL/LOW/MEDIUM/HIGH/XHIGH)
              when an effort level is selected, None otherwise.
        """
        setting = self.reasoning_effort
        if setting is None:
            return (None, None)

        thinking_budget: int | None
        thinking_level: str | None
        match setting.kind:
            case "toggle":
                thinking_budget, thinking_level = (-1 if setting.value else 0), None
            case "budget" if isinstance(setting.value, int):
                thinking_budget, thinking_level = max(0, setting.value), None
            case "effort":
                thinking_budget, thinking_level = _google_thinking_effort_config(
                    strip_casefold(str(setting.value))
                )
            case _:
                thinking_budget, thinking_level = None, None
        return thinking_budget, thinking_level

    def _google_request_settings(self) -> GoogleSettings | GoogleVertexSettings | None:
        return self.context.config.google if self.context.config else None

    def _vertex_cfg(self) -> tuple[bool, str | None, str | None]:
        settings = google_vertex_settings(self.context.config)
        if self.provider is not Provider.GOOGLE_VERTEX and not settings.enabled:
            return False, None, None
        return True, vertex_project(settings), vertex_location(settings)

    def _resolve_model_name(self, model: str) -> str:
        """Resolve model name; for Vertex, expand first-party short ids.

        * If the caller passes a full publisher resource name, it is respected as-is.
        * If Vertex is not enabled, the short id is returned unchanged (Developer API path).
        * If Vertex is enabled, short first-party Google model ids are expanded under
          `publishers/google`.
        * Known partner model ids such as Anthropic Claude are left untouched so Vertex can
          resolve them using the provider-native short model name from the docs.
        """
        # Fully-qualified publisher / model resource: do not rewrite.
        if model.startswith(("projects/", "publishers/")) or "/publishers/" in model:
            return model

        enabled, project_id, location = self._vertex_cfg()
        # Developer API path: return the short model id unchanged.
        if not (enabled and project_id and location):
            return model

        normalized = strip_casefold(model)
        if normalized.startswith(_GOOGLE_VERTEX_PARTNER_MODEL_PREFIXES):
            return model

        return f"projects/{project_id}/locations/{location}/publishers/google/models/{model}"

    def _provider_base_url(self) -> str | None:
        config = self._google_request_settings()
        return config.base_url if config else None

    def _provider_default_headers(self) -> dict[str, str] | None:
        config = self._google_request_settings()
        return config.default_headers if config else None

    def _google_http_options(
        self,
        *,
        service_tier: GoogleServiceTier | None = None,
        vertex_enabled: bool = False,
        timeout_seconds: float | None = None,
    ) -> types.HttpOptions | None:
        base_url = self._base_url()
        headers = self._default_headers()
        api_version = None
        timeout: int | None = None
        if service_tier == "flex":
            timeout = round(
                1000
                * (
                    timeout_seconds
                    if timeout_seconds is not None
                    else GOOGLE_FLEX_STREAMING_TIMEOUT
                )
            )
            if vertex_enabled:
                headers = dict(headers or {})
                headers[_GOOGLE_VERTEX_REQUEST_TYPE_HEADER] = "shared"
                headers[_GOOGLE_VERTEX_SHARED_REQUEST_TYPE_HEADER] = "flex"
                api_version = "v1"
        if base_url is None and headers is None and api_version is None and timeout is None:
            return None
        return types.HttpOptions(
            base_url=base_url,
            headers=headers,
            api_version=api_version,
            timeout=timeout,
        )

    def _initialize_google_client(
        self,
        *,
        service_tier: GoogleServiceTier | None = None,
        timeout_seconds: float | None = None,
    ) -> genai.Client:
        """
        Initializes the google.genai client.

        Reads Google API key or Vertex AI configuration from context config.
        """
        vertex_enabled, project_id, location = self._vertex_cfg()
        if service_tier == "flex" and vertex_enabled:
            if location != "global":
                raise ModelConfigError("Google Vertex Flex requires location 'global'.")
            if timeout_seconds is not None and timeout_seconds > _GOOGLE_FLEX_VERTEX_MAX_TIMEOUT:
                raise ModelConfigError("Google Vertex Flex timeout cannot exceed 1800 seconds.")

        try:
            http_options = self._google_http_options(
                service_tier=service_tier,
                vertex_enabled=vertex_enabled,
                timeout_seconds=timeout_seconds,
            )
            # Prefer Vertex AI (ADC/IAM) if enabled. This path must NOT require an API key.
            if vertex_enabled:
                return genai.Client(
                    vertexai=True,
                    project=project_id,
                    location=location,
                    http_options=http_options,
                )

            # Otherwise, default to Gemini Developer API (API key required).
            api_key = self._api_key()
            if not api_key:
                raise ProviderKeyError(
                    "Google API key not found.",
                    "Please configure your Google API key.",
                )

            return genai.Client(
                api_key=api_key,
                http_options=http_options,
            )
        except ModelConfigError:
            raise
        except (DefaultCredentialsError, RefreshError) as e:
            raise _vertex_credentials_error(e) from None
        except Exception as e:
            if vertex_enabled:
                raise ProviderAccessError(
                    "Failed to initialize the Google Vertex client.", _VERTEX_DOCTOR_HINT
                ) from None
            raise ProviderKeyError("Failed to initialize Google GenAI client.", str(e)) from e

    def _initialize_default_params(self, kwargs: dict) -> RequestParams:
        """Initialize Google-specific default parameters."""
        chosen_model = (
            self._resolve_default_model_name(kwargs.get("model"), self._google_default_model)
            or self._google_default_model
        )
        # Gemini models have different max output token limits; for example,
        # gemini-2.0-flash only supports up to 8192 output tokens.
        resolved_model = self._resolved_model_spec
        if (
            resolved_model is not None
            and chosen_model == resolved_model.wire_model_name
            and resolved_model.max_output_tokens is not None
        ):
            max_tokens = resolved_model.max_output_tokens
        else:
            max_tokens = ModelDatabase.get_max_output_tokens(chosen_model) or 65536

        return RequestParams(
            model=chosen_model,
            system_prompt=self.instruction,  # System instruction will be mapped in _google_completion
            parallel_tool_calls=True,  # Assume parallel tool calls are supported by default with native API
            max_iterations=DEFAULT_MAX_ITERATIONS,
            use_history=True,
            # Pick a safe default per model (e.g. gemini-2.0-flash is limited to 8192).
            max_tokens=max_tokens,
            # Include other relevant default parameters
        )

    async def _stream_generate_content(
        self,
        *,
        model: str,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        client: genai.Client,
        timeout_seconds: float | None,
        requested_service_tier: GoogleServiceTier | None = None,
    ) -> types.GenerateContentResponse | None:
        """Stream Gemini responses and return the final aggregated completion."""
        capture_base = stream_capture_filename(self.chat_turn())
        save_stream_request(
            capture_base,
            {
                "model": model,
                "contents": contents,
                "config": config,
            },
        )
        try:
            response_stream = await await_stream_start(
                client.aio.models.generate_content_stream(
                    model=model,
                    contents=cast("types.ContentListUnion", contents),
                    config=config,
                ),
                timeout_seconds=timeout_seconds,
                timeout_message=f"Google stream did not start within {timeout_seconds} seconds.",
            )
        except (TimeoutError, errors.APIError, DefaultCredentialsError, RefreshError):
            raise
        except Exception as exc:  # pragma: no cover - defensive fallback
            self.logger.warning(
                "Google streaming failed during setup; falling back to non-streaming",
                exc_info=exc,
            )
            return None

        timed_stream = with_stream_idle_timeout(
            response_stream,
            idle_timeout_seconds=timeout_seconds,
        )
        return await self._consume_google_stream(
            timed_stream,
            model=model,
            capture_base=capture_base,
            requested_service_tier=requested_service_tier,
        )

    @staticmethod
    def _append_google_text_timeline(
        timeline: list[GoogleTimelineEntry],
        text: str,
        thought_signature: bytes | None = None,
    ) -> None:
        if not text:
            return
        if (
            timeline
            and isinstance(timeline[-1], _GoogleTextTimelineEntry)
            and timeline[-1].thought_signature is None
            and thought_signature is None
        ):
            timeline[-1].text += text
            return
        timeline.append(_GoogleTextTimelineEntry(text=text, thought_signature=thought_signature))

    @staticmethod
    def _append_google_reasoning_timeline(
        timeline: list[GoogleTimelineEntry],
        text: str,
        thought_signature: bytes | None = None,
    ) -> None:
        if not text:
            return
        if (
            timeline
            and isinstance(timeline[-1], _GoogleReasoningTimelineEntry)
            and timeline[-1].thought_signature is None
            and thought_signature is None
        ):
            timeline[-1].text += text
            return
        timeline.append(
            _GoogleReasoningTimelineEntry(
                text=text,
                thought_signature=thought_signature,
            )
        )

    @staticmethod
    def _serialize_google_tool_args(args: object) -> str:
        try:
            return json.dumps(args, separators=(",", ":"))
        except Exception:
            return str(args)

    def _start_google_tool_stream(
        self,
        *,
        tracker: ToolCallTracker,
        tool_buffers: dict[str, _GoogleToolBuffer],
        timeline: list[GoogleTimelineEntry],
        tool_index: int,
        tool_name: str,
        provider_call_id: str | None = None,
        thought_signature: bytes | None = None,
    ) -> _GoogleToolBuffer:
        tool_use_id = provider_call_id or f"tool_{self.chat_turn()}_{tool_index}"
        state = tracker.register(
            tool_use_id=tool_use_id,
            name=tool_name,
            index=tool_index,
        )
        buffer = _GoogleToolBuffer(
            tool_use_id=state.tool_use_id,
            name=state.name,
            provider_call_id=tool_use_id,
            thought_signature=thought_signature,
        )
        tool_buffers[state.tool_use_id] = buffer
        self._notify_tool_stream_listeners(
            "start",
            {
                "tool_name": state.name,
                "tool_use_id": state.tool_use_id,
                "index": tool_index,
            },
        )
        state.start_notified = True
        timeline.append(_GoogleToolTimelineEntry(tool_use_id=state.tool_use_id))
        return buffer

    def _close_google_tool_stream(
        self,
        *,
        tracker: ToolCallTracker,
        tool_index: int,
    ) -> None:
        state = tracker.close(index=tool_index)
        if state is None:
            return
        self._notify_tool_stream_listeners(
            "stop",
            {
                "tool_name": state.name,
                "tool_use_id": state.tool_use_id,
                "index": tool_index,
            },
        )

    def _build_google_final_response(
        self,
        *,
        last_chunk: types.GenerateContentResponse | None,
        usage_metadata: types.GenerateContentResponseUsageMetadata | None,
        timeline: list[GoogleTimelineEntry],
        tool_buffers: dict[str, _GoogleToolBuffer],
    ) -> types.GenerateContentResponse | None:
        if not timeline and last_chunk is None:
            return None

        final_parts: list[types.Part] = []
        for entry in timeline:
            part = self._google_timeline_part(entry, tool_buffers)
            if part is None:
                continue
            final_parts.append(part)

        final_content = types.Content(role="model", parts=final_parts)
        final_response = self._google_response_with_content(last_chunk, final_content)

        if usage_metadata:
            final_response.usage_metadata = usage_metadata

        return final_response

    def _google_timeline_part(
        self,
        entry: GoogleTimelineEntry,
        tool_buffers: dict[str, _GoogleToolBuffer],
    ) -> types.Part | None:
        if isinstance(entry, _GoogleTextTimelineEntry):
            return types.Part(text=entry.text, thought_signature=entry.thought_signature)
        if isinstance(entry, _GoogleReasoningTimelineEntry):
            return types.Part(
                text=entry.text,
                thought=True,
                thought_signature=entry.thought_signature,
            )
        if isinstance(entry, _GoogleSignatureTimelineEntry):
            return entry.part

        tool_buffer = tool_buffers.get(entry.tool_use_id)
        if tool_buffer is None:
            return None
        try:
            args_obj = json.loads(tool_buffer.buffer) if tool_buffer.buffer else {}
        except json.JSONDecodeError:
            args_obj = {"__raw": tool_buffer.buffer}
        return types.Part(
            function_call=types.FunctionCall(
                id=tool_buffer.provider_call_id or tool_buffer.tool_use_id,
                name=str(tool_buffer.name or "tool"),
                args=args_obj,
            ),
            thought_signature=tool_buffer.thought_signature,
        )

    @staticmethod
    def _google_response_with_content(
        last_chunk: types.GenerateContentResponse | None,
        final_content: types.Content,
    ) -> types.GenerateContentResponse:
        if last_chunk is not None:
            final_response = last_chunk.model_copy(deep=True)
            candidates = final_response.candidates or []
            if candidates:
                final_candidate = candidates[0]
                final_candidate.content = final_content
            else:
                final_response.candidates = [types.Candidate(content=final_content)]
        else:
            final_response = types.GenerateContentResponse(
                candidates=[types.Candidate(content=final_content)]
            )

        return final_response

    def _record_google_stream_chunk(
        self,
        state: _GoogleStreamState,
        chunk: types.GenerateContentResponse,
        *,
        capture_base,
    ) -> types.Candidate | None:
        candidate = chunk.candidates[0] if chunk.candidates else None
        # A usage-only tail must not discard the candidate's finish reason or grounding.
        if candidate is not None or state.last_chunk is None:
            state.last_chunk = chunk
        finish_reason = getattr(candidate, "finish_reason", None)
        state.finish_reported |= finish_reason not in (
            None,
            types.FinishReason.FINISH_REASON_UNSPECIFIED,
        )
        if chunk.usage_metadata is not None:
            state.usage_metadata = chunk.usage_metadata
            self._track_google_usage(
                chunk,
                state.model,
                requested_service_tier=state.requested_service_tier,
                partial=not state.finish_reported,
            )
        save_stream_chunk(capture_base, chunk)
        return candidate

    def _handle_google_stream_part(
        self,
        state: _GoogleStreamState,
        part: types.Part,
    ) -> None:
        self._handle_google_text_part(state, part)
        self._handle_google_function_call_part(state, part)
        self._handle_google_signature_part(state, part)

    def _handle_google_text_part(
        self,
        state: _GoogleStreamState,
        part: types.Part,
    ) -> None:
        text = part.text or ""
        if not text:
            return

        if part.thought:
            self._notify_stream_listeners(StreamChunk(text=text, is_reasoning=True))
            self._append_google_reasoning_timeline(
                state.timeline,
                text,
                part.thought_signature,
            )
            return

        self._append_google_text_timeline(state.timeline, text, part.thought_signature)
        state.estimated_tokens = self._emit_stream_text_delta(
            text=text,
            model=state.model,
            estimated_tokens=state.estimated_tokens,
        )

    def _handle_google_function_call_part(
        self,
        state: _GoogleStreamState,
        part: types.Part,
    ) -> None:
        function_call = part.function_call
        if function_call is None:
            return

        if state.active_tool_index is not None:
            active_tool = state.tracker.resolve_open(index=state.active_tool_index)
            # Full calls without IDs are separate parts, even when names match.
            # Calls with IDs may instead be cumulative argument updates.
            starts_new_call = (
                function_call.id is not None
                and active_tool is not None
                and function_call.id != active_tool.tool_use_id
            ) or (function_call.id is None and function_call.name is not None)
            if starts_new_call:
                self._close_google_active_tool(state)

        if state.active_tool_index is None:
            state.active_tool_index = state.tool_counter
            state.tool_counter += 1
            self._start_google_tool_stream(
                tracker=state.tracker,
                tool_buffers=state.tool_buffers,
                timeline=state.timeline,
                tool_index=state.active_tool_index,
                tool_name=function_call.name or "tool",
                provider_call_id=function_call.id,
                thought_signature=part.thought_signature,
            )

        self._update_google_tool_buffer(state, function_call, part)

    def _update_google_tool_buffer(
        self,
        state: _GoogleStreamState,
        function_call: types.FunctionCall,
        part: types.Part,
    ) -> None:
        active_tool_index = state.active_tool_index
        if active_tool_index is None:
            return

        tool_state = state.tracker.resolve_open(index=active_tool_index)
        if tool_state is None:
            return

        thought_signature = part.thought_signature
        tool_buffer = state.tool_buffers.get(tool_state.tool_use_id)
        if tool_buffer is None:
            tool_buffer = _GoogleToolBuffer(
                tool_use_id=tool_state.tool_use_id,
                name=tool_state.name,
                thought_signature=thought_signature,
            )
            state.tool_buffers[tool_state.tool_use_id] = tool_buffer
        if thought_signature is not None:
            tool_buffer.thought_signature = thought_signature

        raw_args = function_call.args
        if raw_args is None:
            return
        serialized_args = self._serialize_google_tool_args(raw_args or {})
        delta = self._google_tool_buffer_delta(tool_buffer.buffer, serialized_args)
        tool_buffer.buffer = serialized_args
        if delta:
            self._notify_google_tool_delta(tool_buffer, active_tool_index, delta)

    @staticmethod
    def _google_tool_buffer_delta(previous: str, current: str) -> str:
        if current.startswith(previous):
            return current.removeprefix(previous)
        return current

    def _notify_google_tool_delta(
        self,
        tool_buffer: _GoogleToolBuffer,
        tool_index: int,
        delta: str,
    ) -> None:
        self._notify_tool_stream_listeners(
            "delta",
            {
                "tool_name": tool_buffer.name,
                "tool_use_id": tool_buffer.tool_use_id,
                "index": tool_index,
                "chunk": delta,
            },
        )

    @staticmethod
    def _handle_google_signature_part(
        state: _GoogleStreamState,
        part: types.Part,
    ) -> None:
        thought_signature = part.thought_signature
        if thought_signature is not None and part.function_call is None and not part.text:
            state.timeline.append(_GoogleSignatureTimelineEntry(part=part.model_copy(deep=True)))

    def _close_google_tool_if_finished(
        self,
        state: _GoogleStreamState,
        candidate: types.Candidate,
    ) -> None:
        finish_reason = getattr(candidate, "finish_reason", None)
        if not finish_reason or state.active_tool_index is None:
            return

        finish_value = str(finish_reason).split(".")[-1].upper()
        if finish_value not in {"FUNCTION_CALL", "STOP"}:
            return

        self._close_google_tool_stream(
            tracker=state.tracker,
            tool_index=state.active_tool_index,
        )
        state.active_tool_index = None

    def _close_google_active_tool(self, state: _GoogleStreamState) -> None:
        if state.active_tool_index is None:
            return
        self._close_google_tool_stream(
            tracker=state.tracker,
            tool_index=state.active_tool_index,
        )
        state.active_tool_index = None

    @staticmethod
    def _raise_if_google_tools_incomplete(tracker: ToolCallTracker) -> None:
        incomplete_tools = tracker.incomplete()
        if incomplete_tools:
            raise RuntimeError(
                format_incomplete_tool_call_error(
                    [f"{tool.name}:{tool.tool_use_id}" for tool in incomplete_tools]
                )
            )

    def _google_structured_response_options(
        self,
        request_params: RequestParams,
        response_mime_type: str | None,
        response_schema: object | None,
    ) -> tuple[str | None, object | None]:
        if request_params.structured_schema and response_schema is None:
            return (
                response_mime_type or "application/json",
                request_params.structured_schema,
            )
        return response_mime_type, response_schema

    def _google_suppress_tools(
        self,
        request_params: RequestParams,
        tools: list[McpTool] | None,
        suppress_tools: bool | None,
    ) -> bool:
        if suppress_tools is not None:
            return suppress_tools
        return (
            self._has_structured_intent(request_params)
            and bool(tools)
            and self._resolve_structured_tool_policy(request_params) == "no_tools"
        )

    def _google_available_tools(
        self,
        tools: list[McpTool] | None,
        *,
        suppress_tools: bool,
        sampling_tool_choice: SamplingToolChoicePolicy | None = None,
    ) -> types.ToolListUnion:
        available_tools: types.ToolListUnion = []
        if tools and not suppress_tools:
            available_tools.extend(self._converter.convert_to_google_tools(tools))
        if self.web_search_enabled and sampling_tool_choice is None:
            available_tools.append(types.Tool(google_search=types.GoogleSearch()))
        return available_tools

    def _google_generate_content_config(
        self,
        request_params: RequestParams,
        *,
        tools: list[McpTool] | None,
        available_tools: types.ToolListUnion,
        response_mime_type: str | None,
        response_schema: object | None,
        suppress_tools: bool,
        service_tier: GoogleServiceTier | None = None,
        vertex_enabled: bool = False,
    ) -> types.GenerateContentConfig:
        thinking_budget, thinking_level = self._resolve_thinking_config()
        generate_content_config = self._converter.convert_request_params_to_google_config(
            request_params,
            thinking_budget=thinking_budget,
            thinking_level=thinking_level,
        )
        if response_mime_type:
            generate_content_config.response_mime_type = response_mime_type
        if isinstance(response_schema, dict):
            generate_content_config.response_json_schema = response_schema
        elif response_schema is not None:
            generate_content_config.response_schema = response_schema
        if service_tier == "flex" and not vertex_enabled:
            generate_content_config.service_tier = types.ServiceTier.FLEX
        if available_tools:
            generate_content_config.tools = available_tools
            if tools and not suppress_tools:
                function_calling_mode = {
                    "auto": types.FunctionCallingConfigMode.AUTO,
                    "required": types.FunctionCallingConfigMode.ANY,
                    "none": types.FunctionCallingConfigMode.NONE,
                }.get(
                    request_params.sampling_tool_choice,
                    types.FunctionCallingConfigMode.AUTO,
                )
                generate_content_config.tool_config = types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode=function_calling_mode,
                    ),
                    include_server_side_tool_invocations=bool(self.web_search_enabled),
                )
        return generate_content_config

    async def _call_google_generate_content(
        self,
        *,
        client: genai.Client,
        model_name: str,
        conversation_history: list[types.Content],
        generate_content_config: types.GenerateContentConfig,
        response_mime_type: str | None,
        response_schema: object | None,
        streaming_timeout: float | None,
        requested_service_tier: GoogleServiceTier | None = None,
    ) -> types.GenerateContentResponse:
        async with client.aio:
            api_response = None
            streaming_supported = response_schema is None and response_mime_type is None
            if streaming_supported:
                api_response = await self._stream_generate_content(
                    model=model_name,
                    contents=conversation_history,
                    config=generate_content_config,
                    client=client,
                    timeout_seconds=streaming_timeout,
                    requested_service_tier=requested_service_tier,
                )
                if api_response is None:
                    self._record_provider_retry()
            if api_response is None:
                api_response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=cast("types.ContentListUnion", conversation_history),
                    config=generate_content_config,
                )
                self._track_google_usage(
                    api_response,
                    model_name,
                    requested_service_tier=requested_service_tier,
                    partial=False,
                )
            return api_response

    def _track_google_usage(
        self,
        api_response: types.GenerateContentResponse,
        model_name: str,
        *,
        requested_service_tier: GoogleServiceTier | None,
        partial: bool | None = None,
    ) -> None:
        usage_metadata = getattr(api_response, "usage_metadata", None)
        if not usage_metadata:
            return
        try:
            turn_usage = usage_from_google_generate_content(
                usage_metadata,
                model=model_name,
                provider=self.provider,
            )
            if partial is not None:
                turn_usage.requested_service_tier = requested_service_tier
                self._observe_stream_usage(turn_usage, partial=partial)
            else:
                self._finalize_turn_usage(
                    turn_usage,
                    requested_service_tier=requested_service_tier,
                )
        except Exception as e:
            self.logger.warning(f"Failed to track usage: {e}")

    def _google_model_response_parts(
        self,
        candidate: types.Candidate,
        api_response: types.GenerateContentResponse,
        *,
        response_mime_type: str | None,
        response_schema: object | None,
    ) -> list[ContentBlock | CallToolRequestParams]:
        candidate_content = candidate.content
        if candidate_content is None:
            model_response_content_parts: list[ContentBlock | CallToolRequestParams] = []
        else:
            model_response_content_parts = self._converter.convert_from_google_content(
                candidate_content
            )

        model_response_content_parts = self._apply_google_grounding_citations(
            model_response_content_parts,
            getattr(candidate, "grounding_metadata", None),
        )
        if not model_response_content_parts and (response_schema or response_mime_type):
            structured_text = self._extract_structured_response_text(api_response)
            if structured_text:
                model_response_content_parts.append(TextContent(type="text", text=structured_text))
        return model_response_content_parts

    def _apply_google_grounding_citations(
        self,
        parts: list[ContentBlock | CallToolRequestParams],
        grounding_metadata: Any,
    ) -> list[ContentBlock | CallToolRequestParams]:
        if not grounding_metadata:
            return parts

        text_parts = [part for part in parts if isinstance(part, TextContent)]
        if not text_parts:
            return parts

        cited_text = self._apply_citations(
            "".join(part.text for part in text_parts), grounding_metadata
        )
        new_parts: list[ContentBlock | CallToolRequestParams] = []
        replaced = False
        for part in parts:
            if isinstance(part, TextContent):
                if not replaced:
                    new_parts.append(TextContent(type="text", text=cited_text))
                    replaced = True
                continue
            new_parts.append(part)
        return new_parts

    @staticmethod
    def _provider_google_tool_calls(
        candidate_content: types.Content | None,
    ) -> list[tuple[str, str, dict[str, Any]]]:
        provider_tool_calls: list[tuple[str, str, dict[str, Any]]] = []
        if candidate_content is None or candidate_content.parts is None:
            return provider_tool_calls

        for content_part in candidate_content.parts:
            function_call = content_part.function_call
            if function_call is None:
                continue
            tool_name = function_call.name or "unknown_function"
            tool_args = function_call.args or {}
            tool_call_id = function_call.id or secrets.token_hex(3)[:5]
            if function_call.id is None:
                function_call.id = tool_call_id
            provider_tool_calls.append((tool_call_id, tool_name, dict(tool_args)))
        return provider_tool_calls

    @staticmethod
    def _google_response_text_and_tool_params(
        parts: list[ContentBlock | CallToolRequestParams],
        provider_tool_calls: list[tuple[str, str, dict[str, Any]]],
    ) -> tuple[list[ContentBlock], list[CallToolRequestParams]]:
        responses: list[ContentBlock] = []
        tool_calls_to_execute: list[CallToolRequestParams] = []
        for part in parts:
            if isinstance(part, TextContent):
                responses.append(part)
            elif isinstance(part, CallToolRequestParams) and not provider_tool_calls:
                tool_calls_to_execute.append(part)

        if provider_tool_calls:
            tool_calls_to_execute = [
                CallToolRequestParams(name=name, arguments=args)
                for _, name, args in provider_tool_calls
            ]
        return responses, tool_calls_to_execute

    def _google_tool_call_requests(
        self,
        tool_calls_to_execute: list[CallToolRequestParams],
        provider_tool_calls: list[tuple[str, str, dict[str, Any]]],
    ) -> dict[str, CallToolRequest] | None:
        if not tool_calls_to_execute:
            return None

        tool_calls: dict[str, CallToolRequest] = {}
        for index, tool_call_params in enumerate(tool_calls_to_execute):
            tool_call_request = CallToolRequest(method="tools/call", params=tool_call_params)
            tool_call_id = (
                provider_tool_calls[index][0] if provider_tool_calls else secrets.token_hex(3)[:5]
            )
            tool_calls[tool_call_id] = tool_call_request
        self.logger.debug("Tool call results processed.")
        return tool_calls

    def _google_assistant_with_reasoning(
        self,
        responses: list[ContentBlock],
        *,
        stop_reason: LlmStopReason,
        tool_calls: dict[str, CallToolRequest] | None,
        candidate_content: types.Content | None,
        finish_reason: object | None = None,
    ) -> PromptMessageExtended:
        assistant = Prompt.assistant(*responses, stop_reason=stop_reason, tool_calls=tool_calls)
        channels = dict(assistant.channels or {})
        parts = candidate_content.parts if candidate_content and candidate_content.parts else []
        if any(part.thought_signature is not None for part in parts):
            channels[GOOGLE_SIGNED_PARTS] = [signed_layout(parts)]
            # Keep original boundaries and whitespace for signed reasoning.
            reasoning_blocks = [
                TextContent(type="text", text=part.text)
                for part in parts
                if part.thought and part.text
            ]
        else:
            reasoning_blocks = GoogleNativeLLM._extract_reasoning_blocks(candidate_content)
        if reasoning_blocks:
            channels[REASONING] = reasoning_blocks
        if stop_reason == LlmStopReason.SAFETY:
            reason = GoogleNativeLLM._finish_reason_key(finish_reason) or "SAFETY"
            channels[FAST_AGENT_SAFETY_DETAILS] = [
                TextContent(
                    type="text",
                    text=json.dumps({"provider": self.provider.config_name, "reason": reason}),
                )
            ]
        if channels:
            assistant.channels = channels
        return assistant

    @staticmethod
    def _finish_reason_key(finish_reason: object) -> str | None:
        try:
            reason = str(finish_reason) if finish_reason is not None else None
        except Exception:
            return None
        if not reason:
            return None
        return reason.split(".")[-1].upper()

    async def _consume_google_stream(
        self,
        response_stream,
        *,
        model: str,
        capture_base=None,
        requested_service_tier: GoogleServiceTier | None = None,
    ) -> types.GenerateContentResponse | None:
        """Consume the async streaming iterator and aggregate the final response."""
        state = _GoogleStreamState(model=model, requested_service_tier=requested_service_tier)

        try:
            # Cancellation is handled via asyncio.Task.cancel() which raises CancelledError
            async for chunk in response_stream:
                candidate = self._record_google_stream_chunk(
                    state,
                    chunk,
                    capture_base=capture_base,
                )
                if candidate is None:
                    continue
                content = getattr(candidate, "content", None)
                if content is None or not getattr(content, "parts", None):
                    continue

                for part in content.parts:
                    self._handle_google_stream_part(state, part)

                self._close_google_tool_if_finished(state, candidate)
        finally:
            stream_close = getattr(response_stream, "aclose", None)
            if callable(stream_close):
                with suppress(Exception):
                    await stream_close()

        self._close_google_active_tool(state)
        self._raise_if_google_tools_incomplete(state.tracker)

        return self._build_google_final_response(
            last_chunk=state.last_chunk,
            usage_metadata=state.usage_metadata,
            timeline=state.timeline,
            tool_buffers=state.tool_buffers,
        )

    async def _google_completion(
        self,
        message: list[types.Content] | None,
        request_params: RequestParams | None = None,
        tools: list[McpTool] | None = None,
        *,
        response_mime_type: str | None = None,
        response_schema: object | None = None,
        suppress_tools: bool | None = None,
    ) -> PromptMessageExtended:
        """
        Process a query using Google's generate_content API and available tools.
        """
        request_params = self.get_request_params(request_params=request_params)
        response_mime_type, response_schema = self._google_structured_response_options(
            request_params,
            response_mime_type,
            response_schema,
        )

        # Caller supplies the full set of messages to send (history + turn)
        conversation_history: list[types.Content] = list(message or [])

        self.logger.debug(f"Google completion requested with {len(conversation_history)} messages")
        self._log_chat_progress(self.chat_turn(), model=request_params.model)

        suppress_tools = self._google_suppress_tools(request_params, tools, suppress_tools)
        available_tools = self._google_available_tools(
            tools,
            suppress_tools=suppress_tools,
            sampling_tool_choice=request_params.sampling_tool_choice,
        )
        service_tier = self._resolve_google_service_tier(request_params)
        vertex_enabled, _, _ = self._vertex_cfg()
        generate_content_config = self._google_generate_content_config(
            request_params,
            tools=tools,
            available_tools=available_tools,
            response_mime_type=response_mime_type,
            response_schema=response_schema,
            suppress_tools=suppress_tools,
            service_tier=service_tier,
            vertex_enabled=vertex_enabled,
        )

        client = self._initialize_google_client(
            service_tier=service_tier,
            timeout_seconds=request_params.streaming_timeout,
        )
        model_name = self._resolve_model_name(request_params.model or self._google_default_model)
        try:
            api_response = await self._call_google_generate_content(
                client=client,
                model_name=model_name,
                conversation_history=conversation_history,
                generate_content_config=generate_content_config,
                response_mime_type=response_mime_type,
                response_schema=response_schema,
                streaming_timeout=request_params.streaming_timeout,
                requested_service_tier=service_tier,
            )
            self._track_google_usage(
                api_response,
                model_name,
                requested_service_tier=service_tier,
            )
        except (DefaultCredentialsError, RefreshError) as e:
            # The SDK can defer ADC lookup until the first request.
            raise _vertex_credentials_error(e) from None
        except errors.APIError as e:
            if vertex_enabled:
                if access_message := _VERTEX_ACCESS_MESSAGES.get(e.code):
                    raise ProviderAccessError(access_message, _VERTEX_DOCTOR_HINT) from None
                raise ProviderAccessError(
                    f"Google Vertex API error: {e.code}", e.message or ""
                ) from e
            self.logger.error("Google API Error", data={"status": e.code})
            raise ProviderKeyError(f"Google API Error: {e.code}", e.message or "") from e
        except Exception as e:
            self.logger.error(
                "Error during Google generate_content call",
                data={"error_type": type(e).__name__},
            )
            raise

        if not api_response.candidates:
            self.logger.debug("No candidates returned.")
            return Prompt.assistant(stop_reason=LlmStopReason.END_TURN)

        candidate = api_response.candidates[0]
        candidate_content = candidate.content
        model_response_content_parts = self._google_model_response_parts(
            candidate,
            api_response,
            response_mime_type=response_mime_type,
            response_schema=response_schema,
        )
        provider_tool_calls = self._provider_google_tool_calls(candidate_content)
        if candidate_content is not None:
            conversation_history.append(candidate_content)

        responses, tool_calls_to_execute = self._google_response_text_and_tool_params(
            model_response_content_parts,
            provider_tool_calls,
        )
        tool_calls = self._google_tool_call_requests(tool_calls_to_execute, provider_tool_calls)
        if tool_calls_to_execute:
            stop_reason = LlmStopReason.TOOL_USE
        else:
            stop_reason = self._map_finish_reason(getattr(candidate, "finish_reason", None))

        self.history.set(conversation_history)

        self._log_chat_finished(model=model_name)  # Use resolved model name
        return self._google_assistant_with_reasoning(
            responses,
            stop_reason=stop_reason,
            tool_calls=tool_calls,
            candidate_content=candidate_content,
            finish_reason=getattr(candidate, "finish_reason", None),
        )

    #        return responses  # Return the accumulated responses (fast-agent content types)

    @staticmethod
    def _extract_reasoning_blocks(content: types.Content | None) -> list[TextContent]:
        if content is None or content.parts is None:
            return []

        reasoning_segments = [
            part.text for part in content.parts if getattr(part, "thought", False) and part.text
        ]

        reasoning_text = "".join(reasoning_segments).strip()
        if not reasoning_text:
            return []
        return [TextContent(type="text", text=reasoning_text)]

    @staticmethod
    def _extract_structured_response_text(
        api_response: types.GenerateContentResponse,
    ) -> str | None:
        try:
            text = api_response.text
        except Exception:
            text = None
        if text:
            return text

        try:
            parsed = api_response.parsed
        except Exception:
            parsed = None
        if parsed is None:
            return None
        if isinstance(parsed, str):
            return parsed
        try:
            return json.dumps(parsed)
        except Exception:
            return str(parsed)

    def _prepare_structured_request(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams,
        tools: list[McpTool] | None = None,
    ) -> tuple[list[PromptMessageExtended], RequestParams]:
        if not self._should_defer_structured_schema_for_tools(messages, request_params, tools):
            return messages, request_params
        return messages, request_params.model_copy(update={"structured_schema": None})

    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[McpTool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        """
        Provider-specific prompt application.
        Templates are handled by the agent; messages already include them.
        """
        request_params = self.get_request_params(request_params=request_params)

        # Determine the last message
        last_message = multipart_messages[-1]

        if last_message.role == "assistant":
            # No generation required; the provided assistant message is the output
            return last_message

        conversation_history = self._google_conversation_history(multipart_messages, request_params)

        return await self._google_completion(
            conversation_history,
            request_params=request_params,
            tools=tools,
            suppress_tools=self._should_suppress_tools_for_structured_final(
                multipart_messages, request_params, tools
            ),
        )

    def _google_conversation_history(
        self,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams,
    ) -> list[types.Content]:
        conversation_history: list[types.Content] = []
        # Provider memory is diagnostic only; a reload, edit or compaction can replace
        # the supplied prefix independently of the last request.
        if request_params.use_history and len(multipart_messages) > 1:
            conversation_history.extend(self._convert_to_provider_format(multipart_messages[:-1]))
        conversation_history.extend(
            self._google_turn_messages(
                multipart_messages,
                model=request_params.model or self.default_request_params.model or "",
            )
        )
        return conversation_history

    def _google_turn_messages(
        self,
        multipart_messages: list[PromptMessageExtended],
        *,
        model: str,
    ) -> list[types.Content]:
        last_message = multipart_messages[-1]
        turn_messages: list[types.Content] = []
        if last_message.tool_results:
            calls = next(
                (
                    m.tool_calls
                    for m in reversed(multipart_messages)
                    if m.role == "assistant" and m.tool_calls
                ),
                {},
            )
            turn_messages = self._google_tool_result_messages(last_message, calls)
        if last_message.content:
            turn_messages.extend(self._converter.convert_to_google_content([last_message]))
        if not turn_messages:
            raise ValueError("Google generateContent requires a non-empty final user turn.")
        if self._requires_final_turn_text(model) and not self._has_google_final_turn_input(
            turn_messages
        ):
            raise ValueError(f"{model.strip()} requires non-empty text in the final user turn.")
        return turn_messages

    @staticmethod
    def _requires_final_turn_text(model: str) -> bool:
        return strip_casefold(model).endswith(("gemini-3.7-flash", "gemini-3.8-flash"))

    @staticmethod
    def _has_google_final_turn_input(turn_messages: list[types.Content]) -> bool:
        for content in turn_messages:
            for part in content.parts or []:
                if part.function_response is not None:
                    return True
                if isinstance(part.text, str) and part.text.strip():
                    return True
        return False

    def _google_tool_result_messages(
        self,
        message: PromptMessageExtended,
        calls: Mapping[str, CallToolRequest],
    ) -> list[types.Content]:
        results = message.tool_results or {}
        for call_id in results:
            if call_id not in calls:
                raise ValueError(
                    f"Google FunctionResponse cannot resolve function name for call '{call_id}'."
                )

        # Parallel tools may finish out of order. Gemini expects the original call order.
        pairs: list[GoogleToolResult] = [
            (call.params.name, call_id, results[call_id])
            for call_id, call in calls.items()
            if call_id in results
        ]
        return self._converter.convert_function_results_to_google(pairs)

    def _convert_extended_messages_to_provider(
        self, messages: list[PromptMessageExtended]
    ) -> list[types.Content]:
        """Rebuild the native history from the supplied transcript, in order."""
        calls: Mapping[str, CallToolRequest] = {}
        converted: list[types.Content] = []
        for message in messages:
            # Generated IDs may recur after a restart. Only use the preceding batch.
            if message.role == "assistant" and message.tool_calls:
                calls = message.tool_calls
            if message.tool_results:
                converted.extend(self._google_tool_result_messages(message, calls))
            converted.extend(self._converter.convert_to_google_content([message]))
        return converted

    def _map_finish_reason(self, finish_reason: object) -> LlmStopReason:
        """Map Google finish reasons to LlmStopReason robustly."""
        key = self._finish_reason_key(finish_reason)
        if not key:
            return LlmStopReason.END_TURN

        # Some SDKs include OTHER, LANGUAGE, GROUNDING, UNSPECIFIED, etc.
        return _GOOGLE_FINISH_REASON_MAP.get(key, LlmStopReason.ERROR)

    async def _apply_prompt_provider_specific_structured(
        self,
        multipart_messages,
        model,
        request_params=None,
    ):
        """
        Provider-specific structured output implementation.
        Note: Message history is managed by base class and converted via
        _convert_to_provider_format() on each call.
        """
        import json

        # Determine the last message
        last_message = multipart_messages[-1] if multipart_messages else None

        # If the last message is an assistant message, attempt to parse its JSON and return
        if last_message and last_message.role == "assistant":
            assistant_text = last_message.last_text()
            if assistant_text:
                try:
                    json_data = json.loads(assistant_text)
                    validated_model = model.model_validate(json_data)
                    return validated_model, last_message
                except (json.JSONDecodeError, Exception) as e:
                    self.logger.warning(
                        f"Failed to parse assistant message as structured response: {e}"
                    )
                    return None, last_message

        # Prepare request params
        request_params = self.get_request_params(request_params)

        # Google genai accepts Pydantic models directly for response_schema and
        # applies its own schema processing. Use that model route instead of
        # eagerly converting to a dict so Pydantic and raw-schema inputs remain
        # distinct and match downstream SDK behavior.
        response_schema = model

        turn_messages = self._google_conversation_history(multipart_messages, request_params)

        # Delegate to unified completion with structured options enabled (no tools)
        assistant_msg = await self._google_completion(
            turn_messages,
            request_params=request_params,
            tools=None,
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        # Parse using shared helper for consistency
        parsed, _ = self._structured_from_multipart(assistant_msg, model)
        return parsed, assistant_msg

    async def _apply_prompt_provider_specific_structured_schema(
        self,
        multipart_messages: list[PromptMessageExtended],
        schema: dict[str, Any],
        request_params: RequestParams | None = None,
    ) -> tuple[Any | None, PromptMessageExtended]:
        last_message = multipart_messages[-1] if multipart_messages else None

        if last_message and last_message.role == "assistant":
            return self._structured_schema_from_multipart(last_message, schema)

        request_params = self.get_request_params(request_params)

        turn_messages = self._google_conversation_history(multipart_messages, request_params)

        assistant_msg = await self._google_completion(
            turn_messages,
            request_params=request_params,
            tools=None,
            response_mime_type="application/json",
            response_schema=schema,
        )
        return self._structured_schema_from_multipart(assistant_msg, schema)

    def _apply_citations(self, text: str, grounding_metadata: Any) -> str:
        """Apply citations and footnotes using grounding metadata."""
        supports = getattr(grounding_metadata, "grounding_supports", None)
        chunks = getattr(grounding_metadata, "grounding_chunks", None)
        if not supports or not chunks:
            return text

        try:
            for support in self._citation_supports_by_descending_end(supports):
                end_index = self._citation_end_index(support)
                if not end_index:
                    continue

                citation_string = self._citation_string(support, chunks)
                if citation_string:
                    text = text[:end_index] + citation_string + text[end_index:]
        except Exception as e:
            self.logger.warning(
                f"Failed to process Google Search grounding metadata citations: {e}"
            )

        return text

    def _citation_supports_by_descending_end(self, supports: Any) -> list[Any]:
        return sorted(supports, key=self._citation_end_index, reverse=True)

    @staticmethod
    def _citation_end_index(support_item: Any) -> int:
        segment = getattr(support_item, "segment", None)
        if segment is None:
            return 0
        value = getattr(segment, "end_index", None)
        if value is None:
            value = getattr(segment, "endIndex", None)
        return int(value) if value is not None else 0

    def _citation_string(self, support: Any, chunks: Any) -> str | None:
        citation_links = [
            link
            for index in self._citation_chunk_indices(support)
            if (link := self._citation_link(index, chunks)) is not None
        ]
        if not citation_links:
            return None
        return " " + ", ".join(citation_links)

    @staticmethod
    def _citation_chunk_indices(support: Any) -> list[int]:
        indices = getattr(support, "grounding_chunk_indices", None)
        if not indices:
            indices = getattr(support, "groundingChunkIndices", None)
        return list(indices or [])

    @staticmethod
    def _citation_link(index: int, chunks: Any) -> str | None:
        if index >= len(chunks):
            return None
        chunk = chunks[index]
        web = getattr(chunk, "web", None)
        uri = getattr(web, "uri", None) if web else None
        if not uri:
            return None
        return f"[{index + 1}]({uri})"


class GoogleVertexLLM(GoogleNativeLLM):
    """Explicit ADC route, independent of Developer API credentials and request defaults."""

    _google_provider = Provider.GOOGLE_VERTEX
    _google_default_model = "gemini-4-neon"

    def _google_request_settings(self) -> GoogleVertexSettings:
        return google_vertex_settings(self.context.config)
