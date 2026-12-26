from __future__ import annotations

import asyncio
import json
import os
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property, partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast, runtime_checkable

import httpx
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    ContentBlock,
    TextContent,
)
from pydantic import BaseModel
from pydantic_core import from_json

from fast_agent import trace
from fast_agent.constants import (
    DEFAULT_MAX_ITERATIONS,
    FAST_AGENT_SAFETY_DETAILS,
    REASONING,
)
from fast_agent.core.exceptions import ProviderKeyError
from fast_agent.core.logging.logger import get_logger
from fast_agent.event_progress import ProgressAction
from fast_agent.llm.compaction_support import is_context_length_overflow_error
from fast_agent.llm.fastagent_llm import FastAgentLLM, RequestParams
from fast_agent.llm.provider.error_utils import (
    EmptyCompletionDiagnostics,
    EmptyCompletionError,
    attach_empty_completion_diagnostics,
    build_stream_failure_response,
    empty_completion_diagnostics,
    is_empty_completion,
)
from fast_agent.llm.provider.image_observations import observe_unchanged_images
from fast_agent.llm.provider.openai._stream_capture import (
    save_stream_chunk as _save_stream_chunk,
)
from fast_agent.llm.provider.openai._stream_capture import (
    save_stream_request as _save_stream_request,
)
from fast_agent.llm.provider.openai._stream_capture import (
    stream_capture_filename as _stream_capture_filename,
)
from fast_agent.llm.provider.openai.chat_repetition import ChatRepetitionMonitor
from fast_agent.llm.provider.openai.provider_profiles import (
    OpenAIProviderProfile,
    ProfiledOpenAIProvider,
    move_sampling_fields_to_extra_body,
    resolve_openai_reasoning_effort,
    resolve_profile_base_url,
)
from fast_agent.llm.provider.openai.responses_files import ResponsesFileMixin
from fast_agent.llm.provider.openai.runtime_context_window import (
    RuntimeProbeCache,
    clamp_outbound_max_tokens,
    discover_runtime_context_window,
    has_definitive_runtime_context_window,
    is_custom_openai_base_url,
)
from fast_agent.llm.provider.openai.schema_sanitizer import (
    sanitize_tool_input_schema,
    should_strip_tool_schema_defaults,
)
from fast_agent.llm.provider.openai.structured_output import OpenAIStructuredOutputMixin
from fast_agent.llm.provider.openai.tool_notifications import OpenAIToolNotificationMixin
from fast_agent.llm.provider.prompt_image_limits import (
    count_budget,
    rejected_image_limit,
)
from fast_agent.llm.provider.reasoning_config import reasoning_setting_from_config
from fast_agent.llm.provider.request_images import ChatRequestImageFitter, image_slots
from fast_agent.llm.provider.streaming_timeouts import (
    apply_extended_stream_idle_timeout,
    await_stream_start,
    resolve_extended_stream_start_timeout,
    with_stream_idle_timeout,
)
from fast_agent.llm.provider.tls_errors import (
    ProviderTLSError,
    is_tls_verification_error,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import format_reasoning_setting, parse_reasoning_setting
from fast_agent.llm.repetition import (
    RepetitionDetected,
    RepetitionError,
    RepetitionGuard,
    repetition_replay_allowed,
)
from fast_agent.llm.retry_telemetry import append_retry_channel
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.tool_call_errors import format_incomplete_tool_call_error
from fast_agent.llm.upload_progress import plan_upload, run_with_upload_progress
from fast_agent.llm.usage_tracking import usage_from_openai_chat
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.mcp.mime_utils import guess_mime_type
from fast_agent.mcp.prompt import Prompt
from fast_agent.types import LlmStopReason, PromptMessageExtended
from fast_agent.utils.reasoning_chunk_join import (
    ReasoningTextAccumulator,
    normalize_reasoning_delta,
)
from fast_agent.utils.text import strip_casefold, strip_to_none

if TYPE_CHECKING:
    from collections.abc import AsyncIterable, AsyncIterator, Callable
    from pathlib import Path

    from mcp import Tool
    from openai import AsyncOpenAI
    from openai.types.chat import (
        ChatCompletionMessage,
        ChatCompletionMessageParam,
        ChatCompletionMessageToolCall,
        ChatCompletionToolParam,
    )
    from openai.types.completion_usage import CompletionUsage

    from fast_agent.config import OpenAISettings
    from fast_agent.llm.usage_tracking import RequestUsage

_logger = get_logger(__name__)


class EmptyStreamError(RuntimeError):
    """Raised when a response yields no usable assistant completion."""


DEFAULT_OPENAI_MODEL = "gpt-5-mini"
DEFAULT_REASONING_EFFORT = "low"
OPENAI_FINISH_REASON_MAP: dict[str, LlmStopReason] = {
    "length": LlmStopReason.MAX_TOKENS,
    "content_filter": LlmStopReason.SAFETY,
    "sensitive": LlmStopReason.SAFETY,
}


@runtime_checkable
class _OpenAIUsageHolder(Protocol):
    usage: Any


@runtime_checkable
class _OpenAIChoicesHolder(Protocol):
    choices: Any


def _coerce_openai_usage(value: object) -> CompletionUsage | None:
    from openai.types.completion_usage import CompletionUsage

    if isinstance(value, CompletionUsage):
        return value
    if isinstance(value, dict):
        return CompletionUsage.model_validate(value)
    return None


def _openai_usage(value: object) -> CompletionUsage | None:
    if isinstance(value, _OpenAIUsageHolder):
        usage = _coerce_openai_usage(value.usage)
        if usage is not None:
            return usage

    choices = _openai_choices(value)
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, BaseModel) or not choice.model_extra:
        return None
    return _coerce_openai_usage(choice.model_extra.get("usage"))


def _openai_choices(value: object) -> Any | None:
    if not isinstance(value, _OpenAIChoicesHolder):
        return None
    return value.choices


def _coerce_reasoning_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("text") or value)
    try:
        text_attr = value.text
    except Exception:
        text_attr = None
    if text_attr:
        return str(text_attr)
    return str(value)


def _combine_reasoning_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "".join(_coerce_reasoning_text(item) for item in value)
    return _coerce_reasoning_text(value)


@dataclass(slots=True)
class _ManualOpenAIStreamState:
    estimated_tokens: int = 0
    reasoning_active: bool = False
    reasoning_segments: ReasoningTextAccumulator = field(
        default_factory=lambda: ReasoningTextAccumulator(normalizer=normalize_reasoning_delta)
    )
    raw_reasoning_segments: list[str] = field(default_factory=list)
    accumulated_content: str = ""
    cumulative_content: str = ""
    role: str = "assistant"
    tool_calls_map: dict[int, dict[str, Any]] = field(default_factory=dict)
    function_call: Any | None = None
    finish_reason: Any | None = None
    usage_data: Any | None = None
    tool_call_started: dict[int, dict[str, Any]] = field(default_factory=dict)
    notified_tool_indices: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _OpenAICompletionRequest:
    params: RequestParams
    model_name: str
    messages: list[ChatCompletionMessageParam]
    arguments: dict[str, Any]
    auto_image_model: str | None = None
    learned_image_limit: int | None = None


@dataclass(slots=True)
class _OpenAICompletionResponse:
    response: Any
    streamed_reasoning: list[str]
    streamed: bool = True


@dataclass(slots=True)
class _OpenAIStopResult:
    stop_reason: LlmStopReason
    requested_tool_calls: dict[str, CallToolRequest] | None = None


def _openai_streaming_timeout() -> Any:
    """Per-request timeout for guarded streaming calls where streaming_timeouts owns read deadlines."""
    from openai import Timeout

    return Timeout(connect=5.0, read=None, write=600.0, pool=600.0)


def build_async_openai_client(
    *,
    api_key: str,
    base_url: str | None,
    default_headers: dict[str, str] | None,
    http_client: Any,
    no_auth: bool = False,
    isolate_ambient_headers: bool = False,
    strip_authorization_headers: bool = False,
    client_cls: Callable[..., AsyncOpenAI] | None = None,
) -> AsyncOpenAI:
    """Build an AsyncOpenAI client with optional no-auth and ambient-header isolation."""
    from openai import AsyncOpenAI, Omit

    effective_headers: dict[str, str] | None = (
        {
            k: v
            for k, v in default_headers.items()
            if not strip_authorization_headers or k.lower() != "authorization"
        }
        if default_headers
        else None
    )
    kwargs: dict[str, Any] = {
        "api_key": "" if no_auth else api_key,
        "base_url": base_url,
        "http_client": http_client,
        "max_retries": 0,
    }
    if effective_headers:
        kwargs["default_headers"] = dict(effective_headers)
    if no_auth:
        kwargs["_enforce_credentials"] = False
    if isolate_ambient_headers:
        kwargs["organization"] = ""
        kwargs["project"] = ""
        kwargs["admin_api_key"] = ""

    factory = AsyncOpenAI if client_cls is None else client_cls
    if no_auth and factory is AsyncOpenAI:
        from fast_agent.llm.provider.openai.client import NoAuthAsyncOpenAI

        factory = NoAuthAsyncOpenAI
    client = factory(**kwargs)

    explicit_authorization = bool(
        effective_headers and any(k.lower() == "authorization" for k in effective_headers)
    )
    if isolate_ambient_headers:
        client.organization = None
        client.project = None
        isolated_headers: dict[str, str | Omit] = (
            dict(effective_headers) if effective_headers else {}
        )
        if no_auth and not explicit_authorization:
            isolated_headers["Authorization"] = Omit()
        # The SDK merges OPENAI_CUSTOM_HEADERS during construction; only explicit
        # overlay headers belong on an isolated custom-origin client.
        client._custom_headers = isolated_headers
    elif strip_authorization_headers:
        # In mandatory caller-token serve-OAuth mode, strip any competing ambient or
        # configured Authorization header so only the caller's bearer token is sent.
        client._custom_headers = {
            k: v for k, v in client._custom_headers.items() if k.lower() != "authorization"
        }
    elif no_auth and not explicit_authorization:
        # On true no-auth, never inherit an ambient Authorization header from
        # OPENAI_CUSTOM_HEADERS unless the overlay explicitly defined one.
        custom_headers: dict[str, str | Omit] = {
            k: v for k, v in client._custom_headers.items() if k.lower() != "authorization"
        }
        custom_headers["Authorization"] = Omit()
        client._custom_headers = custom_headers

    return client


def _build_provider_client(
    llm: FastAgentLLM,
    make_http_client: Callable[[], Any],
    client_cls: Callable[..., AsyncOpenAI] | None = None,
) -> AsyncOpenAI:
    from openai import AuthenticationError

    try:
        no_auth = llm._uses_explicit_no_auth()
        return build_async_openai_client(
            api_key="" if no_auth else llm._api_key(),
            base_url=llm._base_url(),
            default_headers=llm._default_headers(),
            http_client=make_http_client(),
            no_auth=no_auth,
            isolate_ambient_headers=llm._should_isolate_origin_headers(),
            strip_authorization_headers=llm._requires_serve_oauth_request_token(),
            client_cls=client_cls,
        )
    except AuthenticationError as e:
        raise ProviderKeyError(
            "Invalid OpenAI API key",
            "The configured OpenAI API key was rejected.\n"
            "Please check that your API key is valid and not expired.",
        ) from e


class OpenAILLM(
    ProfiledOpenAIProvider,
    OpenAIStructuredOutputMixin,
    OpenAIToolNotificationMixin,
    ResponsesFileMixin,
    FastAgentLLM["ChatCompletionMessageParam", "ChatCompletionMessage"],
):
    # Config section name override (falls back to provider value)
    config_section: str | None = None
    provider_profile: ClassVar[OpenAIProviderProfile | None] = None

    _supports_chat_guard: ClassVar[bool] = True

    # Chat Completions can retain the cached tool prefix with tool_choice="none".
    supports_compaction_tool_schemas: ClassVar[bool] = True

    # OpenAI-specific parameter exclusions
    OPENAI_EXCLUDE_FIELDS: ClassVar[set[str]] = {
        FastAgentLLM.PARAM_MESSAGES,
        FastAgentLLM.PARAM_MODEL,
        FastAgentLLM.PARAM_MAX_TOKENS,
        FastAgentLLM.PARAM_SYSTEM_PROMPT,
        FastAgentLLM.PARAM_PARALLEL_TOOL_CALLS,
        FastAgentLLM.PARAM_USE_HISTORY,
        FastAgentLLM.PARAM_MAX_ITERATIONS,
        FastAgentLLM.PARAM_TEMPLATE_VARS,
        FastAgentLLM.PARAM_MCP_METADATA,
        FastAgentLLM.PARAM_STOP_SEQUENCES,
    }

    def __init__(self, provider: Provider | None = None, **kwargs) -> None:
        profile = self.provider_profile
        resolved_provider = (
            profile.provider
            if profile is not None
            else (provider if provider is not None else Provider.OPENAI)
        )
        self._reasoning_field: str | None = kwargs.pop("reasoning_field", None)
        self._replay_reasoning: bool | None = kwargs.pop("replay_reasoning", None)
        kwargs.pop("provider", None)
        super().__init__(provider=resolved_provider, **kwargs)

        # Initialize logger with name if available
        self.logger = get_logger(f"{__name__}.{self.name}" if self.name else __name__)
        self._file_id_cache: dict[str, str] = {}

        # Set up reasoning-related attributes
        explicit_reasoning_effort = "reasoning_effort" in kwargs
        raw_setting = kwargs.get("reasoning_effort")
        config = (
            self._openai_reasoning_settings()
            if profile is None
            or profile.inherit_openai_reasoning_config
            or explicit_reasoning_effort
            else None
        )
        if config is not None:
            if raw_setting is None:
                raw_setting, warn_deprecated_reasoning_effort = reasoning_setting_from_config(
                    config
                )
                if warn_deprecated_reasoning_effort:
                    self.logger.warning(
                        "OpenAI config 'reasoning_effort' is deprecated; use 'reasoning'."
                    )

        setting = parse_reasoning_setting(raw_setting)
        if setting is not None:
            try:
                self.set_reasoning_effort(setting)
            except ValueError as exc:
                self.logger.warning(f"Invalid reasoning setting: {exc}")

        # Determine reasoning mode for the selected model
        chosen_model = self.default_request_params.model if self.default_request_params else None
        self._reasoning_mode = self._get_model_reasoning(chosen_model)
        self._reasoning = self._reasoning_mode == "openai"
        if self._reasoning_mode:
            self.logger.info(
                f"Using reasoning model '{chosen_model}' (mode='{self._reasoning_mode}') with "
                f"'{format_reasoning_setting(self.reasoning_effort)}' reasoning effort"
            )

    def _openai_reasoning_settings(self) -> "OpenAISettings | None":
        if self.context and self.context.config:
            return self.context.config.openai
        return None

    async def _download_remote_file(
        self,
        file_url: str,
    ) -> tuple[bytes | None, str | None]:
        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
                response = await client.get(file_url)
                response.raise_for_status()
        except Exception as exc:
            self.logger.warning(
                "Failed to download remote attachment for OpenAI chat completions",
                data={"url": file_url, "error": str(exc)},
            )
            return None, None

        content_type = strip_to_none(response.headers.get("content-type", "").split(";", 1)[0])
        return response.content, content_type

    @staticmethod
    def _chat_file_filename(file_obj: dict[str, Any]) -> str | None:
        filename = file_obj.get("filename")
        if isinstance(filename, str) and filename:
            return filename
        return None

    async def _chat_file_bytes_from_url(
        self,
        file_url: str,
        filename: str | None,
    ) -> tuple[bytes | None, str | None, str | None]:
        if file_url.startswith(("http://", "https://")):
            data_bytes, mime_type = await self._download_remote_file(file_url)
            return data_bytes, filename, mime_type
        return self._file_bytes_from_url(file_url, filename)

    async def _normalize_chat_file_part(
        self,
        client: AsyncOpenAI,
        part: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        if part.get("type") != "file":
            return part, False

        file_obj = part.get("file")
        if not isinstance(file_obj, dict):
            return part, False

        file_url = file_obj.get("file_url")
        if not isinstance(file_url, str) or not file_url:
            return part, False

        filename = self._chat_file_filename(file_obj)
        # Content-hash caching needs the bytes, so key remote files by URL to avoid
        # re-downloading every history attachment on every turn.
        remote_key = (
            f"url:{filename or ''}:{file_url}"
            if file_url.startswith(("http://", "https://"))
            else None
        )
        if remote_key is not None:
            if cached := self._file_id_cache.get(remote_key):
                return {"type": "file", "file": {"file_id": cached}}, True
            if plan_upload(remote_key):
                return part, False
        data_bytes, filename, mime_type = await self._chat_file_bytes_from_url(file_url, filename)
        if data_bytes is None:
            return part, False

        resolved_mime_type = mime_type or guess_mime_type(filename or file_url)
        file_id = await self._upload_file_bytes(
            client,
            data_bytes,
            filename,
            resolved_mime_type,
            already_counted=remote_key is not None,
        )
        if remote_key is not None:
            self._file_id_cache[remote_key] = file_id
        return {"type": "file", "file": {"file_id": file_id}}, True

    async def _normalize_chat_content_parts(
        self,
        client: AsyncOpenAI,
        content: list[Any],
    ) -> tuple[list[Any], bool]:
        updated_content: list[Any] = []
        changed = False
        for part in content:
            if not isinstance(part, dict):
                updated_content.append(part)
                continue

            updated_part, part_changed = await self._normalize_chat_file_part(client, part)
            updated_content.append(updated_part)
            changed = changed or part_changed
        return updated_content, changed

    async def _normalize_chat_message_files(
        self,
        client: AsyncOpenAI,
        message: ChatCompletionMessageParam,
    ) -> ChatCompletionMessageParam:
        # Metadata may supply SDK message objects rather than JSON dictionaries.
        if not isinstance(message, dict):
            return message
        content = message.get("content")
        if not isinstance(content, list):
            return message

        updated_content, changed = await self._normalize_chat_content_parts(client, content)
        if not changed:
            return message

        return cast(
            "ChatCompletionMessageParam",
            {**message, "content": updated_content},
        )

    async def _normalize_chat_completion_files(
        self,
        client: AsyncOpenAI,
        messages: list[ChatCompletionMessageParam],
    ) -> list[ChatCompletionMessageParam]:
        async def walk() -> list[ChatCompletionMessageParam]:
            return [
                await self._normalize_chat_message_files(client, message) for message in messages
            ]

        normalized, _ = await run_with_upload_progress(
            walk, partial(self._log_upload_progress, model=self.default_request_params.model)
        )
        return normalized

    def _resolve_reasoning_effort(self) -> str | None:
        return resolve_openai_reasoning_effort(
            self, self.reasoning_effort, DEFAULT_REASONING_EFFORT, "OpenAI"
        )

    def _initialize_default_params(self, kwargs: dict) -> RequestParams:
        """Initialize OpenAI-specific default parameters"""
        profile = self.provider_profile
        if profile is None:
            if self.provider == Provider.OPENAI and not self._is_official_openai_endpoint():
                chosen_model = self._resolve_default_model_name(
                    kwargs.get("model"), DEFAULT_OPENAI_MODEL
                )
                return RequestParams(
                    model=chosen_model,
                    system_prompt=self.instruction,
                    parallel_tool_calls=True,
                    max_iterations=DEFAULT_MAX_ITERATIONS,
                    use_history=True,
                )
            return self._initialize_default_params_with_model_fallback(kwargs, DEFAULT_OPENAI_MODEL)

        if profile.use_model_db_max_tokens:
            base_params = self._initialize_default_params_with_model_fallback(
                kwargs, profile.default_model
            )
            base_params.parallel_tool_calls = profile.parallel_tool_calls
            return base_params

        chosen_model = self._resolve_default_model_name(kwargs.get("model"), profile.default_model)
        return RequestParams(
            model=chosen_model,
            system_prompt=self.instruction,
            parallel_tool_calls=profile.parallel_tool_calls,
            max_iterations=DEFAULT_MAX_ITERATIONS,
            use_history=True,
        )

    def _provider_base_url(self) -> str | None:
        profile = self.provider_profile
        if profile is not None:
            return resolve_profile_base_url(
                self._get_provider_config(),
                default_base_url=profile.default_base_url,
                base_url_env=profile.base_url_env,
                base_url_env_ignore_empty=profile.base_url_env_ignore_empty,
            )
        if self.context.config and self.context.config.openai:
            return self.context.config.openai.base_url
        return None

    def _provider_default_headers(self) -> dict[str, str] | None:
        """
        Get custom headers from configuration.
        Subclasses can override this to provide provider-specific headers.
        """
        provider_config = self._get_provider_config()
        return getattr(provider_config, "default_headers", None) if provider_config else None

    @property
    def _classify_provider_tls_errors(self) -> bool:
        return True

    @cached_property
    def _runtime_probe_cache(self) -> RuntimeProbeCache | None:
        # Do not share authenticated discovery results or failures across trust contexts.
        base_url = self._effective_openai_base_url()
        if base_url and base_url.lower().startswith("http://"):
            return None
        return RuntimeProbeCache(self._provider_ssl_context)

    def _openai_client(self) -> AsyncOpenAI:
        """
        Create an OpenAI client instance.
        Subclasses can override this to provide different client types (e.g., AzureOpenAI).

        Note: The returned client should be used within an async context manager
        to ensure proper cleanup of aiohttp sessions.
        """
        from openai import DefaultAioHttpClient

        options = self._provider_http_options(self._effective_openai_base_url())
        make_client = partial(DefaultAioHttpClient, **options)
        return _build_provider_client(self, make_client)

    def _emit_tool_notification_fallback(
        self,
        tool_calls: Any,
        notified_indices: set[int],
        *,
        model: str,
    ) -> None:
        """Emit start/stop notifications when streaming metadata was missing."""
        if not tool_calls:
            return

        for index, tool_call in enumerate(tool_calls):
            if index in notified_indices:
                continue

            tool_name = None
            tool_use_id = None

            try:
                tool_use_id = getattr(tool_call, "id", None)
                function = getattr(tool_call, "function", None)
                if function:
                    tool_name = getattr(function, "name", None)
            except Exception:
                tool_use_id = None
                tool_name = None

            if not tool_name:
                tool_name = "tool"
            if not tool_use_id:
                tool_use_id = f"tool-{index}"

            self._emit_fallback_tool_notification_event(
                tool_name=tool_name,
                tool_use_id=tool_use_id,
                index=index,
                model=model,
            )

    def _handle_reasoning_delta(
        self,
        *,
        reasoning_mode: str | None,
        reasoning_text: str,
        reasoning_active: bool,
        reasoning_segments: ReasoningTextAccumulator,
    ) -> bool:
        """Stream reasoning text and track whether a thinking block is open."""
        if not self._should_emit_reasoning_stream(reasoning_mode):
            return reasoning_active

        if not reasoning_text:
            return reasoning_active

        normalized_text = reasoning_segments.append(reasoning_text)
        if not normalized_text:
            return reasoning_active

        if reasoning_mode == "tags":
            if not reasoning_active:
                reasoning_active = True
            self._notify_stream_listeners(StreamChunk(text=normalized_text, is_reasoning=True))
            return reasoning_active

        if reasoning_mode in {
            "stream",
            "reasoning_content",
            "gpt_oss",
            "openai",
        }:
            # Emit reasoning as-is
            self._notify_stream_listeners(StreamChunk(text=normalized_text, is_reasoning=True))
            return reasoning_active

        return reasoning_active

    def _should_emit_reasoning_stream(self, reasoning_mode: str | None) -> bool:
        """Allow subclasses to suppress streamed reasoning display."""
        return True

    def _effective_openai_base_url(self) -> str | None:
        base_url = self._base_url()
        if base_url:
            return base_url
        if type(self) is OpenAILLM and self.provider == Provider.OPENAI:
            return (os.getenv("OPENAI_BASE_URL") or "").strip() or None
        return None

    def _is_official_openai_endpoint(self) -> bool:
        if type(self) is not OpenAILLM or self.provider != Provider.OPENAI:
            return False
        return not is_custom_openai_base_url(self._effective_openai_base_url())

    def _uses_custom_endpoint_reasoning_shaping(self) -> bool:
        return self.provider == Provider.GENERIC or (
            self.provider == Provider.OPENAI and not self._is_official_openai_endpoint()
        )

    def _custom_endpoint_route_profile(self, model: str | None):
        if not self._uses_custom_endpoint_reasoning_shaping() or not model:
            return None
        from fast_agent.llm.provider.openai.huggingface_router_profiles import (
            resolve_custom_endpoint_profile,
        )

        profile_name = (
            self._resolved_model_spec.profile_name
            if self._resolved_model_spec is not None and self._resolved_model_matches(model)
            else None
        )
        return resolve_custom_endpoint_profile(model, profile_name=profile_name)

    def _preserves_raw_reasoning_history(self, model: str) -> bool:
        """Return whether provider history must replay raw reasoning deltas."""
        profile = self._custom_endpoint_route_profile(model)
        return profile is not None and profile.preserve_raw_reasoning

    def _handle_tool_delta(
        self,
        *,
        delta_tool_calls: Any,
        tool_call_started: dict[int, dict[str, Any]],
        model: str,
        notified_tool_indices: set[int],
    ) -> None:
        """Emit tool call start/delta events and keep state in sync."""
        for tool_call in delta_tool_calls:
            index = tool_call.index
            if index is None:
                continue

            existing_info = tool_call_started.get(index)

            # Get current chunk values
            chunk_id = tool_call.id
            chunk_name = (
                tool_call.function.name if tool_call.function and tool_call.function.name else None
            )

            # Accumulate values: prefer new, fall back to existing
            tool_use_id = chunk_id or (existing_info.get("tool_use_id") if existing_info else None)
            function_name = chunk_name or (
                existing_info.get("tool_name") if existing_info else None
            )

            # Always create/update tracking entry when we have any new info
            # This ensures we accumulate metadata across chunks
            if chunk_id or chunk_name:
                if existing_info is None:
                    tool_call_started[index] = {
                        "tool_name": function_name,
                        "tool_use_id": tool_use_id,
                        "notified": False,
                    }
                    existing_info = tool_call_started[index]
                else:
                    if tool_use_id:
                        existing_info["tool_use_id"] = tool_use_id
                    if function_name:
                        existing_info["tool_name"] = function_name

            # Fire "start" notification once we have BOTH values
            if (
                existing_info
                and not existing_info.get("notified")
                and existing_info.get("tool_use_id")
                and existing_info.get("tool_name")
            ):
                self._notify_tool_stream_listeners(
                    "start",
                    {
                        "tool_name": existing_info["tool_name"],
                        "tool_use_id": existing_info["tool_use_id"],
                        "index": index,
                    },
                )
                self.logger.info(
                    "Model started streaming tool call",
                    data={
                        "progress_action": ProgressAction.CALLING_TOOL,
                        "agent_name": self.name,
                        "model": model,
                        "tool_name": existing_info["tool_name"],
                        "tool_use_id": existing_info["tool_use_id"],
                        "tool_event": "start",
                    },
                )
                existing_info["notified"] = True
                notified_tool_indices.add(index)

            if tool_call.function and tool_call.function.arguments:
                info = tool_call_started.setdefault(
                    index,
                    {
                        "tool_name": function_name,
                        "tool_use_id": tool_use_id,
                        "notified": False,
                    },
                )
                self._notify_tool_stream_listeners(
                    "delta",
                    {
                        "tool_name": info.get("tool_name"),
                        "tool_use_id": info.get("tool_use_id"),
                        "index": index,
                        "chunk": tool_call.function.arguments,
                    },
                )

    def _process_stream_chunk_common(
        self,
        chunk: Any,
        *,
        reasoning_mode: Any,
        reasoning_active: bool,
        reasoning_segments: ReasoningTextAccumulator,
        raw_reasoning_segments: list[str],
        tool_call_started: dict[int, dict[str, Any]],
        model: str,
        notified_tool_indices: set[int],
        cumulative_content: str,
        estimated_tokens: int,
    ) -> tuple[str, int, bool, str | None]:
        """Process common streaming chunk logic shared by multiple stream processing methods.

        Returns:
            Tuple of (cumulative_content, estimated_tokens, reasoning_active, incremental_content)
        """
        incremental: str | None = None
        if chunk.choices:
            choice = chunk.choices[0]
            delta = choice.delta
            reasoning_text = self._extract_reasoning_text(
                reasoning=getattr(delta, "reasoning", None),
                reasoning_content=getattr(delta, "reasoning_content", None),
                reasoning_text=getattr(delta, "reasoning_text", None),
            )
            if reasoning_text:
                raw_reasoning_segments.append(reasoning_text)
            reasoning_active = self._handle_reasoning_delta(
                reasoning_mode=reasoning_mode,
                reasoning_text=reasoning_text,
                reasoning_active=reasoning_active,
                reasoning_segments=reasoning_segments,
            )

            # Handle tool call streaming
            if delta.tool_calls:
                self._handle_tool_delta(
                    delta_tool_calls=delta.tool_calls,
                    tool_call_started=tool_call_started,
                    model=model,
                    notified_tool_indices=notified_tool_indices,
                )

            # Handle text content streaming
            cumulative_content, estimated_tokens, reasoning_active, incremental = (
                self._apply_content_delta(
                    delta_content=delta.content,
                    cumulative_content=cumulative_content,
                    model=model,
                    estimated_tokens=estimated_tokens,
                    reasoning_active=reasoning_active,
                )
            )

            # Fire "stop" event when tool calls complete
            if choice.finish_reason == "tool_calls":
                self._finalize_tool_calls_on_stop(
                    tool_call_started=tool_call_started,
                    model=model,
                    notified_tool_indices=notified_tool_indices,
                )

        return cumulative_content, estimated_tokens, reasoning_active, incremental

    def _finalize_tool_calls_on_stop(
        self,
        *,
        tool_call_started: dict[int, dict[str, Any]],
        model: str,
        notified_tool_indices: set[int],
    ) -> None:
        """Emit stop events for any in-flight tool calls and clear state."""
        for index, info in list(tool_call_started.items()):
            self._notify_tool_stream_listeners(
                "stop",
                {
                    "tool_name": info.get("tool_name"),
                    "tool_use_id": info.get("tool_use_id"),
                    "index": index,
                },
            )
            self.logger.info(
                "Model finished streaming tool call",
                data={
                    "progress_action": ProgressAction.CALLING_TOOL,
                    "agent_name": self.name,
                    "model": model,
                    "tool_name": info.get("tool_name"),
                    "tool_use_id": info.get("tool_use_id"),
                    "tool_event": "stop",
                    "tool_terminal": True,
                },
            )
            notified_tool_indices.add(index)
        tool_call_started.clear()

    def _emit_text_delta(
        self,
        *,
        content: str,
        model: str,
        estimated_tokens: int,
        reasoning_active: bool,
    ) -> tuple[int, bool]:
        """Emit text deltas and close any active reasoning block."""
        if reasoning_active:
            reasoning_active = False

        self._notify_stream_listeners(StreamChunk(text=content, is_reasoning=False))
        estimated_tokens = self._update_streaming_progress(content, model, estimated_tokens)
        self._notify_tool_stream_listeners(
            "text",
            {
                "chunk": content,
            },
        )

        return estimated_tokens, reasoning_active

    def _close_reasoning_if_active(self, reasoning_active: bool) -> bool:
        """Return reasoning state; kept for symmetry."""
        return False if reasoning_active else reasoning_active

    @staticmethod
    def _extract_incremental_delta(delta: str, cumulative: str) -> tuple[str, str]:
        """Return the incremental portion of a possibly cumulative stream delta."""
        if not delta:
            return "", cumulative
        if cumulative and delta.startswith(cumulative):
            return delta[len(cumulative) :], delta
        return delta, cumulative + delta

    def _apply_content_delta(
        self,
        *,
        delta_content: str | None,
        cumulative_content: str,
        model: str,
        estimated_tokens: int,
        reasoning_active: bool,
    ) -> tuple[str, int, bool, str]:
        """Apply a content delta, returning updated state and any incremental text."""
        if not delta_content:
            return cumulative_content, estimated_tokens, reasoning_active, ""

        incremental, cumulative_content = self._extract_incremental_delta(
            delta_content, cumulative_content
        )
        if incremental:
            estimated_tokens, reasoning_active = self._emit_text_delta(
                content=incremental,
                model=model,
                estimated_tokens=estimated_tokens,
                reasoning_active=reasoning_active,
            )

        return cumulative_content, estimated_tokens, reasoning_active, incremental

    async def _process_stream(
        self,
        stream,
        model: str,
        capture_filename: Path | None = None,
    ) -> tuple[Any, list[str]]:
        """Process the streaming response and display real-time token usage."""
        from openai.lib.streaming.chat import ChatCompletionStreamState

        # Track estimated output tokens by counting text chunks
        estimated_tokens = 0
        reasoning_active = False
        reasoning_segments = ReasoningTextAccumulator(normalizer=normalize_reasoning_delta)
        raw_reasoning_segments: list[str] = []
        reasoning_mode = self._effective_reasoning_mode(model)

        # For providers/models that emit non-OpenAI deltas, fall back to manual accumulation
        stream_mode = self._get_model_stream_mode(model)
        provider_requires_manual = self.provider in [
            Provider.GENERIC,
            Provider.OPENROUTER,
        ]
        if stream_mode == "manual" or provider_requires_manual:
            return await self._process_stream_manual(stream, model, capture_filename)

        # Use ChatCompletionStreamState helper for accumulation (OpenAI only)
        state = ChatCompletionStreamState()
        cumulative_content = ""
        chunk_count = 0

        # Track tool call state for stream events
        tool_call_started: dict[int, dict[str, Any]] = {}
        notified_tool_indices: set[int] = set()

        # Process the stream chunks
        # Cancellation is handled via asyncio.Task.cancel() which raises CancelledError
        async for chunk in stream:
            chunk_count += 1
            # Save chunk if stream capture is enabled
            _save_stream_chunk(capture_filename, chunk)
            self._raise_stream_chunk_error(chunk)
            # Handle chunk accumulation
            state.handle_chunk(chunk)
            # Process streaming events for tool calls
            cumulative_content, estimated_tokens, reasoning_active, _ = (
                self._process_stream_chunk_common(
                    chunk,
                    reasoning_mode=reasoning_mode,
                    reasoning_active=reasoning_active,
                    reasoning_segments=reasoning_segments,
                    raw_reasoning_segments=raw_reasoning_segments,
                    tool_call_started=tool_call_started,
                    model=model,
                    notified_tool_indices=notified_tool_indices,
                    cumulative_content=cumulative_content,
                    estimated_tokens=estimated_tokens,
                )
            )

        if tool_call_started:
            incomplete_tools = [
                f"{info.get('tool_name', 'unknown')}:{info.get('tool_use_id', 'unknown')}"
                for info in tool_call_started.values()
            ]
            self.logger.error(
                "Tool call streaming incomplete - started but never finished",
                data={
                    "incomplete_tools": incomplete_tools,
                    "tool_count": len(tool_call_started),
                },
            )
            raise RuntimeError(format_incomplete_tool_call_error(incomplete_tools))

        if chunk_count == 0:
            raise EmptyStreamError("OpenAI streaming response yielded no chunks")

        # Check if we hit the length limit to avoid LengthFinishReasonError
        current_snapshot = state.current_completion_snapshot
        if current_snapshot.choices and current_snapshot.choices[0].finish_reason == "length":
            # Return the current snapshot directly to avoid exception
            final_completion = current_snapshot
        else:
            # Get the final completion with usage data (may include structured output parsing)
            final_completion = state.get_final_completion()

        reasoning_active = self._close_reasoning_if_active(reasoning_active)

        # Log final usage information
        usage = _openai_usage(final_completion)
        if usage:
            actual_tokens = usage.completion_tokens
            # Emit final progress with actual token count
            token_str = str(actual_tokens).rjust(5)
            data = {
                "progress_action": ProgressAction.STREAMING,
                "model": model,
                "agent_name": self.name,
                "chat_turn": self.chat_turn(),
                "details": token_str.strip(),
            }
            self.logger.info("Streaming progress", data=data)

            self.logger.info(
                f"Streaming complete - Model: {model}, Input tokens: {usage.prompt_tokens}, Output tokens: {usage.completion_tokens}"
            )

        final_message = None
        choices = _openai_choices(final_completion)
        if choices:
            final_message = getattr(choices[0], "message", None)
        tool_calls = getattr(final_message, "tool_calls", None) if final_message else None
        self._emit_tool_notification_fallback(
            tool_calls,
            notified_tool_indices,
            model=model,
        )
        history_reasoning_segments = (
            raw_reasoning_segments
            if self._preserves_raw_reasoning_history(model)
            else reasoning_segments.parts()
        )
        self._raise_if_empty_completion(
            final_completion,
            history_reasoning_segments,
            source="OpenAI streaming response",
        )

        return final_completion, history_reasoning_segments

    def _raise_stream_chunk_error(self, chunk: Any) -> None:
        if getattr(chunk, "choices", None):
            return
        error_message = getattr(chunk, "error_message", None)
        if error_message:
            raise RuntimeError(f"Provider stream error: {error_message}")

    def _normalize_role(self, role: str | None) -> str:
        """Ensure the role string matches MCP expectations."""
        default_role = "assistant"
        if not role:
            return default_role

        lowered = strip_casefold(role)
        allowed_roles = {"assistant", "user", "system", "tool"}
        if lowered in allowed_roles:
            return lowered

        for candidate in allowed_roles:
            if len(lowered) % len(candidate) == 0:
                repetitions = len(lowered) // len(candidate)
                if candidate * repetitions == lowered:
                    self.logger.info(
                        "Collapsing repeated role value from provider",
                        data={
                            "original_role": role,
                            "normalized_role": candidate,
                        },
                    )
                    return candidate

        self.logger.warning(
            "Model emitted unsupported role; defaulting to assistant",
            data={"original_role": role},
        )
        return default_role

    def _record_manual_tool_call_delta(
        self,
        delta_tool_call: Any,
        state: _ManualOpenAIStreamState,
    ) -> None:
        if delta_tool_call.index is None:
            return

        tool_call = state.tool_calls_map.setdefault(
            delta_tool_call.index,
            {
                "id": delta_tool_call.id,
                "type": delta_tool_call.type or "function",
                "function": {
                    "name": (delta_tool_call.function.name if delta_tool_call.function else None),
                    "arguments": "",
                },
            },
        )

        if delta_tool_call.id:
            tool_call["id"] = delta_tool_call.id
        if not delta_tool_call.function:
            return
        if delta_tool_call.function.name:
            tool_call["function"]["name"] = delta_tool_call.function.name
        if delta_tool_call.function.arguments is not None:
            tool_call["function"]["arguments"] += delta_tool_call.function.arguments

    def _record_manual_stream_choice(
        self,
        chunk: Any,
        state: _ManualOpenAIStreamState,
    ) -> None:
        if not chunk.choices:
            return

        choice = chunk.choices[0]
        if choice.delta.role:
            state.role = choice.delta.role
        if choice.delta.tool_calls:
            for delta_tool_call in choice.delta.tool_calls:
                self._record_manual_tool_call_delta(delta_tool_call, state)
        if choice.delta.function_call:
            state.function_call = choice.delta.function_call
        if choice.finish_reason:
            state.finish_reason = choice.finish_reason

    def _record_manual_stream_chunk(
        self,
        chunk: Any,
        *,
        model: str,
        reasoning_mode: str | None,
        state: _ManualOpenAIStreamState,
    ) -> None:
        (
            state.cumulative_content,
            state.estimated_tokens,
            state.reasoning_active,
            incremental,
        ) = self._process_stream_chunk_common(
            chunk,
            reasoning_mode=reasoning_mode,
            reasoning_active=state.reasoning_active,
            reasoning_segments=state.reasoning_segments,
            raw_reasoning_segments=state.raw_reasoning_segments,
            tool_call_started=state.tool_call_started,
            model=model,
            notified_tool_indices=state.notified_tool_indices,
            cumulative_content=state.cumulative_content,
            estimated_tokens=state.estimated_tokens,
        )
        if incremental:
            state.accumulated_content += incremental

        self._record_manual_stream_choice(chunk, state)
        usage = _openai_usage(chunk)
        if usage:
            state.usage_data = usage

    @staticmethod
    def _manual_stream_tool_calls(
        state: _ManualOpenAIStreamState,
    ) -> list[ChatCompletionMessageToolCall] | None:
        from openai.types.chat import ChatCompletionMessageToolCall
        from openai.types.chat.chat_completion_message_tool_call import Function

        tool_calls = []
        for idx in sorted(state.tool_calls_map):
            tool_call_data = state.tool_calls_map[idx]
            if not tool_call_data["id"] or not tool_call_data["function"]["name"]:
                continue
            tool_calls.append(
                ChatCompletionMessageToolCall(
                    id=tool_call_data["id"],
                    type=tool_call_data["type"],
                    function=Function(
                        name=tool_call_data["function"]["name"],
                        arguments=tool_call_data["function"]["arguments"],
                    ),
                )
            )
        return tool_calls or None

    def _raise_for_incomplete_manual_tools(
        self,
        state: _ManualOpenAIStreamState,
    ) -> None:
        if not state.tool_call_started:
            return

        incomplete_tools = [
            f"{info.get('tool_name', 'unknown')}:{info.get('tool_use_id', 'unknown')}"
            for info in state.tool_call_started.values()
        ]
        self.logger.error(
            "Tool call streaming incomplete - started but never finished",
            data={
                "incomplete_tools": incomplete_tools,
                "tool_count": len(state.tool_call_started),
            },
        )
        raise RuntimeError(format_incomplete_tool_call_error(incomplete_tools))

    def _manual_stream_completion(self, state: _ManualOpenAIStreamState) -> Any:
        from openai.types.chat import ChatCompletionMessage

        message = ChatCompletionMessage(
            content=state.accumulated_content,
            role=cast("Any", state.role),
            tool_calls=cast("Any", self._manual_stream_tool_calls(state)),
            function_call=state.function_call,
            refusal=None,
            annotations=None,
            audio=None,
        )

        final_completion = SimpleNamespace()
        final_completion.choices = [SimpleNamespace()]
        final_completion.choices[0].message = message
        final_completion.choices[0].finish_reason = state.finish_reason
        final_completion.usage = state.usage_data
        return final_completion

    @staticmethod
    def _message_reasoning_parts(message: ChatCompletionMessage) -> list[str]:
        model_extra = message.model_extra or {}
        reasoning_text = OpenAILLM._extract_reasoning_text(
            reasoning=model_extra.get("reasoning"),
            reasoning_content=model_extra.get("reasoning_content"),
            reasoning_text=model_extra.get("reasoning_text"),
        )
        return [reasoning_text] if reasoning_text.strip() else []

    @classmethod
    def _completion_has_substantive_output(
        cls,
        completion: object,
        reasoning_parts: list[str],
    ) -> bool:
        from openai.types.chat import ChatCompletionMessage

        if any(part.strip() for part in reasoning_parts):
            return True

        choices = _openai_choices(completion)
        if not isinstance(choices, list) or not choices:
            return False
        choice = choices[0]
        message = choice.message
        if not isinstance(message, ChatCompletionMessage):
            return False
        if isinstance(message.content, str) and message.content.strip():
            return True
        if isinstance(message.refusal, str) and message.refusal.strip():
            return True
        if message.tool_calls or message.function_call or message.audio:
            return True
        return choice.finish_reason in {"content_filter", "sensitive"}

    @classmethod
    def _raise_if_empty_completion(
        cls,
        completion: object,
        reasoning_parts: list[str],
        *,
        source: str,
    ) -> None:
        if cls._completion_has_substantive_output(completion, reasoning_parts):
            return
        raise EmptyStreamError(f"{source} contained no usable completion")

    def _log_manual_stream_usage(
        self,
        state: _ManualOpenAIStreamState,
        model: str,
    ) -> None:
        if not state.usage_data:
            return

        actual_tokens = getattr(state.usage_data, "completion_tokens", state.estimated_tokens)
        token_str = str(actual_tokens).rjust(5)
        self.logger.info(
            "Streaming progress",
            data={
                "progress_action": ProgressAction.STREAMING,
                "model": model,
                "agent_name": self.name,
                "chat_turn": self.chat_turn(),
                "details": token_str.strip(),
            },
        )
        self.logger.info(
            f"Streaming complete - Model: {model}, Input tokens: {getattr(state.usage_data, 'prompt_tokens', 0)}, Output tokens: {actual_tokens}"
        )

    # TODO - as per other comment this needs to go in another class. There are a number of "special" cases dealt with
    # here to deal with OpenRouter idiosyncrasies between e.g. Anthropic and Gemini models.
    async def _process_stream_manual(
        self,
        stream,
        model: str,
        capture_filename: Path | None = None,
    ) -> tuple[Any, list[str]]:
        """Manual stream processing for providers like Ollama that may not work with ChatCompletionStreamState."""
        state = _ManualOpenAIStreamState()
        reasoning_mode = self._effective_reasoning_mode(model)

        async for chunk in stream:
            _save_stream_chunk(capture_filename, chunk)
            self._record_manual_stream_chunk(
                chunk,
                model=model,
                reasoning_mode=reasoning_mode,
                state=state,
            )

        self._raise_for_incomplete_manual_tools(state)
        final_completion = self._manual_stream_completion(state)
        reasoning_parts = (
            state.raw_reasoning_segments
            if self._preserves_raw_reasoning_history(model)
            else state.reasoning_segments.parts()
        )
        self._raise_if_empty_completion(
            final_completion,
            reasoning_parts,
            source="OpenAI manual streaming response",
        )
        self._log_manual_stream_usage(state, model)

        final_message = final_completion.choices[0].message if final_completion.choices else None
        tool_calls = getattr(final_message, "tool_calls", None) if final_message else None
        self._emit_tool_notification_fallback(
            tool_calls,
            state.notified_tool_indices,
            model=model,
        )

        return final_completion, reasoning_parts

    def _openai_completion_model_name(self, params: RequestParams | None) -> str:
        resolved = self.get_request_params(request_params=params)
        return resolved.model or self.default_request_params.model or DEFAULT_OPENAI_MODEL

    def _openai_completion_request(
        self,
        message: list[ChatCompletionMessageParam] | None,
        request_params: RequestParams | None,
        tools: list[Tool] | None,
    ) -> _OpenAICompletionRequest:
        params = self.get_request_params(request_params=request_params)
        model_name = self._openai_completion_model_name(params)
        messages = self._openai_completion_messages(message, params)
        available_tools = self._openai_completion_tools(tools, model_name)
        arguments = self._prepare_api_request(messages, available_tools, params)
        if not self._reasoning and params.stop_sequences:
            arguments["stop"] = params.stop_sequences
        return _OpenAICompletionRequest(
            params=params,
            model_name=model_name,
            messages=messages,
            arguments=arguments,
        )

    def _openai_completion_messages(
        self,
        message: list[ChatCompletionMessageParam] | None,
        request_params: RequestParams,
    ) -> list[ChatCompletionMessageParam]:
        from openai.types.chat import ChatCompletionSystemMessageParam

        messages: list[ChatCompletionMessageParam] = []
        system_prompt = self.instruction or request_params.system_prompt
        if system_prompt:
            messages.append(ChatCompletionSystemMessageParam(role="system", content=system_prompt))
        if message:
            messages.extend(cast("list[ChatCompletionMessageParam]", message))
        return messages

    def _openai_completion_tools(
        self,
        tools: list[Tool] | None,
        model_name: str,
    ) -> list[ChatCompletionToolParam] | None:
        available_tools = cast(
            "list[ChatCompletionToolParam]",
            [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description if tool.description else "",
                        "parameters": self.adjust_schema(tool.input_schema, model_name=model_name),
                    },
                }
                for tool in tools or []
            ],
        )
        if available_tools:
            return available_tools
        if self.provider in [Provider.DEEPSEEK, Provider.ALIYUN]:
            return None
        return []

    def _uses_extended_stream_timeouts(self) -> bool:
        return self.provider == Provider.OPENAI and not self._is_official_openai_endpoint()

    def get_request_params(self, request_params: RequestParams | None = None) -> RequestParams:
        resolved = super().get_request_params(request_params)
        if self._uses_extended_stream_timeouts():
            return apply_extended_stream_idle_timeout(resolved)
        return resolved

    def _stream_start_timeout(self, request_params: RequestParams) -> float | None:
        if self._uses_extended_stream_timeouts():
            return resolve_extended_stream_start_timeout(request_params)
        return request_params.streaming_timeout

    def _detect_exact_repetition(self) -> bool:
        # Length-stop classification is shared by all Chat adapters. Keep the
        # existing, independent mid-stream interruption policy unchanged.
        return self.provider in (Provider.OPENAI, Provider.GENERIC, Provider.HUGGINGFACE)

    async def _observe_openai_stream(
        self, stream: AsyncIterable[Any], model: str, upstream_provider: str | None
    ) -> AsyncIterator[Any]:
        usage = self.usage_accumulator.current_request()
        guard = usage.guard if usage else None
        monitor = (
            ChatRepetitionMonitor(
                structured=guard.structured, detect_repetition=self._detect_exact_repetition()
            )
            if guard
            else None
        )
        try:
            async for chunk in stream:
                self._track_openai_response_usage(
                    chunk,
                    model,
                    upstream_provider=upstream_provider,
                    receipt=True,
                )
                if monitor:
                    monitor.observe(chunk)
                yield chunk
            if monitor:
                monitor.finish()
        finally:
            if monitor and guard:
                guard.visible_match = monitor.visible_match
                guard.stream_veto = monitor.stream_veto
                guard.length_trailer = monitor.length_trailer

    async def _discard_repetition(self, hit: RepetitionDetected, *, stream: Any = None) -> None:
        """Seal the rejected inference even if cleanup is interrupted."""
        usage = self.usage_accumulator.current_request()
        assert usage and usage.guard and usage.response_id
        rejected_id = usage.response_id
        self._close_failed_attempt(hit)
        usage.guard.last_rejected_id = rejected_id
        self._notify_stream_listeners(StreamChunk(event="rollback"))
        cleanup = "non_streaming"
        try:
            if stream is not None:
                close = getattr(stream, "close", None) or getattr(stream, "aclose", None)
                if not close:
                    cleanup = "unavailable"
                else:
                    async with asyncio.timeout(5):
                        await close()
                    cleanup = "closed"
        except asyncio.CancelledError:
            cleanup = "cancelled"
            raise
        except TimeoutError:
            cleanup = "timeout"
        except Exception:
            cleanup = "failed"
        finally:
            trace.note("repetition.cleanup", response_id=rejected_id, outcome=cleanup)
        if cleanup not in ("closed", "non_streaming"):
            raise RepetitionError("repetition_unsafe_replay", "stream cleanup unconfirmed")

    def _repetition_arguments(
        self, arguments: dict[str, Any], guard: RepetitionGuard
    ) -> dict[str, Any]:
        """Overlay only the wire copy, never the normalized input or provider history."""
        if guard.generation == 1:
            return arguments
        if not repetition_replay_allowed():
            raise RepetitionError("repetition_unsafe_replay", "irreversible output sink")
        extra = arguments.get("extra_body") or {}
        tools = extra.get("tools", arguments.get("tools")) or []
        if (
            arguments.get("web_search_options") is not None
            or extra.get("web_search_options") is not None
            or extra.get("plugins")
            or extra.get("conversation")
            or extra.get("previous_response_id")
            or any(tool.get("type") != "function" for tool in tools)
        ):
            raise RepetitionError("repetition_unsafe_replay", "possible hosted execution")
        if "messages" in extra or not isinstance(arguments.get("messages"), list):
            raise RepetitionError("repetition_unsafe_replay", "ambiguous message override")
        if not guard.hint:
            return arguments
        messages = [*arguments["messages"], {"role": "user", "content": guard.hint}]
        budget = arguments.get("max_completion_tokens") or arguments.get("max_tokens")
        if (
            budget
            and clamp_outbound_max_tokens(
                budget,
                context_window=self._effective_context_window(),
                messages=messages,
                tools=tools,
            )
            < budget
        ):
            raise RepetitionError("repetition_unsafe_replay", "no context for recovery note")
        return {**arguments, "messages": messages}

    def _recover_reasoning_limit(
        self,
        request: _OpenAICompletionRequest,
        result: _OpenAICompletionResponse,
        usage: RequestUsage,
    ) -> bool:
        """One completed, metered reasoning-only length stop, before history is updated."""
        guard = usage.guard
        if not guard or not result.streamed:
            return False
        choices = _openai_choices(result.response)
        if not choices or getattr(choices[0], "finish_reason", None) != "length":
            return False

        args = request.arguments
        extra = args.get("extra_body") or {}
        # Keep only bounded classifications. Never emit raw provider fields.
        if guard.stream_veto:
            guard.length_recovery_skip = guard.stream_veto
        elif guard.exhaustion_recovery:
            guard.length_recovery_skip = "recovery_exhausted"
        elif not guard.max_replacements:
            guard.length_recovery_skip = "no_budget"
        elif usage.attempt != 1:
            guard.length_recovery_skip = "prior_attempt"
        elif guard.structured or any(
            body.get("response_format") is not None for body in (args, extra)
        ):
            guard.length_recovery_skip = "structured"
        elif not usage.pending or usage.pending.prompt.total is None or usage.partial:
            guard.length_recovery_skip = "incomplete_receipt"
        elif not args.get("tools") or args.get("tool_choice") == "none":
            guard.length_recovery_skip = "no_tools"
        elif any(key in extra for key in ("model", "tools", "tool_choice")):
            guard.length_recovery_skip = "request_override"
        elif any(
            body.get(field) is not None
            for body in (args, extra)
            for field in ("max_tokens", "max_completion_tokens")
        ):
            guard.length_recovery_skip = "explicit_limit"
        else:
            # Use the reported breakdown, never the model name or an inferred cap.
            # Allow a small framing margin, not an unaccounted partial answer.
            tokens = usage.pending.completion
            if tokens.total is None or tokens.reasoning is None:
                guard.length_recovery_skip = "missing_token_counts"
            elif tokens.total < 65_536 or not 0 <= tokens.total - tokens.reasoning <= 16:
                guard.length_recovery_skip = "token_threshold"
        if guard.length_recovery_skip:
            return False
        # Validate the existing replay restrictions before discarding anything.
        # An ineligible reply must retain its original MAX_TOKENS semantics.
        try:
            self._repetition_arguments(args, replace(guard, generation=2, exhaustion_recovery=True))
        except RepetitionError:
            guard.length_recovery_skip = "unsafe_replay"
            return False
        # Classify even in observation-only mode: this reason identifies calls
        # that passed every check but would require an opt-in to spend more tokens.
        if not guard.recover_reasoning_exhaustion:
            guard.length_recovery_skip = "recovery_disabled"
            return False
        guard.exhaustion_recovery = True
        rejected_id = usage.response_id
        guard.empty_retry_used = True
        # This was a completed inference. Keep normal attribution (including
        # reasoning effort) but do not advance context or retain raw usage.
        assert usage.pending is not None
        self._finalize_turn_usage(
            usage.pending.model_copy(update={"discarded": True, "raw_usage": None})
        )
        self._record_inference(usage, Prompt.assistant(stop_reason=LlmStopReason.MAX_TOKENS))
        self._notify_stream_listeners(StreamChunk(event="rollback"))
        guard.last_rejected_id = rejected_id
        guard.generation += 1
        return True

    def _uses_prompt_image_limits(self) -> bool:
        return False

    def _prepare_chat_image_limit(self, request: _OpenAICompletionRequest) -> None:
        resolved = self._prompt_image_limits.for_request(self, request.arguments, key="messages")
        if resolved is None:
            return
        model, policy = resolved
        if policy.adaptive:
            request.auto_image_model = model
        if policy.limit is not None:
            self._fit_chat_image_count(request, policy.limit, trigger="budget")
        elif policy.adaptive and trace.enabled():
            report = observe_unchanged_images(request.messages, "chat_completions")
            self._record_image_fit(report, wire_format="chat_completions", trigger="provider")

    def _fit_chat_image_count(
        self, request: _OpenAICompletionRequest, limit: int, *, trigger: str
    ) -> None:
        # Always refit the full normalized messages, not a previous count
        # window: a lower limit must retain the original ordinals and trace.
        fitted, report = ChatRequestImageFitter().fit(
            {"messages": request.messages}, count_budget(limit), update_watermark=False
        )
        request.arguments.update(fitted)
        self._record_image_fit(report, wire_format="chat_completions", trigger=trigger)

    async def _start_chat_completion(
        self,
        client: AsyncOpenAI,
        request: _OpenAICompletionRequest,
        capture_filename: Path | None,
        *,
        stream: bool,
        timeout: float | None,
    ) -> Any:
        from openai import BadRequestError

        async def send() -> Any:
            arguments = request.arguments
            usage = self.usage_accumulator.current_request()
            if not stream:
                arguments = self._prepare_non_streaming_request(arguments)
            if request.learned_image_limit is not None:
                _save_stream_request(capture_filename, arguments)
            if usage:
                usage.chat_dispatched()
            return await await_stream_start(
                client.chat.completions.create(**arguments, timeout=_openai_streaming_timeout()),
                timeout_seconds=timeout,
                timeout_message=(
                    f"OpenAI stream did not start within {timeout} seconds."
                    if stream
                    else f"OpenAI non-streaming fallback did not complete within {timeout} seconds."
                ),
            )

        # Catch only request creation. Never replay a stream after output, or
        # grant a second count retry to an empty stream's non-streaming fallback.
        try:
            return await send()
        except BadRequestError as error:
            usage = self.usage_accumulator.current_request()
            if usage and usage.guard and usage.guard.last_rejected_id:
                raise  # Never shrink a previously accepted input for a replacement.
            if request.auto_image_model is None or request.learned_image_limit is not None:
                raise
            sent = len(image_slots(request.arguments["messages"], "chat_completions"))
            limit = rejected_image_limit(error, sent=sent)
            if limit is None:
                raise
            self._record_provider_retry(error)
            self._fit_chat_image_count(request, limit, trigger="http_400_image_count")
            self.logger.warning(
                f"Provider rejected {sent} prompt images; retrying with a limit of {limit}."
            )
            request.learned_image_limit = limit
        return await send()

    async def _create_openai_streaming_response(
        self,
        client: AsyncOpenAI,
        request: _OpenAICompletionRequest,
        capture_filename: Path | None,
    ) -> _OpenAICompletionResponse:
        timeout = request.params.streaming_timeout
        start_timeout = self._stream_start_timeout(request.params)
        usage = self.usage_accumulator.current_request()
        guard = usage.guard if usage else None
        if guard and guard.nonstream_fallback_used and guard.last_rejected_id:
            return await self._chat_nonstream_fallback(client, request, capture_filename, guard)
        try:
            stream = await self._start_chat_completion(
                client, request, capture_filename, stream=True, timeout=start_timeout
            )
        except Exception as error:
            self._record_stream_outcome(
                None, error=error, model=request.model_name, timeout_seconds=start_timeout
            )
            raise
        timed_stream = with_stream_idle_timeout(
            stream,
            idle_timeout_seconds=timeout,
            first_event_timeout_seconds=start_timeout,
        )
        usage_model, upstream_provider = self._resolve_usage_attribution(
            request.model_name, request.arguments
        )
        try:
            response, streamed_reasoning = await self._process_stream(
                self._observe_openai_stream(timed_stream, usage_model, upstream_provider),
                request.model_name,
                capture_filename,
            )
        except RepetitionDetected as hit:
            await self._discard_repetition(hit, stream=stream)
            raise
        except EmptyStreamError as exc:
            if (
                guard and guard.exhaustion_recovery
            ) or not self._fallback_to_non_streaming_on_empty_stream(request.model_name):
                self._record_stream_outcome(
                    timed_stream.timing,
                    error=exc,
                    model=request.model_name,
                    timeout_seconds=timeout,
                )
                raise
            if guard:
                guard.nonstream_fallback_used = True
            image_fit = usage.image_fit if usage else None
            self._record_provider_retry(exc)
            if image_fit is not None:
                self._record_image_fit(
                    image_fit, wire_format="chat_completions", trigger="non_streaming"
                )
            self.logger.error(
                "OpenAI stream returned no usable completion; retrying without streaming",
                data={
                    "model": request.model_name,
                    "error": str(exc),
                },
            )
            return await self._chat_nonstream_fallback(client, request, capture_filename, guard)
        except Exception as error:
            # Mid-stream failures (idle timeouts, truncated chunked responses, resets)
            # restart the whole turn, so record how far this attempt got.
            self._record_stream_outcome(
                timed_stream.timing, error=error, model=request.model_name, timeout_seconds=timeout
            )
            raise
        else:
            self._record_stream_outcome(
                timed_stream.timing, error=None, model=request.model_name, timeout_seconds=timeout
            )
        return _OpenAICompletionResponse(response, streamed_reasoning)

    async def _chat_nonstream_fallback(
        self,
        client: AsyncOpenAI,
        request: _OpenAICompletionRequest,
        capture_filename: Path | None,
        guard: RepetitionGuard | None,
    ) -> _OpenAICompletionResponse:
        from openai.types.chat import ChatCompletionMessage

        timeout = request.params.streaming_timeout
        usage_model, upstream_provider = self._resolve_usage_attribution(
            request.model_name, request.arguments
        )
        response = await self._start_chat_completion(
            client, request, capture_filename, stream=False, timeout=timeout
        )
        self._track_openai_response_usage(
            response,
            usage_model,
            upstream_provider=upstream_provider,
            receipt=True,
        )
        if guard and self._detect_exact_repetition():
            monitor = ChatRepetitionMonitor(structured=guard.structured)
            try:
                monitor.observe(response, streaming=False)
            except RepetitionDetected as hit:
                hit.output_complete = True
                guard.visible_match = monitor.visible_match
                await self._discard_repetition(hit)
                raise
            guard.visible_match = monitor.visible_match
        choices = _openai_choices(response)
        fallback_message = (
            choices[0].message
            if isinstance(choices, list)
            and choices
            and isinstance(choices[0].message, ChatCompletionMessage)
            else None
        )
        streamed_reasoning = (
            self._message_reasoning_parts(fallback_message) if fallback_message is not None else []
        )
        self._raise_if_empty_completion(
            response,
            streamed_reasoning,
            source="OpenAI non-streaming fallback response",
        )
        return _OpenAICompletionResponse(response, streamed_reasoning, streamed=False)

    async def _run_openai_completion_request(
        self,
        request: _OpenAICompletionRequest,
    ) -> _OpenAICompletionResponse:
        from openai import APIStatusError

        async with self._openai_client() as client:
            arguments = dict(request.arguments)
            messages_arg = arguments.get("messages")
            if isinstance(messages_arg, list):
                arguments["messages"] = await self._normalize_chat_completion_files(
                    client, messages_arg
                )
            normalized_request = _OpenAICompletionRequest(
                params=request.params,
                model_name=request.model_name,
                messages=request.messages,
                arguments=arguments,
            )
            if self._uses_prompt_image_limits():
                # Keep the complete normalized input for refits. Only the wire
                # arguments change; the original request still owns history.
                normalized_request.messages = arguments["messages"]
                self._prepare_chat_image_limit(normalized_request)
            usage = self.usage_accumulator.current_request()
            if (
                trace.enabled()
                and usage
                and usage.converter_image_losses
                and usage.image_fit is None
            ):
                extra = arguments.get("extra_body")
                actual = arguments.get("messages")
                if isinstance(extra, dict):
                    actual = extra.get("messages", actual)
                report = (
                    observe_unchanged_images(actual, "chat_completions")
                    if isinstance(actual, list)
                    else None
                )
                self._record_image_fit(report, wire_format="chat_completions", trigger="provider")
            self._log_chat_progress(self.chat_turn(), model=request.model_name)
            capture_filename = _stream_capture_filename(self.chat_turn())
            _save_stream_request(capture_filename, normalized_request.arguments)
            # Stay inside the existing shared transport budget. Reuse the fitted
            # snapshot and client, not the tool runner or the user's full turn.
            guard = usage.guard if usage else None
            while True:
                wire_request = normalized_request
                if guard and guard.last_rejected_id:
                    wire_request = replace(
                        normalized_request,
                        arguments=self._repetition_arguments(normalized_request.arguments, guard),
                    )
                    if usage and usage.response_id is None:
                        if guard.exhaustion_recovery:
                            self.logger.warning(
                                "Reasoning exhausted the output budget; retrying once with a tool-use hint"
                            )
                        else:
                            self.logger.warning(
                                f"Repetition detected; retrying {guard.generation - 1}/{guard.max_replacements}"
                            )
                        image_fit = usage.image_fit
                        cause = (
                            "reasoning_exhaustion" if guard.exhaustion_recovery else "repetition"
                        )
                        usage.begin_attempt(cause=cause)
                        if image_fit is not None:
                            self._record_image_fit(
                                image_fit, wire_format="chat_completions", trigger=cause
                            )
                try:
                    result = await self._create_openai_streaming_response(
                        client, wire_request, capture_filename
                    )
                    if usage and self._recover_reasoning_limit(wire_request, result, usage):
                        continue
                    break
                except RepetitionDetected:
                    assert guard is not None
                    if guard.exhaustion_recovery or guard.generation > guard.max_replacements:
                        raise RepetitionError(
                            "repetition_exhausted", "replacement limit reached"
                        ) from None
                    guard.generation += 1
                except APIStatusError as error:
                    if (
                        guard
                        and guard.last_rejected_id
                        and (error.status_code == 413 or is_context_length_overflow_error(error))
                    ):
                        # No image refit or reactive compaction with a fresh retry budget.
                        self._close_failed_attempt(error)
                        self._notify_stream_listeners(StreamChunk(event="rollback"))
                        raise RepetitionError(
                            "repetition_unsafe_replay", "replacement input rejected"
                        ) from None
                    raise
            model = normalized_request.auto_image_model
            limit = normalized_request.learned_image_limit
            if model is not None and limit is not None:
                self._prompt_image_limits.remember(self, model, limit)
            return result

    def _resolve_usage_attribution(
        self,
        model_name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, str | None]:
        del arguments
        return model_name, None

    def _reported_chat_cost_usd(self, usage: CompletionUsage) -> float | None:
        """Read a provider's USD cost extension when the endpoint defines one."""
        return None

    def _track_openai_response_usage(
        self,
        response: Any,
        model_name: str,
        *,
        upstream_provider: str | None = None,
        receipt: bool = False,
    ) -> None:
        if isinstance(response, BaseException):
            return
        try:
            usage = _openai_usage(response)
            if usage is None:
                return
            turn_usage = usage_from_openai_chat(
                usage,
                provider=self.provider,
                model=model_name,
                upstream_provider=upstream_provider,
                cost_usd=self._reported_chat_cost_usd(usage),
            )
            if receipt:
                choices = _openai_choices(response)
                # OpenAI's usage-only chunk is final, while compatible providers
                # may attach cumulative usage to choices before their finish reason.
                partial = not isinstance(choices, list) or any(
                    not getattr(choice, "finish_reason", None) for choice in choices
                )
                self._observe_stream_usage(turn_usage, partial=partial)
            else:
                self._finalize_turn_usage(turn_usage)
        except Exception as e:
            self.logger.warning(f"Failed to track usage: {e}")

    def _raise_openai_response_error(self, response: Any) -> None:
        from openai import AuthenticationError

        if isinstance(response, AuthenticationError):
            raise ProviderKeyError(
                "Rejected OpenAI API key",
                "The configured OpenAI API key was rejected.\n"
                "Please check that your API key is valid and not expired.",
            ) from response
        if isinstance(response, BaseException):
            self.logger.error(f"Error: {response}")

    def _append_openai_assistant_history(
        self,
        messages: list[ChatCompletionMessageParam],
        message: ChatCompletionMessage,
        model_name: str,
    ) -> list[ContentBlock]:
        normalized_role = self._normalize_role(getattr(message, "role", None))
        response_content_blocks: list[ContentBlock] = []
        if message.content:
            response_content_blocks.append(TextContent(type="text", text=message.content))

        message_dict = message.model_dump()
        message_dict = {key: value for key, value in message_dict.items() if value is not None}
        with suppress(Exception):
            cast("Any", message).role = normalized_role
        if model_name in (
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ):
            message_dict.pop("reasoning", None)
            message_dict.pop("channel", None)
        message_dict["role"] = normalized_role or message_dict.get("role", "assistant")
        messages.append(cast("ChatCompletionMessageParam", message_dict))
        return response_content_blocks

    async def _openai_stop_result(self, choice: Any, message: Any) -> _OpenAIStopResult:
        if await self._is_tool_stop_reason(choice.finish_reason) and message.tool_calls:
            return _OpenAIStopResult(
                stop_reason=LlmStopReason.TOOL_USE,
                requested_tool_calls=self._openai_requested_tool_calls(message.tool_calls),
            )
        mapped_stop_reason = OPENAI_FINISH_REASON_MAP.get(choice.finish_reason)
        if mapped_stop_reason is not None:
            self.logger.debug(f" Stopping because finish_reason is {choice.finish_reason!r}")
            return _OpenAIStopResult(stop_reason=mapped_stop_reason)
        return _OpenAIStopResult(stop_reason=LlmStopReason.END_TURN)

    @staticmethod
    def _openai_requested_tool_calls(tool_calls: Any) -> dict[str, CallToolRequest]:
        requested_tool_calls: dict[str, CallToolRequest] = {}
        for tool_call in tool_calls:
            arguments = tool_call.function.arguments
            tool_arguments = (
                {}
                if not arguments or arguments.strip() == ""
                else from_json(arguments, allow_partial=True)
            )
            requested_tool_calls[tool_call.id] = CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(
                    name=tool_call.function.name,
                    arguments=tool_arguments,
                ),
            )
        return requested_tool_calls

    @staticmethod
    def _openai_reasoning_blocks(streamed_reasoning: list[str]) -> list[ContentBlock] | None:
        if not streamed_reasoning:
            return None
        return [TextContent(type="text", text="".join(streamed_reasoning))]

    @staticmethod
    def _openai_response_channels(
        *,
        reasoning_blocks: list[ContentBlock] | None,
        choice: Any,
        stop_result: _OpenAIStopResult,
    ) -> dict[str, list[ContentBlock]] | None:
        channels: dict[str, list[ContentBlock]] = {}
        if reasoning_blocks:
            channels[REASONING] = reasoning_blocks
        if stop_result.stop_reason == LlmStopReason.SAFETY:
            channels[FAST_AGENT_SAFETY_DETAILS] = [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "provider": "openai",
                            "reason": str(getattr(choice, "finish_reason", "content_filter")),
                        }
                    ),
                )
            ]
        return channels or None

    def _fallback_to_non_streaming_on_empty_stream(self, model: str) -> bool:
        """Return whether an empty SSE stream should immediately retry non-streaming."""
        del model
        return True

    def _extra_openai_response_channels(
        self, message: ChatCompletionMessage
    ) -> dict[str, list[ContentBlock]]:
        """Optional provider-specific channels extracted from the assistant message."""
        del message
        return {}

    def _sanitize_completion_text(self, model: str, text: str) -> str:
        """Strip provider-specific token artifacts from visible assistant text."""
        del model
        return text

    def _unusable_completion_text(self, model: str, text: str) -> str | None:
        """Describe provider-specific text artifacts that are not usable assistant output."""
        return None

    async def _finalize_openai_completion(
        self,
        request: _OpenAICompletionRequest,
        completion: _OpenAICompletionResponse,
    ) -> PromptMessageExtended:
        response = completion.response
        usage_model, upstream_provider = self._resolve_usage_attribution(
            request.model_name,
            request.arguments,
        )
        self._track_openai_response_usage(
            response,
            usage_model,
            upstream_provider=upstream_provider,
        )
        self.logger.debug("OpenAI completion response:", data=response)
        self._raise_openai_response_error(response)

        choice = response.choices[0]
        message = choice.message
        stop_result = await self._openai_stop_result(choice, message)
        unusable_output = None
        if (
            stop_result.stop_reason == LlmStopReason.END_TURN
            and message.content
            and not (
                message.tool_calls or message.function_call or message.refusal or message.audio
            )
        ):
            unusable_output = self._unusable_completion_text(request.model_name, message.content)
        if unusable_output is None:
            if isinstance(message.content, str) and message.content:
                sanitized = self._sanitize_completion_text(request.model_name, message.content)
                if sanitized != message.content:
                    message = message.model_copy(update={"content": sanitized})
            response_content_blocks = self._append_openai_assistant_history(
                request.messages, message, request.model_name
            )
            self.history.set(request.messages)
        else:
            # Present an empty completion to the one-shot retry, without committing the artifact.
            response_content_blocks = []
            self._notify_stream_listeners(StreamChunk(event="rollback"))
        self._log_chat_finished(model=request.model_name)
        reasoning_blocks = self._openai_reasoning_blocks(completion.streamed_reasoning)
        channels = self._openai_response_channels(
            reasoning_blocks=reasoning_blocks,
            choice=choice,
            stop_result=stop_result,
        )
        if unusable_output is None:
            extra_channels = self._extra_openai_response_channels(message)
            if extra_channels:
                channels = {**(channels or {}), **extra_channels}
        result = PromptMessageExtended(
            role="assistant",
            content=response_content_blocks,
            tool_calls=stop_result.requested_tool_calls,
            channels=channels,
            stop_reason=stop_result.stop_reason,
        )

        usage = _openai_usage(response)
        details = usage.completion_tokens_details if usage is not None else None
        diag_reasoning_tokens = details.reasoning_tokens if details is not None else None
        if diag_reasoning_tokens is None and usage is not None and usage.model_extra:
            raw_reasoning_tokens = usage.model_extra.get("reasoning_tokens")
            if isinstance(raw_reasoning_tokens, int) and not isinstance(raw_reasoning_tokens, bool):
                diag_reasoning_tokens = raw_reasoning_tokens
        attach_empty_completion_diagnostics(
            result,
            EmptyCompletionDiagnostics(
                finish_reason=choice.finish_reason,
                completion_tokens=usage.completion_tokens if usage is not None else None,
                reasoning_tokens=diag_reasoning_tokens,
                reasoning_chars=sum(len(part) for part in completion.streamed_reasoning),
                streamed=completion.streamed,
                unusable_output=unusable_output,
            ),
        )
        return result

    async def _openai_completion(
        self,
        message: list[ChatCompletionMessageParam] | None,
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> PromptMessageExtended:
        """
        Process a query using an LLM and available tools.
        The default implementation uses OpenAI's ChatCompletion as the LLM.
        Override this method to use a different LLM.
        """
        response = await self._openai_completion_once(message, request_params, tools)
        if not is_empty_completion(response):
            return response

        # As for OpenAI Responses: an end_turn with nothing in it (often a stream cut
        # off mid-reasoning) would end the agent loop, so ask once more.
        model_name = self._openai_completion_model_name(request_params)
        usage = self.usage_accumulator.current_request()
        if usage and usage.guard:
            if usage.guard.empty_retry_used:
                return build_stream_failure_response(
                    self.provider,
                    EmptyCompletionError((empty_completion_diagnostics(response),)),
                    model_name,
                )
            usage.guard.empty_retry_used = True
        self._record_retried_completion(Prompt.assistant("", stop_reason=LlmStopReason.END_TURN))
        diagnostics = empty_completion_diagnostics(response)
        self.logger.warning(
            "Chat completion returned unusable assistant output; retrying once"
            if diagnostics.unusable_output
            else "OpenAI completion returned no assistant content or tool calls; retrying once",
            data={"model": model_name, "empty_completion": asdict(diagnostics)},
        )
        retry = await self._openai_completion_once(message, request_params, tools)
        if is_empty_completion(retry):
            attempts = (diagnostics, empty_completion_diagnostics(retry))
            error = EmptyCompletionError(attempts)
            self.logger.error(
                str(error),
                data={
                    "model": model_name,
                    "empty_completion_attempts": [asdict(a) for a in attempts],
                },
            )
            retry = build_stream_failure_response(self.provider, error, model_name)
        append_retry_channel(retry, [self._empty_completion_retry(diagnostics)])
        return retry

    def _should_probe_runtime_context_window(self) -> bool:
        if getattr(self, "_runtime_context_window_probed", False):
            return False
        if self._explicit_context_window is not None:
            return False
        overlay = self._resolved_model_spec.overlay
        if overlay is not None and overlay.manifest.metadata.context_window is not None:
            return False
        if self.provider == Provider.GENERIC:
            return bool(self._base_url())
        if self.provider == Provider.OPENAI:
            return not self._is_official_openai_endpoint() and bool(
                self._effective_openai_base_url()
            )
        return False

    async def _ensure_runtime_context_window(self, model_name: str) -> None:
        if not self._should_probe_runtime_context_window():
            self._runtime_context_window_probed = True
            return
        base_url = self._effective_openai_base_url()
        if not base_url:
            self._runtime_context_window_probed = True
            return
        try:
            api_key = self._api_key()
        except Exception:
            api_key = None
        runtime_window = await discover_runtime_context_window(
            base_url=base_url,
            wire_model_name=model_name,
            api_key=api_key,
            default_headers=self._default_headers(),
            cache=self._runtime_probe_cache,
        )
        if has_definitive_runtime_context_window(
            base_url, model_name, cache=self._runtime_probe_cache
        ):
            self._runtime_context_window_probed = True
        if runtime_window is None:
            return
        db_context_window = self._get_model_context_window(model_name)
        effective_window = (
            min(db_context_window, runtime_window)
            if db_context_window is not None
            else runtime_window
        )
        self._context_window_override = effective_window
        self._usage_accumulator.set_context_window_size(effective_window)

    def _effective_context_window(self) -> int | None:
        if self._context_window_override is not None:
            return self._context_window_override
        if self._usage_accumulator and self._usage_accumulator.context_window_size is not None:
            return self._usage_accumulator.context_window_size
        info = self.model_info
        return info.context_window if info is not None else None

    async def _openai_completion_once(
        self,
        message: list[ChatCompletionMessageParam] | None,
        request_params: RequestParams | None,
        tools: list[Tool] | None,
    ) -> PromptMessageExtended:
        """One request, built fresh: finalizing appends the reply to its messages."""
        from openai import APIError

        await self._ensure_runtime_context_window(
            self._openai_completion_model_name(request_params)
        )
        request = self._openai_completion_request(message, request_params, tools)
        try:
            completion = await self._run_openai_completion_request(request)
        except asyncio.CancelledError as e:
            usage = self.usage_accumulator.current_request()
            if usage and usage.guard and usage.guard.last_rejected_id and not usage.response_id:
                # Cleanup cancellation is not a new assistant response to commit.
                raise
            reason = str(e) if e.args else "cancelled"
            self.logger.info(f"OpenAI completion cancelled: {reason}")
            return Prompt.assistant(
                TextContent(type="text", text=""),
                stop_reason=LlmStopReason.CANCELLED,
            )
        except APIError as error:
            if not (self._classify_provider_tls_errors and is_tls_verification_error(error)):
                self.logger.error("APIError during OpenAI completion", exc_info=error)
            raise
        return await self._finalize_openai_completion(request, completion)

    def _handle_retry_failure(self, error: Exception) -> PromptMessageExtended | None:
        """Persist exhausted provider failures without hiding programming/config errors."""
        from openai import APIError

        if isinstance(error, (APIError, TimeoutError, EmptyStreamError, ProviderTLSError)):
            model_name = self.default_request_params.model or DEFAULT_OPENAI_MODEL
            return build_stream_failure_response(self.provider, error, model_name)
        return None

    async def _is_tool_stop_reason(self, finish_reason: str) -> bool:
        return True

    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list["PromptMessageExtended"],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        """
        Provider-specific prompt application.
        Templates are handled by the agent; messages already include them.
        """
        from openai.types.chat import ChatCompletionUserMessageParam

        # Determine effective params
        req_params = self.get_request_params(request_params)

        last_message = multipart_messages[-1]

        # If the last message is from the assistant, no inference required
        if last_message.role == "assistant":
            return last_message

        # Convert the supplied history/messages directly
        converted_messages: list[ChatCompletionMessageParam] = self._convert_to_provider_format(
            multipart_messages
        )
        if not converted_messages:
            converted_messages = [ChatCompletionUserMessageParam(role="user", content="")]

        return await self._openai_completion(converted_messages, req_params, tools)

    def _prepare_api_request(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionToolParam] | None,
        request_params: RequestParams,
    ) -> dict[str, Any]:
        # Create base arguments dictionary

        base_args: dict[str, Any] = {
            "model": request_params.model
            or self.default_request_params.model
            or DEFAULT_OPENAI_MODEL,
            "messages": messages,
            "tools": tools,
            "stream": True,  # Enable basic streaming
            "stream_options": {"include_usage": True},  # Required for usage data in streaming
        }

        clamped_max_tokens = (
            clamp_outbound_max_tokens(
                request_params.max_tokens,
                context_window=self._effective_context_window(),
                messages=messages,
                tools=tools,
            )
            if request_params.max_tokens is not None
            else None
        )

        if self._reasoning:
            effort = self._resolve_reasoning_effort()
            if clamped_max_tokens is not None:
                base_args["max_completion_tokens"] = clamped_max_tokens
            if effort:
                base_args["reasoning_effort"] = effort
        else:
            if clamped_max_tokens is not None:
                base_args["max_tokens"] = clamped_max_tokens
            if tools:
                base_args["parallel_tool_calls"] = request_params.parallel_tool_calls

        arguments: dict[str, str] = self.prepare_provider_arguments(
            base_args, request_params, self.OPENAI_EXCLUDE_FIELDS.union(self.BASE_EXCLUDE_FIELDS)
        )
        if request_params.sampling_tool_choice is not None and tools:
            arguments["tool_choice"] = request_params.sampling_tool_choice
        profile = self.provider_profile
        if profile is not None and profile.extra_body_sampling_keys:
            move_sampling_fields_to_extra_body(arguments, profile.extra_body_sampling_keys)
        if self._reasoning_field is not None:
            self._apply_configured_reasoning_field(arguments)
        else:
            self._apply_custom_endpoint_reasoning(arguments)
        return arguments

    def _apply_custom_endpoint_reasoning(self, arguments: dict[str, Any]) -> None:
        model = arguments.get("model")
        if not isinstance(model, str):
            return
        profile = self._custom_endpoint_route_profile(model)
        if profile is None or profile.reasoning is None:
            return
        profile.reasoning.apply(
            arguments,
            setting=self.reasoning_effort,
            spec=self.reasoning_effort_spec,
        )

    def _apply_configured_reasoning_field(self, arguments: dict[str, Any]) -> None:
        reasoning_field = self._reasoning_field
        setting = self.reasoning_effort
        if reasoning_field is None or setting is None:
            return

        reasoning_fields = {"reasoning_effort", reasoning_field}
        extra_body_raw = arguments.get("extra_body")
        extra_body = dict(extra_body_raw) if isinstance(extra_body_raw, dict) else {}
        conflicts = sorted(
            request_field
            for request_field in reasoning_fields
            if request_field in arguments or request_field in extra_body
        )
        if conflicts:
            self.logger.warning(
                "Configured reasoning field overrides existing request fields",
                reasoning_field=reasoning_field,
                conflicting_fields=conflicts,
            )

        for request_field in reasoning_fields:
            arguments.pop(request_field, None)
            extra_body.pop(request_field, None)
        extra_body[reasoning_field] = setting.value
        arguments["extra_body"] = extra_body

    @staticmethod
    def _prepare_non_streaming_request(arguments: dict[str, Any]) -> dict[str, Any]:
        non_stream_args = dict(arguments)
        non_stream_args["stream"] = False
        non_stream_args.pop("stream_options", None)
        return non_stream_args

    @staticmethod
    def _extract_reasoning_text(
        reasoning: Any = None,
        reasoning_content: Any | None = None,
        reasoning_text: Any | None = None,
    ) -> str:
        """Extract text from provider-specific reasoning payloads.

        Priority: explicit `reasoning` field > `reasoning_content` > `reasoning_text`.
        """
        combined = _combine_reasoning_text(reasoning)
        if combined.strip():
            return combined
        if reasoning_content:
            reasoning_content_text = "".join(
                text
                for text in (_coerce_reasoning_text(item) for item in reasoning_content)
                if text
            )
            if reasoning_content_text:
                return reasoning_content_text
        if reasoning_text is not None:
            coerced = _combine_reasoning_text(reasoning_text)
            if coerced:
                return coerced

        return combined

    def _reasoning_channel_text(self, msg: PromptMessageExtended) -> str:
        if not msg.channels:
            return ""

        reasoning_blocks = msg.channels.get(REASONING)
        if not reasoning_blocks:
            return ""

        reasoning_texts = [text for block in reasoning_blocks if (text := get_text(block))]
        separator = "" if self._preserves_raw_reasoning_history(self._model_name or "") else "\n\n"
        return separator.join(reasoning_texts)

    def _default_unknown_model_reasoning_mode(self) -> str | None:
        """Fallback reasoning replay mode when a model has no ModelDatabase/overlay entry.

        OpenAI-compatible endpoints (Generic, OpenRouter, TensorZero, custom base_url
        OpenAILLM, etc.) default to ``"reasoning_content"`` so multi-turn thinking
        models preserve their reasoning history without requiring a ModelDatabase entry.
        Official ``api.openai.com`` Chat Completions enforces a strict message schema
        that rejects unknown ``assistant.reasoning_content`` fields, so it returns
        ``None`` here (and ``AzureOpenAILLM`` overrides this to ``None`` as well).
        """
        if self._is_official_openai_endpoint():
            return None
        return "reasoning_content"

    def _effective_reasoning_mode(self, model_name: str | None) -> str | None:
        params = self._get_model_params(model_name)
        if params is not None:
            return params.reasoning
        overlay = (
            self._resolved_model_spec.overlay
            if self._resolved_model_spec is not None and self._resolved_model_matches(model_name)
            else None
        )
        if overlay is not None and "reasoning" in overlay.manifest.metadata.model_fields_set:
            reasoning = overlay.manifest.metadata.reasoning
            return None if reasoning == "off" else reasoning
        return self._default_unknown_model_reasoning_mode()

    def _apply_reasoning_replay(
        self,
        openai_msgs: list[ChatCompletionMessageParam],
        msg: PromptMessageExtended,
        reasoning_mode: str | None,
    ) -> None:
        if msg.role != "assistant":
            return

        if self._replay_reasoning is False:
            return

        reasoning_text = self._reasoning_channel_text(msg)
        if not reasoning_text:
            return

        if reasoning_mode == "reasoning_content" or (
            self._replay_reasoning is True and reasoning_mode is None
        ):
            for oai_msg in openai_msgs:
                # reasoning_content is an OpenAI extension not in the TypedDict
                cast("dict[str, Any]", oai_msg)["reasoning_content"] = reasoning_text
            return

        # gpt-oss: per docs, reasoning should be dropped on subsequent sampling
        # UNLESS tool calling is involved. For tool calls, prefix the assistant
        # message content with the reasoning text.
        if reasoning_mode != "gpt_oss" or not msg.tool_calls:
            return

        for oai_msg in openai_msgs:
            oai_dict = cast("dict[str, Any]", oai_msg)
            existing_content = oai_dict.get("content", "") or ""
            if isinstance(existing_content, str):
                oai_dict["content"] = reasoning_text + existing_content

    def _convert_extended_messages_to_provider(
        self, messages: list[PromptMessageExtended]
    ) -> list[ChatCompletionMessageParam]:
        """
        Convert PromptMessageExtended list to OpenAI ChatCompletionMessageParam format.
        This is called fresh on every API call from _convert_to_provider_format().

        Args:
            messages: List of PromptMessageExtended objects

        Returns:
            List of OpenAI ChatCompletionMessageParam objects
        """
        from fast_agent.llm.provider.openai.multipart_converter_openai import OpenAIConverter

        converted: list[ChatCompletionMessageParam] = []
        model = self.default_request_params.model
        reasoning_mode = self._effective_reasoning_mode(model)

        for msg in messages:
            # convert_to_openai returns a list of messages
            openai_msgs = OpenAIConverter.convert_to_openai(msg)
            self._apply_reasoning_replay(openai_msgs, msg, reasoning_mode)
            converted.extend(openai_msgs)

        return converted

    def adjust_schema(self, input_schema: dict, model_name: str | None = None) -> dict:
        effective_model = model_name or self.default_request_params.model
        result = (
            sanitize_tool_input_schema(input_schema)
            if should_strip_tool_schema_defaults(effective_model)
            else input_schema
        )

        if self.provider not in [Provider.OPENAI, Provider.AZURE]:
            return result

        if "properties" in result:
            return result

        result = result.copy()
        result["properties"] = {}
        return result
