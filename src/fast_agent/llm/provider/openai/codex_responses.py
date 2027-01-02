from __future__ import annotations

import base64
import io
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Final, Literal

from openai import AsyncOpenAI, AuthenticationError
from PIL import Image, UnidentifiedImageError

from fast_agent.core.exceptions import (
    ModelConfigError,
    ProviderCredentialRejectedError,
    ProviderKeyError,
)
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.queued_input import active_steering
from fast_agent.history.turns import is_request_continuation
from fast_agent.llm.provider.openai.codex_oauth import parse_chatgpt_account_id
from fast_agent.llm.provider.openai.codex_persistent import wire_effort
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.openai.responses_content import developer_message_item
from fast_agent.llm.provider.openai.responses_files import read_local_response_image
from fast_agent.llm.provider.openai.responses_websocket import (
    ManagedWebSocketConnection,
    ResponsesWebSocketError,
    ResponsesWsRequestPlanner,
    StatefulContinuationResponsesWsPlanner,
    header_value,
    merge_headers_case_insensitive,
)
from fast_agent.llm.provider.request_images import ImageBudget
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.repetition import prevent_repetition_replay
from fast_agent.mcp.mime_utils import guess_mime_type

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    import httpx2
    from mcp import Tool

    from fast_agent.llm.request_params import RequestParams
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.tools.web_search import SearchResponse

CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
CODEX_RESPONSES_LITE_HEADER = "x-openai-internal-codex-responses-lite"
CODEX_RESPONSES_LITE_WS_METADATA_KEY = "ws_request_header_x_openai_internal_codex_responses_lite"
CODEX_ROUTING_HINT_HEADER = "x-codex-routing-hint"
# ChatGPT derives cache affinity from the session-id header, not prompt_cache_key; the
# Codex CLI sends its cache key there, with thread-id and x-client-request-id alongside.
CODEX_SESSION_HEADERS = ("session-id", "thread-id", "x-client-request-id")
# Sticky-routing token from the first response of a turn, replayed for the rest of that
# turn (tool continuations and retries) and never into the next turn.
CODEX_TURN_STATE_HEADER = "x-codex-turn-state"
# The live ChatGPT backend rejects 6.3 Astra with the bundled catalog minimum (0.177.0).
CODEX_PROTOCOL_VERSION = "0.180.0"
_CODEX_IMAGE_MAX_DIMENSION: Final = 2048
_CODEX_IMAGE_REENCODE_MIN_BYTES: Final = 200_000
_CODEX_MAX_IMAGE_BYTES: Final = 20 * 1024 * 1024
_CODEX_MAX_REQUEST_BYTES: Final = 56 * 1024 * 1024
_CODEX_LOW_WATER_REQUEST_BYTES: Final = 32 * 1024 * 1024


class CodexResponsesLLM(ResponsesLLM):
    """LLM implementation for Codex responses via ChatGPT OAuth tokens."""

    config_section: str | None = "codexresponses"

    def _replays_native_compaction(self) -> bool:
        return True

    def _apply_response_reasoning(self, base_args: dict[str, Any]) -> None:
        super()._apply_response_reasoning(base_args)
        if reasoning := base_args.get("reasoning"):
            reasoning["effort"] = wire_effort(reasoning["effort"])

    def __init__(self, provider: Provider = Provider.CODEX_RESPONSES, **kwargs: Any) -> None:
        kwargs.pop("provider", None)
        # Responses Lite is opt-in (`?lite=on`); the standard contract keeps hosted
        # tools and parallel tool calls.
        self._responses_lite: bool = kwargs.pop("lite", False)
        self._turn_state: str | None = None
        super().__init__(provider=provider, **kwargs)
        self.logger = get_logger(f"{__name__}.{self.name}" if self.name else __name__)
        self._validate_codex_max_tokens(self.default_request_params)

    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        steering = active_steering(self)
        if not (steering and steering.messages) and not is_request_continuation(multipart_messages):
            self._turn_state = None
        return await super()._apply_prompt_provider_specific(
            multipart_messages, request_params, tools, is_template
        )

    async def _guarded_responses(
        self,
        send: Callable[[], Awaitable[tuple[Any, list[str]]]],
        params: RequestParams,
        model: str,
    ) -> tuple[Any, list[str]]:
        if self._turn_state is not None:
            # A tool continuation already pinned to a server turn is not stateless.
            with prevent_repetition_replay():
                return await super()._guarded_responses(send, params, model)

        async def fresh_attempt() -> tuple[Any, list[str]]:
            # Both HTTP headers and WS metadata can establish routing state.
            # A rejected response must not establish it for a replacement.
            self._turn_state = None
            return await send()

        return await super()._guarded_responses(fresh_attempt, params, model)

    def _observe_response_headers(self, headers: Mapping[str, str]) -> None:
        if self._turn_state is None:
            self._turn_state = header_value(headers, CODEX_TURN_STATE_HEADER)

    async def _observe_http_response(self, response: httpx2.Response) -> None:
        self._observe_response_headers(response.headers)

    def _response_sse_stream(
        self,
        *,
        client: AsyncOpenAI,
        arguments: dict[str, Any],
        timeout_seconds: float | None = None,
    ):
        if self._turn_state is not None:
            arguments = {
                **arguments,
                "extra_headers": merge_headers_case_insensitive(
                    arguments.get("extra_headers"),
                    {CODEX_TURN_STATE_HEADER: self._turn_state},
                ),
            }
        return super()._response_sse_stream(
            client=client, arguments=arguments, timeout_seconds=timeout_seconds
        )

    def _initialize_default_params(self, kwargs: dict[str, Any]) -> RequestParams:
        params = super()._initialize_default_params(kwargs)
        params.max_tokens = None
        return params

    @staticmethod
    def _validate_codex_max_tokens(request_params: RequestParams) -> None:
        if request_params.max_tokens is not None:
            raise ModelConfigError(
                "Provider 'codexresponses' does not support max_tokens: "
                "the Codex Responses endpoint does not accept max_output_tokens."
            )
        metadata = request_params.metadata or {}
        unsupported_metadata = (
            "max_tokens",
            "maxTokens",
            "max_output_tokens",
            "maxOutputTokens",
        )
        if any(metadata.get(key) is not None for key in unsupported_metadata):
            raise ModelConfigError(
                "Provider 'codexresponses' does not support max token limits in request metadata."
            )

    def _uses_codex_responses_lite(self, model_name: str | None) -> bool:
        return self._responses_lite and self._supports_codex_responses_lite(model_name)

    def standalone_web_search_enabled(self, model: str | None = None) -> bool:
        return self.web_search_enabled and self._uses_codex_responses_lite(
            model or self.default_request_params.model
        )

    def _append_web_search_tool(self, base_args: dict[str, Any]) -> None:
        if not self._uses_codex_responses_lite(base_args["model"]):
            super()._append_web_search_tool(base_args)

    async def run_standalone_web_search(
        self, session_id: str, arguments: dict[str, Any], *, model: str | None = None
    ) -> "SearchResponse":
        from fast_agent.llm.provider.openai.codex_oauth import get_codex_access_token
        from fast_agent.llm.provider.openai.web_tools import resolve_web_search
        from fast_agent.tools.web_search import (
            SearchCommands,
            SearchRequest,
            SearchSettings,
            WebSearchClient,
            WebSearchError,
        )

        model = model or self.default_request_params.model
        if not self.standalone_web_search_enabled(model):
            raise ValueError("Standalone web search is not enabled for this model")
        commands = SearchCommands.model_validate(arguments)
        resolved = resolve_web_search(
            self._openai_settings(), web_search_override=self._web_search_override
        )
        settings = resolved.settings
        settings_payload = {
            "search_context_size": settings.search_context_size,
            "external_web_access": settings.external_web_access,
            "filters": {"allowed_domains": settings.allowed_domains}
            if settings.allowed_domains is not None
            else None,
            "user_location": settings.user_location.model_dump(exclude_none=True)
            if settings.user_location is not None
            else None,
        }
        request = SearchRequest(
            id=session_id,
            model=model or "",
            commands=commands,
            settings=SearchSettings.model_validate(settings_payload),
        )
        headers = self._build_websocket_headers()
        for attempt in range(2):
            try:
                async with WebSearchClient(
                    base_url=self._base_url() or CODEX_BASE_URL,
                    headers=headers,
                ) as client:
                    return await client.search(request)
            except WebSearchError as exc:
                if exc.status_code != 401 or attempt:
                    raise
                token = get_codex_access_token(force_refresh=True)
                account_id = parse_chatgpt_account_id(token) if token else None
                if not token or not account_id:
                    raise ProviderKeyError(
                        "Codex web search authentication failed",
                        "Run `fast-agent auth provider login codex` to reauthenticate.",
                    ) from None
                headers = merge_headers_case_insensitive(
                    headers,
                    {"Authorization": f"Bearer {token}", "chatgpt-account-id": account_id},
                )
        raise RuntimeError("Unreachable search retry state")

    def _display_model(self, model: str | None) -> str | None:
        if not model:
            return model
        return f"∞{model}"

    def _log_chat_progress(self, chat_turn: int | None = None, model: str | None = None) -> None:
        super()._log_chat_progress(chat_turn=chat_turn, model=self._display_model(model))

    def _log_chat_finished(self, model: str | None = None) -> None:
        super()._log_chat_finished(model=self._display_model(model))

    def _update_streaming_progress(self, content: str, model: str, estimated_tokens: int) -> int:
        display_model = self._display_model(model) or model
        return super()._update_streaming_progress(content, display_model, estimated_tokens)

    def _provider_base_url(self) -> str | None:
        settings = self._get_provider_config()
        if settings and getattr(settings, "base_url", None):
            return settings.base_url
        return CODEX_BASE_URL

    def _configured_codex_key(self) -> str | None:
        from fast_agent.llm.provider_key_manager import ProviderKeyManager

        if self._init_api_key is not None:
            return self._init_api_key
        name = self.provider.config_name
        return ProviderKeyManager.get_config_file_key(
            name, self.context.config
        ) or ProviderKeyManager.get_env_var(name)

    def uses_stored_oauth(self) -> bool:
        """Whether a stored OAuth login can affect the route's effective credential."""
        return self._configured_codex_key() is None

    def local_auth_state(self) -> Literal["authenticated", "unauthenticated", "unknown"]:
        """Check configured or stored Codex credentials without refreshing anything."""
        from fast_agent.llm.provider.openai.codex_oauth import load_codex_tokens

        key = self._configured_codex_key()
        if key is None:
            tokens = load_codex_tokens()
            if not tokens:
                return "unauthenticated"
            if tokens.is_expired():
                return "unknown" if tokens.refresh_token else "unauthenticated"
            key = tokens.access_token
        return "authenticated" if parse_chatgpt_account_id(key) else "unauthenticated"

    def _codex_credentials_and_headers(self) -> tuple[str, dict[str, str]]:
        token = self._api_key()
        account_id = parse_chatgpt_account_id(token)
        if not account_id:
            raise ProviderKeyError(
                "Codex OAuth token invalid",
                "The Codex access token did not contain a chatgpt_account_id. "
                "Run `fast-agent auth provider login codex` to refresh your token.",
            )
        try:
            app_version = version("fast-agent-mcp")
        except Exception:
            app_version = "unknown"
        default_headers = merge_headers_case_insensitive(
            {
                "version": CODEX_PROTOCOL_VERSION,
                "User-Agent": f"codex_cli_rs/{CODEX_PROTOCOL_VERSION} fast-agent/{app_version}",
                "originator": "codex_cli_rs",
            },
            self._default_headers(),
            {"chatgpt-account-id": account_id},
        )
        return token, default_headers

    def _responses_client(self) -> AsyncOpenAI:
        try:
            token, default_headers = self._codex_credentials_and_headers()
            return AsyncOpenAI(
                api_key=token,
                base_url=self._base_url(),
                max_retries=0,
                http_client=self._responses_http_client(
                    event_hooks={"response": [self._observe_http_response]}
                ),
                default_headers=default_headers,
            )
        except AuthenticationError as e:
            raise ProviderKeyError(
                "Invalid Codex OAuth token",
                "The configured Codex OAuth token was rejected. "
                "Run `fast-agent auth provider login codex` to reauthenticate.",
            ) from e

    def _supports_websocket_transport(self) -> bool:
        return True

    def _new_ws_request_planner(self) -> ResponsesWsRequestPlanner:
        """Use response-id continuation on websocket turns."""
        return StatefulContinuationResponsesWsPlanner()

    def _prepare_websocket_arguments(self, arguments: dict[str, Any]) -> None:
        # WebSockets carry per-request headers as client metadata; connection headers
        # stay stable so the socket is reused across turns.
        metadata: dict[str, str] = {}
        model = arguments.get("model")
        if isinstance(model, str) and self._uses_codex_responses_lite(model):
            metadata[CODEX_RESPONSES_LITE_WS_METADATA_KEY] = "true"
        if self._turn_state is not None:
            metadata[CODEX_TURN_STATE_HEADER] = self._turn_state
        if metadata:
            client_metadata = arguments.setdefault("client_metadata", {})
            if isinstance(client_metadata, dict):
                client_metadata.update(metadata)

    def _responses_image_budget(self, *, overhead_bytes: int = 0) -> ImageBudget:
        # Codex accepts ~65 MiB WebSocket frames before server keepalive timeouts
        # and ~95 MiB SSE bodies; batch-rotate inline images safely below both.
        return ImageBudget(
            max_dimension=_CODEX_IMAGE_MAX_DIMENSION,
            reencode_min_bytes=_CODEX_IMAGE_REENCODE_MIN_BYTES,
            max_request_bytes=max(0, _CODEX_MAX_REQUEST_BYTES - overhead_bytes),
            low_water_request_bytes=max(0, _CODEX_LOW_WATER_REQUEST_BYTES - overhead_bytes),
            max_image_bytes=_CODEX_MAX_IMAGE_BYTES,
        )

    async def _normalize_input_image_part(
        self,
        client: AsyncOpenAI,
        part: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        del client
        local_image = read_local_response_image(part.get("image_url"))
        if local_image is None:
            return part, False
        raw_bytes, _, mime_type = local_image
        if not mime_type.startswith("image/"):
            try:
                with Image.open(io.BytesIO(raw_bytes)) as opened:
                    fmt = (opened.format or "").upper()
            except (UnidentifiedImageError, OSError):
                fmt = ""
            mime_type = Image.MIME.get(fmt) or (f"image/{fmt.lower()}" if fmt else "image/png")
        encoded_data = base64.b64encode(raw_bytes).decode("ascii")
        return {
            **part,
            "type": "input_image",
            "image_url": f"data:{mime_type};base64,{encoded_data}",
        }, True

    async def _normalize_input_file_part(
        self,
        client: AsyncOpenAI,
        part: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        del client
        if part.get("file_id"):
            return part, False

        filename = part.get("filename")
        file_data = part.get("file_data")
        if isinstance(file_data, str):
            if file_data.startswith("data:"):
                return part, False
            mime_type = guess_mime_type(filename) if isinstance(filename, str) else None
            inline_part = dict(part)
            inline_part["file_data"] = (
                f"data:{mime_type or 'application/octet-stream'};base64,{file_data}"
            )
            return inline_part, True

        file_url = part.get("file_url")
        if not isinstance(file_url, str):
            return part, False

        data_bytes, resolved_filename, mime_type = self._file_bytes_from_url(file_url, filename)
        if data_bytes is None:
            return part, False

        encoded_data = base64.b64encode(data_bytes).decode("ascii")
        inline_part: dict[str, Any] = {
            "type": "input_file",
            "file_data": f"data:{mime_type or 'application/octet-stream'};base64,{encoded_data}",
        }
        if resolved_filename:
            inline_part["filename"] = resolved_filename
        return inline_part, True

    def _build_websocket_headers(self) -> dict[str, str]:
        _, default_headers = self._codex_credentials_and_headers()
        return merge_headers_case_insensitive(
            default_headers,
            super()._build_websocket_headers(),
        )

    async def _create_websocket_connection(
        self,
        url: str,
        headers: dict[str, str],
        timeout_seconds: float | None,
    ) -> ManagedWebSocketConnection:
        try:
            return await super()._create_websocket_connection(url, headers, timeout_seconds)
        except ResponsesWebSocketError as exc:
            if exc.status != 401:
                raise
        # 401: attempt silent token refresh then retry once.
        self.logger.warning(
            "Codex WebSocket rejected with 401; attempting token refresh",
            data={"url": url},
        )
        from fast_agent.llm.provider.openai.codex_oauth import get_codex_access_token

        # Let refresh errors retain their own meaning (e.g. rate limits aren't login failures).
        token = get_codex_access_token(force_refresh=True)
        if token is None:
            raise ProviderCredentialRejectedError(
                "Codex OAuth token rejected (401)",
                "Run `fast-agent auth provider login codex` to reauthenticate.",
                status_code=401,
            )
        fresh_base_headers = self._build_websocket_headers()
        fresh_auth_headers = {
            name: value
            for name in ("Authorization", "chatgpt-account-id")
            if (value := header_value(fresh_base_headers, name)) is not None
        }
        fresh_headers = merge_headers_case_insensitive(headers, fresh_auth_headers)
        return await super()._create_websocket_connection(url, fresh_headers, timeout_seconds)

    def _build_response_args(
        self,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list[Tool] | None,
    ) -> dict[str, Any]:
        if (
            request_params.sampling_tool_choice is not None
            and request_params.max_tokens is not None
        ):
            # MCP sampling/createMessage requires maxTokens on the wire; Codex ignores it.
            request_params = request_params.model_copy(update={"max_tokens": None})
        self._validate_codex_max_tokens(request_params)
        args = super()._build_response_args(input_items, request_params, tools)
        model = args["model"]
        routing_hint = f"model={model}"
        if isinstance(service_tier := args.get("service_tier"), str) and service_tier:
            routing_hint = f"{routing_hint};tier={service_tier}"
        generated_headers = {CODEX_ROUTING_HINT_HEADER: routing_hint}
        if isinstance(cache_key := args.get("prompt_cache_key"), str):
            generated_headers.update(dict.fromkeys(CODEX_SESSION_HEADERS, cache_key))
        if self._uses_codex_responses_lite(model):
            generated_headers[CODEX_RESPONSES_LITE_HEADER] = "true"
            lite_input: list[dict[str, Any]] = [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": args.pop("tools", []),
                }
            ]
            if instructions := args.pop("instructions", None):
                lite_input.append(developer_message_item(instructions))
            lite_input.extend(args["input"])
            args["input"] = lite_input
            args["parallel_tool_calls"] = False
            reasoning = args.get("reasoning")
            if isinstance(reasoning, dict):
                reasoning["context"] = "all_turns"
        existing_headers = args.get("extra_headers")
        args["extra_headers"] = merge_headers_case_insensitive(
            existing_headers if isinstance(existing_headers, dict) else None,
            generated_headers,
        )
        args["tool_choice"] = request_params.sampling_tool_choice or "auto"
        return args
