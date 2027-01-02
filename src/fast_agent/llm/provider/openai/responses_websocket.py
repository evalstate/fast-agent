from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, cast
from urllib.parse import urlparse, urlunparse

from aiohttp import WSMsgType
from openai import AsyncOpenAI
from websockets.exceptions import ConnectionClosed, InvalidStatus

from fast_agent.core.exit_status import block_fast_exit
from fast_agent.core.shutdown import suppress_shutdown_error, write_shutdown_trace
from fast_agent.llm.provider.openai.responses_events import (
    is_responses_failure_event,
    is_responses_terminal_event,
)
from fast_agent.llm.provider.openai.responses_persistent import is_hosted_request
from fast_agent.llm.provider.openai.tool_event_helpers import (
    item_type_is_responses_function_tool_call,
)
from fast_agent.utils.numeric import int_or_none
from fast_agent.utils.text import collapse_whitespace, strip_str_to_none

if TYPE_CHECKING:
    from ssl import SSLContext
    from types import TracebackType

    from openai.types.websocket_connection_options import WebSocketConnectionOptions

RESPONSES_WEBSOCKET_BETA_HEADER = "responses_websockets=2026-02-06"
RESPONSES_WEBSOCKET_BETA_HEADER_NAME = "OpenAI-Beta"
RESPONSES_CREATE_EVENT_TYPE = "response.create"
RESPONSES_WEBSOCKET_MAX_MESSAGE_BYTES = 4 * 1024 * 1024
RESPONSES_WEBSOCKET_CLOSE_TIMEOUT_SECONDS = 0.25
RESPONSES_WEBSOCKET_ERROR_DETAIL_LENGTH = 1000
_STREAM_START_EVENT_TYPES = {
    "response.output_item.added",
    "response.function_call_arguments.delta",
    "response.reasoning_summary_text.delta",
    "response.reasoning_summary.delta",
    "response.reasoning.delta",
    "response.reasoning_text.delta",
    "response.output_text.delta",
    "response.text.delta",
}


class ResponsesWebSocketKeepaliveOptions(TypedDict, total=False):
    """Overrides for client-generated websocket Ping frames."""

    ping_interval: float | None
    ping_timeout: float | None


class _SdkWebSocketConnectionOptions(ResponsesWebSocketKeepaliveOptions, total=False):
    close_timeout: float | None
    max_size: int | None
    open_timeout: float | None
    ssl: SSLContext


class ResponsesWebSocketError(RuntimeError):
    """Raised for WebSocket transport failures.

    Attributes:
        stream_started: Whether any meaningful streaming output/tool event was observed.
    """

    def __init__(
        self,
        message: str,
        *,
        stream_started: bool = False,
        error_code: str | None = None,
        diagnostic_error_code: str | None = None,
        response_failed: bool = False,
        status: int | None = None,
        error_param: str | None = None,
        headers: dict[str, str] | None = None,
        stream_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.stream_started = stream_started
        self.error_code = error_code
        self._diagnostic_error_code = diagnostic_error_code
        # A terminal response failure is not a transport reconnect hint.
        self.response_failed = response_failed
        self.status = status
        self.error_param = error_param
        self.headers = headers
        self.stream_id = stream_id
        # Set for streams that end without a completion event. ``last_frame`` is raw
        # provider data (bounded); it is for programmatic inspection and is never logged.
        self.close_snapshot: dict[str, Any] | None = None
        self.last_frame: str | None = None

    @property
    def status_code(self) -> int | None:
        """Expose the provider status like HTTP SDK errors for retry and trace classification."""
        return self.status

    @property
    def diagnostic_error_code(self) -> str | None:
        """Failure code for telemetry only; never used to decide retries."""
        return self._diagnostic_error_code or self.error_code


class _AttrObjectView:
    """Tiny adapter that exposes dictionary keys as attributes recursively."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = {key: _to_attr_object(value) for key, value in data.items()}

    def __getattr__(self, key: str) -> Any:
        if key in self._data:
            return self._data[key]
        raise AttributeError(key)

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return _to_plain_data(self._data)

    def __repr__(self) -> str:
        return f"_AttrObjectView({self._data!r})"


def _to_plain_data(value: Any) -> Any:
    if isinstance(value, _AttrObjectView):
        return {key: _to_plain_data(item) for key, item in value._data.items()}
    if isinstance(value, Mapping):
        return {key: _to_plain_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_plain_data(item) for item in value]
    return value


def _to_attr_object(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _AttrObjectView(value)
    if isinstance(value, list):
        return [_to_attr_object(item) for item in value]
    return value


def is_responses_websocket_headers_frame(event: object) -> bool:
    """Recognize Copilot's untyped metadata without ignoring other untyped frames."""
    if not isinstance(event, _AttrObjectView) or event._data.keys() != {"headers"}:
        return False
    headers = event._data["headers"]
    return isinstance(headers, _AttrObjectView) and all(
        isinstance(value, str) for value in headers._data.values()
    )


def _stream_event_started(event_type: str | None) -> bool:
    if not event_type:
        return False
    if event_type in _STREAM_START_EVENT_TYPES:
        return True
    if event_type.startswith("response.output_text"):
        return True
    return event_type.startswith("response.text")


def _non_empty_string(value: Any) -> str | None:
    return strip_str_to_none(value)


def _websocket_handshake_error_detail(body: bytes | bytearray) -> str:
    text = body.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        payload = None

    values: list[str] = []
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, str):
            values.append(error)
        elif isinstance(error, dict):
            values.extend(
                value
                for key in ("code", "message", "detail")
                if isinstance(value := error.get(key), str)
            )
        values.extend(
            value
            for key in ("error_description", "message", "detail")
            if isinstance(value := payload.get(key), str)
        )

    normalized_values = (collapse_whitespace(value) for value in values)
    detail = ": ".join(dict.fromkeys(value for value in normalized_values if value))

    if len(detail) > RESPONSES_WEBSOCKET_ERROR_DETAIL_LENGTH:
        return f"{detail[: RESPONSES_WEBSOCKET_ERROR_DETAIL_LENGTH - 1]}…"
    return detail


def resolve_responses_ws_url(base_url: str) -> str:
    """Build a WebSocket URL matching the Responses endpoint path."""

    parsed = urlparse(base_url)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"Invalid base URL for websocket transport: '{base_url}'")

    path = (parsed.path or "").rstrip("/")
    if not path.endswith("/responses"):
        path = f"{path}/responses" if path else "/responses"

    if parsed.scheme == "https":
        scheme = "wss"
    elif parsed.scheme == "http":
        scheme = "ws"
    else:
        scheme = parsed.scheme

    return urlunparse(
        (
            scheme,
            parsed.netloc,
            path,
            "",
            parsed.query,
            parsed.fragment,
        )
    )


def build_ws_headers(
    *,
    api_key: str,
    default_headers: Mapping[str, str] | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build headers for Responses websocket requests."""

    return merge_headers_case_insensitive(
        {"Authorization": f"Bearer {api_key}"},
        default_headers,
        {
            RESPONSES_WEBSOCKET_BETA_HEADER_NAME: RESPONSES_WEBSOCKET_BETA_HEADER,
        },
        extra_headers,
    )


def merge_headers_case_insensitive(
    *header_groups: Mapping[str, str] | None,
) -> dict[str, str]:
    """Merge HTTP headers with later groups winning regardless of name casing."""

    merged: dict[str, str] = {}
    names: dict[str, str] = {}
    for headers in header_groups:
        for name, value in (headers or {}).items():
            normalized = name.casefold()
            if previous_name := names.get(normalized):
                merged.pop(previous_name)
            names[normalized] = name
            merged[name] = value
    return merged


def header_value(headers: Mapping[str, str], name: str) -> str | None:
    normalized = name.casefold()
    return next((value for key, value in headers.items() if key.casefold() == normalized), None)


def websocket_reuse_key(url: str, headers: Mapping[str, str]) -> str:
    canonical_headers = sorted((name.casefold(), value) for name, value in headers.items())
    payload = json.dumps([url, canonical_headers], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class WebSocketLike(Protocol):
    closed: bool
    close_code: int | None

    async def receive(self, timeout: float | None = None) -> Any: ...

    async def send_str(self, payload: str, compress: int | None = None) -> Any: ...

    async def close(self) -> Any: ...

    def exception(self) -> BaseException | None: ...


class ClientSessionLike(Protocol):
    closed: bool

    async def close(self) -> Any: ...


class ResponsesConnectionLike(Protocol):
    async def recv_bytes(self) -> bytes: ...

    async def send_raw(self, data: bytes | str) -> None: ...

    async def close(self, *, code: int = 1000, reason: str = "") -> None: ...


class ResponsesConnectionManagerLike(Protocol):
    async def enter(self) -> ResponsesConnectionLike: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...


@dataclass(frozen=True)
class _WebSocketMessage:
    type: WSMsgType
    data: Any
    extra: Any = None


class _SdkWebSocket:
    def __init__(self, connection: ResponsesConnectionLike) -> None:
        self._connection = connection
        self.closed = False
        self.close_code: int | None = None
        self._exception: BaseException | None = None

    async def receive(self, timeout: float | None = None) -> _WebSocketMessage:
        try:
            if timeout is None:
                data = await self._connection.recv_bytes()
            else:
                async with asyncio.timeout(timeout):
                    data = await self._connection.recv_bytes()
            return _WebSocketMessage(type=WSMsgType.BINARY, data=data)
        except ConnectionClosed as exc:
            self._record_closed(exc)
            close = exc.rcvd or exc.sent
            return _WebSocketMessage(
                type=WSMsgType.CLOSED,
                data=close.code if close else None,
                extra=close.reason if close else None,
            )
        except Exception as exc:
            self._exception = exc
            return _WebSocketMessage(type=WSMsgType.ERROR, data=None)

    async def send_str(self, payload: str, compress: int | None = None) -> None:
        del compress
        try:
            await self._connection.send_raw(payload)
        except ConnectionClosed as exc:
            self._record_closed(exc)
            raise
        except Exception as exc:
            self._exception = exc
            raise

    async def close(self) -> None:
        if self.closed:
            return
        await self._connection.close()
        self.closed = True
        self.close_code = 1000

    def exception(self) -> BaseException | None:
        return self._exception

    def _record_closed(self, exc: ConnectionClosed) -> None:
        self.closed = True
        self._exception = exc
        close = exc.rcvd or exc.sent
        self.close_code = close.code if close else None


class _SdkClientSession:
    def __init__(
        self,
        client: AsyncOpenAI,
        manager: ResponsesConnectionManagerLike,
    ) -> None:
        self._client = client
        self._manager = manager
        self.closed = False

    async def close(self) -> None:
        if self.closed:
            return
        try:
            await self._manager.__aexit__(None, None, None)
        finally:
            await self._client.close()
            self.closed = True


@dataclass(frozen=True)
class PlannedWsRequest:
    """Planner-produced request envelope for websocket Responses events."""

    event_type: str
    arguments: dict[str, Any]


class ResponsesWsRequestPlanner(Protocol):
    """Policy object for choosing websocket request type/payload."""

    def plan(
        self, full_arguments: Mapping[str, Any], *, warmup: bool = False
    ) -> PlannedWsRequest: ...

    def commit(
        self,
        full_arguments: Mapping[str, Any],
        planned: PlannedWsRequest,
        final_response: Any | None = None,
    ) -> None: ...

    def rollback(self, error: BaseException, *, stream_started: bool) -> None: ...

    def reset(self) -> None: ...


class StatelessResponsesWsPlanner:
    """Always emits ``response.create`` and does not retain state."""

    def plan(self, full_arguments: Mapping[str, Any], *, warmup: bool = False) -> PlannedWsRequest:
        arguments = _copy_arguments(full_arguments)
        if warmup:
            arguments["generate"] = False
        return PlannedWsRequest(event_type=RESPONSES_CREATE_EVENT_TYPE, arguments=arguments)

    def commit(
        self,
        full_arguments: Mapping[str, Any],
        planned: PlannedWsRequest,
        final_response: Any | None = None,
    ) -> None:
        del full_arguments, planned, final_response

    def rollback(self, error: BaseException, *, stream_started: bool) -> None:
        del error, stream_started

    def reset(self) -> None:
        return None


class StatefulContinuationResponsesWsPlanner:
    """Emit ``response.create`` with ``previous_response_id`` for safe continuations."""

    def __init__(self) -> None:
        self._last_signature: dict[str, Any] | None = None
        self._last_input_fingerprints: list[str] | None = None
        self._last_response_id: str | None = None
        self._last_output_ids: set[str] = set()

    def plan(self, full_arguments: Mapping[str, Any], *, warmup: bool = False) -> PlannedWsRequest:
        """Plan the next request; ``warmup`` prepares its state without generating."""
        planned = self._plan(full_arguments, warmup=warmup)
        if warmup:
            planned.arguments["generate"] = False
        return planned

    def _plan(self, full_arguments: Mapping[str, Any], *, warmup: bool) -> PlannedWsRequest:
        signature = _sanitize_request_signature(full_arguments)
        input_items = _extract_input_items(full_arguments)
        input_fingerprints = _fingerprint_input_items(input_items)

        if (
            signature is None
            or input_items is None
            or input_fingerprints is None
            or self._last_signature is None
            or self._last_input_fingerprints is None
            or self._last_response_id is None
        ):
            return self._planned_create(full_arguments)

        prior_input = self._last_input_fingerprints
        # A warmup may add nothing: it re-reads what the latest response already holds.
        if (
            signature != self._last_signature
            or len(input_fingerprints) < len(prior_input) + (0 if warmup else 1)
            or input_fingerprints[: len(prior_input)] != prior_input
        ):
            return self._planned_create(full_arguments)

        incremental_items = copy.deepcopy(input_items[len(prior_input) :])
        incremental_items = _strip_replayed_response_items(incremental_items, self._last_output_ids)
        if not incremental_items and not warmup:
            return self._planned_create(full_arguments)

        continuation_arguments = _copy_arguments(full_arguments)
        continuation_arguments["input"] = incremental_items
        continuation_arguments["previous_response_id"] = self._last_response_id

        return PlannedWsRequest(
            event_type=RESPONSES_CREATE_EVENT_TYPE,
            arguments=continuation_arguments,
        )

    def commit(
        self,
        full_arguments: Mapping[str, Any],
        planned: PlannedWsRequest,
        final_response: Any | None = None,
    ) -> None:
        del planned
        signature = _sanitize_request_signature(full_arguments)
        input_items = _extract_input_items(full_arguments)
        input_fingerprints = _fingerprint_input_items(input_items)
        response_id = _extract_response_id(final_response)
        if signature is None or input_fingerprints is None or response_id is None:
            self.reset()
            return
        self._last_signature = signature
        self._last_input_fingerprints = input_fingerprints
        self._last_response_id = response_id
        # Stateless Persistent replay includes *all* hosted output, e.g. web
        # searches interleaved with clock items. The active socket has it already.
        self._last_output_ids.clear()
        if is_hosted_request(full_arguments):
            output = (
                final_response.get("output")
                if isinstance(final_response, Mapping)
                else getattr(final_response, "output", None)
            )
            self._last_output_ids.update(
                item_id for item in output or () if (item_id := _extract_response_id(item))
            )

    def rollback(self, error: BaseException, *, stream_started: bool) -> None:
        del error, stream_started
        self.reset()

    def reset(self) -> None:
        self._last_signature = None
        self._last_input_fingerprints = None
        self._last_response_id = None
        self._last_output_ids.clear()

    @staticmethod
    def _planned_create(full_arguments: Mapping[str, Any]) -> PlannedWsRequest:
        create_arguments = _copy_arguments(full_arguments)
        create_arguments.pop("previous_response_id", None)
        return PlannedWsRequest(
            event_type=RESPONSES_CREATE_EVENT_TYPE,
            arguments=create_arguments,
        )


@dataclass
class WebSocketSessionState:
    """Connection-local state for websocket request planning."""

    request_planner: ResponsesWsRequestPlanner | None = None


@dataclass
class ManagedWebSocketConnection:
    """A websocket + owning HTTP session."""

    session: ClientSessionLike
    websocket: WebSocketLike
    busy: bool = False
    created_monotonic: float | None = None
    last_used_monotonic: float = 0.0
    reuse_key: str | None = field(default=None, repr=False)
    session_state: WebSocketSessionState = field(default_factory=WebSocketSessionState)
    close_failed: bool = False


async def connect_websocket(
    *,
    url: str,
    headers: Mapping[str, str],
    timeout_seconds: float | None = None,
    keepalive_options: ResponsesWebSocketKeepaliveOptions | None = None,
    ssl_context: SSLContext | None = None,
    client: AsyncOpenAI | None = None,
) -> ManagedWebSocketConnection:
    """Dial with an optional dedicated client, transferring ownership to this helper.

    The client is closed on connection failure or when the returned managed
    connection closes. Its websocket_base_url is set from url; callers must not
    share the supplied client. Omission preserves the default OpenAI client.
    """
    websocket_base_url = _responses_websocket_base_url(url)
    if client is None:
        client = AsyncOpenAI(
            api_key=_authorization_token(headers) or "unused",
            websocket_base_url=websocket_base_url,
        )
    else:
        client.websocket_base_url = websocket_base_url
    websocket_options: _SdkWebSocketConnectionOptions = {
        # Preserve aiohttp's previous 4 MiB incoming-message limit.
        "max_size": RESPONSES_WEBSOCKET_MAX_MESSAGE_BYTES,
        # The outer fast-agent timeout remains authoritative.
        "open_timeout": None,
        # Allow a graceful close without letting a peer consume the TUI's
        # two-second total shutdown budget.
        "close_timeout": RESPONSES_WEBSOCKET_CLOSE_TIMEOUT_SECONDS,
    }
    if ssl_context is not None:
        websocket_options["ssl"] = ssl_context
    if keepalive_options is not None:
        if "ping_interval" in keepalive_options:
            websocket_options["ping_interval"] = keepalive_options["ping_interval"]
        if "ping_timeout" in keepalive_options:
            websocket_options["ping_timeout"] = keepalive_options["ping_timeout"]
    manager = client.responses.connect(
        extra_headers=dict(headers),
        # The SDK forwards these options to websockets.connect but its generated
        # TypedDict omits ssl, open_timeout and Ping keepalive options.
        websocket_connection_options=cast("WebSocketConnectionOptions", websocket_options),
        # Keep SDK reconnect disabled. Fast-agent owns response-aware replay and
        # resets connection-local continuation state before retrying.
        max_retries=0,
    )
    try:
        if timeout_seconds is None:
            connection = await manager.enter()
        else:
            async with asyncio.timeout(timeout_seconds):
                connection = await manager.enter()
    except InvalidStatus as exc:
        await asyncio.shield(_close_connection_attempt(client, manager))
        message = str(exc)
        detail = _websocket_handshake_error_detail(exc.response.body)
        if detail:
            message = f"{message}: {detail}"
        raise ResponsesWebSocketError(
            message,
            status=exc.response.status_code,
        ) from exc
    except BaseException:
        await asyncio.shield(_close_connection_attempt(client, manager))
        raise

    session = _SdkClientSession(client, manager)
    return ManagedWebSocketConnection(
        session=session,
        websocket=_SdkWebSocket(connection),
        reuse_key=websocket_reuse_key(url, headers),
    )


async def close_websocket_connection(connection: ManagedWebSocketConnection) -> None:
    started_at = time.monotonic()
    websocket_outcome = "already_closed" if connection.websocket.closed else "completed"
    session_outcome = "already_closed" if connection.session.closed else "completed"
    write_shutdown_trace("shutdown.websocket.start")
    try:
        if not connection.websocket.closed:
            try:
                await connection.websocket.close()
            except Exception:
                connection.close_failed = True
                block_fast_exit("websocket.close.failed")
                websocket_outcome = "failed"
        if not connection.session.closed:
            try:
                await connection.session.close()
            except BaseException:
                session_outcome = "failed"
                raise
    finally:
        write_shutdown_trace(
            "shutdown.websocket.end",
            elapsed_ms=round((time.monotonic() - started_at) * 1000, 3),
            websocket_outcome=websocket_outcome,
            session_outcome=session_outcome,
        )


async def send_response_request(
    websocket: WebSocketLike,
    planned_request: PlannedWsRequest,
) -> None:
    # WebSocket mode expects the Responses create payload shape plus event envelope.
    # Transport-specific flags like `stream`/`background` are intentionally omitted.
    payload = _copy_arguments(planned_request.arguments)
    payload["type"] = planned_request.event_type
    await websocket.send_str(json.dumps(payload))


async def _close_connection_attempt(
    client: AsyncOpenAI,
    manager: ResponsesConnectionManagerLike,
) -> None:
    with suppress_shutdown_error("websocket.manager_cleanup"):
        await manager.__aexit__(None, None, None)
    with suppress_shutdown_error("websocket.client_cleanup"):
        await client.close()


def _responses_websocket_base_url(url: str) -> str:
    """Strip the /responses suffix; the SDK re-appends it and keeps the base URL query."""
    parsed = urlparse(url)
    path = parsed.path.rstrip("/").removesuffix("/responses")
    return urlunparse(parsed._replace(path=path, fragment=""))


def _authorization_token(headers: Mapping[str, str]) -> str | None:
    authorization = header_value(headers, "Authorization")
    if authorization is None:
        return None
    scheme, separator, token = authorization.partition(" ")
    if separator and scheme.lower() == "bearer" and token:
        return token
    return None


def _copy_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(dict(arguments))


def _sanitize_request_signature(arguments: Mapping[str, Any]) -> dict[str, Any] | None:
    try:
        comparable = _copy_arguments(arguments)
    except Exception:
        return None
    comparable.pop("input", None)
    comparable.pop("type", None)
    comparable.pop("stream", None)
    # Per-request routing metadata (e.g. Codex turn state) does not change the model
    # context, so it must not force a full re-send.
    comparable.pop("client_metadata", None)
    return comparable


def _extract_input_items(arguments: Mapping[str, Any]) -> list[Any] | None:
    input_items = arguments.get("input")
    if not isinstance(input_items, list):
        return None
    return input_items


def _strip_replayed_response_items(items: list[Any], output_ids: set[str]) -> list[Any]:
    """Drop replayed assistant output from the front of continuation input.

    When using ``previous_response_id`` the service already has prior model output
    in the response chain. Re-sending assistant output items (reasoning,
    function-call items, assistant messages) can trigger duplicate item-id
    errors, so continuation payloads should start from the first new client item.
    """
    first_new_index = 0
    for item in items:
        if _is_replayed_response_item(item) or _extract_response_id(item) in output_ids:
            first_new_index += 1
            continue
        break
    return items[first_new_index:]


def _is_replayed_response_item(item: Any) -> bool:
    if not isinstance(item, Mapping):
        return False
    item_type = item.get("type")
    if item_type == "reasoning":
        return True
    if item_type_is_responses_function_tool_call(item_type):
        return True
    if item_type == "message":
        return item.get("role") == "assistant"
    return False


def _fingerprint_input_items(input_items: list[Any] | None) -> list[str] | None:
    if input_items is None:
        return None
    fingerprints: list[str] = []
    for item in input_items:
        try:
            fingerprints.append(
                json.dumps(
                    item,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
            )
        except (TypeError, ValueError):
            return None
    return fingerprints


def _extract_response_id(final_response: Any | None) -> str | None:
    if final_response is None:
        return None
    response_id = getattr(final_response, "id", None)
    if isinstance(response_id, str) and response_id:
        return response_id
    if isinstance(final_response, Mapping):
        mapped_id = final_response.get("id")
        if isinstance(mapped_id, str) and mapped_id:
            return mapped_id
    return None


def _merge_completed_output_into_response(
    response: Any,
    completed_output_items: list[tuple[int | None, int, Any]],
) -> Any:
    if not completed_output_items:
        return response

    response_data = _to_plain_data(response)
    if not isinstance(response_data, Mapping):
        return response

    existing_output = response_data.get("output")
    if isinstance(existing_output, list) and existing_output:
        return response_data

    merged_output = [
        _to_plain_data(item)
        for _output_index, _sequence_number, item in sorted(
            completed_output_items,
            key=lambda entry: (
                entry[0] is None,
                -1 if entry[0] is None else entry[0],
                entry[1],
            ),
        )
    ]
    if not merged_output:
        return response_data

    merged_response = dict(response_data)
    merged_response["output"] = merged_output
    return merged_response


class WebSocketResponsesStream:
    """Adapter exposing websocket payloads through the Responses stream interface."""

    def __init__(
        self,
        websocket: WebSocketLike,
        *,
        on_failure_event: Callable[[Any], None] | None = None,
    ) -> None:
        self._websocket = websocket
        self._on_failure_event = on_failure_event
        self.on_event: Callable[[Any], None] | None = None
        self.steer_sent = False
        self._stream_started = False
        self._saw_terminal_event = False
        self._stop_after_next = False
        self._final_response: Any | None = None
        self.first_event_monotonic: float | None = None
        self._completed_output_items: list[tuple[int | None, int, Any]] = []
        self._events_seen = 0
        self._last_frame_preview: str | None = None
        self._request_started_monotonic = time.perf_counter()
        self._last_frame_monotonic: float | None = None
        self._frames: deque[tuple[str, str]] = deque(maxlen=_FRAME_HISTORY_LIMIT)
        self.last_frame_raw: str | None = None
        self.close_snapshot: dict[str, Any] | None = None

    @property
    def stream_started(self) -> bool:
        return self._stream_started

    def __aiter__(self) -> WebSocketResponsesStream:
        return self

    async def steer(self, response_id: str, text: str) -> None:
        # Replaying response.create alone after this point could ignore the steer.
        self.steer_sent = True
        self._stream_started = True
        await self._websocket.send_str(
            json.dumps(
                {"type": "response.steer", "previous_response_id": response_id, "input": text}
            )
        )

    def continuation(self) -> WebSocketResponsesStream:
        """Read a server-created continuation with fresh output indices and usage."""
        stream = WebSocketResponsesStream(self._websocket, on_failure_event=self._on_failure_event)
        stream._stream_started = True
        return stream

    async def __anext__(self) -> Any:
        if self._stop_after_next:
            raise StopAsyncIteration

        while True:
            message = await self._websocket.receive()
            should_return, event = self._event_from_message(message)
            if should_return:
                if self.on_event:
                    self.on_event(event)
                return event

    def _event_from_message(self, message: Any) -> tuple[bool, Any | None]:
        self._raise_if_closed_message(message)
        self._raise_if_error_message(message)
        if message.type not in {WSMsgType.TEXT, WSMsgType.BINARY}:
            return False, None

        raw_data = self._raw_message_data(message)
        payload = self._payload_from_raw_data(raw_data)
        self._record_frame(payload)
        event_type = payload.get("type")
        self._raise_top_level_payload_error(payload, event_type)
        self._record_completed_output_item(payload, event_type)
        payload = self._merge_response_payload(payload)
        event = _to_attr_object(payload)
        self._record_event_state(payload, event_type)
        if is_responses_failure_event(event_type):
            if self._on_failure_event is not None:
                self._on_failure_event(event)
            self._raise_payload_error(payload)
        return True, event

    def _raise_if_closed_message(self, message: Any) -> None:
        if message.type not in {WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED}:
            return
        if self._saw_terminal_event:
            raise StopAsyncIteration

        close_code = getattr(message, "data", None)
        if close_code is None:
            close_code = getattr(self._websocket, "close_code", None)
        close_reason = getattr(message, "extra", None)
        diagnostics = self._close_diagnostics(
            close_code,
            close_reason,
            self._websocket.exception(),
        )
        detail = "; ".join(diagnostics)
        error = ResponsesWebSocketError(
            "WebSocket stream closed before completion event" + (f" ({detail})" if detail else ""),
            stream_started=self._stream_started,
        )
        error.close_snapshot = self.close_snapshot
        error.last_frame = self.last_frame_raw
        raise error

    def _close_diagnostics(
        self,
        close_code: Any,
        close_reason: Any,
        websocket_error: BaseException | None,
    ) -> list[str]:
        diagnostics = []
        received_close_code: int | None = None
        close_kind = "unknown"
        if isinstance(websocket_error, ConnectionClosed):
            received = websocket_error.rcvd
            sent = websocket_error.sent
            if received is not None:
                close_kind = "close_frame_received"
                received_close_code = received.code
                diagnostics.append(f"received_close_code={received.code}")
                if received.reason:
                    diagnostics.append(f"received_close_reason={received.reason}")
            else:
                # The peer dropped the connection without a WebSocket close frame
                # (for example a TCP reset or an intermediary closing the socket).
                close_kind = "no_close_frame"
                diagnostics.append("received_close=none")
            if sent is not None:
                diagnostics.append(f"sent_close_code={sent.code}")
                if sent.reason:
                    diagnostics.append(f"sent_close_reason={sent.reason}")
            if websocket_error.rcvd_then_sent is not None:
                order = (
                    "received_then_sent" if websocket_error.rcvd_then_sent else "sent_then_received"
                )
                diagnostics.append(f"close_order={order}")
            diagnostics.append(f"ws_exception={type(websocket_error).__name__}")
        else:
            if close_code is not None:
                close_kind = "close_code"
                diagnostics.append(f"close_code={close_code}")
            else:
                close_kind = "no_close_code"
                diagnostics.append("close_code=none")
            if close_reason:
                diagnostics.append(f"reason={close_reason}")
            if websocket_error is not None:
                diagnostics.append(f"ws_exception={type(websocket_error).__name__}")
        diagnostics.append(f"events_seen={self._events_seen}")
        now = time.perf_counter()
        since_request = round(now - self._request_started_monotonic, 3)
        since_last_frame = (
            round(now - self._last_frame_monotonic, 3)
            if self._last_frame_monotonic is not None
            else None
        )
        diagnostics.append(f"seconds_since_request={since_request}")
        if since_last_frame is not None:
            diagnostics.append(f"seconds_since_last_frame={since_last_frame}")
        if self._frames:
            diagnostics.append(
                "frames=[" + " | ".join(summary for _, summary in self._frames) + "]"
            )
        if received_close_code == 1008 or (
            not isinstance(websocket_error, ConnectionClosed) and close_code == 1008
        ):
            diagnostics.append(
                "hint=policy_violation (account/feature may not permit Responses websocket beta)"
            )
        numeric_close_code = (
            received_close_code
            if received_close_code is not None
            else close_code
            if isinstance(close_code, int) and not isinstance(close_code, bool)
            else None
        )
        self.close_snapshot = {
            "close_kind": close_kind,
            "close_code": numeric_close_code,
            "events_seen": self._events_seen,
            "last_event_types": [kind for kind, _ in self._frames],
            "seconds_since_request": since_request,
            "seconds_since_last_frame": since_last_frame,
        }
        return diagnostics

    def _raise_if_error_message(self, message: Any) -> None:
        if message.type != WSMsgType.ERROR:
            return
        ws_error = self._websocket.exception()
        detail = str(ws_error) if ws_error else "unknown websocket error"
        raise ResponsesWebSocketError(
            f"WebSocket transport error: {detail}",
            stream_started=self._stream_started,
        )

    @staticmethod
    def _raw_message_data(message: Any) -> str:
        if message.type == WSMsgType.BINARY:
            return message.data.decode("utf-8", errors="replace")
        return str(message.data)

    def _record_frame(self, payload: Mapping[str, Any]) -> None:
        kind = _frame_kind(payload)
        self._frames.append((kind, _frame_summary(payload, kind)))
        self._last_frame_monotonic = time.perf_counter()

    def _payload_from_raw_data(self, raw_data: str) -> dict[str, Any]:
        self._last_frame_preview = _preview_text(raw_data)
        self.last_frame_raw = raw_data[:_LAST_FRAME_RAW_LIMIT]
        try:
            payload = json.loads(raw_data)
        except json.JSONDecodeError as exc:
            raise ResponsesWebSocketError(
                "Received non-JSON websocket message"
                + (f" ({self._last_frame_preview})" if self._last_frame_preview else ""),
                stream_started=self._stream_started,
            ) from exc

        if not isinstance(payload, dict):
            raise ResponsesWebSocketError(
                "Received unexpected websocket payload"
                + (f" ({self._last_frame_preview})" if self._last_frame_preview else ""),
                stream_started=self._stream_started,
            )
        return payload

    def _raise_top_level_payload_error(
        self,
        payload: Mapping[str, Any],
        event_type: Any,
    ) -> None:
        if isinstance(event_type, str) or "error" not in payload:
            return
        self._raise_payload_error(payload)

    def _record_completed_output_item(
        self,
        payload: Mapping[str, Any],
        event_type: Any,
    ) -> None:
        if event_type != "response.output_item.done":
            return
        item = payload.get("item")
        if item is None:
            return
        output_index = payload.get("output_index")
        sequence_number = payload.get("sequence_number")
        sequence_index = int_or_none(sequence_number)
        self._completed_output_items.append(
            (
                int_or_none(output_index),
                sequence_index if sequence_index is not None else self._events_seen,
                item,
            )
        )

    def _merge_response_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if "response" not in payload:
            return payload
        merged_payload = dict(payload)
        merged_payload["response"] = _merge_completed_output_into_response(
            payload["response"],
            self._completed_output_items,
        )
        return merged_payload

    def _record_event_state(
        self,
        payload: Mapping[str, Any],
        event_type: Any,
    ) -> None:
        if isinstance(event_type, str) and _stream_event_started(event_type):
            self._stream_started = True
        if "response" in payload:
            self._final_response = _to_attr_object(payload["response"])
        if is_responses_terminal_event(event_type):
            self._saw_terminal_event = True
            self._stop_after_next = True
        if self.first_event_monotonic is None:
            self.first_event_monotonic = time.perf_counter()
        self._events_seen += 1

    def _raise_payload_error(self, payload: Mapping[str, Any]) -> None:
        (
            error_message,
            error_code,
            error_status,
            error_param,
            error_headers,
            stream_id,
        ) = self._extract_error_details(payload)
        raise ResponsesWebSocketError(
            error_message,
            stream_started=self._stream_started,
            error_code=error_code,
            response_failed=payload.get("type") == "response.failed",
            status=error_status,
            error_param=error_param,
            headers=error_headers,
            stream_id=stream_id,
        )

    async def get_final_response(self) -> Any:
        if self._final_response is None:
            raise ResponsesWebSocketError(
                "WebSocket stream did not provide a final response payload.",
                stream_started=self._stream_started,
            )
        return self._final_response

    @staticmethod
    def _extract_error_details(
        payload: Mapping[str, Any],
    ) -> tuple[
        str,
        str | None,
        int | None,
        str | None,
        dict[str, str] | None,
        str | None,
    ]:
        error_status = int_or_none(payload.get("status"))
        stream_id = _non_empty_string(payload.get("stream_id"))
        error_code: str | None = None
        error_param: str | None = None
        error_headers: dict[str, str] | None = None

        message = payload.get("message")
        top_level_message = _non_empty_string(message)

        error = payload.get("error")
        if error is None and payload.get("type") == "response.failed":
            response = payload.get("response")
            if isinstance(response, Mapping):
                error = response.get("error")
        if (error_text := _non_empty_string(error)) is not None:
            return error_text, None, error_status, None, None, stream_id
        if isinstance(error, Mapping):
            code_value = error.get("code")
            if (code_value := _non_empty_string(code_value)) is not None:
                error_code = code_value

            status_value = error.get("status")
            if (status_value := int_or_none(status_value)) is not None:
                error_status = status_value

            param_value = error.get("param")
            if (param_value := _non_empty_string(param_value)) is not None:
                error_param = param_value

            headers_value = error.get("headers")
            if isinstance(headers_value, Mapping):
                error_headers = {
                    key: value
                    for key, value in headers_value.items()
                    if isinstance(key, str) and isinstance(value, str)
                }

            error_message = error.get("message")
            if (error_message := _non_empty_string(error_message)) is not None:
                return (
                    error_message,
                    error_code,
                    error_status,
                    error_param,
                    error_headers,
                    stream_id,
                )

        if top_level_message:
            return (
                top_level_message,
                error_code,
                error_status,
                error_param,
                error_headers,
                stream_id,
            )

        return (
            "WebSocket Responses request failed.",
            error_code,
            error_status,
            error_param,
            error_headers,
            stream_id,
        )


def _preview_text(raw_data: str, *, limit: int = 240) -> str:
    compact = " ".join(raw_data.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}..."


# Frame diagnostics for streams that end without a completion event.
# Persisted fields are protocol-shaped only; provider-controlled strings (header
# values, unknown event names) appear only in the exception message, never in logs.
_FRAME_HISTORY_LIMIT = 5
_LAST_FRAME_RAW_LIMIT = 16 * 1024
_EVENT_TYPE_PATTERN = re.compile(r"(?:response(?:\.[a-z0-9_]{1,40}){1,4}|error)")
_REQUEST_ID_HEADER_PATTERN = re.compile(r"[A-Za-z0-9-]{0,60}request-id", re.IGNORECASE)
_REQUEST_ID_VALUE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,127}")
_HEADER_NAME_PATTERN = re.compile(r"[A-Za-z0-9-]{1,80}")


def _frame_kind(payload: Mapping[str, Any]) -> str:
    """Protocol-shaped frame label that is safe to persist."""
    event_type = payload.get("type")
    if isinstance(event_type, str):
        return event_type if _EVENT_TYPE_PATTERN.fullmatch(event_type) else "other"
    if isinstance(payload.get("headers"), Mapping):
        # Copilot sends an untyped {"headers": {...}} frame before response events.
        return "headers"
    return "untyped"


def _frame_summary(payload: Mapping[str, Any], kind: str) -> str:
    """Readable frame label for the exception message (not persisted)."""
    if kind != "headers":
        return kind
    headers = cast("Mapping[Any, Any]", payload["headers"])
    names = sorted(
        name for name in headers if isinstance(name, str) and _HEADER_NAME_PATTERN.fullmatch(name)
    )
    request_ids = [
        f"{name}={value}"
        for name, value in sorted(
            (item for item in headers.items() if isinstance(item[0], str)),
            key=lambda item: item[0],
        )
        if _REQUEST_ID_HEADER_PATTERN.fullmatch(name)
        and isinstance(value, str)
        and _REQUEST_ID_VALUE_PATTERN.fullmatch(value)
    ]
    summary = f"headers[{','.join(names)}]"
    return f"{summary} {' '.join(request_ids)}" if request_ids else summary


class WebSocketConnectionManager:
    """Maintain one reusable websocket, with temporary sockets for concurrent calls."""

    def __init__(
        self,
        *,
        idle_timeout_seconds: float = 300.0,
        max_age_seconds: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._mutex = asyncio.Lock()
        self._reusable_connection: ManagedWebSocketConnection | None = None
        self._idle_timeout_seconds = idle_timeout_seconds
        self._max_age_seconds = max_age_seconds
        self._clock = clock

    async def acquire(
        self,
        create_connection: Callable[[], Awaitable[ManagedWebSocketConnection]],
        *,
        reuse_key: str | None = None,
    ) -> tuple[ManagedWebSocketConnection, bool]:
        async with self._mutex:
            await self._expire_idle_locked()
            reusable = self._reusable_connection
            if (
                reusable
                and self._is_open(reusable)
                and not reusable.busy
                and self._key_matches(reusable, reuse_key)
            ):
                reusable.busy = True
                return reusable, True

            if reusable and reusable.busy and self._is_open(reusable):
                temp = await create_connection()
                self._mark_created(temp, reuse_key)
                temp.busy = True
                return temp, False

            if reusable:
                await close_websocket_connection(reusable)
                self._reusable_connection = None

            fresh = await create_connection()
            self._mark_created(fresh, reuse_key)
            fresh.busy = True
            self._reusable_connection = fresh
            return fresh, True

    async def release(
        self,
        connection: ManagedWebSocketConnection,
        *,
        reusable: bool,
        keep: bool,
    ) -> None:
        async with self._mutex:
            if reusable and self._reusable_connection is connection:
                if keep and self._is_open(connection) and not self._is_too_old(connection):
                    connection.busy = False
                    connection.last_used_monotonic = self._clock()
                    return
                await close_websocket_connection(connection)
                self._reusable_connection = None
                return

            await close_websocket_connection(connection)

    async def close(self) -> None:
        async with self._mutex:
            reusable = self._reusable_connection
            self._reusable_connection = None
            if reusable:
                await close_websocket_connection(reusable)

    async def _expire_idle_locked(self) -> None:
        reusable = self._reusable_connection
        if not reusable:
            return
        if reusable.busy:
            return
        idle_expired = (
            self._idle_timeout_seconds > 0
            and self._clock() - reusable.last_used_monotonic >= self._idle_timeout_seconds
        )
        if not idle_expired and not self._is_too_old(reusable):
            return
        await close_websocket_connection(reusable)
        self._reusable_connection = None

    def _mark_created(
        self,
        connection: ManagedWebSocketConnection,
        reuse_key: str | None = None,
    ) -> None:
        if connection.created_monotonic is None:
            connection.created_monotonic = self._clock()
        if connection.reuse_key is None:
            connection.reuse_key = reuse_key

    def connection_age_seconds(self, connection: ManagedWebSocketConnection) -> float | None:
        """Observe age using the same monotonic clock as connection lifecycle policy."""
        if connection.created_monotonic is None:
            return None
        return round(max(0.0, self._clock() - connection.created_monotonic), 3)

    def _is_too_old(self, connection: ManagedWebSocketConnection) -> bool:
        if self._max_age_seconds <= 0 or connection.created_monotonic is None:
            return False
        return self._clock() - connection.created_monotonic >= self._max_age_seconds

    @staticmethod
    def _is_open(connection: ManagedWebSocketConnection) -> bool:
        return not connection.session.closed and not connection.websocket.closed

    @staticmethod
    def _key_matches(
        connection: ManagedWebSocketConnection,
        reuse_key: str | None,
    ) -> bool:
        return reuse_key is None or connection.reuse_key == reuse_key
