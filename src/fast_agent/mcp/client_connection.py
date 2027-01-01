"""High-level MCP client connection owned by fast-agent."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

import anyio
from mcp import Method
from mcp.client import CacheConfig, CacheMode, Client, NotificationFilter, Transport
from mcp.shared.exceptions import MCPError, SessionNotFoundError
from mcp.shared.inbound import (
    MCP_NAME_HEADER,
    encode_header_value,
    find_invalid_x_mcp_header,
    mcp_param_headers,
    x_mcp_header_map,
)
from mcp_types import (
    CallToolResult,
    CompleteResult,
    ContentBlock,
    DiscoverResult,
    EmptyResult,
    GetPromptResult,
    InputRequiredResult,
    ListPromptsResult,
    ListResourcesResult,
    ListResourceTemplatesResult,
    ListToolsResult,
    PingRequest,
    PromptReference,
    ReadResourceResult,
    RequestParams,
    RequestParamsMeta,
    ResourceTemplateReference,
    TextContent,
    Tool,
)
from mcp_types.version import LATEST_MODERN_VERSION

import fast_agent.trace as trace
from fast_agent.core.exceptions import ServerSessionTerminatedError
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.definition_tags import META_STALE_KEY, is_stale_result
from fast_agent.mcp.events_extension import (
    EventDescriptor,
    EventHeaderMap,
    ListEventsRequest,
    ListEventsRequestParams,
    ListEventsResult,
    PollEventsRequest,
    PollEventsRequestParams,
    PollEventsResult,
    StreamEventsRequest,
    StreamEventsRequestParams,
    StreamEventsResult,
)
from fast_agent.mcp.events_stream import EventStream, EventStreamRouter
from fast_agent.mcp.skills_extension import (
    GetSkillResult,
    ListSkillsResult,
    ReadResourceDirectoryResult,
)
from fast_agent.mcp.tasks_extension import (
    CANCEL_TASK_RESULT_ADAPTER,
    GET_TASK_RESULT_ADAPTER,
    UPDATE_TASK_RESULT_ADAPTER,
    CancelTaskRequest,
    CancelTaskRequestParams,
    CancelTaskResult,
    GetTaskRequest,
    GetTaskRequestParams,
    GetTaskResult,
    InputRequests,
    InputResponses,
    UpdateTaskRequest,
    UpdateTaskRequestParams,
    UpdateTaskResult,
)
from fast_agent.mcp.tasks_manager import (
    McpTaskCancelledError,
    McpTaskDetached,
    McpTaskExecutionError,
    McpTaskPollError,
    TasksClientExtension,
    build_detached_tool_result,
    fulfill_input_requests_with_callbacks,
    validate_task_tool_result,
)
from fast_agent.mcp.tool_result_metadata import set_url_elicitation_required_payload
from fast_agent.mcp.uri_security import (
    SANITIZED_INLINE_RESOURCE_URI,
    is_file_uri,
    sanitize_call_tool_result,
    sanitize_content_block,
)
from fast_agent.mcp.url_elicitation_required import (
    URLElicitationDisplayItem,
    URLElicitationRequiredDisplayPayload,
    build_url_elicitation_required_display_payload,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
    from types import TracebackType

    from mcp.client import ClientMiddleware, MCPMessage
    from mcp.client.session import ClientSession
    from mcp.shared.dispatcher import CallOptions, ProgressFnT
    from mcp.shared.message import SessionMessage
    from mcp_types import ClientRequest, Request, RequestId
    from pydantic import BaseModel, TypeAdapter

    from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime

logger = get_logger(__name__)

URL_ELICITATION_REQUIRED = -32042
T = TypeVar("T")
ResultT = TypeVar("ResultT", bound="BaseModel")


def sdk_connect_mode(protocol_mode: Literal["auto", "modern", "legacy"]) -> str:
    """Map fast-agent's era-oriented setting to the SDK connect mode."""
    return LATEST_MODERN_VERSION if protocol_mode == "modern" else protocol_mode


class _EndOfStreamSignal:
    """Read stream proxy that records when the transport stops delivering messages."""

    def __init__(self, inner: Any, closed: asyncio.Event) -> None:
        self._inner = inner
        self._closed = closed

    def __getattr__(self, name: str) -> Any:
        # Pass through duck-typed extras such as ``last_context``.
        return getattr(self._inner, name)

    async def receive(self) -> SessionMessage | Exception:
        try:
            return await self._inner.receive()
        except (anyio.EndOfStream, anyio.ClosedResourceError):
            self._closed.set()
            raise

    async def aclose(self) -> None:
        await self._inner.aclose()

    def __aiter__(self) -> _EndOfStreamSignal:
        return self

    async def __anext__(self) -> SessionMessage | Exception:
        try:
            return await self._inner.__anext__()
        except (StopAsyncIteration, anyio.ClosedResourceError):
            self._closed.set()
            raise

    async def __aenter__(self) -> _EndOfStreamSignal:
        await self._inner.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        return await self._inner.__aexit__(exc_type, exc_val, exc_tb)


def _signal_end_of_stream(transport: Transport, closed: asyncio.Event) -> Transport:
    @asynccontextmanager
    async def watched() -> AsyncGenerator[tuple[_EndOfStreamSignal, Any]]:
        async with transport as (read_stream, write_stream):
            yield _EndOfStreamSignal(read_stream, closed), write_stream

    return watched()


class _FastAgentMcpClient(Client):
    """SDK Client subclass that preserves stale markers across input rounds."""

    async def _drive_input_required(
        self,
        first: T | InputRequiredResult,
        retry: Callable[[InputResponses | None, str | None], Awaitable[T | InputRequiredResult]],
    ) -> T:
        """Carry a stale marker through the SDK's input loop without restarting the call."""
        if not isinstance(first, InputRequiredResult):
            return first
        stale = is_stale_result(first.meta)

        async def resume(
            responses: InputResponses | None, state: str | None
        ) -> T | InputRequiredResult:
            nonlocal stale
            step = await retry(responses, state)
            if isinstance(step, InputRequiredResult) and is_stale_result(step.meta):
                stale = True
            return step

        result = await super()._drive_input_required(first, resume)
        if stale and isinstance(result, CallToolResult):
            result.meta = {**(result.meta or {}), META_STALE_KEY: True}
        return result


class _ForcedModernClient(_FastAgentMcpClient):
    """Enter atomically after a successful modern discovery request."""

    async def __aenter__(self) -> _ForcedModernClient:
        if self._entered:
            raise RuntimeError("Client is already entered; cannot reenter")
        self._entered = True

        error: Exception | None = None
        async with AsyncExitStack() as exit_stack:
            session = await self._build_session(exit_stack)
            session = await exit_stack.enter_async_context(session)
            # Let cancellation unwind the nested task groups in-place; re-raise
            # ordinary negotiation failures only after a clean exit.
            try:
                raw = await session.send_discover(LATEST_MODERN_VERSION)
                session.adopt(DiscoverResult.model_validate(raw))
            except Exception as exc:
                error = exc
            else:
                self._session = session
                self._exit_stack = exit_stack.pop_all()
                return self

        assert error is not None
        raise error


class MCPClientConnection:
    """Compose the SDK client with fast-agent callback and extension behavior."""

    def __init__(
        self,
        transport: Transport,
        callbacks: MCPClientCallbackRuntime,
        *,
        read_timeout_seconds: float | None = None,
        cache: bool = True,
        protocol_mode: Literal["auto", "modern", "legacy"] = "auto",
    ) -> None:
        # Loading the SDK's Skills models is unnecessary for an agent without connections.
        from mcp.extensions.skills.client import SkillsClientExtension

        # Identify this negotiated client, not the underlying HTTP socket.
        self.connection_token = object()
        self.callbacks = callbacks
        self._event_streams = EventStreamRouter(
            on_notification=callbacks.transport_notification_handler,
        )
        self._tasks_extension = TasksClientExtension(callbacks)
        self._transport_closed = asyncio.Event()
        # Standalone callers have no aggregator to own their discovery state.
        self._event_param_headers: dict[str, EventHeaderMap] = {}

        def route_notification(
            message: MCPMessage[ClientSession],
        ) -> MCPMessage[ClientSession] | None:
            # Dispatch before the next wire frame, which may be the stream's reply.
            if self._event_streams.intercept_notification(message.method, message.params):
                return None
            if self._tasks_extension.intercept_notification(message.method, message.params):
                return None
            return message

        middleware: list[ClientMiddleware] = [NotificationFilter(route_notification)]
        if callbacks.stdio_startup is not None:
            middleware.append(callbacks.stdio_startup.observe_request)
        client_type = _ForcedModernClient if protocol_mode == "modern" else _FastAgentMcpClient
        self.client: Client = client_type(
            _signal_end_of_stream(transport, self._transport_closed),
            mode=sdk_connect_mode(protocol_mode),
            read_timeout_seconds=read_timeout_seconds,
            sampling_callback=callbacks.sampling_callback,
            sampling_capabilities=callbacks.sampling_capabilities,
            list_roots_callback=callbacks.list_roots_callback,
            elicitation_callback=callbacks.elicitation_callback,
            message_handler=callbacks.message_handler,
            client_info=callbacks.client_info,
            cache=CacheConfig() if cache else None,
            extensions=[self._event_streams, self._tasks_extension, SkillsClientExtension()],
            middleware=middleware,
        )

    async def __aenter__(self) -> MCPClientConnection:
        # The SDK receive loop may outlive the action that opened this
        # connection. Legacy sampling RPCs do not identify a parent action.
        with trace.background():
            await self.client.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        try:
            await self.client.__aexit__(exc_type, exc_val, exc_tb)
        except ExceptionGroup as group:
            # Exiting a request-scoped client can wrap the caller's MCPError in
            # nested AnyIO task groups. Let the original error propagate unchanged
            # for protocol recovery, but never discard a separate teardown failure.
            error: Exception = group
            while isinstance(error, ExceptionGroup) and len(error.exceptions) == 1:
                error = error.exceptions[0]
            if not isinstance(exc_val, MCPError) or error is not exc_val:
                raise

    async def wait_for_transport_closed(self) -> None:
        """Wait until the transport stops delivering server messages.

        Once this returns, every request on this connection fails with
        "Connection closed"; the runtime must be replaced to talk to the server again.
        """
        await self._transport_closed.wait()

    @property
    def session(self):
        """Expose the SDK session only for diagnostics and extension requests."""
        return self.client.session

    @property
    def protocol_version(self) -> str:
        return self.client.protocol_version

    @property
    def server_info(self):
        return self.client.server_info

    @property
    def server_capabilities(self):
        return self.client.server_capabilities

    @property
    def instructions(self) -> str | None:
        return self.client.instructions

    @property
    def discover_result(self) -> DiscoverResult | None:
        return self.client.session.discover_result

    @property
    def effective_elicitation_mode(self) -> str:
        return self.callbacks.effective_elicitation_mode

    def listen(
        self,
        *,
        tools_list_changed: bool = False,
        prompts_list_changed: bool = False,
        resources_list_changed: bool = False,
        resource_subscriptions: tuple[str, ...] = (),
    ):
        return self.client.listen(
            tools_list_changed=tools_list_changed,
            prompts_list_changed=prompts_list_changed,
            resources_list_changed=resources_list_changed,
            resource_subscriptions=resource_subscriptions,
        )

    async def request(
        self,
        request: ClientRequest | Request[Any, Any],
        result_type: type[ResultT] | TypeAdapter[ResultT],
        *,
        read_timeout_seconds: float | None = None,
    ) -> ResultT:
        """Send a typed MCP request through this connection's lifecycle error guard."""
        return await self._request(
            self.client.session.send_request(
                request,
                result_type,
                request_read_timeout_seconds=read_timeout_seconds,
            )
        )

    async def ping(self, read_timeout_seconds: float | None = None) -> object:
        """Send a legacy health ping; modern runtimes never call this."""
        return await self.client.session.send_request(
            PingRequest(params=RequestParams()),
            EmptyResult,
            request_read_timeout_seconds=read_timeout_seconds,
        )

    def seed_tool_listing(
        self,
        tools: Sequence[Tool],
        *,
        complete: bool = True,
    ) -> None:
        """Seed the SDK session's derived tool state from a persisted listing."""
        self.client.session._absorb_tool_listing(
            ListToolsResult(tools=list(tools)),
            complete=complete,
        )

    async def list_tools(
        self,
        *,
        cursor: str | None = None,
        meta: RequestParamsMeta | None = None,
        cache_mode: CacheMode = "use",
    ) -> ListToolsResult:
        return await self._request(
            self.client.list_tools(cursor=cursor, meta=meta, cache_mode=cache_mode)
        )

    async def list_prompts(
        self,
        *,
        cursor: str | None = None,
        meta: RequestParamsMeta | None = None,
        cache_mode: CacheMode = "use",
    ) -> ListPromptsResult:
        return await self._request(
            self.client.list_prompts(cursor=cursor, meta=meta, cache_mode=cache_mode)
        )

    async def list_resources(
        self,
        *,
        cursor: str | None = None,
        meta: RequestParamsMeta | None = None,
        cache_mode: CacheMode = "use",
    ) -> ListResourcesResult:
        return await self._request(
            self.client.list_resources(cursor=cursor, meta=meta, cache_mode=cache_mode)
        )

    async def list_resource_templates(
        self,
        *,
        cursor: str | None = None,
        meta: RequestParamsMeta | None = None,
        cache_mode: CacheMode = "use",
    ) -> ListResourceTemplatesResult:
        return await self._request(
            self.client.list_resource_templates(
                cursor=cursor,
                meta=meta,
                cache_mode=cache_mode,
            )
        )

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        read_timeout_seconds: float | None = None,
        progress_callback: ProgressFnT | None = None,
        *,
        meta: RequestParamsMeta | None = None,
    ) -> CallToolResult:
        return await self._interactive_operation(
            "tools/call",
            self.client.call_tool(
                name,
                arguments,
                read_timeout_seconds,
                progress_callback,
                meta=meta,
            ),
            self._sanitize_call_tool_result,
        )

    async def read_resource(
        self,
        uri: str,
        *,
        meta: RequestParamsMeta | None = None,
        cache_mode: CacheMode = "use",
    ) -> ReadResourceResult:
        return await self._interactive_operation(
            "resources/read",
            self.client.read_resource(uri, meta=meta, cache_mode=cache_mode),
            self._sanitize_read_resource_result,
        )

    async def get_prompt(
        self,
        name: str,
        arguments: dict[str, str] | None = None,
        *,
        meta: RequestParamsMeta | None = None,
    ) -> GetPromptResult:
        return await self._interactive_operation(
            "prompts/get",
            self.client.get_prompt(name, arguments, meta=meta),
            self._sanitize_get_prompt_result,
        )

    async def complete(
        self,
        ref: ResourceTemplateReference | PromptReference,
        argument: dict[str, str],
        context_arguments: dict[str, str] | None = None,
    ) -> CompleteResult:
        return await self._request(self.client.complete(ref, argument, context_arguments))

    async def list_skills(self, *, cursor: str | None = None) -> ListSkillsResult:
        """Fetch a single page, including the server's original cache hints."""
        from mcp.extensions.skills.types import LIST_SKILLS

        # SkillsClient.list_skills() merges pages before the registry can enforce
        # its budgets and drop ambiguous URIs. Keep our strict result models.
        method = Method(LIST_SKILLS.name, LIST_SKILLS.params_type, ListSkillsResult)
        return await self._request(self.client.request(method, method.params_type(cursor=cursor)))

    async def get_skill(self, uri: str) -> GetSkillResult:
        from mcp.extensions.skills.types import GET_SKILL

        method = Method(GET_SKILL.name, GET_SKILL.params_type, GetSkillResult)
        result = await self._request(self.client.request(method, method.params_type(uri=uri)))
        if result.skill.uri != uri:
            raise ValueError(f"skills/get returned {result.skill.uri!r}, not requested URI {uri!r}")
        return result

    async def read_directory(
        self,
        uri: str,
        *,
        cursor: str | None = None,
    ) -> ReadResourceDirectoryResult:
        """Fetch one page of direct children under SEP-2640."""
        from mcp.extensions.skills.types import READ_RESOURCE_DIRECTORY

        method = Method(
            READ_RESOURCE_DIRECTORY.name,
            READ_RESOURCE_DIRECTORY.params_type,
            ReadResourceDirectoryResult,
        )
        params = method.params_type(uri=uri, cursor=cursor)
        return await self._request(self.client.request(method, params))

    async def list_events(
        self, *, cursor: str | None = None, header_maps: dict[str, EventHeaderMap] | None = None
    ) -> ListEventsResult:
        """List event types published under the MCP Events extension.

        SEP-3415 requires leaving out an event type whose ``x-mcp-header``
        annotations are invalid.
        """
        request = ListEventsRequest(params=ListEventsRequestParams(cursor=cursor))
        result = await self.request(request, ListEventsResult)
        if header_maps is None:
            header_maps = self._event_param_headers
        if cursor is None and not result.next_cursor:
            header_maps.clear()
        kept: list[EventDescriptor] = []
        for event in result.events:
            reason = find_invalid_x_mcp_header(event.input_schema)
            if reason is None:
                kept.append(event)
                header_maps[event.name] = x_mcp_header_map(event.input_schema)
            else:
                header_maps.pop(event.name, None)
                logger.warning(
                    f"Dropping event type '{event.name}': invalid x-mcp-header ({reason})"
                )
        result.events = kept
        return result

    async def poll_events(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        cursor: str | None = None,
        max_age_ms: int | None = None,
        max_events: int | None = None,
        header_map: EventHeaderMap | None = None,
    ) -> PollEventsResult:
        """Poll one subscription under the MCP Events extension."""
        params = PollEventsRequestParams(
            name=name,
            arguments=arguments or {},
            cursor=cursor,
            max_age_ms=max_age_ms,
            max_events=max_events,
        )
        return await self.send_event_poll(params, header_map=header_map)

    async def send_event_poll(
        self, params: PollEventsRequestParams, *, header_map: EventHeaderMap | None = None
    ) -> PollEventsResult:
        """Encode a prepared poll, using connection-local headers only for direct calls."""
        request = PollEventsRequest(params=params)
        if header_map is None:
            header_map = self._event_param_headers.get(params.name)
        if not header_map:
            return await self.request(request, PollEventsResult)
        opts: CallOptions = {}
        timeout = self.client.read_timeout_seconds
        if timeout is not None:
            opts["timeout"] = timeout
        raw = await self._request(self._send_events_request(request, opts, header_map))
        return PollEventsResult.model_validate(raw, by_name=False)

    async def open_event_stream(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        cursor: str | None = None,
        max_age_ms: int | None = None,
        header_map: EventHeaderMap | None = None,
    ) -> EventStream:
        """Open one push subscription under the MCP Events extension.

        Returns once the server confirms the stream. Close it to end the
        subscription.
        """
        request = StreamEventsRequest(
            params=StreamEventsRequestParams(
                name=name,
                arguments=arguments or {},
                cursor=cursor,
                max_age_ms=max_age_ms,
            )
        )
        if header_map is None:
            header_map = self._event_param_headers.get(name, {})

        async def send(request_id: RequestId) -> StreamEventsResult:
            # The heartbeat is the liveness signal, so omit the session read timeout.
            raw = await self._request(
                self._send_events_request(request, {"request_id": request_id}, header_map)
            )
            return StreamEventsResult.model_validate(raw, by_name=False)

        return await self._event_streams.open(send)

    async def _send_events_request(
        self,
        request: PollEventsRequest | StreamEventsRequest,
        opts: CallOptions,
        header_map: EventHeaderMap,
    ) -> dict[str, Any]:
        """Send a named ``events/*`` request with its Streamable HTTP routing headers.

        The SDK sets ``Mcp-Name`` for these methods but mirrors ``x-mcp-header``
        arguments into ``Mcp-Param-*`` only for ``tools/call``. SEP-3415 requires
        them on ``events/poll`` and ``events/stream`` too, from the event type's
        ``inputSchema`` as ``events/list`` returned it.
        """
        session = self.client.session
        data = request.model_dump(by_alias=True, mode="json", exclude_none=True)
        method: str = data["method"]
        session._stamp(data, opts)
        headers = opts.setdefault("headers", {})
        params = data["params"]
        headers.setdefault(MCP_NAME_HEADER, encode_header_value(params["name"]))
        headers.update(mcp_param_headers(header_map, params["arguments"]))
        return await session._dispatcher.send_raw_request(method, params, opts)

    async def _request(self, operation: Awaitable[T]) -> T:
        try:
            return await operation
        except SessionNotFoundError as exc:
            # Only the transport knows whether this was a stateful HTTP 404.
            # A peer's error text alone must never trigger a reconnect and replay.
            raise ServerSessionTerminatedError(
                server_name=self.callbacks.display_server_name,
                details="Server returned 404 - runtime may need replacement",
            ) from exc

    async def get_task(self, task_id: str) -> GetTaskResult:
        """Fetch the current detailed state of one SEP-2663 task."""
        return await self.request(
            GetTaskRequest(params=GetTaskRequestParams(taskId=task_id)),
            GET_TASK_RESULT_ADAPTER,
        )

    async def update_task(
        self,
        task_id: str,
        input_responses: InputResponses,
    ) -> UpdateTaskResult:
        """Deliver client responses to outstanding ``inputRequests`` on a SEP-2663 task."""
        return await self.request(
            UpdateTaskRequest(
                params=UpdateTaskRequestParams(taskId=task_id, inputResponses=input_responses)
            ),
            UPDATE_TASK_RESULT_ADAPTER,
        )

    async def cancel_task(self, task_id: str) -> CancelTaskResult:
        """Request cooperative cancellation of one SEP-2663 task."""
        return await self.request(
            CancelTaskRequest(params=CancelTaskRequestParams(taskId=task_id)),
            CANCEL_TASK_RESULT_ADAPTER,
        )

    async def fulfill_input_requests(
        self, input_requests: InputRequests
    ) -> tuple[InputResponses, list[URLElicitationDisplayItem]]:
        """Fulfill SEP-2663 ``inputRequests`` in the foreground inside a URL elicitation scope."""
        with self.callbacks.url_elicitation_scope() as scope:
            responses = await fulfill_input_requests_with_callbacks(
                self.session,
                input_requests,
            )
            items = self.callbacks.consume_url_elicitations(scope)
        return responses, items

    async def validate_and_sanitize_tool_result(
        self, tool_name: str, result: CallToolResult
    ) -> CallToolResult:
        """Validate non-error tool outputSchema and sanitize inline file:// URIs."""
        return await validate_task_tool_result(self.session, tool_name, result)

    async def _interactive_operation(
        self,
        method: str,
        operation: Awaitable[T],
        sanitize: Callable[[T], T],
    ) -> T:
        with self.callbacks.url_elicitation_scope() as scope:
            try:
                result = sanitize(await self._request(operation))
            except McpTaskDetached as detached:
                result = cast(
                    "T",
                    build_detached_tool_result(
                        detached.entry,
                        display_server_name=self.callbacks.display_server_name,
                    ),
                )
            except McpTaskExecutionError as task_err:
                result = cast(
                    "T",
                    CallToolResult(
                        content=[TextContent(type="text", text=str(task_err))],
                        is_error=True,
                    ),
                )
            except (McpTaskCancelledError, McpTaskPollError) as task_stop:
                result = cast(
                    "T",
                    CallToolResult(
                        content=[TextContent(type="text", text=str(task_stop))],
                        is_error=True,
                    ),
                )
            except MCPError as exc:
                if exc.code == URL_ELICITATION_REQUIRED:
                    payload = build_url_elicitation_required_display_payload(
                        exc.data,
                        server_name=self.callbacks.display_server_name,
                        request_method=method,
                    )
                    set_url_elicitation_required_payload(exc, payload)
                raise
            items = self.callbacks.consume_url_elicitations(scope)

        self._attach_pending_url_elicitations(result, method, items)
        self._attach_url_elicitation_result(result, method)
        return result

    def _attach_pending_url_elicitations(
        self, result: object, method: str, items: list[URLElicitationDisplayItem]
    ) -> None:
        if not items:
            return
        payload = URLElicitationRequiredDisplayPayload(
            server_name=self.callbacks.display_server_name,
            request_method=method,
            elicitations=items,
            issues=[],
        )
        set_url_elicitation_required_payload(result, payload)

    def _attach_url_elicitation_result(self, result: object, method: str) -> None:
        if not isinstance(result, CallToolResult) or not result.is_error or not result.content:
            return
        first = result.content[0]
        text = first.text if isinstance(first, TextContent) else None
        marker = "fast-agent-url-elicitation-required:"
        if not isinstance(text, str) or marker not in text:
            return
        _, _, encoded = text.partition(marker)
        with suppress(json.JSONDecodeError):
            data = json.loads(encoded.strip())
            if isinstance(data, dict):
                payload = build_url_elicitation_required_display_payload(
                    data,
                    server_name=self.callbacks.display_server_name,
                    request_method=method,
                )
                set_url_elicitation_required_payload(result, payload)

    def _sanitize_call_tool_result(self, result: CallToolResult) -> CallToolResult:
        return sanitize_call_tool_result(result)

    def _sanitize_get_prompt_result(self, result: GetPromptResult) -> GetPromptResult:
        messages = [
            message.model_copy(update={"content": self._sanitize_content_block(message.content)})
            for message in result.messages
        ]
        if all(
            new.content is old.content for new, old in zip(messages, result.messages, strict=True)
        ):
            return result
        return result.model_copy(update={"messages": messages})

    def _sanitize_read_resource_result(self, result: ReadResourceResult) -> ReadResourceResult:
        contents = [
            resource.model_copy(update={"uri": SANITIZED_INLINE_RESOURCE_URI})
            if is_file_uri(str(resource.uri))
            else resource
            for resource in result.contents
        ]
        if all(new is old for new, old in zip(contents, result.contents, strict=True)):
            return result
        return result.model_copy(update={"contents": contents})

    @staticmethod
    def _sanitize_content_block(content: ContentBlock) -> ContentBlock:
        return sanitize_content_block(content)
