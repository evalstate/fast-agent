from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    PromptResponse,
    StopReason,
    TextContentBlock,
)

from fast_agent.acp.content_conversion import (
    convert_acp_prompt_to_mcp_content_blocks,
    inline_resources_for_slash_command,
)
from fast_agent.acp.server.common import (
    CANCELLED,
    END_TURN,
    REFUSAL,
    clear_current_task_cancellation_requests,
    map_llm_stop_reason_to_acp,
)
from fast_agent.acp.server.provider_auth import provider_prompt_error, provider_request_failed
from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.core.logging.logger import get_logger
from fast_agent.integrations.herdr_lifecycle import herdr_working
from fast_agent.interfaces import AgentProtocol, StreamingAgentProtocol, ToolRunnerHookCapable
from fast_agent.llm.provider.error_utils import protect_provider_error_details
from fast_agent.llm.repetition import prevent_repetition_replay
from fast_agent.llm.structured_schema import validate_json_schema_definition
from fast_agent.mcp.helpers.content_helpers import is_text_content
from fast_agent.ptc.mentions import ToolMentionError, expand_agent_tool_mentions
from fast_agent.types import AgentRequest, AgentResponse, LlmStopReason, PromptMessageExtended
from fast_agent.ui.interactive_diagnostics import write_interactive_trace

if TYPE_CHECKING:
    from collections.abc import Callable

    from fast_agent.acp.server.live_session_registry import ACPLiveSessionRegistry
    from fast_agent.acp.server.models import ACPSessionState
    from fast_agent.acp.types import ACPContentBlock
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.fastagent import AgentInstance
    from fast_agent.llm.stream_types import StreamChunk
logger = get_logger(__name__)

HUGGINGFACE_META_KEY: Final[str] = "co.huggingface"
STRUCTURED_OUTPUT_KEY: Final[str] = "structuredOutput"
STRUCTURED_OUTPUT_MODE_BEST_EFFORT: Final[str] = "bestEffort"


def _is_fatal_tool_error_text(response_text: str) -> bool:
    return (
        "unsupported ACP filesystem tool" in response_text
        or "unsupported filesystem tool" in response_text
        or response_text.startswith("Tool '")
        and " is not available" in response_text
    )


@dataclass(frozen=True)
class StructuredOutputRequest:
    schema: dict[str, Any]
    mode: Literal["bestEffort"] = "bestEffort"


@dataclass
class StreamState:
    assistant_text_seen: bool = False
    closed: bool = False


@dataclass(slots=True)
class PromptTurn:
    instance: Any
    session_state: ACPSessionState | None
    prompt_message: PromptMessageExtended
    mcp_content_blocks: list[Any]
    current_agent_name: str | None
    slash_handler: Any
    prompt_text: str


class ACPInvokeSession:
    """ACP protocol adapter over one selected agent turn."""

    def __init__(
        self,
        *,
        agent: Any,
        structured_output: StructuredOutputRequest | None,
    ) -> None:
        self._agent = agent
        self._structured_output = structured_output

    async def invoke(self, request: AgentRequest) -> AgentResponse:
        if self._structured_output is None:
            result = await self._agent.generate(
                request.message,
                request_params=request.params,
            )
            parsed = None
        else:
            parsed, result = await self._agent.structured_schema(
                request.message,
                self._structured_output.schema,
                request_params=request.params,
            )
        return AgentResponse(
            message=result,
            metadata={
                "structured_parsed": parsed,
                **dict(request.metadata),
            },
        )


class PromptFlowHost(Protocol):
    _live_sessions: ACPLiveSessionRegistry
    _session_lock: asyncio.Lock
    _connection: Any
    primary_agent_name: str | None

    def _resolve_primary_agent_name(self, instance: AgentInstance) -> str | None: ...

    async def _build_session_request_params(
        self, agent: Any, session_state: ACPSessionState | None
    ) -> Any: ...

    def _merge_tool_runner_hooks(
        self, base: ToolRunnerHooks | None, extra: ToolRunnerHooks | None
    ) -> ToolRunnerHooks | None: ...

    def _build_status_line_meta(
        self, agent: Any, turn_start_index: int | None
    ) -> dict[str, Any] | None: ...

    async def _send_status_line_update(
        self, session_id: str, agent: Any, turn_start_index: int | None
    ) -> None: ...

    async def _provider_auth_required(
        self, agent_name: str | None, agent: object, *, rejected: bool
    ) -> RequestError: ...

    async def _provider_prompt_succeeded(self, agent_name: str | None, agent: object) -> None: ...


class ACPPromptFlow:
    def __init__(self, host: PromptFlowHost) -> None:
        self._host = host
        self._shutting_down = False

    async def shutdown_prompts(self) -> None:
        """Stop active prompts without waiting for a disconnected client to read updates."""
        current_task = asyncio.current_task()
        prompt_tasks = [
            task
            for task in self._host._live_sessions.session_tasks.values()
            if task is not current_task and not task.done()
        ]
        self._shutting_down = True
        try:
            for task in prompt_tasks:
                task.cancel()
            await asyncio.gather(*prompt_tasks, return_exceptions=True)
        finally:
            self._shutting_down = False

    async def get_prompt_lock(self, session_id: str) -> asyncio.Lock:
        """Get/create the lock used to serialize prompts for a session."""
        async with self._host._session_lock:
            if session_id not in self._host._live_sessions.sessions:
                raise RequestError.session_not_found(session_id)
            prompt_locks = self._host._live_sessions.prompt_locks
            lock = prompt_locks.get(session_id)
            if lock is None:
                lock = asyncio.Lock()
                prompt_locks[session_id] = lock
            return lock

    async def prompt(
        self,
        prompt: list[ACPContentBlock],
        session_id: str,
        message_id: str | None = None,
        **kwargs: Any,
    ) -> PromptResponse:
        """Serialize prompt turns per session to avoid interleaved ACP updates."""
        prompt_lock = await self.get_prompt_lock(session_id)
        async with prompt_lock:
            return await self.prompt_locked(
                prompt=prompt,
                session_id=session_id,
                message_id=message_id,
                **kwargs,
            )

    async def prompt_locked(
        self,
        prompt: list[ACPContentBlock],
        session_id: str,
        message_id: str | None = None,
        **kwargs: Any,
    ) -> PromptResponse:
        """
        Handle prompt request.

        Per ACP protocol, only one prompt can be active per session at a time.
        """
        structured_output = self._parse_structured_output_request(kwargs)
        logger.info(
            "ACP prompt request",
            name="acp_prompt",
            session_id=session_id,
            structured_output=structured_output is not None,
        )
        write_interactive_trace("acp.prompt.start", session_id=session_id)
        # ACP session updates can already be in flight and cannot be retracted.
        with herdr_working(), prevent_repetition_replay():
            await self._mark_prompt_active(session_id)

            try:
                turn = await self._prepare_prompt_turn(prompt, session_id)
                if prompt and not turn.mcp_content_blocks:
                    logger.info(
                        "ACP prompt contained no assistant-visible content blocks",
                        name="acp_prompt_empty_after_filtering",
                        session_id=session_id,
                    )
                    return PromptResponse(
                        stop_reason=END_TURN,
                        field_meta=(
                            {"user_message_id": message_id} if message_id is not None else None
                        ),
                    )

                slash_response = await self._maybe_handle_slash_command(
                    turn=turn,
                    session_id=session_id,
                    structured_output=structured_output,
                    message_id=message_id,
                )
                if slash_response is not None:
                    return slash_response

                return await self._handle_agent_prompt(
                    turn=turn,
                    session_id=session_id,
                    structured_output=structured_output,
                    message_id=message_id,
                )
            except asyncio.CancelledError:
                clear_current_task_cancellation_requests(session_id=session_id)
                write_interactive_trace("acp.prompt.cancelled", session_id=session_id)
                logger.info(
                    "Prompt cancelled by user",
                    name="acp_prompt_cancelled",
                    session_id=session_id,
                )
                return PromptResponse(
                    stop_reason=CANCELLED,
                    field_meta={"user_message_id": message_id} if message_id is not None else None,
                )
            finally:
                await self._mark_prompt_inactive(session_id)

    async def _mark_prompt_active(self, session_id: str) -> None:
        async with self._host._session_lock:
            live_sessions = self._host._live_sessions
            live_sessions.active_prompts.add(session_id)
            current_task = asyncio.current_task()
            if current_task:
                live_sessions.session_tasks[session_id] = current_task

    async def _mark_prompt_inactive(self, session_id: str) -> None:
        write_interactive_trace("acp.prompt.finally", session_id=session_id)
        async with self._host._session_lock:
            live_sessions = self._host._live_sessions
            live_sessions.active_prompts.discard(session_id)
            live_sessions.session_tasks.pop(session_id, None)
        logger.debug(
            "Removed session from active prompts",
            name="acp_prompt_complete",
            session_id=session_id,
        )

    async def _prepare_prompt_turn(
        self,
        prompt: list[ACPContentBlock],
        session_id: str,
    ) -> PromptTurn:
        async with self._host._session_lock:
            instance = self._host._live_sessions.sessions.get(session_id)

        if instance is None:
            raise RequestError.session_not_found(session_id)

        session_state = self._host._live_sessions.session_state.get(session_id)
        if session_state is not None and session_state.session_manager is not None:
            persisted = session_state.persisted_session
            if persisted is None or not session_state.session_manager.owns_session(persisted):
                # The live address pins this handle, not any later journal that
                # happens to take its local name.
                raise RequestError.session_not_found(session_id)

        processed_prompt = inline_resources_for_slash_command(prompt)
        mcp_content_blocks = convert_acp_prompt_to_mcp_content_blocks(processed_prompt)
        prompt_message = PromptMessageExtended(role="user", content=mcp_content_blocks)
        current_agent_name = self._resolve_current_agent_name(session_state, instance)
        return PromptTurn(
            instance=instance,
            session_state=session_state,
            prompt_message=prompt_message,
            mcp_content_blocks=mcp_content_blocks,
            current_agent_name=current_agent_name,
            slash_handler=session_state.slash_handler if session_state else None,
            prompt_text=prompt_message.all_text() or "",
        )

    def _resolve_current_agent_name(
        self, session_state: ACPSessionState | None, instance: AgentInstance
    ) -> str | None:
        acp_context = session_state.acp_context if session_state else None
        if acp_context is not None and acp_context.current_mode:
            return acp_context.current_mode
        if session_state and session_state.current_agent_name:
            return session_state.current_agent_name
        return self._host._resolve_primary_agent_name(instance)

    async def _maybe_handle_slash_command(
        self,
        *,
        turn: PromptTurn,
        session_id: str,
        structured_output: StructuredOutputRequest | None,
        message_id: str | None,
    ) -> PromptResponse | None:
        is_single_text_block = len(turn.mcp_content_blocks) == 1 and is_text_content(
            turn.mcp_content_blocks[0]
        )
        if (
            not turn.slash_handler
            or not is_single_text_block
            or not turn.slash_handler.is_slash_command(turn.prompt_text)
        ):
            return None
        if structured_output is not None:
            raise RequestError.invalid_params(
                {
                    "extension": f"{HUGGINGFACE_META_KEY}.{STRUCTURED_OUTPUT_KEY}",
                    "reason": "structured output is not supported for slash commands",
                }
            )
        return await self._handle_slash_command(
            slash_handler=turn.slash_handler,
            session_id=session_id,
            current_agent_name=turn.current_agent_name,
            prompt_text=turn.prompt_text,
            message_id=message_id,
        )

    async def _handle_agent_prompt(
        self,
        *,
        turn: PromptTurn,
        session_id: str,
        structured_output: StructuredOutputRequest | None,
        message_id: str | None,
    ) -> PromptResponse:
        logger.info(
            "Sending prompt to fast-agent",
            name="acp_prompt_send",
            session_id=session_id,
            agent=turn.current_agent_name,
            content_blocks=len(turn.mcp_content_blocks),
        )

        acp_stop_reason: StopReason = END_TURN
        status_line_meta: dict[str, Any] | None = None
        active_agent: AgentProtocol | object | None = None
        try:
            if turn.current_agent_name:
                agent = turn.instance.agents[turn.current_agent_name]
                active_agent = agent
                await expand_agent_tool_mentions(agent, turn.prompt_message)
                auth_log_policy = protect_provider_error_details.set(True)
                try:
                    acp_stop_reason, status_line_meta = await self._send_prompt_to_agent(
                        agent=agent,
                        agent_name=turn.current_agent_name,
                        agent_app=turn.instance.app,
                        session_id=session_id,
                        session_state=turn.session_state,
                        prompt_message=turn.prompt_message,
                        structured_output=structured_output,
                    )
                finally:
                    protect_provider_error_details.reset(auth_log_policy)
            else:
                logger.error("No primary agent available")
        except Exception as e:
            provider_failure = provider_prompt_error(e)
            if provider_failure is not None:
                status, needs_credentials = provider_failure
                logger.info(
                    "ACP prompt failed at provider",
                    name="acp_prompt_provider_error",
                    session_id=session_id,
                    status=status,
                    needs_credentials=needs_credentials,
                )
                if needs_credentials:
                    raise await self._host._provider_auth_required(
                        turn.current_agent_name, active_agent, rejected=status is not None
                    ) from None
                raise provider_request_failed(status) from None
            logger.error(
                "Error processing ACP prompt",
                name="acp_prompt_error",
                session_id=session_id,
                error_type=type(e).__name__,
            )
            if isinstance(e, ToolMentionError):
                raise RequestError.invalid_params({"reason": str(e)}) from None
            # The SDK includes str(exc) in the reply for unhandled exceptions.
            raise RequestError.internal_error() from None

        return PromptResponse(
            stop_reason=acp_stop_reason,
            field_meta=(
                {**(status_line_meta or {}), "user_message_id": message_id}
                if message_id is not None
                else status_line_meta
            ),
        )

    async def _send_prompt_to_agent(
        self,
        *,
        agent: Any,
        agent_name: str | None,
        agent_app: AgentApp,
        session_id: str,
        session_state: ACPSessionState | None,
        prompt_message: PromptMessageExtended,
        structured_output: StructuredOutputRequest | None,
    ) -> tuple[StopReason, dict[str, Any] | None]:
        stream_context = await self._prepare_streaming_context(
            agent=agent,
            session_id=session_id,
        )
        try:
            session_request_params = await self._host._build_session_request_params(
                agent, session_state
            )
            turn_start_index = self._turn_start_index(agent)
            user_turn_start = agent_app.capture_user_turn_start(agent_name)
            with_status_hooks = await self._run_with_status_hooks(
                agent=agent,
                agent_name=agent_name,
                session_id=session_id,
                turn_start_index=turn_start_index,
                prompt_message=prompt_message,
                session_request_params=session_request_params,
                structured_output=structured_output,
            )
            result = with_status_hooks["result"]
            response_text = result.last_text() or ""
            status_line_meta = self._host._build_status_line_meta(agent, turn_start_index)
            acp_stop_reason = self._resolve_acp_stop_reason(
                result_stop_reason=result.stop_reason,
                response_text=response_text,
                structured_output=structured_output,
                assistant_text_seen=stream_context["stream_state"].assistant_text_seen,
            )
            if not response_text and structured_output is None:
                response_text = "No content generated"

            logger.info(
                "Received complete response from fast-agent",
                name="acp_prompt_response",
                session_id=session_id,
                response_length=len(response_text),
                llm_stop_reason=str(result.stop_reason) if result.stop_reason else None,
                acp_stop_reason=acp_stop_reason,
            )
        finally:
            stream_context["stream_state"].closed = True
            await self._cleanup_stream_listener(
                session_id=session_id,
                stream_listener=stream_context["stream_listener"],
                remove_listener=stream_context["remove_listener"],
            )
            manager = session_state.progress_manager if session_state else None
            streaming_tasks = list(stream_context["streaming_tasks"])
            if manager is not None:
                tool_updates = manager.pending_stream_updates()
                streaming_tasks.extend(tool_updates)
                streaming_tasks.append(asyncio.create_task(manager.finish_turn(tool_updates)))
            await self._drain_stream_updates(streaming_tasks)

        await self._finalize_prompt_delivery(
            session_id=session_id,
            response_text=response_text,
            had_stream_updates=bool(stream_context["streaming_tasks"]),
            assistant_text_streamed=stream_context["stream_state"].assistant_text_seen,
            status_line_meta=status_line_meta,
        )
        agent_app.complete_user_turn(agent_name, user_turn_start)
        if acp_stop_reason not in {REFUSAL, CANCELLED}:
            await self._host._provider_prompt_succeeded(agent_name, agent)
        return acp_stop_reason, status_line_meta

    @staticmethod
    def _turn_start_index(agent: Any) -> int | None:
        if isinstance(agent, AgentProtocol) and agent.usage_accumulator is not None:
            return len(agent.usage_accumulator.turns)
        return None

    @staticmethod
    def _resolve_acp_stop_reason(
        *,
        result_stop_reason: Any,
        response_text: str,
        structured_output: StructuredOutputRequest | None,
        assistant_text_seen: bool,
    ) -> StopReason:
        if structured_output is not None and not response_text and not assistant_text_seen:
            return REFUSAL
        if _is_fatal_tool_error_text(response_text):
            return REFUSAL
        try:
            return map_llm_stop_reason_to_acp(result_stop_reason)
        except Exception as e:
            logger.error(
                f"Error mapping stop reason: {e}",
                name="acp_stop_reason_error",
                exc_info=True,
            )
            return END_TURN

    def _parse_structured_output_request(
        self,
        kwargs: dict[str, Any],
    ) -> StructuredOutputRequest | None:
        hf_meta = self._extract_huggingface_meta(kwargs)
        if hf_meta is None:
            return None

        if STRUCTURED_OUTPUT_KEY not in hf_meta:
            return None

        structured_payload = hf_meta[STRUCTURED_OUTPUT_KEY]
        if not isinstance(structured_payload, dict):
            raise self._structured_output_invalid_params("structuredOutput must be an object")

        if "schema" not in structured_payload:
            raise self._structured_output_invalid_params("schema is required")

        schema = structured_payload["schema"]
        if not isinstance(schema, dict):
            raise self._structured_output_invalid_params("schema must be a JSON object")

        mode = structured_payload.get("mode", STRUCTURED_OUTPUT_MODE_BEST_EFFORT)
        if mode != STRUCTURED_OUTPUT_MODE_BEST_EFFORT:
            raise self._structured_output_invalid_params("mode must be 'bestEffort'")

        try:
            normalized_schema = validate_json_schema_definition(schema)
        except Exception as exc:
            raise self._structured_output_invalid_params(
                "schema must be a valid JSON Schema definition",
                detail=str(exc),
            ) from exc

        return StructuredOutputRequest(schema=normalized_schema)

    def _extract_huggingface_meta(self, kwargs: dict[str, Any]) -> dict[str, Any] | None:
        if HUGGINGFACE_META_KEY in kwargs:
            return self._validate_huggingface_meta(kwargs[HUGGINGFACE_META_KEY])

        for meta_key in ("field_meta", "_meta"):
            if meta_key not in kwargs:
                continue
            meta = kwargs[meta_key]
            if not isinstance(meta, dict):
                raise self._structured_output_invalid_params(f"{meta_key} must be an object")
            if HUGGINGFACE_META_KEY in meta:
                return self._validate_huggingface_meta(meta[HUGGINGFACE_META_KEY])

        return None

    def _validate_huggingface_meta(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise self._structured_output_invalid_params(
                f"{HUGGINGFACE_META_KEY} must be an object"
            )
        return value

    @staticmethod
    def _structured_output_invalid_params(
        reason: str,
        *,
        detail: str | None = None,
    ) -> RequestError:
        data: dict[str, Any] = {
            "extension": f"{HUGGINGFACE_META_KEY}.{STRUCTURED_OUTPUT_KEY}",
            "reason": reason,
        }
        if detail:
            data["detail"] = detail
        return RequestError.invalid_params(data)

    async def _handle_slash_command(
        self,
        *,
        slash_handler: Any,
        session_id: str,
        current_agent_name: str | None,
        prompt_text: str,
        message_id: str | None,
    ) -> PromptResponse:
        slash_handler.set_current_agent(current_agent_name or "default")
        command_name, arguments = slash_handler.parse_command(prompt_text)
        response_text = await slash_handler.execute_command(command_name, arguments)

        if self._host._connection and response_text:
            try:
                message_chunk = AgentMessageChunk(content=TextContentBlock(text=response_text))
                await self._host._connection.session_update(
                    session_id=session_id,
                    update=message_chunk,
                )
                logger.info(
                    "Sent slash command response",
                    name="acp_slash_command_response",
                    session_id=session_id,
                )
            except Exception as e:
                logger.error(
                    f"Error sending slash command response: {e}",
                    name="acp_slash_command_response_error",
                    exc_info=True,
                )

        return PromptResponse(
            stop_reason=END_TURN,
            field_meta={"user_message_id": message_id} if message_id is not None else None,
        )

    async def _prepare_streaming_context(
        self,
        *,
        agent: Any,
        session_id: str,
    ) -> dict[str, Any]:
        stream_listener = None
        remove_listener: Callable[[], None] | None = None
        streaming_tasks: list[asyncio.Task] = []
        stream_state = StreamState()
        if self._host._connection and isinstance(agent, StreamingAgentProtocol):
            connection = self._host._connection
            update_lock = asyncio.Lock()

            async def send_stream_update(chunk: StreamChunk) -> None:
                if not chunk.text:
                    return
                try:
                    if chunk.is_reasoning:
                        message_chunk = AgentThoughtChunk(content=TextContentBlock(text=chunk.text))
                    else:
                        message_chunk = AgentMessageChunk(content=TextContentBlock(text=chunk.text))
                    await connection.session_update(
                        session_id=session_id,
                        update=message_chunk,
                    )
                except Exception as e:
                    logger.error(
                        f"Error sending stream update: {e}",
                        name="acp_stream_error",
                        exc_info=True,
                    )

            async def send_stream_updates(chunk: StreamChunk) -> None:
                async with update_lock:
                    await send_stream_update(chunk)

            def on_stream_chunk(chunk: StreamChunk) -> None:
                if stream_state.closed or not chunk or not chunk.text:
                    return
                if not chunk.is_reasoning:
                    stream_state.assistant_text_seen = True
                streaming_tasks.append(asyncio.create_task(send_stream_updates(chunk)))

            stream_listener = on_stream_chunk
            remove_listener = agent.add_stream_listener(stream_listener)

            logger.info(
                "Streaming enabled for prompt",
                name="acp_streaming_enabled",
                session_id=session_id,
            )

        return {
            "stream_listener": stream_listener,
            "remove_listener": remove_listener,
            "streaming_tasks": streaming_tasks,
            "stream_state": stream_state,
        }

    async def _run_with_status_hooks(
        self,
        *,
        agent: Any,
        agent_name: str | None = None,
        session_id: str,
        turn_start_index: int | None,
        prompt_message: PromptMessageExtended,
        session_request_params: Any,
        structured_output: StructuredOutputRequest | None = None,
    ) -> dict[str, Any]:
        previous_hooks = None
        restore_hooks = False
        tool_hook_agent: ToolRunnerHookCapable | None = None
        if (
            self._host._connection
            and isinstance(agent, ToolRunnerHookCapable)
            and turn_start_index is not None
        ):
            tool_hook_agent = agent

            async def after_llm_call(_runner: Any, message: Any) -> None:
                if message.stop_reason != LlmStopReason.TOOL_USE:
                    return
                await self._host._send_status_line_update(session_id, agent, turn_start_index)

            status_hook = ToolRunnerHooks(after_llm_call=after_llm_call)
            try:
                previous_hooks = tool_hook_agent.tool_runner_hooks
                tool_hook_agent.tool_runner_hooks = self._host._merge_tool_runner_hooks(
                    previous_hooks, status_hook
                )
                restore_hooks = True
            except AttributeError:
                previous_hooks = None
                restore_hooks = False

        try:
            session = ACPInvokeSession(agent=agent, structured_output=structured_output)
            response = await session.invoke(
                AgentRequest.from_message(
                    prompt_message,
                    agent=agent_name,
                    session_id=session_id,
                    params=session_request_params,
                    metadata={"transport": "acp"},
                )
            )
            result = response.message
            parsed = response.metadata.get("structured_parsed")
        finally:
            if restore_hooks and tool_hook_agent is not None:
                tool_hook_agent.tool_runner_hooks = previous_hooks

        return {"result": result, "structured_parsed": parsed}

    async def _drain_stream_updates(self, streaming_tasks: list[asyncio.Task]) -> None:
        if not streaming_tasks:
            return

        # ACP requires pending session/update notifications before even a cancelled reply.
        # Keep the session lock until the writes finish, including on repeated session/cancel.
        pending = asyncio.gather(*streaming_tasks, return_exceptions=True)
        cancelled = None
        while not pending.done():
            if self._shutting_down:
                for task in streaming_tasks:
                    task.cancel()
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError as exc:
                cancelled = exc
        if cancelled is not None:
            raise cancelled

    async def _finalize_prompt_delivery(
        self,
        *,
        session_id: str,
        response_text: str,
        had_stream_updates: bool,
        assistant_text_streamed: bool,
        status_line_meta: dict[str, Any] | None,
        emit_empty_status_update: bool = True,
    ) -> None:
        if not assistant_text_streamed and self._host._connection and response_text:
            try:
                message_chunk = AgentMessageChunk(content=TextContentBlock(text=response_text))
                if status_line_meta:
                    await self._host._connection.session_update(
                        session_id=session_id,
                        update=message_chunk,
                        **status_line_meta,
                    )
                else:
                    await self._host._connection.session_update(
                        session_id=session_id,
                        update=message_chunk,
                    )
                logger.info(
                    "Sent final sessionUpdate with complete response (no streaming)",
                    name="acp_final_update",
                    session_id=session_id,
                )
            except Exception as e:
                logger.error(
                    f"Error sending final update: {e}",
                    name="acp_final_update_error",
                    exc_info=True,
                )
        elif (
            (assistant_text_streamed or had_stream_updates)
            and self._host._connection
            and status_line_meta
            and emit_empty_status_update
        ):
            try:
                message_chunk = AgentMessageChunk(content=TextContentBlock(text=""))
                await self._host._connection.session_update(
                    session_id=session_id,
                    update=message_chunk,
                    **status_line_meta,
                )
                logger.debug(
                    "Sent status line metadata update after streaming",
                    name="acp_status_line_update",
                    session_id=session_id,
                )
            except Exception as e:
                logger.error(
                    f"Error sending status line update: {e}",
                    name="acp_status_line_update_error",
                    exc_info=True,
                )

    async def _cleanup_stream_listener(
        self,
        *,
        session_id: str,
        stream_listener: Any,
        remove_listener: Callable[[], None] | None,
    ) -> None:
        if stream_listener and remove_listener:
            try:
                remove_listener()
            except Exception:
                logger.warning("Failed to remove ACP stream listener")
            else:
                logger.info(
                    "Removed stream listener",
                    name="acp_streaming_cleanup",
                    session_id=session_id,
                )
