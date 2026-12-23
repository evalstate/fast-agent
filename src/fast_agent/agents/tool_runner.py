from __future__ import annotations

import asyncio
from contextlib import AbstractAsyncContextManager, AbstractContextManager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Protocol,
    cast,
)

from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ContentBlock,
    ListToolsResult,
    TextContent,
)

import fast_agent.trace as trace
from fast_agent.constants import (
    DEFAULT_MAX_ITERATIONS,
    FAST_AGENT_ERROR_CHANNEL,
    FAST_AGENT_PENDING_MEDIA_ATTACHMENTS,
    FAST_AGENT_SYNTHETIC_FINAL_CHANNEL,
    FAST_AGENT_TIMING,
    FAST_AGENT_TOOL_LOOP_MESSAGE,
    FAST_AGENT_TOOL_MEDIA_MESSAGE,
    FAST_AGENT_USAGE,
)
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.queued_input import report_background_wake_delivery, take_queued_messages
from fast_agent.hooks.hook_context import NestedToolMessage
from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.interfaces import (
    BackgroundWakeCapable,
    MessageHistoryAgentProtocol,
    TurnCancellationStateCapable,
)
from fast_agent.llm.request_params import tool_result_mode_is_passthrough
from fast_agent.mcp.definition_tags import (
    PreparedToolTagContext,
    reset_active_prepared_tool_tags,
    set_active_prepared_tool_tags,
)
from fast_agent.mcp.helpers.content_helpers import text_content
from fast_agent.trace.runtime import copy_for_inference, current_staging, exclude_tool_errors
from fast_agent.types import PromptMessageExtended, RequestParams
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from mcp import Tool

    from fast_agent.hooks.hook_context import HookAgentProtocol
    from fast_agent.ptc.runtime import ToolDispatcher


class _AgentConfig(Protocol):
    use_history: bool


class _ToolLoopAgent(MessageHistoryAgentProtocol, Protocol):
    config: _AgentConfig
    _history_commit_count: int

    async def _tool_runner_llm_step(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> PromptMessageExtended: ...

    async def run_tools(
        self,
        request: PromptMessageExtended,
        request_params: RequestParams | None = None,
    ) -> PromptMessageExtended: ...

    async def list_tools(self) -> ListToolsResult: ...

    def should_finalize_deferred_structured_turn(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None,
        tools: list[Tool] | None,
        assistant_message: PromptMessageExtended,
    ) -> bool: ...

    def should_suppress_tools_for_structured_turn(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None,
        tools: list[Tool] | None,
    ) -> bool: ...


_logger = get_logger(__name__)

_active_runner: ContextVar[ToolRunner | None] = ContextVar("active_tool_runner", default=None)


def active_tool_runner(agent: object) -> ToolRunner | None:
    """Only inherit hooks from this agent's own tool step, not a parent agent's."""
    runner = _active_runner.get()
    return runner if runner is not None and runner.agent is agent else None


_HOOK_STATUS_BUCKET_BEFORE_LLM_CALL = "before_llm_call"
_HOOK_STATUS_BUCKET_AFTER_LLM_CALL = "after_llm_call"
_HOOK_STATUS_BUCKET_BEFORE_TOOL_CALL = "before_tool_call"
_HOOK_STATUS_BUCKET_AFTER_TOOL_RESULTS = "after_tool_results"
_HOOK_STATUS_BUCKET_AFTER_TURN_COMPLETE = "after_turn_complete"


def _tool_loop_message(message: PromptMessageExtended) -> PromptMessageExtended:
    """Mark a message added inside the tool loop so history never reads it as a new turn."""
    marker = [TextContent(type="text", text="Tool loop message")]
    return message.model_copy(
        update={"channels": {**(message.channels or {}), FAST_AGENT_TOOL_LOOP_MESSAGE: marker}}
    )


HistoryRollbackStatus = Literal[
    "history_disabled",
    "history_empty",
    "appended_completed_tool_result",
    "appended_interrupted_tool_result",
    "history_unchanged",
]


@dataclass(frozen=True)
class HistoryRollbackState:
    """Summary of how history was handled after an interrupted tool loop."""

    status: HistoryRollbackStatus
    history_before: int
    history_after: int
    removed_messages: int


@dataclass(frozen=True)
class ToolRunnerHooks:
    """
    Optional hook points for customizing the tool loop.

    These hooks are intentionally low-level and mutation-friendly: they can
    inspect and modify the agent history (via agent.load_message_history),
    tweak request params, or append extra messages via the runner.

    Hook points:
    - before_llm_call: Called before each LLM call with the messages to send
    - after_llm_call: Called after each LLM response is received
    - before_tool_call: Called before tools are executed
    - after_tool_call: Called after tool results are received
    - after_turn_complete: Called once after the entire turn completes (when stop_reason != TOOL_USE)
    """

    before_llm_call: (
        Callable[["ToolRunner", list[PromptMessageExtended]], Awaitable[None]] | None
    ) = None
    after_llm_call: Callable[["ToolRunner", PromptMessageExtended], Awaitable[None]] | None = None
    before_tool_call: Callable[["ToolRunner", PromptMessageExtended], Awaitable[None]] | None = None
    after_tool_call: Callable[["ToolRunner", PromptMessageExtended], Awaitable[None]] | None = None
    after_turn_complete: Callable[["ToolRunner", PromptMessageExtended], Awaitable[None]] | None = (
        None
    )


class ToolRunner:
    """
    Async-iterable tool runner.

    Yields assistant messages (LLM responses). If the response requests tools,
    a tool response is prepared and sent on the next iteration.
    """

    def __init__(
        self,
        *,
        agent: _ToolLoopAgent,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        refresh_tools: bool = False,
        hooks: ToolRunnerHooks | None = None,
        prepared_tool_tags: Mapping[str, PreparedToolTagContext] | None = None,
    ) -> None:
        """``refresh_tools`` lists the agent's tools again before each follow-up LLM call;
        it is implied when ``tools`` is None. Tools a caller supplies are otherwise kept."""
        self._agent = agent
        self._delta_messages: list[PromptMessageExtended] = list(messages)
        self._turn_messages: list[PromptMessageExtended] = list(messages)
        self._request_params = request_params
        self._tools = tools
        self._last_llm_tools: list[Tool] | None = None
        # Immutable sidecar of prepared definition tags for the advertised tool list.
        # Empty MappingProxyType means "model turn with no tag claims" (never invent live tags).
        self._prepared_tool_tags: Mapping[str, PreparedToolTagContext] = (
            MappingProxyType(dict(prepared_tool_tags))
            if prepared_tool_tags is not None
            else MappingProxyType({})
        )
        self._listed_tools_for_step = prepared_tool_tags is not None
        # A slash command or tool may connect or disconnect tool sources mid-turn.
        self._refresh_tools = refresh_tools or tools is None
        self._hooks = hooks or ToolRunnerHooks()
        self._nested_hook_lock = asyncio.Lock()

        self._iteration = 0
        self._done = False
        self._last_message: PromptMessageExtended | None = None

        self._pending_tool_request: PromptMessageExtended | None = None
        self._pending_tool_response: PromptMessageExtended | None = None
        self._staged_terminal_response: PromptMessageExtended | None = None
        self._pending_input_messages: list[PromptMessageExtended] = []
        self._deferred_structured_finalization_started = False

    def _defer_hook_status_messages(self, bucket: str) -> AbstractContextManager[None]:
        # TODO: Replace this post-hook flush boundary with a first-class
        # streaming/display event path once hook output participates in the
        # live renderer instead of the status-line fallback.
        from fast_agent.agents.llm_agent import LlmAgent

        if isinstance(self._agent, LlmAgent):
            return self._agent.defer_hook_status_messages(bucket)
        return nullcontext()

    def _flush_deferred_hook_status_messages(self, bucket: str | None = None) -> None:
        from fast_agent.agents.llm_agent import LlmAgent

        if isinstance(self._agent, LlmAgent):
            self._agent.flush_deferred_hook_status_messages(bucket)

    def _clear_deferred_hook_status_messages(self, bucket: str | None = None) -> None:
        from fast_agent.agents.llm_agent import LlmAgent

        if isinstance(self._agent, LlmAgent):
            self._agent.clear_deferred_hook_status_messages(bucket)

    def __aiter__(self) -> "ToolRunner":
        return self

    async def __anext__(self) -> PromptMessageExtended:
        staged = await self._prepare_next_llm_step()
        if staged is not None:
            return staged

        self._maybe_fold_managed_process_poll_history()
        await self._maybe_auto_compact_before_followup_llm()
        await self._ensure_tools_ready()
        # Only consume input on a continuation, after all tool results have been
        # staged. Never insert user messages between tool calls and their results.
        queued_messages = take_queued_messages(self._agent) if self._iteration > 0 else []
        for text in queued_messages:
            self._append_input_message(text)

        # Draining into an existing turn doesn't spend a wake turn.
        if isinstance(self._agent, BackgroundWakeCapable):
            wake = self._agent.background_wake
            if any(not is_hc_message(text) for text in queued_messages):
                wake.reset_wake_budget()
            await wake.start_configured()
            for wake_message in wake.take_wake_messages():
                self._append_input_message(wake_message)
                report_background_wake_delivery(self._agent, wake_message)

        await self._run_before_llm_hook()
        assistant_message = await self._call_llm()
        await self._run_after_llm_hook(assistant_message)
        self._apply_assistant_message_state(assistant_message)

        return assistant_message

    def _append_input_message(self, message: str | PromptMessageExtended) -> None:
        self.append_messages(message)
        message = self._delta_messages[-1]
        self._turn_messages.append(message)
        self._pending_input_messages.append(message)

    async def _prepare_next_llm_step(self) -> PromptMessageExtended | None:
        staged = self._consume_staged_terminal_response()
        if staged is not None:
            return staged

        if self._done:
            raise StopAsyncIteration

        await self._ensure_tool_response_staged()

        staged = self._consume_staged_terminal_response()
        if staged is not None:
            return staged

        if self._done:
            raise StopAsyncIteration
        return None

    async def _run_before_llm_hook(self) -> None:
        if self._hooks.before_llm_call is None:
            return
        try:
            with self._defer_hook_status_messages(_HOOK_STATUS_BUCKET_BEFORE_LLM_CALL):
                await self._hooks.before_llm_call(self, self._delta_messages)
        finally:
            self._flush_deferred_hook_status_messages(_HOOK_STATUS_BUCKET_BEFORE_LLM_CALL)

    def _tools_for_next_llm_call(self) -> list[Tool] | None:
        if self._agent.should_suppress_tools_for_structured_turn(
            self._delta_messages,
            self._request_params,
            self._tools,
        ):
            return []
        return self._tools

    async def _call_llm(self) -> PromptMessageExtended:
        commit_count = self._agent._history_commit_count
        try:
            tools = self._tools_for_next_llm_call()
            assistant_message = await self._agent._tool_runner_llm_step(
                self._delta_messages,
                request_params=self._request_params,
                tools=tools,
            )
            self._last_llm_tools = tools
        finally:
            # Rendering can fail or be cancelled after the LLM step commits history.
            # Those inputs (including any tool response) already belong to history,
            # even if the step never returns.
            if self._agent._history_commit_count != commit_count:
                self._pending_input_messages.clear()
                self._pending_tool_response = None
        self._pending_input_messages.clear()
        self._last_message = assistant_message
        self._turn_messages.append(assistant_message)
        return assistant_message

    async def _run_after_llm_hook(self, assistant_message: PromptMessageExtended) -> None:
        if self._hooks.after_llm_call is None:
            return

        bucket = self._after_llm_hook_bucket(assistant_message)
        try:
            with self._defer_hook_status_messages(bucket):
                await self._hooks.after_llm_call(self, assistant_message)
        except Exception:
            self._handle_after_llm_hook_error(bucket, assistant_message)
            raise
        if assistant_message.stop_reason != LlmStopReason.TOOL_USE:
            self._flush_deferred_hook_status_messages(bucket)

    @staticmethod
    def _after_llm_hook_bucket(assistant_message: PromptMessageExtended) -> str:
        if assistant_message.stop_reason == LlmStopReason.TOOL_USE:
            return _HOOK_STATUS_BUCKET_AFTER_TOOL_RESULTS
        return _HOOK_STATUS_BUCKET_AFTER_LLM_CALL

    def _handle_after_llm_hook_error(
        self,
        bucket: str,
        assistant_message: PromptMessageExtended,
    ) -> None:
        if assistant_message.stop_reason == LlmStopReason.TOOL_USE:
            self._clear_deferred_hook_status_messages(bucket)
            return
        self._flush_deferred_hook_status_messages(bucket)

    def _apply_assistant_message_state(self, assistant_message: PromptMessageExtended) -> None:
        if assistant_message.stop_reason == LlmStopReason.TOOL_USE:
            self._pending_tool_request = assistant_message
            self._pending_tool_response = None
            return
        if assistant_message.stop_reason == LlmStopReason.CONTINUE:
            if self._advance_iteration():
                # History already contains this assistant response. Without history,
                # retain it locally; never manufacture a user prompt/tool result.
                if self._use_history_enabled():
                    self._delta_messages = []
                else:
                    self._delta_messages.append(assistant_message)
            return
        if self._should_start_deferred_structured_finalization(assistant_message):
            self._start_deferred_structured_finalization(assistant_message)
            return
        self._done = True

    async def until_done(self) -> PromptMessageExtended:
        last: PromptMessageExtended | None = None
        try:
            async for message in self:
                last = message
                if message.stop_reason in (LlmStopReason.TOOL_USE, LlmStopReason.CONTINUE):
                    await self._persist_tool_loop_checkpoint(message)
            if last is None:
                raise RuntimeError("ToolRunner produced no messages")

            if last.stop_reason == LlmStopReason.CANCELLED:
                rollback_state = self._reset_history_after_cancelled_turn()
                self._record_cancelled_turn(
                    reason="cancelled",
                    rollback_state=rollback_state,
                )
                await self._persist_cancelled_turn_state()
                return last

            # Fire after_turn_complete hook once the entire turn is done
            if self._hooks.after_turn_complete is not None:
                try:
                    with self._defer_hook_status_messages(_HOOK_STATUS_BUCKET_AFTER_TURN_COMPLETE):
                        await self._hooks.after_turn_complete(self, last)
                finally:
                    self._flush_deferred_hook_status_messages(
                        _HOOK_STATUS_BUCKET_AFTER_TURN_COMPLETE
                    )

            return last
        except asyncio.CancelledError:
            self._clear_deferred_hook_status_messages()
            rollback_state = self._reset_history_after_cancelled_turn()
            self._record_cancelled_turn(
                reason="cancelled",
                rollback_state=rollback_state,
            )
            await self._persist_cancelled_turn_state_after_task_cancel()
            raise
        except KeyboardInterrupt:
            self._clear_deferred_hook_status_messages()
            rollback_state = self._reset_history_after_cancelled_turn()
            self._record_cancelled_turn(
                reason="interrupted",
                rollback_state=rollback_state,
            )
            await self._persist_cancelled_turn_state()
            raise
        except Exception:
            self._clear_deferred_hook_status_messages()
            await self._persist_exception_turn_state()
            raise

    async def _maybe_auto_compact_before_followup_llm(self) -> None:
        message = self._last_message
        if message is None or message.stop_reason not in (
            LlmStopReason.TOOL_USE,
            LlmStopReason.CONTINUE,
        ):
            return
        try:
            from fast_agent.hooks.compaction import auto_compact_history_mid_turn
            from fast_agent.hooks.hook_context import HookContext

            await auto_compact_history_mid_turn(
                HookContext(
                    runner=self,
                    agent=cast("HookAgentProtocol", self._agent),
                    message=message,
                    hook_type="before_followup_llm_call",
                )
            )
        except Exception:
            # Mid-turn compaction is opportunistic; never break a tool loop.
            _logger.exception("Auto-compaction failed during tool loop; history unchanged")

    def _maybe_fold_managed_process_poll_history(self) -> None:
        from fast_agent.agents.llm_agent import LlmAgent

        if not isinstance(self._agent, LlmAgent) or len(self._delta_messages) != 1:
            return
        try:
            context = self._agent.context
            config = context.config if context is not None else None
            if config is None:
                return
            policy = config.shell_execution.managed_process_poll_history_folding
            if policy == "off":
                return
            if policy == "auto":
                llm = self._agent.llm
                if llm is None:
                    return
                request_params = llm.get_request_params(self._request_params)
                if not llm.resolve_managed_process_poll_folding(request_params):
                    return

            from fast_agent.history.process_poll_folding import (
                fold_managed_process_poll_history,
            )

            folded = fold_managed_process_poll_history(
                list(self._agent.message_history),
                self._delta_messages[0],
            )
            if folded is None:
                return

            self._agent.load_message_history(folded.history)
            self._delta_messages = [folded.tool_message]
            self._pending_tool_response = folded.tool_message
            _logger.info(
                "Folded completed managed-process polling history",
                data=folded.metadata,
            )
        except Exception:
            # Mid-turn history folding is opportunistic; never break a tool loop.
            _logger.exception(
                "Managed-process polling fold failed during tool loop; history unchanged"
            )

    def _record_cancelled_turn(
        self,
        *,
        reason: str,
        rollback_state: HistoryRollbackState,
    ) -> None:
        if isinstance(self._agent, TurnCancellationStateCapable):
            self._agent.record_last_turn_cancellation(
                reason=reason,
                rollback_state=rollback_state,
            )

    async def _persist_cancelled_turn_state(self) -> None:
        """Persist reconciled history for cancelled turns when session history is enabled."""
        await self._persist_session_history_best_effort(hook_type="after_turn_cancelled")

    async def _persist_tool_loop_checkpoint(self, message: PromptMessageExtended) -> None:
        """Persist in-progress tool-loop history after each tool-use response."""
        if not self._use_history_enabled():
            return
        await self._persist_session_history_best_effort(
            message=message,
            hook_type="after_tool_loop_iteration",
        )

    async def _persist_exception_turn_state(self) -> None:
        """Restore and persist the last resumable checkpoint on unhandled exceptions."""
        history_override = self._history_for_resumable_persistence()
        if history_override is not None and len(history_override) > len(
            self._agent.message_history
        ):
            # The terminal has consumed these inputs. Keep the live agent in sync with
            # its checkpoint so another prompt/save cannot silently discard them.
            self._agent.load_message_history(history_override)
            self._pending_input_messages.clear()
        await self._persist_session_history_best_effort(
            hook_type="after_turn_error",
            history_override=history_override,
        )

    async def _persist_session_history_best_effort(
        self,
        *,
        hook_type: str,
        message: PromptMessageExtended | None = None,
        history_override: list[PromptMessageExtended] | None = None,
    ) -> None:
        """Best-effort session-history persistence for non-terminal tool-loop states."""
        history = history_override if history_override is not None else self._agent.message_history
        if not history:
            return

        try:
            from fast_agent.hooks.hook_context import HookContext
            from fast_agent.hooks.session_history import save_session_history

            await save_session_history(
                HookContext(
                    runner=self,
                    agent=cast("HookAgentProtocol", self._agent),
                    message=message if message is not None else history[-1],
                    hook_type=hook_type,
                    message_history_override=history_override,
                )
            )
        except Exception as exc:
            _logger.warning(
                "Failed to persist tool-loop session history",
                hook_type=hook_type,
                error=str(exc),
                error_type=type(exc).__name__,
            )

    async def _persist_cancelled_turn_state_after_task_cancel(self) -> None:
        """Persist cancelled-turn history even when this task was externally cancelled."""
        task = asyncio.current_task()
        if task is None:
            await self._persist_cancelled_turn_state()
            return

        cancellation_requests = task.cancelling()
        if cancellation_requests == 0:
            await self._persist_cancelled_turn_state()
            return

        for _ in range(cancellation_requests):
            task.uncancel()

        try:
            await self._persist_cancelled_turn_state()
        finally:
            for _ in range(cancellation_requests):
                task.cancel()

    @staticmethod
    def reconcile_interrupted_history(
        agent: MessageHistoryAgentProtocol,
        *,
        use_history: bool,
    ) -> HistoryRollbackState:
        history = agent.message_history
        history_before = len(history)

        if not use_history:
            return HistoryRollbackState(
                status="history_disabled",
                history_before=history_before,
                history_after=history_before,
                removed_messages=0,
            )

        if not history:
            return HistoryRollbackState(
                status="history_empty",
                history_before=0,
                history_after=0,
                removed_messages=0,
            )

        pending_request = ToolRunner._pending_tool_request_at_history_end(history)
        if pending_request is not None:
            interrupted_tool_message = ToolRunner._build_interrupted_tool_result(pending_request)
            updated_history = [*history, interrupted_tool_message]
            agent.load_message_history(updated_history)
            trace.note("interrupted_tool_repair", call_ids=list(pending_request.tool_calls or {}))
            return HistoryRollbackState(
                status="appended_interrupted_tool_result",
                history_before=history_before,
                history_after=len(updated_history),
                removed_messages=0,
            )

        return HistoryRollbackState(
            status="history_unchanged",
            history_before=history_before,
            history_after=history_before,
            removed_messages=0,
        )

    def _reset_history_after_cancelled_turn(self) -> HistoryRollbackState:
        history = list(self._agent.message_history)
        resumable_history = self._history_for_resumable_persistence()
        if resumable_history is not None and len(resumable_history) > len(history):
            self._agent.load_message_history(resumable_history)
            self._pending_input_messages.clear()
            return HistoryRollbackState(
                status="appended_completed_tool_result",
                history_before=len(history),
                history_after=len(resumable_history),
                removed_messages=0,
            )

        return ToolRunner.reconcile_interrupted_history(
            self._agent,
            use_history=self._use_history_enabled(),
        )

    @staticmethod
    def _build_interrupted_tool_result(
        pending_request: PromptMessageExtended,
    ) -> PromptMessageExtended:
        interrupted_text = "**The user interrupted this tool call**"
        tool_results: dict[str, CallToolResult] = {}
        for tool_id in pending_request.tool_calls or {}:
            tool_results[tool_id] = CallToolResult(
                content=[text_content(interrupted_text)],
                is_error=True,
            )

        return PromptMessageExtended(
            role="user",
            content=[text_content(interrupted_text)],
            tool_results=tool_results,
        )

    def _build_tool_error_response(
        self, request: PromptMessageExtended, error_message: str
    ) -> PromptMessageExtended:
        tool_results: dict[str, CallToolResult] = {}
        for tool_id in request.tool_calls or {}:
            tool_results[tool_id] = CallToolResult(
                content=[text_content(error_message)],
                is_error=True,
            )

        channels = {FAST_AGENT_ERROR_CHANNEL: [text_content(error_message)]}

        return PromptMessageExtended(
            role="user",
            content=[text_content(error_message)],
            tool_results=tool_results,
            channels=channels,
        )

    def _cache_kept_warm(
        self, tool_request: PromptMessageExtended
    ) -> AbstractAsyncContextManager[None]:
        """Keep the prompt cache warm while the turn waits on subagents or slow tools."""
        from fast_agent.agents.llm_agent import LlmAgent
        from fast_agent.ui.message_display_helpers import tool_use_requests_process_poll

        agent = self._agent
        # Managed-process polls return to the model before the cache lapses, and
        # an agent that keeps no history has no conversation to re-send.
        if (
            not isinstance(agent, LlmAgent)
            or not agent.config.use_history
            or tool_use_requests_process_poll(tool_request)
        ):
            return nullcontext()
        return agent.cache_warmer.keep_warm(
            "tools",
            automatic=True,
            mid_turn=True,
            request_params=self._request_params,
            tools=self._tools,
            report=agent.show_cache_warm_status,
        )

    async def generate_tool_call_response(self) -> PromptMessageExtended | None:
        if self._pending_tool_request is None:
            return None
        if self._pending_tool_response is not None:
            return self._pending_tool_response

        try:
            hook_phase = "before_tool_call"
            await self._before_tool_call(self._pending_tool_request)
            hook_phase = "run_tools"
            async with self._cache_kept_warm(self._pending_tool_request):
                tag_token = set_active_prepared_tool_tags(
                    self._prepared_tool_tags,
                    catalog_owner=self._agent if self._listed_tools_for_step else None,
                )
                runner_token = _active_runner.set(self)
                try:
                    tool_message = await self._agent.run_tools(
                        self._pending_tool_request, request_params=self._request_params
                    )
                finally:
                    _active_runner.reset(runner_token)
                    reset_active_prepared_tool_tags(tag_token)
        except Exception as exc:
            tool_calls = self._pending_tool_request.tool_calls or {}
            tool_call_ids = list(tool_calls.keys())
            tool_names = [call.params.name for call in tool_calls.values()]
            agent_name = getattr(self._agent, "name", None)
            trace.note("tool_loop_error", phase=hook_phase, call_ids=tool_call_ids)
            tool_message = self._build_tool_error_response(
                self._pending_tool_request,
                f"Tool hook or execution failed during {hook_phase}: {exc}",
            )
            _logger.exception(
                "Tool hook or execution failed",
                agent_name=agent_name,
                hook_phase=hook_phase,
                tool_call_ids=tool_call_ids,
                tool_names=tool_names,
            )

        # Record completion even if the next LLM call never persists this input.
        tool_message.ensure_timestamp()
        self._pending_tool_response = tool_message

        if self._hooks.after_tool_call is not None:
            before = trace.observation_snapshot(tool_message)
            await self._after_tool_call(tool_message)
            if before is not None:
                after = trace.observation_snapshot(tool_message)
                if after is not None and after != before:
                    trace.note("tool_observation", **after)
        else:
            self._flush_deferred_hook_status_messages(_HOOK_STATUS_BUCKET_AFTER_TOOL_RESULTS)
        self._pending_tool_request = None

        return tool_message

    async def _before_tool_call(self, message: PromptMessageExtended) -> None:
        if self._hooks.before_tool_call is not None:
            try:
                with self._defer_hook_status_messages(_HOOK_STATUS_BUCKET_BEFORE_TOOL_CALL):
                    await self._hooks.before_tool_call(self, message)
            finally:
                self._flush_deferred_hook_status_messages(_HOOK_STATUS_BUCKET_BEFORE_TOOL_CALL)

    async def _after_tool_call(self, message: PromptMessageExtended) -> None:
        if self._hooks.after_tool_call is not None:
            try:
                with self._defer_hook_status_messages(_HOOK_STATUS_BUCKET_AFTER_TOOL_RESULTS):
                    await self._hooks.after_tool_call(self, message)
            except Exception as exc:
                _logger.error("Tool hook failed after tool call", exc_info=exc)
            finally:
                self._flush_deferred_hook_status_messages(_HOOK_STATUS_BUCKET_AFTER_TOOL_RESULTS)

    def wrap_nested_dispatch(self, dispatch: ToolDispatcher, parent_call_id: str) -> ToolDispatcher:
        """Apply this step's hooks to sandbox calls without adding a model turn."""
        if self._hooks.before_tool_call is None and self._hooks.after_tool_call is None:
            return dispatch

        async def run(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
            request = NestedToolMessage(
                role="assistant",
                parent_tool_call_id=parent_call_id,
                tool_calls={
                    call_id: CallToolRequest(
                        method="tools/call",
                        params=CallToolRequestParams(name=name, arguments=arguments),
                    )
                },
                stop_reason=LlmStopReason.TOOL_USE,
            )
            # Siblings share hook state and display buckets. Never lock actual dispatch:
            # independent tools must still be able to run concurrently.
            try:
                async with self._nested_hook_lock:
                    await self._before_tool_call(request)
                call = (request.tool_calls or {}).get(call_id)
                if call is None:
                    result = CallToolResult(
                        content=[text_content("Tool call was blocked by a before_tool_call hook.")],
                        is_error=True,
                    )
                elif call.params.name != name:
                    # The sandbox bound a specific route and return type at catalogue time.
                    result = CallToolResult(
                        content=[text_content("A hook cannot rename a sandbox tool call.")],
                        is_error=True,
                    )
                else:
                    result = await dispatch(name, dict(call.params.arguments or {}), call_id)
            except Exception as exc:
                _logger.exception("Nested tool call failed", tool_name=name, tool_call_id=call_id)
                result = CallToolResult(content=[text_content(str(exc))], is_error=True)

            if self._hooks.after_tool_call is None:
                return result
            response = NestedToolMessage(
                role="user", parent_tool_call_id=parent_call_id, tool_results={call_id: result}
            )
            async with self._nested_hook_lock:
                await self._after_tool_call(response)
            replacement = (response.tool_results or {}).get(call_id)
            if replacement is None:
                return CallToolResult(
                    content=[text_content("Tool result was removed by an after_tool_call hook.")],
                    is_error=True,
                )
            return replacement

        return run

    @property
    def agent(self) -> object:
        """Agent currently being driven by this tool runner."""
        return self._agent

    @property
    def last_llm_tools(self) -> list[Tool] | None:
        """Tools advertised on the last model step, after structured-turn suppression."""
        return self._last_llm_tools

    @property
    def request_params(self) -> RequestParams | None:
        """Current request params driving this tool-loop turn."""
        return self._request_params

    def append_messages(self, *messages: str | PromptMessageExtended) -> None:
        for message in messages:
            if isinstance(message, str):
                message = PromptMessageExtended(
                    role="user", content=[TextContent(type="text", text=message)]
                )
            trace.input_message(message)
            self._delta_messages.append(_tool_loop_message(message))

    @property
    def delta_messages(self) -> list[PromptMessageExtended]:
        """Messages to be sent in the next LLM call (not full history)."""
        return self._delta_messages

    @property
    def turn_messages(self) -> list[PromptMessageExtended]:
        """Complete ordered messages observed during this tool-loop turn."""

        return self._turn_messages

    @property
    def iteration(self) -> int:
        return self._iteration

    @property
    def is_done(self) -> bool:
        return self._done

    @property
    def last_message(self) -> PromptMessageExtended | None:
        return self._last_message

    def _stage_tool_response(self, tool_message: PromptMessageExtended) -> None:
        staged_messages = [tool_message]
        channels = tool_message.channels
        if channels and FAST_AGENT_PENDING_MEDIA_ATTACHMENTS in channels:
            pending_media = channels[FAST_AGENT_PENDING_MEDIA_ATTACHMENTS]
            if (staging := current_staging()) is not None:
                from fast_agent.trace.mapping import staged_media

                # Nested attachments need not share the outer call ID. Withhold
                # the batch rather than fingerprint a potentially excluded error.
                withheld = exclude_tool_errors() and any(
                    r.is_error for r in (tool_message.tool_results or {}).values()
                )
                media = [
                    {"index": index, **observation}
                    for index, block in enumerate(() if withheld else pending_media)
                    if (observation := staged_media(block, staging)) is not None
                ]
                trace.note(
                    "tool_media",
                    media_version=1,
                    count=len(pending_media),
                    media=media,
                    **(
                        {"coverage": "partial", "reason": "excluded_tool_error"} if withheld else {}
                    ),
                    call_ids=list(tool_message.tool_results or {}),
                )
            visible_channels = dict(channels)
            del visible_channels[FAST_AGENT_PENDING_MEDIA_ATTACHMENTS]
            staged_messages = [
                tool_message.model_copy(update={"channels": visible_channels or None}),
                PromptMessageExtended(
                    role="user",
                    content=list(pending_media),
                    channels={
                        FAST_AGENT_TOOL_MEDIA_MESSAGE: [
                            TextContent(type="text", text="Tool media continuation")
                        ]
                    },
                ),
            ]

        if self._use_history_enabled():
            self._delta_messages = staged_messages
        else:
            if self._last_message is not None:
                self._delta_messages.append(self._last_message)
            self._delta_messages.extend(staged_messages)

    def _should_start_deferred_structured_finalization(
        self,
        assistant_message: PromptMessageExtended,
    ) -> bool:
        if self._deferred_structured_finalization_started:
            return False
        return self._agent.should_finalize_deferred_structured_turn(
            self._delta_messages,
            self._request_params,
            self._tools,
            assistant_message,
        )

    def _start_deferred_structured_finalization(
        self,
        assistant_message: PromptMessageExtended,
    ) -> None:
        self._deferred_structured_finalization_started = True
        trace.note("structured_finalization")
        finalizer = _tool_loop_message(
            PromptMessageExtended(
                role="user",
                content=[
                    TextContent(
                        type="text",
                        text=(
                            "Now produce the final answer as structured JSON matching the "
                            "requested schema. Do not call any tools."
                        ),
                    )
                ],
            )
        )
        if self._use_history_enabled():
            self._delta_messages = [finalizer]
        else:
            self._delta_messages.append(assistant_message)
            self._delta_messages.append(finalizer)
        self._tools = []
        self._refresh_tools = False

    def _consume_staged_terminal_response(self) -> PromptMessageExtended | None:
        staged = self._staged_terminal_response
        if staged is None:
            return None

        self._staged_terminal_response = None
        self._last_message = staged
        self._turn_messages.append(staged)
        self._done = True
        return staged

    def _use_history_enabled(self) -> bool:
        if (
            self._request_params is not None
            and "use_history" in self._request_params.model_fields_set
        ):
            return self._request_params.use_history
        return self._agent.config.use_history

    def _passthrough_enabled(self) -> bool:
        if self._request_params is None:
            return False
        return tool_result_mode_is_passthrough(self._request_params.tool_result_mode)

    def _append_history_messages(self, *messages: PromptMessageExtended) -> None:
        history = list(self._agent.message_history)
        history.extend(messages)
        self._agent.load_message_history(history)

    @staticmethod
    def _pending_tool_request_at_history_end(
        history: list[PromptMessageExtended],
    ) -> PromptMessageExtended | None:
        if not history:
            return None

        last_message = history[-1]
        if (
            last_message.role == "assistant"
            and (last_message.tool_calls or {})
            and last_message.stop_reason == LlmStopReason.TOOL_USE
        ):
            return last_message
        return None

    def _history_for_resumable_persistence(self) -> list[PromptMessageExtended] | None:
        history = list(self._agent.message_history)
        if not history:
            return None

        if not self._use_history_enabled():
            return history

        pending_request = self._pending_tool_request_at_history_end(history)
        if (
            pending_request is not None
            and self._pending_tool_response is not None
            and self._pending_tool_request is None
        ):
            history.append(copy_for_inference(self._pending_tool_response))

        # Input taken from the surface is no longer available for prompt replay.
        # Retain it if the continuation fails before the LLM commits it.
        return [
            *history,
            *(copy_for_inference(message) for message in self._pending_input_messages),
        ]

    def _synthesize_passthrough_assistant(
        self,
        tool_message: PromptMessageExtended,
    ) -> PromptMessageExtended:
        content_blocks = [
            content
            for tool_result in (tool_message.tool_results or {}).values()
            for content in tool_result.content
        ]

        channels: dict[str, list[ContentBlock]] = {
            FAST_AGENT_SYNTHETIC_FINAL_CHANNEL: [text_content("tool_result_passthrough")]
        }
        if self._last_message is not None and self._last_message.channels:
            for channel_name in (FAST_AGENT_TIMING, FAST_AGENT_USAGE):
                blocks = self._last_message.channels.get(channel_name)
                if blocks:
                    channels[channel_name] = list(blocks)

        stop_reason = (
            LlmStopReason.ERROR
            if tool_message.channels and FAST_AGENT_ERROR_CHANNEL in tool_message.channels
            else LlmStopReason.END_TURN
        )

        return PromptMessageExtended(
            role="assistant",
            content=content_blocks,
            channels=channels,
            stop_reason=stop_reason,
        )

    def _advance_iteration(self) -> bool:
        """Charge tool and provider-requested follow-ups to the same finite budget."""
        self._iteration += 1
        max_iterations = (
            self._request_params.max_iterations
            if self._request_params is not None
            else DEFAULT_MAX_ITERATIONS
        )
        if self._iteration <= max_iterations:
            return True
        _logger.warning(
            "Tool loop stopped: maximum iterations reached",
            data={
                "agent_name": self._agent.name,
                "iterations": self._iteration,
                "max_iterations": max_iterations,
            },
        )
        if self._last_message is not None:
            self._last_message.stop_reason = LlmStopReason.MAX_ITERATIONS
        self._done = True
        return False

    async def _ensure_tools_ready(self) -> None:
        if self._tools is None or (self._refresh_tools and self._iteration > 0):
            from fast_agent.agents.tool_agent import ToolAgent

            if isinstance(self._agent, ToolAgent):
                list_result, prepared_tags = await self._agent.list_tools_with_prepared_tags()
                self._tools = list_result.tools
                self._prepared_tool_tags = prepared_tags
            else:
                self._tools = (await self._agent.list_tools()).tools
                self._prepared_tool_tags = MappingProxyType({})
            self._listed_tools_for_step = True
        elif self._iteration > 0:
            self._listed_tools_for_step = False

    async def _ensure_tool_response_staged(self) -> None:
        if self._pending_tool_request is None:
            return

        tool_message = await self.generate_tool_call_response()
        if tool_message is None:
            return
        self._turn_messages.append(tool_message)

        error_channel_messages = (tool_message.channels or {}).get(FAST_AGENT_ERROR_CHANNEL)
        if error_channel_messages and self._last_message is not None:
            tool_result_contents = [
                content
                for tool_result in (tool_message.tool_results or {}).values()
                for content in tool_result.content
            ]
            if tool_result_contents:
                if self._last_message.content is None:
                    self._last_message.content = []
                self._last_message.content.extend(tool_result_contents)
            self._last_message.stop_reason = LlmStopReason.ERROR
            self._done = True
            return

        if not self._advance_iteration():
            if self._use_history_enabled():
                self._stage_tool_response(tool_message)
                self._append_history_messages(*self._delta_messages)
            return

        if self._passthrough_enabled():
            terminal_message = self._synthesize_passthrough_assistant(tool_message)
            if self._use_history_enabled():
                self._append_history_messages(tool_message, terminal_message)

            if self._hooks.after_llm_call is not None:
                try:
                    with self._defer_hook_status_messages(_HOOK_STATUS_BUCKET_AFTER_LLM_CALL):
                        await self._hooks.after_llm_call(self, terminal_message)
                finally:
                    self._flush_deferred_hook_status_messages(_HOOK_STATUS_BUCKET_AFTER_LLM_CALL)

            # A passthrough is not another inference. Its flattened content loses
            # error provenance, so don't export it if it includes a tool error.
            if any(result.is_error for result in (tool_message.tool_results or {}).values()):
                trace.note("synthetic_final", contains_error=True)
            else:
                trace.observation("synthetic_final", terminal_message)
            self._staged_terminal_response = terminal_message
            self._done = True
            return

        self._stage_tool_response(tool_message)
