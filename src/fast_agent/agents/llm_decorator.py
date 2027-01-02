"""
Decorator for LlmAgent, normalizes PromptMessageExtended, allows easy extension of Agents
"""

import inspect
import json
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Self,
    TypeVar,
)

if TYPE_CHECKING:
    from a2a.types import AgentCard
    from rich.text import Text

    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.agents.tool_runner import ToolRunnerHooks
    from fast_agent.hooks.lifecycle_hook_loader import AgentLifecycleHooks
    from fast_agent.hooks.lifecycle_hook_types import LifecycleHookType
    from fast_agent.session.trajectory import TrajectoryRecord

from mcp_types import (
    AudioContent,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    GetPromptResult,
    ImageContent,
    ListToolsResult,
    Prompt,
    PromptMessage,
    ReadResourceResult,
    ResourceLink,
    TextContent,
    TextResourceContents,
    Tool,
)
from opentelemetry import trace
from pydantic import BaseModel

import fast_agent.trace as run_trace
from fast_agent.agents.agent_types import AgentConfig, AgentType
from fast_agent.constants import (
    FAST_AGENT_ALERT_CHANNEL,
    FAST_AGENT_ERROR_CHANNEL,
    FAST_AGENT_REMOVED_METADATA_CHANNEL,
    FAST_AGENT_TOOL_MEDIA_MESSAGE,
)
from fast_agent.context import Context
from fast_agent.core.cache_warmer import CacheWarmer
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.exit_status import block_fast_exit
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.model_resolution import get_context_model_references, resolve_model_reference
from fast_agent.core.queued_input import capture_steering
from fast_agent.core.turn_scope import invocation, is_isolated_turn
from fast_agent.history.history_exporter import history_export_target
from fast_agent.history.turns import merged_tool_result_channels
from fast_agent.hooks.hook_messages import show_hook_failure
from fast_agent.interfaces import (
    AgentProtocol,
    FastAgentLLMProtocol,
    LLMFactoryProtocol,
    StreamingAgentProtocol,
    ToolRunnerHookCapable,
)
from fast_agent.llm.prompt_cache import PromptCacheWarmError
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.structured_schema import validate_json_schema_definition
from fast_agent.llm.usage_tracking import TurnUsage, UsageAccumulator
from fast_agent.mcp.common import AgentSamplingTarget
from fast_agent.mcp.helpers.content_helpers import normalize_to_extended_list, text_content
from fast_agent.mcp.mime_utils import is_text_mime_type, normalize_mime_type
from fast_agent.mcp.prompt_metadata import prompt_display_name
from fast_agent.trace.capability import CapabilityRemoval, record_capability_removals
from fast_agent.trace.runtime import copy_for_inference
from fast_agent.types import PromptMessageExtended, RequestParams
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.utils.count_display import plural_label

# Define a TypeVar for models
ModelT = TypeVar("ModelT", bound=BaseModel)

LLM = TypeVar("LLM", bound=FastAgentLLMProtocol)
_ReactiveResultT = TypeVar("_ReactiveResultT")


logger = get_logger(__name__)


def _trace_outcome(response: PromptMessageExtended) -> None:
    """A turn can stop unsuccessfully without raising, including after a tool call."""
    if not run_trace.enabled():
        return
    if response.stop_reason == LlmStopReason.CANCELLED:
        run_trace.outcome("cancelled")
    elif response.stop_reason == LlmStopReason.MAX_ITERATIONS:
        run_trace.outcome("max_steps")
    elif response.stop_reason in (
        LlmStopReason.ERROR,
        LlmStopReason.TIMEOUT,
        LlmStopReason.SAFETY,
    ):
        run_trace.outcome("error")


class StreamingAgentMixin(StreamingAgentProtocol):
    """Mixin that forwards streaming listener registration to the attached LLM."""

    def add_stream_listener(self, listener: Callable[[StreamChunk], None]) -> Callable[[], None]:
        llm = getattr(self, "_llm", None)
        if not llm:
            logger.debug(
                "Skipping stream listener registration because no LLM is attached",
                name=getattr(self, "_name", "unknown"),
            )

            def remove_listener() -> None:
                return None

            return remove_listener
        return llm.add_stream_listener(listener)

    def add_structured_stream_listener(
        self, listener: Callable[[str, bool], None]
    ) -> Callable[[], None]:
        llm = getattr(self, "_llm", None)
        if not llm:
            logger.debug(
                "Skipping structured stream listener registration because no LLM is attached",
                name=getattr(self, "_name", "unknown"),
            )

            def remove_listener() -> None:
                return None

            return remove_listener
        return llm.add_structured_stream_listener(listener)

    def add_tool_stream_listener(
        self, listener: Callable[[str, dict[str, Any] | None], None]
    ) -> Callable[[], None]:
        llm = getattr(self, "_llm", None)
        if not llm:
            logger.debug(
                "Skipping tool stream listener registration because no LLM is attached",
                name=getattr(self, "_name", "unknown"),
            )

            def remove_listener() -> None:
                return None

            return remove_listener
        return llm.add_tool_stream_listener(listener)


@dataclass
class _RemovedBlock:
    """Internal representation of a removed content block."""

    category: str
    mime_type: str | None
    source: str
    tool_id: str | None
    block: ContentBlock
    ordinal: int
    placeholder: bool = False


@dataclass(frozen=True)
class RemovedContentSummary:
    """Summary information about removed content for the last turn."""

    model_name: str | None
    counts: dict[str, int]
    category_mimes: dict[str, tuple[str, ...]]
    alert_flags: frozenset[str]
    message: str


@dataclass
class _CallContext:
    """Internal helper for assembling an LLM call."""

    call_params: RequestParams | None
    persist_history: bool
    sanitized_messages: list[PromptMessageExtended]
    summary: RemovedContentSummary | None


_AttachmentScope = Literal["same_model", "same_connection", "new_connection"]
_PORTABLE_ATTACHMENT_KWARGS = frozenset({"verb"})
_CONNECTION_ATTACHMENT_KWARGS = frozenset({"api_key", "base_url", "default_headers"})
_PROVIDER_CONNECTION_KWARGS = {Provider.BEDROCK: frozenset({"profile", "region"})}


def _handoff_attachment_kwargs(
    kwargs: Mapping[str, Any], scope: _AttachmentScope, provider: Provider
) -> dict[str, Any]:
    if scope == "same_model":
        return dict(kwargs)
    allowed = _PORTABLE_ATTACHMENT_KWARGS
    if scope == "same_connection":
        allowed |= _CONNECTION_ATTACHMENT_KWARGS
        allowed |= _PROVIDER_CONNECTION_KWARGS.get(provider, frozenset())
    return {key: value for key, value in kwargs.items() if key in allowed}


class LlmDecorator(StreamingAgentMixin, AgentProtocol):
    """
    A pure delegation wrapper around LlmAgent instances.

    This class provides simple delegation to an attached LLM without adding
    any LLM interaction behaviors. Subclasses can add specialized logic
    for stop reason handling, UI display, tool execution, etc.

    Stub implementations of advanced convenience methods are supplied.
    """

    def __init__(
        self,
        config: AgentConfig,
        context: Context | None = None,
    ) -> None:
        self.config = config

        self._context = context
        self._name = self.config.name
        self._tracer = trace.get_tracer(__name__)
        self._instruction = self.config.instruction
        self._instruction_context: dict[str, str] = {}

        # Agent-owned conversation state (PromptMessageExtended only)
        self._message_history: list[PromptMessageExtended] = []
        # Advances at the synchronous commit boundary, before response rendering can await.
        self._history_commit_count = 0

        # Optional registry for cross-agent lookups (populated by AgentApp)
        self._agent_registry: Mapping[str, AgentProtocol] | None = None

        # Store the default request params from config
        self._default_request_params = self.config.default_request_params

        # Initialize the LLM to None (will be set by attach_llm)
        self._llm: FastAgentLLMProtocol | None = None
        self._initialized = False
        self._shutdown_complete = False
        self._llm_factory_ref: LLMFactoryProtocol | None = None
        self._llm_attach_kwargs: dict[str, Any] | None = None
        self._lifecycle_hooks: "AgentLifecycleHooks | None" = None
        self._session_history_persistence_enabled = True
        self._subagent_usage_accumulator = UsageAccumulator()
        self.cache_warmer = CacheWarmer(self)
        self._capture_subagent_trajectories = False
        self._subagent_trajectory_records: list["TrajectoryRecord"] = []

    @property
    def context(self) -> Context | None:
        """Optional execution context supplied at construction time."""
        return self._context

    @property
    def session_history_persistence_enabled(self) -> bool:
        """Whether this agent may write to its context's resumable session."""
        return self._session_history_persistence_enabled

    def set_session_history_persistence_enabled(self, enabled: bool) -> None:
        """Enable or disable resumable session persistence for this instance."""
        self._session_history_persistence_enabled = enabled

    @property
    def initialized(self) -> bool:
        """Check if the agent is initialized."""
        return self._initialized

    @initialized.setter
    def initialized(self, value: bool) -> None:
        """Set the initialized state."""
        self._initialized = value

    async def initialize(self) -> None:
        await self._run_lifecycle_hook("on_start")
        self.initialized = True
        self._shutdown_complete = False

    async def shutdown(self) -> None:
        await self._finalize_shutdown()

    async def _finalize_shutdown(self, *, run_hook: bool = True) -> None:
        if self._shutdown_complete:
            return
        if run_hook:
            await self._run_lifecycle_hook("on_shutdown")
        await self._close_llm_resources()
        self.initialized = False
        self._shutdown_complete = True

    async def _close_llm_resources(self) -> None:
        """Close optional LLM-owned resources (for example persistent transports)."""

        llm = self._llm
        if llm is None:
            return

        close_method = getattr(llm, "close", None)
        if not callable(close_method):
            return

        try:
            close_result = close_method()
            if inspect.isawaitable(close_result):
                await close_result
        except Exception as exc:
            block_fast_exit("llm.close.failed")
            logger.debug(
                "Failed to close LLM resources during agent shutdown",
                name=self._name,
                error=str(exc),
            )

    def _load_lifecycle_hooks(self) -> "AgentLifecycleHooks":
        if self._lifecycle_hooks is not None:
            return self._lifecycle_hooks

        from fast_agent.hooks.lifecycle_hook_loader import load_lifecycle_hooks

        base_path = None
        source_path = getattr(self.config, "source_path", None)
        if source_path:
            source_path = (
                Path(source_path).expanduser() if not isinstance(source_path, Path) else source_path
            )
            base_path = source_path.parent

        self._lifecycle_hooks = load_lifecycle_hooks(self.config.lifecycle_hooks, base_path)
        return self._lifecycle_hooks

    async def _run_lifecycle_hook(self, hook_type: "LifecycleHookType") -> None:
        if not self.config.lifecycle_hooks:
            return

        from fast_agent.hooks.lifecycle_hook_types import lifecycle_hook_descriptor

        hooks = self._load_lifecycle_hooks()
        hook_descriptor = lifecycle_hook_descriptor(hook_type)
        hook = getattr(hooks, hook_descriptor.attr_name)
        if hook is None:
            return

        from fast_agent.hooks.lifecycle_hook_context import AgentLifecycleContext

        context = AgentLifecycleContext(
            agent=self,
            context=self.context,
            config=self.config,
            hook_type=hook_type,
        )

        try:
            await hook(context)
        except Exception as exc:
            show_hook_failure(
                self,
                hook_name=getattr(hook, "__name__", hook_type),
                hook_kind=hook_descriptor.progress_kind,
                error=exc,
            )
            if hook_descriptor.raises_on_failure:
                logger.exception("Lifecycle hook failed", hook_type=hook_type)
                raise AgentConfigError(f"Lifecycle hook '{hook_type}' failed", str(exc)) from exc
            block_fast_exit("agent.shutdown_hook.failed")
            logger.exception("Lifecycle hook failed during shutdown", hook_type=hook_type)

    @property
    def instruction(self) -> str:
        """Return the agent's instruction/system prompt."""
        return self._instruction

    @property
    def instruction_context(self) -> dict[str, str]:
        """Context values retained for instruction template refreshes."""
        return self._instruction_context

    def set_instruction_context(self, context: dict[str, str]) -> None:
        """Retain shared template values across model changes and cloning."""
        self._instruction_context.update(context)

    def set_instruction(self, instruction: str) -> None:
        """Set the agent's instruction/system prompt."""
        self._instruction = instruction
        if self._default_request_params:
            self._default_request_params.system_prompt = instruction
        if self._llm is not None:
            self._llm.instruction = instruction
            self._llm.default_request_params.system_prompt = instruction

    def restore_request_params(self, params: RequestParams) -> None:
        """Restore session settings as the source for later switches and clones."""
        self.config.use_history = params.use_history
        self._default_request_params = self.config.default_request_params = params.model_copy(
            deep=True
        )
        if self._llm is not None:
            self._llm.default_request_params = params.model_copy(deep=True)
        if self._llm_attach_kwargs is not None:
            overrides = self._llm_attach_kwargs.get("request_params")
            if isinstance(overrides, RequestParams):
                overrides.model_fields_set.difference_update(
                    params.for_model_handoff().model_fields_set
                )
                overrides.model_fields_set.discard("streaming_timeout")

    async def set_model(self, model: str | None) -> None:
        """Set the default model for this agent and reattach the LLM if needed."""
        if model is None:
            self.config.model = None
            if self._default_request_params:
                self._default_request_params.model = None
            return

        await self._reattach_llm(self, model)

    async def set_model_for_new_session(
        self, model: str, *, start_session: Callable[[], Awaitable[None]]
    ) -> None:
        """Validate the candidate for a fresh session before starting that session."""
        await self._reattach_llm(self, model, start_session=start_session)

    async def _reattach_llm(
        self,
        target: "LlmDecorator",
        model: str | None,
        *,
        start_session: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Attach a clone or a new model using the same inheritance rules."""
        factory = self._llm_factory_ref
        if factory is None or self._llm_attach_kwargs is None:
            raise RuntimeError("LLM attachment parameters missing despite factory being available")

        attach_kwargs = dict(self._llm_attach_kwargs)
        request_params: RequestParams | None = attach_kwargs.pop("request_params", None)
        source_llm = self._require_llm()
        source = source_llm.resolved_model
        run_url = source_llm.run_model_base_url
        leaves_run_endpoint = run_url is not None and target.name != self.name
        if model is None:
            if leaves_run_endpoint:
                await target.attach_llm(
                    factory,
                    request_params=request_params,
                    _attachment_scope="new_connection",
                    **_handoff_attachment_kwargs(attach_kwargs, "new_connection", source.provider),
                )
            else:
                await target.attach_llm(
                    factory, request_params=deepcopy(request_params), **attach_kwargs
                )
            return

        from fast_agent.llm.model_factory import ModelFactory, with_run_model_endpoint

        resolved = ModelFactory.resolve_model_spec(
            resolve_model_reference(model, get_context_model_references(self._context))
        )
        if (
            leaves_run_endpoint
            or source.provider != resolved.provider
            or source.overlay != resolved.overlay
        ):
            scope: _AttachmentScope = "new_connection"
        elif source.wire_model_name == resolved.wire_model_name or (
            not source.model_config.model_name and not resolved.model_config.model_name
        ):
            # Provider-only selections fill in the wire name at construction.
            scope = "same_model"
        else:
            scope = "same_connection"

        factory = ModelFactory.create_factory_for_resolved_model(resolved)
        if scope != "new_connection" and run_url is not None:
            factory = with_run_model_endpoint(factory, agent_name=self.name, base_url=run_url)

        await target.attach_llm(
            factory,
            model=resolved.wire_model_name or None,
            request_params=request_params,
            _attachment_scope=scope,
            _selected_model=model,
            _start_session=start_session,
            **_handoff_attachment_kwargs(attach_kwargs, scope, resolved.provider),
        )

    @property
    def agent_type(self) -> AgentType:
        """
        Return the type of this agent.
        """
        return AgentType.LLM

    @property
    def name(self) -> str:
        """
        Return the name of this agent.
        """
        return self._name

    def set_agent_registry(self, registry: Mapping[str, AgentProtocol] | None) -> None:
        """Attach a registry for resolving other agents by name."""
        self._agent_registry = registry

    def get_agent(self, name: str) -> AgentProtocol | None:
        """Return an agent from the attached registry, if any."""
        if self._agent_registry is None:
            return None
        return self._agent_registry.get(name)

    @property
    def agent_registry(self) -> Mapping[str, AgentProtocol] | None:
        """Expose the current agent registry (if configured)."""
        return self._agent_registry

    async def attach_llm(
        self,
        llm_factory: LLMFactoryProtocol,
        model: str | None = None,
        request_params: RequestParams | None = None,
        *,
        _attachment_scope: _AttachmentScope | None = None,
        _selected_model: str | None = None,
        _start_session: Callable[[], Awaitable[None]] | None = None,
        **additional_kwargs,
    ) -> FastAgentLLMProtocol:
        """
        Create and attach an LLM instance to this agent.

        Parameters have the following precedence (highest to lowest):
        1. Explicitly passed parameters to this method
        2. Agent's default_request_params
        3. LLM's default values

        Args:
            llm_factory: A factory function that constructs an AugmentedLLM
            model: Optional model name override
            request_params: Optional request parameters override
            **additional_kwargs: Additional parameters passed to the LLM constructor

        Returns:
            The created LLM instance
        """
        default_params = self._default_request_params
        new_model = _attachment_scope in ("same_connection", "new_connection")
        if new_model:
            if default_params is not None:
                default_params = default_params.for_model_handoff()
            if request_params is not None:
                request_params = request_params.for_model_handoff()
        if _attachment_scope is not None and request_params is not None:
            request_params = request_params.model_copy(update={"model": model}, deep=True)
        effective_params = self._merge_request_params(default_params, request_params, model)

        # Create and validate the LLM before replacing the active attachment.
        llm = llm_factory(
            agent=self, request_params=effective_params, context=self._context, **additional_kwargs
        )
        self._validate_llm_attachment(llm, for_new_session=_start_session is not None)

        # Keep only caller-provided overrides so reattachment can recompute model defaults.
        attach_kwargs: dict[str, Any] = dict(additional_kwargs)
        attach_kwargs["request_params"] = deepcopy(request_params)
        if _start_session is not None:
            await _start_session()

        self._llm = llm
        if new_model:
            self._default_request_params = self.config.default_request_params = default_params
        if _selected_model is not None:
            self.config.model = _selected_model
            if self._default_request_params is not None:
                self._default_request_params.model = llm.model_name
        self._llm_factory_ref = llm_factory
        self._llm_attach_kwargs = attach_kwargs
        self._on_llm_attached(self._llm)

        from fast_agent.core.instruction_utils import apply_instruction_context

        # Explicit request-level prompts take precedence over the agent template.
        if request_params is None or request_params.system_prompt is None:
            await apply_instruction_context([self], self.instruction_context)

        return self._llm

    def _validate_llm_attachment(
        self, llm: FastAgentLLMProtocol, *, for_new_session: bool = False
    ) -> None:
        """Hook for subclasses to reject an LLM before it becomes active."""

    def _on_llm_attached(self, llm: FastAgentLLMProtocol) -> None:
        """Hook for subclasses that need to react when an LLM is attached."""

    def _active_attachment_api_key(self) -> str | None:
        """Return the override paired with the committed model, not the card itself."""
        if self._llm is None or self._llm_attach_kwargs is None:
            return None
        # Sampling constructs a separate client, without attachment-specific URLs.
        if self._llm.run_model_base_url is not None or self._llm_attach_kwargs.get("base_url"):
            return None
        key = self._llm_attach_kwargs.get("api_key")
        return key if isinstance(key, str) else None

    def _active_sampling_target(self) -> AgentSamplingTarget | None:
        """The committed model selection with its override, for automatic MCP sampling."""
        if self._llm is None:
            return None
        return AgentSamplingTarget(self._llm.resolved_model, self._active_attachment_api_key())

    def _clone_constructor_kwargs(self) -> dict[str, Any]:
        """Hook for subclasses/mixins to supply constructor kwargs when cloning."""
        return {}

    def _clone_config(self) -> AgentConfig:
        """Return the instance-local config used to construct a clone."""
        return deepcopy(self.config)

    async def _configure_cloned_instance(self, clone: "LlmDecorator") -> None:
        """Apply runtime state that is not represented in the clone config."""

    async def spawn_detached_instance(self, *, name: str | None = None) -> Self:
        """Create a detached agent that preserves the current clone behavior."""
        return await self._spawn_detached_instance(
            name=name,
            model=None,
            copy_hooks=True,
        )

    async def spawn_isolated_instance(
        self,
        *,
        name: str | None = None,
        model: str | None = None,
        for_subagent: bool = False,
    ) -> Self:
        """Create a detached agent with an optional model and no parent hooks."""
        return await self._spawn_detached_instance(
            name=name,
            model=model,
            copy_hooks=False,
            for_subagent=for_subagent,
        )

    async def _spawn_detached_instance(
        self,
        *,
        name: str | None,
        model: str | None,
        copy_hooks: bool,
        for_subagent: bool = False,
    ) -> Self:
        """Create a fresh agent instance with its own MCP/LLM stack."""

        new_config = self._clone_config()
        if name:
            new_config.name = name
        if not copy_hooks:
            new_config.lifecycle_hooks = None
            new_config.harness_tools = False
        if for_subagent:
            new_config.subagent_child = True
            new_config.subagents = False
            new_config.subagent_activation_source = None

        constructor_kwargs = self._clone_constructor_kwargs()
        clone = type(self)(config=new_config, context=self.context, **constructor_kwargs)
        clone.set_instruction_context(dict(self.instruction_context))
        try:
            await clone.initialize()
            await self._configure_cloned_instance(clone)

            if self._agent_registry is not None:
                clone.set_agent_registry(self._agent_registry)

            if copy_hooks:
                hooks: ToolRunnerHooks | None = None
                if isinstance(self, ToolRunnerHookCapable):
                    hooks = self.tool_runner_hooks
                if hooks is not None and isinstance(clone, ToolRunnerHookCapable):
                    clone.tool_runner_hooks = hooks

            if self._llm_factory_ref is not None:
                await self._reattach_llm(clone, model)

            from fast_agent.core.instruction_refresh import McpInstructionCapable
            from fast_agent.core.instruction_utils import apply_instruction_context

            if isinstance(self, McpInstructionCapable) and isinstance(clone, McpInstructionCapable):
                await apply_instruction_context([clone], self.instruction_context)

            return clone
        except BaseException:
            try:
                await clone.shutdown()
            except BaseException as shutdown_exc:
                block_fast_exit("agent.detached_shutdown.failed")
                logger.warning(
                    "Failed to shut down incomplete detached agent",
                    data={"agent_name": clone.name, "error": str(shutdown_exc)},
                )
            raise

    def merge_usage_from(self, other: "LlmAgent") -> None:
        """Merge LLM usage metrics from another agent instance into this one."""

        source_llm = other._llm
        target_llm = self._llm
        if not source_llm or not target_llm:
            return

        source_usage = getattr(source_llm, "usage_accumulator", None)
        target_usage = getattr(target_llm, "usage_accumulator", None)
        if not source_usage or not target_usage:
            return

        for turn in source_usage.turns:
            if isinstance(turn, TurnUsage) and turn.merged_subagent:
                # A detached tool clone can itself have run built-in subagents.
                target_usage.add_subagent_turn(turn, self._subagent_usage_accumulator)
                continue
            try:
                target_usage.add_turn(turn.model_copy(deep=True))
            except AttributeError:
                # Fallback if turn doesn't provide model_copy
                target_usage.add_turn(turn)

    def merge_subagent_usage_from(self, other: "LlmAgent") -> None:
        """Merge child usage into totals while retaining a delegated subtotal."""

        source_usage = other.usage_accumulator
        target_usage = self.usage_accumulator
        if source_usage is None or target_usage is None:
            return

        for turn in source_usage.turns:
            target_usage.add_subagent_turn(turn, self._subagent_usage_accumulator)

    @property
    def subagent_usage_accumulator(self) -> UsageAccumulator:
        """Usage incurred by built-in subagents and included in the agent total."""

        return self._subagent_usage_accumulator

    def enable_subagent_trajectory_capture(self) -> None:
        """Retain sessionless built-in subagent traces for live export."""

        self._capture_subagent_trajectories = True

    @property
    def subagent_trajectory_capture_enabled(self) -> bool:
        return self._capture_subagent_trajectories

    def record_subagent_trajectory(self, record: "TrajectoryRecord") -> None:
        self._subagent_trajectory_records.append(record)

    @property
    def subagent_trajectory_records(self) -> tuple["TrajectoryRecord", ...]:
        return tuple(self._subagent_trajectory_records)

    async def __call__(
        self,
        message: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
    ) -> str:
        """
        Make the agent callable to send messages.

        Args:
            message: Optional message to send to the agent

        Returns:
            The agent's response as a string
        """
        return await self.send(message)

    async def send(
        self,
        message: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
        request_params: RequestParams | None = None,
    ) -> str:
        """
        Convenience method to generate and return a string directly
        """
        response = await self.generate(message, request_params)
        return response.last_text() or ""

    def _normalize_request(
        self,
        messages: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
        request_params: RequestParams | None,
    ) -> tuple[list[PromptMessageExtended], RequestParams | None]:
        normalized = normalize_to_extended_list(messages)
        return normalized, self.llm.get_request_params(
            request_params
        ) if self.llm else request_params

    async def generate(
        self,
        messages: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> PromptMessageExtended:
        """
        Create a completion with the LLM using the provided messages.

        This method provides the friendly agent interface by normalizing inputs
        and delegating to generate_impl.

        Args:
            messages: Message(s) in various formats:
                - String: Converted to a user PromptMessageExtended
                - PromptMessage: Converted to PromptMessageExtended
                - PromptMessageExtended: Used directly
                - List of any combination of the above
            request_params: Optional parameters to configure the request
            tools: Optional list of tools available to the LLM

        Returns:
            The LLM's response as a PromptMessageExtended
        """
        multipart_messages, final_request_params = self._normalize_request(messages, request_params)
        if (
            multipart_messages
            and (target := history_export_target(multipart_messages[-1])) is not None
        ):
            # Export is local I/O, not a model turn. Don't admit it to the journal
            # or let it run inference hooks.
            use_history = (
                final_request_params.use_history
                if final_request_params is not None
                else self.config.use_history
            )
            return self._save_history_control(
                multipart_messages[:-1], target, use_history=use_history
            )

        with self._tracer.start_as_current_span(f"Agent: '{self._name}' generate"):
            async with invocation(self, multipart_messages, final_request_params):
                result = await self.generate_impl(multipart_messages, final_request_params, tools)
                _trace_outcome(result)
                return result

    def _save_history_control(
        self, messages: list[PromptMessageExtended], target: str, *, use_history: bool
    ) -> PromptMessageExtended:
        from fast_agent.mcp.prompt_serialization import save_messages
        from fast_agent.session.format import in_journal_store

        filename = target or f"{datetime.now():%y_%m_%d_%H_%M}-conversation.json"
        output_path = Path(filename).expanduser()
        if in_journal_store(output_path):
            raise ValueError("History export destination must be outside the journal store.")
        manager = self.context.session_manager if self.context else None
        if manager and output_path.resolve().is_relative_to(
            (manager.home_dir / "sessions").resolve()
        ):
            raise ValueError("History export destination must be outside the legacy session store.")
        history = self._message_history if use_history else self._template_prefix_messages()
        save_messages([*history, *messages], str(output_path))
        return PromptMessageExtended(
            role="assistant", content=[text_content(f"History saved to {filename}")]
        )

    async def generate_impl(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> PromptMessageExtended:
        """
        Implementation method for generate.

        Default implementation delegates to the attached LLM.
        Subclasses can override this to customize behavior while still
        benefiting from the message normalization in generate().

        Args:
            messages: Normalized list of PromptMessageExtended objects
            request_params: Optional parameters to configure the request
            tools: Optional list of tools available to the LLM

        Returns:
            The LLM's response as a PromptMessageExtended
        """
        response, _ = await self._generate_with_summary(messages, request_params, tools)
        return response

    async def apply_prompt_template(
        self,
        prompt_result: GetPromptResult,
        prompt_name: str,
    ) -> str:
        """
        Apply prompt template as persistent context for future conversations.
        Delegates to the attached LLM.

        Args:
            prompt_result: The GetPromptResult containing prompt messages
            prompt_name: The name of the prompt being applied

        Returns:
            String representation of the assistant's response if generated
        """
        from fast_agent.types import PromptMessageExtended

        llm = self._require_llm()

        multipart_messages = PromptMessageExtended.parse_get_prompt_result(prompt_result)
        for msg in multipart_messages:
            msg.is_template = True

        self._message_history = [copy_for_inference(msg) for msg in multipart_messages]

        return await llm.apply_prompt_template(prompt_result, prompt_name)

    async def apply_prompt(
        self,
        prompt: str | GetPromptResult,
        arguments: dict[str, str] | None = None,
        as_template: bool = False,
        namespace: str | None = None,
    ) -> str:
        """
        Default, provider-agnostic apply_prompt implementation.

        - If given a GetPromptResult, optionally store as template or generate once.
        - If given a string, treat it as plain user text and generate.

        Subclasses that integrate MCP servers should override this.
        """
        # If a prompt template object is provided
        if isinstance(prompt, GetPromptResult):
            namespaced_name = prompt_display_name(prompt, "template")
            if as_template:
                return await self.apply_prompt_template(prompt, namespaced_name)

            messages = PromptMessageExtended.from_get_prompt_result(prompt)
            async with invocation(self, messages, None):
                response = await self.generate_impl(messages, None)
                _trace_outcome(response)
                return response.first_text()

        # Otherwise treat the string as plain content (ignore arguments here)
        return await self.send(prompt)

    def clear(self, *, clear_prompts: bool = False) -> None:
        """Reset conversation state while optionally retaining applied prompt templates."""

        if not self._llm:
            return
        self._llm.clear(clear_prompts=clear_prompts)
        self._subagent_usage_accumulator.reset()
        self._subagent_trajectory_records.clear()
        self.cache_warmer.disarm()
        if clear_prompts:
            self._message_history = []
        else:
            template_prefix = self._template_prefix_messages()
            self._message_history = [copy_for_inference(msg) for msg in template_prefix]

    async def structured(
        self,
        messages: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
        model: type[ModelT],
        request_params: RequestParams | None = None,
    ) -> tuple[ModelT | None, PromptMessageExtended]:
        """
        Apply the prompt and return the result as a Pydantic model.

        This method provides the friendly agent interface by normalizing inputs
        and delegating to structured_impl.

        Args:
            messages: Message(s) in various formats:
                - String: Converted to a user PromptMessageExtended
                - PromptMessage: Converted to PromptMessageExtended
                - PromptMessageExtended: Used directly
                - List of any combination of the above
            model: The Pydantic model class to parse the result into
            request_params: Optional parameters to configure the LLM request

        Returns:
            A tuple of (parsed model instance or None, assistant response message)
        """
        multipart_messages, final_request_params = self._normalize_request(messages, request_params)

        with self._tracer.start_as_current_span(f"Agent: '{self._name}' structured"):
            async with invocation(self, multipart_messages, final_request_params, direct=True):
                result = await self.structured_impl(multipart_messages, model, final_request_params)
                _trace_outcome(result[1])
                return result

    async def structured_schema(
        self,
        messages: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
        schema: dict[str, Any],
        request_params: RequestParams | None = None,
    ) -> tuple[Any | None, PromptMessageExtended]:
        """
        Apply the prompt and return structured JSON validated against a raw schema.
        """
        multipart_messages, final_request_params = self._normalize_request(messages, request_params)

        with self._tracer.start_as_current_span(f"Agent: '{self._name}' structured_schema"):
            async with invocation(
                self, multipart_messages, final_request_params, structured_schema=True
            ):
                result = await self.structured_schema_impl(
                    multipart_messages,
                    schema,
                    final_request_params,
                )
                _trace_outcome(result[1])
                return result

    async def structured_impl(
        self,
        messages: list[PromptMessageExtended],
        model: type[ModelT],
        request_params: RequestParams | None = None,
    ) -> tuple[ModelT | None, PromptMessageExtended]:
        """
        Implementation method for structured.

        Default implementation delegates to the attached LLM.
        Subclasses can override this to customize behavior while still
        benefiting from the message normalization in structured().

        Args:
            messages: Normalized list of PromptMessageExtended objects
            model: The Pydantic model class to parse the result into
            request_params: Optional parameters to configure the LLM request

        Returns:
            A tuple of (parsed model instance or None, assistant response message)
        """
        result, _ = await self._with_reactive_compaction(
            messages,
            request_params,
            lambda: self._structured_with_summary(messages, model, request_params),
        )
        return result

    async def structured_schema_impl(
        self,
        messages: list[PromptMessageExtended],
        schema: dict[str, Any],
        request_params: RequestParams | None = None,
    ) -> tuple[Any | None, PromptMessageExtended]:
        """
        Implementation method for structured_schema.
        """
        result, _ = await self._with_reactive_compaction(
            messages,
            request_params,
            lambda: self._structured_schema_via_generate_with_summary(
                messages, schema, request_params
            ),
        )
        return result

    async def _with_reactive_compaction(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None,
        op: Callable[[], Awaitable[_ReactiveResultT]],
        *,
        steered: Sequence[PromptMessageExtended] = (),
    ) -> _ReactiveResultT:
        """Run an LLM operation with one-shot reactive compaction recovery on overflow."""
        try:
            return await op()
        except Exception as exc:
            if is_isolated_turn(self):
                raise
            pending = [*messages, *steered]
            if not await self._try_reactive_compaction(exc, pending, request_params):
                raise
            return await op()

    async def _try_reactive_compaction(
        self,
        error: Exception,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
    ) -> bool:
        """Attempt a single reactive compaction pass after an HTTP 400 context overflow.

        Returns True when compaction succeeded and the caller should retry once;
        returns False to let the original HTTP 400 propagate unchanged.
        """
        from fast_agent.config import CompactionSettings
        from fast_agent.context import get_current_context
        from fast_agent.history.compaction import (
            MID_TURN_RECENT_TOOL_EXCHANGES,
            CompactionError,
            CompactionSkipped,
            compact_conversation,
            estimate_tokens,
            persist_compacted_session,
        )
        from fast_agent.llm.compaction_support import (
            COMPACT_AT_MIN_TOKENS,
            CompactionSupport,
            extract_context_limit_from_error,
            is_context_length_overflow_error,
            resolve_compaction_support,
        )

        if not is_context_length_overflow_error(error):
            return False
        if self.config.tool_only:
            return False

        llm = self.llm
        if llm is None:
            return False

        final_request_params = llm.get_request_params(request_params)
        use_history = (
            final_request_params.use_history
            if final_request_params is not None
            else self.config.use_history
        )
        if not use_history:
            return False

        config = self.context.config if self.context else None
        if config is None:
            current = get_current_context()
            config = current.config if current else None
        settings = config.compaction if config is not None else None

        explicit_client = getattr(llm, "_compaction_mode", None) == "client"
        explicit_compact_at = llm.compact_at_override is not None
        if settings is None:
            if not (explicit_client or explicit_compact_at):
                return False
            settings = CompactionSettings()
        elif not (settings.auto or explicit_client or explicit_compact_at):
            return False

        sanitized_messages, _ = self._sanitize_messages_for_llm(messages)
        is_mid_turn = any(bool(msg.tool_results) for msg in sanitized_messages)
        pending_context_tokens = estimate_tokens(sanitized_messages)

        # Adaptive window ratchet: if the provider overflowed below our known
        # window (or reported a smaller max_model_len), ratchet down so this
        # compaction and future turns stay below the real ceiling.
        usage = self.usage_accumulator
        current_window = (
            usage.context_window_size
            if usage is not None
            else getattr(llm, "_context_window_override", None)
        )
        observed_prompt_tokens = (
            max(
                (usage.current_context_tokens or 0) if usage else 0,
                estimate_tokens(self._message_history),
            )
            + pending_context_tokens
        )
        reported_limit = extract_context_limit_from_error(error)
        ratcheted_window: int | None = None
        if reported_limit is not None:
            if current_window is None or reported_limit < current_window:
                ratcheted_window = reported_limit
        elif observed_prompt_tokens >= COMPACT_AT_MIN_TOKENS and (
            current_window is None or observed_prompt_tokens < current_window
        ):
            ratcheted_window = observed_prompt_tokens

        if ratcheted_window is not None:
            if hasattr(llm, "_context_window_override"):
                llm_any: Any = llm
                llm_any._context_window_override = ratcheted_window
            if usage is not None:
                usage.set_context_window_size(ratcheted_window)

        reactive_settings = (
            settings.model_copy(update={"strategy": "client"})
            if resolve_compaction_support(llm, settings) is CompactionSupport.IN_REQUEST
            else settings
        )

        try:
            await compact_conversation(
                self,
                settings=reactive_settings,
                recent_tool_exchanges=MID_TURN_RECENT_TOOL_EXCHANGES if is_mid_turn else None,
                pending_context_tokens=pending_context_tokens,
                trigger="reactive_overflow",
            )
        except (CompactionSkipped, CompactionError) as exc:
            logger.warning(
                "Reactive compaction could not recover from context overflow",
                data={"agent": self.name, "reason": str(exc)},
            )
            return False
        except Exception:
            logger.exception("Reactive compaction failed; surfacing original overflow error")
            return False

        try:
            await persist_compacted_session(self)
        except Exception:
            logger.debug("Failed to persist session after reactive compaction", exc_info=True)

        return True

    async def _generate_with_summary(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> tuple[PromptMessageExtended, RemovedContentSummary | None]:
        llm = self._require_llm()
        call_ctx = self._prepare_llm_call(messages, request_params)

        # One ledger for the logical step. Only expose it during provider attempts,
        # never to the auxiliary compaction request on the same LLM.
        steered: list[PromptMessageExtended] = []

        async def attempt() -> PromptMessageExtended:
            history = self._history_for_call(call_ctx)
            with capture_steering(self if call_ctx.persist_history else None, llm, steered):
                return await llm.generate(history, call_ctx.call_params, tools)

        response = None
        try:
            response = await self._with_reactive_compaction(
                messages, request_params, attempt, steered=steered
            )
        finally:
            # An applied steer has already left the queue. Keep the completed
            # prefix resumable even if compaction or the successor is cancelled.
            if call_ctx.persist_history and (response is not None or steered):
                self._persist_history(call_ctx.sanitized_messages, response, steered=steered)

        return response, call_ctx.summary

    async def _structured_with_summary(
        self,
        messages: list[PromptMessageExtended],
        model: type[ModelT],
        request_params: RequestParams | None = None,
    ) -> tuple[tuple[ModelT | None, PromptMessageExtended], RemovedContentSummary | None]:
        llm = self._require_llm()
        call_ctx = self._prepare_llm_call(messages, request_params)

        structured_result = await llm.structured(
            self._history_for_call(call_ctx), model, call_ctx.call_params
        )

        if call_ctx.persist_history:
            try:
                _, assistant_message = structured_result
                self._persist_history(call_ctx.sanitized_messages, assistant_message)
            except Exception:
                pass
        return structured_result, call_ctx.summary

    async def _structured_schema_via_generate_with_summary(
        self,
        messages: list[PromptMessageExtended],
        schema: dict[str, Any],
        request_params: RequestParams | None = None,
    ) -> tuple[tuple[Any | None, PromptMessageExtended], RemovedContentSummary | None]:
        llm = self._require_llm()
        normalized_schema = validate_json_schema_definition(schema)
        call_ctx = self._prepare_llm_call(messages, request_params)
        call_params = (call_ctx.call_params or RequestParams()).model_copy(
            update={"structured_schema": normalized_schema}
        )

        response = await llm.generate(
            self._history_for_call(call_ctx),
            call_params,
        )
        structured_result = llm.parse_structured_schema_response(
            response,
            normalized_schema,
        )

        if call_ctx.persist_history:
            try:
                _, assistant_message = structured_result
                self._persist_history(call_ctx.sanitized_messages, assistant_message)
            except Exception:
                pass
        return structured_result, call_ctx.summary

    async def _list_cached_tools(self) -> ListToolsResult:
        return await self.list_tools()

    async def warm_prompt_cache(
        self,
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> TurnUsage:
        """Re-send the conversation to refresh the provider prompt cache.

        History is unchanged. Callers hold a ``cache_warmer.keep_warm`` scope so
        this never overlaps a request of the agent's own.
        """
        call_ctx = self._prepare_llm_call([], request_params)
        history = self._history_for_call(call_ctx)
        if not any(message.role == "assistant" for message in history):
            raise PromptCacheWarmError("Nothing to keep warm: the conversation is empty.")
        if tools is None:
            tools = (await self._list_cached_tools()).tools
        return await self._require_llm().warm_cache(history, call_ctx.call_params, tools)

    def _prepare_llm_call(
        self, messages: list[PromptMessageExtended], request_params: RequestParams | None = None
    ) -> _CallContext:
        """Normalize template/history handling for both generate and structured."""
        capability_removals: list[CapabilityRemoval] | None = [] if run_trace.enabled() else None
        sanitized_messages, summary = self._sanitize_messages_for_llm(
            messages, capability_removals=capability_removals
        )
        self._timestamp_messages(sanitized_messages)
        final_request_params = self._require_llm().get_request_params(request_params)

        use_history = final_request_params.use_history if final_request_params else True
        call_params = final_request_params.model_copy() if final_request_params else None
        if call_params and not call_params.use_history:
            call_params.use_history = True

        if capability_removals:
            record_capability_removals(capability_removals)

        return _CallContext(
            call_params=call_params,
            persist_history=use_history,
            sanitized_messages=sanitized_messages,
            summary=summary,
        )

    def _history_for_call(self, call_ctx: _CallContext) -> list[PromptMessageExtended]:
        """Use current (possibly compacted) history with the original pending input."""
        base = (
            self._message_history if call_ctx.persist_history else self._template_prefix_messages()
        )
        return self._merge_trailing_tool_result_turn([*base, *call_ctx.sanitized_messages])

    @staticmethod
    def _merge_trailing_tool_result_turn(
        messages: list[PromptMessageExtended],
    ) -> list[PromptMessageExtended]:
        """Copy once per attempt, then fold a resumed tool result into the next user prompt."""
        # Providers must not mutate either committed history or the pending
        # input needed for persistence and reactive compaction retries.
        merged_messages = [copy_for_inference(msg) for msg in messages]
        if len(merged_messages) < 2:
            return merged_messages

        previous = merged_messages[-2]
        current = merged_messages[-1]
        if (
            previous.role != "user"
            or not previous.tool_results
            or current.role != "user"
            or current.tool_results
        ):
            return merged_messages

        merged_messages[-2] = PromptMessageExtended(
            role="user",
            content=list(current.content),
            tool_results=previous.tool_results,
            channels=merged_tool_result_channels(previous, current),
            phase=current.phase or previous.phase,
            is_template=previous.is_template and current.is_template,
        )
        merged_messages.pop()
        return merged_messages

    def _persist_history(
        self,
        sanitized_messages: list[PromptMessageExtended],
        assistant_message: PromptMessageExtended | None,
        *,
        steered: Sequence[PromptMessageExtended] = (),
    ) -> None:
        """Persist the last turn, including input-free provider follow-ups."""
        history_messages = [self._strip_removed_metadata(msg) for msg in sanitized_messages]
        history_messages.extend(self._strip_removed_metadata(msg) for msg in steered)
        if assistant_message is not None:
            history_messages.append(assistant_message.ensure_timestamp())
        self._message_history.extend(history_messages)
        self._history_commit_count += 1

    @staticmethod
    def _timestamp_messages(messages: list[PromptMessageExtended]) -> None:
        """Attach UTC wall-clock timestamps to new turn messages before LLM execution."""
        for message in messages:
            if message.timestamp is None:
                message.timestamp = datetime.now(timezone.utc)

    @staticmethod
    def _strip_removed_metadata(message: PromptMessageExtended) -> PromptMessageExtended:
        """Remove per-turn removed-content metadata before persisting to history."""
        msg_copy = copy_for_inference(message)
        if msg_copy.channels and FAST_AGENT_REMOVED_METADATA_CHANNEL in msg_copy.channels:
            channels = dict(msg_copy.channels)
            channels.pop(FAST_AGENT_REMOVED_METADATA_CHANNEL, None)
            msg_copy.channels = channels if channels else None
        return msg_copy

    def _sanitize_messages_for_llm(
        self,
        messages: list[PromptMessageExtended],
        *,
        capability_removals: list[CapabilityRemoval] | None = None,
    ) -> tuple[list[PromptMessageExtended], RemovedContentSummary | None]:
        """Filter out content blocks that the current model cannot tokenize."""
        if not messages:
            return [], None

        removed_blocks: list[_RemovedBlock] = []
        sanitized_messages: list[PromptMessageExtended] = []

        for message_index, message in enumerate(messages):
            sanitized, removed = self._sanitize_message_for_llm(message)
            sanitized_messages.append(sanitized)
            removed_blocks.extend(removed)
            if capability_removals is not None and removed:
                tool_results = message.tool_results or {}
                # Synthetic attachment continuations are separate messages;
                # mirror the staging batch's conservative exclusion policy.
                staged_error = FAST_AGENT_TOOL_MEDIA_MESSAGE in (message.channels or {}) and any(
                    result.is_error
                    for source in messages
                    for result in (source.tool_results or {}).values()
                )
                tool_indices = {tool_id: index for index, tool_id in enumerate(tool_results)}
                for item in removed:
                    tool_id = item.tool_id
                    result = tool_results[tool_id] if tool_id is not None else None
                    blocks = result.content if result is not None else message.content
                    capability_removals.append(
                        CapabilityRemoval(
                            # Lookup by occurrence on the original, not the sanitized copy.
                            block=blocks[item.ordinal],
                            ordinal=item.ordinal,
                            message_index=message_index,
                            source="tool" if result is not None else "user",
                            category=item.category,
                            tool_result_index=tool_indices[tool_id]
                            if tool_id is not None
                            else None,
                            tool_error=staged_error or bool(result is not None and result.is_error),
                            placeholder=item.placeholder,
                        )
                    )

        summary = self._build_removed_summary(removed_blocks)
        if summary:
            # Attach compact persisted alert flags and detailed metadata for UI usage.
            for msg in reversed(sanitized_messages):
                if msg.role == "user":
                    channels = dict(msg.channels or {})

                    alert_entries = list(channels.get(FAST_AGENT_ALERT_CHANNEL, []))
                    alert_entries.extend(self._build_alert_entries(summary))
                    channels[FAST_AGENT_ALERT_CHANNEL] = alert_entries

                    meta_entries = list(channels.get(FAST_AGENT_REMOVED_METADATA_CHANNEL, []))
                    meta_entries.extend(self._build_metadata_entries(removed_blocks))
                    channels[FAST_AGENT_REMOVED_METADATA_CHANNEL] = meta_entries
                    msg.channels = channels
                    break

        return sanitized_messages, summary

    def _sanitize_message_for_llm(
        self, message: PromptMessageExtended
    ) -> tuple[PromptMessageExtended, list[_RemovedBlock]]:
        """Return a sanitized copy of a message and any removed content blocks."""
        msg_copy = copy_for_inference(message)
        removed: list[_RemovedBlock] = []

        content = self._filter_block_list(msg_copy.content, removed, source="message")
        if removed:
            # Position bindings belong to the original layout. A new owner
            # keeps only unambiguous block identities after slots shift.
            msg_copy = msg_copy.model_copy(update={"content": content})

        if msg_copy.tool_results:
            new_tool_results: dict[str, CallToolResult] = {}
            for tool_id, tool_result in msg_copy.tool_results.items():
                original_blocks = list(tool_result.content or [])
                filtered_blocks = self._filter_block_list(
                    original_blocks,
                    removed,
                    source="tool_result",
                    tool_id=tool_id,
                )

                if filtered_blocks != original_blocks:
                    try:
                        updated_result = tool_result.model_copy(update={"content": filtered_blocks})
                    except AttributeError:
                        updated_result = CallToolResult(
                            content=filtered_blocks,
                            is_error=getattr(tool_result, "is_error", False),
                        )
                else:
                    updated_result = tool_result

                new_tool_results[tool_id] = updated_result

            msg_copy.tool_results = new_tool_results

        if removed:
            channels = dict(msg_copy.channels or {})
            error_entries = list(channels.get(FAST_AGENT_ERROR_CHANNEL, []))
            error_entries.extend(self._build_error_channel_entries(removed))
            channels[FAST_AGENT_ERROR_CHANNEL] = error_entries
            msg_copy.channels = channels

        return msg_copy, removed

    def _filter_block_list(
        self,
        blocks: Sequence[ContentBlock],
        removed: list[_RemovedBlock],
        *,
        source: str,
        tool_id: str | None = None,
    ) -> list[ContentBlock]:
        kept: list[ContentBlock] = []
        removed_in_this_call: list[_RemovedBlock] = []
        model_name = self.llm.model_name if self.llm else None
        model_display = model_name or "current model"

        for ordinal, block in enumerate(blocks):
            mime_type, category = self._extract_block_metadata(block)
            if self._block_supported(block, mime_type, category):
                kept.append(block)
            else:
                removed_block = _RemovedBlock(
                    category=category,
                    mime_type=mime_type,
                    source=source,
                    tool_id=tool_id,
                    block=block,
                    ordinal=ordinal,
                )
                removed.append(removed_block)
                removed_in_this_call.append(removed_block)

        # Only add placeholder if ALL content was removed (kept is empty)
        # This prevents ACP client hangs when content would be empty
        if not kept and removed_in_this_call:
            # Summarize what was removed
            removed_in_this_call[0].placeholder = True
            # Keep the provider-facing fallback text for embedded audio and video stable.
            categories = {
                "document" if r.category in ("audio", "video") else r.category
                for r in removed_in_this_call
            }
            category_label = ", ".join(self._category_label(c) for c in sorted(categories))
            placeholder = text_content(
                f"[{category_label} content was removed - "
                f"{model_display} does not support this content type]"
            )
            kept.append(placeholder)

        return kept

    def _block_supported(
        self,
        block: ContentBlock,
        mime_type: str | None,
        category: str,
    ) -> bool:
        """Determine if the current model can process a content block."""
        if category == "text":
            return True

        model_info = self.llm.model_info if self.llm else None
        if not model_info:
            return False

        resource_source = "link" if isinstance(block, ResourceLink) else "embedded"

        if mime_type:
            return model_info.supports_mime(mime_type, resource_source=resource_source)

        if category == "vision":
            return model_info.supports_vision

        if category == "document":
            return model_info.supports_document

        return False

    def _extract_block_metadata(self, block: ContentBlock) -> tuple[str | None, str]:
        """Infer the MIME type and high-level category for a content block."""
        if direct_metadata := self._direct_block_metadata(block):
            return direct_metadata

        if isinstance(block, EmbeddedResource):
            return self._embedded_resource_metadata(block)

        if isinstance(block, ResourceLink):
            mime = getattr(block, "mime_type", None)
            return mime, self._category_from_mime(mime)

        return None, "document"

    def _direct_block_metadata(
        self,
        block: ContentBlock,
    ) -> tuple[str | None, str] | None:
        if isinstance(block, TextContent):
            return "text/plain", "text"

        if isinstance(block, TextResourceContents):
            mime = getattr(block, "mime_type", None) or "text/plain"
            return mime, "text"

        if isinstance(block, ImageContent):
            mime = getattr(block, "mime_type", None) or "image/*"
            return mime, "vision"

        if isinstance(block, AudioContent):
            mime = normalize_mime_type(block.mime_type)
            if mime and mime.startswith("audio/") and mime != "audio/*":
                return block.mime_type, "audio"
            return None, "audio"

        return None

    def _embedded_resource_metadata(
        self,
        block: EmbeddedResource,
    ) -> tuple[str | None, str]:
        resource = getattr(block, "resource", None)
        mime = getattr(resource, "mime_type", None)
        if isinstance(resource, TextResourceContents):
            return mime or "text/plain", "text"
        return mime, self._category_from_mime(mime)

    @staticmethod
    def _category_from_mime(mime: str | None) -> str:
        if mime and mime.startswith("image/"):
            return "vision"
        if mime and is_text_mime_type(mime):
            return "text"
        media_type = normalize_mime_type(mime)
        if media_type and media_type.startswith(("audio/", "video/")):
            return media_type.split("/", 1)[0]
        return "document"

    def _build_error_channel_entries(self, removed: list[_RemovedBlock]) -> list[ContentBlock]:
        """Create informative entries for the error channel."""
        entries: list[ContentBlock] = []
        model_name = self.llm.model_name if self.llm else None
        model_display = model_name or "current model"

        for item in removed:
            mime_display = item.mime_type or "unknown"
            category_label = self._category_label(item.category)
            if item.source == "message":
                source_label = "user content"
            elif item.tool_id:
                source_label = f"tool result '{item.tool_id}'"
            else:
                source_label = "tool result"

            message = (
                f"Removed unsupported {category_label} {source_label} ({mime_display}) "
                f"before sending to {model_display}."
            )
            entries.append(text_content(message))
            entries.append(item.block)

        return entries

    def _build_metadata_entries(self, removed: list[_RemovedBlock]) -> list[ContentBlock]:
        entries: list[ContentBlock] = []
        for item in removed:
            metadata_text = text_content(
                json.dumps(
                    {
                        "type": "fast-agent-removed",
                        "category": item.category,
                        "mime_type": item.mime_type,
                        "source": item.source,
                        "tool_id": item.tool_id,
                    }
                )
            )
            entries.append(metadata_text)
        return entries

    def _build_alert_entries(self, summary: RemovedContentSummary) -> list[ContentBlock]:
        """Create compact persisted alert entries for toolbar classification."""
        payload = {
            "type": "unsupported_content_removed",
            "flags": sorted(summary.alert_flags),
            "categories": sorted(summary.counts),
            "handled": True,
        }
        return [text_content(json.dumps(payload))]

    def _build_removed_summary(self, removed: list[_RemovedBlock]) -> RemovedContentSummary | None:
        if not removed:
            return None

        counts = Counter(item.category for item in removed)
        category_mimes: dict[str, tuple[str, ...]] = {}
        mime_accumulator: dict[str, set[str]] = defaultdict(set)

        for item in removed:
            mime_accumulator[item.category].add(item.mime_type or "unknown")

        for category, mimes in mime_accumulator.items():
            category_mimes[category] = tuple(sorted(mimes))

        alert_flags = frozenset(
            flag
            for category in counts
            for flag in (self._category_to_flag(category),)
            if flag is not None
        )

        model_name = self.llm.model_name if self.llm else None
        model_display = model_name or "current model"

        category_order = ("vision", "document", "audio", "video", "other", "text")
        ordered_categories = [category for category in category_order if category in counts]
        ordered_categories.extend(category for category in counts if category not in category_order)
        segments = [
            self._removed_block_segment(
                count=counts[category],
                label=self._category_label(category),
                mime_types=category_mimes.get(category, ()),
            )
            for category in ordered_categories
        ]

        detail = "; ".join(segments) if segments else "unknown content"

        capability_note = ""
        if capabilities := sorted(
            category for category in counts if self._category_to_flag(category)
        ):
            capability_note = f" Missing capability: {', '.join(capabilities)}."

        message = (
            f"Removed unsupported content before sending to {model_display}: {detail}."
            f"{capability_note} Stored original content in '{FAST_AGENT_ERROR_CHANNEL}'."
        )

        return RemovedContentSummary(
            model_name=model_name,
            counts=dict(counts),
            category_mimes=category_mimes,
            alert_flags=alert_flags,
            message=message,
        )

    @staticmethod
    def _category_to_flag(category: str) -> str | None:
        mapping = {"text": "T", "document": "D", "vision": "V", "audio": "D", "video": "D"}
        return mapping.get(category)

    @staticmethod
    def _category_label(category: str) -> str:
        if category == "vision":
            return "vision"
        if category == "document":
            return "document"
        if category == "text":
            return "text"
        if category in ("audio", "video"):
            return category
        return "content"

    @staticmethod
    def _removed_block_segment(
        *,
        count: int,
        label: str,
        mime_types: tuple[str, ...],
    ) -> str:
        base = f"{count} {label} {plural_label(count, 'block')}"
        if not mime_types:
            return base
        return f"{base} ({', '.join(mime_types)})"

    @property
    def message_history(self) -> list[PromptMessageExtended]:
        """
        Return the agent's message history as PromptMessageExtended objects.

        This history can be used to transfer state between agents or for
        analysis and debugging purposes.

        Returns:
            List of PromptMessageExtended objects representing the conversation history
        """
        return self._message_history

    @property
    def template_messages(self) -> list[PromptMessageExtended]:
        """
        Return the template prefix of the message history.

        Templates are identified via the is_template flag and are expected to
        appear as a contiguous prefix of the history.
        """
        return [copy_for_inference(msg) for msg in self._template_prefix_messages()]

    def _template_prefix_messages(self) -> list[PromptMessageExtended]:
        """Return the leading messages marked as templates (non-copy)."""
        prefix: list[PromptMessageExtended] = []
        for msg in self._message_history:
            if msg.is_template:
                prefix.append(msg)
            else:
                break
        return prefix

    def load_message_history(
        self, messages: list[PromptMessageExtended] | None, *, clear_state: bool = False
    ) -> None:
        """Replace history, optionally resetting underlying conversation state first."""
        from fast_agent.history.compaction import normalize_compaction_notice

        if clear_state:
            self.clear(clear_prompts=True)
        msgs = messages or []
        self._message_history = [copy_for_inference(msg) for msg in msgs]
        for message in self._message_history:
            normalize_compaction_notice(message)

    def append_history(self, messages: list[PromptMessageExtended] | None) -> None:
        """Append messages to history as deep copies."""
        if not messages:
            return
        from fast_agent.history.compaction import normalize_compaction_notice

        for msg in messages:
            copied = copy_for_inference(msg)
            normalize_compaction_notice(copied)
            self._message_history.append(copied)

    def pop_last_message(self) -> PromptMessageExtended | None:
        """Remove and return the most recent message from the conversation history."""
        if not self._message_history:
            return None
        return self._message_history.pop()

    @property
    def usage_accumulator(self) -> UsageAccumulator | None:
        """
        Return the usage accumulator for tracking token usage across turns.

        Returns:
            UsageAccumulator object if LLM is attached, None otherwise
        """
        if self.llm:
            return self.llm.usage_accumulator
        return None

    @property
    def llm(self) -> FastAgentLLMProtocol | None:
        return self._llm

    def _require_llm(self) -> FastAgentLLMProtocol:
        """Return the attached LLM, raising if not yet attached."""
        if self._llm is None:
            raise RuntimeError(f"Agent '{self._name}' has no LLM attached")
        return self._llm

    # --- Default MCP-facing convenience methods (no-op for plain LLM agents) ---

    async def list_prompts(self, namespace: str | None = None) -> Mapping[str, list[Prompt]]:
        """Default: no prompts; return empty mapping."""
        return {}

    async def get_prompt(
        self,
        prompt_name: str,
        arguments: dict[str, str] | None = None,
        namespace: str | None = None,
    ) -> GetPromptResult:
        """Default: prompts unsupported; return empty GetPromptResult."""
        return GetPromptResult(description="", messages=[])

    async def list_resources(self, namespace: str | None = None) -> Mapping[str, list[str]]:
        """Default: no resources; return empty mapping."""
        return {}

    async def list_tools(self) -> ListToolsResult:
        """Default: no tools; return empty ListToolsResult."""
        return ListToolsResult(tools=[])

    async def list_mcp_tools(self, namespace: str | None = None) -> Mapping[str, list[Tool]]:
        """Default: no tools; return empty mapping."""
        return {}

    async def get_resource(
        self, resource_uri: str, namespace: str | None = None
    ) -> ReadResourceResult:
        """Default: resources unsupported; raise capability error."""
        raise NotImplementedError("Resources are not supported by this agent")

    async def with_resource(
        self,
        prompt_content: str | PromptMessage | PromptMessageExtended,
        resource_uri: str,
        namespace: str | None = None,
    ) -> str:
        """Default: ignore resource, just send the prompt content."""
        return await self.send(prompt_content)

    @property
    def provider(self) -> Provider:
        return self._require_llm().provider

    def _merge_request_params(
        self,
        base_params: RequestParams | None,
        override_params: RequestParams | None,
        model_override: str | None = None,
    ) -> RequestParams | None:
        """
        Merge request parameters with proper precedence.

        Args:
            base_params: Base parameters (lower precedence)
            override_params: Override parameters (higher precedence)
            model_override: Optional model name to override

        Returns:
            Merged RequestParams or None if both inputs are None
        """
        if not base_params and not override_params:
            return None

        if not base_params:
            result = override_params.model_copy() if override_params else None
        else:
            result = base_params.model_copy()
            if override_params:
                # Merge only the explicitly set values from override_params
                for k, v in override_params.model_dump(exclude_unset=True).items():
                    if v is not None or k == "streaming_timeout":
                        setattr(result, k, v)

        # Apply model override if specified
        if model_override and result:
            result.model = model_override

        return result

    async def agent_card(self) -> "AgentCard":
        """
        Return an A2A card describing this Agent
        """
        from fast_agent.agents.agent_card import build_fast_agent_card

        return build_fast_agent_card(
            name=self._name,
            description=self.config.description or self.instruction,
            skills=[],
        )

    async def run_tools(
        self,
        request: PromptMessageExtended,
        request_params: RequestParams | None = None,
    ) -> PromptMessageExtended:
        return request

    async def show_assistant_message(
        self,
        message: PromptMessageExtended,
        bottom_items: list[str] | None = None,
        highlight_items: str | list[str] | None = None,
        max_item_length: int | None = None,
        name: str | None = None,
        model: str | None = None,
        additional_message: "Text | None" = None,
        render_markdown: bool | None = None,
        show_hook_indicator: bool | None = None,
        render_message: bool = True,
        show_reprint_banner: bool = False,
    ) -> None:
        pass
