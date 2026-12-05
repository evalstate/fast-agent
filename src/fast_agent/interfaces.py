"""
Generic Fast Agent protocol interfaces and types.

These are provider- and transport-agnostic and can be safely imported
without pulling in MCP-specific code, helping to avoid circular imports.
"""

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Protocol,
    TypeVar,
    runtime_checkable,
)

from mcp_types import (
    GetPromptResult,
    ListToolsResult,
    Prompt,
    PromptMessage,
    ReadResourceResult,
    Tool,
)
from pydantic import BaseModel
from rich.text import Text

from fast_agent.event_progress import ProgressAction
from fast_agent.llm.compaction_support import CompactAt, CompactionSupport, NativeCompaction
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting, ReasoningEffortSpec
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.text_verbosity import TextVerbosityLevel, TextVerbositySpec
from fast_agent.llm.usage_tracking import TurnUsage, UsageAccumulator
from fast_agent.types import PromptMessageExtended, RequestParams

if TYPE_CHECKING:
    from a2a.types import AgentCard

    from fast_agent.acp.acp_aware_mixin import ACPCommand, ACPModeInfo
    from fast_agent.acp.acp_context import ACPContext
    from fast_agent.agents.agent_types import AgentConfig, AgentType
    from fast_agent.agents.tool_runner import HistoryRollbackState, ToolRunnerHooks
    from fast_agent.context import Context
    from fast_agent.llm.model_info import ModelInfo
    from fast_agent.llm.resolved_model import ResolvedModelSpec
    from fast_agent.mcp.background_wake import BackgroundWake
    from fast_agent.mcp.provider_management import ProviderManagedMCPState
    from fast_agent.plugins.models import PluginToolSpec
    from fast_agent.tools.execution_environment import ShellRuntimeInfo

__all__ = [
    "ACPAwareProtocol",
    "AgentBackedToolProvider",
    "AgentProtocol",
    "BackgroundWakeCapable",
    "CardToolProvider",
    "FastAgentLLMProtocol",
    "LLMFactoryProtocol",
    "LlmAgentProtocol",
    "LlmCapableProtocol",
    "MessageHistoryAgentProtocol",
    "ModelDumpable",
    "ModelFactoryFunctionProtocol",
    "ModelT",
    "PluginToolsAware",
    "ShellRuntimeInfoProvider",
    "ShellRuntimeProvider",
    "StreamingAgentProtocol",
    "ToolRunnerHookCapable",
    "TurnCancellationStateCapable",
]


ModelT = TypeVar("ModelT", bound=BaseModel)


class MessageHistoryAgentProtocol(Protocol):
    """Protocol for agents that support message history operations."""

    @property
    def name(self) -> str: ...

    @property
    def message_history(self) -> list[PromptMessageExtended]: ...

    def load_message_history(self, messages: list[PromptMessageExtended] | None) -> None: ...


class LLMFactoryProtocol(Protocol):
    """Protocol for LLM factory functions that create FastAgentLLM instances."""

    def __call__(self, agent: "AgentProtocol", **kwargs: Any) -> "FastAgentLLMProtocol": ...


class ModelFactoryFunctionProtocol(Protocol):
    """Returns an LLM Model Factory for the specified model string"""

    def __call__(self, model: str | None = None) -> LLMFactoryProtocol: ...


@runtime_checkable
class FastAgentLLMProtocol(Protocol):
    """Protocol defining the interface for LLMs"""

    async def structured_schema(
        self,
        messages: list[PromptMessageExtended],
        schema: dict[str, Any],
        request_params: RequestParams | None = None,
    ) -> tuple[Any | None, PromptMessageExtended]: ...

    def parse_structured_schema_response(
        self,
        message: PromptMessageExtended,
        schema: dict[str, Any],
    ) -> tuple[Any | None, PromptMessageExtended]: ...

    async def structured(
        self,
        messages: list[PromptMessageExtended],
        model: type[ModelT],
        request_params: RequestParams | None = None,
    ) -> tuple[ModelT | None, PromptMessageExtended]: ...

    async def generate(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> PromptMessageExtended: ...

    async def apply_prompt_template(
        self, prompt_result: "GetPromptResult", prompt_name: str
    ) -> str: ...

    def get_request_params(
        self,
        request_params: RequestParams | None = None,
    ) -> RequestParams: ...

    def resolve_structured_tool_policy(
        self,
        request_params: RequestParams,
    ) -> Literal["always", "defer", "no_tools"]: ...

    def resolve_managed_process_poll_folding(
        self,
        request_params: RequestParams,
    ) -> bool: ...

    @property
    def cache_retention_seconds(self) -> int | None: ...

    @property
    def warms_cache_mid_turn(self) -> bool: ...

    @property
    def warm_cache_reports_cache_use(self) -> bool: ...

    async def warm_cache(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> TurnUsage: ...

    default_request_params: RequestParams
    instruction: str | None
    run_model_base_url: str | None
    verb: str | ProgressAction | None

    def add_stream_listener(
        self, listener: Callable[[StreamChunk], None]
    ) -> Callable[[], None]: ...

    def add_tool_stream_listener(
        self, listener: Callable[[str, dict[str, Any] | None], None]
    ) -> Callable[[], None]: ...

    def chat_turn(self) -> int: ...

    @property
    def message_history(self) -> list[PromptMessageExtended]: ...

    def pop_last_message(self) -> PromptMessageExtended | None: ...

    @property
    def usage_accumulator(self) -> UsageAccumulator | None: ...

    @property
    def websocket_turn_indicator(self) -> str | None: ...

    @property
    def provider(self) -> Provider: ...

    @property
    def model_name(self) -> str | None: ...

    @property
    def model_info(self) -> "ModelInfo | None": ...

    @property
    def resolved_model(self) -> "ResolvedModelSpec": ...

    def clear(self, *, clear_prompts: bool = False) -> None: ...

    def set_reasoning_effort(self, setting: ReasoningEffortSetting | None) -> None: ...

    @property
    def reasoning_effort(self) -> ReasoningEffortSetting | None: ...

    @property
    def reasoning_effort_spec(self) -> ReasoningEffortSpec | None: ...

    def set_text_verbosity(self, value: TextVerbosityLevel | None) -> None: ...

    @property
    def text_verbosity(self) -> TextVerbosityLevel | None: ...

    @property
    def text_verbosity_spec(self) -> TextVerbositySpec | None: ...

    def set_web_search_enabled(self, value: bool | None) -> None: ...

    @property
    def web_search_supported(self) -> bool: ...

    @property
    def web_search_enabled(self) -> bool: ...

    def set_x_search_enabled(self, value: bool | None) -> None: ...

    @property
    def x_search_supported(self) -> bool: ...

    @property
    def x_search_enabled(self) -> bool: ...

    def set_web_fetch_enabled(self, value: bool | None) -> None: ...

    @property
    def web_fetch_supported(self) -> bool: ...

    @property
    def web_fetch_enabled(self) -> bool: ...

    def set_task_budget_tokens(self, value: int | None) -> None: ...

    @property
    def task_budget_supported(self) -> bool: ...

    @property
    def task_budget_tokens(self) -> int | None: ...

    def set_service_tier(self, value: Literal["fast", "flex", "ultrafast"] | None) -> None: ...

    @property
    def service_tier_supported(self) -> bool: ...

    @property
    def available_service_tiers(self) -> tuple[Literal["fast", "flex", "ultrafast"], ...]: ...

    @property
    def service_tier(self) -> Literal["fast", "flex", "ultrafast"] | None: ...

    @property
    def compaction_support(self) -> CompactionSupport: ...

    @property
    def compact_at_override(self) -> CompactAt | None: ...

    @property
    def default_compact_at(self) -> CompactAt | None: ...

    async def native_compaction(
        self, messages: list[PromptMessageExtended]
    ) -> NativeCompaction: ...

    @property
    def provider_managed_mcp_state(self) -> "ProviderManagedMCPState": ...

    def set_provider_managed_mcp_state(self, state: "ProviderManagedMCPState") -> None: ...


@runtime_checkable
class LlmCapableProtocol(Protocol):
    """Protocol for objects exposing a public attached LLM."""

    @property
    def llm(self) -> FastAgentLLMProtocol | None: ...


@runtime_checkable
class LlmAgentProtocol(LlmCapableProtocol, Protocol):
    """Protocol defining the minimal interface for LLM agents."""

    @property
    def name(self) -> str: ...

    @property
    def agent_type(self) -> "AgentType": ...

    async def initialize(self) -> None: ...

    async def shutdown(self) -> None: ...

    async def set_model(self, model: str | None) -> None: ...

    def clear(self, *, clear_prompts: bool = False) -> None: ...

    def pop_last_message(self) -> PromptMessageExtended | None: ...


@runtime_checkable
class AgentProtocol(LlmAgentProtocol, Protocol):
    """Standard agent interface with flexible input types."""

    async def __call__(
        self,
        message: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
    ) -> str: ...

    async def send(
        self,
        message: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
        request_params: RequestParams | None = None,
    ) -> str: ...

    async def generate(
        self,
        messages: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
        request_params: RequestParams | None = None,
    ) -> PromptMessageExtended: ...

    async def structured(
        self,
        messages: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
        model: type[ModelT],
        request_params: RequestParams | None = None,
    ) -> tuple[ModelT | None, PromptMessageExtended]: ...

    async def structured_schema(
        self,
        messages: str
        | PromptMessage
        | PromptMessageExtended
        | Sequence[str | PromptMessage | PromptMessageExtended],
        schema: dict[str, Any],
        request_params: RequestParams | None = None,
    ) -> tuple[Any | None, PromptMessageExtended]: ...

    @property
    def message_history(self) -> list[PromptMessageExtended]: ...

    @property
    def usage_accumulator(self) -> UsageAccumulator | None: ...

    async def apply_prompt(
        self,
        prompt: str | GetPromptResult,
        arguments: dict[str, str] | None = None,
        as_template: bool = False,
        namespace: str | None = None,
    ) -> str: ...

    async def get_prompt(
        self,
        prompt_name: str,
        arguments: dict[str, str] | None = None,
        namespace: str | None = None,
    ) -> GetPromptResult: ...

    async def list_prompts(self, namespace: str | None = None) -> Mapping[str, list[Prompt]]: ...

    async def list_resources(self, namespace: str | None = None) -> Mapping[str, list[str]]: ...

    async def list_mcp_tools(self, namespace: str | None = None) -> Mapping[str, list[Tool]]: ...

    async def list_tools(self) -> ListToolsResult: ...

    async def get_resource(
        self, resource_uri: str, namespace: str | None = None
    ) -> ReadResourceResult: ...

    async def with_resource(
        self,
        prompt_content: str | PromptMessage | PromptMessageExtended,
        resource_uri: str,
        namespace: str | None = None,
    ) -> str: ...

    async def agent_card(self) -> "AgentCard": ...

    async def initialize(self) -> None: ...

    async def shutdown(self) -> None: ...

    async def run_tools(
        self,
        request: PromptMessageExtended,
        request_params: RequestParams | None = None,
    ) -> PromptMessageExtended: ...

    async def show_assistant_message(
        self,
        message: PromptMessageExtended,
        bottom_items: list[str] | None = None,
        highlight_items: str | list[str] | None = None,
        max_item_length: int | None = None,
        name: str | None = None,
        model: str | None = None,
        additional_message: Text | None = None,
        render_markdown: bool | None = None,
        show_hook_indicator: bool | None = None,
        render_message: bool = True,
        show_reprint_banner: bool = False,
    ) -> None: ...

    async def attach_llm(
        self,
        llm_factory: LLMFactoryProtocol,
        model: str | None = None,
        request_params: RequestParams | None = None,
        **additional_kwargs,
    ) -> FastAgentLLMProtocol: ...

    @property
    def initialized(self) -> bool: ...

    @property
    def instruction(self) -> str: ...

    config: "AgentConfig"

    @property
    def context(self) -> "Context | None": ...

    def set_instruction(self, instruction: str) -> None: ...


@runtime_checkable
class ModelDumpable(Protocol):
    """Protocol for Pydantic-style objects exposing ``model_dump``."""

    def model_dump(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class ShellRuntimeInfoProvider(Protocol):
    """Protocol for shell runtimes exposing environment metadata."""

    def runtime_info(self) -> "ShellRuntimeInfo": ...


@runtime_checkable
class ShellRuntimeProvider(Protocol):
    """Optional capability for agents exposing a shell runtime."""

    @property
    def shell_runtime(self) -> object | None: ...


@runtime_checkable
class AgentBackedToolProvider(Protocol):
    """Optional capability for agents exposing other agents as tools."""

    @property
    def agent_backed_tools(self) -> Mapping[str, LlmAgentProtocol]: ...


@runtime_checkable
class CardToolProvider(Protocol):
    """Optional capability for agents exposing card-sourced tool names."""

    @property
    def card_tool_names(self) -> Collection[str]: ...


@runtime_checkable
class PluginToolsAware(Protocol):
    """Optional capability for agents that accept live plugin tool updates."""

    def set_plugin_tools(
        self,
        specs: Sequence["PluginToolSpec"],
        *,
        config: Mapping[str, Mapping[str, object]] | None = None,
        force_reload: bool = False,
    ) -> None: ...


@runtime_checkable
class ToolRunnerHookCapable(Protocol):
    """Optional capability for agents to expose ToolRunner hooks."""

    @property
    def tool_runner_hooks(self) -> "ToolRunnerHooks | None": ...

    @tool_runner_hooks.setter
    def tool_runner_hooks(self, value: "ToolRunnerHooks | None") -> None: ...


@runtime_checkable
class TurnCancellationStateCapable(Protocol):
    """Optional capability for agents to expose last-turn cancellation state."""

    @property
    def last_turn_cancelled(self) -> bool: ...

    @property
    def last_turn_cancel_reason(self) -> str: ...

    @property
    def last_turn_history_state(self) -> "HistoryRollbackState | None": ...

    def record_last_turn_cancellation(
        self,
        *,
        reason: str,
        rollback_state: "HistoryRollbackState",
    ) -> None: ...

    def clear_last_turn_cancellation(self) -> None: ...


@runtime_checkable
class BackgroundWakeCapable(Protocol):
    """Canonical protocol for agents exposing unified background wake coordination."""

    @property
    def background_wake(self) -> "BackgroundWake": ...


@runtime_checkable
class StreamingAgentProtocol(AgentProtocol, Protocol):
    """Optional extension for agents that expose LLM streaming callbacks."""

    def add_stream_listener(
        self, listener: Callable[[StreamChunk], None]
    ) -> Callable[[], None]: ...

    def add_tool_stream_listener(
        self, listener: Callable[[str, dict[str, Any] | None], None]
    ) -> Callable[[], None]: ...


@runtime_checkable
class ACPAwareProtocol(Protocol):
    """
    Protocol for agents that can be ACP-aware.

    This protocol defines the interface for agents that can check whether
    they're running in ACP mode and access ACP features when available.

    Agents implementing this protocol can:
    - Check if they're in ACP mode via `is_acp_mode`
    - Access ACP context via `acp` property
    - Declare slash commands via `acp_commands` property

    The ACPAwareMixin provides a concrete implementation of this protocol.
    """

    @property
    def acp(self) -> "ACPContext | None":
        """Get the ACP context if available."""
        ...

    @property
    def is_acp_mode(self) -> bool:
        """Check if the agent is running in ACP mode."""
        ...

    @property
    def acp_commands(self) -> dict[str, "ACPCommand"]:
        """
        Declare slash commands this agent exposes via ACP.

        Returns a dict mapping command names to ACPCommand instances.
        Commands are queried dynamically when the agent is the active mode.
        """
        ...

    def acp_mode_info(self) -> "ACPModeInfo | None":
        """
        Optional ACP mode metadata (name/description) for client display.
        """
        ...
