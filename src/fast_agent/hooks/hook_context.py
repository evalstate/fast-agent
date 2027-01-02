"""HookContext provides a rich context object passed to card hooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.context import Context
    from fast_agent.interfaces import AgentProtocol, FastAgentLLMProtocol
    from fast_agent.llm.usage_tracking import UsageAccumulator
    from fast_agent.types import RequestParams


class HookRunner(Protocol):
    """Protocol for tool runners used by hooks."""

    @property
    def iteration(self) -> int: ...

    @property
    def request_params(self) -> "RequestParams | None": ...


@runtime_checkable
class DeltaMessageHookRunner(Protocol):
    @property
    def delta_messages(self) -> list["PromptMessageExtended"]: ...


class HookAgentProtocol(Protocol):
    """Agent surface required by hook context helpers."""

    @property
    def name(self) -> str: ...

    @property
    def message_history(self) -> list["PromptMessageExtended"]: ...

    def load_message_history(self, messages: list["PromptMessageExtended"] | None) -> None: ...

    @property
    def usage_accumulator(self) -> "UsageAccumulator | None": ...

    @property
    def context(self) -> "Context | None": ...

    @property
    def llm(self) -> "FastAgentLLMProtocol | None": ...

    @property
    def config(self) -> "AgentConfig": ...

    @property
    def agent_registry(self) -> "Mapping[str, AgentProtocol] | None": ...

    def get_agent(self, name: str) -> "AgentProtocol | None": ...


class NestedToolMessage(PromptMessageExtended):
    """Single-call hook input, never appended to conversation history."""

    parent_tool_call_id: str


@dataclass
class HookContext:
    """
    Rich context passed to card hooks.

    Provides access to the tool runner, agent, current message, and helper
    methods for common operations like history manipulation.

    Example usage in a hook function:
        async def my_hook(ctx: HookContext) -> None:
            print(f"Iteration {ctx.iteration}: {len(ctx.message_history)} messages")
            if ctx.is_turn_complete:
                # Manipulate history after turn completes
                history = ctx.message_history
                # ... modify history ...
                ctx.load_message_history(trimmed_history)
    """

    runner: HookRunner
    agent: HookAgentProtocol
    message: PromptMessageExtended
    hook_type: str  # "before_llm_call", "after_llm_call", "after_turn_complete", etc.
    message_history_override: list[PromptMessageExtended] | None = None

    @property
    def agent_name(self) -> str:
        """Name of the agent running this hook."""
        return self.agent.name

    @property
    def iteration(self) -> int:
        """Current iteration number in the tool loop."""
        return self.runner.iteration

    @property
    def is_nested_tool_call(self) -> bool:
        """Whether the current tool hook is for a call from sandbox code."""
        return isinstance(self.message, NestedToolMessage)

    @property
    def parent_tool_call_id(self) -> str | None:
        """The model-issued sandbox call ID, for both phases of a nested tool call."""
        if isinstance(self.message, NestedToolMessage):
            return self.message.parent_tool_call_id
        return None

    @property
    def is_turn_complete(self) -> bool:
        """Whether the turn is complete (stop_reason is not TOOL_USE)."""
        return self.message.stop_reason not in (LlmStopReason.TOOL_USE, None)

    @property
    def message_history(self) -> list[PromptMessageExtended]:
        """Get the agent's current message history."""
        if self.message_history_override is not None:
            return self.message_history_override
        return self.agent.message_history

    @property
    def usage(self) -> "UsageAccumulator | None":
        """Return the usage accumulator when available (token stats)."""
        return self.agent.usage_accumulator

    @property
    def request_params(self) -> "RequestParams | None":
        """Return current turn request params when available."""
        return self.runner.request_params

    @property
    def delta_messages(self) -> list["PromptMessageExtended"]:
        """Return messages staged for the next LLM call when available."""
        if isinstance(self.runner, DeltaMessageHookRunner):
            return self.runner.delta_messages
        return []

    @property
    def agent_registry(self) -> "Mapping[str, AgentProtocol] | None":
        """Return the active agent registry when configured."""
        return self.agent.agent_registry

    @property
    def context(self) -> "Context | None":
        """Return the agent's context if available."""
        return self.agent.context

    def get_agent(self, name: str) -> "AgentProtocol | None":
        """Lookup another agent by name when a registry is available."""
        return self.agent.get_agent(name)

    def load_message_history(self, messages: list[PromptMessageExtended]) -> None:
        """Replace the agent's message history with the given messages."""
        self.agent.load_message_history(messages)
