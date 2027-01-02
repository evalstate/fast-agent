"""Bind a runner to its isolated or application-owned session turn."""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fast_agent.agents.agent_types import AgentType
from fast_agent.core.queued_input import queued_input_source

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator

    from mcp_types import CallToolResult

    from fast_agent.agents.llm_decorator import LlmDecorator
    from fast_agent.session.journal.turn import Turn
    from fast_agent.types import PromptMessageExtended, RequestParams


@dataclass(slots=True)
class _Owner:
    agent: object
    completed: dict[str, CallToolResult] = field(default_factory=dict)
    managed: Turn | None = None


_owner: ContextVar[_Owner | None] = ContextVar("turn_owner", default=None)

# These coordinators do not append their delegated turns to their own history.
# Their child invocations can still be admitted independently.
_WORKFLOW_COORDINATORS = frozenset(
    {
        AgentType.CHAIN,
        AgentType.EVALUATOR_OPTIMIZER,
        AgentType.ITERATIVE_PLANNER,
        AgentType.MAKER,
        AgentType.ORCHESTRATOR,
        AgentType.PARALLEL,
        AgentType.ROUTER,
    }
)


@contextmanager
def isolated_turn(agent: object) -> Generator[dict[str, CallToolResult]]:
    """The host controls inputs, auxiliary calls, compaction and interruptions."""
    owner = _Owner(agent)
    token = _owner.set(owner)
    try:
        with queued_input_source(agent, lambda: []):
            yield owner.completed
    finally:
        _owner.reset(token)


def is_isolated_turn(agent: object) -> bool:
    owner = _owner.get()
    return owner is not None and owner.agent is agent and owner.managed is None


def managed_turn(agent: object) -> Turn | None:
    owner = _owner.get()
    return owner.managed if owner is not None and owner.agent is agent else None


def use_history(params: RequestParams | None, *, default: bool) -> bool:
    """An unrelated request override must not turn history on for a stateless agent."""
    if params is not None and "use_history" in params.model_fields_set:
        return params.use_history
    return default


@asynccontextmanager
async def invocation(
    agent: LlmDecorator,
    messages: list[PromptMessageExtended],
    params: RequestParams | None,
    *,
    direct: bool = False,
    structured_schema: bool = False,
) -> AsyncGenerator[None]:
    """Use the normal runner, including hooks and queued input, with durable boundaries."""
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.agents.tool_agent import ToolAgent

    if (
        isinstance(agent, LlmAgent)
        and (
            agent.agent_type not in _WORKFLOW_COORDINATORS
            # The inherited raw-schema path runs the coordinator's own model.
            or (
                structured_schema
                and type(agent).structured_schema_impl is LlmAgent.structured_schema_impl
            )
        )
        and agent.session_history_persistence_enabled
        and not is_isolated_turn(agent)
        and not agent.config.tool_only
        and use_history(params, default=agent.config.use_history)
    ):
        context = agent.context
        manager = context.session_manager if context is not None else None
        config = context.config if context is not None else None
        if context is None and isinstance(agent, ToolAgent):
            # Match the hook's explicit process manager for standalone ToolAgent
            # callers. Never initialize a new global context or borrow an ACP owner.
            from pathlib import Path

            from fast_agent.config import get_settings
            from fast_agent.session.session_manager import get_session_manager

            try:
                manager = get_session_manager(cwd=Path.cwd())
            except RuntimeError:
                pass
            else:
                config = get_settings()
        if (
            manager is not None
            and config is not None
            and config.session_history
            and not config._fast_agent_no_home
        ):
            from fast_agent.session.journal.managed_turn import admitted

            owner = _Owner(agent)
            async with admitted(
                agent,
                manager,
                messages,
                owner.completed,
                direct=direct or not isinstance(agent, ToolAgent),
            ) as turn:
                owner.managed = turn
                token = _owner.set(owner)
                try:
                    yield
                finally:
                    _owner.reset(token)
            return

    from fast_agent import trace

    with trace.invocation(agent.name, messages):
        yield


def record_tool_completion(agent: object, call: str, result: CallToolResult) -> None:
    """Preserve returned calls in completion order if the batch is interrupted."""
    owner = _owner.get()
    if owner is not None and owner.agent is agent:
        owner.completed[call] = result
