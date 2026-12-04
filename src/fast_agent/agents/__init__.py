"""
Fast Agent - Agent implementations and workflow patterns.

This module re-exports agent classes with lazy imports to avoid circular
dependencies during package initialization while preserving a clean API:

    from fast_agent.agents import McpAgent, ToolAgent, LlmAgent
"""

from typing import TYPE_CHECKING

from fast_agent import _lazy_export
from fast_agent.agents.agent_types import AgentConfig

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "LlmAgent": (".llm_agent", "LlmAgent"),
    "LlmDecorator": (".llm_decorator", "LlmDecorator"),
    "ToolAgent": (".tool_agent", "ToolAgent"),
    "McpAgent": (".mcp_agent", "McpAgent"),
    "ChainAgent": (".workflow.chain_agent", "ChainAgent"),
    "EvaluatorOptimizerAgent": (
        ".workflow.evaluator_optimizer",
        "EvaluatorOptimizerAgent",
    ),
    "IterativePlanner": (".workflow.iterative_planner", "IterativePlanner"),
    "ParallelAgent": (".workflow.parallel_agent", "ParallelAgent"),
    "RouterAgent": (".workflow.router_agent", "RouterAgent"),
}


def __getattr__(name: str):
    return _lazy_export(__name__, _LAZY_EXPORTS, name)


if TYPE_CHECKING:  # pragma: no cover - type checking only
    from .llm_agent import LlmAgent
    from .llm_decorator import LlmDecorator
    from .mcp_agent import McpAgent
    from .tool_agent import ToolAgent
    from .workflow.chain_agent import ChainAgent
    from .workflow.evaluator_optimizer import (
        EvaluatorOptimizerAgent,
    )
    from .workflow.iterative_planner import IterativePlanner
    from .workflow.parallel_agent import ParallelAgent
    from .workflow.router_agent import RouterAgent


__all__ = [
    # Types
    "AgentConfig",
    # Workflow agents
    "ChainAgent",
    "EvaluatorOptimizerAgent",
    "IterativePlanner",
    # Core agents
    "LlmAgent",
    "LlmDecorator",
    "McpAgent",
    "ParallelAgent",
    "RouterAgent",
    "ToolAgent",
]
