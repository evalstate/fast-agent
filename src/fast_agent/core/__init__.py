"""
Core interfaces for fast-agent.

Public API:
- `Core`: The core application container
- `AgentApp`: Container for interacting with agents
- `FastAgent`: High-level, decorator-driven application class
- `DecoratorMixin`: Mixin providing decorator methods (@agent, @router, etc.)
- `DefaultHarnessApp`: Default harness app boundary for UI/protocol adapters

Note: Agent decorators are accessed via FastAgent instances, e.g.:
    fast = FastAgent("my-app")
    @fast.agent(name="my-agent")
    async def main(): ...

Exports are resolved lazily to avoid circular imports during package init.
"""

from typing import TYPE_CHECKING

from fast_agent import _lazy_export

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AgentApp": (".agent_app", "AgentApp"),
    "AgentRuntimeEnvironment": (".harness_app", "AgentRuntimeEnvironment"),
    "AppOpenRequest": (".harness_app", "AppOpenRequest"),
    "Core": (".core_app", "Core"),
    "DefaultHarnessApp": (".harness_app", "DefaultHarnessApp"),
    "DefaultHarnessAppSession": (".harness_app", "DefaultHarnessAppSession"),
    "FastAgent": (".fastagent", "FastAgent"),
    "HarnessApp": (".harness_app", "HarnessApp"),
    "HarnessAppContext": (".harness_app", "HarnessAppContext"),
    "HarnessAppFactory": (".harness_app", "HarnessAppFactory"),
    "HarnessAppSession": (".harness_app", "HarnessAppSession"),
    "HarnessSessionProvider": (".harness_app", "HarnessSessionProvider"),
    "HarnessSessionsAppProvider": (".harness_app", "HarnessSessionsAppProvider"),
    "load_harness_app": (".harness_app", "load_harness_app"),
    "DecoratorMixin": (".direct_decorators", "DecoratorMixin"),
    "RuntimeAgent": (".harness_app", "RuntimeAgent"),
    "RuntimeSkills": (".harness_app", "RuntimeSkills"),
    "RuntimeTools": (".harness_app", "RuntimeTools"),
}


def __getattr__(name: str):
    return _lazy_export(__name__, _LAZY_EXPORTS, name)


if TYPE_CHECKING:  # pragma: no cover - typing aid only
    from .agent_app import AgentApp
    from .core_app import Core
    from .direct_decorators import DecoratorMixin
    from .fastagent import FastAgent
    from .harness_app import (
        AgentRuntimeEnvironment,
        AppOpenRequest,
        DefaultHarnessApp,
        DefaultHarnessAppSession,
        HarnessApp,
        HarnessAppContext,
        HarnessAppFactory,
        HarnessAppSession,
        HarnessSessionProvider,
        HarnessSessionsAppProvider,
        RuntimeAgent,
        RuntimeSkills,
        RuntimeTools,
        load_harness_app,
    )


__all__ = [
    "AgentApp",
    "AgentRuntimeEnvironment",
    "AppOpenRequest",
    "Core",
    "DecoratorMixin",
    "DefaultHarnessApp",
    "DefaultHarnessAppSession",
    "FastAgent",
    "HarnessApp",
    "HarnessAppContext",
    "HarnessAppFactory",
    "HarnessAppSession",
    "HarnessSessionProvider",
    "HarnessSessionsAppProvider",
    "load_harness_app",
    "RuntimeAgent",
    "RuntimeSkills",
    "RuntimeTools",
]
