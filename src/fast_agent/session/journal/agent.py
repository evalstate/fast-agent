"""Single-agent journal host, separate from the application lifecycle."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import QuietDisplay
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import (
    CompactionSettings,
    LoggerSettings,
    MCPSettings,
    ProgrammaticToolCallingSettings,
    Settings,
    apply_isolation,
    deep_merge,
    load_implicit_settings,
    load_yaml_mapping,
)
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.core.model_resolution import resolve_model_reference
from fast_agent.llm.fastagent_llm import FastAgentLLM
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider_types import Provider

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path


def _settings(workspace: Path, home: Path | None) -> tuple[Settings, Path]:
    # get_settings() discovers plugins and caches the result process-wide.
    # Use the same YAML/secrets precedence but only admit model configuration.
    config, discovery = load_implicit_settings(start_path=workspace, home=home)
    merged = deep_merge(config, load_yaml_mapping(discovery.secrets_path))
    keys = {provider.config_name.replace("-", "_") for provider in Provider}
    keys.update(("huggingface", "model_references", "llm_retries", "provider_tls_trust", "ptc"))
    settings = Settings(
        _env_file=workspace / ".env",
        **{key: value for key, value in merged.items() if key in keys},
    )
    apply_isolation(settings)
    settings.mcp = MCPSettings()
    settings.cache_warm.auto = False
    settings.compaction = CompactionSettings(auto=False)
    # Journal chat exposes only the checked sandbox. Respect explicit denials
    # even when this agent forces type checking and canonical names.
    policy = settings.ptc
    settings.ptc = ProgrammaticToolCallingSettings(
        # The local sandbox has no Windows filesystem adapter. Do not
        # implicitly request it; an explicit request still fails closed.
        enabled=policy.enabled if policy.enabled is not None else os.name == "posix",
        function_persistence=policy.function_persistence
        if policy.allows_session_helpers
        else "off",
    )
    settings.logger = LoggerSettings(
        type="none", progress_display=False, show_chat=False, show_tools=False, streaming="none"
    )
    assert discovery.home is not None
    return settings, discovery.home.path


@asynccontextmanager
async def dedicated_agent(
    name: str, *, model: str, workspace: Path, home: Path | None = None
) -> AsyncGenerator[McpAgent]:
    """Yield a fresh journal-only agent; only an explicit turn may contact the model."""
    workspace = workspace.resolve(strict=True)
    settings, home = _settings(workspace, home)
    # An invalid explicit reference must not silently select another provider.
    selection = resolve_model_reference(model, settings.model_references)
    resolved = ModelFactory.resolve_model_spec(selection)
    # Overlay discovery is process-scoped, not session-scoped. Never borrow
    # another workspace's endpoint or let an overlay turn passthrough into a call.
    if overlay := resolved.overlay:
        if overlay.name == "passthrough":
            raise ModelConfigError("A model overlay cannot replace offline passthrough")
        if not overlay.manifest_path.resolve().is_relative_to(home):
            raise ModelConfigError("Model overlay is outside this workspace's fast-agent home")
    factory = ModelFactory.create_factory_for_resolved_model(resolved)
    config = AgentConfig(
        name,
        model=selection,
        cwd=workspace,
        instruction="You are a helpful AI Agent.\n\n{{model_specific}}\n{{ptcInstructions}}",
        skills=[],
        mcp_skills=False,
        shell=False,
        herdr=False,
    )
    context = Context(config=settings, no_shell=True)
    agent = McpAgent(config, context=context, connection_persistence=False)
    agent.set_session_history_persistence_enabled(False)
    try:
        await agent.initialize()
        # Hosted tools bypass the owner's local sandbox dispatch check.
        llm = await agent.attach_llm(factory, web_search=False, web_fetch=False, x_search=False)
        agent.display = QuietDisplay(config=settings)
        if isinstance(llm, FastAgentLLM):
            llm.display = agent.display
        await agent.list_tools()
        if settings.ptc.enabled is False and agent._ptc.runtime() is not None:
            raise ModelConfigError("Model selection cannot enable PTC against workspace policy")
        yield agent
    finally:
        await agent.shutdown()
