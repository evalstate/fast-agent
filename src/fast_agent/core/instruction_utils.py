"""Shared helpers for instruction template resolution."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from fast_agent.core.instruction_refresh import (
    McpInstructionCapable,
    RenderedInstructionProcessor,
    build_instruction,
    lists_server_tools,
    ptc_instructions_for,
    resolve_instruction_skill_manifests,
)
from fast_agent.core.prompt_templates import herdr_instructions
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.tools.file_read_access import SKILL_READER_FILE_READS, FileReadAccess

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.core.instruction_refresh import ConfiguredMcpInstructionCapable
    from fast_agent.interfaces import FastAgentLLMProtocol

INTERNAL_AGENT_CARD_SENTINEL = "(internal)"


@runtime_checkable
class InstructionTemplateCapable(Protocol):
    """Authoritative refresh source, before shared context rendering.

    Agents that compose workflow instructions must include that generated content
    here. Neither the raw config nor the last rendered instruction can reconstruct
    it reliably during context refresh.
    """

    @property
    def instruction_template(self) -> str: ...


@runtime_checkable
class InstructionContextCapable(Protocol):
    @property
    def instruction_context(self) -> dict[str, str]: ...

    def set_instruction_context(self, context: dict[str, str]) -> None: ...


class InstructionContextAgent(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def instruction(self) -> str: ...

    @property
    def agent_type(self) -> object: ...

    @property
    def config(self) -> "AgentConfig": ...

    def set_instruction(self, instruction: str) -> None: ...


@runtime_checkable
class HerdrInstructionAgent(Protocol):
    @property
    def herdr_role(self) -> str: ...


@runtime_checkable
class LlmInstructionContextAgent(InstructionContextAgent, Protocol):
    @property
    def llm(self) -> "FastAgentLLMProtocol | None": ...


def _normalize_agent_type_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, Enum) and isinstance(value.value, str):
        return value.value
    if isinstance(value, str):
        return value
    return str(value)


def _resolve_agent_card_paths(agent: InstructionContextAgent) -> tuple[str, str]:
    source_path = agent.config.source_path
    if source_path is None:
        return INTERNAL_AGENT_CARD_SENTINEL, INTERNAL_AGENT_CARD_SENTINEL

    path = source_path if isinstance(source_path, Path) else Path(str(source_path))
    expanded = path.expanduser()
    try:
        resolved = expanded.resolve()
    except OSError:
        resolved = expanded
    return str(resolved), str(resolved.parent)


def _resolve_model_specific(agent: InstructionContextAgent) -> str:
    if isinstance(agent, LlmInstructionContextAgent) and agent.llm is not None:
        resolved_model = agent.llm.resolved_model
        model_params = resolved_model.model_params
        if model_params is not None:
            return model_params.model_specific or ""
        if resolved_model.profile_name is not None:
            return ""

    config_model = agent.config.model
    if config_model is None:
        return ""

    from fast_agent.core.exceptions import ModelConfigError
    from fast_agent.llm.model_factory import ModelFactory

    try:
        resolved = ModelFactory.resolve_model_spec(config_model)
    except ModelConfigError:
        return ModelDatabase.get_model_specific(config_model)
    if resolved.model_params is not None:
        return resolved.model_params.model_specific or ""
    if resolved.profile_name is not None:
        return ""
    return ModelDatabase.get_model_specific(config_model)


def build_agent_instruction_context(
    agent: InstructionContextAgent,
    base_context: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Merge shared template context with per-agent metadata placeholders."""
    context = dict(base_context or {})

    agent_name = agent.name or agent.config.name
    config = agent.config

    agent_type = _normalize_agent_type_value(agent.agent_type)
    if not agent_type:
        agent_type = _normalize_agent_type_value(config.agent_type)

    card_path, card_dir = _resolve_agent_card_paths(agent)

    context["agentName"] = agent_name
    context["agentType"] = agent_type
    context["agentCardPath"] = card_path
    context["agentCardDir"] = card_dir
    context["modelName"] = ""
    context["modelProvider"] = ""
    if isinstance(agent, LlmInstructionContextAgent) and agent.llm is not None:
        context["modelName"] = agent.llm.model_name or ""
        context["modelProvider"] = agent.llm.provider.config_name
    context["model_specific"] = _resolve_model_specific(agent)
    context["ptcInstructions"] = ptc_instructions_for(agent)
    # Never reuse a coordinator's instructions for another agent or a detached clone.
    context["herdrInstructions"] = ""
    if context.get("executionEnvironmentKind") == "local" and isinstance(
        agent, HerdrInstructionAgent
    ):
        context["herdrInstructions"] = herdr_instructions(agent.herdr_role)
    return context


def get_instruction_template(agent: InstructionContextAgent) -> str | None:
    if isinstance(agent, InstructionTemplateCapable):
        return agent.instruction_template

    instruction = agent.config.instruction
    if isinstance(instruction, str) and instruction:
        return instruction

    instruction_value = agent.instruction
    if isinstance(instruction_value, str) and instruction_value:
        return instruction_value
    return None


async def apply_instruction_context(
    agents: Iterable[InstructionContextAgent],
    context_vars: Mapping[str, str],
) -> None:
    for agent in agents:
        template = get_instruction_template(agent)
        if template is None:
            continue
        resolved_context = build_agent_instruction_context(agent, context_vars)
        aggregator = None
        tool_filters = None
        skill_manifests = None
        skill_read_access: FileReadAccess = SKILL_READER_FILE_READS
        if isinstance(agent, InstructionContextCapable):
            agent.set_instruction_context(dict(resolved_context))
        if isinstance(agent, McpInstructionCapable):
            configured_agent = cast("ConfiguredMcpInstructionCapable", agent)
            aggregator = agent.aggregator
            tool_filters = configured_agent.config.tools
            skill_manifests = resolve_instruction_skill_manifests(
                configured_agent,
                configured_agent.skill_manifests,
            )
            skill_read_access = configured_agent.skill_read_access

        resolved = await build_instruction(
            template,
            aggregator=aggregator,
            tool_filters=tool_filters,
            skill_manifests=skill_manifests,
            skill_read_access=skill_read_access,
            context=dict(resolved_context),
            source=agent.name,
            include_tool_names=lists_server_tools(agent),
        )
        if isinstance(agent, RenderedInstructionProcessor):
            resolved = agent.process_rendered_instruction(resolved)
        if resolved is None or resolved == agent.instruction:
            continue

        agent.set_instruction(resolved)
