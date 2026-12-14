"""Shared helpers to summarize tool metadata for rendering."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from fast_agent.commands.model_capabilities import (
    resolve_web_fetch_enabled,
    resolve_web_fetch_supported,
    resolve_web_search_enabled,
    resolve_web_search_supported,
    resolve_x_search_enabled,
    resolve_x_search_supported,
)
from fast_agent.commands.summary_utils import JsonObject, json_object, optional_string
from fast_agent.history.tool_activities import tool_invocation_counts
from fast_agent.interfaces import (
    AgentBackedToolProvider,
    CardToolProvider,
    FastAgentLLMProtocol,
    LlmCapableProtocol,
)
from fast_agent.mcp.app_integrations import (
    APP_INTEGRATION_KIND_KEY,
    APP_INTEGRATION_RESOURCE_URI_KEY,
    AppIntegrationKind,
)
from fast_agent.mcp.common import get_server_name, is_namespaced_name
from fast_agent.tools.tool_sources import TOOL_SOURCE_LABELS, ToolSource, tool_source
from fast_agent.tools.tool_surface import (
    ProgrammaticSurface,
    SurfaceTool,
    ToolExposure,
    ToolSurface,
)
from fast_agent.utils.action_normalization import enabled_disabled_label
from fast_agent.utils.text import strip_to_none

PROVIDER_HOSTED_SUFFIX = "provider-hosted"
PROVIDER_MANAGED_CONNECTOR_SUFFIX = "provider-managed connector"
PROVIDER_MANAGED_MCP_SUFFIX = "provider-managed MCP"
TOOL_ACTIVITY_HELP = (
    "Calls are counted from retained agent history. Seen means the signature is in context. "
    "Direct MCP aliases may not match the listed tool name."
)

if TYPE_CHECKING:
    from collections import Counter

    from mcp_types import Tool

    from fast_agent.interfaces import FastAgentLLMProtocol
    from fast_agent.mcp.provider_management import (
        ProviderManagedMCPAttachment,
        ProviderManagedMCPState,
    )


@dataclass(slots=True)
class ToolSummary:
    name: str
    title: str | None
    description: str | None
    args: list[str] | None
    suffix: str | None
    template: str | None
    is_mcp: bool = False
    group: str = "local"
    """Source grouping label, e.g. ``orders (MCP)`` or ``Shell``."""
    exposure: ToolExposure = ToolExposure.MODEL
    context_tokens: int | None = None
    direct_reason: str | None = None
    python_name: str | None = None
    signature: str | None = None
    large: bool = False
    deferred: bool = False
    """A PTC function left out of the code tool description, found through ``search_tools``."""
    late: bool = False
    """A PTC function added after the code tool description was first sent."""
    stub_tokens: int = 0
    source: str | None = None
    seen: bool = False
    changed: bool = False
    call_count: int = 0


@dataclass(frozen=True, slots=True)
class ToolsListing:
    """Tools grouped by how the model reaches them."""

    model: list[ToolSummary]
    programmatic: list[ToolSummary]
    provider: list[ProviderToolSummary]
    ptc: ProgrammaticSurface | None = None

    @property
    def is_empty(self) -> bool:
        return not (self.model or self.programmatic or self.provider)

    @property
    def model_tokens(self) -> int:
        return sum(summary.context_tokens or 0 for summary in self.model)

    @property
    def upfront(self) -> list[ToolSummary]:
        """PTC functions whose stubs are in the code tool description."""
        return [summary for summary in self.programmatic if not summary.deferred]

    @property
    def deferred(self) -> list[ToolSummary]:
        """PTC functions found through ``search_tools`` or attached with ``^tool:`` mentions."""
        return [summary for summary in self.programmatic if summary.deferred]

    @property
    def programmatic_tokens(self) -> int:
        """Tokens the upfront stubs add to the code tool description."""
        return sum(summary.context_tokens or 0 for summary in self.upfront)

    @property
    def deferred_tokens(self) -> int:
        """Tokens of the deferred stubs, loaded only on demand."""
        return sum(summary.stub_tokens for summary in self.deferred)

    @property
    def large_programmatic(self) -> list[ToolSummary]:
        return [summary for summary in self.programmatic if summary.large]

    def programmatic_groups(self) -> list[tuple[str, list[ToolSummary]]]:
        """Upfront functions grouped by their source label."""
        return _grouped(self.upfront, key=lambda summary: summary.group)

    def deferred_groups(self) -> list[tuple[str, list[ToolSummary]]]:
        """Deferred functions grouped by source, the ``server`` that ``search_tools`` filters."""
        return _grouped(self.deferred, key=lambda summary: summary.source or summary.group)


def _grouped(
    summaries: list[ToolSummary], *, key: Callable[[ToolSummary], str]
) -> list[tuple[str, list[ToolSummary]]]:
    groups: dict[str, list[ToolSummary]] = {}
    for summary in summaries:
        groups.setdefault(key(summary), []).append(summary)
    return list(groups.items())


@dataclass(slots=True)
class ProviderToolSummary:
    name: str
    enabled: bool | None
    description: str
    suffix: str = PROVIDER_HOSTED_SUFFIX


@dataclass(frozen=True, slots=True)
class _ToolNameSets:
    card: set[str]
    agent_backed: set[str]

    def classification_candidates(self) -> tuple[tuple[set[str], str], ...]:
        return (
            (self.card, "(Card Function)"),
            (self.agent_backed, "(Subagent)"),
        )


@dataclass(frozen=True, slots=True)
class _ProviderToolDescriptor:
    name: str
    supported: "Callable[[FastAgentLLMProtocol | None], bool]"
    enabled: "Callable[[FastAgentLLMProtocol | None], bool]"
    description: str


PROVIDER_HOSTED_TOOL_DESCRIPTORS: tuple[_ProviderToolDescriptor, ...] = (
    _ProviderToolDescriptor(
        name="web_search",
        supported=resolve_web_search_supported,
        enabled=resolve_web_search_enabled,
        description="Provider-hosted web search tool.",
    ),
    _ProviderToolDescriptor(
        name="web_fetch",
        supported=resolve_web_fetch_supported,
        enabled=resolve_web_fetch_enabled,
        description="Provider-hosted web fetch tool.",
    ),
    _ProviderToolDescriptor(
        name="x_search",
        supported=resolve_x_search_supported,
        enabled=resolve_x_search_enabled,
        description="Provider-hosted X search tool.",
    ),
)


@dataclass(frozen=True, slots=True)
class _ToolClassification:
    suffix: str | None
    is_mcp: bool = False


@runtime_checkable
class _ProviderManagedMCPStateCapable(Protocol):
    @property
    def provider_managed_mcp_state(self) -> "ProviderManagedMCPState": ...


def _provider_managed_description(
    *,
    base_description: str,
    allowlist: tuple[str, ...] | None,
) -> str:
    if allowlist is None:
        return f"{base_description}; tools loaded by provider"
    if not allowlist:
        return f"{base_description}; no allowed tools configured"
    return base_description


def provider_tool_state_label(enabled: bool | None) -> str:
    if enabled is None:
        return "Unknown"
    return enabled_disabled_label(enabled)


def provider_tool_status_label(summary: ProviderToolSummary) -> str:
    return f"{summary.suffix}, {provider_tool_state_label(summary.enabled)}"


def _provider_managed_summary(
    *,
    name: str,
    enabled: bool,
    description: str,
    suffix: str,
) -> ProviderToolSummary:
    return ProviderToolSummary(
        name=name,
        enabled=enabled,
        description=description,
        suffix=suffix,
    )


def _provider_managed_attachment_summaries(
    attachment: "ProviderManagedMCPAttachment",
    *,
    allowlist: tuple[str, ...] | None,
) -> list[ProviderToolSummary]:
    suffix = (
        PROVIDER_MANAGED_CONNECTOR_SUFFIX
        if attachment.connector_id is not None
        else PROVIDER_MANAGED_MCP_SUFFIX
    )
    base_description = optional_string(attachment.server_description)
    if base_description is None:
        base_description = (
            f"OpenAI connector {attachment.connector_id}"
            if attachment.connector_id is not None
            else "Provider-managed MCP server"
        )

    description = _provider_managed_description(
        base_description=base_description,
        allowlist=allowlist,
    )

    if allowlist:
        return [
            _provider_managed_summary(
                name=f"{attachment.server_name}/{tool_name}",
                enabled=True,
                description=description,
                suffix=suffix,
            )
            for tool_name in allowlist
        ]

    return [
        _provider_managed_summary(
            name=attachment.server_name,
            enabled=allowlist != (),
            description=description,
            suffix=suffix,
        )
    ]


def _agent_llm(agent: object) -> FastAgentLLMProtocol | None:
    if isinstance(agent, LlmCapableProtocol):
        return agent.llm
    return None


def _provider_managed_tool_summaries(agent: object) -> list[ProviderToolSummary]:
    llm = _agent_llm(agent)
    if llm is None:
        return []

    if not isinstance(llm, _ProviderManagedMCPStateCapable):
        return [
            ProviderToolSummary(
                name="provider_managed_mcp",
                enabled=None,
                description="Provider-managed MCP state is unavailable for this model.",
                suffix=PROVIDER_MANAGED_MCP_SUFFIX,
            )
        ]

    state = llm.provider_managed_mcp_state
    summaries: list[ProviderToolSummary] = []
    for attachment in state.attachments:
        summaries.extend(
            _provider_managed_attachment_summaries(
                attachment,
                allowlist=state.tool_allowlists.get(attachment.server_name),
            )
        )

    return summaries


def _provider_hosted_tool_summary(
    descriptor: _ProviderToolDescriptor,
    llm: FastAgentLLMProtocol | None,
) -> ProviderToolSummary | None:
    if not descriptor.supported(llm):
        return None

    enabled = descriptor.enabled(llm)
    if not enabled:
        return None
    return ProviderToolSummary(
        name=descriptor.name,
        enabled=enabled,
        description=descriptor.description,
    )


def build_provider_tool_summaries(agent: object) -> list[ProviderToolSummary]:
    llm = _agent_llm(agent)
    summaries = []
    for descriptor in PROVIDER_HOSTED_TOOL_DESCRIPTORS:
        summary = _provider_hosted_tool_summary(descriptor, llm)
        if summary is not None:
            summaries.append(summary)
    summaries.extend(
        summary for summary in _provider_managed_tool_summaries(agent) if summary.enabled is True
    )
    return summaries


def _string_set(value: object) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {item for item in value if isinstance(item, str)}


def _format_tool_args(schema: Mapping[str, object] | None) -> list[str] | None:
    if not schema:
        return None

    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        return None

    required = _string_set(schema.get("required"))

    arg_list = [
        f"{prop_name}*" if prop_name in required else prop_name
        for prop_name in properties
        if isinstance(prop_name, str)
    ]

    return arg_list or None


def _tool_meta(tool: "Tool") -> JsonObject:
    """Return MCP tool metadata, working around upstream model access quirks."""
    if tool.meta:
        return json_object(tool.meta)
    return json_object(tool.model_dump().get("meta"))


def _collect_tool_name_sets(agent: object) -> _ToolNameSets:
    card_tool_names = set(agent.card_tool_names) if isinstance(agent, CardToolProvider) else set()
    agent_tool_names = (
        set(agent.agent_backed_tools.keys())
        if isinstance(agent, AgentBackedToolProvider)
        else set()
    )
    return _ToolNameSets(card=card_tool_names, agent_backed=agent_tool_names)


def _classify_tool(
    name: str,
    source: ToolSource | None,
    tool_name_sets: _ToolNameSets,
) -> _ToolClassification:
    for names, suffix in tool_name_sets.classification_candidates():
        if name in names:
            return _ToolClassification(suffix=suffix)
    if source is not None:
        return _ToolClassification(suffix=f"({TOOL_SOURCE_LABELS[source]})")
    if is_namespaced_name(name):
        return _ToolClassification(suffix="(MCP)", is_mcp=True)
    return _ToolClassification(suffix=None)


def _append_tool_suffix(suffix: str | None, label: str) -> str:
    return f"{suffix} {label}" if suffix else label


def _append_app_tool_suffixes(suffix: str | None, meta: Mapping[str, object]) -> str | None:
    app_kind = meta.get(APP_INTEGRATION_KIND_KEY)
    if app_kind == AppIntegrationKind.OPENAI_APPS_SDK:
        suffix = _append_tool_suffix(suffix, "(OpenAI Apps SDK)")
    elif app_kind == AppIntegrationKind.MCP_APPS:
        suffix = _append_tool_suffix(suffix, "(MCP Apps)")
    return suffix


def _tool_group(name: str, classification: _ToolClassification) -> str:
    if classification.is_mcp:
        return f"{get_server_name(name)} (MCP)"
    if classification.suffix is not None:
        return classification.suffix.strip("()")
    return "local"


def _summarize_tool(tool: Tool, tool_name_sets: _ToolNameSets) -> ToolSummary:
    meta = _tool_meta(tool)
    classification = _classify_tool(tool.name, tool_source(tool), tool_name_sets)
    return ToolSummary(
        name=tool.name,
        title=tool.title,
        description=strip_to_none(tool.description),
        args=_format_tool_args(tool.input_schema),
        suffix=_append_app_tool_suffixes(classification.suffix, meta),
        template=optional_string(meta.get(APP_INTEGRATION_RESOURCE_URI_KEY)),
        is_mcp=classification.is_mcp,
        group=_tool_group(tool.name, classification),
    )


def build_tool_summaries(agent: object, tools: list[Tool]) -> list[ToolSummary]:
    tool_name_sets = _collect_tool_name_sets(agent)
    summaries = [_summarize_tool(tool, tool_name_sets) for tool in tools]
    return sorted(summaries, key=lambda summary: summary.is_mcp)


def _summarize_surface_tool(
    surface_tool: SurfaceTool,
    tool_name_sets: _ToolNameSets,
    *,
    code_tool_name: str | None,
    call_count: int,
) -> ToolSummary:
    summary = _summarize_tool(surface_tool.tool, tool_name_sets)
    if surface_tool.tool.name == code_tool_name:
        summary.suffix = "(PTC)"
        summary.group = "PTC"
    summary.exposure = surface_tool.exposure
    summary.context_tokens = surface_tool.context_tokens
    summary.direct_reason = surface_tool.direct_reason
    summary.python_name = surface_tool.python_name
    summary.signature = surface_tool.signature
    summary.large = surface_tool.large
    summary.deferred = surface_tool.deferred
    summary.late = surface_tool.late
    summary.stub_tokens = surface_tool.stub_tokens
    summary.source = surface_tool.source
    summary.seen = surface_tool.seen
    summary.changed = surface_tool.changed
    summary.call_count = call_count
    return summary


def agent_tool_invocation_counts(agent: object) -> Counter[str]:
    """Read the active agent's retained history, including any restored messages."""
    return tool_invocation_counts(getattr(agent, "message_history", None) or ())


def format_tool_calls(count: int) -> str:
    return f"{count:,} {'call' if count == 1 else 'calls'}"


def tool_activity_badges(*, seen: bool, call_count: int, changed: bool = False) -> str:
    """Compact independent indicators; zero calls are only shown in tool details."""
    state = "changed" if changed else ("seen" if seen else "")
    if not call_count:
        return state
    calls = format_tool_calls(call_count)
    return f"{state} · {calls}" if state else calls


def build_tools_listing(agent: object, surface: ToolSurface) -> ToolsListing:
    tool_name_sets = _collect_tool_name_sets(agent)
    code_tool_name = surface.programmatic.tool_name if surface.programmatic else None
    call_counts = agent_tool_invocation_counts(agent)

    def summaries(exposure: ToolExposure) -> list[ToolSummary]:
        built = [
            _summarize_surface_tool(
                tool,
                tool_name_sets,
                code_tool_name=code_tool_name,
                call_count=call_counts[tool.tool.name],
            )
            for tool in surface.exposed(exposure)
        ]
        return sorted(built, key=lambda summary: summary.is_mcp)

    return ToolsListing(
        model=summaries(ToolExposure.MODEL),
        programmatic=summaries(ToolExposure.PROGRAMMATIC),
        provider=build_provider_tool_summaries(agent),
        ptc=surface.programmatic,
    )


def ptc_settings_label(ptc: ProgrammaticSurface, *, verbose: bool = False) -> str:
    from fast_agent.ptc.vocabulary import PTC_VOCABULARY_VERSION

    parts = [f"Code mode · {ptc.tool_name}"]
    if ptc.vocabulary != PTC_VOCABULARY_VERSION:
        parts.append("⚠ legacy function names (shell.ptc.function_names: profile, comparison only)")
    if verbose and ptc.tool_format == "freeform":
        parts.append("freeform input")
    if ptc.type_check:
        parts.append("type-checked")
    parts.append(f"limits {ptc.max_duration_seconds:g}s · {ptc.max_memory_mb} MB")
    return " · ".join(parts)


def code_tool_description(listing: ToolsListing) -> str:
    count = len(listing.upfront)
    noun = "function" if count == 1 else "functions"
    description = f"Runs Python that calls the {count} {noun} listed below."
    if deferred := len(listing.deferred):
        verb = "is" if deferred == 1 else "are"
        description += f" {deferred} more {verb} found with search_tools."
    return description


def format_token_estimate(tokens: int) -> str:
    """Format a rough token estimate, e.g. ``~950 tokens`` or ``~1.7k tokens``."""
    if tokens < 1000:
        return f"~{tokens} tokens"
    return f"~{tokens / 1000:.1f}".removesuffix(".0") + "k tokens"
