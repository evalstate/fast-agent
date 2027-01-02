"""Collaborating coordinator owning programmatic tool calling (PTC) state and execution."""

import asyncio
import fnmatch
import os
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, TypeAlias

from fastmcp.tools import FunctionTool
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent import trace
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.subagent_labels import requested_subagent_display_label
from fast_agent.agents.tool_loop_progress import notify_tool_start
from fast_agent.commands.model_capabilities import resolve_resolved_model
from fast_agent.constants import (
    BUILTIN_SUBAGENT_TOOL_NAME,
    DEFAULT_PTC_OUTPUT_BYTE_LIMIT,
    EVENTS_TOOL_NAME,
)
from fast_agent.context import Context
from fast_agent.core.exceptions import AgentConfigError, ModelConfigError
from fast_agent.core.logging.logger import Logger
from fast_agent.interfaces import FastAgentLLMProtocol
from fast_agent.llm.model_database import ModelParameters
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.resolved_model import ResolvedModelSpec
from fast_agent.mcp.common import get_server_name, is_namespaced_name
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp.tasks_manager import use_mcp_task_call_mode
from fast_agent.mcp.tool_execution_handler import ToolExecutionHandler
from fast_agent.mcp.tool_result_spool import store_tool_result
from fast_agent.ptc import PTC_TOOL_NAME, ProgrammaticToolRuntime
from fast_agent.ptc.catalog import (
    AGENTS_SOURCE,
    CARD_SOURCE,
    TOOL_SOURCES_FINGERPRINT_META,
    TOOL_SOURCES_TAG,
    PtcBindings,
    PtcNameLedger,
    ToolRoute,
)
from fast_agent.ptc.context_blocks import (
    helpers_announced,
    notice_target_index,
    recent_ptc_messages,
    shown_definitions,
)
from fast_agent.ptc.definitions import (
    DEFINITION_VERSIONS_META,
    definition_version,
    reconcile_definitions,
)
from fast_agent.ptc.mentions import render_tool_definitions
from fast_agent.ptc.search import SEARCH_FUNCTION_NAME, ToolSearchResult
from fast_agent.ptc.session_helpers import HELPER_NOTICE_META
from fast_agent.ptc.store import SandboxStore
from fast_agent.ptc.vocabulary import (
    PtcFunctionNames,
    is_builtin_function_metadata,
    is_builtin_tool,
)
from fast_agent.tools.file_read_access import SandboxFileReads
from fast_agent.tools.filesystem_tool_definitions import (
    READ_TEXT_FILE_TOOL_NAME,
    WRITE_TEXT_FILE_TOOL_NAME,
)
from fast_agent.tools.tasks_tool import TASKS_TOOL_NAME
from fast_agent.tools.tool_sources import SHELL_TOOL_SOURCE, tool_source
from fast_agent.tools.tool_surface import ToolSurface
from fast_agent.types import PromptMessageExtended, RequestParams
from fast_agent.ui.console_display import ConsoleDisplay
from fast_agent.ui.ptc_tool_display import PtcToolDisplay
from fast_agent.ui.subagent_result_presentation import build_subagent_result_presentation
from fast_agent.utils.tool_names import is_shell_command_tool_name

ToolRouteExecutor: TypeAlias = Callable[
    [str, ToolRoute, dict[str, Any] | None, str | None, RequestParams | None],
    Awaitable[CallToolResult],
]
UnroutedToolExecutor: TypeAlias = Callable[
    [str, dict[str, Any] | None, str | None, RequestParams | None],
    Awaitable[CallToolResult],
]
ToolHandlerLookup: TypeAlias = Callable[[RequestParams | None], ToolExecutionHandler | None]
LocalToolDisplacer: TypeAlias = Callable[[str, FunctionTool], None]
CanonicalPtcSync: TypeAlias = Callable[[FastAgentLLMProtocol, bool], None]

_INACTIVE_TOOL_SOURCES: Final = "inactive"
"""Roster fingerprint of the notice retracting ``search_tools`` after search went inactive."""
_TOOL_SOURCES_RETRACTION = (
    f"<{TOOL_SOURCES_TAG}>All available functions are now listed directly in "
    f"`{PTC_TOOL_NAME}`; `{SEARCH_FUNCTION_NAME}` is no longer available.</{TOOL_SOURCES_TAG}>"
)


def _last_tool_sources_fingerprint(messages: Sequence[PromptMessageExtended]) -> str | None:
    """The fingerprint of the latest source roster in ``messages`` since the last checkpoint."""
    for message in recent_ptc_messages(messages):
        for block in reversed(message.content):
            if isinstance(block, TextContent) and block.meta:
                fingerprint = block.meta.get(TOOL_SOURCES_FINGERPRINT_META)
                if isinstance(fingerprint, str):
                    return fingerprint
    return None


@dataclass(frozen=True, slots=True)
class PtcSelection:
    enabled: bool
    explicit: bool
    """Chosen by CLI, model query or config rather than the model database default."""


@dataclass(frozen=True, slots=True)
class PtcDecision:
    """Whether a session uses PTC; decided when its model is attached or environment bound."""

    enabled: bool
    function_names: PtcFunctionNames
    literal_blocks_default: bool = True
    session_helpers_default: bool = True

    @property
    def canonical(self) -> bool:
        return self.enabled and self.function_names == "canonical"


class McpPtcCoordinator:
    """Owns programmatic tool calling (PTC) policy, catalog state, and execution."""

    def __init__(
        self,
        *,
        name: str,
        config: AgentConfig,
        context: Context | None,
        logger: Logger,
        execution_tools: Mapping[str, FunctionTool],
        displace_local_tool: LocalToolDisplacer,
        call_tool_route: ToolRouteExecutor,
        call_unrouted_tool: UnroutedToolExecutor,
        llm_provider: Callable[[], FastAgentLLMProtocol | None] | None = None,
        environment_supported: Callable[[], bool] | None = None,
        allow_direct_file_io: Callable[[], bool] | None = None,
        on_canonical_changed: CanonicalPtcSync | None = None,
        working_directory_provider: Callable[[], str] | None = None,
        display_provider: Callable[[], ConsoleDisplay] | None = None,
        tool_handler_lookup: ToolHandlerLookup | None = None,
    ) -> None:
        self._name = name
        self._config = config
        self._context = context
        self._logger = logger
        self._execution_tools = execution_tools
        self._displace_local_tool = displace_local_tool
        self._call_tool_route = call_tool_route
        self._call_unrouted_tool = call_unrouted_tool
        self._llm_provider: Callable[[], FastAgentLLMProtocol | None] = (
            llm_provider if llm_provider is not None else self._no_llm
        )
        self._environment_supported: Callable[[], bool] = (
            environment_supported
            if environment_supported is not None
            else self._local_environment_supported
        )
        self._allow_direct_file_io = allow_direct_file_io
        self._on_canonical_changed = on_canonical_changed
        self._working_directory_provider: Callable[[], str] = (
            working_directory_provider
            if working_directory_provider is not None
            else self.default_working_directory
        )
        self._display_provider: Callable[[], ConsoleDisplay] = (
            display_provider if display_provider is not None else self.default_display
        )
        self._tool_handler_lookup = tool_handler_lookup
        self._fallback_display: ConsoleDisplay | None = None

        # Decided at session start (LLM attachment or environment binding), then fixed.
        self._decision: PtcDecision | None = None
        self._restored_ptc: bool | None = None
        self._runtime: ProgrammaticToolRuntime | None = None
        # Model-facing names whose tool dispatch must not resolve by name: aliases, and
        # an MCP tool's plain name while a local tool of the same name is present.
        self._tool_aliases: dict[str, ToolRoute] = {}
        self._names = PtcNameLedger()
        # Installed user functions moved aside to make room for a harness built-in.
        self._displaced_functions: dict[str, FunctionTool] = {}

    @staticmethod
    def _no_llm() -> FastAgentLLMProtocol | None:
        return None

    @staticmethod
    def _local_environment_supported() -> bool:
        return True

    def default_working_directory(self) -> str:
        return str((self._config.cwd or Path.cwd()).resolve())

    def default_display(self) -> ConsoleDisplay:
        if self._fallback_display is None:
            self._fallback_display = ConsoleDisplay(
                config=self._context.config if self._context is not None else None
            )
        return self._fallback_display

    def _selection(
        self, llm: FastAgentLLMProtocol | None, *, for_new_session: bool = False
    ) -> PtcSelection:
        """Resolve the PTC policy and whether a user setting, not a model default, chose it."""
        assert self._context is not None and self._context.config is not None
        # The Windows banner promises that --no-ptc works even on resume.
        cli_override = os.name == "nt" and self._context.ptc_enabled is not None
        if self._restored_ptc is not None and not for_new_session and not cli_override:
            # Not explicit: an environment that cannot serve it falls back to direct tools.
            return PtcSelection(self._restored_ptc, explicit=False)
        if self._context.ptc_enabled is not None:
            return PtcSelection(self._context.ptc_enabled, explicit=True)
        configured = self._context.config.ptc.enabled
        resolved = self._resolved_model(llm)
        if resolved is None:
            return PtcSelection(bool(configured), explicit=configured is not None)
        return PtcSelection(
            resolved.resolve_ptc_enabled(configured),
            explicit=configured is not None or resolved.model_config.ptc is not None,
        )

    def _model_reference(self) -> str | None:
        from fast_agent.core.model_resolution import (
            get_context_cli_model_override,
            resolve_model_spec,
        )

        assert self._context is not None
        return resolve_model_spec(
            self._context,
            model=self._config.model,
            cli_model=get_context_cli_model_override(self._context),
        ).model

    def _resolved_model(self, llm: FastAgentLLMProtocol | None) -> ResolvedModelSpec | None:
        from fast_agent.llm.model_factory import ModelFactory

        resolved = resolve_resolved_model(llm) if llm is not None else None
        if isinstance(resolved, ResolvedModelSpec):
            return resolved
        # Initialization can build instructions/tools before an LLM is attached.
        model = self._model_reference()
        return ModelFactory.resolve_model_spec(model) if model else None

    # ptc-vocab-v0: remove the temporary naming selection after matched rollout.
    def _function_names(self, llm: FastAgentLLMProtocol | None = None) -> PtcFunctionNames:
        from fast_agent.llm.model_factory import resolve_model_query_overrides

        assert self._context is not None and self._context.config is not None
        active_llm = llm or self._llm_provider()
        resolved = resolve_resolved_model(active_llm) if active_llm is not None else None
        if isinstance(resolved, ResolvedModelSpec):
            override = resolved.model_config.ptc_names
        else:
            model = self._model_reference()
            override = resolve_model_query_overrides(model).ptc_names if model else None
        return override or self._context.config.ptc.function_names

    def decide(
        self, llm: FastAgentLLMProtocol | None, *, for_new_session: bool = False
    ) -> PtcDecision:
        """Decide PTC for ``llm`` here; raises if explicitly selected but unservable."""
        if not self._context or not self._context.config:
            return PtcDecision(enabled=False, function_names="canonical")
        selection = self._selection(llm, for_new_session=for_new_session)
        decision = PtcDecision(
            selection.enabled,
            self._function_names(llm),
            literal_blocks_default=selection.enabled and self._literal_default(llm),
            session_helpers_default=selection.enabled and self._session_helpers_default(llm),
        )
        if not selection.enabled or self._environment_supported():
            return decision
        if not selection.explicit:
            # A model default must not break environments PTC cannot serve yet.
            return replace(decision, enabled=False)
        raise AgentConfigError(
            "PTC requires local POSIX or native Windows execution"
            if os.name == "nt"
            else "PTC currently supports local POSIX execution only",
            "Use --no-ptc, ptc=off or ptc.enabled: false for ACP-owned, remote, Docker or "
            "custom environments until filesystem adapters are available. "
            "Host-local file access was not enabled.",
        )

    def _session_helpers_default(self, llm: FastAgentLLMProtocol | None) -> bool:
        try:
            resolved = self._resolved_model(llm)
        except ModelConfigError:
            # Explicit PTC can list tools before the model is known.
            return True
        params = resolved.model_params if resolved else None
        return params is None or params.ptc_function_persistence

    def _literal_default(self, llm: FastAgentLLMProtocol | None) -> bool:
        # Bedrock can fall back to a schema that drops the map. An explicit PTC
        # selection also supports listing tools for an as-yet unresolved model.
        if llm is not None:
            return llm.provider != Provider.BEDROCK
        try:
            resolved = self._resolved_model(None)
        except ModelConfigError:
            return True
        return resolved is None or resolved.provider != Provider.BEDROCK

    def _sync_canonical(self, llm: FastAgentLLMProtocol | None, decision: PtcDecision) -> None:
        if llm is not None and self._on_canonical_changed is not None:
            self._on_canonical_changed(llm, decision.canonical)

    @property
    def decision(self) -> PtcDecision:
        """The session's PTC decision; before an LLM is attached, from the configured model."""
        if self._decision is None:
            llm = self._llm_provider()
            self._decision = self.decide(llm)
            self._sync_canonical(llm, self._decision)
        return self._decision

    @property
    def enabled(self) -> bool:
        """Whether this session uses programmatic tool calling."""
        return self.decision.enabled

    @property
    def canonical(self) -> bool:
        return self.decision.canonical

    def on_llm_attached(self, llm: FastAgentLLMProtocol) -> PtcDecision:
        self._decision = self.decide(llm)
        if self._runtime is not None:
            self._runtime.reset_description_baseline()
            if self._runtime.helper_preview:
                self._runtime.set_helper_provider(llm.provider.config_name)
        self._sync_canonical(llm, self._decision)
        return self._decision

    def environment_bound(self) -> None:
        """A session start bound another execution environment: decide PTC again."""
        # If this raises, later use decides (and raises) again rather than keep the old one.
        self._decision = None
        llm = self._llm_provider()
        self._decision = self.decide(llm)
        self._sync_canonical(llm, self._decision)

    def restore(self, enabled: bool) -> None:
        """Resume a session's PTC setting; falls back to direct tools where it cannot be served."""
        self._restored_ptc = enabled
        self.environment_bound()

    def clear_session_override(self) -> bool:
        """Drop the previous session's override when starting a new conversation."""
        if self._restored_ptc is None:
            return False
        self._restored_ptc = None
        # A new model may be about to attach. Defer deciding until attachment or
        # first use so the previous model's policy cannot reject the transition.
        self._decision = None
        return True

    @property
    def current_runtime(self) -> ProgrammaticToolRuntime | None:
        return self._runtime

    def runtime(self) -> ProgrammaticToolRuntime | None:
        """Create or sync the owned PTC runtime when programmatic tool calling is enabled."""
        if not self.enabled:
            return None
        assert self._context is not None and self._context.config is not None
        if self._runtime is None:
            self._runtime = ProgrammaticToolRuntime(
                self._context.config.ptc,
                ledger=self._names,
                allow_direct_file_io=self._allow_direct_file_io,
            )
            if self._runtime.helper_preview and (llm := self._llm_provider()):
                self._runtime.set_helper_provider(llm.provider.config_name)
        self._runtime.function_names = self.decision.function_names
        self._runtime.session_helpers_default = self.decision.session_helpers_default
        self._runtime.search_enabled = self._search_setting()
        self._runtime.search_forced = self._context.ptc_search_forced
        return self._runtime

    async def close(self) -> None:
        if self._runtime is not None:
            await self._runtime.close()

    def reset_conversation(self) -> None:
        if self._runtime is not None:
            self._runtime.reset_conversation()
        else:
            self._names.clear()
        self._tool_aliases.clear()

    def _search_setting(self) -> bool:
        assert self._context is not None and self._context.config is not None
        if self._context.ptc_search is not None:
            return self._context.ptc_search
        return self._context.config.ptc.search

    @property
    def search_enabled(self) -> bool:
        """Whether PTC may defer function definitions behind ``search_tools``."""
        runtime = self.runtime()
        return runtime is not None and runtime.vocabulary == 1 and runtime.search_enabled

    @property
    def mention_names(self) -> frozenset[str] | None:
        """Names ``^tool:`` mentions resolve, from the latest catalogue."""
        runtime = self.runtime()
        if runtime is None or not runtime.catalog.functions:
            return None
        return runtime.catalog.mention_names

    @property
    def bindings(self) -> PtcBindings:
        """Saved Python and listed names mapped to their original destinations."""
        return self._names.snapshot()

    async def restore_bindings(
        self,
        bindings: PtcBindings,
        *,
        reconcile_tools: Callable[[], Awaitable[object]],
    ) -> frozenset[str]:
        """Apply the saved assignments and return unresolved Python names.

        The description baseline stays unset on resume so the next request captures a fresh
        full description of all currently connected tools.
        """
        self._names.restore(bindings)
        runtime = self.runtime()
        if runtime is None or runtime.vocabulary != 1:
            return frozenset()
        runtime.reset_description_baseline()
        # Reconcile what is already connected. Normal discovery can resolve more later.
        await reconcile_tools()
        return runtime.catalog.retired

    @property
    def store(self) -> SandboxStore | None:
        """Values PTC code kept with ``store()``; sessions save and restore them."""
        runtime = self.runtime()
        return runtime.store if runtime is not None else None

    def output_byte_limit(self) -> int:
        ptc_config = (
            self._context.config.ptc
            if self._context is not None and self._context.config is not None
            else None
        )
        if ptc_config is not None:
            return ptc_config.output_byte_limit
        return DEFAULT_PTC_OUTPUT_BYTE_LIMIT

    def sandbox_file_reads(self, *, shell_runtime_enabled: bool) -> SandboxFileReads | None:
        """Sandbox ``open()`` access when it replaces ``read_text_file``."""
        if os.name != "posix" or not shell_runtime_enabled or not self.canonical:
            return None
        if self._allow_direct_file_io is not None and not self._allow_direct_file_io():
            return None
        assert self._context is not None and self._context.config is not None
        if any(
            fnmatch.fnmatchcase(READ_TEXT_FILE_TOOL_NAME, pattern)
            for pattern in self._context.config.ptc.direct_tools
        ):
            return None
        return SandboxFileReads(code_tool=PTC_TOOL_NAME)

    @property
    def batching_instruction(self) -> str:
        runtime = self.runtime()
        return runtime.batching_instruction if runtime is not None else ""

    def with_batching_instruction(self, instruction: str) -> str:
        """Keep guidance for templates that omit {{ptcInstructions}}."""
        guidance = self.batching_instruction
        if guidance and guidance not in instruction:
            return "\n\n".join(filter(None, (instruction, guidance)))
        return instruction

    def owns_tool(self, tool_name: str) -> bool:
        runtime = self.runtime()
        return runtime is not None and tool_name == runtime.tool_name

    def tool_metadata(self, tool_name: str) -> dict[str, Any] | None:
        runtime = self.runtime()
        if runtime is not None and tool_name == runtime.tool_name:
            return runtime.tool_meta()
        return None

    def retain_tool_result(
        self,
        result: CallToolResult,
        *,
        display_tool_name: str,
    ) -> str | None:
        runtime = self.runtime()
        if runtime is None:
            return None
        try:
            return store_tool_result(
                runtime.store,
                result,
                tool_name=display_tool_name,
                ptc_tool_name=runtime.tool_name,
            )
        except Exception as exc:
            self._logger.warning(
                "Failed to retain full tool result in PTC store",
                data={"tool_name": display_tool_name, "error": str(exc)},
            )
            return None

    def alias_route(self, name: str) -> ToolRoute | None:
        if self.runtime() is None:
            return None
        return self._tool_aliases.get(name)

    def has_alias(self, name: str) -> bool:
        return self.alias_route(name) is not None

    def local_function(self, name: str) -> FunctionTool | None:
        displaced = self._displaced_functions.get(name)
        if displaced is not None and self._execution_tools.get(displaced.name) is displaced:
            return displaced
        tool = self._execution_tools.get(name)
        if tool is None or is_builtin_function_metadata(tool.meta):
            return None
        if any(tool is moved for moved in self._displaced_functions.values()):
            return None
        return tool

    def reserve_builtin_name(self, name: str) -> bool:
        """Move an installed user function aside before installing a canonical PTC built-in."""
        if not self.canonical:
            return False
        self.displace_for_builtin(name)
        return True

    def displace_for_builtin(self, name: str) -> None:
        """Keep the local function callable under a stable, non-conflicting alias."""
        tool = self._execution_tools[name]
        alias = f"{name}_tool"
        suffix = 2
        while alias in self._execution_tools or alias in self._names.listed:
            alias = f"{name}_tool_{suffix}"
            suffix += 1
        displaced = tool.model_copy(update={"name": alias})
        self._displaced_functions[name] = displaced
        self._displace_local_tool(name, displaced)
        self._logger.warning(f"Tool '{name}' conflicts with a built-in; exposed as '{alias}'")

    def unavailable_tool_hint(
        self,
        name: str,
        *,
        handles_locally: bool,
        resolve_namespaced_mcp_name: Callable[[str], str | None],
    ) -> str | None:
        runtime = self.runtime()
        if runtime is None:
            return None
        hint = runtime.unavailable_tool_hint(name)
        if hint is not None or handles_locally or name in self._tool_aliases:
            return hint
        # The MCP router also accepts unprefixed aliases. They must not bypass PTC.
        namespaced_name = resolve_namespaced_mcp_name(name)
        return (
            runtime.unavailable_tool_hint(namespaced_name) if namespaced_name is not None else None
        )

    def merge_tools(
        self,
        mcp_tools: list[tuple[Tool, ToolRoute]],
        local_tools: list[Tool],
        *,
        has_read_text_file_tool: bool = False,
    ) -> tuple[list[Tool], dict[str, ToolRoute]]:
        """Keep built-in routes intact; give colliding external tools explicit aliases.

        Aliases are stable for the conversation: a tool keeps its alias across refreshes, and
        an alias once assigned is never reused for another tool. When a local and an MCP tool
        share a name, the one that held it first keeps it; the other stays aliased even after
        the first holder leaves. Also returns each external tool's route by listed name.
        """
        # Only local tools are built-ins; the aggregator strips remote ownership claims.
        builtins = [tool for tool in local_tools if is_builtin_tool(tool)]
        original_names = {
            moved.name: name
            for name, moved in self._displaced_functions.items()
            if self._execution_tools.get(moved.name) is moved
        }
        others = mcp_tools + [
            (tool, ToolRoute("local", original_names.get(tool.name, tool.name)))
            for tool in local_tools
            if not is_builtin_tool(tool)
        ]
        reserved = {tool.name for tool in builtins} | {PTC_TOOL_NAME}
        if has_read_text_file_tool:
            reserved.add(READ_TEXT_FILE_TOOL_NAME)
        listed = self._names.listed
        previous_alias = {route: name for name, route in listed.items() if route.name != name}
        occupied = reserved | listed.keys() | {tool.name for tool, _ in others}
        local_names = {tool.name for tool in local_tools}
        aliases: dict[str, ToolRoute] = {}
        routes = {tool.name: ToolRoute("builtin", tool.name) for tool in builtins}
        for name, route in routes.items():
            listed.setdefault(name, route)
        merged = list(builtins)

        # The MCP tool wins a simultaneous first listing; thereafter the saved owner wins.
        for tool, target in sorted(
            others, key=lambda item: (item[0].name, item[1].origin == "local")
        ):
            alias = previous_alias.get(target)
            if alias is None and (tool.name in reserved or listed.get(tool.name, target) != target):
                alias = f"{target.name}_tool"
                suffix = 2
                while alias in occupied:
                    alias = f"{target.name}_tool_{suffix}"
                    suffix += 1
                self._logger.warning(
                    f"PTC tool '{tool.name}' conflicts with a reserved or existing name; "
                    f"exposed as '{alias}'"
                )
            if alias is not None:
                occupied.add(alias)
                aliases[alias] = target
                tool = tool.model_copy(
                    update={
                        "name": alias,
                        "description": f"Tool `{tool.name}`.\n\n{tool.description or ''}",
                    }
                )
            elif target.origin == "mcp" and tool.name in local_names:
                aliases[tool.name] = target
            listed[tool.name] = target
            routes[tool.name] = target
            merged.append(tool)
        self._tool_aliases = aliases
        return merged, routes

    def function_sources(
        self,
        routes: Mapping[str, ToolRoute],
        *,
        card_tool_names: Collection[str],
        agent_tool_names: Collection[str],
        server_display_name: Callable[[str], str],
        plugin_tool_sources: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Source groups by listed name: MCP servers' display names, card, agent, and plugin tools."""
        local = {name: CARD_SOURCE for name in card_tool_names}
        local.update({name: AGENTS_SOURCE for name in agent_tool_names})
        if plugin_tool_sources:
            local.update(plugin_tool_sources)
        sources = dict(local)
        for name, route in routes.items():
            if route.destination is not None:
                sources[name] = server_display_name(route.destination.server_name)
            elif route.origin == "local" and route.name in local:
                sources[name] = local[route.name]
            else:
                sources.pop(name, None)
        return sources

    def unavailable_sources(
        self,
        mcp_tools: Sequence[Tool],
        *,
        aggregator: MCPAggregator,
    ) -> dict[str, str]:
        """Attached servers that contribute no functions, e.g. not connected yet.

        A server whose tools the agent's tool filter excludes is not listed: it is not
        missing, just not a source for this agent.
        """
        loaded = {get_server_name(tool.name) for tool in mcp_tools if is_namespaced_name(tool.name)}
        catalog = aggregator.tool_catalog()
        unavailable: dict[str, str] = {}
        for server_name in aggregator.server_names:
            name = aggregator.server_display_name(server_name)
            if name not in loaded and not catalog.server_tool_names(server_name):
                unavailable[name] = "no functions loaded"
        return unavailable

    def _sandbox_environment(self) -> dict[str, str]:
        """Snapshot only model-visible values, never the shell's full environment."""
        from fast_agent.integrations.hc_children import hc_terminal_id

        assert self._context is not None and self._context.config is not None
        config = self._context.config
        names = ("USER", "LOGNAME", *config.ptc.inherit_env)
        env = config.child_environment(
            base={key: os.environ[key] for key in names if key in os.environ}
        )
        if terminal := hc_terminal_id():
            env["HC_TERMINAL_ID"] = terminal
        return env

    def build_model_tools(
        self,
        runtime: ProgrammaticToolRuntime,
        *,
        mcp_tools: list[Tool],
        mcp_routes: Sequence[ToolRoute],
        local_tools: list[Tool],
        aggregator: MCPAggregator,
        card_tool_names: Collection[str],
        agent_tool_names: Collection[str],
        events_sources: Collection[str],
        skills_sources: Collection[str] = (),
        plugin_tool_sources: Mapping[str, str] | None = None,
        model_params: ModelParameters | None,
        shell_runtime_enabled: bool,
        filesystem_tools: Collection[str],
        has_read_text_file_tool: bool,
    ) -> list[Tool]:
        # ptc-vocab-v0: preserve parent merging/order for the profile comparison arm.
        routes: dict[str, ToolRoute] = {}
        if runtime.vocabulary == 1:
            merged_tools, routes = self.merge_tools(
                list(zip(mcp_tools, mcp_routes, strict=True)),
                local_tools,
                has_read_text_file_tool=has_read_text_file_tool,
            )
        else:
            merged_tools = list(mcp_tools)
            existing_names = {tool.name for tool in merged_tools}
            for tool in local_tools:
                if tool.name not in existing_names:
                    merged_tools.append(tool)
                    existing_names.add(tool.name)

        return runtime.model_tools(
            merged_tools,
            literal_blocks_default=self.decision.literal_blocks_default,
            sources=self.function_sources(
                routes,
                card_tool_names=card_tool_names,
                agent_tool_names=agent_tool_names,
                server_display_name=aggregator.server_display_name,
                plugin_tool_sources=plugin_tool_sources,
            ),
            unavailable_sources=self.unavailable_sources(mcp_tools, aggregator=aggregator),
            events_sources=events_sources,
            skills_sources=skills_sources,
            routes=routes,
            environment=self._sandbox_environment if shell_runtime_enabled else None,
            file_read=shell_runtime_enabled or READ_TEXT_FILE_TOOL_NAME in filesystem_tools,
            file_write=shell_runtime_enabled or WRITE_TEXT_FILE_TOOL_NAME in filesystem_tools,
            tool_format=runtime.resolve_tool_format(
                model_params.ptc_tool_format if model_params is not None else None
            ),
            output_guidance=runtime.resolve_output_guidance(
                model_params.ptc_output_guidance if model_params is not None else None
            ),
            result_byte_limit=self.output_byte_limit(),
        )

    def mark_description_sent(self) -> None:
        """Record that the owned runtime's ``exec_sandbox`` description was sent to the model."""
        if self._runtime is not None:
            self._runtime.mark_description_sent()

    def tool_surface(
        self,
        model_tools: Sequence[Tool],
        *,
        history: Sequence[PromptMessageExtended],
    ) -> ToolSurface:
        """Describe every tool the model can reach, including those only callable from PTC code."""
        runtime = self.runtime()
        if runtime is None:
            return ToolSurface.direct(model_tools)
        changes = reconcile_definitions(
            runtime.catalog, {**runtime.description_versions(), **shown_definitions(history)}
        )
        return runtime.surface(model_tools, changes=changes)

    def with_tool_sources_notice(
        self,
        runtime: ProgrammaticToolRuntime,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None,
        *,
        history: Sequence[PromptMessageExtended],
        allow_tool_results: bool = False,
    ) -> list[PromptMessageExtended]:
        """Append roster, changes to exposed definitions, and new late function stubs."""
        target_index = notice_target_index(messages, allow_tool_results=allow_tool_results)
        if target_index is None:
            return messages
        use_history = (
            request_params.use_history
            if request_params is not None and "use_history" in request_params.model_fields_set
            else self._config.use_history
        )
        context = [*history, *messages] if use_history else messages
        notices: list[TextContent] = []
        catalog = runtime.catalog

        if use_history and (reminder := runtime.helper_notice()):
            assert reminder.meta is not None
            if not helpers_announced(context, reminder.meta[HELPER_NOTICE_META]):
                notices.append(reminder)
        upfront = runtime.description_versions(use_history=use_history)
        shown = shown_definitions(context)
        announced = _last_tool_sources_fingerprint(context)
        if catalog.search_active:
            fingerprint, text = catalog.roster.fingerprint, catalog.roster.render()
            if announced != fingerprint:
                meta: dict[str, object] = {TOOL_SOURCES_FINGERPRINT_META: fingerprint}
                # When the description switches to search, carry forward only stubs
                # previously sent upfront. The roster itself exposes no definitions.
                carried = {
                    name: version
                    for name, version in upfront.items()
                    if name in catalog.deferred and name not in shown
                }
                if carried:
                    meta[DEFINITION_VERSIONS_META] = carried
                notices.append(TextContent(type="text", text=text, meta=meta))
        elif announced not in {None, _INACTIVE_TOOL_SOURCES}:
            notices.append(
                TextContent(
                    type="text",
                    text=_TOOL_SOURCES_RETRACTION,
                    meta={TOOL_SOURCES_FINGERPRINT_META: _INACTIVE_TOOL_SOURCES},
                )
            )

        changes = reconcile_definitions(catalog, {**upfront, **shown})
        if notice := changes.notice(catalog, runtime.tool_name):
            notices.append(notice)
        unseen = [
            function
            for function in catalog.late_functions
            if function.python_name not in changes.current
            and function.python_name not in changes.updated
        ]
        if unseen:
            notices.append(
                render_tool_definitions(
                    unseen,
                    tool_name=runtime.tool_name,
                    late=True,
                    versions={
                        function.python_name: definition_version(catalog.tools[function.tool_name])
                        for function in unseen
                    },
                )
            )

        if not notices:
            return messages
        target = messages[target_index]
        updated = target.model_copy(update={"content": [*target.content, *notices]})
        return [*messages[:target_index], updated, *messages[target_index + 1 :]]

    def _is_builtin_subagent_tool(self, tool_name: str) -> bool:
        tool = self._execution_tools.get(tool_name)
        if tool is None or not isinstance(tool.meta, Mapping):
            return False
        fast_agent_meta = tool.meta.get("fast_agent")
        return (
            isinstance(fast_agent_meta, Mapping)
            and fast_agent_meta.get("builtin") == BUILTIN_SUBAGENT_TOOL_NAME
        )

    def _show_subagent_message(self, display: ConsoleDisplay, arguments: Mapping[str, Any]) -> None:
        message = arguments.get("message")
        if not isinstance(message, str):
            return
        display.show_user_message(
            message,
            name=f"{self._name} → {requested_subagent_display_label(arguments.get('label'))}",
        )

    @staticmethod
    async def _show_subagent_result(display: ConsoleDisplay, result: CallToolResult) -> None:
        presentation = build_subagent_result_presentation(result)
        await display.show_assistant_message(
            message_text=presentation.message_text,
            name=presentation.name,
            model=presentation.model,
            bottom_items=presentation.bottom_items,
            highlight_indexes=presentation.highlight_indexes,
        )

    async def call_tool(
        self,
        runtime: ProgrammaticToolRuntime,
        arguments: dict[str, Any],
        tool_use_id: str | None,
        *,
        request_params: RequestParams | None = None,
        parent_call_started_at: float | None = None,
    ) -> CallToolResult:
        """Run the code tool, reporting it to ACP as the parent of its nested calls."""
        # Local import: the fast_agent.acp package is only needed on this path.
        from fast_agent.acp.tool_call_context import acp_tool_call_context

        # Capture the input contract before even the first (ACP notification) await.
        catalog = runtime.catalog
        tool_handler = (
            self._tool_handler_lookup(request_params)
            if self._tool_handler_lookup is not None
            else None
        )
        acp_call_id = (
            await notify_tool_start(
                tool_handler, runtime.tool_name, "local", arguments, tool_use_id
            )
            if tool_handler is not None
            else None
        )

        # Use the same snapshot for dispatch and display, even if the tool roster refreshes.
        display = self._display_provider()
        transcript = display.ptc_tool_display(self._name)

        async def dispatch(
            nested_name: str, nested_arguments: dict[str, Any], call_id: str
        ) -> CallToolResult:
            route = catalog.routes.get(nested_name)
            tool = catalog.tools.get(nested_name)
            with (
                acp_tool_call_context(parent_tool_call_id=acp_call_id),
                use_mcp_task_call_mode("wait_until_terminal"),
            ):
                if (
                    transcript is not None
                    and route is not None
                    and (
                        route.origin != "builtin"
                        or route.name in (EVENTS_TOOL_NAME, TASKS_TOOL_NAME)
                    )
                    and tool is not None
                    and (tool.meta or {}).get("variant") not in ("code", "shell", "shell_process")
                ):
                    try:
                        transcript.start(route, tool, nested_arguments, call_id)
                    except Exception:
                        self._logger.debug("Could not preview PTC arguments", exc_info=True)
                    else:
                        started = time.perf_counter()
                        result: CallToolResult | None = None
                        cancelled = False
                        try:
                            result = await self._dispatch_nested_tool(
                                nested_name,
                                route,
                                nested_arguments,
                                call_id,
                                request_params,
                            )
                            return result
                        except asyncio.CancelledError:
                            cancelled = True
                            raise
                        finally:
                            timing_ms = (time.perf_counter() - started) * 1000
                            with suppress(Exception):
                                if (
                                    transcript.finish(
                                        call_id,
                                        result=result,
                                        cancelled=cancelled,
                                        timing_ms=timing_ms,
                                    )
                                    and result is not None
                                ):
                                    display.show_tool_result(
                                        result,
                                        name=self._name,
                                        tool_name=nested_name,
                                        tool_call_id=call_id,
                                        timing_ms=timing_ms,
                                        source_label="PTC",
                                    )
                shell_transcript = None
                if transcript is not None:
                    if (
                        tool is not None
                        and (route is None or route.origin == "builtin")
                        and tool_source(tool) == SHELL_TOOL_SOURCE
                        and is_shell_command_tool_name(nested_name)
                        and nested_arguments.get("background") is not True
                        and nested_arguments.get("run_in_background") is not True
                        and transcript.start_shell(call_id, nested_arguments)
                    ):
                        shell_transcript = transcript
                    else:
                        transcript.seal()
                return await self.call_nested_tool(
                    nested_name,
                    nested_arguments,
                    call_id,
                    route=route,
                    request_params=request_params,
                    shell_transcript=shell_transcript,
                )

        def on_search(
            call_id: str, search_arguments: dict[str, Any], result: ToolSearchResult
        ) -> None:
            if transcript is not None:
                transcript.seal()
            display.show_tool_search(
                search_arguments, result, name=self._name, tool_call_id=call_id
            )

        llm = self._llm_provider()
        try:
            result = await runtime.execute(
                arguments,
                dispatch,
                model_name=llm.model_name if llm is not None else None,
                catalog=catalog,
                parent_call_id=tool_use_id,
                parent_call_started_at=parent_call_started_at,
                cwd=self._working_directory_provider(),
                on_search=on_search,
            )
        finally:
            if transcript is not None:
                with suppress(Exception):
                    transcript.close()
        if tool_handler is not None and acp_call_id is not None:
            error = None
            if result.is_error:
                error = "\n".join(
                    block.text for block in result.content if isinstance(block, TextContent)
                )
            with suppress(Exception):
                await tool_handler.on_tool_complete(
                    acp_call_id,
                    not result.is_error,
                    None if result.is_error else list(result.content),
                    error,
                )
        return result

    async def _dispatch_nested_tool(
        self,
        name: str,
        route: ToolRoute | None,
        arguments: dict[str, Any],
        call_id: str,
        request_params: RequestParams | None,
    ) -> CallToolResult:
        # Both display paths must commit the receipt before rendering or cleanup.
        local = route is not None and route.origin in ("local", "builtin")
        with trace.action(call_id, name, arguments=arguments, local=local) as receipt:
            if route is None:
                result = await self._call_unrouted_tool(name, arguments, call_id, request_params)
            else:
                result = await self._call_tool_route(
                    name, route, arguments, call_id, request_params
                )
            receipt(result)
            return result

    async def call_nested_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        call_id: str,
        *,
        route: ToolRoute | None,
        request_params: RequestParams | None = None,
        shell_transcript: PtcToolDisplay | None = None,
    ) -> CallToolResult:
        """Run a tool called from PTC sandbox code through the normal dispatch path.

        ``route`` is the tool's origin in the run's catalogue; legacy profile calls have none.
        """
        display = self._display_provider()
        is_subagent = self._is_builtin_subagent_tool(name)
        if is_subagent:
            self._show_subagent_message(display, arguments)
        elif shell_transcript is None:
            display.show_tool_call(
                name,
                arguments,
                name=self._name,
                tool_call_id=call_id,
                source_label="PTC",
            )

        def show_result(result: CallToolResult, timing_ms: float) -> None:
            display.show_tool_result(
                result,
                name=self._name,
                tool_name=name,
                timing_ms=timing_ms,
                tool_call_id=call_id,
                source_label="PTC",
            )

        started = time.perf_counter()
        result: CallToolResult | None = None
        cancelled = False
        try:
            result = await self._dispatch_nested_tool(
                name, route, arguments, call_id, request_params
            )
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            if shell_transcript is not None:
                with suppress(Exception):
                    shell_transcript.finish_shell(
                        call_id,
                        result=result,
                        cancelled=cancelled,
                        timing_ms=(time.perf_counter() - started) * 1000,
                        show_result=show_result,
                    )

        if is_subagent:
            await self._show_subagent_result(display, result)
        elif shell_transcript is None:
            show_result(result, round((time.perf_counter() - started) * 1000, 2))
        return result
