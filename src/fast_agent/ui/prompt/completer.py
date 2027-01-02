"""Interactive prompt command completer."""

from __future__ import annotations

import asyncio
import inspect
import os
import re
import shlex
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, cast, runtime_checkable
from urllib.parse import unquote

from mcp_types import ResourceTemplate

from fast_agent.agents.agent_types import AgentType
from fast_agent.command_actions.accessors import (
    lookup_agent,
    plugin_command_base_path_for_provider,
    plugin_commands_for_agent,
    plugin_commands_for_provider,
)
from fast_agent.command_actions.loader import load_plugin_command_completion_function
from fast_agent.command_actions.models import (
    PluginCommandActionSpec,
    PluginCommandAgentProtocol,
    PluginCommandCompletion,
    PluginCommandCompletionContext,
)
from fast_agent.command_actions.session_metadata import with_native_session_hint
from fast_agent.commands.command_catalog import SESSION_SHORTCUTS, get_command_spec
from fast_agent.commands.handlers import history as history_handlers
from fast_agent.commands.history_summaries import collect_user_turns
from fast_agent.commands.model_capabilities import (
    model_supports_service_tier,
    model_supports_web_fetch,
    model_supports_web_search,
    model_supports_x_search,
    resolve_reasoning_effort_spec,
    resolve_task_budget_supported,
    resolve_text_verbosity_spec,
    service_tier_command_values,
)
from fast_agent.commands.renderers.tools_markdown import PTC_QUERY
from fast_agent.config import MCPServerSettings, get_settings
from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.reasoning_effort import available_reasoning_values
from fast_agent.llm.text_verbosity import available_text_verbosity_values
from fast_agent.mcp.connect_targets import (
    connect_flag_name,
    connect_flag_requires_value_token,
    redact_mcp_url,
)
from fast_agent.mcp.provider_management import provider_managed_base_url
from fast_agent.mcp.server_config import McpConfig, display_auth_mode
from fast_agent.mcp.server_lifecycle import server_inventory_for
from fast_agent.ptc.mentions import TOOL_MENTION_SERVER, resolve_tool_mention_surface
from fast_agent.tools.tool_surface import ToolExposure, resolve_tool_surface
from fast_agent.ui.prompt.attachment_tokens import (
    FILE_MENTION_SERVER,
    URL_MENTION_SERVER,
    encode_local_attachment_reference,
)
from fast_agent.ui.prompt.completion_sources import (
    Completion,
    ToolCompletionEntry,
    _attached_mcp_servers_for_completion,
    make_tool_completion_entry,
    match_tool_name_prefix,
)
from fast_agent.ui.prompt.resource_mentions import template_argument_names
from fast_agent.utils.async_utils import run_coroutine
from fast_agent.utils.commandline import join_commandline, split_commandline
from fast_agent.utils.text import (
    casefold_text,
    starts_with_casefold,
    strip_casefold,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterator

    from fast_agent.command_actions.models import PluginCommandCompletionFunction
    from fast_agent.commands.context import AgentProvider
    from fast_agent.interfaces import FastAgentLLMProtocol, LlmCapableProtocol
    from fast_agent.mcp.events_extension import EventDescriptor
    from fast_agent.mcp.events_subscriptions import EventSubscription
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.tools.tool_surface import ToolLister
    from fast_agent.types import PromptMessageExtended


logger = get_logger(__name__)
CompletionResultT = TypeVar("CompletionResultT")
McpConnectCompletionContext = Literal["target", "flag", "flag_value", "new_token", "passthrough"]
JSON_FILE_SUFFIXES = frozenset({".json"})
HISTORY_FILE_SUFFIXES = frozenset({".json", ".md"})
AGENT_CARD_FILE_SUFFIXES = frozenset({".md", ".markdown", ".yaml", ".yml"})


def _path_has_suffix(path: Path, suffixes: frozenset[str]) -> bool:
    return strip_casefold(path.suffix) in suffixes


@dataclass(frozen=True, slots=True)
class McpConnectCompletionState:
    context: McpConnectCompletionContext
    target_count: int
    partial: str
    first_target: str
    flags: frozenset[str]
    value_flag: str | None


@dataclass(frozen=True, slots=True)
class MentionArgumentSection:
    template_uri: str
    argument_text: str


@dataclass(frozen=True, slots=True)
class _McpServerTargetParts:
    management: object
    url: object
    command: object
    args: object


@dataclass(frozen=True, slots=True)
class _ConfiguredMcpServers:
    configured: set[str]
    attached: set[str]
    server_targets: dict[str, str]


@dataclass(frozen=True, slots=True)
class _ManagedCompletionEntry:
    index: int
    name: str
    is_managed: bool
    local_meta: str
    managed_meta: str
    aliases: tuple[str, ...] = ()

    @property
    def display_meta(self) -> str:
        return self.managed_meta if self.is_managed else self.local_meta


def _current_completion_token(raw_tokens: list[str], *, trailing_space: bool) -> str:
    if trailing_space or not raw_tokens:
        return ""
    return raw_tokens[-1]


def _completed_completion_tokens(raw_tokens: list[str], *, trailing_space: bool) -> list[str]:
    if trailing_space:
        return raw_tokens
    return raw_tokens[:-1]


def _mcp_server_target_values(server_config: Any) -> Mapping[str, object]:
    if isinstance(server_config, Mapping):
        return server_config
    try:
        return vars(server_config)
    except TypeError:
        return {}


def _mcp_server_target_parts(server_config: Any) -> _McpServerTargetParts:
    values = _mcp_server_target_values(server_config)
    return _McpServerTargetParts(
        management=values.get("management"),
        url=values.get("url"),
        command=values.get("command"),
        args=values.get("args"),
    )


@runtime_checkable
class _EventsCompleterManager(Protocol):
    def subscriptions(self) -> "Sequence[EventSubscription]": ...

    def cached_descriptors(self, server_name: str) -> list[EventDescriptor] | None: ...

    def can_push(self, server_name: str) -> bool: ...

    async def list_descriptors(
        self, server_name: str, *, refresh: bool = False
    ) -> list[EventDescriptor]: ...


@runtime_checkable
class _EventsCompleterAggregator(Protocol):
    @property
    def events(self) -> _EventsCompleterManager: ...

    def events_capable_servers(self) -> "Iterable[str]": ...


_EVENTS_SUBCOMMANDS: dict[str, str] = {
    "list": "Show the event types attached servers offer",
    "subscribe": "Subscribe to an event type (push or poll)",
    "poll": "Poll a subscription now, or reopen its stream",
    "unsubscribe": "Stop a subscription (or all)",
    "select": "Interactively browse and manage event subscriptions",
}

_EVENTS_SUBSCRIBE_FLAGS: tuple[tuple[str, str], ...] = (
    ("--no-wake", "Buffer events passively without waking an idle session"),
    ("--once", "Stop after the first event"),
    ("--every", "Minimum poll interval (e.g. 5m)"),
    ("--poll", "Force poll delivery"),
    ("--push", "Force push delivery"),
)


def _catalog_command_description(command_name: str) -> str:
    spec = get_command_spec(command_name)
    if spec is None:
        return command_name

    examples = [f"/{spec.command}"]
    examples.extend(spec.examples)
    if not spec.examples:
        examples.extend(f"/{spec.command} {action.action}" for action in spec.actions)
    return f"{spec.summary} ({', '.join(dict.fromkeys(examples))})"


class CompletionEngine:
    """Provide completion for agent names and common commands."""

    _MENTION_RE = re.compile(r"(?:^|\s)(\^[^\s]*)$")

    @dataclass(frozen=True)
    class _MentionContext:
        token: str
        kind: str
        server_name: str | None
        partial: str
        template_uri: str | None
        argument_name: str | None
        argument_value: str
        context_args: dict[str, str]

    @dataclass(frozen=True)
    class _CacheEntry:
        created_at: float
        completions: tuple[Completion, ...]

    def __init__(
        self,
        agents: list[str],
        agent_types: dict[str, AgentType] | None = None,
        is_human_input: bool = False,
        current_agent: str | None = None,
        agent_provider: AgentProvider | None = None,
        no_home_mode: bool = False,
        cwd: Path | None = None,
        session_manager: "SessionManager | None" = None,
        owner_loop: asyncio.AbstractEventLoop | None = None,
        live_extra_commands: "Mapping[str, str] | None" = None,
    ) -> None:
        self.agents = agents
        self.current_agent = current_agent
        self.agent_provider = agent_provider
        self.no_home_mode = no_home_mode
        self.cwd = cwd
        self.session_manager = session_manager
        # Map commands to their descriptions for better completion hints
        self.commands = {
            "mcp": (
                "Manage MCP runtime servers (/mcp cache|config|connect|attach|disconnect|reconnect)"
            ),
            "connect": "Alias for /mcp connect with target auto-detection",
            "history": (
                "Show conversation history overview "
                "(or /history show|detail|save|load|clear|rewind|fix)"
            ),
            "compact": "Compact history into a checkpoint summary (/compact preview|prompt)",
            "warm": "Keep the prompt cache warm while idle (/warm [minutes|off|status|ping])",
            "tools": _catalog_command_description("tools"),
            "model": _catalog_command_description("model"),
            "check": _catalog_command_description("check"),
            "commands": "Show command map and detailed command help",
            "discover": _catalog_command_description("discover"),
            "skills": _catalog_command_description("skills"),
            "packs": _catalog_command_description("packs"),
            "plugins": _catalog_command_description("plugins"),
            "prompt": "Load a Prompt File or use MCP Prompt",
            "attach": "Stage file paths or remote URL attachments for the next prompt",
            "system": "Show the current system prompt",
            "usage": "Show current usage statistics",
            "markdown": "Show last assistant message without markdown formatting",
            "environment": "List configured execution environments",
            "process": "Show, attach, or terminate shell processes",
            "events": _catalog_command_description("events"),
            "tasks": _catalog_command_description("tasks"),
            **{name: shortcut.completion_help for name, shortcut in SESSION_SHORTCUTS.items()},
            "session": "Manage sessions (/session list|new|resume|title|fork|delete|pin|unpin|export)",
            "card": _catalog_command_description("card"),
            "agent": _catalog_command_description("agent"),
            "subagents": _catalog_command_description("subagents"),
            "reload": "Reload AgentCards from disk",
            "help": "Show commands and shortcuts",
            "helpers": _catalog_command_description("helpers"),
            "EXIT": "Exit fast-agent, terminating any running workflows",
            "STOP": "Stop this prompting session and move to next workflow step",
        }
        if is_human_input:
            self.commands.pop("prompt", None)  # Remove prompt command in human input mode
            self.commands.pop("tools", None)  # Remove tools command in human input mode
            self.commands.pop("helpers", None)
            self.commands.pop("usage", None)  # Remove usage command in human input mode
        self._add_plugin_commands()
        if live_extra_commands:
            if "exit" in live_extra_commands:
                self.commands.pop("EXIT", None)
                self.commands.pop("STOP", None)
            rebuilt: dict[str, str] = {}
            for k, v in self.commands.items():
                rebuilt[k] = live_extra_commands.get(k, v)
                if k == "mcp" and "copy" in live_extra_commands and "copy" not in rebuilt:
                    rebuilt["copy"] = live_extra_commands["copy"]
            for k, v in live_extra_commands.items():
                if k not in rebuilt:
                    rebuilt[k] = v
            self.commands = rebuilt
        self.agent_types = agent_types or {}
        self._mention_cache: dict[tuple[Any, ...], CompletionEngine._CacheEntry] = {}
        self._mention_cache_ttl_seconds = 3.0
        self._completion_wait_timeout_seconds = 1.5
        self._plugin_completer_cache: dict[
            tuple[str, Path | None], PluginCommandCompletionFunction
        ] = {}
        self._event_descriptor_fetches: set[tuple[str | None, str]] = set()
        if owner_loop is not None:
            self._owner_loop: asyncio.AbstractEventLoop | None = owner_loop
        else:
            try:
                self._owner_loop = asyncio.get_running_loop()
            except RuntimeError:
                self._owner_loop = None

    def _add_plugin_commands(self) -> None:
        if self.agent_provider is None or self.current_agent is None:
            return

        commands = {}
        global_commands = plugin_commands_for_provider(self.agent_provider)
        if global_commands:
            commands.update(global_commands)

        agent = lookup_agent(self.agent_provider, self.current_agent)
        agent_commands = plugin_commands_for_agent(agent)
        if agent_commands:
            commands.update(agent_commands)

        for name, spec in commands.items():
            if name != "session" and name in self.commands:
                continue
            description = spec.description
            if spec.input_hint:
                description = f"{description} {spec.input_hint}"
            if spec.key:
                description = f"{description} (key: {spec.key})"
            self.commands[name] = (
                with_native_session_hint(description) if name == "session" else description
            )

    def _current_plugin_command_spec(
        self,
        command_name: str,
    ) -> tuple[PluginCommandActionSpec, Path | None] | None:
        if self.agent_provider is None or self.current_agent is None:
            return None

        agent = lookup_agent(self.agent_provider, self.current_agent)
        agent_commands = plugin_commands_for_agent(agent)
        if agent_commands:
            spec = agent_commands.get(command_name)
            if spec is not None:
                plugin_agent = cast("PluginCommandAgentProtocol", agent)
                source_path = plugin_agent.config.source_path
                return spec, source_path.parent if source_path is not None else None

        global_commands = plugin_commands_for_provider(self.agent_provider)
        if global_commands:
            spec = global_commands.get(command_name)
            if spec is not None:
                return spec, plugin_command_base_path_for_provider(self.agent_provider)

        return None

    def _get_plugin_command_completer(
        self,
        completer_spec: str,
        base_path: Path | None,
    ) -> PluginCommandCompletionFunction:
        cache_key = (completer_spec, base_path)
        cached = self._plugin_completer_cache.get(cache_key)
        if cached is not None:
            return cached
        loaded = load_plugin_command_completion_function(completer_spec, base_path=base_path)
        self._plugin_completer_cache[cache_key] = loaded
        return loaded

    def _plugin_command_argument_completions(self, text: str) -> list[Completion] | None:
        if not text.startswith("/") or " " not in text or self.current_agent is None:
            return None

        command_token, arguments = text[1:].split(" ", 1)
        resolved_command = self._current_plugin_command_spec(command_token)
        if resolved_command is None:
            return None
        spec, base_path = resolved_command
        if spec is None or spec.completer is None:
            return None

        agent = lookup_agent(self.agent_provider, self.current_agent)
        if agent is None:
            return None

        try:
            raw_tokens = split_commandline(arguments)
        except ValueError:
            raw_tokens = arguments.split()
        trailing_space = arguments.endswith((" ", "\t"))
        current_token = _current_completion_token(raw_tokens, trailing_space=trailing_space)
        completed_tokens = tuple(
            _completed_completion_tokens(raw_tokens, trailing_space=trailing_space)
        )

        try:
            plugin_agent = cast("PluginCommandAgentProtocol", agent)
            completer = self._get_plugin_command_completer(spec.completer, base_path)
            values = self._run_plugin_command_completion(
                lambda: cast(
                    "Coroutine[Any, Any, list[PluginCommandCompletion | str]]",
                    completer(
                        PluginCommandCompletionContext(
                            command_name=command_token,
                            arguments=arguments,
                            current_token=current_token,
                            completed_tokens=completed_tokens,
                            agent=plugin_agent,
                            settings=get_settings(),
                            session_cwd=self.cwd,
                        )
                    ),
                ),
            )
        except Exception:
            logger.debug(f"Plugin command completion failed for /{command_token}", exc_info=True)
            return []
        if values is None:
            return []

        completions: list[Completion] = []
        for value in values:
            item = (
                value
                if isinstance(value, PluginCommandCompletion)
                else PluginCommandCompletion(value=str(value))
            )
            display = item.display or item.value
            detail = item.detail or ""
            if current_token and not (
                starts_with_casefold(item.value, current_token)
                or current_token.casefold() in display.casefold()
                or current_token.casefold() in detail.casefold()
            ):
                continue
            completions.append(
                Completion(
                    item.value,
                    start_position=-len(current_token),
                    display=display,
                    display_meta=detail,
                )
            )
        return completions

    def _current_agent_has_web_tools_enabled(self) -> bool:
        return history_handlers.web_tools_enabled_for_agent(self._current_llm_agent())

    @dataclass(frozen=True)
    class _CompletionSearch:
        search_dir: Path
        prefix: str
        completion_prefix: str

    def _resolve_completion_search(self, partial: str) -> _CompletionSearch | None:
        raw_dir = ""
        prefix = ""
        explicit_current_dir = False
        if partial:
            path_separators = ("/", os.sep) if os.altsep is None else ("/", os.sep, os.altsep)
            if partial.endswith(path_separators):
                raw_dir = partial
                prefix = ""
            else:
                raw_dir, prefix = os.path.split(partial)
                explicit_current_dir = partial.startswith(f".{os.sep}") or (
                    os.altsep is not None and partial.startswith(f".{os.altsep}")
                )

        raw_dir = raw_dir or "."
        expanded_dir = Path(os.path.expandvars(raw_dir)).expanduser()
        if not expanded_dir.is_absolute():
            expanded_dir = (self.cwd or Path.cwd()) / expanded_dir
        expanded_dir = expanded_dir.resolve(strict=False)
        if not expanded_dir.exists() or not expanded_dir.is_dir():
            return None

        completion_prefix = ""
        if raw_dir not in {"", "."}:
            completion_prefix = raw_dir
            if not completion_prefix.endswith(("/", os.sep)):
                completion_prefix = f"{completion_prefix}{os.sep}"
        elif explicit_current_dir:
            completion_prefix = f".{os.sep}"

        return self._CompletionSearch(
            search_dir=expanded_dir,
            prefix=prefix,
            completion_prefix=completion_prefix,
        )

    def _iter_file_completions(
        self,
        partial: str,
        *,
        file_filter: Callable[[Path], bool],
        file_meta: Callable[[Path], str],
        include_hidden_dirs: bool = False,
    ) -> Iterable[Completion]:
        resolved = self._resolve_completion_search(partial)
        if not resolved:
            return []

        search_dir = resolved.search_dir
        prefix = resolved.prefix
        completion_prefix = resolved.completion_prefix
        completions: list[Completion] = []
        try:
            for entry in sorted(search_dir.iterdir()):
                name = entry.name
                is_hidden = name.startswith(".")
                if is_hidden and not (include_hidden_dirs and entry.is_dir()):
                    continue
                if not starts_with_casefold(name, prefix):
                    continue

                completion_text = f"{completion_prefix}{name}" if completion_prefix else name

                if entry.is_dir():
                    completions.append(
                        Completion(
                            completion_text + "/",
                            start_position=-len(partial),
                            display=name + "/",
                            display_meta="directory",
                        )
                    )
                elif entry.is_file() and file_filter(entry):
                    completions.append(
                        Completion(
                            completion_text,
                            start_position=-len(partial),
                            display=name,
                            display_meta=file_meta(entry),
                        )
                    )
        except (PermissionError, FileNotFoundError, NotADirectoryError):
            return []

        return completions

    def _complete_history_files(self, partial: str):
        """Generate completions for history files (.json and .md)."""

        def _history_filter(entry: Path) -> bool:
            return _path_has_suffix(entry, HISTORY_FILE_SUFFIXES)

        def _history_meta(entry: Path) -> str:
            return "JSON history" if _path_has_suffix(entry, JSON_FILE_SUFFIXES) else "Markdown"

        yield from self._iter_file_completions(
            partial,
            file_filter=_history_filter,
            file_meta=_history_meta,
            include_hidden_dirs=True,
        )

    def _complete_prompt_files(self, partial: str):
        """Generate completions for prompt files."""

        def _prompt_filter(entry: Path) -> bool:
            return entry.is_file()

        def _prompt_meta(entry: Path) -> str:
            return (
                "JSON prompt" if _path_has_suffix(entry, JSON_FILE_SUFFIXES) else "Prompt template"
            )

        yield from self._iter_file_completions(
            partial,
            file_filter=_prompt_filter,
            file_meta=_prompt_meta,
            include_hidden_dirs=True,
        )

    def _normalize_turn_preview(self, text: str, *, limit: int = 60) -> str:
        normalized = " ".join(text.split())
        if not normalized:
            return "<no text>"
        if len(normalized) <= limit:
            return normalized
        return normalized[: limit - 1] + "…"

    def _iter_user_turns(self) -> list[PromptMessageExtended]:
        agent_obj = self._current_agent_object()
        history = getattr(agent_obj, "message_history", None)
        if not isinstance(history, Iterable) or isinstance(history, (str, bytes)):
            return []
        return [turn.prompt for turn in collect_user_turns(list(history))]

    def _current_llm_agent(self) -> LlmCapableProtocol | None:
        agent_obj = self._current_agent_object()
        if agent_obj is None or getattr(agent_obj, "llm", None) is None:
            return None
        return cast("LlmCapableProtocol", agent_obj)

    def _current_agent_llm(self) -> FastAgentLLMProtocol | None:
        agent_obj = self._current_llm_agent()
        if agent_obj is None:
            return None
        return agent_obj.llm

    def _resolve_reasoning_values(self) -> list[str]:
        llm = self._current_agent_llm()
        if not llm:
            return []
        values = available_reasoning_values(resolve_reasoning_effort_spec(llm))
        if "auto" in values:
            values = ["adaptive" if value == "auto" else value for value in values]
        return values

    def _llm_supports(self, predicate: Callable[[FastAgentLLMProtocol], bool]) -> bool:
        llm = self._current_agent_llm()
        return llm is not None and predicate(llm)

    def _supports_task_budget_setting(self) -> bool:
        return self._llm_supports(resolve_task_budget_supported)

    def _resolve_task_budget_values(self) -> list[str]:
        return ["off", "20k", "64k", "128k", "256k"] if self._supports_task_budget_setting() else []

    def _resolve_verbosity_values(self) -> list[str]:
        llm = self._current_agent_llm()
        return available_text_verbosity_values(resolve_text_verbosity_spec(llm)) if llm else []

    def _supports_web_search_setting(self) -> bool:
        return self._llm_supports(model_supports_web_search)

    def _supports_x_search_setting(self) -> bool:
        return self._llm_supports(model_supports_x_search)

    def _supports_service_tier_setting(self) -> bool:
        return self._llm_supports(model_supports_service_tier)

    def _resolve_service_tier_values(self) -> list[str]:
        llm = self._current_agent_llm()
        return list(service_tier_command_values(llm)) if llm is not None else []

    def _supports_web_fetch_setting(self) -> bool:
        return self._llm_supports(model_supports_web_fetch)

    def _complete_history_rewind(self, partial: str):
        user_turns = self._iter_user_turns()
        if not user_turns:
            return
        partial_clean = partial.strip()
        for index in range(len(user_turns), 0, -1):
            message = user_turns[index - 1]
            index_str = str(index)
            if partial_clean and not index_str.startswith(partial_clean):
                continue
            yield Completion(
                index_str,
                start_position=-len(partial),
                display=f"turn {index_str}",
                display_meta=self._turn_preview(message),
            )

    def _turn_preview(self, message: "PromptMessageExtended") -> str:
        content = message.content or []
        text = ""
        if content:
            from fast_agent.mcp.helpers.content_helpers import get_text

            text = get_text(content[0])
        if not text or text == "<no text>":
            text = ""
        return self._normalize_turn_preview(text)

    def _complete_session_ids(
        self,
        partial: str,
        *,
        start_position: int | None = None,
        include_current: bool = True,
    ):
        """Generate completions for recent session ids."""
        if self.no_home_mode:
            return

        from fast_agent.session import apply_session_window, get_session_manager
        from fast_agent.session.formatting import extract_session_title, session_display_names

        try:
            manager = self.session_manager or get_session_manager()
        except RuntimeError:
            # A plugin may prefill /resume even when history is disabled.
            return
        current_session = manager.current_session
        current_session_id = current_session.session_id if current_session is not None else None
        sessions = apply_session_window(manager.list_sessions(include_empty=False))
        labels = session_display_names(sessions)
        prefixes = Counter(stored.session_id[:8] for stored in sessions)
        for stored in sessions:
            session_id = stored.session_id
            if not include_current and session_id == current_session_id:
                continue
            display_name = labels[session_id]
            if partial and not (
                starts_with_casefold(session_id, partial)
                or starts_with_casefold(display_name, partial)
            ):
                continue
            display_time = stored.snapshot.last_activity.astimezone().strftime("%Y-%m-%d %H:%M")
            summary = extract_session_title(stored)
            if summary:
                normalized_summary = " ".join(summary.split())
                if len(normalized_summary) > 240:
                    normalized_summary = normalized_summary[:239] + "…"
                display_meta = f"{display_time} • {normalized_summary}"
            else:
                display_meta = display_time
            yield Completion(
                session_id,
                start_position=-len(partial) if start_position is None else start_position,
                display=display_name,
                display_meta=display_meta,
                compact_display=(
                    f"{session_id[:8]}…"
                    if manager.format_version == 9
                    and len(display_name) > 9
                    and prefixes[session_id[:8]] == 1
                    else ""
                ),
            )

    def _complete_agent_card_files(self, partial: str):
        """Generate completions for AgentCard files (.md/.markdown/.yaml/.yml)."""

        def _card_filter(entry: Path) -> bool:
            return _path_has_suffix(entry, AGENT_CARD_FILE_SUFFIXES)

        def _card_meta(_: Path) -> str:
            return "AgentCard"

        yield from self._iter_file_completions(
            partial,
            file_filter=_card_filter,
            file_meta=_card_meta,
            include_hidden_dirs=True,
        )

    @staticmethod
    def _managed_item_completions(
        entries: Iterable[_ManagedCompletionEntry],
        partial: str,
        *,
        managed_only: bool = False,
        include_indices: bool = True,
        unambiguous_names_only: bool = False,
    ) -> Iterator[Completion]:
        entries = list(entries)
        name_counts: Counter[str] = Counter()
        for entry in entries:
            name_counts.update({strip_casefold(name) for name in (entry.name, *entry.aliases)})
        include_numbers = include_indices and (not partial or partial.isdigit())
        for entry in entries:
            if managed_only and not entry.is_managed:
                continue

            name_is_selectable = (
                not unambiguous_names_only or name_counts[strip_casefold(entry.name)] == 1
            )
            if (
                entry.name
                and name_is_selectable
                and (not partial or starts_with_casefold(entry.name, partial))
            ):
                yield Completion(
                    entry.name,
                    start_position=-len(partial),
                    display=entry.name,
                    display_meta=entry.display_meta,
                )

            if include_numbers:
                index_text = str(entry.index)
                if not partial or index_text.startswith(partial):
                    yield Completion(
                        index_text,
                        start_position=-len(partial),
                        display=index_text,
                        display_meta=entry.name,
                    )

    def _complete_local_skill_names(
        self,
        partial: str,
        *,
        managed_only: bool = False,
        include_indices: bool = True,
    ):
        """Generate completions for local skill names and indices."""
        from fast_agent.skills.provenance import read_installed_skill_source
        from fast_agent.skills.registry import SkillRegistry
        from fast_agent.skills.scope import get_manager_directory

        managed_skills_dir = get_manager_directory()
        manifests = SkillRegistry.load_directory(managed_skills_dir)
        if not manifests:
            return

        entries = (
            _ManagedCompletionEntry(
                index=index,
                name=manifest.name,
                is_managed=(
                    read_installed_skill_source(Path(manifest.path).parent).source is not None
                ),
                local_meta="local skill",
                managed_meta="managed skill",
            )
            for index, manifest in enumerate(manifests, 1)
        )
        yield from self._managed_item_completions(
            entries,
            partial,
            managed_only=managed_only,
            include_indices=include_indices,
        )

    def _complete_skill_registries(self, partial: str):
        """Generate completions for configured and MCP-backed skills registries."""
        from fast_agent.skills.configuration import (
            format_marketplace_display_url,
            resolve_skill_registries,
        )

        configured_urls = resolve_skill_registries(get_settings())
        yield from self._complete_registry_urls(
            partial,
            configured_urls=configured_urls,
            display_formatter=format_marketplace_display_url,
        )
        yield from self._complete_mcp_skill_registries(partial, offset=len(configured_urls))

    def _complete_mcp_skill_registries(self, partial: str, *, offset: int = 0):
        """Generate completions for live MCP skill registries."""
        cache_key = (
            "mcp_skill_registries",
            self.current_agent,
            partial,
            offset,
        )
        cached = self._completion_cache_get(cache_key)
        if cached is not None:
            yield from cached
            return

        choices = self._list_mcp_skill_registry_choices()
        partial_lower = partial.lower()
        include_numbers = not partial or partial.isdigit()
        include_servers = bool(partial) and not partial.isdigit()
        completions: list[Completion] = []

        for index, (server_name, display, skill_count) in enumerate(choices, offset + 1):
            skill_word = "skill" if skill_count == 1 else "skills"
            meta = f"{display} ({skill_count:,} {skill_word})"
            index_text = str(index)
            if include_numbers and index_text.startswith(partial):
                completions.append(
                    Completion(
                        index_text,
                        start_position=-len(partial),
                        display=index_text,
                        display_meta=meta,
                    )
                )
            if include_servers:
                if partial_lower.startswith("mcp://"):
                    source = f"mcp://{server_name}"
                    if source.lower().startswith(partial_lower):
                        completions.append(
                            Completion(
                                source,
                                start_position=-len(partial),
                                display=server_name,
                                display_meta=meta,
                            )
                        )
                elif server_name.lower().startswith(partial_lower):
                    completions.append(
                        Completion(
                            server_name,
                            start_position=-len(partial),
                            display=server_name,
                            display_meta=meta,
                        )
                    )

        self._completion_cache_put(cache_key, completions)
        yield from completions

    def _complete_registry_urls(
        self,
        partial: str,
        *,
        configured_urls: "Sequence[str]",
        display_formatter: "Callable[[str], str]",
    ):
        """Generate index/url completions for a registry URL list."""
        include_numbers = not partial or partial.isdigit()
        include_urls = bool(partial) and not partial.isdigit()

        for index, url in enumerate(configured_urls, 1):
            display = display_formatter(url)
            index_text = str(index)
            if include_numbers and index_text.startswith(partial):
                yield Completion(
                    index_text,
                    start_position=-len(partial),
                    display=index_text,
                    display_meta=display,
                )
            if include_urls and starts_with_casefold(url, partial):
                yield Completion(
                    url,
                    start_position=-len(partial),
                    display=index_text,
                    display_meta=display,
                )

    def _complete_registry_paths(self, partial: str):
        """Generate filesystem path completions for registry arguments."""
        candidate = partial.strip()
        if not candidate or "://" in candidate:
            return

        yield from self._complete_shell_paths(candidate, len(candidate))

    def _complete_local_card_pack_names(
        self,
        partial: str,
        *,
        managed_only: bool = False,
        include_indices: bool = True,
    ):
        """Generate completions for installed card packs."""
        from fast_agent.cards.manager import list_local_card_packs
        from fast_agent.paths import resolve_home_paths

        home_paths = resolve_home_paths(get_settings())
        packs = list_local_card_packs(home_paths=home_paths)
        if not packs:
            return

        entries = (
            _ManagedCompletionEntry(
                index=entry.index,
                name=entry.name,
                is_managed=entry.source is not None,
                local_meta="local card pack",
                managed_meta="managed card pack",
            )
            for entry in packs
        )
        yield from self._managed_item_completions(
            entries,
            partial,
            managed_only=managed_only,
            include_indices=include_indices,
        )

    def _complete_card_registries(self, partial: str):
        """Generate completions for configured card registries."""
        from fast_agent.cards.manager import format_marketplace_display_url, resolve_card_registries

        configured_urls = resolve_card_registries(get_settings())
        yield from self._complete_registry_urls(
            partial,
            configured_urls=configured_urls,
            display_formatter=format_marketplace_display_url,
        )

    def _complete_local_plugin_names(
        self,
        partial: str,
        *,
        managed_only: bool = False,
        include_indices: bool = True,
        all_scopes: bool = False,
        unambiguous_names_only: bool = False,
        scope: Literal["global", "project"] | None = None,
    ):
        """Generate completions for installed plugins."""
        from fast_agent.paths import resolve_home_paths
        from fast_agent.plugins.configuration import installed_plugin_roots
        from fast_agent.plugins.operations import list_local_plugins
        from fast_agent.utils.text import strip_to_none

        settings = get_settings()
        home_paths = resolve_home_paths(settings)
        all_roots = installed_plugin_roots(settings, project_plugins=home_paths.plugins)
        shared_global_root: Path | None = None
        if all_scopes:
            roots = all_roots
            if scope == "global" and all(root_scope != "global" for root_scope, _ in roots):
                global_home_value = strip_to_none(settings._fast_agent_global_plugin_home)
                if global_home_value is not None:
                    shared_global_root = (
                        Path(global_home_value).expanduser() / "plugins"
                    ).resolve()
        else:
            roots_by_scope = dict(all_roots)
            target_scope = scope or ("global" if "global" in roots_by_scope else "project")
            target_root = roots_by_scope.get(target_scope)
            if target_root is None and target_scope == "global":
                global_home_value = strip_to_none(settings._fast_agent_global_plugin_home)
                if global_home_value is not None:
                    target_root = Path(global_home_value).expanduser() / "plugins"
            if target_root is None:
                return
            roots = [(target_scope, target_root)]
        scoped_plugins = [
            (root_scope, plugin)
            for root_scope, root in roots
            for plugin in list_local_plugins(destination_root=root)
        ]
        if not scoped_plugins:
            return

        entries = (
            _ManagedCompletionEntry(
                index=index,
                name=entry.name,
                is_managed=entry.source is not None,
                local_meta="local plugin",
                managed_meta="managed plugin",
                aliases=(entry.plugin_dir.name,),
            )
            for index, (entry_scope, entry) in enumerate(scoped_plugins, 1)
            if scope is None
            or entry_scope == scope
            or (
                shared_global_root is not None
                and entry.plugin_dir.parent.resolve() == shared_global_root
            )
        )
        yield from self._managed_item_completions(
            entries,
            partial,
            managed_only=managed_only,
            include_indices=include_indices,
            unambiguous_names_only=unambiguous_names_only,
        )

    def _complete_plugin_registries(self, partial: str):
        """Generate completions for configured plugin registries."""
        from fast_agent.plugins.configuration import resolve_registries

        configured_urls = resolve_registries(get_settings())
        yield from self._complete_registry_urls(
            partial,
            configured_urls=configured_urls,
            display_formatter=lambda value: value,
        )

    def _complete_executables(self, partial: str, max_results: int = 100):
        """Complete executable names from PATH.

        Args:
            partial: The partial executable name to match.
            max_results: Maximum number of completions to yield (default 100).
                        Limits scan time on systems with large PATH.
        """
        seen = set()
        count = 0
        for path_dir in os.environ.get("PATH", "").split(os.pathsep):
            if count >= max_results:
                break
            try:
                for entry in Path(path_dir).iterdir():
                    if count >= max_results:
                        break
                    if entry.is_file() and os.access(entry, os.X_OK):
                        name = entry.name
                        if name.startswith(partial) and name not in seen:
                            seen.add(name)
                            count += 1
                            yield Completion(
                                name,
                                start_position=-len(partial),
                                display=name,
                                display_meta="executable",
                            )
            except (PermissionError, FileNotFoundError):
                pass

    def _is_shell_path_token(self, token: str) -> bool:
        if not token:
            return False
        if token.startswith((".", "~", os.sep)):
            return True
        if os.sep in token:
            return True
        return bool(os.altsep and os.altsep in token)

    @staticmethod
    def _shell_current_token(shell_text: str) -> str:
        quote_char: str | None = None
        escaped = False
        token_start = 0
        for index, char in enumerate(shell_text):
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if quote_char is not None:
                if char == quote_char:
                    quote_char = None
                continue
            if char in {"'", '"'}:
                quote_char = char
                continue
            if char.isspace():
                token_start = index + 1
        return shell_text[token_start:]

    @staticmethod
    def _quote_shell_path_completion(completion: Completion) -> Completion:
        return Completion(
            join_commandline([completion.text]),
            start_position=completion.start_position,
            display=completion.display_text,
            display_meta=completion.display_meta,
        )

    def _quoted_shell_path_completions(self, partial: str, delete_len: int) -> list[Completion]:
        return [
            self._quote_shell_path_completion(completion)
            for completion in self._complete_shell_paths(partial, delete_len)
        ]

    def _iter_directory_path_completions(
        self,
        partial: str,
        *,
        delete_len: int,
        max_results: int | None = None,
        transform_text: Callable[[str], str] | None = None,
    ):
        resolved = self._resolve_completion_search(partial)
        if not resolved:
            return

        search_dir = resolved.search_dir
        prefix = resolved.prefix
        completion_prefix = resolved.completion_prefix

        try:
            count = 0
            for entry in sorted(search_dir.iterdir()):
                if max_results is not None and count >= max_results:
                    break
                name = entry.name
                if name.startswith(".") and not prefix.startswith("."):
                    continue
                if not starts_with_casefold(name, prefix):
                    continue

                is_dir = entry.is_dir()
                suffix = "/" if is_dir else ""
                completion_text = (
                    f"{completion_prefix}{name}" if completion_prefix else name
                ) + suffix
                yield Completion(
                    transform_text(completion_text) if transform_text else completion_text,
                    start_position=-delete_len,
                    display=name + suffix,
                    display_meta="directory" if is_dir else "file",
                )
                count += 1
        except (PermissionError, FileNotFoundError, NotADirectoryError):
            pass

    def _complete_shell_paths(self, partial: str, delete_len: int, max_results: int = 100):
        """Complete file/directory paths for shell commands."""
        yield from self._iter_directory_path_completions(
            partial, delete_len=delete_len, max_results=max_results
        )

    def _complete_local_attachment_paths(self, partial: str) -> list[Completion]:
        decoded_partial = unquote(partial)
        if starts_with_casefold(decoded_partial, "file://"):
            from fast_agent.ui.prompt.attachment_tokens import normalize_local_attachment_reference

            try:
                decoded_partial = str(
                    normalize_local_attachment_reference(decoded_partial, cwd=self.cwd)
                )
            except ValueError:
                return []

        return list(
            self._iter_directory_path_completions(
                decoded_partial,
                delete_len=len(partial),
                transform_text=encode_local_attachment_reference,
            )
        )

    def _complete_subcommands(
        self,
        parts: Sequence[str],
        remainder: str,
        subcommands: Mapping[str, str],
    ) -> Iterator[Completion]:
        """Yield completions for subcommand names from a dict.

        Args:
            parts: Split parts of the remainder text
            remainder: Full remainder text after the command prefix
            subcommands: Dict mapping subcommand names to descriptions
        """
        if not parts or (len(parts) == 1 and not remainder.endswith(" ")):
            partial = parts[0] if parts else ""
            for subcmd, description in subcommands.items():
                if starts_with_casefold(subcmd, partial):
                    yield Completion(
                        subcmd,
                        start_position=-len(partial),
                        display=subcmd,
                        display_meta=description,
                    )

    @staticmethod
    def _configured_mcp_server_target(server_config: Any) -> str | None:
        target_parts = _mcp_server_target_parts(server_config)

        if isinstance(target_parts.url, str):
            normalized = target_parts.url.strip()
            if normalized:
                if target_parts.management == "provider":
                    normalized = provider_managed_base_url(normalized)
                # Query values, fragments and URL credentials do not belong in the menu.
                endpoint, query, _ = redact_mcp_url(normalized).partition("?")
                return endpoint.partition("#")[0] + ("?…" if query else "")

        if isinstance(target_parts.command, str):
            command = target_parts.command.strip()
            if command:
                args: list[str] = []
                if isinstance(target_parts.args, list):
                    args = [str(value) for value in target_parts.args]
                return join_commandline([command, *args], syntax="posix")

        return None

    @staticmethod
    def _format_mcp_server_meta(target: str | None) -> str:
        if not target:
            return ""
        if len(target) > 80:
            return f"{target[:79]}…"
        return target

    def _runtime_mcp_servers(self) -> _ConfiguredMcpServers:
        configured: set[str] = set()
        attached: set[str] = set()
        server_targets: dict[str, str] = {}

        if self.agent_provider is None or not self.current_agent:
            return _ConfiguredMcpServers(configured, attached, server_targets)

        try:
            agent = lookup_agent(self.agent_provider, self.current_agent)
            aggregator = getattr(agent, "aggregator", None)
            if aggregator is None:
                return _ConfiguredMcpServers(configured, attached, server_targets)
            attached.update(aggregator.list_attached_servers())
            configured.update(aggregator.list_configured_detached_servers())
            context = getattr(aggregator, "context", None)
            server_registry = getattr(context, "server_registry", None)
            registry_data = getattr(server_registry, "registry", None)
        except Exception:
            return _ConfiguredMcpServers(configured, attached, server_targets)

        config = getattr(agent, "mcp_config", None)
        self._add_registry_mcp_servers(registry_data, configured, server_targets, mcp_config=config)
        if isinstance(config, McpConfig) and config.session_keys():
            for server in config.servers():
                if server.source == "session":
                    configured.add(server.key)
                    server_targets[server.key] = " · ".join(
                        part
                        for part in (
                            "session",
                            server.description,
                            server.launcher or server.transport,
                        )
                        if part
                    )
        return _ConfiguredMcpServers(configured, attached, server_targets)

    def _settings_mcp_servers(self) -> _ConfiguredMcpServers:
        configured: set[str] = set()
        server_targets: dict[str, str] = {}
        try:
            settings = get_settings(no_home=self.no_home_mode)
        except Exception:
            return _ConfiguredMcpServers(configured, set(), server_targets)
        if settings.mcp is None:
            return _ConfiguredMcpServers(configured, set(), server_targets)
        self._add_registry_mcp_servers(
            settings.mcp.servers,
            configured,
            server_targets,
        )
        return _ConfiguredMcpServers(configured, set(), server_targets)

    def _add_registry_mcp_servers(
        self,
        registry_data: object,
        configured: set[str],
        server_targets: dict[str, str],
        *,
        mcp_config: McpConfig | None = None,
    ) -> None:
        if not isinstance(registry_data, dict):
            return
        for name, server_config in registry_data.items():
            server_name = str(name)
            configured.add(server_name)
            is_global = (
                isinstance(server_config, MCPServerSettings) and server_config._from_global_home
            )
            description = _mcp_server_target_values(server_config).get("description")
            if isinstance(mcp_config, McpConfig):
                description = (
                    mcp_config.description_override(server_name, server_config) or description
                )
            parts = ["global"] if is_global else []
            if isinstance(description, str) and description.strip():
                parts.append(" ".join(description.split()))
            # Never expose arguments from a shared stdio definition.
            if not is_global or server_config.url:
                target = self._configured_mcp_server_target(server_config)
                if target:
                    parts.append(target)
            if parts:
                server_targets[server_name] = " · ".join(parts)

    def _complete_configured_mcp_servers(self, partial: str, *, use_labels: bool = False):
        runtime_servers = self._runtime_mcp_servers()
        settings_servers = self._settings_mcp_servers()
        server_targets = {
            **settings_servers.server_targets,
            **runtime_servers.server_targets,
        }
        inventory = server_inventory_for(self._current_agent_object())
        if inventory is not None:
            # /connect takes a registry key; /mcp attach uses the inspector's labels.
            candidates = [(s.label if use_labels else s.key, s.key) for s in inventory.attachable]
        else:
            configured = runtime_servers.configured | settings_servers.configured
            candidates = [(name, name) for name in configured - runtime_servers.attached]

        for label, key in sorted(candidates):
            if partial and not (
                starts_with_casefold(label, partial) or starts_with_casefold(key, partial)
            ):
                continue
            yield Completion(
                join_commandline([label], syntax="posix"),
                start_position=-len(partial),
                display=label,
                display_meta=self._format_mcp_server_meta(server_targets.get(key)),
            )

    def _configured_mcp_auth_mode(self, key: str) -> str | None:
        config = getattr(self._current_agent_object(), "mcp_config", None)
        if isinstance(config, McpConfig):
            return config.configured_auth_mode(key)
        try:
            settings = get_settings(no_home=self.no_home_mode)
        except Exception:
            return None
        server = settings.mcp.servers.get(key) if settings.mcp else None
        return display_auth_mode(server) if server else None

    def _mcp_connect_target_hint(self, partial: str) -> Completion:
        return Completion(
            partial,
            start_position=-len(partial),
            display="[url|npx|uvx|stdio]",
            display_meta="enter url, npx/uvx, or stdio cmd",
        )

    @staticmethod
    def _mcp_connect_context(remainder: str) -> McpConnectCompletionState:
        """Classify completion context for `/mcp connect ...`.

        `target_count` is the number of fully-formed target tokens before
        `partial`, which is the token currently being edited.
        """

        completed, _, partial, trailing_space = CompletionEngine._split_completion_commandline(
            remainder
        )
        targets: list[str] = []
        flags: set[str] = set()
        value_flag = None
        context: McpConnectCompletionContext
        for token in completed:
            if value_flag:
                value_flag = None
            elif token == "--":
                context = "passthrough"
                break
            elif flag := connect_flag_name(token):
                flags.add(flag)
                if connect_flag_requires_value_token(token):
                    value_flag = flag
            else:
                targets.append(token)
        else:
            if value_flag:
                context = "flag_value"
            elif trailing_space:
                context = "new_token"
            elif connect_flag_name(partial) or partial.startswith("--"):
                context = "flag"
            else:
                context = "target"
        return McpConnectCompletionState(
            context,
            len(targets),
            partial,
            targets[0] if targets else "",
            frozenset(flags),
            value_flag,
        )

    def _current_agent_object(self) -> object | None:
        if self.agent_provider is None or not self.current_agent:
            return None
        try:
            return lookup_agent(self.agent_provider, self.current_agent)
        except Exception:
            return None

    async def _list_tool_completion_entries(self) -> list[ToolCompletionEntry]:
        agent = self._current_agent_object()
        if not callable(getattr(agent, "list_tools", None)):
            return []
        surface = await resolve_tool_surface(cast("ToolLister", agent), refresh=False)
        attached_servers = _attached_mcp_servers_for_completion(self)
        ptc = surface.programmatic

        entries: list[ToolCompletionEntry] = []
        if ptc is not None and surface.find(PTC_QUERY) is None:
            entries.append(
                ToolCompletionEntry(
                    name=PTC_QUERY,
                    local_name=PTC_QUERY,
                    display=PTC_QUERY,
                    display_meta="code tool · as sent to the model",
                )
            )

        ordered_tools = sorted(
            surface.tools,
            key=lambda st: (
                0 if st.exposure is ToolExposure.MODEL else (1 if not st.deferred else 2)
            ),
        )
        for surface_tool in ordered_tools:
            if ptc is None:
                exposure_tag: str | None = None
            elif surface_tool.tool.name == ptc.tool_name:
                exposure_tag = "code tool"
            elif surface_tool.exposure is ToolExposure.MODEL:
                exposure_tag = "model"
            elif surface_tool.deferred:
                exposure_tag = "search"
            else:
                exposure_tag = "code"
            entries.append(
                make_tool_completion_entry(
                    surface_tool.tool.name,
                    source=surface_tool.source,
                    exposure_tag=exposure_tag,
                    description=surface_tool.tool.description or "View complete JSON schema",
                    attached_servers=attached_servers,
                )
            )
        return entries

    @staticmethod
    def _feature_enabled(value: object | None) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        try:
            return bool(value)
        except Exception:
            return True

    @staticmethod
    def _resource_capability_enabled(capabilities: object | None) -> bool:
        if capabilities is None:
            return False
        return CompletionEngine._feature_enabled(getattr(capabilities, "resources", None))

    @staticmethod
    def _resource_server_status_enabled(status: object) -> bool:
        return getattr(
            status, "is_connected", None
        ) is True and CompletionEngine._resource_capability_enabled(
            getattr(status, "server_capabilities", None)
        )

    @staticmethod
    def _resource_server_names_from_status(status_map: object) -> list[str] | None:
        if not isinstance(status_map, dict):
            return None
        names = {
            str(server_name)
            for server_name, status in status_map.items()
            if CompletionEngine._resource_server_status_enabled(status)
        }
        return sorted(names)

    async def _resource_server_names_from_status_api(
        self,
        aggregator: object,
    ) -> list[str] | None:
        collect_status = getattr(aggregator, "collect_server_status", None)
        if not callable(collect_status):
            return None
        try:
            status_result = collect_status()
            status_map = (
                await status_result if inspect.isawaitable(status_result) else status_result
            )
        except Exception:
            return None
        return self._resource_server_names_from_status(status_map)

    async def _resource_server_names_from_capabilities_api(
        self,
        aggregator: object,
    ) -> list[str]:
        list_attached = getattr(aggregator, "list_attached_servers", None)
        get_capabilities = getattr(aggregator, "get_capabilities", None)
        if not callable(list_attached) or not callable(get_capabilities):
            return []

        names: set[str] = set()
        try:
            attached_servers = list_attached()
        except Exception:
            return []
        if not isinstance(attached_servers, Sequence) or isinstance(attached_servers, (str, bytes)):
            try:
                attached_servers = list(attached_servers)
            except TypeError:
                return []

        for server_name in attached_servers:
            try:
                cap_result = get_capabilities(server_name)
                capabilities = await cap_result if inspect.isawaitable(cap_result) else cap_result
            except Exception:
                continue
            if self._resource_capability_enabled(capabilities):
                names.add(str(server_name))
        return sorted(names)

    async def _list_connected_resource_servers(self) -> list[str]:
        agent = self._current_agent_object()
        if agent is None:
            return []

        try:
            aggregator = getattr(agent, "aggregator", None)
        except Exception:
            return []
        if aggregator is None:
            return []

        names = await self._resource_server_names_from_status_api(aggregator)
        if names is not None:
            return names
        return await self._resource_server_names_from_capabilities_api(aggregator)

    def _completion_cache_get(self, key: tuple[Any, ...]) -> tuple[Completion, ...] | None:
        cached = self._mention_cache.get(key)
        if cached is None:
            return None
        if (time.monotonic() - cached.created_at) > self._mention_cache_ttl_seconds:
            self._mention_cache.pop(key, None)
            return None
        return cached.completions

    def _completion_cache_put(self, key: tuple[Any, ...], completions: list[Completion]) -> None:
        self._mention_cache[key] = self._CacheEntry(
            created_at=time.monotonic(),
            completions=tuple(completions),
        )

    def _run_async_completion(
        self, create_awaitable: Callable[[], Coroutine[Any, Any, CompletionResultT]]
    ) -> CompletionResultT | None:
        owner_loop = self._owner_loop
        if owner_loop is not None:
            if not owner_loop.is_running():
                return None
            try:
                current_loop = asyncio.get_running_loop()
            except RuntimeError:
                current_loop = None

            if current_loop is owner_loop:
                return None

            awaitable = create_awaitable()
            future = asyncio.run_coroutine_threadsafe(awaitable, owner_loop)
            try:
                return future.result(timeout=self._completion_wait_timeout_seconds)
            except FuturesTimeoutError:
                future.cancel()
                return None
            except Exception:
                return None

        try:
            awaitable = create_awaitable()
            return run_coroutine(
                asyncio.wait_for(awaitable, timeout=self._completion_wait_timeout_seconds)
            )
        except Exception:
            return None

    def _run_plugin_command_completion(
        self,
        create_awaitable: Callable[
            [],
            Coroutine[Any, Any, list[PluginCommandCompletion | str]],
        ],
    ) -> list[PluginCommandCompletion | str] | None:
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        owner_loop = self._owner_loop
        if owner_loop is not None and current_loop is not owner_loop:
            return self._run_async_completion(create_awaitable)

        timeout = self._completion_wait_timeout_seconds
        if current_loop is None or not current_loop.is_running():
            try:
                return run_coroutine(asyncio.wait_for(create_awaitable(), timeout=timeout))
            except Exception:
                logger.debug("Plugin command completion coroutine failed", exc_info=True)
                return None

        # Synchronous callers on the active loop fall back to a bounded worker thread.
        # Hooks invoked on this compatibility path must not touch loop-bound MCP transports.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fast-agent-completer")
        future = executor.submit(
            lambda: run_coroutine(asyncio.wait_for(create_awaitable(), timeout=timeout))
        )
        try:
            return future.result(timeout=timeout)
        except FuturesTimeoutError:
            future.cancel()
            return None
        except Exception:
            logger.debug("Plugin command completion worker failed", exc_info=True)
            return None
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    async def _list_server_resource_uris(self, server_name: str) -> list[str]:
        agent = self._current_agent_object()
        list_resources = getattr(agent, "list_resources", None)
        if not callable(list_resources):
            return []

        try:
            raw_result = list_resources(namespace=server_name)
            result = await raw_result if inspect.isawaitable(raw_result) else raw_result
        except Exception:
            return []

        uris = self._server_result_list(result, server_name)
        return [str(uri) for uri in uris]

    def _list_mcp_prompt_entries(self) -> list[tuple[str, str, str]]:
        """Return cached (server_name, prompt_name, description) tuples for the active agent."""
        cache_key = ("mcp_prompts", self.current_agent)
        cached = self._completion_cache_get(cache_key)
        if cached is not None:
            return [
                (
                    str(c.display_text),
                    c.text,
                    str(c.display_meta_text),
                )
                for c in cached
            ]

        agent = self._current_agent_object()
        if agent is None:
            return []

        from typing import Protocol, runtime_checkable

        @runtime_checkable
        class _PromptLister(Protocol):
            async def list_prompts(self) -> Mapping[str, list[Any]]: ...

        if not isinstance(agent, _PromptLister):
            return []

        raw = self._run_async_completion(agent.list_prompts)
        if not isinstance(raw, Mapping):
            return []

        entries: list[tuple[str, str, str]] = []
        cache_items: list[Completion] = []
        for server_name, prompts in raw.items():
            if not isinstance(prompts, list):
                continue
            for prompt in prompts:
                if not prompt.name:
                    continue
                desc = " ".join(prompt.description.split()) if prompt.description else ""
                entries.append((str(server_name), prompt.name, desc))
                cache_items.append(
                    Completion(prompt.name, display=str(server_name), display_meta=desc)
                )

        self._completion_cache_put(cache_key, cache_items)
        return entries

    def _complete_mcp_prompts(self, partial: str) -> list[Completion]:
        """Complete attached MCP server prompts for `/prompt <name>`."""
        entries = self._list_mcp_prompt_entries()
        if not entries:
            return []

        reserved = {"list", "load"}
        name_counts: dict[str, int] = {}
        for _, prompt_name, _ in entries:
            name_counts[prompt_name] = name_counts.get(prompt_name, 0) + 1

        completions: list[Completion] = []
        for server_name, prompt_name, desc in entries:
            namespaced = f"{server_name}-{prompt_name}"
            value = (
                namespaced
                if name_counts[prompt_name] > 1 or prompt_name.lower() in reserved
                else prompt_name
            )
            if partial and not (
                starts_with_casefold(value, partial)
                or starts_with_casefold(prompt_name, partial)
                or starts_with_casefold(namespaced, partial)
            ):
                continue
            if desc:
                short_desc = f"{desc[:61]}…" if len(desc) > 62 else desc
                meta = f"{server_name} · {short_desc}"
            else:
                meta = f"MCP prompt ({server_name})"
            completions.append(
                Completion(
                    value,
                    start_position=-len(partial),
                    display=value,
                    display_meta=meta,
                )
            )
        return completions

    def _list_mcp_skill_registry_choices(self) -> list[tuple[str, str, int]]:
        agent = self._current_agent_object()
        if agent is None:
            return []

        aggregator = getattr(agent, "aggregator", None)
        cached_registries = getattr(aggregator, "cached_mcp_skill_registries", None)
        if not callable(cached_registries):
            return []

        try:
            registries = cached_registries()
        except Exception:
            return []

        choices: list[tuple[str, str, int]] = []
        for registry in registries:
            server_name = getattr(registry, "server_name", None)
            if not isinstance(server_name, str) or not server_name:
                continue
            display_name = getattr(registry, "display_name", None)
            display = display_name if isinstance(display_name, str) else f"mcp-server {server_name}"
            skills = getattr(registry, "skills", ())
            try:
                skill_count = len(skills)
            except TypeError:
                skill_count = 0
            choices.append((server_name, display, skill_count))

        return sorted(choices, key=lambda choice: choice[0].lower())

    async def _list_server_resource_templates(self, server_name: str) -> list[ResourceTemplate]:
        aggregator = getattr(self._current_agent_object(), "aggregator", None)
        list_templates = getattr(aggregator, "list_resource_templates", None)
        if not callable(list_templates):
            return []

        try:
            raw_result = list_templates(server_name)
            result = await raw_result if inspect.isawaitable(raw_result) else raw_result
        except Exception:
            return []

        templates = self._server_result_list(result, server_name)
        return [template for template in templates if isinstance(template, ResourceTemplate)]

    @staticmethod
    def _server_result_list(result: object, server_name: str) -> list[object]:
        if not isinstance(result, dict):
            return []
        result_by_server = cast("dict[str, object]", result)
        values = result_by_server.get(server_name)
        if not isinstance(values, list):
            return []
        return list(values)

    async def _complete_server_template_argument(
        self,
        server_name: str,
        template_uri: str,
        argument_name: str,
        value: str,
        context_args: dict[str, str] | None = None,
    ) -> list[str]:
        aggregator = getattr(self._current_agent_object(), "aggregator", None)
        complete_argument = getattr(aggregator, "complete_resource_argument", None)
        if not callable(complete_argument):
            return []

        try:
            raw_completion = complete_argument(
                server_name=server_name,
                template_uri=template_uri,
                argument_name=argument_name,
                value=value,
                context_args=context_args,
            )
            completion = (
                await raw_completion if inspect.isawaitable(raw_completion) else raw_completion
            )
            values = getattr(completion, "values", None)
        except Exception:
            return []
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            return []
        return [str(item) for item in values]

    @staticmethod
    def _split_mention_argument_section(remainder: str) -> MentionArgumentSection | None:
        """Split a mention remainder into template URI and argument text.

        Returns ``None`` when no trailing argument section has been started.
        The argument section starts at the first unmatched ``{`` from the end,
        while URI-template placeholders remain balanced ``{...}`` segments.
        """

        open_index: int | None = None
        depth = 0

        for index, char in enumerate(remainder):
            if char == "{":
                if depth == 0:
                    open_index = index
                depth += 1
                continue
            if char == "}" and depth > 0:
                depth -= 1
                if depth == 0:
                    open_index = None

        if depth == 0 or open_index is None:
            return None
        if depth != 1:
            return None

        return MentionArgumentSection(
            template_uri=remainder[:open_index],
            argument_text=remainder[open_index + 1 :],
        )

    @classmethod
    def _mention_context(
        cls,
        *,
        token: str,
        kind: str,
        server_name: str | None = None,
        partial: str = "",
        template_uri: str | None = None,
        argument_name: str | None = None,
        argument_value: str = "",
        context_args: dict[str, str] | None = None,
    ) -> _MentionContext:
        return cls._MentionContext(
            token=token,
            kind=kind,
            server_name=server_name,
            partial=partial,
            template_uri=template_uri,
            argument_name=argument_name,
            argument_value=argument_value,
            context_args=context_args or {},
        )

    @staticmethod
    def _completed_mention_arguments(argument_text: str) -> tuple[dict[str, str], str]:
        context_args: dict[str, str] = {}
        raw_segments = [segment.strip() for segment in argument_text.strip().split(",")]
        if not raw_segments:
            return context_args, ""

        for segment in raw_segments[:-1]:
            if "=" not in segment:
                continue
            key, value = segment.split("=", 1)
            key = key.strip()
            if key:
                context_args[key] = value.strip()

        return context_args, raw_segments[-1]

    def _argument_mention_context(
        self,
        *,
        token: str,
        server_name: str,
        split_result: MentionArgumentSection,
    ) -> _MentionContext | None:
        argument_text = split_result.argument_text
        if "}" in argument_text:
            return None

        context_args, current_segment = self._completed_mention_arguments(argument_text)
        if not current_segment or "=" not in current_segment:
            return self._mention_context(
                token=token,
                kind="argument_name",
                server_name=server_name,
                partial=current_segment,
                template_uri=split_result.template_uri,
                context_args=context_args,
            )

        argument_name, value_partial = current_segment.split("=", 1)
        return self._mention_context(
            token=token,
            kind="argument_value",
            server_name=server_name,
            partial=value_partial,
            template_uri=split_result.template_uri,
            argument_name=argument_name.strip(),
            argument_value=value_partial,
            context_args=context_args,
        )

    def _mention_context_for_text(self, text: str) -> _MentionContext | None:
        match = self._MENTION_RE.search(text)
        if not match:
            return None

        token = match.group(1)
        payload = token[1:]
        if ":" not in payload:
            return self._mention_context(token=token, kind="server", partial=payload)

        server_name, remainder = payload.split(":", 1)
        if not server_name:
            return None

        split_result = (
            None
            if self._is_tool_mention_server(server_name)
            else self._split_mention_argument_section(remainder)
        )
        if split_result is None:
            return self._mention_context(
                token=token,
                kind="resource",
                server_name=server_name,
                partial=remainder,
            )

        return self._argument_mention_context(
            token=token,
            server_name=server_name,
            split_result=split_result,
        )

    def _mention_server_meta(self, server_name: str) -> str:
        if server_name == FILE_MENTION_SERVER:
            return "local file attachment"
        if server_name == URL_MENTION_SERVER:
            return "remote URL attachment"
        if self._is_tool_mention_server(server_name):
            return "PTC function definition"
        return "connected mcp server (resources)"

    def _mention_server_completions(self, context: _MentionContext) -> list[Completion]:
        cache_key = (
            "resource_server",
            self.current_agent,
            context.partial,
        )
        cached = self._completion_cache_get(cache_key)
        if cached is not None:
            return list(cached)

        server_names = self._run_async_completion(self._list_connected_resource_servers) or []
        tool_mentions = self._ptc_tool_mentions()
        if tool_mentions is not None:
            # With PTC, "tool" names functions even if an MCP resource server uses the name.
            server_names = [name for name in server_names if name != TOOL_MENTION_SERVER]
        server_names = list(dict.fromkeys([*server_names, FILE_MENTION_SERVER, URL_MENTION_SERVER]))
        if starts_with_casefold(TOOL_MENTION_SERVER, context.partial) and tool_mentions:
            server_names.append(TOOL_MENTION_SERVER)
        completions = [
            Completion(
                f"{server_name}:",
                start_position=-len(context.partial),
                display=server_name,
                display_meta=self._mention_server_meta(server_name),
            )
            for server_name in server_names
            if not context.partial or starts_with_casefold(server_name, context.partial)
        ]
        self._completion_cache_put(cache_key, completions)
        return completions

    async def _list_tool_mention_entries(self) -> tuple[bool, list[Completion]]:
        """Whether the current agent uses PTC, and completions for its functions."""
        surface = await resolve_tool_mention_surface(self._current_agent_object(), refresh=False)
        if surface.programmatic is None:
            return False, []

        attached_servers = _attached_mcp_servers_for_completion(self)
        entries: list[Completion] = []
        for function in sorted(
            surface.programmatic_functions(), key=lambda tool: not tool.deferred
        ):
            if not function.python_name:
                continue
            entry = make_tool_completion_entry(
                function.python_name,
                source=function.source or "PTC",
                exposure_tag="search" if function.deferred else "code",
                description=function.tool.description,
                extra_meta=(f"~{function.stub_tokens} tok",),
                attached_servers=attached_servers,
            )
            entries.append(
                Completion(entry.name, display=entry.display, display_meta=entry.display_meta)
            )
        return True, entries

    def _ptc_tool_mentions(self) -> tuple[Completion, ...] | None:
        """Completions for ``^tool:`` mentions; None when the current agent does not use PTC.

        While the surface cannot be looked up, ``^tool:`` is assumed to name PTC functions.
        """
        if self._completion_cache_get(("tool_mention_off", self.current_agent)) is not None:
            return None
        cache_key = ("tool_mention", self.current_agent)
        cached = self._completion_cache_get(cache_key)
        if cached is not None:
            return cached

        lookup = self._run_async_completion(self._list_tool_mention_entries)
        if lookup is None:
            return ()
        enabled, entries = lookup
        if not enabled:
            self._completion_cache_put(("tool_mention_off", self.current_agent), [])
            return None
        self._completion_cache_put(cache_key, entries)
        return tuple(entries)

    def _tool_mention_entries(self) -> tuple[Completion, ...]:
        return self._ptc_tool_mentions() or ()

    def _is_tool_mention_server(self, server_name: str) -> bool:
        """Whether ``^<server_name>:`` names PTC functions rather than MCP resources."""
        return server_name == TOOL_MENTION_SERVER and self._ptc_tool_mentions() is not None

    def _mention_tool_completions(self, partial: str) -> list[Completion]:
        return [
            Completion(
                entry.text,
                start_position=-len(partial),
                display=entry.display,
                display_meta=entry.display_meta,
            )
            for entry in self._tool_mention_entries()
            if match_tool_name_prefix(entry.text, partial)
        ]

    def _mention_url_completions(self, partial: str) -> list[Completion]:
        return [
            Completion(
                scheme,
                start_position=-len(partial),
                display=scheme,
                display_meta="remote URL attachment",
            )
            for scheme in ("https://", "http://")
            if not partial or starts_with_casefold(scheme, partial)
        ]

    def _mention_remote_resource_completions(
        self,
        context: _MentionContext,
    ) -> list[Completion]:
        if context.server_name is None:
            return []

        cache_key = (
            "resource",
            self.current_agent,
            context.server_name,
            context.partial,
        )
        cached = self._completion_cache_get(cache_key)
        if cached is not None:
            return list(cached)

        server_name = context.server_name
        resources = (
            self._run_async_completion(lambda: self._list_server_resource_uris(server_name)) or []
        )
        templates = (
            self._run_async_completion(lambda: self._list_server_resource_templates(server_name))
            or []
        )

        completions = [
            Completion(
                uri,
                start_position=-len(context.partial),
                display=uri,
                display_meta="resource",
            )
            for uri in sorted(set(resources))
            if not context.partial or starts_with_casefold(uri, context.partial)
        ]
        completions.extend(
            Completion(
                f"{template.uri_template}{{",
                start_position=-len(context.partial),
                display=template.uri_template,
                display_meta="resource template",
            )
            for template in templates
            if not context.partial or starts_with_casefold(template.uri_template, context.partial)
        )

        self._completion_cache_put(cache_key, completions)
        return completions

    def _mention_resource_completions(self, context: _MentionContext) -> list[Completion]:
        if context.server_name is not None and self._is_tool_mention_server(context.server_name):
            return self._mention_tool_completions(context.partial)
        if context.server_name == FILE_MENTION_SERVER:
            return self._complete_local_attachment_paths(context.partial)
        if context.server_name == URL_MENTION_SERVER:
            return self._mention_url_completions(context.partial)
        return self._mention_remote_resource_completions(context)

    def _mention_argument_name_completions(
        self,
        context: _MentionContext,
    ) -> list[Completion]:
        if not context.template_uri:
            return []
        return [
            Completion(
                f"{argument_name}=",
                start_position=-len(context.partial),
                display=argument_name,
                display_meta="template argument",
            )
            for argument_name in template_argument_names(context.template_uri)
            if argument_name not in context.context_args
            if not context.partial or starts_with_casefold(argument_name, context.partial)
        ]

    def _mention_argument_value_completions(
        self,
        context: _MentionContext,
    ) -> list[Completion]:
        if not context.template_uri or not context.argument_name or not context.server_name:
            return []

        cache_key = (
            "arg_value",
            self.current_agent,
            context.server_name,
            context.template_uri,
            context.argument_name,
            tuple(sorted(context.context_args.items())),
            context.argument_value,
        )
        cached = self._completion_cache_get(cache_key)
        if cached is not None:
            return list(cached)

        server_name = context.server_name
        template_uri = context.template_uri
        argument_name = context.argument_name
        values = (
            self._run_async_completion(
                lambda: self._complete_server_template_argument(
                    server_name=server_name,
                    template_uri=template_uri,
                    argument_name=argument_name,
                    value=context.argument_value,
                    context_args=context.context_args or None,
                )
            )
            or []
        )

        completions = [
            Completion(
                value,
                start_position=-len(context.argument_value),
                display=value,
                display_meta=f"{context.server_name} completion",
            )
            for value in values
        ]
        self._completion_cache_put(cache_key, completions)
        return completions

    def _server_scoped_mention_completions(self, context: _MentionContext) -> list[Completion]:
        if context.server_name is None:
            return []

        handlers: dict[
            str,
            Callable[[CompletionEngine._MentionContext], list[Completion]],
        ] = {
            "resource": self._mention_resource_completions,
            "argument_name": self._mention_argument_name_completions,
            "argument_value": self._mention_argument_value_completions,
        }
        handler = handlers.get(context.kind)
        if handler is None:
            return []
        return handler(context)

    def _mention_completions(self, text_before_cursor: str) -> list[Completion] | None:
        context = self._mention_context_for_text(text_before_cursor)
        if context is None:
            return None

        if context.kind == "server":
            return self._mention_server_completions(context)
        return self._server_scoped_mention_completions(context)

    def _shell_token_completions(
        self,
        shell_text: str,
        *,
        completion_requested: bool,
    ) -> list[Completion]:
        if not shell_text:
            if completion_requested:
                return list(self._complete_executables("", max_results=100))
            return []

        path_part = self._shell_current_token(shell_text)
        if path_part == shell_text:
            if self._is_shell_path_token(path_part):
                return self._quoted_shell_path_completions(path_part, len(path_part))
            return list(self._complete_executables(shell_text))

        return self._quoted_shell_path_completions(path_part, len(path_part))

    def _shell_command_completions(
        self,
        text: str,
        *,
        text_inserted: bool,
        completion_requested: bool,
    ) -> list[Completion] | None:
        if text.lstrip().startswith("!"):
            if text_inserted:
                return []
            # Text after "!" with leading/trailing whitespace stripped
            shell_text = text.lstrip()[1:].lstrip()
            return self._shell_token_completions(
                shell_text,
                completion_requested=completion_requested,
            )

        return None

    def _current_events_aggregator(self) -> _EventsCompleterAggregator | None:
        if self.agent_provider is None or not self.current_agent:
            return None
        agent = lookup_agent(self.agent_provider, self.current_agent)
        aggregator = getattr(agent, "aggregator", None)
        if not isinstance(aggregator, _EventsCompleterAggregator):
            return None
        return aggregator

    def _events_capable_servers(self, aggregator: _EventsCompleterAggregator) -> list[str]:
        return sorted(dict.fromkeys(aggregator.events_capable_servers()))

    def _schedule_event_descriptor_fetch(
        self,
        manager: _EventsCompleterManager,
        server_name: str,
    ) -> None:
        fetch_key = (self.current_agent, server_name)
        if fetch_key in self._event_descriptor_fetches:
            return
        loop = self._owner_loop
        if loop is None or not loop.is_running():
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
        self._event_descriptor_fetches.add(fetch_key)

        async def _fetch() -> None:
            try:
                await manager.list_descriptors(server_name)
            except Exception:
                return
            finally:
                self._event_descriptor_fetches.discard(fetch_key)

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            loop.create_task(_fetch())
        else:
            asyncio.run_coroutine_threadsafe(_fetch(), loop)

    @staticmethod
    def _split_completion_commandline(remainder: str) -> tuple[list[str], str, str, bool]:
        """Quote-aware completion tokenizer that tolerates unclosed quotes."""
        completed: list[str] = []
        token_chars: list[str] = []
        token_start: int | None = None
        quote: str | None = None
        escaped = False

        for index, ch in enumerate(remainder):
            if escaped:
                if token_start is None:
                    token_start = index
                token_chars.append(ch)
                escaped = False
                continue
            if ch == "\\" and quote != "'":
                if token_start is None:
                    token_start = index
                escaped = True
                continue
            if quote is not None:
                if ch == quote:
                    quote = None
                else:
                    token_chars.append(ch)
                continue
            if ch in ("'", '"'):
                if token_start is None:
                    token_start = index
                quote = ch
                continue
            if ch.isspace():
                if token_start is not None:
                    completed.append("".join(token_chars))
                    token_chars = []
                    token_start = None
                continue
            if token_start is None:
                token_start = index
            token_chars.append(ch)

        if token_start is None:
            trailing_space = bool(remainder) and remainder[-1].isspace()
            return completed, "", "", trailing_space
        return completed, "".join(token_chars), remainder[token_start:], False

    def _complete_event_servers(
        self,
        aggregator: _EventsCompleterAggregator,
        partial: str,
        raw_partial: str | None = None,
    ) -> list[Completion]:
        replace_len = len(partial) if raw_partial is None else len(raw_partial)
        return [
            Completion(
                shlex.quote(server_name),
                start_position=-replace_len,
                display=server_name,
                display_meta="events server",
            )
            for server_name in self._events_capable_servers(aggregator)
            if not partial or starts_with_casefold(server_name, partial)
        ]

    def _complete_event_subscribe_args(
        self,
        aggregator: _EventsCompleterAggregator,
        server_name: str,
        event_name: str,
        preceding: Sequence[str],
        partial: str,
    ) -> list[Completion]:
        if preceding and preceding[-1] == "--every":
            return []

        present_keys: set[str] = set()
        present_flags: set[str] = set()
        for token in preceding:
            if token in ("--wake", "--no-wake"):
                present_flags.add("--no-wake")
            elif token == "--once":
                present_flags.add("--once")
            elif token == "--every" or token.startswith("--every="):
                present_flags.add("--every")
            elif token in ("--poll", "--push"):
                present_flags.add("--poll")
                present_flags.add("--push")
            elif "=" in token:
                key, _, _ = token.partition("=")
                if key:
                    present_keys.add(key)

        if "=" in partial:
            return []

        completions: list[Completion] = []
        if not partial.startswith("-"):
            descriptors = aggregator.events.cached_descriptors(server_name)
            can_push = aggregator.events.can_push(server_name)
            descriptor = (
                next(
                    (
                        item
                        for item in descriptors
                        if item.name == event_name
                        and (item.supports("poll") or (can_push and item.supports("push")))
                    ),
                    None,
                )
                if descriptors is not None
                else None
            )
            schema = descriptor.input_schema if descriptor is not None else None
            properties = schema.get("properties") if isinstance(schema, Mapping) else None
            if isinstance(properties, Mapping):
                raw_required = schema.get("required") if isinstance(schema, Mapping) else None
                required_order = (
                    [name for name in raw_required if isinstance(name, str) and name in properties]
                    if isinstance(raw_required, list)
                    else []
                )
                required_set = set(required_order)
                ordered_keys = [
                    *required_order,
                    *(
                        key
                        for key in properties
                        if isinstance(key, str) and key not in required_set
                    ),
                ]
                for key in ordered_keys:
                    if key in present_keys:
                        continue
                    if partial and not starts_with_casefold(key, partial):
                        continue
                    prop = properties.get(key)
                    desc = prop.get("description") if isinstance(prop, Mapping) else None
                    tag = "required" if key in required_set else "optional"
                    meta = f"{tag}: {desc}" if isinstance(desc, str) and desc.strip() else tag
                    completions.append(
                        Completion(
                            f"{key}=",
                            start_position=-len(partial),
                            display=f"{key}=",
                            display_meta=meta,
                        )
                    )

        for flag, description in _EVENTS_SUBSCRIBE_FLAGS:
            if flag in present_flags:
                continue
            if partial and not starts_with_casefold(flag, partial):
                continue
            completions.append(
                Completion(
                    flag,
                    start_position=-len(partial),
                    display=flag,
                    display_meta=description,
                )
            )
        return completions

    def _discover_command_completions(self, text: str, text_lower: str) -> list[Completion] | None:
        if text_lower.startswith("/discover "):
            remainder = text[len("/discover ") :]
            allow_subcommands = True
        elif text_lower.startswith("/mcp discover "):
            remainder = text[len("/mcp discover ") :]
            allow_subcommands = False
        elif text_lower.startswith("/skills discover "):
            remainder = text[len("/skills discover ") :]
            allow_subcommands = False
        else:
            return None

        from fast_agent.config.discovery import (
            default_discovery_sites,
            resolve_effective_discovery_settings,
        )

        completed, partial, raw_partial, _ = self._split_completion_commandline(remainder)
        sites: dict[str, Any]
        allow_private_origins: tuple[str, ...]
        registry_urls: tuple[str, ...]
        try:
            eff = resolve_effective_discovery_settings(get_settings())
            sites = eff.sites
            allow_private_origins = tuple(sorted(eff.allow_private_origins))
            registry_urls = eff.registry_urls
        except Exception:
            sites = default_discovery_sites()
            allow_private_origins = ()
            registry_urls = ()

        kind_choices: dict[str, str] = {
            "mcp": "MCP server cards",
            "skill": "Agent Skills",
            "doc": "llms.txt and documentation",
            "a2a": "A2A agent cards",
            "plugin": "Agent plugins",
            "catalog": "AI catalogs and ARD manifests",
            "registry": "ARD registries",
        }
        federation_choices: dict[str, str] = {
            "auto": "Automatic federation (default)",
            "referrals": "Return referrals without auto-federating",
            "none": "Disable federation",
        }
        discover_flags: dict[str, str] = {
            "--kind": "Filter by resource kind",
            "--registry": "Query a specific ARD registry URL",
            "--federation": "Control ARD federation (auto|referrals|none)",
            "--follow-referrals": "Follow one level of ARD referrals",
            "--url": "Inspect an explicit URL or domain",
            "--query": "Explicit ARD search query",
            "--publisher": "Filter by publisher domain",
            "--tag": "Filter by resource tag",
            "--capability": "Filter by capability",
            "--json": "Output structured JSON",
        }

        if allow_subcommands and completed:
            head = casefold_text(completed[0])
            if head == "tools":
                if len(completed) == 1:
                    tools_subcommands = {
                        "status": "Show discover_* model tools status",
                        "on": "Enable native discover_* model tools",
                        "off": "Disable native discover_* model tools",
                    }
                    return [
                        Completion(
                            name,
                            start_position=-len(raw_partial),
                            display=name,
                            display_meta=meta,
                        )
                        for name, meta in tools_subcommands.items()
                        if starts_with_casefold(name, partial)
                    ]
                return []
            if head == "allow":
                if len(completed) == 1:
                    allow_subcommands_map = {
                        "list": "List allowlisted private HTTPS origins",
                        "add": "Allowlist an exact private HTTPS origin",
                        "remove": "Remove an allowlisted private HTTPS origin",
                    }
                    return [
                        Completion(
                            name,
                            start_position=-len(raw_partial),
                            display=name,
                            display_meta=meta,
                        )
                        for name, meta in allow_subcommands_map.items()
                        if starts_with_casefold(name, partial)
                    ]
                if len(completed) == 2 and casefold_text(completed[1]) in {
                    "remove",
                    "rm",
                    "del",
                    "delete",
                }:
                    return [
                        Completion(
                            origin,
                            start_position=-len(raw_partial),
                            display=origin,
                            display_meta="allowlisted private origin",
                        )
                        for origin in allow_private_origins
                        if starts_with_casefold(origin, partial)
                    ]
                return []

        partial_lower = casefold_text(partial)
        if partial_lower.startswith("--kind="):
            value_partial = partial[len("--kind=") :]
            return [
                Completion(
                    f"--kind={choice}",
                    start_position=-len(raw_partial),
                    display=choice,
                    display_meta=meta,
                )
                for choice, meta in kind_choices.items()
                if starts_with_casefold(choice, value_partial)
            ]
        if partial_lower.startswith("--federation="):
            value_partial = partial[len("--federation=") :]
            return [
                Completion(
                    f"--federation={choice}",
                    start_position=-len(raw_partial),
                    display=choice,
                    display_meta=meta,
                )
                for choice, meta in federation_choices.items()
                if starts_with_casefold(choice, value_partial)
            ]

        prev = casefold_text(completed[-1]) if completed else ""
        if prev == "--kind":
            return [
                Completion(
                    choice,
                    start_position=-len(raw_partial),
                    display=choice,
                    display_meta=meta,
                )
                for choice, meta in kind_choices.items()
                if starts_with_casefold(choice, partial)
            ]
        if prev == "--federation":
            return [
                Completion(
                    choice,
                    start_position=-len(raw_partial),
                    display=choice,
                    display_meta=meta,
                )
                for choice, meta in federation_choices.items()
                if starts_with_casefold(choice, partial)
            ]
        if prev in {"--registry", "-r"}:
            return [
                Completion(
                    url,
                    start_position=-len(raw_partial),
                    display=url,
                    display_meta="configured ARD registry",
                )
                for url in registry_urls
                if starts_with_casefold(url, partial)
            ]

        completions: list[Completion] = []
        if not completed:
            for host in sorted(sites):
                if starts_with_casefold(host, partial):
                    completions.append(
                        Completion(
                            host,
                            start_position=-len(raw_partial),
                            display=host,
                            display_meta="inspect site storefront",
                        )
                    )
            if allow_subcommands:
                for subcmd, meta in (
                    ("tools", "manage discover model tools"),
                    ("allow", "manage private-origin allowlist"),
                ):
                    if starts_with_casefold(subcmd, partial):
                        completions.append(
                            Completion(
                                subcmd,
                                start_position=-len(raw_partial),
                                display=subcmd,
                                display_meta=meta,
                            )
                        )

        if not completed or not partial or partial.startswith("-"):
            for flag, meta in discover_flags.items():
                if starts_with_casefold(flag, partial):
                    completions.append(
                        Completion(
                            flag,
                            start_position=-len(raw_partial),
                            display=flag,
                            display_meta=meta,
                        )
                    )

        return completions

    def _tasks_command_completions(self, text: str, text_lower: str) -> list[Completion] | None:
        if not text_lower.startswith("/tasks "):
            return None

        remainder = text[len("/tasks ") :]
        completed, partial, raw_partial, _ = self._split_completion_commandline(remainder)

        tasks_subcommands: dict[str, str] = {
            "list": "list active and recent MCP tasks",
            "status": "refresh and show detailed status/result",
            "wait": "wait in the foreground (fulfills input_required)",
            "input": "fulfill outstanding input_required prompts",
            "cancel": "cooperatively cancel an active task",
            "wake": "toggle idle-prompt wakeups (on|off)",
            "clear": "clear finished tasks from history",
        }
        if not completed:
            parts = [partial] if partial else []
            return list(self._complete_subcommands(parts, remainder, tasks_subcommands))

        subcmd = casefold_text(completed[0])
        if subcmd in {"status", "wait", "input", "cancel", "wake"} and len(completed) == 1:
            from fast_agent.mcp.types import McpAgentProtocol

            if self.agent_provider is None or not self.current_agent:
                return []
            agent = lookup_agent(self.agent_provider, self.current_agent)
            if not isinstance(agent, McpAgentProtocol):
                return []
            completions: list[Completion] = []
            for entry in agent.aggregator.tasks.entries():
                if subcmd in {"input", "cancel"} and entry.is_terminal:
                    continue
                if partial and not starts_with_casefold(entry.handle, partial):
                    continue
                server = agent.aggregator.server_display_name(entry.server_name)
                status = "expired" if entry.expired else entry.status
                completions.append(
                    Completion(
                        entry.handle,
                        start_position=-len(raw_partial),
                        display=entry.handle,
                        display_meta=f"{server}/{entry.tool_name} ({status})",
                    )
                )
            return completions

        if subcmd == "wake" and len(completed) == 2:
            parts = [partial] if partial else []
            return list(
                self._complete_subcommands(
                    parts, partial, {"on": "enable wake", "off": "disable wake"}
                )
            )

        return []

    def _events_command_completions(self, text: str, text_lower: str) -> list[Completion] | None:
        if not text_lower.startswith("/events "):
            return None

        remainder = text[len("/events ") :]
        completed, partial, raw_partial, _ = self._split_completion_commandline(remainder)

        if not completed:
            parts = [partial] if partial else []
            subcommands = {k: v for k, v in _EVENTS_SUBCOMMANDS.items() if k != "select"}
            return list(self._complete_subcommands(parts, remainder, subcommands))

        aggregator = self._current_events_aggregator()
        if aggregator is None:
            return []

        subcmd = casefold_text(completed[0])
        if subcmd == "list":
            if len(completed) == 1:
                return self._complete_event_servers(aggregator, partial, raw_partial)
            return []

        if subcmd == "poll":
            if len(completed) == 1:
                return [
                    Completion(
                        sub.key,
                        start_position=-len(raw_partial),
                        display=sub.key,
                        display_meta=f"{sub.server_name}/{sub.name}",
                    )
                    for sub in aggregator.events.subscriptions()
                    if sub.status == "active"
                    and (not partial or starts_with_casefold(sub.key, partial))
                ]
            return []

        if subcmd == "unsubscribe":
            if len(completed) == 1:
                completions = [
                    Completion(
                        sub.key,
                        start_position=-len(raw_partial),
                        display=sub.key,
                        display_meta=f"{sub.server_name}/{sub.name}",
                    )
                    for sub in aggregator.events.subscriptions()
                    if not partial or starts_with_casefold(sub.key, partial)
                ]
                if not partial or starts_with_casefold("all", partial):
                    completions.append(
                        Completion(
                            "all",
                            start_position=-len(raw_partial),
                            display="all",
                            display_meta="Remove all event subscriptions",
                        )
                    )
                return completions
            return []

        if subcmd == "subscribe":
            if len(completed) == 1:
                servers = self._complete_event_servers(aggregator, partial, raw_partial)
                if len(servers) == 1 and servers[0].text == raw_partial:
                    servers.append(Completion("", display="space for events"))
                return servers

            server_name = completed[1]
            if len(completed) == 2:
                descriptors = aggregator.events.cached_descriptors(server_name)
                if descriptors is None:
                    self._schedule_event_descriptor_fetch(aggregator.events, server_name)
                    return []
                can_push = aggregator.events.can_push(server_name)
                events = [
                    Completion(
                        descriptor.name,
                        start_position=-len(raw_partial),
                        display=descriptor.name,
                        display_meta=descriptor.description or "event",
                    )
                    for descriptor in descriptors
                    if (descriptor.supports("poll") or (can_push and descriptor.supports("push")))
                    and (not partial or starts_with_casefold(descriptor.name, partial))
                ]
                # Live hides a single exact match. Keep the Tab edit and supply a
                # non-inserting hint for the next step instead of an empty menu.
                if len(events) == 1 and events[0].text == raw_partial:
                    events.append(Completion("", display="space for arguments"))
                return events

            event_name = completed[2]
            preceding = completed[3:]
            return self._complete_event_subscribe_args(
                aggregator,
                server_name,
                event_name,
                preceding,
                partial,
            )

        return []

    def _slash_command_completions(self, text_lower: str) -> list[Completion] | None:
        if not text_lower.startswith("/"):
            return None

        cmd = text_lower[1:]
        return [
            Completion(
                command,
                start_position=-len(cmd),
                display=command,
                display_meta=description,
            )
            for command, description in self.commands.items()
            if starts_with_casefold(command, cmd)
        ]

    def _agent_name_completions(self, text: str) -> list[Completion] | None:
        if not text.startswith("@"):
            return None

        agent_name = text[1:]
        return [
            Completion(
                agent,
                start_position=-len(agent_name),
                display=agent,
                display_meta=self.agent_types.get(agent, AgentType.BASIC).value,
            )
            for agent in self.agents
            if starts_with_casefold(agent, agent_name)
        ]

    def _requested_path_completions(self, text: str) -> list[Completion]:
        partial = text.split()[-1] if text and not text[-1].isspace() else ""
        return list(self._complete_shell_paths(partial, len(partial)))

    def _hash_agent_completions(self, text: str) -> list[Completion] | None:
        if not text.startswith(("##", "#")):
            return None

        prefix = "##" if text.startswith("##") else "#"
        rest = text[len(prefix) :]
        if rest and rest[0].isspace():
            return []
        if " " in rest or "\t" in rest:
            return []

        agent_name = rest
        return [
            Completion(
                agent + " ",
                start_position=-len(agent_name),
                display=agent,
                display_meta=f"{prefix} {self.agent_types.get(agent, AgentType.BASIC).value}",
            )
            for agent in self.agents
            if starts_with_casefold(agent, agent_name)
        ]

    def complete(
        self, text: str, *, completion_requested: bool = False, text_inserted: bool = False
    ) -> Iterator[Completion]:
        """Yield edits for text before the cursor in either prompt host."""
        text_lower = casefold_text(text)
        shell_completions = self._shell_command_completions(
            text,
            text_inserted=text_inserted,
            completion_requested=completion_requested,
        )
        if shell_completions is not None:
            yield from shell_completions
            return

        mention_completions = self._mention_completions(text)
        if mention_completions is not None:
            yield from mention_completions
            return

        if not text_lower.startswith("/session "):
            plugin_completions = self._plugin_command_argument_completions(text)
            if plugin_completions is not None:
                yield from plugin_completions
                return

        events_completions = self._events_command_completions(text, text_lower)
        if events_completions is not None:
            yield from events_completions
            return

        tasks_completions = self._tasks_command_completions(text, text_lower)
        if tasks_completions is not None:
            yield from tasks_completions
            return

        discover_completions = self._discover_command_completions(text, text_lower)
        if discover_completions is not None:
            yield from discover_completions
            return

        from fast_agent.ui.prompt.completion_sources import command_completions

        source_completions = command_completions(self, text, text_lower)
        if source_completions is not None:
            yield from source_completions
            return

        slash_completions = self._slash_command_completions(text_lower)
        if slash_completions is not None:
            yield from slash_completions
        else:
            agent_completions = self._agent_name_completions(text)
            if agent_completions is not None:
                yield from agent_completions

        if completion_requested:
            yield from self._requested_path_completions(text)
            return

        hash_completions = self._hash_agent_completions(text)
        if hash_completions is not None:
            yield from hash_completions
