"""Reusable completion providers for prompt commands."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal

from fast_agent.agents.agent_types import AgentType
from fast_agent.commands.command_catalog import (
    command_action_tokens,
    get_command_action_spec,
    get_command_spec,
)
from fast_agent.commands.mcp_command_intents import (
    MCP_CONFIG_FLAGS,
    MCP_TOP_LEVEL_ACTION_DESCRIPTIONS,
)
from fast_agent.commands.session_export_help import build_session_export_action_detail
from fast_agent.commands.shared_command_intents import (
    HISTORY_COMMAND_COMPLETION_DESCRIPTIONS,
    MODEL_VALUE_COMMAND_ACTIONS,
    SESSION_COMMAND_COMPLETION_DESCRIPTIONS,
)
from fast_agent.llm.model_selection import ModelSelectionCatalog
from fast_agent.mcp.common import SEP as MCP_TOOL_SEP
from fast_agent.mcp.connect_targets import connect_flag_name, mcp_connect_flag_descriptions
from fast_agent.mcp.server_config import McpConfig
from fast_agent.mcp.server_lifecycle import server_inventory_for
from fast_agent.types.view_mode import VIEW_MODES
from fast_agent.utils.commandline import join_commandline, split_commandline
from fast_agent.utils.text import starts_with_casefold, strip_casefold

if TYPE_CHECKING:
    from fast_agent.ui.prompt.completer import CompletionEngine as AgentCompleter


@dataclass(frozen=True, slots=True)
class Completion:
    """A text edit and its label, before host-specific formatting."""

    text: str
    start_position: int = 0
    display: str | None = None
    display_meta: str | None = None
    compact_display: str = ""

    @property
    def display_text(self) -> str:
        return self.text if self.display is None else self.display

    @property
    def display_meta_text(self) -> str:
        return self.display_meta or ""


MODEL_TOOL_STATE_VALUES = ("on", "off", "default")
ModelValueCompletionSpec = tuple["Iterable[str]", str]
_MODEL_VALUE_COMPLETION_SUBCOMMANDS = MODEL_VALUE_COMMAND_ACTIONS - frozenset(("status", "switch"))
ModelManagerCompletionHandler = Callable[
    ["AgentCompleter", str, list[Completion]],
    list[Completion],
]
MarketplaceCompletionHandler = Callable[
    ["AgentCompleter", str, list[Completion]],
    list[Completion],
]
MarketplaceCompletionDispatch = tuple[tuple[frozenset[str], MarketplaceCompletionHandler], ...]
SessionPrefixCompletionHandler = Callable[
    ["AgentCompleter", str, str],
    list[Completion] | None,
]
HistoryPrefixCompletionHandler = Callable[
    ["AgentCompleter", str],
    list[Completion],
]


def _catalog_action_tokens(command_name: str, action_name: str) -> frozenset[str]:
    tokens = command_action_tokens(command_name, action_name)
    if not tokens:
        raise ValueError(f"unknown /{command_name} action: {action_name}")
    return frozenset(tokens)


_SKILLS_ADD_ACTIONS = _catalog_action_tokens("skills", "add")
_SKILLS_AVAILABLE_ACTIONS = _catalog_action_tokens("skills", "available")
_SKILLS_REMOVE_ACTIONS = _catalog_action_tokens("skills", "remove")
_SKILLS_UPDATE_ACTIONS = _catalog_action_tokens("skills", "update")
_SKILLS_REGISTRY_ACTIONS = _catalog_action_tokens("skills", "registry")
_SKILLS_SEARCH_ACTIONS = _catalog_action_tokens("skills", "search")

_CARDS_ADD_ACTIONS = _catalog_action_tokens("packs", "add")
_CARDS_REMOVE_ACTIONS = _catalog_action_tokens("packs", "remove")
_CARDS_UPDATE_ACTIONS = _catalog_action_tokens("packs", "update")
_CARDS_REGISTRY_ACTIONS = _catalog_action_tokens("packs", "registry")
_CARDS_README_ACTIONS = _catalog_action_tokens("packs", "readme")
_CARDS_PUBLISH_ACTIONS = _catalog_action_tokens("packs", "publish")

_PLUGINS_ADD_ACTIONS = _catalog_action_tokens("plugins", "add")
_PLUGINS_REMOVE_ACTIONS = _catalog_action_tokens("plugins", "remove")
_PLUGINS_UPDATE_ACTIONS = _catalog_action_tokens("plugins", "update")
_PLUGINS_REGISTRY_ACTIONS = _catalog_action_tokens("plugins", "registry")


def _completion_parts(text: str) -> list[str]:
    return text.split(maxsplit=1) if text else []


def _command_completion_context(
    completer: "AgentCompleter",
    *,
    command_name: str,
    text: str,
    subcommands: Mapping[str, str] | None = None,
) -> tuple[list[str], str, list[Completion], bool]:
    prefix = f"/{command_name} "
    remainder = text[len(prefix) :] or ""
    parts = _completion_parts(remainder)
    command_subcommands = subcommands or _catalog_subcommands(
        command_name,
        include_aliases=_include_subcommand_aliases(command_name, text),
    )
    results = list(completer._complete_subcommands(parts, remainder, command_subcommands))
    needs_subcommand_only = not parts or (len(parts) == 1 and not remainder.endswith(" "))
    return parts, remainder, results, needs_subcommand_only


def _include_subcommand_aliases(command_name: str, text: str) -> bool:
    prefix = f"/{command_name} "
    remainder = text[len(prefix) :] or ""
    parts = _completion_parts(remainder)
    return bool(parts and parts[0] and not remainder.endswith(" "))


def _hint_completion(display: str, display_meta: str) -> Completion:
    """Build an informational completion that inserts nothing.

    Used as a discoverability hint when a subcommand accepts an argument
    we can't complete synchronously (e.g. marketplace entries behind
    network fetches). Selecting the hint is a no-op; its only purpose is
    to surface the signature and guidance in the completion menu.

    """
    return Completion(
        "",
        start_position=0,
        display=display,
        display_meta=display_meta,
    )


def _signature_hints(kind: str, *, empty_arg_list: bool = True) -> list[Completion]:
    """Describe the choices for an argument slot, including an optional empty value."""
    hints = []
    if empty_arg_list:
        hints.append(
            _hint_completion(
                "(empty)",
                "press Enter with no argument to pick from a list",
            )
        )
    hints.extend(
        [
            _hint_completion("<number>", f"by index — {kind}"),
            _hint_completion("<name>", f"by name — {kind}"),
        ]
    )
    return hints


def _extend_managed_update_completions(
    results: list[Completion],
    argument: str,
    *,
    command_name: str,
    all_meta: str,
    name_completions: "Iterable[Completion]",
) -> list[Completion]:
    argument_lower = strip_casefold(argument)
    if "all".startswith(argument_lower):
        results.append(
            Completion(
                "all",
                start_position=-len(argument),
                display="all",
                display_meta=all_meta,
            )
        )
    results.extend(_catalog_option_completions(command_name, "update", argument))
    results.extend(name_completions)
    return results


def _extend_name_or_signature_completions(
    results: list[Completion],
    argument: str,
    *,
    name_completions: "Iterable[Completion]",
    signature_kind: str,
    empty_arg_list: bool = True,
) -> list[Completion]:
    completions = list(name_completions)
    if completions:
        results.extend(completions)
    elif not argument:
        results.extend(_signature_hints(signature_kind, empty_arg_list=empty_arg_list))
    return results


def _extend_registry_completions(
    completer: "AgentCompleter",
    argument: str,
    results: list[Completion],
    *,
    registry_completions: "Iterable[Completion]",
    include_paths: bool = False,
) -> list[Completion]:
    results.extend(registry_completions)
    if include_paths:
        results.extend(completer._complete_registry_paths(argument))
    return results


def _dispatch_marketplace_action_completions(
    dispatch: MarketplaceCompletionDispatch,
    *,
    completer: "AgentCompleter",
    subcmd: str,
    argument: str,
    results: list[Completion],
) -> list[Completion]:
    for action_tokens, handler in dispatch:
        if subcmd in action_tokens:
            return handler(completer, argument, results)
    return results


def _marketplace_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
    *,
    command_name: str,
    dispatch: MarketplaceCompletionDispatch,
) -> list[Completion] | None:
    if not text_lower.startswith(f"/{command_name} "):
        return None

    parts, _remainder, results, needs_subcommand_only = _command_completion_context(
        completer,
        command_name=command_name,
        text=text,
    )
    if needs_subcommand_only:
        return results

    subcmd = strip_casefold(parts[0])
    argument = parts[1] if len(parts) > 1 else ""
    return _dispatch_marketplace_action_completions(
        dispatch,
        completer=completer,
        subcmd=subcmd,
        argument=argument,
        results=results,
    )


def _attached_mcp_servers_for_completion(completer: "AgentCompleter") -> list[str]:
    if completer.agent_provider is not None and completer.current_agent:
        try:
            agent = completer.agent_provider._agent(completer.current_agent)
            aggregator = getattr(agent, "aggregator", None)
            list_servers = getattr(aggregator, "list_attached_servers", None)
            if callable(list_servers):
                servers = list_servers()
                if isinstance(servers, Iterable) and not isinstance(servers, (str, bytes)):
                    return [server for server in servers if isinstance(server, str)]
        except Exception:
            return []
    return []


def _complete_mcp_connections(
    completer: "AgentCompleter", partial: str, *, include_failed: bool = True
) -> list[Completion]:
    inventory = server_inventory_for(completer._current_agent_object())
    if inventory is not None:
        targets = [
            (server.label, server.key, server.failure is not None)
            for server in inventory.reconnectable
            if include_failed or not server.failure
        ]
    else:
        targets = [(name, name, False) for name in _attached_mcp_servers_for_completion(completer)]
    return [
        Completion(
            join_commandline([label], syntax="posix"),
            start_position=-len(partial),
            display=label,
            display_meta="connection failed" if failed else "attached mcp server",
        )
        for label, key, failed in targets
        if starts_with_casefold(label, partial) or starts_with_casefold(key, partial)
    ]


def _mcp_connect_completions(
    completer: "AgentCompleter",
    remainder: str,
    *,
    include_configured: bool = False,
) -> list[Completion]:
    state = completer._mcp_connect_context(remainder)
    partial = state.partial
    # These options define a new target instead of attaching a saved one.
    ad_hoc = {"--name", "--auth", "--protocol"}
    allow_saved = include_configured and not state.flags.intersection(ad_hoc)
    if state.context in {"target", "new_token"} and not state.target_count:
        configured = (
            list(completer._complete_configured_mcp_servers(partial)) if allow_saved else []
        )
        # Live hides a single exact match, but keeps a non-inserting next-step hint.
        if len(configured) == 1 and configured[0].text == partial:
            return [*configured, Completion("", display="Space for flags · Enter to connect")]
        hint = completer._mcp_connect_target_hint("" if configured else partial)
        return [hint, *configured]

    if state.context == "flag_value" and not partial:
        hint = {
            "--timeout": "Startup timeout in seconds, e.g. 30",
            "--name": "Name for this connection",
            "--auth": "Bearer token from an environment variable, e.g. ${TOKEN}",
            "--protocol": "auto, modern or legacy",
        }.get(state.value_flag or "")
        return [Completion("", display=hint)] if hint else []
    if not state.target_count or state.context not in {"new_token", "flag"}:
        return []

    mode = (
        completer._configured_mcp_auth_mode(state.first_target)
        if allow_saved and state.target_count == 1
        else None
    )
    exclude = set(state.flags)
    if mode is not None:
        exclude.update(ad_hoc)
        oauth = mode in {"auto", "headers_auto", "oauth"}
    else:
        oauth = state.first_target.lower().startswith(("http://", "https://"))
        if not oauth:
            exclude.add("--auth")
    if not oauth or state.flags.intersection({"--oauth", "--no-oauth", "--auth"}):
        exclude.update(("--oauth", "--no-oauth"))
    if "--oauth" in state.flags:
        exclude.add("--auth")
    flags = {
        flag: description
        for flag, description in mcp_connect_flag_descriptions().items()
        if connect_flag_name(flag) not in exclude
    }
    return _flag_completions(partial, flags)


def _subcommand_completions(
    partial: str,
    subcommands: dict[str, str],
) -> list[Completion]:
    return [
        Completion(
            subcmd,
            start_position=-len(partial),
            display=subcmd,
            display_meta=description,
        )
        for subcmd, description in subcommands.items()
        if starts_with_casefold(subcmd, partial)
    ]


def _value_completions(
    argument: str,
    values: "Iterable[str]",
    *,
    display_meta: str,
) -> list[Completion]:
    return [
        Completion(
            value,
            start_position=-len(argument),
            display=value,
            display_meta=display_meta,
        )
        for value in values
        if starts_with_casefold(value, argument)
    ]


def _flag_completions(
    partial: str,
    flags: "Mapping[str, str]",
    *,
    start_position: int | None = None,
) -> list[Completion]:
    return [
        Completion(
            flag,
            start_position=-len(partial) if start_position is None else start_position,
            display=flag,
            display_meta=description,
        )
        for flag, description in flags.items()
        if starts_with_casefold(flag, partial)
    ]


def _catalog_subcommands(
    command_name: str,
    *,
    include_aliases: bool = False,
) -> dict[str, str]:
    spec = get_command_spec(command_name)
    if spec is None:
        raise ValueError(f"unknown command catalog entry: {command_name}")

    subcommands: dict[str, str] = {action.action: action.help for action in spec.actions}
    if include_aliases:
        for action in spec.actions:
            subcommands.update({alias: f"alias for {action.action}" for alias in action.aliases})
    return subcommands


def _current_argument_token(argument: str) -> str:
    if argument and not argument.endswith(" "):
        return argument.split()[-1]
    return ""


def _completion_subject_is_finished(argument: str) -> bool:
    return argument.endswith(" ") or len(_completion_parts(argument)) > 1


def _catalog_option_completions(
    command_name: str,
    action_name: str,
    argument: str,
) -> list[Completion]:
    current_token = _current_argument_token(argument)
    if current_token and not current_token.startswith("-"):
        return []

    action_spec = get_command_action_spec(command_name, action_name)
    if action_spec is None:
        return []

    option_descriptions = {
        option_name: option.summary
        for option in action_spec.options
        for option_name in (option.name, *option.aliases)
    }
    return _flag_completions(current_token, option_descriptions)


def _model_subcommands_for_completion(
    completer: "AgentCompleter",
    *,
    include_aliases: bool = False,
) -> dict[str, str]:
    subcommands = _catalog_subcommands("model", include_aliases=include_aliases)
    supported_features = _model_value_completion_specs(completer)
    for subcommand in _MODEL_VALUE_COMPLETION_SUBCOMMANDS:
        if subcommand not in supported_features:
            subcommands.pop(subcommand, None)
    return subcommands


def _history_webclear_completions(
    completer: "AgentCompleter",
    partial: str,
) -> list[Completion]:
    if not completer._current_agent_has_web_tools_enabled():
        return []

    stripped = partial.strip()
    return [
        Completion(
            name,
            start_position=-len(stripped),
            display=name,
            display_meta="Strip web metadata channels for this agent",
        )
        for name in sorted(completer.agents)
        if not stripped or starts_with_casefold(name, stripped)
    ]


_HISTORY_CLEAR_SUBCOMMANDS: dict[str, str] = {
    "all": "Clear the full history",
    "last": "Remove the most recent message",
}


def _history_turn_completions(completer: "AgentCompleter", partial: str) -> list[Completion]:
    return list(completer._complete_history_rewind(partial))


_HISTORY_PREFIX_COMPLETION_HANDLERS: tuple[
    tuple[str, HistoryPrefixCompletionHandler],
    ...,
] = (
    ("/history load ", lambda c, p: list(c._complete_history_files(p))),
    ("/history rewind ", _history_turn_completions),
    ("/history detail ", _history_turn_completions),
    ("/history review ", _history_turn_completions),
    ("/history clear ", lambda _c, p: _subcommand_completions(p, _HISTORY_CLEAR_SUBCOMMANDS)),
    ("/history webclear ", _history_webclear_completions),
)


def _history_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith("/history "):
        return None

    subcommands = dict(HISTORY_COMMAND_COMPLETION_DESCRIPTIONS)
    manager = completer.session_manager
    if manager is not None and manager.format_version == 9:
        # The visible rows can include wakes or omit compacted turns. Only the
        # pinned in-memory projection supplies rewind indices; never read disk on Tab.
        session = manager.current_session
        journal = session.journal if session is not None else None
        agent = journal.view.agents.get(completer.current_agent or "") if journal else None
        if text_lower.startswith("/history rewind "):
            count = len(agent.turns()) if agent else 0
            return _value_completions(
                text[len("/history rewind ") :],
                (str(n) for n in range(count, 0, -1)),
                display_meta="Typed turn · /history to preview",
            )
        for prefix in ("/history branch show ", "/history branch switch "):
            if text_lower.startswith(prefix):
                return _value_completions(
                    text[len(prefix) :], agent.tips if agent else (), display_meta="Saved branch"
                )
        if text_lower.startswith("/history branch "):
            return _subcommand_completions(
                text[len("/history branch ") :],
                {"show": "Preview a branch", "switch": "Select a branch"},
            )
    else:
        subcommands.pop("branch")
        subcommands.pop("branches")

    for prefix, handler in _HISTORY_PREFIX_COMPLETION_HANDLERS:
        if text_lower.startswith(prefix):
            partial = text[len(prefix) :]
            return handler(completer, partial)

    partial = text[len("/history ") :]
    if not completer._current_agent_has_web_tools_enabled():
        subcommands.pop("webclear", None)
    return _subcommand_completions(partial, subcommands)


def _static_subcommand_completions(
    prefix: str,
    subcommands: dict[str, str],
    _completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith(prefix):
        return None
    return _subcommand_completions(text[len(prefix) :], subcommands)


_warm_command_completions = partial(
    _static_subcommand_completions,
    "/warm ",
    {
        "off": "Stop warming at the idle prompt",
        "status": "Show settings and recent keep-warm requests",
        "ping": "Send one keep-warm request now and refresh the cache window",
    },
)
_compact_command_completions = partial(
    _static_subcommand_completions,
    "/compact ",
    {
        "preview": "Show what compaction would keep (no model call)",
        "prompt": "Show the active compaction prompt",
    },
)


def _prompt_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith("/prompt "):
        return None

    partial = text[len("/prompt ") :]
    if text_lower.startswith("/prompt load "):
        return list(completer._complete_prompt_files(text[len("/prompt load ") :]))

    completions = completer._complete_mcp_prompts(partial)
    completions.extend(
        _subcommand_completions(
            partial,
            {
                "list": "List or select MCP prompts (default: bare /prompt)",
                "load": "Load prompt template by file",
            },
        )
    )
    return completions


def _attach_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith("/attach "):
        return None

    remainder = text[len("/attach ") :]
    if not remainder:
        results = _attach_static_completions("", start_position=0)
        results.extend(list(completer._complete_shell_paths("", 0)))
        return results

    try:
        parts = split_commandline(remainder)
    except ValueError:
        return []

    if remainder.endswith((" ", "\t")):
        partial = ""
        token_count = len(parts)
    else:
        partial = parts[-1] if parts else remainder
        token_count = len(parts) if parts else 1

    results: list[Completion] = []
    if token_count <= 1:
        results.extend(_attach_static_completions(partial))
    for completion in completer._complete_shell_paths(partial, len(partial)):
        completion_text = join_commandline([completion.text])
        results.append(
            Completion(
                completion_text,
                start_position=completion.start_position,
                display=completion.display_text,
                display_meta=completion.display_meta,
            )
        )
    return results


def _attach_static_completions(
    partial: str,
    *,
    start_position: int | None = None,
) -> list[Completion]:
    start = -len(partial) if start_position is None else start_position
    return [
        Completion(
            value,
            start_position=start,
            display=value,
            display_meta=description,
        )
        for value, description in _ATTACH_STATIC_COMPLETIONS.items()
        if starts_with_casefold(value, partial)
    ]


_ATTACH_STATIC_COMPLETIONS = {
    "clear": "remove staged file or URL attachments from the next draft buffer",
    "https://": "stage a remote URL attachment for the next prompt",
}


def _session_delete_completions(
    completer: "AgentCompleter",
    partial: str,
) -> list[Completion]:
    results: list[Completion] = []
    if starts_with_casefold("all", partial):
        results.append(
            Completion(
                "all",
                start_position=-len(partial),
                display="all",
                display_meta="Delete all sessions",
            )
        )
    results.extend(list(completer._complete_session_ids(partial)))
    return results


def _session_pin_completions(
    completer: "AgentCompleter",
    text: str,
) -> list[Completion]:
    del completer
    remainder = text[len("/session pin ") :]
    if remainder:
        return []
    return [
        _hint_completion("<title>", "set title and pin current session"),
        _hint_completion('"Important thread"', "example title"),
    ]


def _session_export_completions(
    completer: "AgentCompleter",
    partial: str,
) -> list[Completion] | None:
    export_option_completions = _session_export_option_completions(partial)
    if export_option_completions is not None:
        return export_option_completions

    results: list[Completion] = []
    if starts_with_casefold("latest", partial):
        results.append(
            Completion(
                "latest",
                start_position=-len(partial),
                display="latest",
                display_meta="Most recent session",
            )
        )
    results.extend(list(completer._complete_session_ids(partial)))
    return results


def _session_export_option_completions(partial: str) -> list[Completion] | None:
    tokens = partial.split()
    current_token = tokens[-1] if tokens and not partial.endswith(" ") else ""
    previous_token = (
        tokens[-1] if partial.endswith(" ") and tokens else (tokens[-2] if len(tokens) >= 2 else "")
    )

    option_details = build_session_export_action_detail()["options"]
    value_options = {
        option_name: option
        for option in option_details
        if option["value_name"] is not None
        for option_name in (option["name"], *option["aliases"])
    }
    if previous_token in value_options:
        values = _pipe_delimited_option_values(value_options[previous_token]["value_name"])
        return _value_completions(current_token, values, display_meta=previous_token)

    if not current_token.startswith("-"):
        return None

    option_descriptions = {
        option_name: option["summary"]
        for option in option_details
        for option_name in (option["name"], *option["aliases"])
    }
    return _flag_completions(current_token, option_descriptions)


def _pipe_delimited_option_values(value_name: str | None) -> tuple[str, ...]:
    if value_name is None or "|" not in value_name:
        return ()
    return tuple(part for part in value_name.split("|") if part)


_SESSION_PREFIX_COMPLETION_HANDLERS: tuple[
    tuple[str, SessionPrefixCompletionHandler],
    ...,
] = (
    ("/resume ", lambda c, t, p: list(c._complete_session_ids(t[len(p) :], include_current=False))),
    (
        "/session resume ",
        lambda c, t, p: list(c._complete_session_ids(t[len(p) :], include_current=False)),
    ),
    ("/session delete ", lambda c, t, p: _session_delete_completions(c, t[len(p) :])),
    ("/session clear ", lambda c, t, p: _session_delete_completions(c, t[len(p) :])),
    ("/session pin ", lambda c, t, _p: _session_pin_completions(c, t)),
    ("/session export ", lambda c, t, p: _session_export_completions(c, t[len(p) :])),
)


def _session_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    for prefix, handler in _SESSION_PREFIX_COMPLETION_HANDLERS:
        if text_lower.startswith(prefix):
            completions = handler(completer, text, prefix)
            if completions is not None:
                return completions

    if not text_lower.startswith("/session "):
        return None

    partial = text[len("/session ") :]
    native = _subcommand_completions(partial, SESSION_COMMAND_COMPLETION_DESCRIPTIONS)
    action, separator, _ = partial.lstrip().partition(" ")
    if separator and action.casefold() in SESSION_COMMAND_COMPLETION_DESCRIPTIONS:
        return native

    browser = completer._plugin_command_argument_completions("/session " + partial) or []
    reserved = {item.text for item in native}
    return [item for item in browser if item.text not in reserved] + native


def _previous_argument_token(argument: str) -> str:
    tokens = argument.split()
    if argument.endswith(" ") and tokens:
        return tokens[-1]
    if len(tokens) >= 2:
        return tokens[-2]
    return ""


def _catalog_hint_action(
    command_name: str,
    action_name: str,
    *,
    signature_kind: str | None = None,
    extra_hints: tuple[tuple[str, str], ...] = (),
) -> MarketplaceCompletionHandler:
    def _handler(
        completer: "AgentCompleter",
        argument: str,
        results: list[Completion],
    ) -> list[Completion]:
        prev_tok = _previous_argument_token(argument)
        cur_tok = _current_argument_token(argument)
        if command_name == "skills" and prev_tok in ("--registry", "-r"):
            return _extend_registry_completions(
                completer,
                cur_tok,
                results,
                registry_completions=completer._complete_skill_registries(cur_tok),
                include_paths=True,
            )
        if command_name == "skills" and prev_tok == "--skills-dir":
            results.extend(completer._complete_registry_paths(cur_tok))
            return results
        option_completions = _catalog_option_completions(command_name, action_name, argument)
        if command_name == "skills" and action_name in ("available", "search"):
            hidden_flags = {"--page", "--limit", "--compact", "--full"}
            option_completions = [
                comp for comp in option_completions if comp.text not in hidden_flags
            ]
        results.extend(option_completions)
        if not argument:
            if signature_kind is not None:
                results.extend(_signature_hints(signature_kind))
            results.extend(_hint_completion(display, meta) for display, meta in extra_hints)
        return results

    return _handler


def _managed_name_action(
    fetch: Callable[["AgentCompleter", str], Iterable[Completion]],
    *,
    signature_kind: str,
    empty_arg_list: bool = True,
) -> MarketplaceCompletionHandler:
    return lambda completer, argument, results: _extend_name_or_signature_completions(
        results,
        argument,
        name_completions=fetch(completer, argument),
        signature_kind=signature_kind,
        empty_arg_list=empty_arg_list,
    )


def _managed_update_action(
    command_name: str,
    all_meta: str,
    fetch: Callable[["AgentCompleter", str], Iterable[Completion]],
) -> MarketplaceCompletionHandler:
    return lambda completer, argument, results: _extend_managed_update_completions(
        results,
        argument,
        command_name=command_name,
        all_meta=all_meta,
        name_completions=fetch(completer, argument),
    )


def _registry_action(
    fetch: Callable[["AgentCompleter", str], Iterable[Completion]],
    *,
    include_paths: bool = False,
) -> MarketplaceCompletionHandler:
    return lambda completer, argument, results: _extend_registry_completions(
        completer,
        argument,
        results,
        registry_completions=fetch(completer, argument),
        include_paths=include_paths,
    )


def _plugin_scope_from_argument(argument: str) -> Literal["global", "project"] | None:
    tokens = set(argument.split())
    return "global" if "--global" in tokens else "project" if "--project" in tokens else None


def _cards_publish_completions(
    completer: "AgentCompleter",
    argument: str,
    results: list[Completion],
) -> list[Completion]:
    results.extend(_catalog_option_completions("packs", "publish", argument))
    results.extend(
        completer._complete_local_card_pack_names(
            argument, managed_only=True, include_indices=False
        )
    )
    return results


def _plugins_remove_completions(
    completer: "AgentCompleter",
    argument: str,
    results: list[Completion],
) -> list[Completion]:
    partial_token = _current_argument_token(argument)
    results.extend(_catalog_option_completions("plugins", "remove", argument))
    return _extend_name_or_signature_completions(
        results,
        partial_token,
        name_completions=completer._complete_local_plugin_names(
            partial_token,
            all_scopes=False,
            scope=_plugin_scope_from_argument(argument),
        ),
        signature_kind="installed plugin",
    )


def _plugins_update_completions(
    completer: "AgentCompleter",
    argument: str,
    results: list[Completion],
) -> list[Completion]:
    partial_token = _current_argument_token(argument)
    return _extend_managed_update_completions(
        results,
        partial_token,
        command_name="plugins",
        all_meta="update all managed plugins",
        name_completions=completer._complete_local_plugin_names(
            partial_token,
            managed_only=True,
            include_indices=True,
            all_scopes=True,
            unambiguous_names_only=True,
            scope=_plugin_scope_from_argument(argument),
        ),
    )


_SKILLS_COMPLETION_DISPATCH: MarketplaceCompletionDispatch = (
    (
        _SKILLS_ADD_ACTIONS,
        _catalog_hint_action(
            "skills",
            "add",
            signature_kind="marketplace skill",
            extra_hints=(
                ("<github-url>", "direct GitHub SKILL.md URL"),
                ("<path>", "direct local SKILL.md file or skill directory"),
            ),
        ),
    ),
    (_SKILLS_AVAILABLE_ACTIONS, _catalog_hint_action("skills", "available")),
    (
        _SKILLS_SEARCH_ACTIONS,
        _catalog_hint_action(
            "skills",
            "search",
            extra_hints=(
                ("<query>", "filter available skills by name/description"),
                ("(empty)", "no arg lists all; run /skills available to browse"),
            ),
        ),
    ),
    (
        _SKILLS_REMOVE_ACTIONS,
        _managed_name_action(
            lambda c, a: c._complete_local_skill_names(a),
            signature_kind="managed skill",
        ),
    ),
    (
        _SKILLS_UPDATE_ACTIONS,
        _managed_update_action(
            "skills",
            "update all managed skills",
            lambda c, a: c._complete_local_skill_names(a, managed_only=True, include_indices=False),
        ),
    ),
    (
        _SKILLS_REGISTRY_ACTIONS,
        _registry_action(lambda c, a: c._complete_skill_registries(a), include_paths=True),
    ),
)
_skills_command_completions = partial(
    _marketplace_command_completions,
    command_name="skills",
    dispatch=_SKILLS_COMPLETION_DISPATCH,
)

_CARDS_COMPLETION_DISPATCH: MarketplaceCompletionDispatch = (
    (
        _CARDS_ADD_ACTIONS,
        _catalog_hint_action("packs", "add", signature_kind="marketplace card pack"),
    ),
    (
        _CARDS_REMOVE_ACTIONS,
        _managed_name_action(
            lambda c, a: c._complete_local_card_pack_names(a),
            signature_kind="installed card pack",
        ),
    ),
    (
        _CARDS_README_ACTIONS,
        _managed_name_action(
            lambda c, a: c._complete_local_card_pack_names(a),
            signature_kind="installed card pack",
            empty_arg_list=False,
        ),
    ),
    (
        _CARDS_UPDATE_ACTIONS,
        _managed_update_action(
            "packs",
            "update all managed card packs",
            lambda c, a: c._complete_local_card_pack_names(
                a, managed_only=True, include_indices=False
            ),
        ),
    ),
    (_CARDS_REGISTRY_ACTIONS, _registry_action(lambda c, a: c._complete_card_registries(a))),
    (_CARDS_PUBLISH_ACTIONS, _cards_publish_completions),
)
_cards_command_completions = partial(
    _marketplace_command_completions,
    command_name="packs",
    dispatch=_CARDS_COMPLETION_DISPATCH,
)

_PLUGINS_COMPLETION_DISPATCH: MarketplaceCompletionDispatch = (
    (
        _PLUGINS_ADD_ACTIONS,
        _catalog_hint_action("plugins", "add", signature_kind="marketplace plugin"),
    ),
    (_PLUGINS_REMOVE_ACTIONS, _plugins_remove_completions),
    (_PLUGINS_UPDATE_ACTIONS, _plugins_update_completions),
    (
        _PLUGINS_REGISTRY_ACTIONS,
        _registry_action(lambda c, a: c._complete_plugin_registries(a), include_paths=True),
    ),
)
_plugins_command_completions = partial(
    _marketplace_command_completions,
    command_name="plugins",
    dispatch=_PLUGINS_COMPLETION_DISPATCH,
)


def _model_references_completions(
    completer: "AgentCompleter",
    argument: str,
    results: list[Completion],
) -> list[Completion]:
    alias_parts = _completion_parts(argument)
    alias_subcommands = {
        "list": "List configured reference mappings",
        "set": "Set an alias: set [<token> [<model-spec>]]",
        "unset": "Unset an alias: unset [<token>]",
    }
    results.extend(completer._complete_subcommands(alias_parts, argument, alias_subcommands))

    if not alias_parts or (len(alias_parts) == 1 and not argument.endswith(" ")):
        return results

    alias_action = strip_casefold(alias_parts[0])
    if alias_action not in {"set", "unset"}:
        return results

    alias_argument = alias_parts[1] if len(alias_parts) > 1 else ""
    alias_tokens = alias_argument.split()
    current_token = ""
    if alias_argument and not alias_argument.endswith(" ") and alias_tokens:
        current_token = alias_tokens[-1]

    if alias_tokens and alias_tokens[-1] == "--target" and alias_argument.endswith(" "):
        results.extend(_model_reference_target_completions(""))
        return results

    if len(alias_tokens) >= 2 and alias_tokens[-2] == "--target" and current_token:
        results.extend(_model_reference_target_completions(current_token))
        return results

    if (not current_token and alias_argument.endswith(" ")) or current_token.startswith("--"):
        alias_flags: dict[str, str] = {
            "--target": "choose write target (env|project)",
            "--dry-run": "preview changes without writing",
        }
        if _model_reference_target_seen(alias_tokens):
            alias_flags.pop("--target", None)
        results.extend(_flag_completions(current_token, alias_flags))
    return results


def _model_reference_target_seen(tokens: list[str]) -> bool:
    return any(token == "--target" or token.startswith("--target=") for token in tokens)


def _model_reference_target_completions(partial: str) -> list[Completion]:
    return [
        Completion(
            target,
            start_position=-len(partial) if partial else 0,
            display=target,
            display_meta="alias write target",
        )
        for target in ("env", "project")
        if starts_with_casefold(target, partial)
    ]


def _model_catalog_completions(argument: str, results: list[Completion]) -> list[Completion]:
    provider_names = sorted(
        {provider.config_name for provider in ModelSelectionCatalog.CATALOG_ENTRIES_BY_PROVIDER}
    )
    catalog_tokens = argument.split()
    current_token = ""
    if argument and not argument.endswith(" "):
        current_token = catalog_tokens[-1]

    if (not catalog_tokens and not argument) or (
        current_token and not current_token.startswith("--")
    ):
        partial = strip_casefold(current_token)
        results.extend(
            Completion(
                provider_name,
                start_position=-len(current_token),
                display=provider_name,
                display_meta="provider",
            )
            for provider_name in provider_names
            if provider_name.startswith(partial)
        )

    if (not current_token and argument.endswith(" ")) or current_token.startswith("--"):
        results.extend(
            _flag_completions(
                current_token,
                {"--all": "include all known models"},
            )
        )
    return results


def _model_catalog_completion_handler(
    _completer: "AgentCompleter",
    argument: str,
    results: list[Completion],
) -> list[Completion]:
    return _model_catalog_completions(argument, results)


_MODEL_MANAGER_COMPLETION_HANDLERS: dict[str, ModelManagerCompletionHandler] = {
    "references": _model_references_completions,
    "catalog": _model_catalog_completion_handler,
}


def _model_value_completion_specs(
    completer: "AgentCompleter",
) -> dict[str, ModelValueCompletionSpec]:
    specs: dict[str, ModelValueCompletionSpec] = {
        "reasoning": (completer._resolve_reasoning_values(), "reasoning"),
    }
    if verbosity_values := completer._resolve_verbosity_values():
        specs["verbosity"] = (verbosity_values, "verbosity")
    if completer._supports_task_budget_setting():
        specs["task_budget"] = (completer._resolve_task_budget_values(), "task budget")
    if completer._supports_service_tier_setting():
        specs["fast"] = (completer._resolve_service_tier_values(), "fast")
    if completer._supports_web_search_setting():
        specs["web_search"] = (MODEL_TOOL_STATE_VALUES, "web_search")
    if completer._supports_x_search_setting():
        specs["x_search"] = (MODEL_TOOL_STATE_VALUES, "x_search")
    if completer._supports_web_fetch_setting():
        specs["web_fetch"] = (MODEL_TOOL_STATE_VALUES, "web_fetch")
    return specs


def _model_command_completions_for_name(
    completer: "AgentCompleter",
    *,
    command_name: str,
    text: str,
) -> list[Completion] | None:
    include_aliases = _include_subcommand_aliases(command_name, text)
    parts, _remainder, results, needs_subcommand_only = _command_completion_context(
        completer,
        command_name=command_name,
        text=text,
        subcommands=_model_subcommands_for_completion(
            completer,
            include_aliases=include_aliases,
        ),
    )
    if needs_subcommand_only:
        return results

    subcmd = strip_casefold(parts[0])
    argument = parts[1] if len(parts) > 1 else ""
    if value_completion_spec := _model_value_completion_specs(completer).get(subcmd):
        values, display_meta = value_completion_spec
        results.extend(_value_completions(argument, values, display_meta=display_meta))
        return results
    manager_handler = _MODEL_MANAGER_COMPLETION_HANDLERS.get(subcmd)
    if manager_handler is not None:
        return manager_handler(completer, argument, results)
    return results


def _model_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith("/model "):
        return None
    return _model_command_completions_for_name(
        completer,
        command_name="model",
        text=text,
    )


def _mcp_config_completions(completer: "AgentCompleter", partial: str) -> list[Completion]:
    config = getattr(completer._current_agent_object(), "mcp_config", None)
    if not isinstance(config, McpConfig):
        return []
    selector, space, flag = partial.rpartition(" ")
    if space and (not flag or flag.startswith("-")):
        try:
            if len(split_commandline(selector, syntax="posix")) == 1:
                return _flag_completions(flag, MCP_CONFIG_FLAGS)
        except ValueError:
            return []
    return [
        Completion(
            join_commandline([server.label], syntax="posix"),
            start_position=-len(partial),
            display=server.label,
            display_meta=completer._format_mcp_server_meta(server.description) or "No description",
        )
        for server in config.servers()
        if starts_with_casefold(server.label, partial) or starts_with_casefold(server.key, partial)
    ]


def _mcp_cache_completions(completer: "AgentCompleter", remainder: str) -> list[Completion]:
    action, space, partial = remainder.partition(" ")
    if not space:
        return _subcommand_completions(
            action,
            {
                "refresh": "Reload tool catalogs from MCP servers",
                "clear": "Clear persisted tool caches",
                "mode": "Change tool cache mode",
            },
        )
    if action.casefold() == "mode":
        mode, space, partial = partial.partition(" ")
        if not space:
            return _value_completions(
                mode, ("optimistic", "ttl", "bypass"), display_meta="cache mode"
            )
    elif action.casefold() not in ("refresh", "clear"):
        return []
    return _complete_mcp_connections(completer, partial, include_failed=False)


def _mcp_prefix_completion(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    for prefix, completion_fn in (
        (
            "/mcp attach ",
            lambda owner, partial: owner._complete_configured_mcp_servers(partial, use_labels=True),
        ),
        ("/mcp cache ", _mcp_cache_completions),
        ("/mcp config ", _mcp_config_completions),
        ("/mcp disconnect ", _complete_mcp_connections),
        ("/mcp reconnect ", _complete_mcp_connections),
        ("/mcp connect ", _mcp_connect_completions),
        (
            "/connect ",
            lambda owner, remainder: _mcp_connect_completions(
                owner,
                remainder,
                include_configured=True,
            ),
        ),
    ):
        if text_lower.startswith(prefix):
            return completion_fn(completer, text[len(prefix) :])
    return None


def _mcp_subcommand_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith("/mcp "):
        return None

    subcommands = {
        k: v for k, v in MCP_TOP_LEVEL_ACTION_DESCRIPTIONS.items() if k not in ("status", "list")
    }
    _parts, _remainder, results, _needs_subcommand_only = _command_completion_context(
        completer,
        command_name="mcp",
        text=text,
        subcommands=subcommands,
    )
    return results


def _mcp_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    prefix_completions = _mcp_prefix_completion(completer, text, text_lower)
    if prefix_completions is not None:
        return prefix_completions

    return _mcp_subcommand_completions(completer, text, text_lower)


def _card_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith("/card "):
        return None

    parts, _remainder, results, needs_subcommand_only = _command_completion_context(
        completer,
        command_name="card",
        text=text,
    )
    if needs_subcommand_only:
        return results
    action = strip_casefold(parts[0])
    argument = parts[1] if len(parts) > 1 else ""
    if action == "show":
        results.extend(_agent_name_completions(completer, argument, include_current=True))
    elif action == "load":
        current_token = _current_argument_token(argument)
        if current_token.startswith("-") or _completion_subject_is_finished(argument):
            results.extend(_flag_completions(current_token, {"--as-tool": "Attach as agent tool"}))
        else:
            results.extend(completer._complete_agent_card_files(argument))
    return results


def _agent_name_completions(
    completer: "AgentCompleter",
    partial: str,
    *,
    include_current: bool = False,
) -> list[Completion]:
    partial = partial.removeprefix("@")
    return [
        Completion(
            agent,
            start_position=-len(partial),
            display=agent,
            display_meta=completer.agent_types.get(agent, AgentType.BASIC).value,
        )
        for agent in completer.agents
        if (include_current or agent != completer.current_agent)
        and starts_with_casefold(agent, partial)
    ]


def _agent_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith("/agent "):
        return None

    parts, _remainder, results, needs_subcommand_only = _command_completion_context(
        completer,
        command_name="agent",
        text=text,
    )
    if needs_subcommand_only:
        return results
    action = strip_casefold(parts[0])
    argument = parts[1] if len(parts) > 1 else ""
    if action == "use":
        results.extend(_agent_name_completions(completer, argument))
    elif action == "tool":
        tool_parts = _completion_parts(argument)
        if len(tool_parts) <= 1 and not argument.endswith(" "):
            partial = tool_parts[0] if tool_parts else ""
            results.extend(
                Completion(
                    operation,
                    start_position=-len(partial),
                    display=operation,
                    display_meta=f"{operation} agent tool",
                )
                for operation in ("add", "remove")
                if starts_with_casefold(operation, partial)
            )
        elif tool_parts:
            target = tool_parts[1] if len(tool_parts) > 1 else ""
            results.extend(_agent_name_completions(completer, target))
    return results


def _subagents_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith("/subagents "):
        return None
    _parts, _remainder, results, _needs_subcommand_only = _command_completion_context(
        completer,
        command_name="subagents",
        text=text,
    )
    return results


_TOOL_DISPLAY_MAX_WIDTH = 26
_TOOL_META_DESC_MAX_WIDTH = 64


@dataclass(frozen=True, slots=True)
class ToolCompletionEntry:
    """Structured tool/function completion item with compact display text."""

    name: str
    local_name: str
    display: str
    display_meta: str


def compact_tool_display(local_name: str, *, max_width: int = _TOOL_DISPLAY_MAX_WIDTH) -> str:
    """Keep a tool name compact for completion menus by middle-ellipsizing long names."""
    if len(local_name) <= max_width or max_width < 4:
        return local_name
    head = (max_width - 1) // 2 + (max_width - 1) % 2
    tail = max_width - 1 - head
    return f"{local_name[:head]}…{local_name[-tail:]}"


def format_tool_meta_description(
    description: str | None,
    *,
    max_width: int = _TOOL_META_DESC_MAX_WIDTH,
) -> str:
    """Return a single-line, length-capped description for tool completion metadata."""
    line = (description or "").strip().partition("\n")[0].strip()
    if len(line) > max_width:
        return f"{line[: max_width - 1]}…"
    return line


def split_tool_server_and_local(
    name: str,
    *,
    source: str | None,
    attached_servers: Collection[str],
) -> tuple[str | None, str]:
    """Split ``server__tool`` names into ``(server, local_name)`` when server is known."""
    if MCP_TOOL_SEP in name:
        prefix, _, suffix = name.partition(MCP_TOOL_SEP)
        if suffix:
            if source is not None and prefix in {source, source.replace("-", "_")}:
                return source, suffix
            if prefix in attached_servers:
                return prefix, suffix
            normalized_servers = {s.replace("-", "_"): s for s in attached_servers}
            if prefix in normalized_servers:
                return normalized_servers[prefix], suffix
    return source, name


def make_tool_completion_entry(
    name: str,
    *,
    source: str | None,
    exposure_tag: str | None,
    description: str | None,
    extra_meta: Sequence[str] = (),
    attached_servers: Collection[str] = (),
) -> ToolCompletionEntry:
    """Build a compact ``ToolCompletionEntry`` from tool metadata."""
    resolved_server, local_name = split_tool_server_and_local(
        name,
        source=source,
        attached_servers=attached_servers,
    )
    meta_parts = [
        part
        for part in (
            exposure_tag,
            resolved_server,
            *extra_meta,
            format_tool_meta_description(description),
        )
        if part
    ]
    return ToolCompletionEntry(
        name=name,
        local_name=local_name,
        display=compact_tool_display(local_name),
        display_meta=" · ".join(meta_parts),
    )


def match_tool_name_prefix(full_name: str, partial: str, *, local_name: str | None = None) -> bool:
    """Match a tool name by either its full name or its local name after ``__``."""
    if not partial:
        return True
    if starts_with_casefold(full_name, partial):
        return True
    if local_name is not None:
        return starts_with_casefold(local_name, partial)
    if MCP_TOOL_SEP in full_name:
        return starts_with_casefold(full_name.partition(MCP_TOOL_SEP)[2], partial)
    return False


def match_tool_completion_entry(entry: ToolCompletionEntry, partial: str) -> bool:
    """Match a tool completion entry by either full name or local tool name."""
    return match_tool_name_prefix(entry.name, partial, local_name=entry.local_name)


def tool_entry_to_completion(entry: ToolCompletionEntry, partial: str) -> Completion:
    """Convert a ``ToolCompletionEntry`` to a ``Completion``."""
    return Completion(
        entry.name,
        start_position=-len(partial),
        display=entry.display,
        display_meta=entry.display_meta,
    )


def _tools_command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith("/tools "):
        return None

    partial = text[len("/tools ") :].lstrip()
    words = partial.split(" ")
    is_ptc = bool(completer._tool_mention_entries())

    if len(words) > 1:
        subcommand = words[0].casefold()
        if subcommand == "list":
            if not is_ptc or len(words) > 2:
                return []
            return _flag_completions(
                words[1],
                {"--all": "Expand every function signature (incl. searchable)"},
            )
        if subcommand in {"view", "show", "inspect"}:
            if len(words) > 2:
                return []
            target = words[1]
            entries = completer._run_async_completion(completer._list_tool_completion_entries) or []
            return [
                tool_entry_to_completion(entry, target)
                for entry in entries
                if match_tool_completion_entry(entry, target)
            ]
        if subcommand in {"select", "add", "browse", "explore"}:
            # /tools select <function>... (and hidden alias add): complete each name, skipping typed.
            typed, last = set(words[1:-1]), words[-1]
            return [
                Completion(
                    entry.text,
                    start_position=-len(last),
                    display=entry.display,
                    display_meta=entry.display_meta,
                )
                for entry in completer._tool_mention_entries()
                if entry.text not in typed and match_tool_name_prefix(entry.text, last)
            ]
        return []

    if is_ptc:
        subcommands = {
            "list": "Overview of all tools (default: bare /tools)",
            "view": "Inspect one tool's schema, or `ptc` for the code tool",
            "select": "Attach ^tool: definitions for PTC functions to your message",
            "ptc": "Show the code tool description exactly as the model sees it",
        }
    else:
        subcommands = {
            "list": "Overview of all tools (default: bare /tools)",
            "view": "Inspect one tool's full JSON schema",
        }
    return _subcommand_completions(partial, subcommands)


def _helpers_command_completions(
    completer: "AgentCompleter", text: str, text_lower: str
) -> list[Completion] | None:
    if not text_lower.startswith("/helpers "):
        return None
    tail = text[len("/helpers ") :].lstrip()
    action, space, arguments = tail.partition(" ")
    if not space:
        return _subcommand_completions(action, _catalog_subcommands("helpers"))
    action = action.casefold()
    if action not in {"show", "diff", "log", "export"}:
        return []
    previous, _, partial = arguments.rpartition(" ")
    if len(previous.split()) >= (2 if action == "diff" else 1):
        return []
    store = getattr(completer._current_agent_object(), "ptc_store", None)
    if store is None:
        return []
    items = store.helpers.summaries()
    counts = Counter(item.name for item in items)
    choices = {
        (item.ref if counts[item.name] > 1 or "@" in partial else item.name): item.signature
        for item in items
    }
    return _subcommand_completions(partial, choices)


def _help_command_completions(
    _completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    if not text_lower.startswith("/help "):
        return None
    partial = text[len("/help ") :]
    return _subcommand_completions(partial, {"status": "Explain the interactive status bar"})


def _process_command_completions(
    _completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    prefix = next(
        (
            candidate
            for candidate in ("/process ", "/processes ")
            if text_lower.startswith(candidate)
        ),
        None,
    )
    if prefix is None:
        return None
    partial = text[len(prefix) :]
    return _subcommand_completions(
        partial,
        {
            "list": "Show active managed shell processes (default: bare /process)",
            "history": "Show retained finished processes",
            "attach": "Adopt durable process management and observation",
            "terminate": "Terminate a managed or discoverable durable process",
        },
    )


def _image_gen_spec_meta(spec: str) -> str:
    prefix = spec.split(".", 1)[0].lower() if "." in spec else spec.lower()
    backend_labels = {
        "codexresponses": "Codex OAuth · image model",
        "openai": "OpenAI · image model",
        "xai": "xAI · image model",
        "google": "Google · image model",
    }
    return backend_labels.get(prefix, "image model")


def _image_gen_command_completions(
    _completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    prefix = next(
        (
            candidate
            for candidate in ("/image-gen ", "/imagegen ")
            if text_lower.startswith(candidate)
        ),
        None,
    )
    if prefix is None:
        return None
    partial = text[len(prefix) :].lstrip()
    if " " in partial:
        return []

    from fast_agent.tools.image_gen import IMAGE_GEN_AUTO_SPEC, KNOWN_IMAGE_GEN_MODELS

    options: dict[str, str] = {
        IMAGE_GEN_AUTO_SPEC: "Select default image model for active credentials",
        "off": "Disable built-in image generation tools",
        "status": "Show current image generation model",
    }
    for spec in KNOWN_IMAGE_GEN_MODELS:
        options[spec] = _image_gen_spec_meta(spec)

    needle = partial.casefold()
    return [
        Completion(
            cand,
            start_position=-len(partial),
            display=cand,
            display_meta=meta,
        )
        for cand, meta in options.items()
        if not needle or starts_with_casefold(cand, partial) or needle in cand.casefold()
    ]


def command_completions(
    completer: "AgentCompleter",
    text: str,
    text_lower: str,
) -> list[Completion] | None:
    """Return command-specific completions or ``None`` when unhandled."""
    if text_lower.startswith("/view "):
        return _value_completions(text[len("/view ") :], VIEW_MODES, display_meta="View Mode")

    providers: tuple[
        "Callable[[AgentCompleter, str, str], list[Completion] | None]",
        ...,
    ] = (
        _help_command_completions,
        _image_gen_command_completions,
        _process_command_completions,
        _tools_command_completions,
        _helpers_command_completions,
        _history_command_completions,
        _compact_command_completions,
        _warm_command_completions,
        _prompt_command_completions,
        _attach_command_completions,
        _session_command_completions,
        _skills_command_completions,
        _cards_command_completions,
        _plugins_command_completions,
        _model_command_completions,
        _mcp_command_completions,
        _card_command_completions,
        _agent_command_completions,
        _subagents_command_completions,
    )
    for provider in providers:
        result = provider(completer, text, text_lower)
        if result is not None:
            return result
    return None
