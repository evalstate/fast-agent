"""Rendering-neutral command handlers and summaries for ``/a2a``."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fast_agent.a2a.config import A2AAgentConfig
from fast_agent.a2a.connect import A2AConnectRequest, parse_a2a_connect_arguments
from fast_agent.agents.agent_types import AgentConfig, AgentType
from fast_agent.commands.results import CommandOutcome

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    from fast_agent.a2a.remote_agent import A2ADiagnostics, A2ARemoteAgent

_A2A_HELP_COMMANDS: tuple[str, ...] = (
    "/a2a list",
    "/a2a status [agent]",
    "/a2a tasks [agent]",
    "/a2a card [agent]",
    "/a2a transport [agent]",
    "/a2a reset [agent]",
    "/a2a connect <url> [--transport JSONRPC|HTTP+JSON] [--name NAME] [--card-path PATH] [--oauth|--no-oauth]",
    "/a2a help",
)

_HELP_ACTIONS = frozenset({"help", "?", "-h", "--help", "commands"})
_EXISTING_AGENT_ACTIONS = frozenset({"status", "tasks", "card", "reset", "transport"})


@dataclass(frozen=True, slots=True)
class A2AInterfaceSummary:
    """One advertised A2A protocol interface from a remote agent card."""

    protocol_binding: str
    protocol_version: str
    url: str


@dataclass(frozen=True, slots=True)
class A2AAgentSummary:
    """Snapshot of a registered ``A2ARemoteAgent`` for inspection sheets and handlers."""

    name: str
    card_resolved: bool
    ready: bool
    remote_title: str | None
    version: str | None
    description: str | None
    active_transport: str
    requested_transport: str | None
    selected_transport_class: str | None
    url: str
    context_id: str | None
    last_task_id: str | None
    last_task_state: str | None
    last_event_kind: str | None
    done_count: int
    pending_count: int
    pending_task_ids: tuple[str, ...]
    interfaces: tuple[A2AInterfaceSummary, ...]
    skills_summary: tuple[str, ...]
    raw_diagnostics: A2ADiagnostics


def default_a2a_agent_name(existing: Collection[str]) -> str:
    """Return the next unused default local name for an A2A remote agent."""
    existing_set = set(existing)
    base = "a2a_remote"
    if base not in existing_set:
        return base
    index = 2
    while f"{base}_{index}" in existing_set:
        index += 1
    return f"{base}_{index}"


def list_a2a_agents(
    agents_map: Mapping[str, Any],
    *,
    allowed_names: Collection[str] | None = None,
    visible_names: Collection[str] | None = None,
) -> list[tuple[str, A2ARemoteAgent]]:
    """Discover registered ``A2ARemoteAgent`` instances by runtime type, sorted by name."""
    if not agents_map:
        return []
    from fast_agent.a2a.remote_agent import A2ARemoteAgent

    filter_names = visible_names if visible_names is not None else allowed_names
    allowed_set = set(filter_names) if filter_names is not None else None
    found = [
        (name, agent)
        for name, agent in agents_map.items()
        if isinstance(agent, A2ARemoteAgent) and (allowed_set is None or name in allowed_set)
    ]
    found.sort(key=lambda item: item[0])
    return found


def summarize_a2a_agent(name: str, remote_agent: A2ARemoteAgent) -> A2AAgentSummary:
    """Build a pure ``A2AAgentSummary`` snapshot from a live ``A2ARemoteAgent``."""
    diagnostics = remote_agent.diagnostics()
    task_summary = remote_agent.task_status_summary()
    card = remote_agent.remote_card

    interfaces: list[A2AInterfaceSummary] = []
    skills: list[str] = []
    remote_title: str | None = diagnostics.remote_name
    version: str | None = None
    description: str | None = None

    if card is not None:
        remote_title = card.name or remote_title
        version = getattr(card, "version", None) or None
        description = getattr(card, "description", None) or None
        for iface in getattr(card, "supported_interfaces", ()) or ():
            interfaces.append(
                A2AInterfaceSummary(
                    protocol_binding=str(getattr(iface, "protocol_binding", "") or ""),
                    protocol_version=str(getattr(iface, "protocol_version", "") or ""),
                    url=str(getattr(iface, "url", "") or ""),
                )
            )
        for skill in getattr(card, "skills", ()) or ():
            skill_label = getattr(skill, "name", None) or getattr(skill, "id", None)
            if skill_label:
                skills.append(str(skill_label))

    active_transport = (
        diagnostics.transport
        or (
            interfaces[0].protocol_binding
            if interfaces and interfaces[0].protocol_binding
            else None
        )
        or "auto"
    )
    card_resolved = card is not None

    return A2AAgentSummary(
        name=name,
        card_resolved=card_resolved,
        ready=card_resolved,
        remote_title=remote_title,
        version=version,
        description=description,
        active_transport=active_transport,
        requested_transport=diagnostics.transport,
        selected_transport_class=diagnostics.selected_transport_class,
        url=diagnostics.url,
        context_id=diagnostics.context_id,
        last_task_id=diagnostics.current_task_id,
        last_task_state=diagnostics.last_task_state,
        last_event_kind=diagnostics.last_event_kind,
        done_count=task_summary.finished,
        pending_count=task_summary.pending,
        pending_task_ids=task_summary.pending_task_ids,
        interfaces=tuple(interfaces),
        skills_summary=tuple(skills),
        raw_diagnostics=diagnostics,
    )


def list_a2a_agent_summaries(
    agents_map: Mapping[str, Any],
    *,
    allowed_names: Collection[str] | None = None,
    visible_names: Collection[str] | None = None,
) -> list[A2AAgentSummary]:
    """Return sorted ``A2AAgentSummary`` snapshots for all registered A2A agents."""
    return [
        summarize_a2a_agent(name, agent)
        for name, agent in list_a2a_agents(
            agents_map,
            allowed_names=allowed_names,
            visible_names=visible_names,
        )
    ]


def build_a2a_help_outcome() -> CommandOutcome:
    """Return help text for ``/a2a`` subcommands."""
    outcome = CommandOutcome()
    body = "\n".join(f"  {line}" for line in _A2A_HELP_COMMANDS)
    outcome.add_message(
        body,
        title="A2A commands",
        right_info="a2a",
        render_markdown=True,
    )
    return outcome


def build_a2a_list_outcome(
    agents_map: Mapping[str, Any],
    *,
    allowed_names: Collection[str] | None = None,
) -> CommandOutcome:
    """List registered A2A remote agents."""
    outcome = CommandOutcome()
    names = [name for name, _ in list_a2a_agents(agents_map, allowed_names=allowed_names)]
    if not names:
        outcome.add_message(
            "No A2A agents are currently registered.",
            channel="warning",
            right_info="a2a",
        )
        return outcome
    body = "\n".join(f"  • {name}" for name in names)
    outcome.add_message(
        body,
        title="A2A agents",
        right_info="a2a",
        render_markdown=True,
    )
    return outcome


def build_a2a_status_outcome(
    remote_agent: A2ARemoteAgent,
    *,
    target: str,
    tasks_alias: bool = False,
) -> CommandOutcome:
    """Build status or tasks diagnostics for an existing ``A2ARemoteAgent``."""
    outcome = CommandOutcome()
    diagnostics = remote_agent.diagnostics()
    summary = remote_agent.task_status_summary()
    title = f"A2A tasks: {target}" if tasks_alias else f"A2A status: {target}"
    lines = [
        f"  URL: {diagnostics.url}",
        f"  Transport: {diagnostics.transport or 'auto'}",
        f"  Remote: {diagnostics.remote_name or 'unresolved'}",
        f"  Context: {diagnostics.context_id or '-'}",
        f"  Task: {diagnostics.current_task_id or '-'}",
        f"  Last state: {diagnostics.last_task_state or '-'}",
        f"  Last event: {diagnostics.last_event_kind or '-'}",
        f"  Tasks: {summary.finished} finished, {summary.pending} pending",
    ]
    if summary.pending_task_ids:
        lines.append(f"  Pending tasks: {', '.join(summary.pending_task_ids)}")
    lines.append(f"  Client transport: {diagnostics.selected_transport_class or '-'}")
    outcome.add_message(
        "\n".join(lines),
        title=title,
        right_info="a2a",
        render_markdown=True,
    )
    return outcome


def build_a2a_card_outcome(
    remote_agent: A2ARemoteAgent,
    *,
    target: str,
) -> CommandOutcome:
    """Build remote AgentCard details for an existing ``A2ARemoteAgent``."""
    outcome = CommandOutcome()
    card = remote_agent.remote_card
    if card is None:
        outcome.add_message(
            f"Agent '{target}' has not resolved a remote card yet.",
            channel="warning",
            right_info="a2a",
        )
        return outcome
    lines = [
        f"  Description: {card.description}",
        f"  Version: {card.version}",
        "  Interfaces:",
    ]
    for interface in card.supported_interfaces:
        lines.append(
            f"    • {interface.protocol_binding} {interface.protocol_version}: {interface.url}"
        )
    outcome.add_message(
        "\n".join(lines),
        title=f"A2A card: {card.name}",
        right_info="a2a",
        render_markdown=True,
    )
    return outcome


def build_a2a_transport_outcome(
    remote_agent: A2ARemoteAgent,
    *,
    target: str,
) -> CommandOutcome:
    """Build transport diagnostics for an existing ``A2ARemoteAgent``."""
    outcome = CommandOutcome()
    diagnostics = remote_agent.diagnostics()
    lines = [
        f"  Requested: {diagnostics.transport or 'auto'}",
        f"  Selected client: {diagnostics.selected_transport_class or 'uninitialized'}",
    ]
    card = remote_agent.remote_card
    if card is not None:
        lines.append("  Advertised interfaces:")
        for interface in card.supported_interfaces:
            lines.append(
                f"    • {interface.protocol_binding} {interface.protocol_version}: {interface.url}"
            )
    outcome.add_message(
        "\n".join(lines),
        title=f"A2A transport: {target}",
        right_info="a2a",
        render_markdown=True,
    )
    return outcome


def build_a2a_reset_outcome(
    remote_agent: A2ARemoteAgent,
    *,
    target: str,
) -> CommandOutcome:
    """Reset A2A conversation/task state for ``remote_agent`` and return a receipt."""
    outcome = CommandOutcome()
    remote_agent.reset_a2a_state()
    outcome.add_message(
        f"Reset A2A state for {target}.",
        channel="info",
        right_info="a2a",
    )
    return outcome


def handle_a2a_existing_agent(
    remote_agent: A2ARemoteAgent,
    *,
    action: str,
    target: str,
) -> CommandOutcome:
    """Dispatch an inspection or reset action on a resolved ``A2ARemoteAgent``."""
    if action == "transport":
        return build_a2a_transport_outcome(remote_agent, target=target)
    if action == "reset":
        return build_a2a_reset_outcome(remote_agent, target=target)
    if action in {"status", "tasks"}:
        return build_a2a_status_outcome(
            remote_agent,
            target=target,
            tasks_alias=(action == "tasks"),
        )
    if action == "card":
        return build_a2a_card_outcome(remote_agent, target=target)
    outcome = CommandOutcome()
    outcome.add_message(
        f"Unknown /a2a action: {action}",
        channel="error",
        right_info="a2a",
    )
    return outcome


async def connect_a2a_remote_agent(
    *,
    arguments: str | None = None,
    request: A2AConnectRequest | None = None,
    existing_names: Collection[str],
    register_agent: Callable[[str, A2ARemoteAgent], None],
    auth_token: str | None = None,
    agent_factory: Callable[[AgentConfig, A2AAgentConfig], A2ARemoteAgent] | None = None,
) -> tuple[CommandOutcome, A2ARemoteAgent | None]:
    """Connect, initialize, and register a remote A2A agent with safe cancellation cleanup."""
    outcome = CommandOutcome()
    if request is None:
        try:
            parsed_request, error = parse_a2a_connect_arguments(arguments)
        except ValueError as exc:
            outcome.add_message(f"Invalid URL: {exc}", channel="error")
            return outcome, None
        if error or parsed_request is None:
            outcome.add_message(error or "Invalid /a2a connect arguments.", channel="error")
            return outcome, None
        request = parsed_request

    existing_set = set(existing_names)
    name = request.name or default_a2a_agent_name(existing_set)
    if name in existing_set:
        outcome.add_message(
            f"Agent '{name}' already exists. Choose --name NAME.",
            channel="error",
        )
        return outcome, None

    headers: dict[str, str] = {}
    if auth_token and auth_token.strip():
        headers["Authorization"] = f"Bearer {auth_token.strip()}"

    if agent_factory is None:
        from fast_agent.a2a.remote_agent import A2ARemoteAgent

        def _default_factory(cfg: AgentConfig, a2a_cfg: A2AAgentConfig) -> A2ARemoteAgent:
            return A2ARemoteAgent(config=cfg, a2a_config=a2a_cfg)

        factory: Callable[[AgentConfig, A2AAgentConfig], A2ARemoteAgent] = _default_factory
    else:
        factory = agent_factory
    remote_agent = factory(
        AgentConfig(name=name, agent_type=AgentType.A2A, use_history=True),
        A2AAgentConfig(
            url=request.url,
            transport=request.transport,
            headers=headers,
            auth=request.auth,
            relative_card_path=request.relative_card_path,
        ),
    )

    try:
        await remote_agent.initialize()
        register_agent(name, remote_agent)
    except asyncio.CancelledError:
        await remote_agent.shutdown()
        raise
    except Exception as exc:
        await remote_agent.shutdown()
        outcome.add_message(
            f"Unable to connect to A2A agent: {exc}",
            channel="error",
        )
        return outcome, None

    lines = [
        f"Connected A2A agent '{name}'.",
        f"  URL: {request.url}",
        f"  Transport: {request.transport or 'auto'}",
    ]
    if remote_agent.remote_card is not None:
        lines.append(f"  Remote: {remote_agent.remote_card.name}")

    outcome.switch_agent = name
    outcome.requires_refresh = True
    outcome.add_message(
        "\n".join(lines),
        channel="info",
        right_info="a2a",
    )
    return outcome, remote_agent


async def handle_a2a(
    *,
    action: str,
    argument: str | None = None,
    error: str | None = None,
    current_agent: str,
    agents_map: Mapping[str, Any],
    available_names: Collection[str] | None = None,
    all_existing_names: Collection[str] | None = None,
    register_agent: Callable[[str, A2ARemoteAgent], None] | None = None,
    agent_factory: Callable[[AgentConfig, A2AAgentConfig], A2ARemoteAgent] | None = None,
) -> CommandOutcome:
    """Execute a ``/a2a`` subcommand and return a rendering-neutral ``CommandOutcome``."""
    if error:
        outcome = CommandOutcome()
        outcome.add_message(error, channel="error", right_info="a2a")
        return outcome

    if action in _HELP_ACTIONS:
        return build_a2a_help_outcome()

    if action == "list":
        return build_a2a_list_outcome(agents_map, allowed_names=available_names)

    if action == "connect":
        if register_agent is None:
            outcome = CommandOutcome()
            outcome.add_message(
                "A2A agent registration is unavailable in this context.",
                channel="error",
                right_info="a2a",
            )
            return outcome
        if all_existing_names is not None:
            existing: Collection[str] = all_existing_names
        elif available_names is not None:
            existing = set(agents_map.keys()) | set(available_names)
        else:
            existing = agents_map.keys()
        outcome, _ = await connect_a2a_remote_agent(
            arguments=argument,
            existing_names=existing,
            register_agent=register_agent,
            agent_factory=agent_factory,
        )
        return outcome

    if action in _EXISTING_AGENT_ACTIONS:
        target = argument or current_agent
        remote_agent = agents_map.get(target)
        if remote_agent is None:
            outcome = CommandOutcome()
            outcome.add_message(
                f"Unable to load agent '{target}'",
                channel="error",
                right_info="a2a",
            )
            return outcome
        from fast_agent.a2a.remote_agent import A2ARemoteAgent

        if not isinstance(remote_agent, A2ARemoteAgent):
            outcome = CommandOutcome()
            outcome.add_message(
                f"Agent '{target}' is not an A2A agent.",
                channel="error",
                right_info="a2a",
            )
            return outcome
        return handle_a2a_existing_agent(remote_agent, action=action, target=target)

    outcome = CommandOutcome()
    outcome.add_message(f"Unknown /a2a action: {action}", channel="error", right_info="a2a")
    return outcome


__all__ = [
    "A2AAgentSummary",
    "A2AInterfaceSummary",
    "build_a2a_card_outcome",
    "build_a2a_help_outcome",
    "build_a2a_list_outcome",
    "build_a2a_reset_outcome",
    "build_a2a_status_outcome",
    "build_a2a_transport_outcome",
    "connect_a2a_remote_agent",
    "default_a2a_agent_name",
    "handle_a2a",
    "handle_a2a_existing_agent",
    "list_a2a_agent_summaries",
    "list_a2a_agents",
    "summarize_a2a_agent",
]
