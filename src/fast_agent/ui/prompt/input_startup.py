"""Startup rendering helpers for prompt input."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypeVar, runtime_checkable

from rich.markup import escape as escape_markup
from rich.text import Text

from fast_agent.agents.agent_types import AgentConfig, AgentType
from fast_agent.commands.protocols import HfDisplayInfoProvider
from fast_agent.config import LoggerSettings, Settings
from fast_agent.context import Context
from fast_agent.interfaces import LlmCapableProtocol, ShellRuntimeProvider
from fast_agent.ui.console import rich_print
from fast_agent.ui.message_primitives import MessageType
from fast_agent.ui.model_shortcuts import build_model_shortcut_hints
from fast_agent.ui.prompt.status_bar import resolve_active_llm
from fast_agent.ui.shell_notice import format_shell_notice
from fast_agent.ui.streaming.preferences import resolve_streaming_preferences
from fast_agent.utils.count_display import format_count
from fast_agent.utils.path_display import format_home_relative_path

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from fast_agent.core.agent_app import AgentApp
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.tools.durable_processes import DurableProcessSnapshot
    from fast_agent.tools.shell_process import ManagedProcessSnapshot
    from fast_agent.ui.prompt.input import ShellInputContext

_T = TypeVar("_T")
_MISSING = object()


def _opt_attr(obj: object, name: str, expected_type: type[_T]) -> _T | None:
    value = getattr(obj, name, None)
    return value if isinstance(value, expected_type) else None


@runtime_checkable
class DurableProcessStartupRuntime(Protocol):
    async def discover_durable_processes(
        self,
        *,
        active_only: bool = False,
    ) -> tuple[DurableProcessSnapshot, ...]: ...

    async def process_snapshots(self) -> tuple[ManagedProcessSnapshot, ...]: ...


@dataclass(slots=True)
class StartupNotice:
    text: str
    render_markdown: bool = False
    title: str | None = None
    right_info: str | None = None
    agent_name: str | None = None


def queue_startup_notice(notices: list[object], notice: object) -> None:
    if notice:
        notices.append(notice)


def queue_startup_markdown_notice(
    notices: list[object],
    text: str,
    *,
    title: str | None = None,
    style: str | None = None,
    right_info: str | None = None,
    agent_name: str | None = None,
) -> None:
    """Queue a markdown notice for display at next interactive prompt render."""
    if not text:
        return

    if style is not None and right_info is None and agent_name is None:
        from fast_agent.ui.markdown import build_rich_markdown

        if title:
            queue_startup_notice(notices, title)
        queue_startup_notice(
            notices,
            build_rich_markdown(text, code_theme="ansi_light", style=style or ""),
        )
        return

    notices.append(
        StartupNotice(
            text=text,
            render_markdown=True,
            title=title,
            right_info=right_info,
            agent_name=agent_name,
        )
    )


def count_configured_hooks(agent_provider: AgentApp) -> int:
    total = 0
    for agent in agent_provider.registered_agents().values():
        config = agent_config(agent)
        if isinstance(config, AgentConfig):
            total += dict_size(config.tool_hooks) + dict_size(config.lifecycle_hooks)
        elif config is not None:
            total += dict_size(_opt_attr(config, "tool_hooks", dict))
            total += dict_size(_opt_attr(config, "lifecycle_hooks", dict))
    return total


def count_configured_extensions(agent_provider: AgentApp) -> int:
    total = dict_size(_opt_attr(agent_provider, "plugin_commands", dict))

    for agent in agent_provider.registered_agents().values():
        config = agent_config(agent)
        if isinstance(config, AgentConfig):
            total += dict_size(config.commands)
        elif config is not None:
            total += dict_size(_opt_attr(config, "commands", dict))

    return total


def agent_config(agent: object) -> object | None:
    config = getattr(agent, "config", _MISSING)
    if config is not _MISSING:
        return config
    return status_agent_config(agent)


def dict_size(value: object | None) -> int:
    return len(value) if isinstance(value, dict) else 0


def show_fast_agent_home_summary(agent_provider: AgentApp | None) -> None:
    if agent_provider is None:
        return
    try:
        first_agent = next(iter(agent_provider.registered_agents().values()))
    except StopIteration:
        return

    config = status_agent_config(first_agent)
    if isinstance(config, Settings):
        home = config._fast_agent_home
        model_refs: object | None = config.model_references
        source: object | None = config._fast_agent_home_source
    else:
        home = getattr(config, "_fast_agent_home", None)
        model_refs = getattr(config, "model_references", None)
        source = getattr(config, "_fast_agent_home_source", None)

    if not home:
        return

    model_ref_count = (
        sum(
            len(namespace_refs)
            for namespace_refs in model_refs.values()
            if isinstance(namespace_refs, Mapping)
        )
        if isinstance(model_refs, Mapping)
        else 0
    )
    parts = [
        format_count(len(agent_provider.registered_agent_names()), "agent"),
        format_count(count_configured_hooks(agent_provider), "hook"),
        format_count(count_configured_extensions(agent_provider), "extension"),
        format_count(model_ref_count, "modelref"),
    ]
    source_suffix = f" [dim]via {escape_markup(str(source))}[/dim]" if source else ""
    rich_print(
        f"[dim]fast-agent home[/dim] [blue]{format_home_relative_path(str(home))}[/blue]"
        f"[dim] ({', '.join(parts)}){source_suffix}[/dim]"
    )


def show_stop_hint_message(*, default: str, show_stop_hint: bool) -> None:
    if not show_stop_hint:
        return
    if default == "STOP":
        rich_print("Enter a prompt, [red]STOP[/red] or [red]Ctrl+D[/red] to finish")
        rich_print(f"Press <ENTER> to use the default prompt:\n[cyan]{default}[/cyan]")


def show_input_help_banner(
    *,
    is_human_input: bool,
    supports_clipboard_image_paste: bool,
) -> None:
    if is_human_input:
        rich_print("[dim]Type /help for commands. Ctrl+T toggles multiline mode.[/dim]")
        return

    attachment_hint = (
        "[dim]Use [/dim]/attach[dim], '[/dim]^file:[dim]', '[/dim]^url:[dim]', [dim]or [/dim]"
        "Ctrl+Alt+V[dim] to paste attachments.[/dim]"
        if supports_clipboard_image_paste
        else "[dim]Use [/dim]/attach[dim], '[/dim]^file:[dim]', or '[/dim]^url:[dim]' for attachments.[/dim]"
    )
    rich_print(
        """CTRL+T [dim]multiline, [/dim]CTRL+Y[dim] copy last message, [/dim]CTRL+E[dim] external editor, [/dim]ALT+R[dim] reprint last turn.[/dim]\n"""
        """CTRL+C[dim] to interrupt generation or background waiting, [/dim]CTRL+D[dim] to exit.[/dim]\n"""
        """CTRL+Space[dim] or [/dim]Tab[dim] for path completion.[/dim]\n"""
        """F5[dim] to cycle subagents and harness tools.[/dim]\n"""
        f"""{attachment_hint} F10[dim] to clear.[/dim]\n"""
        """[dim]Use '[/dim][bold]/[/bold][dim]' for commands, '[/dim][bold]![/bold][dim]' for shell, '[/dim][bold]!!![/bold][dim]' to insert shell output. '[/dim][bold]#[/bold][dim]' to query, '[/dim][bold]@[/bold][dim]' to switch agents[/dim]\n"""
    )


def show_model_shortcut_hints(
    *,
    agent_name: str,
    agent_provider: AgentApp | None,
) -> None:
    startup_llm = resolve_active_llm(agent_provider, agent_name)
    shortcut_hints = build_model_shortcut_hints(startup_llm)
    if not shortcut_hints:
        return
    rich_print("[dim]Model shortcuts:[/dim]")
    for hint in shortcut_hints:
        rich_print(f"  {hint.key}[dim] = {hint.label} ({hint.values_text})[/dim]")
    rich_print()


async def show_shell_startup(
    *,
    agent_name: str,
    agent_provider: AgentApp | None,
    shell_context: ShellInputContext,
    shell_agent: object | None,
    session_manager: SessionManager | None,
    is_human_input: bool,
    available_agents: Iterable[str],
    display_all_agents_with_hierarchy: Callable[[Iterable[str], AgentApp | None], Awaitable[None]],
) -> None:
    if not shell_context.enabled:
        return

    rich_print(format_shell_notice(shell_context.access_modes, shell_context.runtime))
    if isinstance(shell_context.runtime, DurableProcessStartupRuntime):
        durable_processes = await shell_context.runtime.discover_durable_processes(active_only=True)
        runtimes: list[DurableProcessStartupRuntime] = [shell_context.runtime]
        if agent_provider is not None:
            for agent in agent_provider.registered_agents().values():
                if not isinstance(agent, ShellRuntimeProvider):
                    continue
                runtime = agent.shell_runtime
                if not isinstance(runtime, DurableProcessStartupRuntime):
                    continue
                if all(runtime is not candidate for candidate in runtimes):
                    runtimes.append(runtime)
        attached_ids: set[str] = set()
        for runtime in runtimes:
            attached_ids.update(process.process_id for process in await runtime.process_snapshots())
        running = [
            process
            for process in durable_processes
            if process.spec.process_id not in attached_ids
            and process.status.state in {"created", "starting", "running", "stopping"}
        ]
        if running:
            from fast_agent.session import format_session_reference

            rich_print(
                Text(
                    f"Startup warning: {len(running)} durable background process"
                    f"{'es are' if len(running) != 1 else ' is'} available. "
                    "Resume an associated session to inherit its processes, or run "
                    "/process to inspect and attach them.",
                    style="yellow",
                )
            )
            session_counts: dict[str, int] = {}
            if session_manager is not None:
                for process in running:
                    process_references: set[str] = set()
                    session_ids = (
                        process.spec.origin_session_id,
                        *process.session_ids,
                    )
                    for session_id in session_ids:
                        if session_id is None:
                            continue
                        session = session_manager.get_owned_session(
                            session_id
                        ) or session_manager.read_session(session_id)
                        if session is None:
                            continue
                        reference = format_session_reference(session)
                        if reference in process_references:
                            continue
                        process_references.add(reference)
                        session_counts[reference] = session_counts.get(reference, 0) + 1
            for reference, count in sorted(session_counts.items()):
                rich_print(
                    Text(
                        f"  {count} process{'es' if count != 1 else ''} from session {reference}.",
                        style="yellow",
                    )
                )
    if agent_provider and not is_human_input:
        await display_all_agents_with_hierarchy(available_agents, agent_provider)
    await show_streaming_status(
        agent_name=agent_name,
        agent_provider=agent_provider,
        shell_agent=shell_agent,
    )


async def show_streaming_status(
    *,
    agent_name: str,
    agent_provider: AgentApp | None,
    shell_agent: object | None,
) -> None:
    if agent_provider is None:
        return

    active_agent = active_status_agent(
        agent_name=agent_name,
        agent_provider=agent_provider,
        shell_agent=shell_agent,
    )
    if active_agent is None:
        return

    config = status_agent_config(active_agent)
    logger_settings = logger_settings_for_config(config)
    if logger_settings is None or not show_chat_enabled(logger_settings):
        return

    show_streaming_mode_notice(agent_provider, logger_settings)
    model_source = model_source_for_config(config)
    if model_source:
        rich_print(f"[dim]Model selected via {escape_markup(str(model_source))}[/dim]")

    show_hf_display_info(active_agent)


def active_status_agent(
    *,
    agent_name: str,
    agent_provider: AgentApp,
    shell_agent: object | None,
) -> object | None:
    if shell_agent is not None:
        return shell_agent
    try:
        return agent_provider._agent(agent_name)
    except Exception:
        return None


def status_agent_config(active_agent: object) -> object | None:
    context = getattr(active_agent, "context", None)
    if isinstance(context, Context):
        return context.config
    return getattr(context, "config", None)


def logger_settings_for_config(config: object | None) -> object | None:
    if isinstance(config, Settings):
        return config.logger
    return getattr(config, "logger", None)


def show_chat_enabled(logger_settings: object | None) -> bool:
    if logger_settings is None:
        return False
    if isinstance(logger_settings, LoggerSettings):
        return logger_settings.show_chat
    show_chat = getattr(logger_settings, "show_chat", _MISSING)
    return True if show_chat is _MISSING else bool(show_chat)


def model_source_for_config(config: object | None) -> object | None:
    if isinstance(config, Settings):
        return config.model_source
    return getattr(config, "model_source", None)


def show_hf_display_info(active_agent: object) -> None:
    if not isinstance(active_agent, LlmCapableProtocol):
        return
    llm = active_agent.llm
    if not isinstance(llm, HfDisplayInfoProvider):
        return
    display_info = llm.get_hf_display_info
    if not callable(display_info):
        return
    hf_info = display_info()
    model = hf_info.get("model", "unknown")
    provider = hf_info.get("provider", "auto-routing")
    rich_print(
        f"[dim]HuggingFace: {escape_markup(str(model))} via {escape_markup(str(provider))}[/dim]"
    )


def show_streaming_mode_notice(agent_provider: AgentApp, logger_settings: object) -> None:
    agent_types = agent_provider.registered_agent_types().values()
    has_parallel = any(agent_type == AgentType.PARALLEL for agent_type in agent_types)
    if has_parallel:
        rich_print("[dim]Markdown Streaming disabled (Parallel Agents configured)[/dim]")
        return

    preferences = resolve_streaming_preferences(logger_settings)
    if preferences.enabled:
        rich_print(f"[dim]Streaming Enabled - {preferences.mode} mode[/dim]")


def render_startup_notices(
    notices: list[object],
    *,
    agent_name: str,
    agent_provider: AgentApp,
) -> None:
    for notice in notices:
        if isinstance(notice, StartupNotice) and notice.render_markdown:
            target_agent_name = notice.agent_name or agent_name
            target_display = None
            try:
                target_agent = agent_provider._agent(target_agent_name)
                target_display = getattr(target_agent, "display", None)
            except Exception:
                target_display = None

            if target_display is not None:
                if notice.title:
                    target_display.show_status_message(Text(notice.title, style="bold"))
                target_display.display_message(
                    content=notice.text,
                    message_type=MessageType.ASSISTANT,
                    name=target_agent_name,
                    right_info=notice.right_info or "",
                    truncate_content=False,
                    render_markdown=True,
                )
            else:
                rich_print(notice.text)
            continue

        rich_print(notice)
    notices.clear()


def show_image_gen_startup(
    *,
    agent_name: str,
    agent_provider: AgentApp | None,
) -> None:
    if agent_provider is None:
        return
    try:
        agent = agent_provider._agent(agent_name)
    except Exception:
        return
    model_spec = _opt_attr(agent, "image_gen_model", str)
    if model_spec:
        rich_print(
            f"[dim]Image generation enabled ([/dim][cyan]{escape_markup(model_spec)}[/cyan][dim])[/dim]"
        )


def show_legacy_tui_notice() -> None:
    rich_print(
        "[yellow]Legacy TUI:[/yellow] "
        "[dim]Will be removed in 0.12.0. Live is now the default on supported terminals.[/dim]"
    )


def show_a2a_prompt_status(
    *,
    agent_name: str,
    agent_provider: AgentApp | None,
) -> None:
    if agent_provider is None:
        return
    try:
        agent = agent_provider._agent(agent_name)
    except Exception:
        return
    prompt_status_line = getattr(agent, "prompt_status_line", None)
    if not callable(prompt_status_line):
        return
    status_line = prompt_status_line()
    if isinstance(status_line, str) and status_line:
        rich_print(f"[dim]{escape_markup(status_line)}[/dim]")


__all__ = [
    "StartupNotice",
    "queue_startup_markdown_notice",
    "queue_startup_notice",
    "render_startup_notices",
    "show_a2a_prompt_status",
    "show_fast_agent_home_summary",
    "show_image_gen_startup",
    "show_input_help_banner",
    "show_legacy_tui_notice",
    "show_model_shortcut_hints",
    "show_shell_startup",
    "show_stop_hint_message",
]
