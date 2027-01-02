"""Unified session coordinator wiring `AgentApp.interactive` to `--live` Workbench and Stream modes."""

from __future__ import annotations

import asyncio
import os
import re
import sys
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from rich.errors import MarkupError
from rich.text import Text

from fast_agent.command_actions.models import TerminalInteractionUnavailable
from fast_agent.config import get_settings
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.logging.transport import AsyncEventBus
from fast_agent.human_input.tool_review_prompt import use_tool_review_prompt
from fast_agent.integrations.herdr_lifecycle import release_agent
from fast_agent.llm.response_telemetry import observe_requests
from fast_agent.mcp.oauth_prompt import use_live_oauth_callback_prompt
from fast_agent.mcp.server_lifecycle import server_inventory_for
from fast_agent.mcp.stdio_startup import observe_stdio_startups
from fast_agent.mcp.tasks_context import use_interactive_task_detach
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.types.view_mode import DEFAULT_VIEW_MODE
from fast_agent.ui.console import capture_console_for_live, ensure_blocking_console
from fast_agent.ui.display_suppression import display_chat_enabled
from fast_agent.ui.live.command_io import (
    LIVE_EXTRA_COMMANDS,
    LiveCommandIO,
    _resolve_no_home,
)
from fast_agent.ui.live.controller import (
    LiveSessionController,
    ShortcutCallbacks,
    _current_session_meta,
    _inspect_last_stop_reason,
    _llm_supports_image_paste,
    _resolve_active_agent_and_llm,
    background_wake_pump,
    build_live_shortcut_callbacks,
    idle_cache_and_wake_status_pump,
    resolve_live_turn_input,
    supports_live_image_paste,
)
from fast_agent.ui.live.display_adapter import LiveDisplay, LiveProgressBusListener
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer, agent_usage_accumulator
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.styles import sanitize_display_text
from fast_agent.ui.markdown.renderables import build_markdown_renderable
from fast_agent.ui.progress_display import progress_display
from fast_agent.ui.session_exit import format_session_exit_message
from fast_agent.ui.startup_screen import startup_screen
from fast_agent.ui.terminal_streams import (
    ensure_blocking_tty_outputs,
    supports_interactive_scrollback,
    unwrap_tty_stream,
    use_tty_control_stream,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    from fast_agent.config import Settings
    from fast_agent.llm.response_telemetry import RequestTimingCapture
    from fast_agent.llm.turn_summary import ReceiptWatermark
    from fast_agent.session.session_manager import Session, SessionManager
    from fast_agent.session.subagent_runs import HcChildLedgerSnapshot
    from fast_agent.ui.live.stream_session import StreamSession
    from fast_agent.ui.live.styles import DisclosureLevel
    from fast_agent.ui.live.workbench_app import WorkbenchApp
    from fast_agent.ui.live_mode import LiveUIMode

__all__ = [
    "ShortcutCallbacks",
    "_attach_live_display_to_agents",
    "_rebind_agent_display",
    "_record_turn_usage_hops",
    "_restore_agent_displays",
    "background_wake_pump",
    "build_live_shortcut_callbacks",
    "idle_cache_and_wake_status_pump",
    "resolve_live_turn_input",
    "run_live_interactive",
    "supports_live_image_paste",
]


_RELEASE_UPDATE_RE = re.compile(
    r"^fast-agent\s+(?P<version>\S+)\s+is\s+available\s*(?:\((?P<cmd>[^)]+)\))?\s*$"
)


def _plain_notice(text: str) -> str:
    try:
        return Text.from_markup(text).plain
    except MarkupError:
        return text


def _add_agent_startup_notices(reducer: ActivityReducer, agent: Any, *, active: bool) -> None:
    inventory = server_inventory_for(agent)
    for server in inventory.servers if inventory else ():
        if server.failure is None:
            continue
        prefix = "" if active else f"{agent.name}: "
        reducer.add_notice(
            "warning",
            f"{prefix}MCP server '{server.label}' failed to start: "
            f"{server.failure.summary} · /mcp for details and retry",
        )
    warnings = getattr(agent, "warnings", ())
    if isinstance(warnings, (list, tuple)):
        for warning in warnings:
            reducer.add_notice("warning", _plain_notice(warning))
    if active:
        image_model = getattr(agent, "image_gen_model", None)
        if isinstance(image_model, str) and image_model:
            from fast_agent.ui.live.image_gen_sheet import format_image_gen_status

            reducer.add_notice("info", format_image_gen_status(image_model))


def _drain_queued_startup_notices(reducer: ActivityReducer) -> None:
    """Move any queued CLI startup notices into calm 1-line lifecycle whispers.

    Fast-agent release update lines are captured on ``store.world`` so the live
    startup screen displays them in the version header instead of duplicating
    them as separate pre-turn notices.
    """
    from fast_agent.ui.startup_notices import StartupNotice, drain_startup_notices

    for notice in drain_startup_notices():
        if isinstance(notice, Text):
            plain = notice.plain.strip()
        elif isinstance(notice, StartupNotice):
            if notice.kind == "warning":
                for line in notice.text.splitlines():
                    reducer.add_notice("warning", line)
                continue
            title = (notice.title or "").strip()
            body = notice.text.strip()
            first_line = body.splitlines()[0].strip() if body else ""
            plain = f"{title}: {first_line}" if (title and first_line) else (first_line or title)
        else:
            plain = _plain_notice(notice).strip()
        if not plain:
            continue
        remaining_lines: list[str] = []
        for raw_line in plain.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            match = _RELEASE_UPDATE_RE.match(line)
            if match is not None:
                reducer.store.world.latest_version = match.group("version").strip()
                reducer.store.world.update_command = (match.group("cmd") or "").strip()
                continue
            remaining_lines.append(line)
        if remaining_lines:
            body = "\n".join(remaining_lines)
            # Preserve command styling when the notice survived release filtering intact.
            reducer.add_notice(
                "info", notice if isinstance(notice, Text) and notice.plain == body else body
            )


def _snapshot_and_bind_agent_display(
    agent: Any,
    live_display: LiveDisplay,
    saved: dict[int, tuple[Any, Any, Any, Any]],
) -> None:
    if agent is None:
        return
    llm = getattr(agent, "llm", None)
    key = id(agent)
    if key not in saved:
        prev_agent_display = getattr(agent, "display", None)
        prev_llm_display = getattr(llm, "display", None) if llm is not None else None
        saved[key] = (agent, prev_agent_display, llm, prev_llm_display)
    elif llm is not None:
        _, _, orig_llm, _ = saved[key]
        llm_key = id(llm)
        if llm is not orig_llm and llm_key not in saved:
            prev_llm_display = getattr(llm, "display", None)
            if prev_llm_display is not live_display:
                saved[llm_key] = (None, None, llm, prev_llm_display)
    with suppress(Exception):
        agent.display = live_display
    if llm is not None:
        with suppress(Exception):
            llm.display = live_display


def _attach_live_display_to_agents(
    prompt_provider: Any,
    live_display: LiveDisplay,
    saved: dict[int, tuple[Any, Any, Any, Any]] | None = None,
) -> dict[int, tuple[Any, Any, Any, Any]]:
    """Bind `LiveDisplay` onto all registered agents and their LLMs, recording originals."""
    if saved is None:
        saved = {}
    try:
        registered = getattr(prompt_provider, "registered_agents", None)
        agents_map = (
            registered() if callable(registered) else getattr(prompt_provider, "_agents", {})
        )
        if not isinstance(agents_map, dict):
            agents_map = dict(agents_map or {})
    except Exception:
        agents_map = {}

    for agent in agents_map.values():
        _snapshot_and_bind_agent_display(agent, live_display, saved)
    return saved


def _rebind_agent_display(
    prompt_provider: Any,
    agent_name: str,
    live_display: LiveDisplay,
    saved: dict[int, tuple[Any, Any, Any, Any]],
) -> Any:
    """Ensure active agent and its LLM point to `live_display`, preserving originals."""
    agent: Any = None
    with suppress(Exception):
        getter = getattr(prompt_provider, "_agent", None)
        if callable(getter):
            agent = getter(agent_name)
    if agent is not None:
        _snapshot_and_bind_agent_display(agent, live_display, saved)
    return agent


def _restore_agent_displays(saved: dict[int, tuple[Any, Any, Any, Any]]) -> None:
    for agent, prev_agent_display, saved_llm, prev_llm_display in saved.values():
        if agent is not None and prev_agent_display is not None:
            with suppress(Exception):
                agent.display = prev_agent_display
        llm = getattr(agent, "llm", None) if agent is not None else None
        if llm is not None and llm is saved_llm and prev_llm_display is not None:
            with suppress(Exception):
                llm.display = prev_llm_display
        elif saved_llm is not None and prev_llm_display is not None:
            with suppress(Exception):
                saved_llm.display = prev_llm_display


def _collect_live_elicitation_owners(
    prompt_provider: Any,
    *extra_agents: Any,
) -> tuple[object, ...]:
    """Collect per-session owner objects (aggregators and explicit contexts) for Live routing."""
    owners: list[object] = []
    seen: set[int] = set()

    def _add(obj: object | None) -> None:
        if obj is None:
            return
        obj_id = id(obj)
        if obj_id not in seen:
            seen.add(obj_id)
            owners.append(obj)

    try:
        registered = getattr(prompt_provider, "registered_agents", None)
        agents_map = (
            registered() if callable(registered) else getattr(prompt_provider, "_agents", {})
        )
        if not isinstance(agents_map, dict):
            agents_map = dict(agents_map or {})
    except Exception:
        agents_map = {}

    from fast_agent.context import get_initialized_context

    global_ctx = get_initialized_context()

    def _add_context(ctx: object | None) -> None:
        if ctx is not None and ctx is not global_ctx:
            _add(ctx)

    for agent in (*agents_map.values(), *extra_agents):
        if agent is None:
            continue
        _add(agent)
        _add(getattr(agent, "aggregator", None))
        _add_context(getattr(agent, "context", None))

    _add_context(getattr(prompt_provider, "context", None))
    return tuple(owners)


def _record_turn_usage_hops(
    reducer: ActivityReducer,
    agent: Any,
    *,
    agent_name: str,
    start_offset: int,
) -> None:
    usage = agent_usage_accumulator(agent)
    if usage is not None:
        reducer.record_provider_attempts(
            [a for a in usage.turns[start_offset:] if not a.merged_subagent], agent_name=agent_name
        )


logger = get_logger(__name__)


def _receipt_watermark(
    cache: dict[str, ReceiptWatermark],
    session: Session | None,
    previous_children: Sequence[HcChildLedgerSnapshot] = (),
) -> ReceiptWatermark:
    """Count finished workers just once when resuming a session without a watermark."""
    from fast_agent.llm.turn_summary import ReceiptWatermark
    from fast_agent.session.snapshot import session_receipt_watermark

    key = session.session_id if session is not None else "__ephemeral__"
    if key not in cache:
        saved = session_receipt_watermark(session)
        if saved is None and session is not None:
            with suppress(Exception):
                saved = session.load_snapshot_unlocked().analysis.receipt_watermark
        # Snapshots from before watermark tracking load with an empty mapping.
        if not saved:
            saved = {
                child.child_session_id: len(child.attempts)
                for child in previous_children
                if not child.running and child.attempts
            }
        cache[key] = ReceiptWatermark.from_dict(saved)
    return cache[key]


def _finalize_turn_telemetry(
    *,
    reducer: ActivityReducer,
    agent_after: Any,
    hc_children: tuple[HcChildLedgerSnapshot, ...],
    turns_before: int,
    sub_turns_before: int,
    session_manager: SessionManager | None,
    watermarks_by_session: dict[str, ReceiptWatermark],
    previous_message: Any | None = None,
) -> None:
    """Build one receipt across the main agent, subagents and hc workers."""
    from fast_agent.llm.turn_summary import build_turn_summary
    from fast_agent.types.conversation_summary import split_into_turns

    main_usage = agent_usage_accumulator(agent_after)
    sub_usage = getattr(agent_after, "subagent_usage_accumulator", None)
    all_main_attempts = main_usage.turns if main_usage is not None else ()
    all_sub_attempts = sub_usage.turns if sub_usage is not None else ()
    # Offsets refer to the inclusive parent ledger, not its filtered view.
    main_turn_attempts = [a for a in all_main_attempts[turns_before:] if not a.merged_subagent]
    sub_turn_attempts = all_sub_attempts[sub_turns_before:]
    if not (main_turn_attempts or sub_turn_attempts or hc_children):
        return

    store = reducer.store
    cur_session = session_manager.current_session if session_manager else None
    wm = _receipt_watermark(watermarks_by_session, cur_session)
    raw_history = getattr(agent_after, "message_history", None)
    msg_turns = (
        split_into_turns(list(raw_history))
        if isinstance(raw_history, (list, tuple)) and raw_history
        else []
    )
    turn_messages = tuple(msg_turns[-1]) if msg_turns else ()
    active_turn = store.active_turn
    cache_busted = bool(active_turn and any(h.cache_busted for h in active_turn.hops))

    summary = build_turn_summary(
        main_turn_attempts=main_turn_attempts,
        all_main_attempts=[a for a in all_main_attempts if not a.merged_subagent],
        subagent_turn_attempts=sub_turn_attempts,
        all_subagent_attempts=all_sub_attempts,
        session_workers=store.world.worker_totals or None,
        hc_children=hc_children,
        watermark=wm,
        advance_watermark=True,
        turn_messages=turn_messages,
        context_tokens=store.world.context_tokens_used or None,
        context_window=store.world.context_window_max,
        compaction_trigger_tokens=store.world.compaction_trigger_tokens,
        compaction_auto=store.world.compaction_auto,
        cache_busted=cache_busted,
    )
    reducer.set_pending_turn_summary(summary)
    if cur_session is not None and hasattr(cur_session, "persist_receipt_watermark"):
        # History can already be saved by now. Only an exact, new assistant
        # message can anchor a receipt; never bill a failed send to the prior turn.
        last = turn_messages[-1] if turn_messages else None
        turn = None
        if (
            summary.delegated
            and active_turn is not None
            and last is not None
            and last is not previous_message
            and last.role == "assistant"
            and last.timestamp is not None
        ):
            turn = (active_turn.agent_name, last, summary.costs())
        cur_session.persist_receipt_watermark(wm.to_dict(), turn=turn)


@dataclass(slots=True)
class HostHandoff:
    """Typed state carried across Stream <-> Workbench mode switches and exit."""

    reason: str | None = None
    draft: str = ""
    multiline: bool = False
    history: list[str] = field(default_factory=list)
    agent: str = ""
    available_agents: list[str] = field(default_factory=list)
    detail: DisclosureLevel = DEFAULT_VIEW_MODE
    handoff_turn_task: asyncio.Task[Any] | None = None


def prepare_live_terminal(settings: Settings, workbench: WorkbenchApp | None = None) -> None:
    """Prepare terminal output and probe images before the first live input reader starts."""
    ensure_blocking_tty_outputs()
    ensure_blocking_console()
    # The fullscreen input driver can discover image capabilities as replies
    # arrive. Other frontends must finish the probe before they take stdin.
    with suppress(Exception):
        from fast_agent.ui.terminal_images.probe import prepare_terminal_image_probe
        from fast_agent.ui.terminal_images.renderer import _active_terminal_image_settings

        if _active_terminal_image_settings(settings) is not None:
            if workbench is None or not workbench.prepare_image_probe():
                prepare_terminal_image_probe()


async def run_workbench(app: WorkbenchApp, *, ready: asyncio.Event | None = None) -> str | None:
    """Run the fullscreen driver and capture diagnostics from a shared terminal."""
    from fast_agent.ui.live.stream_session import _LiveStderrCapture

    loop = asyncio.get_running_loop()

    # Textual installs a loop-wide eager factory. Don't let it change task
    # ordering for agent initialization or persist past the fullscreen session.
    task_factory = loop.get_task_factory()

    async def mounted(_pilot: Any) -> None:
        assert ready is not None
        loop.set_task_factory(task_factory)
        # Let the banner and editable composer paint before synchronous setup work.
        app.call_after_refresh(ready.set)

    def route_stderr(message: str) -> None:
        if loop.is_running():
            loop.call_soon_threadsafe(app.reducer.add_notice, "info", message)

    stderr = sys.stderr
    if stderr is not None and stderr.isatty() and not isinstance(stderr, _LiveStderrCapture):
        sys.stderr = _LiveStderrCapture(stderr, route_stderr)
    try:
        if ready is None:
            return await app.run_async()
        return await app.run_async(auto_pilot=mounted)
    finally:
        if loop.get_task_factory() is asyncio.eager_task_factory:
            loop.set_task_factory(task_factory)
        if sys.stderr is not stderr and isinstance(sys.stderr, _LiveStderrCapture):
            with suppress(Exception):
                sys.stderr.flush()
            sys.stderr = stderr


def prepare_workbench_size() -> None:
    """Don't let stale environment dimensions override the real TTY on frame zero."""
    with suppress(OSError, ValueError):
        if sys.stdout.isatty():
            size = os.get_terminal_size(sys.stdout.fileno())
            for key, value in (("LINES", size.lines), ("COLUMNS", size.columns)):
                if key in os.environ and os.environ[key] != str(value):
                    os.environ.pop(key)


def _print_exit_reply(response: str, settings: Settings) -> None:
    from fast_agent.ui.console import rich_print

    text = sanitize_display_text(response).strip("\n")
    if not text.strip():
        return
    rich_print(
        build_markdown_renderable(
            text,
            code_theme=settings.logger.code_theme,
            escape_xml=True,
            render_fences_with_syntax=settings.logger.render_fences_with_syntax,
            code_word_wrap=settings.logger.code_word_wrap,
        ),
        soft_wrap=True,
    )
    rich_print()


async def run_live_interactive(
    *,
    prompt_provider: Any,
    send_func: Callable[[Any, str], Awaitable[str]],
    quiet_send_func: Callable[[Any, str], Awaitable[str]] | None = None,
    default_agent: str,
    available_agents: list[str],
    plain: bool = False,
    default_prompt: str = "",
    session_manager: Any | None = None,
    harness_session: Any | None = None,
    live_mode: LiveUIMode = "fullscreen",
    settings: Settings | None = None,
) -> str:
    """Run an interactive live TUI session (fullscreen or scrollback)."""
    from fast_agent.human_input.elicitation_handler import use_live_elicitation_prompt

    screen = startup_screen.get()
    startup = screen.workbench if screen is not None and live_mode == "fullscreen" else None
    # Textual captures sys.stdout for the life of an already-mounted workbench.
    # Use the original TTY for control sequences and subsequent Ctrl+O switches.
    output = startup.stdout if startup is not None else sys.stdout
    if not plain and (
        unwrap_tty_stream(output) is None or os.environ.get("TERM", "").lower() == "dumb"
    ):
        raise ValueError("live interactive mode requires a non-dumb TTY stdout")

    if settings is None:
        settings = get_settings()
    tui_settings = settings.tui

    if startup is None:
        store = SessionActivityStore()
        reducer = ActivityReducer(
            store,
            tools_expand=tui_settings.tools_expand,
            reasoning_mode=tui_settings.reasoning,
        )
    else:
        store = startup.app.store
        reducer = startup.app.reducer
    store.world.herdr_terminal_id = os.environ.get("HC_TERMINAL_ID")
    live_display = LiveDisplay(store, reducer, config=settings)

    eff_sm = session_manager or (
        getattr(harness_session, "session_manager", None) if harness_session is not None else None
    )
    session_id, session_title = _current_session_meta(session_manager, harness_session)
    reducer.sync_world_from_provider(
        prompt_provider,
        default_agent,
        session_id=session_id,
        session_title=session_title,
        session_manager=eff_sm,
    )
    _drain_queued_startup_notices(reducer)
    for name in available_agents:
        agent, _ = _resolve_active_agent_and_llm(prompt_provider, name)
        _add_agent_startup_notices(reducer, agent, active=name == default_agent)

    saved_displays: dict[int, tuple[Any, Any, Any, Any]] = {}
    use_display_fn = getattr(prompt_provider, "use_display", None)
    has_use_display = callable(use_display_fn)

    def _resolve_bound_agent(target_agent: str) -> Any:
        if plain or has_use_display:
            agent, _ = _resolve_active_agent_and_llm(prompt_provider, target_agent)
            return agent
        return _rebind_agent_display(prompt_provider, target_agent, live_display, saved_displays)

    watermarks_by_session: dict[str, ReceiptWatermark] = {}

    async def _wrapped_send(raw_message: Any, target_agent: str) -> str:
        agent = _resolve_bound_agent(target_agent)
        usage_acc = agent_usage_accumulator(agent)
        turns_before = len(usage_acc.turns) if usage_acc is not None else 0
        sub_acc = getattr(agent, "subagent_usage_accumulator", None)
        sub_turns_before = len(sub_acc.turns) if sub_acc is not None else 0
        history = getattr(agent, "message_history", ()) or ()
        history_before = len(history)
        previous_message = history[-1] if history else None

        sid, stitle = _current_session_meta(session_manager, harness_session)
        previous_children = reducer.sync_world_from_provider(
            prompt_provider,
            target_agent,
            session_id=sid,
            session_title=stitle,
            session_manager=eff_sm,
        )
        if turns_before and eff_sm is not None:
            _receipt_watermark(watermarks_by_session, eff_sm.current_session, previous_children)
        aggregator = getattr(agent, "aggregator", None) if agent is not None else None
        # Keep the receipt's start offset fixed. Only the inspector advances per request.
        recorded = turns_before
        turn = store.active_turn

        def request_changed(capture: RequestTimingCapture | None) -> None:
            nonlocal recorded
            if turn is None or store.active_turn is not turn:
                return
            turn.active_request = capture
            if capture is None and usage_acc is not None and len(usage_acc.turns) > recorded:
                reducer.sync_context_usage(usage_acc)
                _record_turn_usage_hops(
                    reducer, agent, agent_name=target_agent, start_offset=recorded
                )
                recorded = len(usage_acc.turns)
            else:
                store.notify()

        res = ""
        try:
            with (
                use_interactive_task_detach(aggregator),
                observe_requests(getattr(agent, "llm", None), request_changed),
            ):
                res = await send_func(raw_message, target_agent)
        finally:
            agent_after = _resolve_bound_agent(target_agent)
            _record_turn_usage_hops(
                reducer,
                agent_after,
                agent_name=target_agent,
                start_offset=recorded,
            )
            sid2, stitle2 = _current_session_meta(session_manager, harness_session)
            hc_children = reducer.sync_world_from_provider(
                prompt_provider,
                target_agent,
                session_id=sid2,
                session_title=stitle2,
                session_manager=eff_sm,
            )
            try:
                _finalize_turn_telemetry(
                    reducer=reducer,
                    agent_after=agent_after,
                    hc_children=hc_children,
                    turns_before=turns_before,
                    sub_turns_before=sub_turns_before,
                    session_manager=eff_sm,
                    watermarks_by_session=watermarks_by_session,
                    previous_message=previous_message,
                )
            except Exception:
                logger.debug(
                    "Failed to finalize turn telemetry; falling back to hop rollup", exc_info=True
                )

        stop_reason, stop_detail = _inspect_last_stop_reason(agent, history_before)
        if stop_reason == LlmStopReason.CANCELLED.value:
            raise asyncio.CancelledError()
        if stop_reason in (LlmStopReason.ERROR.value, LlmStopReason.TIMEOUT.value):
            raise RuntimeError(stop_detail or f"Generation stopped ({stop_reason})")
        return res or ""

    controller = LiveSessionController(
        store=store,
        reducer=reducer,
        prompt_provider=prompt_provider,
        send_func=_wrapped_send,
        quiet_send_func=quiet_send_func,
        session_manager=session_manager,
        harness_session=harness_session,
        current_agent=default_agent,
        available_agents=available_agents,
    )

    if plain:
        from fast_agent.ui.live.plain import run_plain_input

        try:
            with progress_display.paused():
                return await run_plain_input(controller, default_prompt, settings)
        finally:
            if store.world.herdr_terminal_id:
                release_agent()

    final_exit_reason: str | None = None
    scrollback_reply_id: str | None = None
    with ExitStack() as stack:
        # Register display restoration before swapping any agent/LLM display so
        # startup failures always recover original displays.
        if has_use_display and use_display_fn is not None:
            stack.enter_context(use_display_fn(live_display))
        else:
            stack.callback(_restore_agent_displays, saved_displays)
            _attach_live_display_to_agents(prompt_provider, live_display, saved_displays)

        # Hydrate resumed session history if present on the target agent.
        initial_agent = _resolve_bound_agent(default_agent)
        if initial_agent is not None:
            history = getattr(initial_agent, "message_history", None)
            if isinstance(history, (list, tuple)) and history:
                reducer.hydrate_from_history(history, agent_name=default_agent)
            init_sid, init_stitle = _current_session_meta(session_manager, harness_session)
            reducer.sync_world_from_provider(
                prompt_provider,
                default_agent,
                session_id=init_sid,
                session_title=init_stitle,
                session_manager=eff_sm,
            )

        progress_display.stop()
        loop = asyncio.get_running_loop()

        observer_active = True

        def _deliver_subagent_progress(event: Any) -> None:
            if not observer_active:
                return
            reducer.upsert_subagent_progress(event)

        def _on_progress_event(event: Any) -> None:
            if not observer_active or getattr(event, "tool_event", None) != "subagent_monitor":
                return
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                _deliver_subagent_progress(event)
            else:
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(_deliver_subagent_progress, event)

        stack.enter_context(progress_display.observe(_on_progress_event))
        if startup is None:
            prepare_live_terminal(settings)
        else:
            startup.stop_capture()
        stack.enter_context(observe_stdio_startups(reducer.update_stdio_startup))
        stack.enter_context(use_tty_control_stream(output))
        stack.enter_context(
            capture_console_for_live(
                lambda line, is_err: reducer.add_notice("warning" if is_err else "info", line)
            )
        )
        live_owners = _collect_live_elicitation_owners(prompt_provider, initial_agent)
        stack.enter_context(
            use_live_elicitation_prompt(
                controller.handle_elicitation,
                owners=live_owners,
            )
        )
        stack.enter_context(
            use_live_oauth_callback_prompt(
                controller.handle_oauth_callback_prompt,
                owners=live_owners,
                push_process_global=True,
            )
        )
        stack.enter_context(
            use_tool_review_prompt(
                controller.handle_tool_review,
                owners=live_owners,
                push_process_global=True,
            )
        )
        controller.rebuild_plugin_keymap()
        wake_task: asyncio.Task[None] | None = None
        active_mode = live_mode
        if active_mode == "scrollback" and not supports_interactive_scrollback():
            reducer.add_notice("warning", "Scrollback requires a POSIX terminal. Using fullscreen.")
            active_mode = "fullscreen"
        pending_prompt = default_prompt
        handoff = HostHandoff(detail=tui_settings.detail)
        shared_stream_renderer = PrimaryStreamRenderer(
            output,
            glyph_mode=tui_settings.glyphs,
            disclosure=tui_settings.detail,
        )
        # Count once, after history hydration, not on redraws or view switches.
        # Don't use up the invitation if the startup header won't be visible.
        if (
            store.show_startup_screen
            and not pending_prompt.strip()
            and shared_stream_renderer.cols >= 48
        ):
            from fast_agent.cli.support_notice import record_live_start

            store.world.show_support_link = record_live_start(
                store.world.version, update_available=bool(store.world.latest_version)
            )

        from fast_agent.ui.prompt.completion_adapter import CompletionAdapter

        loop = asyncio.get_running_loop()
        shared_completion_adapter = CompletionAdapter(
            settings=settings,
            recent_models=lambda: store.recent_models,
            agents=controller.available_agents,
            current_agent=controller.current_agent,
            agent_provider=prompt_provider,
            no_home_mode=_resolve_no_home(prompt_provider),
            cwd=controller.resolve_active_cwd(),
            session_manager=session_manager,
            live_extra_commands=LIVE_EXTRA_COMMANDS,
            owner_loop=loop,
        )
        event_bus = AsyncEventBus.get()
        progress_listener_name = f"live-progress-{id(store):x}"
        event_bus.add_listener(
            progress_listener_name,
            LiveProgressBusListener(store=store, reducer=reducer),
        )
        usage_task = None
        if (
            eff_sm is not None
            and store.world.herdr_terminal_id
            and not _resolve_no_home(prompt_provider)
        ):
            from fast_agent.integrations.hc_usage import monitor_native_usage

            def worker_owner() -> tuple[Path, str] | None:
                session = eff_sm.current_session
                if session is None:
                    return None
                # A wake can target another agent, and Ctrl+G can change the selection mid-turn.
                turn = store.active_turn
                return session.directory, turn.agent_name if turn else controller.current_agent

            usage_task = asyncio.create_task(
                monitor_native_usage(
                    worker_owner, controller.sync_world, running=eff_sm.running_native_workers
                )
            )
        try:
            while True:
                shared_completion_adapter.update_context(
                    agents=controller.available_agents,
                    current_agent=controller.current_agent,
                    cwd=controller.resolve_active_cwd(),
                )
                if active_mode == "scrollback":
                    stream_handoff = await _run_stream_mode(
                        controller=controller,
                        default_prompt=pending_prompt,
                        initial_draft=handoff.draft,
                        initial_multiline=handoff.multiline,
                        initial_history=handoff.history,
                        adopted_turn_task=handoff.handoff_turn_task,
                        glyph_mode=tui_settings.glyphs,
                        detail=handoff.detail,
                        shared_renderer=shared_stream_renderer,
                        completion_adapter=shared_completion_adapter,
                        settings=settings,
                    )
                    pending_prompt = ""
                    handoff.handoff_turn_task = None
                    if stream_handoff.reason == "switch_to_workbench":
                        scrollback_reply_id = controller.last_response_turn_id
                        handoff = stream_handoff
                        active_mode = "fullscreen"
                        continue
                    final_exit_reason = (
                        str(stream_handoff.reason) if stream_handoff.reason else None
                    )
                    break
                else:
                    from fast_agent.ui.live.workbench_app import WorkbenchApp

                    first_p = pending_prompt if pending_prompt.strip() else ""
                    pending_prompt = ""
                    if startup is not None:
                        # History, display overrides, live prompts and the target agent
                        # are now bound. Only now may the first queued turn run.
                        app = startup.app
                        app.finish_startup(
                            controller=controller,
                            completion_adapter=shared_completion_adapter,
                            initial_prompt=first_p,
                        )
                        startup.adopt()
                        mounted_task = startup.task
                        startup = None
                    else:
                        mounted_task = None
                        prepare_workbench_size()
                        app = WorkbenchApp(
                            controller=controller,
                            allow_mode_switch=True,
                            initial_draft=handoff.draft,
                            initial_prompt=first_p,
                            initial_multiline=handoff.multiline,
                            initial_history=handoff.history,
                            adopted_turn_task=handoff.handoff_turn_task,
                            completion_adapter=shared_completion_adapter,
                            plugin_keymap=controller.plugin_keymap,
                            settings=settings,
                            **controller.build_shortcut_callbacks(),
                        )
                        app.disclosure = handoff.detail
                    handoff.handoff_turn_task = None

                    wake_task = asyncio.create_task(
                        background_wake_pump(
                            prompt_provider=prompt_provider,
                            reducer=reducer,
                            idle_cache_warming=controller.idle_cache_warming,
                            get_agent_name=lambda: controller.current_agent,
                            is_idle=lambda: (
                                app._ui_mounted
                                and app._app_context is not None
                                and not app._stopping
                                and not app.is_turn_active
                                and not app.is_suspended_for_shell
                                and store.active_elicitation is None
                                and app._open_sheet() is None
                            ),
                            dispatch_wake_payload=app.dispatch_wake_payload,
                        )
                    )

                    try:
                        wb_res = await (
                            mounted_task if mounted_task is not None else run_workbench(app)
                        )
                    finally:
                        wake_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await wake_task
                        wake_task = None

                    cur_task = asyncio.current_task()
                    if cur_task is not None and cur_task.cancelling() > 0:
                        raise asyncio.CancelledError

                    if wb_res is None and app.return_code:
                        # Textual swallowed an unhandled error; do not report it as a user exit.
                        raise RuntimeError(
                            "Live workbench exited after an internal error"
                        ) from getattr(app, "_exception", None)
                    if wb_res in ("switch_to_stream", "return_to_stream"):
                        controller.current_agent = app.current_agent
                        controller.available_agents = list(app.available_agents)
                        handoff = HostHandoff(
                            reason=str(wb_res),
                            draft=app.saved_draft,
                            multiline=app.multiline_mode,
                            history=list(app.saved_history),
                            agent=app.current_agent,
                            available_agents=list(app.available_agents),
                            detail=app.disclosure,
                            handoff_turn_task=app.handoff_turn_task,
                        )
                        active_mode = "scrollback"
                        continue
                    final_exit_reason = wb_res
                    break
        finally:
            observer_active = False
            if usage_task is not None:
                usage_task.cancel()
                with suppress(asyncio.CancelledError):
                    await usage_task
            with suppress(Exception):
                event_bus.remove_listener(progress_listener_name)
            if wake_task is not None and not wake_task.done():
                wake_task.cancel()
                with suppress(asyncio.CancelledError):
                    await wake_task
            controller.attach_view(None)
            progress_display.stop()
            release_agent()

    if final_exit_reason != "terminal_hangup":
        # The alternate screen is gone. Don't repeat a reply already in scrollback
        # or bring back text from a cleared or replaced transcript.
        reply_id = controller.last_response_turn_id
        if (
            active_mode == "fullscreen"
            and reply_id != scrollback_reply_id
            and settings.logger.show_chat
            and display_chat_enabled()
            and any(turn.turn_id == reply_id for turn in reversed(store.turns))
        ):
            _print_exit_reply(controller.last_response, settings)

        if final_exit_reason == "ctrl_d":
            exit_lead: str | None = "Ctrl+D received; "
        elif final_exit_reason == "ctrl_c":
            exit_lead = "Second Ctrl+C received; "
        elif (eff_sm is not None and eff_sm.current_session is not None) or store.world.session_id:
            exit_lead = ""
        else:
            exit_lead = None
        if exit_lead is not None:
            from fast_agent.ui.console import rich_print

            rich_print(
                format_session_exit_message(
                    session_manager=eff_sm,
                    lead=exit_lead,
                ),
                soft_wrap=True,
            )

    return controller.last_response


async def _run_stream_mode(
    *,
    controller: LiveSessionController,
    default_prompt: str,
    initial_draft: str = "",
    initial_multiline: bool = False,
    initial_history: Sequence[str] = (),
    adopted_turn_task: asyncio.Task[Any] | None = None,
    glyph_mode: Literal["auto", "unicode", "ascii"] = "auto",
    detail: DisclosureLevel,
    shared_renderer: PrimaryStreamRenderer | None = None,
    completion_adapter: Any | None = None,
    settings: Settings | None = None,
) -> HostHandoff:
    from fast_agent.ui.live.sheet_host import TextSheet, make_selection_sheet
    from fast_agent.ui.live.stream_session import StreamSession

    renderer = (
        shared_renderer
        if shared_renderer is not None
        else PrimaryStreamRenderer(
            sys.stdout,
            glyph_mode=glyph_mode,
            disclosure=detail,
        )
    )
    renderer.disclosure = detail
    stream_session: StreamSession | None = None

    async def _stream_prompt_text(
        prompt: str,
        default: str | None,
        allow_empty: bool,
    ) -> str | None:
        if stream_session is None:
            return None
        return await stream_session.run_sheet(
            TextSheet(prompt, default=default, allow_empty=allow_empty)
        )

    async def _stream_prompt_selection(
        prompt: str,
        options: Any,
        allow_cancel: bool,
        default: str | None,
    ) -> str | None:
        opts = [str(o) for o in options]
        if stream_session is None or not opts:
            return None
        return await stream_session.run_sheet(
            make_selection_sheet(
                prompt,
                opts,
                allow_cancel=allow_cancel,
                default=default,
            )
        )

    async def _stream_run_sheet(sheet: Any) -> Any:
        if stream_session is None:
            return None
        return await stream_session.run_sheet(sheet)

    async def _stream_run_interactive_shell(payload: Any) -> Any:
        if stream_session is None:
            return None
        return await stream_session.run_interactive_shell(payload)

    def _stream_terminal_interaction() -> AbstractContextManager[None]:
        if stream_session is None:
            raise TerminalInteractionUnavailable(
                "Scrollback terminal interaction requires an active session"
            )
        return stream_session.terminal_interaction()

    command_io = LiveCommandIO(
        live_mode="scrollback",
        settings=settings,
        store=controller.store,
        prompt_text_callback=_stream_prompt_text,
        prompt_selection_callback=_stream_prompt_selection,
        run_sheet_callback=_stream_run_sheet,
        open_mcp_config=controller.open_mcp_config,
        interactive_shell_callback=_stream_run_interactive_shell,
        terminal_interaction_callback=_stream_terminal_interaction,
        terminal_width_provider=lambda: max(40, renderer.cols),
        agent_name=controller.current_agent,
    )

    async def _handle_immediate_mid_turn_slash(raw_cmd: str) -> None:
        sess = stream_session
        assert sess is not None
        outcome = await controller.dispatch_mid_turn_slash(
            raw_cmd,
            command_io=command_io,
            is_turn_active_fn=lambda: sess.is_turn_active,
        )
        if outcome.requeue_text:
            sess.submit_or_enqueue(outcome.requeue_text)

    async def _submit_stream_turn(raw_text: Any) -> int:
        return await controller.execute_turn(
            raw_text,
            command_io=command_io,
            cancel_uncancels_task=False,
            is_turn_active=False,
        )

    shortcut_cbs = controller.build_shortcut_callbacks(
        on_agent_switched=lambda nxt: setattr(command_io, "agent_name", nxt),
    )
    _, init_llm = _resolve_active_agent_and_llm(
        controller.prompt_provider, controller.current_agent
    )

    stream_session = StreamSession(
        controller.store,
        reducer=controller.reducer,
        submit_turn=_submit_stream_turn,
        renderer=renderer,
        output_stream=sys.stdout,
        agent_completions=controller.available_agents,
        completion_adapter=completion_adapter,
        settings=settings,
        activate_model_provider=command_io.activate_model_provider,
        allow_mode_switch=True,
        initial_multiline=initial_multiline,
        initial_history=initial_history,
        immediate_slash_handler=_handle_immediate_mid_turn_slash,
        enable_clipboard_image_paste=_llm_supports_image_paste(init_llm),
        plugin_keymap=controller.plugin_keymap,
        harness_sheet_builder=partial(controller.build_harness_sheet, command_io),
        on_agent_changed=lambda nxt: setattr(command_io, "agent_name", nxt),
        **shortcut_cbs,
    )
    if initial_draft:
        stream_session.set_buffer(initial_draft)
    if adopted_turn_task is not None:
        stream_session.adopt_turn_task(adopted_turn_task)
    controller.attach_view(stream_session)

    wake_task = asyncio.create_task(
        background_wake_pump(
            prompt_provider=controller.prompt_provider,
            reducer=controller.reducer,
            idle_cache_warming=controller.idle_cache_warming,
            get_agent_name=lambda: controller.current_agent,
            is_idle=lambda: (
                stream_session._running
                and not stream_session._stopping
                and not stream_session._should_exit
                and not stream_session._tty_hung_up
                and not stream_session.is_turn_active
                and not stream_session._suspended_for_overlay
                and controller.store.active_elicitation is None
                and stream_session._active_sheet is None
            ),
            dispatch_wake_payload=stream_session.dispatch_wake_payload,
        )
    )
    exit_reason: str | None = None
    try:
        if default_prompt.strip():
            stream_session._start_turn(default_prompt)
        exit_reason = await stream_session.run()
    finally:
        wake_task.cancel()
        with suppress(asyncio.CancelledError):
            await wake_task

    return HostHandoff(
        reason=exit_reason,
        draft=stream_session.expanded_buffer,
        multiline=stream_session.multiline_mode,
        history=stream_session.history,
        agent=controller.current_agent,
        available_agents=list(controller.available_agents),
        detail=renderer.disclosure,
        handoff_turn_task=stream_session.handoff_turn_task,
    )
