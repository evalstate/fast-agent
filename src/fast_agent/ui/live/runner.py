"""Unified session coordinator wiring `AgentApp.interactive` to `--live` Workbench and Stream modes."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import ExitStack, suppress
from typing import TYPE_CHECKING, Any, Literal

from rich.text import Text

from fast_agent.config import get_settings
from fast_agent.core.logging.transport import AsyncEventBus
from fast_agent.human_input.elicitation_handler import use_live_elicitation_prompt
from fast_agent.human_input.tool_review_prompt import use_tool_review_prompt
from fast_agent.integrations.herdr_lifecycle import release_agent
from fast_agent.mcp.oauth_prompt import use_live_oauth_callback_prompt
from fast_agent.mcp.tasks_manager import use_interactive_task_detach
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui.console import capture_console_for_live, ensure_blocking_console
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
from fast_agent.ui.live.model import (
    ElicitationResponsePayload,
    ElicitationSheetRequest,
    SessionActivityStore,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.progress_display import progress_display
from fast_agent.ui.terminal_streams import (
    ensure_blocking_tty_outputs,
    unwrap_tty_stream,
    use_tty_control_stream,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from pathlib import Path

    from fast_agent.agents.agent_types import AgentType
    from fast_agent.ui.live.stream_session import StreamSession
    from fast_agent.ui.live.styles import DisclosureLevel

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


class _LiveTurnOutcomeError(RuntimeError):
    """Internal signal carrying an interactive turn error already surfaced to the reducer."""


def _drain_queued_startup_notices(reducer: ActivityReducer) -> None:
    """Move any queued CLI startup notices into calm 1-line lifecycle whispers."""
    try:
        from fast_agent.ui import enhanced_prompt
        from fast_agent.ui.prompt import input as prompt_input

        notices = list(getattr(prompt_input, "_startup_notices", ()) or ())
        if hasattr(prompt_input, "_startup_notices"):
            prompt_input._startup_notices.clear()
        if hasattr(enhanced_prompt, "_startup_notices"):
            enhanced_prompt._startup_notices.clear()
        for notice in notices:
            if isinstance(notice, Text):
                plain = notice.plain.strip()
            elif hasattr(notice, "text") and not isinstance(notice, str):
                title = str(getattr(notice, "title", "") or "").strip()
                if title.lower().startswith("last assistant"):
                    continue
                body = str(getattr(notice, "text", "") or "").strip()
                first_line = body.splitlines()[0].strip() if body else ""
                plain = (
                    f"{title}: {first_line}" if (title and first_line) else (first_line or title)
                )
            else:
                plain = Text.from_markup(str(notice)).plain.strip()
            if plain:
                reducer.add_notice("info", plain)
    except Exception:
        pass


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
    """Project `TurnUsage` provider telemetry from `usage_accumulator` into `RequestInferenceMetrics`."""
    if agent is None:
        return
    usage_acc = getattr(agent, "usage_accumulator", None)
    if usage_acc is None and getattr(agent, "llm", None) is not None:
        usage_acc = getattr(agent.llm, "usage_accumulator", None)
    turns = getattr(usage_acc, "turns", None)
    if not isinstance(turns, (list, tuple)) or len(turns) <= start_offset:
        return

    for turn_usage in turns[start_offset:]:
        prompt = getattr(turn_usage, "prompt", None)
        completion = getattr(turn_usage, "completion", None)
        timing = getattr(turn_usage, "timing", None)

        input_tokens = int(getattr(prompt, "total", 0) or 0)
        cached_tokens = int(getattr(prompt, "cache_read", 0) or 0)
        cache_write_tokens = int(getattr(prompt, "cache_write", 0) or 0)
        output_tokens = int(getattr(completion, "total", 0) or 0)
        reasoning_tokens = int(getattr(completion, "reasoning", 0) or 0)

        duration_ms = getattr(timing, "duration_ms", None) if timing is not None else None
        ttft_ms = getattr(timing, "ttft_ms", None) if timing is not None else None
        duration_s = float(duration_ms) / 1000.0 if duration_ms is not None else 0.0
        ttft_s = float(ttft_ms) / 1000.0 if ttft_ms is not None else None

        output_tok_per_s: float | None = None
        if output_tokens > 0 and duration_s > 0:
            gen_window = duration_s - (ttft_s or 0.0)
            if gen_window <= 0.02:
                gen_window = duration_s
            output_tok_per_s = output_tokens / gen_window

        provider_raw = getattr(turn_usage, "provider", "")
        provider = str(getattr(provider_raw, "value", provider_raw) or "")
        model = str(getattr(turn_usage, "model", "") or "")
        cost_usd = getattr(turn_usage, "cost_usd", None)
        service_tier = getattr(turn_usage, "service_tier", None)

        reducer.record_hop_metrics(
            agent_name=agent_name,
            provider=provider,
            model=model,
            duration_s=duration_s,
            ttft_s=ttft_s,
            output_tok_per_s=output_tok_per_s,
            input_tokens=input_tokens,
            cached_input_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            cost_usd=float(cost_usd) if cost_usd is not None else None,
            service_tier=str(service_tier) if service_tier else None,
        )


class _StreamFrontendView:
    """`LiveFrontendView` adapter backed by `StreamSession` and `PrimaryStreamRenderer`."""

    def __init__(
        self,
        renderer: PrimaryStreamRenderer,
        command_io: LiveCommandIO,
    ) -> None:
        self.renderer = renderer
        self.command_io = command_io
        self.session: StreamSession | None = None

    def bind(self, session: StreamSession) -> None:
        self.session = session

    def set_buffer(self, text: str) -> None:
        if self.session is not None:
            self.session.set_buffer(text)
            self.session._redraw(force=True)

    def get_buffer(self) -> str:
        return self.session.buffer if self.session is not None else ""

    def get_caret(self) -> int:
        return self.session.get_caret() if self.session is not None else 0

    def set_buffer_with_caret(self, text: str, caret: int | None = None) -> None:
        if self.session is not None:
            self.session.set_buffer_with_caret(text, caret)

    def push_undo(self) -> None:
        if self.session is not None:
            self.session._record_undo()

    def set_agents(
        self,
        agents: Sequence[str],
        *,
        current_agent: str | None = None,
        cwd: Path | None = None,
    ) -> None:
        if current_agent is not None:
            self.command_io.agent_name = current_agent
        if self.session is not None:
            self.session._agent_completions = list(agents)
            changed = self.session._completion_adapter.update_context(
                agents=list(agents),
                current_agent=current_agent,
                cwd=cwd,
            )
            if changed:
                self.session.invalidate_completions()

    def set_image_paste_enabled(self, enabled: bool) -> None:
        if self.session is not None:
            self.session._enable_clipboard_image_paste = enabled

    def set_disclosure(self, disclosure: DisclosureLevel) -> None:
        self.renderer.disclosure = disclosure
        if self.session is not None:
            self.session._redraw(force=True)

    def set_toast(self, message: str) -> None:
        if self.session is not None:
            self.session._flash_toast(message)
            self.session._redraw(force=True)

    def copy_latest_artifact(self) -> None:
        if self.session is not None:
            self.session._handle_copy_latest()

    def toggle_inspector(self) -> None:
        if self.session is not None:
            self.session._handle_toggle_inspector()

    def cancel_active_turn(self) -> bool:
        if self.session is None:
            return False
        return bool(self.session.cancel_active_turn())

    def request_exit(self) -> None:
        if self.session is not None:
            self.session._exit_reason = "command_exit"
            self.session._should_exit = True

    async def request_elicitation(
        self, request: ElicitationSheetRequest
    ) -> ElicitationResponsePayload:
        if self.session is None:
            return ElicitationResponsePayload(action="cancel", data=None)
        return await self.session.request_elicitation(request)

    async def run_sheet(
        self,
        sheet: Any,
        *,
        on_receipt: Callable[[str], None] | None = None,
        kind: Literal["user", "blocking"] = "user",
    ) -> Any:
        if self.session is None:
            return None
        return await self.session.run_sheet(sheet, on_receipt=on_receipt, kind=kind)

    def open_external_url(self, url: str) -> bool:
        if self.session is None:
            return False
        return self.session.open_external_url(url)

    def copy_text(self, text: str) -> bool:
        if self.session is None:
            return False
        return self.session.copy_text(text)

    async def edit_text_externally(
        self, text: str, cursor: int | None = None
    ) -> tuple[str, int] | None:
        if self.session is None:
            return None
        return await self.session.edit_text_externally(text, cursor=cursor)

    def set_plugin_keymap(self, keymap: Any) -> None:
        if self.session is not None:
            self.session.set_plugin_keymap(keymap)


async def run_live_interactive(
    *,
    prompt_provider: Any,
    send_func: Callable[[Any, str], Awaitable[str]],
    quiet_send_func: Callable[[Any, str], Awaitable[str]] | None = None,
    default_agent: str,
    available_agents: list[str],
    agent_types: Mapping[str, AgentType] | None = None,
    pinned_agent: str | None = None,
    default_prompt: str = "",
    session_manager: Any | None = None,
    harness_session: Any | None = None,
    live_mode: Literal["workbench", "stream"] = "stream",
) -> str:
    """Run an interactive `--live` TUI session (`workbench` or `stream`)."""
    del agent_types, pinned_agent

    if unwrap_tty_stream(sys.stdout) is None or os.environ.get("TERM", "").lower() == "dumb":
        raise ValueError("live interactive mode requires a non-dumb TTY stdout")

    settings = get_settings()
    tui_settings = settings.tui

    store = SessionActivityStore()
    store.world.herdr_terminal_id = os.environ.get("HC_TERMINAL_ID")
    reducer = ActivityReducer(
        store,
        tools_expand=tui_settings.tools_expand,
        reasoning_mode=tui_settings.reasoning,
    )
    live_display = LiveDisplay(store, reducer, config=settings)

    session_id, session_title = _current_session_meta(session_manager, harness_session)
    reducer.sync_world_from_provider(
        prompt_provider,
        default_agent,
        session_id=session_id,
        session_title=session_title,
    )
    _drain_queued_startup_notices(reducer)

    saved_displays: dict[int, tuple[Any, Any, Any, Any]] = {}
    use_display_fn = getattr(prompt_provider, "use_display", None)
    has_use_display = callable(use_display_fn)

    def _resolve_bound_agent(target_agent: str) -> Any:
        if has_use_display:
            agent, _ = _resolve_active_agent_and_llm(prompt_provider, target_agent)
            return agent
        return _rebind_agent_display(prompt_provider, target_agent, live_display, saved_displays)

    async def _wrapped_send(raw_message: Any, target_agent: str) -> str:
        agent = _resolve_bound_agent(target_agent)
        usage_acc = getattr(agent, "usage_accumulator", None) if agent is not None else None
        if usage_acc is None and agent is not None and getattr(agent, "llm", None) is not None:
            usage_acc = getattr(agent.llm, "usage_accumulator", None)
        turns_before = len(getattr(usage_acc, "turns", ()) or ())
        history_before = (
            len(getattr(agent, "message_history", ()) or ()) if agent is not None else 0
        )

        sid, stitle = _current_session_meta(session_manager, harness_session)
        reducer.sync_world_from_provider(
            prompt_provider,
            target_agent,
            session_id=sid,
            session_title=stitle,
        )
        aggregator = getattr(agent, "aggregator", None) if agent is not None else None
        res = ""
        try:
            with use_interactive_task_detach(aggregator):
                res = await send_func(raw_message, target_agent)
        finally:
            agent_after = _resolve_bound_agent(target_agent)
            _record_turn_usage_hops(
                reducer,
                agent_after,
                agent_name=target_agent,
                start_offset=turns_before,
            )
            sid2, stitle2 = _current_session_meta(session_manager, harness_session)
            reducer.sync_world_from_provider(
                prompt_provider,
                target_agent,
                session_id=sid2,
                session_title=stitle2,
            )

        stop_reason, stop_detail = _inspect_last_stop_reason(agent, history_before)
        if stop_reason == LlmStopReason.CANCELLED.value:
            raise asyncio.CancelledError()
        if stop_reason in (LlmStopReason.ERROR.value, LlmStopReason.TIMEOUT.value):
            raise _LiveTurnOutcomeError(stop_detail or f"Generation stopped ({stop_reason})")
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

    final_exit_reason: str | None = None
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
        ensure_blocking_tty_outputs()
        ensure_blocking_console()
        # Pre-warm terminal graphics capabilities (Kitty TGP / Sixel / cell size) BEFORE
        # StreamSession or WorkbenchApp takes ownership of stdin so probe replies never
        # race the live input reader or leak into the composer.
        with suppress(Exception):
            from fast_agent.ui.terminal_images.probe import prepare_terminal_image_probe
            from fast_agent.ui.terminal_images.renderer import _active_terminal_image_settings

            if _active_terminal_image_settings(settings) is not None:
                prepare_terminal_image_probe()

        stack.enter_context(use_tty_control_stream(sys.stdout))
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
        active_mode: Literal["workbench", "stream"] = (
            "stream" if live_mode == "stream" else "workbench"
        )
        pending_prompt = default_prompt
        carry_draft = ""
        carry_multiline = False
        carry_history: list[str] = []
        carry_detail: DisclosureLevel = tui_settings.detail
        carry_turn_task: asyncio.Task[Any] | None = None
        shared_stream_renderer = PrimaryStreamRenderer(
            sys.stdout,
            glyph_mode=tui_settings.glyphs,
            disclosure=tui_settings.detail,
        )
        from fast_agent.ui.prompt.completion_adapter import CompletionAdapter

        loop = asyncio.get_running_loop()
        shared_completion_adapter = CompletionAdapter(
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
        try:
            while True:
                shared_completion_adapter.update_context(
                    agents=controller.available_agents,
                    current_agent=controller.current_agent,
                    cwd=controller.resolve_active_cwd(),
                )
                if active_mode == "stream":
                    stream_res = await _run_stream_mode(
                        controller=controller,
                        default_prompt=pending_prompt,
                        initial_draft=carry_draft,
                        initial_multiline=carry_multiline,
                        initial_history=carry_history,
                        adopted_turn_task=carry_turn_task,
                        glyph_mode=tui_settings.glyphs,
                        detail=carry_detail,
                        shared_renderer=shared_stream_renderer,
                        completion_adapter=shared_completion_adapter,
                    )
                    pending_prompt = ""
                    carry_turn_task = None
                    if stream_res.get("reason") == "switch_to_workbench":
                        carry_draft = str(stream_res.get("draft", ""))
                        carry_multiline = bool(stream_res.get("multiline", False))
                        carry_history = list(stream_res.get("history", ()))
                        carry_detail = stream_res.get("detail", carry_detail)
                        carry_turn_task = stream_res.get("handoff_turn_task")
                        active_mode = "workbench"
                        continue
                    raw_reason = stream_res.get("reason")
                    final_exit_reason = str(raw_reason) if raw_reason else None
                    break
                else:
                    from fast_agent.ui.live.stream_session import _LiveStderrCapture
                    from fast_agent.ui.live.workbench_app import WorkbenchApp

                    # Prevent stale $LINES/$COLUMNS from lying to shutil.get_terminal_size() on Frame 0!
                    with suppress(OSError, ValueError):
                        if sys.stdout.isatty():
                            real_sz = os.get_terminal_size(sys.stdout.fileno())
                            if "LINES" in os.environ and os.environ.get("LINES") != str(
                                real_sz.lines
                            ):
                                os.environ.pop("LINES", None)
                            if "COLUMNS" in os.environ and os.environ.get("COLUMNS") != str(
                                real_sz.columns
                            ):
                                os.environ.pop("COLUMNS", None)

                    wb_shortcuts = controller.build_shortcut_callbacks()
                    app = WorkbenchApp(
                        controller=controller,
                        allow_mode_switch=True,
                        initial_draft=carry_draft,
                        initial_multiline=carry_multiline,
                        initial_history=carry_history,
                        adopted_turn_task=carry_turn_task,
                        completion_adapter=shared_completion_adapter,
                        plugin_keymap=controller.plugin_keymap,
                        **wb_shortcuts,
                    )
                    carry_turn_task = None
                    app.disclosure = carry_detail

                    wake_task = asyncio.create_task(
                        background_wake_pump(
                            prompt_provider=prompt_provider,
                            reducer=reducer,
                            get_agent_name=lambda: controller.current_agent,
                            is_idle=lambda: (
                                not app.is_turn_active
                                and not app.is_suspended_for_shell
                                and store.active_elicitation is None
                            ),
                            dispatch_wake_payload=app.dispatch_wake_payload,
                        )
                    )
                    if pending_prompt.strip():
                        first_p = pending_prompt
                        pending_prompt = ""
                        app.call_after_refresh(lambda p=first_p: app._enqueue_or_run(p))

                    saved_wb_stderr: Any = None
                    if hasattr(sys.stderr, "isatty") and not isinstance(
                        sys.stderr, _LiveStderrCapture
                    ):
                        with suppress(Exception):
                            if sys.stderr.isatty():
                                saved_wb_stderr = sys.stderr

                                def _route_wb_stderr(msg: str) -> None:
                                    if loop.is_running():
                                        loop.call_soon_threadsafe(reducer.add_notice, "info", msg)

                                sys.stderr = _LiveStderrCapture(saved_wb_stderr, _route_wb_stderr)
                    try:
                        wb_res = await app.run_async()
                    finally:
                        if saved_wb_stderr is not None:
                            with suppress(Exception):
                                sys.stderr.flush()
                            sys.stderr = saved_wb_stderr
                        wake_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await wake_task
                        wake_task = None

                    if wb_res in ("switch_to_stream", "return_to_stream"):
                        carry_draft = app.saved_draft
                        carry_multiline = app.multiline_mode
                        carry_history = list(app.saved_history)
                        controller.current_agent = app.current_agent
                        controller.available_agents = list(app.available_agents)
                        carry_detail = app.disclosure
                        carry_turn_task = app.handoff_turn_task
                        active_mode = "stream"
                        continue
                    final_exit_reason = wb_res
                    break
        finally:
            observer_active = False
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
        resolved_sid, _ = _current_session_meta(session_manager, harness_session)
        if not resolved_sid:
            resolved_sid = store.world.session_id or None
        if final_exit_reason == "ctrl_d":
            exit_lead: str | None = "Ctrl+D received; "
        elif final_exit_reason == "ctrl_c":
            exit_lead = "Second Ctrl+C received; "
        elif resolved_sid:
            exit_lead = ""
        else:
            exit_lead = None
        if exit_lead is not None:
            from fast_agent.ui.console import rich_print
            from fast_agent.ui.interactive_prompt import format_session_exit_message

            rich_print(
                format_session_exit_message(
                    session_manager=session_manager,
                    session_id=resolved_sid,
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
) -> dict[str, Any]:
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

    async def _stream_prompt_text(
        prompt: str,
        default: str | None,
        allow_empty: bool,
    ) -> str | None:
        if stream_view.session is None:
            return None
        return await stream_view.session.run_sheet(
            TextSheet(prompt, default=default, allow_empty=allow_empty)
        )

    async def _stream_prompt_selection(
        prompt: str,
        options: Any,
        allow_cancel: bool,
        default: str | None,
    ) -> str | None:
        opts = [str(o) for o in options]
        if stream_view.session is None or not opts:
            return None
        return await stream_view.session.run_sheet(
            make_selection_sheet(
                prompt,
                opts,
                allow_cancel=allow_cancel,
                default=default,
            )
        )

    async def _stream_run_sheet(sheet: Any) -> Any:
        if stream_view.session is None:
            return None
        return await stream_view.session.run_sheet(sheet)

    async def _stream_run_interactive_shell(payload: Any) -> Any:
        if stream_view.session is None:
            return None
        return await stream_view.session.run_interactive_shell(payload)

    command_io = LiveCommandIO(
        store=controller.store,
        prompt_text_callback=_stream_prompt_text,
        prompt_selection_callback=_stream_prompt_selection,
        run_sheet_callback=_stream_run_sheet,
        interactive_shell_callback=_stream_run_interactive_shell,
        terminal_width_provider=lambda: max(40, renderer.cols),
        agent_name=controller.current_agent,
    )
    stream_view = _StreamFrontendView(renderer=renderer, command_io=command_io)

    async def _handle_immediate_mid_turn_slash(raw_cmd: str) -> None:
        outcome = await controller.dispatch_mid_turn_slash(
            raw_cmd,
            mode="stream",
            command_io=command_io,
            is_turn_active_fn=lambda: stream_session.is_turn_active,
        )
        if outcome.requeue_text:
            stream_session.submit_or_enqueue(outcome.requeue_text)

    async def _submit_stream_turn(raw_text: Any) -> int:
        return await controller.execute_turn(
            raw_text,
            mode="stream",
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
        allow_mode_switch=True,
        initial_multiline=initial_multiline,
        initial_history=initial_history,
        immediate_slash_handler=_handle_immediate_mid_turn_slash,
        enable_clipboard_image_paste=_llm_supports_image_paste(init_llm),
        plugin_keymap=controller.plugin_keymap,
        **shortcut_cbs,
    )
    if initial_draft:
        stream_session.set_buffer(initial_draft)
    if adopted_turn_task is not None:
        stream_session.adopt_turn_task(adopted_turn_task)
    stream_view.bind(stream_session)
    controller.attach_view(stream_view)

    wake_task = asyncio.create_task(
        background_wake_pump(
            prompt_provider=controller.prompt_provider,
            reducer=controller.reducer,
            get_agent_name=lambda: controller.current_agent,
            is_idle=lambda: (
                not stream_session.is_turn_active
                and not stream_session._suspended_for_overlay
                and controller.store.active_elicitation is None
            ),
            dispatch_wake_payload=lambda payload: stream_session._start_turn(payload),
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

    return {
        "reason": exit_reason,
        "draft": stream_session.buffer,
        "multiline": stream_session.multiline_mode,
        "history": stream_session.history,
        "agent": controller.current_agent,
        "available_agents": list(controller.available_agents),
        "detail": renderer.disclosure,
        "handoff_turn_task": stream_session.handoff_turn_task,
    }
