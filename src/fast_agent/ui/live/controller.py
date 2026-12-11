"""Shared live-session controller, background pumps, and frontend view protocol.

Both ``runner.py`` (Stream mode) and ``workbench_app.py`` (Workbench mode) depend on this
module without importing each other.
"""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from contextlib import nullcontext, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, runtime_checkable

from fast_agent.core.agent_app import InteractiveTurnFailure
from fast_agent.core.queued_input import queued_input_source
from fast_agent.human_input.tool_review_prompt import (
    ToolReviewDecision,
    ToolReviewOutcome,
    ToolReviewRequest,
    ToolReviewSessionRules,
    run_with_session_rules,
)
from fast_agent.interfaces import BackgroundWakeCapable
from fast_agent.ui.live.command_io import (
    LiveCommandIO,
    LiveSlashOutcome,
    dispatch_live_slash_command,
    format_elicitation_result,
    is_leading_file_mention,
    parse_elicitation_schema,
)
from fast_agent.ui.live.display_adapter import record_message_images
from fast_agent.ui.live.model import (
    ElicitationResponsePayload,
    ElicitationSheetRequest,
    LivePhase,
    QueuedInputMessage,
    SessionActivityStore,
)
from fast_agent.ui.live.plugin_keymap import PluginKeymap, build_plugin_keymap
from fast_agent.ui.live.reducer import _resolve_provider_agent
from fast_agent.ui.prompt.attachment_tokens import append_attachment_tokens

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from fast_agent.human_input.types import HumanInputRequest
    from fast_agent.mcp.oauth_prompt import OAuthCallbackPromptRequest
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.styles import DisclosureLevel


class ShortcutCallbacks(TypedDict):
    """Typed shortcut callback mapping passed into both StreamSession and WorkbenchApp."""

    on_cycle_service_tier: Callable[[], str | None]
    on_cycle_agent_mode: Callable[[], str | None]
    on_cycle_reasoning: Callable[[], str | None]
    on_cycle_verbosity: Callable[[], str | None]
    on_cycle_web_search: Callable[[], str | None]
    on_cycle_web_fetch: Callable[[], str | None]


@runtime_checkable
class LiveFrontendView(Protocol):
    """Public UI seam implemented by Stream and Workbench frontends for ``LiveSessionController``."""

    def set_buffer(self, text: str) -> None: ...
    def get_buffer(self) -> str: ...
    def get_caret(self) -> int: ...
    def set_buffer_with_caret(self, text: str, caret: int | None = None) -> None: ...
    def set_agents(
        self,
        agents: Sequence[str],
        *,
        current_agent: str | None = None,
        cwd: Path | None = None,
    ) -> None: ...
    def set_image_paste_enabled(self, enabled: bool) -> None: ...
    def set_disclosure(self, disclosure: DisclosureLevel) -> None: ...
    def set_toast(self, message: str) -> None: ...
    def copy_latest_artifact(self) -> None: ...
    def toggle_inspector(self) -> None: ...
    def cancel_active_turn(self) -> bool: ...
    def request_exit(self) -> None: ...
    async def request_elicitation(
        self, request: ElicitationSheetRequest
    ) -> ElicitationResponsePayload: ...
    async def run_sheet(
        self,
        sheet: Any,
        *,
        on_receipt: Callable[[str], None] | None = None,
        kind: Literal["user", "blocking"] = "user",
    ) -> Any: ...
    def open_external_url(self, url: str) -> bool: ...
    def copy_text(self, text: str) -> bool: ...
    async def edit_text_externally(
        self,
        text: str,
        cursor: int | None = None,
    ) -> tuple[str, int] | None: ...
    def set_plugin_keymap(self, keymap: PluginKeymap) -> None: ...


def _current_session_meta(
    session_manager: Any | None,
    harness_session: Any | None = None,
) -> tuple[str | None, str | None]:
    if session_manager is not None:
        cur = getattr(session_manager, "current_session", None)
        if cur is not None:
            info = getattr(cur, "info", None)
            sid = getattr(info, "name", None)
            meta = getattr(info, "metadata", None) or {}
            title = meta.get("title") if isinstance(meta, dict) else None
            return (str(sid) if sid else None, str(title) if title else None)
    if harness_session is not None:
        hm = getattr(harness_session, "session_manager", None)
        if hm is not None:
            return _current_session_meta(hm, None)
        hid = getattr(harness_session, "id", None)
        return (str(hid) if hid else None, None)
    return None, None


def _inspect_last_stop_reason(agent: Any, history_len_before: int) -> tuple[str | None, str | None]:
    if agent is None:
        return None, None
    history = getattr(agent, "message_history", None)
    if not isinstance(history, (list, tuple)) or len(history) <= history_len_before:
        return None, None
    for msg in reversed(history[history_len_before:]):
        role = str(getattr(msg, "role", ""))
        if role == "assistant":
            stop_raw = getattr(msg, "stop_reason", None)
            stop_val = str(getattr(stop_raw, "value", stop_raw) or "") or None
            text_fn = getattr(msg, "last_text", None)
            detail = text_fn() if callable(text_fn) else None
            return stop_val, str(detail) if detail else None
    return None, None


def _resolve_active_agent_and_llm(prompt_provider: Any, agent_name: str) -> tuple[Any, Any]:
    agent: Any = None
    with suppress(Exception):
        getter = getattr(prompt_provider, "_agent", None)
        if callable(getter):
            agent = getter(agent_name)
        else:
            agents_map = getattr(prompt_provider, "agents", None)
            if isinstance(agents_map, dict):
                agent = agents_map.get(agent_name)
    llm = getattr(agent, "llm", None) if agent is not None else None
    return agent, llm


def _llm_supports_image_paste(llm: Any) -> bool:
    if llm is None:
        return False
    model_info = getattr(llm, "model_info", None)
    if model_info is None:
        return False
    if bool(getattr(model_info, "supports_vision", False)):
        return True
    tdv = getattr(model_info, "tdv_flags", None)
    return bool(isinstance(tdv, tuple) and len(tdv) == 3 and tdv[2])


def supports_live_image_paste(prompt_provider: Any | None, agent_name: str) -> bool:
    """Return whether the active agent's LLM supports vision/image attachments."""
    if prompt_provider is None:
        return True
    _, llm = _resolve_active_agent_and_llm(prompt_provider, agent_name)
    if llm is None and getattr(prompt_provider, "_agent", None) is None:
        return True
    return _llm_supports_image_paste(llm)


async def resolve_live_turn_input(
    raw_text: str,
    *,
    prompt_provider: Any | None,
    agent_name: str,
) -> tuple[Any, str, list[str], list[str]]:
    """Resolve inline ``^file:``, ``^url:``, and MCP resource mentions for a live turn.

    Returns ``(send_payload, display_text, attachment_labels, warnings)``.
    """
    from pathlib import Path
    from urllib.parse import urlparse

    from fast_agent.integrations.hc_children import is_hc_message
    from fast_agent.ptc.mentions import TOOL_MENTION_SERVER
    from fast_agent.ui.prompt.attachment_tokens import FILE_MENTION_SERVER, URL_MENTION_SERVER
    from fast_agent.ui.prompt.resource_mentions import (
        build_prompt_with_resources,
        parse_mentions,
        resolve_mentions,
    )

    if is_hc_message(raw_text):
        return raw_text, raw_text, [], []

    cwd: Path | None = None
    if prompt_provider is not None:
        with suppress(Exception):
            from fast_agent.ui.prompt.input import resolve_shell_working_dir

            cwd = resolve_shell_working_dir(agent_name=agent_name, agent_provider=prompt_provider)
    if cwd is None:
        with suppress(OSError):
            cwd = Path.cwd()

    parsed = parse_mentions(raw_text, cwd=cwd)
    warnings = list(parsed.warnings)
    if not parsed.mentions:
        return raw_text, raw_text, [], warnings

    agent_for_mentions: Any = None
    if prompt_provider is not None and hasattr(prompt_provider, "_agent"):
        agent_for_mentions = prompt_provider._agent(agent_name)

    resolved = await resolve_mentions(agent_for_mentions, parsed)
    payload = build_prompt_with_resources(raw_text, resolved)

    labels: list[str] = []
    for mention in resolved.mentions:
        if mention.server_name == TOOL_MENTION_SERVER:
            continue
        if mention.server_name == FILE_MENTION_SERVER:
            fname = Path(mention.resource_uri).name
            label = (
                "clipboard.png"
                if fname.startswith("fast-agent-clipboard-")
                else (fname or mention.resource_uri)
            )
            labels.append(label)
        elif mention.server_name == URL_MENTION_SERVER:
            fname = Path(urlparse(mention.resource_uri).path).name
            labels.append(fname or mention.resource_uri[:40])
        else:
            labels.append(f"{mention.server_name}:{mention.resource_uri}")

    display_text = resolved.cleaned_text.strip() or ("" if labels else raw_text)
    return payload, display_text, labels, warnings


def build_live_shortcut_callbacks(
    *,
    prompt_provider: Any,
    reducer: ActivityReducer,
    get_agent_name: Callable[[], str],
    set_agent_name: Callable[[str], None] | None = None,
    available_agents: list[str] | None = None,
    session_manager: Any | None = None,
    harness_session: Any | None = None,
) -> ShortcutCallbacks:
    """Build classic fast-agent model/session shortcut callbacks synced to ``store.world``."""

    def _sync() -> None:
        sid, stitle = _current_session_meta(session_manager, harness_session)
        eff_sm = session_manager or (
            getattr(harness_session, "session_manager", None)
            if harness_session is not None
            else None
        )
        reducer.sync_world_from_provider(
            prompt_provider,
            get_agent_name(),
            session_id=sid,
            session_title=stitle,
            session_manager=eff_sm,
        )

    def on_cycle_service_tier() -> str | None:
        from fast_agent.commands.model_capabilities import (
            available_service_tier_values,
            resolve_service_tier,
            resolve_service_tier_supported,
            set_service_tier,
        )
        from fast_agent.ui.prompt.status_bar.service_tier import cycle_service_tier

        _, llm = _resolve_active_agent_and_llm(prompt_provider, get_agent_name())
        if llm is None or not resolve_service_tier_supported(llm):
            return "service tier not supported"
        next_tier = cycle_service_tier(
            resolve_service_tier(llm),
            allowed_tiers=available_service_tier_values(llm),
        )
        with suppress(ValueError):
            set_service_tier(llm, next_tier)
        _sync()
        return f"service tier: {next_tier or 'standard'}"

    def on_cycle_agent_mode() -> str | None:
        from fast_agent.core.agent_capabilities import cycle_agent_capability_mode
        from fast_agent.core.exceptions import AgentConfigError

        agent, _ = _resolve_active_agent_and_llm(prompt_provider, get_agent_name())
        if agent is not None:
            try:
                mode = cycle_agent_capability_mode(agent)
                _sync()
                return f"mode: {getattr(mode, 'value', mode)}"
            except AgentConfigError:
                pass
            except Exception:
                pass
        agents = list(available_agents or reducer.store.world.available_agents)
        if len(agents) > 1 and set_agent_name is not None:
            cur = get_agent_name()
            idx = (agents.index(cur) + 1) % len(agents) if cur in agents else 0
            nxt = agents[idx]
            set_agent_name(nxt)
            _sync()
            return f"agent: {nxt}"
        return None

    def on_cycle_reasoning() -> str | None:
        from fast_agent.commands.model_capabilities import (
            resolve_reasoning_effort,
            resolve_reasoning_effort_spec,
            set_reasoning_effort,
        )
        from fast_agent.ui.model_shortcuts import cycle_reasoning_setting

        _, llm = _resolve_active_agent_and_llm(prompt_provider, get_agent_name())
        if llm is None:
            return None
        next_setting = cycle_reasoning_setting(
            resolve_reasoning_effort(llm),
            resolve_reasoning_effort_spec(llm),
        )
        if next_setting is None:
            return "reasoning not configurable"
        with suppress(ValueError):
            set_reasoning_effort(llm, next_setting)
        _sync()
        label = reducer.store.world.reasoning_effort or "default"
        return f"reasoning: {'adaptive' if label == 'auto' else label}"

    def on_cycle_verbosity() -> str | None:
        from fast_agent.commands.model_capabilities import (
            resolve_text_verbosity,
            resolve_text_verbosity_spec,
            set_text_verbosity,
        )
        from fast_agent.ui.model_shortcuts import cycle_text_verbosity

        _, llm = _resolve_active_agent_and_llm(prompt_provider, get_agent_name())
        if llm is None:
            return None
        next_val = cycle_text_verbosity(
            resolve_text_verbosity(llm),
            resolve_text_verbosity_spec(llm),
        )
        if next_val is None:
            return "verbosity not configurable"
        with suppress(ValueError):
            set_text_verbosity(llm, next_val)
        _sync()
        return f"verbosity: {reducer.store.world.text_verbosity or 'medium'}"

    def on_cycle_web_search() -> str | None:
        from fast_agent.ui.model_binary_toggles import (
            WEB_SEARCH_TOGGLE,
            cycle_model_binary_toggle,
        )

        _, llm = _resolve_active_agent_and_llm(prompt_provider, get_agent_name())
        if llm is None or not WEB_SEARCH_TOGGLE.resolve_supported(llm):
            return "web search not supported"
        cycle_model_binary_toggle(llm, WEB_SEARCH_TOGGLE)
        _sync()
        return f"web search: {'on' if reducer.store.world.web_search_enabled else 'off'}"

    def on_cycle_web_fetch() -> str | None:
        from fast_agent.ui.model_binary_toggles import (
            WEB_FETCH_TOGGLE,
            cycle_model_binary_toggle,
        )

        _, llm = _resolve_active_agent_and_llm(prompt_provider, get_agent_name())
        if llm is None or not WEB_FETCH_TOGGLE.resolve_supported(llm):
            return "web fetch not supported"
        cycle_model_binary_toggle(llm, WEB_FETCH_TOGGLE)
        _sync()
        return f"web fetch: {'on' if reducer.store.world.web_fetch_enabled else 'off'}"

    return {
        "on_cycle_service_tier": on_cycle_service_tier,
        "on_cycle_agent_mode": on_cycle_agent_mode,
        "on_cycle_reasoning": on_cycle_reasoning,
        "on_cycle_verbosity": on_cycle_verbosity,
        "on_cycle_web_search": on_cycle_web_search,
        "on_cycle_web_fetch": on_cycle_web_fetch,
    }


def _format_external_wake_summary(
    resuming: Sequence[Any],
    ev_waits: Sequence[str],
    task_waits: Sequence[str],
    ev_paused: bool,
) -> str | None:
    parts: list[str] = []
    if resuming:
        shown = [str(getattr(c, "name", None) or getattr(c, "address", "")) for c in resuming[:2]]
        child_str = ", ".join(s for s in shown if s)
        if len(resuming) > 2:
            child_str = f"{child_str} +{len(resuming) - 2}" if child_str else f"+{len(resuming)}"
        if child_str:
            parts.append(child_str)
    if ev_waits and not ev_paused:
        parts.append(f"{len(ev_waits)} ev")
    if task_waits and not ev_paused:
        n_tasks = len(task_waits)
        parts.append(f"{n_tasks} task" if n_tasks == 1 else f"{n_tasks} tasks")
    return " · ".join(parts) if parts else None


def _project_external_wake(
    reducer: ActivityReducer,
    active: bool,
    summary: str | None,
    *,
    count: int = 0,
    since: float | None = None,
) -> None:
    world: Any = reducer.store.world
    is_active = bool(active)
    clean_summary = summary or ""
    prev_active = bool(getattr(world, "external_wake_active", False))
    prev_summary = getattr(world, "external_wake_summary", "")
    prev_count = int(getattr(world, "external_wake_count", 0))
    prev_since = getattr(world, "external_wake_since", None)

    resolved_count = max(0, int(count)) if is_active else 0
    if not is_active:
        resolved_since: float | None = None
    elif since is not None:
        resolved_since = since
    elif prev_active and prev_since is not None:
        resolved_since = prev_since
    else:
        resolved_since = time.monotonic()

    extra_changed = False
    if hasattr(world, "external_wake_count") and prev_count != resolved_count:
        world.external_wake_count = resolved_count
        extra_changed = True
    if hasattr(world, "external_wake_since") and prev_since != resolved_since:
        world.external_wake_since = resolved_since
        extra_changed = True

    set_wake = getattr(reducer, "set_external_wake", None)
    if callable(set_wake):
        before_active = bool(getattr(world, "external_wake_active", False))
        before_summary = getattr(world, "external_wake_summary", "")
        set_wake(is_active, clean_summary)
        after_active = bool(getattr(world, "external_wake_active", False))
        after_summary = getattr(world, "external_wake_summary", "")
        if extra_changed and before_active == after_active and before_summary == after_summary:
            reducer.store.notify()
        return

    if hasattr(world, "external_wake_active"):
        base_changed = prev_active != is_active or prev_summary != clean_summary
        if base_changed:
            world.external_wake_active = is_active
            if hasattr(world, "external_wake_summary"):
                world.external_wake_summary = clean_summary
        if base_changed or extra_changed:
            reducer.store.notify()


async def idle_cache_and_wake_status_pump(
    *,
    prompt_provider: Any,
    reducer: ActivityReducer,
    get_agent_name: Callable[[], str],
    is_idle: Callable[[], bool],
) -> None:
    """Keep prompt cache warmth, OSC 7501 attachments, and external-wake status fresh while idle."""
    from fast_agent.core.cache_warmer import format_status_summary
    from fast_agent.integrations.hc_children import (
        HcAttachments,
        active_background_waits,
        current_hc_attachments,
        hc_terminal_id,
        hc_waiting_since,
        refresh_hc_attachments,
    )
    from fast_agent.integrations.hc_children import (
        format_status_summary as format_hc_status_summary,
    )
    from fast_agent.integrations.herdr_lifecycle import (
        report_session_attached,
        report_session_warm,
    )
    from fast_agent.ui.prompt.status_bar.renderer import active_process_count

    try:
        while True:
            if not is_idle():
                await asyncio.sleep(0.25)
                continue

            agent_name = get_agent_name()
            agent, _ = _resolve_active_agent_and_llm(prompt_provider, agent_name)
            warmer = getattr(agent, "cache_warmer", None) if agent is not None else None

            in_hc = hc_terminal_id() is not None
            attachments = HcAttachments()
            if in_hc:
                with suppress(Exception):
                    attachments = await refresh_hc_attachments(reuse_recent=True)

            ev_waits, task_waits, ev_paused = (
                active_background_waits(agent) if agent is not None else ((), (), False)
            )
            if ev_waits or task_waits:
                attachments = replace(
                    attachments,
                    event_waits=ev_waits,
                    task_waits=task_waits,
                    event_wake_paused=ev_paused,
                )

            bg_procs = 0
            if in_hc:
                with suppress(Exception):
                    bg_procs = active_process_count(prompt_provider, agent_name)

            if not in_hc and not attachments.has_background_waits:
                report_session_attached(None)
            else:
                report_session_attached(format_hc_status_summary(attachments, bg_procs))

            resuming = attachments.resuming
            hc_attached = bool(resuming)
            active_ev_waits = ev_waits if not ev_paused else ()
            active_task_waits = task_waits if not ev_paused else ()
            has_event_waits = bool(active_ev_waits or active_task_waits)
            external_wake_active = bool(hc_attached or has_event_waits)
            external_wake_count = (
                len(resuming) + len(active_ev_waits) + len(active_task_waits)
                if external_wake_active
                else 0
            )
            external_wake_since = hc_waiting_since() if hc_attached else None
            external_wake_summary = _format_external_wake_summary(
                resuming, ev_waits, task_waits, ev_paused
            )
            _project_external_wake(
                reducer,
                external_wake_active,
                external_wake_summary,
                count=external_wake_count,
                since=external_wake_since,
            )

            attached = external_wake_active
            armed_until = getattr(warmer, "armed_until", None) if warmer is not None else None
            armed = armed_until is not None

            def _sync_warm(
                line: str | None = None,
                *,
                _aname: str = agent_name,
                _w: Any = warmer,
            ) -> None:
                with suppress(Exception):
                    if _w is not None:
                        st = _w.status()
                        report_session_warm(format_status_summary(st))
                        if line and getattr(st, "state", "off") == "failed":
                            reducer.add_notice("warning", line)
                    reducer.sync_world_from_provider(prompt_provider, _aname)

            _sync_warm(None)
            reason = "/warm" if armed else ("hc" if hc_attached else "events")
            warming_ctx = (
                warmer.keep_warm(reason, automatic=attached, armed=armed, report=_sync_warm)
                if (
                    warmer is not None
                    and (armed or attached)
                    and callable(getattr(warmer, "keep_warm", None))
                )
                else nullcontext()
            )
            try:
                async with warming_ctx:
                    ticks = 0
                    was_warm = (
                        reducer.store.world.cache_warm_lapses_at is not None
                        and reducer.store.world.cache_warm_lapses_at > time.time()
                    )
                    while is_idle() and get_agent_name() == agent_name:
                        cur_armed = (
                            getattr(warmer, "armed_until", None) if warmer is not None else None
                        )
                        if cur_armed != armed_until:
                            break
                        cur_resuming = current_hc_attachments().resuming
                        if bool(cur_resuming) != hc_attached or len(cur_resuming) != len(resuming):
                            break
                        # Subscriptions change while idle too (session resume, /events picker).
                        if agent is not None and active_background_waits(agent) != (
                            ev_waits,
                            task_waits,
                            ev_paused,
                        ):
                            break
                        await asyncio.sleep(0.25)
                        ticks += 1
                        lapses_at = reducer.store.world.cache_warm_lapses_at
                        now_ts = time.time()
                        just_expired = bool(
                            was_warm and lapses_at is not None and lapses_at <= now_ts
                        )
                        if just_expired:
                            was_warm = False
                        # Refresh faster (every 5s = 20 ticks) when under 10m remaining so `cache M:SS` stays crisp
                        cadence_ticks = (
                            20 if (lapses_at is not None and 0 < lapses_at - now_ts < 600) else 60
                        )
                        if just_expired or ticks % cadence_ticks == 0:
                            _sync_warm(None)
                        elif external_wake_active and ticks % 4 == 0:
                            reducer.store.notify()
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(1.0)
    finally:
        with suppress(Exception):
            report_session_attached(None)


@dataclass(frozen=True, slots=True)
class BoundWakePayload:
    """Background wake payload bound to the destination agent it was drained from."""

    payload: Any
    target_agent: str

    def first_text(self) -> str | None:
        fn = getattr(self.payload, "first_text", None)
        return fn() if callable(fn) else (self.payload if isinstance(self.payload, str) else None)

    def all_text(self) -> str:
        fn = getattr(self.payload, "all_text", None)
        if callable(fn):
            return str(fn())
        return self.payload if isinstance(self.payload, str) else str(self.payload)


async def background_wake_pump(
    *,
    prompt_provider: Any,
    get_agent_name: Callable[[], str],
    is_idle: Callable[[], bool],
    dispatch_wake_payload: Callable[[Any], None],
    reducer: ActivityReducer | None = None,
) -> None:
    """Watch ``BackgroundWakeCapable`` agents while idle and trigger wake turns automatically."""
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    warm_task = (
        asyncio.create_task(
            idle_cache_and_wake_status_pump(
                prompt_provider=prompt_provider,
                reducer=reducer,
                get_agent_name=get_agent_name,
                is_idle=is_idle,
            )
        )
        if reducer is not None
        else None
    )
    try:
        while True:
            agent_name = get_agent_name()
            agent: Any = None
            with suppress(Exception):
                getter = getattr(prompt_provider, "_agent", None)
                if callable(getter):
                    agent = getter(agent_name)
            if not isinstance(agent, BackgroundWakeCapable) or not is_idle():
                await asyncio.sleep(0.25)
                continue
            try:
                wait_task = asyncio.create_task(agent.background_wake.wait_for_wake())
                try:
                    await asyncio.wait_for(wait_task, timeout=0.5)
                except TimeoutError:
                    wait_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await wait_task
                    continue
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(0.5)
                continue

            if not is_idle():
                await asyncio.sleep(0)
                continue
            current_agent_name = get_agent_name()
            if current_agent_name != agent_name:
                await asyncio.sleep(0)
                continue
            current_agent: Any = None
            with suppress(Exception):
                getter = getattr(prompt_provider, "_agent", None)
                if callable(getter):
                    current_agent = getter(current_agent_name)
            if (
                current_agent is not agent
                and getattr(current_agent, "background_wake", None) is not agent.background_wake
            ):
                await asyncio.sleep(0)
                continue
            messages = agent.background_wake.take_wake_messages()
            if not messages:
                continue
            with suppress(Exception):
                agent.background_wake.record_wake_turn()
            payload = (
                messages[0]
                if len(messages) == 1
                else PromptMessageExtended(
                    role="user",
                    content=[block for message in messages for block in message.content],
                )
            )
            dispatch_wake_payload(BoundWakePayload(payload=payload, target_agent=agent_name))
            await asyncio.sleep(0.1)
    finally:
        if warm_task is not None:
            warm_task.cancel()
            with suppress(asyncio.CancelledError):
                await warm_task


def _extract_legacy_system_error_detail(response: str) -> str:
    return next(
        (ln.strip() for ln in response.splitlines() if ln.strip().startswith("Error details:")),
        "Agent failed after repeated attempts.",
    )


class LiveSessionController:
    """Owns shared live session state, turn execution, slash outcome application, and queuing."""

    def __init__(
        self,
        *,
        store: SessionActivityStore,
        reducer: ActivityReducer,
        prompt_provider: Any = None,
        send_func: Callable[..., Awaitable[Any]] | None = None,
        quiet_send_func: Callable[..., Awaitable[Any]] | None = None,
        session_manager: Any | None = None,
        harness_session: Any | None = None,
        current_agent: str = "fast-agent",
        available_agents: Sequence[str] = (),
    ) -> None:
        self.store = store
        self.reducer = reducer
        self.prompt_provider = prompt_provider
        self.send_func = send_func
        self.quiet_send_func = quiet_send_func
        self.session_manager = session_manager
        self.harness_session = harness_session
        self.current_agent: str = current_agent
        self.available_agents: list[str] = (
            list(available_agents) if available_agents else [current_agent]
        )
        if self.current_agent not in self.available_agents:
            self.available_agents.insert(0, self.current_agent)
        self.last_response: str = ""
        self.active_view: LiveFrontendView | None = None
        self.review_rules: ToolReviewSessionRules = ToolReviewSessionRules()
        self.plugin_keymap: PluginKeymap = PluginKeymap(bindings=())
        self._seen_keymap_conflicts: set[str] = set()
        self._blocking_prompt_lock: asyncio.Lock = asyncio.Lock()
        self._modal_waiters: list[tuple[object, str]] = []
        self._pre_modal_phase: tuple[LivePhase, str] | None = None

    def attach_view(self, view: LiveFrontendView | None) -> None:
        self.active_view = view
        if view is not None:
            set_tool_sheet_builder = getattr(view, "set_tool_sheet_builder", None)
            if callable(set_tool_sheet_builder):
                set_tool_sheet_builder(self.build_tool_capability_sheet)
            self.rebuild_plugin_keymap()

    def rebuild_plugin_keymap(self) -> PluginKeymap:
        """Compile global + active-agent plugin command shortcuts and push to the active view."""
        commands: dict[str, Any] = {}
        if self.prompt_provider is not None:
            with suppress(Exception):
                from fast_agent.command_actions.accessors import (
                    lookup_agent,
                    plugin_commands_for_agent,
                    plugin_commands_for_provider,
                )

                global_cmds = plugin_commands_for_provider(self.prompt_provider)
                if global_cmds:
                    commands.update(global_cmds)
                agent = lookup_agent(self.prompt_provider, self.current_agent)
                agent_cmds = plugin_commands_for_agent(agent)
                if agent_cmds:
                    commands.update(agent_cmds)

        keymap = build_plugin_keymap(commands)
        self.plugin_keymap = keymap
        for conflict in keymap.conflicts:
            if conflict not in self._seen_keymap_conflicts:
                self._seen_keymap_conflicts.add(conflict)
                self.reducer.add_notice("warning", f"plugin shortcut: {conflict}")

        view = self.active_view
        if view is not None and (self.prompt_provider is not None or keymap.bindings):
            view.set_plugin_keymap(keymap)
        return keymap

    async def build_tool_capability_sheet(
        self,
        draft: str,
        caret: int,
        *,
        intent: Literal["explore", "stage"] = "stage",
    ) -> Any:
        from fast_agent.ui.live.command_io import build_live_tool_capability_sheet

        return await build_live_tool_capability_sheet(
            self.prompt_provider,
            self.current_agent,
            store=self.store,
            intent=intent,
            draft=draft,
            caret=caret,
        )

    def sync_world(self) -> None:
        if self.prompt_provider is None:
            self.store.world.exec_cwd = str(self.resolve_active_cwd())
            self.store.notify()
            return
        with suppress(Exception):
            sid, stitle = _current_session_meta(self.session_manager, self.harness_session)
            eff_sm = self.session_manager or (
                getattr(self.harness_session, "session_manager", None)
                if self.harness_session is not None
                else None
            )
            self.store.world.exec_cwd = str(self.resolve_active_cwd())
            self.reducer.sync_world_from_provider(
                self.prompt_provider,
                self.current_agent,
                session_id=sid,
                session_title=stitle,
                session_manager=eff_sm,
            )

    def resolve_active_cwd(self, agent_name: str | None = None) -> Path:
        target = agent_name or self.current_agent
        if self.prompt_provider is not None:
            with suppress(Exception):
                from fast_agent.ui.prompt.input import resolve_shell_working_dir

                resolved = resolve_shell_working_dir(
                    agent_name=target,
                    agent_provider=self.prompt_provider,
                )
                if resolved is not None:
                    return resolved
        return Path.cwd()

    def set_available_agents(self, agents: Sequence[str]) -> None:
        self.available_agents = list(agents)
        self.reducer.set_available_agents(self.available_agents)
        if self.active_view is not None:
            self.active_view.set_agents(
                self.available_agents,
                current_agent=self.current_agent,
                cwd=self.resolve_active_cwd(),
            )

    def set_active_agent(
        self,
        new_agent: str,
        *,
        command_io: LiveCommandIO | None = None,
    ) -> None:
        self.current_agent = new_agent
        active_cwd = self.resolve_active_cwd(new_agent)
        self.store.world.exec_cwd = str(active_cwd)
        self.reducer.set_active_agent(new_agent)
        if command_io is not None:
            command_io.agent_name = new_agent
        if self.active_view is not None:
            self.active_view.set_agents(
                self.available_agents,
                current_agent=new_agent,
                cwd=active_cwd,
            )
            self.active_view.set_image_paste_enabled(
                supports_live_image_paste(self.prompt_provider, new_agent)
            )
        self.rebuild_plugin_keymap()

    def enqueue_input(self, message: QueuedInputMessage, *, notify: bool = True) -> int:
        return self.reducer.enqueue_input(message, notify=notify)

    def pop_next_queued_text(self, *, notify: bool = True) -> str | None:
        return self.reducer.pop_next_queued_text(notify=notify)

    def pop_next_queued_input(self, *, notify: bool = True) -> Any:
        return self.reducer.pop_next_queued_input(notify=notify)

    def build_shortcut_callbacks(
        self,
        *,
        on_agent_switched: Callable[[str], None] | None = None,
    ) -> ShortcutCallbacks:
        def _set_agent(nxt: str) -> None:
            self.set_active_agent(nxt)
            if on_agent_switched is not None:
                on_agent_switched(nxt)

        return build_live_shortcut_callbacks(
            prompt_provider=self.prompt_provider,
            reducer=self.reducer,
            get_agent_name=lambda: self.current_agent,
            set_agent_name=_set_agent,
            available_agents=self.available_agents,
            session_manager=self.session_manager,
            harness_session=self.harness_session,
        )

    def _push_modal_waiter(self, token: object, detail: str) -> None:
        if not self._modal_waiters:
            self._pre_modal_phase = (
                self.store.world.phase,
                self.store.world.phase_detail,
            )
        self._modal_waiters.append((token, detail))
        self.reducer.set_phase("waiting", detail=detail)

    def _pop_modal_waiter(self, token: object) -> None:
        self._modal_waiters = [(t, d) for (t, d) in self._modal_waiters if t is not token]
        if self._modal_waiters:
            _, top_detail = self._modal_waiters[-1]
            self.reducer.set_phase("waiting", detail=top_detail)
        elif self._pre_modal_phase is not None:
            phase, detail = self._pre_modal_phase
            self._pre_modal_phase = None
            self.reducer.set_phase(phase, detail=detail)

    async def handle_elicitation(
        self,
        request: HumanInputRequest,
        agent_name: str,
        server_name: str,
        schema: dict[str, Any] | None,
    ) -> str:
        view = self.active_view
        if view is None:
            return "__CANCELLED__"
        raw = dict(schema or {})
        meta_raw = getattr(request, "metadata", None)
        meta = meta_raw if isinstance(meta_raw, dict) else {}
        raw_mode = str(meta.get("mode") or raw.get("mode") or "form")
        mode: Literal["form", "url"] = "url" if raw_mode == "url" else "form"
        url_val = str(meta.get("url") or raw.get("url") or "") or None
        can_disable_server = server_name not in ("", "__human_input__", "Unknown Server")
        fields = (
            []
            if mode == "url"
            else parse_elicitation_schema(schema, default_prompt=request.prompt or "")
        )
        sheet_req = ElicitationSheetRequest(
            request_id=request.request_id or f"elicit-{uuid.uuid4().hex[:8]}",
            server_name=server_name,
            agent_name=agent_name,
            message=request.prompt or "Input requested",
            mode=mode,
            url=url_val,
            fields=fields,
            raw_schema=raw,
            can_disable_server=can_disable_server,
        )
        async with self._blocking_prompt_lock:
            token = object()
            self._push_modal_waiter(token, f"{server_name} needs input")
            try:
                payload = await view.request_elicitation(sheet_req)
            finally:
                self._pop_modal_waiter(token)
        return format_elicitation_result(payload, has_schema=schema is not None)

    async def handle_oauth_callback_prompt(
        self,
        request: OAuthCallbackPromptRequest,
    ) -> str | None:
        """Open ``OAuthCallbackSheet`` in the active live view without touching raw stdin."""
        view = self.active_view
        if view is None:
            return None

        from fast_agent.ui.live.oauth_sheet import OAuthCallbackSheet

        async with self._blocking_prompt_lock:
            token = object()
            self._push_modal_waiter(token, f"authorize {request.server_name}")
            try:
                sheet = OAuthCallbackSheet(
                    request,
                    open_url_fn=view.open_external_url,
                    copy_fn=view.copy_text,
                )
                result = await view.run_sheet(sheet, kind="blocking")
                return str(result) if isinstance(result, str) and result.strip() else None
            finally:
                self._pop_modal_waiter(token)

    async def handle_tool_review(
        self,
        request: ToolReviewRequest,
    ) -> ToolReviewOutcome:
        """Run interactive plugin tool-call review with session-scoped auto-approve rules."""
        view = self.active_view
        if view is None:
            return ToolReviewOutcome(
                decisions={
                    item.call.id: ToolReviewDecision(call_id=item.call.id, verdict="deny")
                    for item in request.items
                },
                available=False,
            )

        from fast_agent.ui.live.review_sheet import ToolReviewSheet

        prompted_any = False

        def _on_auto_approve(item: Any, _decision: ToolReviewDecision) -> None:
            self.reducer.add_notice(
                "info",
                f"review · {request.plugin_name} · auto-approved {item.call.name}",
            )

        async def _edit_note(note_text: str) -> str | None:
            res = await view.edit_text_externally(note_text, len(note_text))
            if isinstance(res, tuple):
                return str(res[0])
            if isinstance(res, str):
                return res
            return None

        active_cwd = self.resolve_active_cwd(request.agent_name)

        async def _prompt_remaining(sub_request: ToolReviewRequest) -> ToolReviewOutcome:
            nonlocal prompted_any
            prompted_any = True
            async with self._blocking_prompt_lock:
                token = object()
                self._push_modal_waiter(token, f"{sub_request.plugin_name} review")
                try:
                    sheet = ToolReviewSheet(
                        sub_request,
                        rules=self.review_rules,
                        cwd=self.resolve_active_cwd(sub_request.agent_name),
                        edit_fn=_edit_note,
                    )
                    result = await view.run_sheet(sheet, kind="blocking")
                    if isinstance(result, ToolReviewOutcome):
                        return result
                    return ToolReviewOutcome(
                        decisions={
                            item.call.id: ToolReviewDecision(call_id=item.call.id, verdict="deny")
                            for item in sub_request.items
                        },
                        available=True,
                    )
                finally:
                    self._pop_modal_waiter(token)

        outcome = await run_with_session_rules(
            _prompt_remaining,
            self.review_rules,
            request,
            cwd=active_cwd,
            on_auto_approve=_on_auto_approve,
        )
        if prompted_any:
            approved = sum(
                1 for d in outcome.decisions.values() if d.verdict in ("approve", "approve_session")
            )
            denied = sum(
                1 for d in outcome.decisions.values() if d.verdict in ("deny", "deny_with_note")
            )
            self.reducer.add_notice(
                "info",
                f"review · {request.plugin_name} · {approved} approved · {denied} denied",
            )
        return outcome

    def apply_slash_outcome(
        self,
        outcome: LiveSlashOutcome,
        *,
        command_io: LiveCommandIO | None = None,
        from_mid_turn: bool = False,
    ) -> str | None:
        view = self.active_view
        if outcome.stop_turn:
            if view is not None and view.cancel_active_turn():
                view.set_toast("interrupting…")
            return None
        if outcome.should_exit:
            if view is not None:
                view.request_exit()
            return None
        if outcome.available_agents:
            self.set_available_agents(outcome.available_agents)
        if outcome.switch_agent:
            self.set_active_agent(str(outcome.switch_agent), command_io=command_io)
        elif view is not None:
            view.set_image_paste_enabled(
                supports_live_image_paste(self.prompt_provider, self.current_agent)
            )
        prev_session_id = self.store.world.session_id
        self.sync_world()
        if outcome.clear_review_rules or (
            prev_session_id
            and self.store.world.session_id
            and self.store.world.session_id != prev_session_id
        ):
            self.review_rules.clear()
        if view is not None:
            view.set_agents(
                self.available_agents,
                current_agent=self.current_agent,
                cwd=self.resolve_active_cwd(),
            )
            view.set_image_paste_enabled(
                supports_live_image_paste(self.prompt_provider, self.current_agent)
            )
        if outcome.tool_staging is not None and view is not None:
            staging = outcome.tool_staging
            if staging.added or staging.removed:
                from fast_agent.ui.prompt.attachment_tokens import restage_tool_mentions

                draft = view.get_buffer()
                caret = int(view.get_caret())
                new_draft, new_caret = restage_tool_mentions(
                    draft,
                    caret,
                    added=staging.added,
                    removed=staging.removed,
                )
                view.set_buffer_with_caret(new_draft, new_caret)
        if outcome.buffer_prefill is not None and view is not None:
            prefill = str(outcome.buffer_prefill)
            if outcome.append_prefill:
                view.set_buffer(append_attachment_tokens(view.get_buffer(), [prefill]))
            else:
                view.set_buffer(prefill)
        if outcome.disclosure in ("minimal", "calm", "detail") and view is not None:
            view.set_disclosure(outcome.disclosure)
        if outcome.copy_latest and view is not None:
            view.copy_latest_artifact()
        if outcome.toggle_inspector and view is not None:
            view.toggle_inspector()
        if outcome.refresh_plugin_keymap:
            self.rebuild_plugin_keymap()
        if not from_mid_turn and outcome.send_message:
            return str(outcome.send_message)
        return None

    async def _invoke_slash_command(
        self,
        raw_cmd: str,
        *,
        mode: Literal["scrollback", "fullscreen"],
        command_io: LiveCommandIO,
        is_turn_active: bool = False,
        is_turn_active_fn: Callable[[], bool] | None = None,
    ) -> LiveSlashOutcome:
        return await dispatch_live_slash_command(
            raw_cmd,
            prompt_provider=self.prompt_provider,
            current_agent=self.current_agent,
            available_agents=self.available_agents,
            io=command_io,
            session_manager=self.session_manager,
            store=self.store,
            reducer=self.reducer,
            quiet_send_func=self.quiet_send_func,
            is_turn_active=is_turn_active,
            is_turn_active_fn=is_turn_active_fn,
            mode=mode,
            review_rules=self.review_rules,
            plugin_keymap=self.plugin_keymap,
        )

    async def dispatch_slash(
        self,
        raw_cmd: str,
        *,
        mode: Literal["scrollback", "fullscreen"],
        command_io: LiveCommandIO,
        is_turn_active: bool = False,
        is_turn_active_fn: Callable[[], bool] | None = None,
    ) -> tuple[LiveSlashOutcome, str | None]:
        outcome = await self._invoke_slash_command(
            raw_cmd,
            mode=mode,
            command_io=command_io,
            is_turn_active=is_turn_active,
            is_turn_active_fn=is_turn_active_fn,
        )
        still_active = (
            bool(is_turn_active_fn()) if is_turn_active_fn is not None else is_turn_active
        )
        forwarded = self.apply_slash_outcome(
            outcome, command_io=command_io, from_mid_turn=still_active
        )
        return outcome, forwarded

    async def dispatch_mid_turn_slash(
        self,
        raw_cmd: str,
        *,
        mode: Literal["scrollback", "fullscreen"],
        command_io: LiveCommandIO,
        is_turn_active_fn: Callable[[], bool] | None = None,
    ) -> LiveSlashOutcome:
        outcome, _ = await self.dispatch_slash(
            raw_cmd,
            mode=mode,
            command_io=command_io,
            is_turn_active=True,
            is_turn_active_fn=is_turn_active_fn,
        )
        return outcome

    async def execute_turn(
        self,
        raw_input: Any,
        *,
        mode: Literal["scrollback", "fullscreen"],
        command_io: LiveCommandIO,
        cancel_uncancels_task: bool = False,
        is_turn_active: bool = False,
        is_turn_active_fn: Callable[[], bool] | None = None,
    ) -> int:
        """Execute one live user/wake turn or slash command end-to-end."""
        target_agent_name = self.current_agent
        if isinstance(raw_input, BoundWakePayload):
            target_agent_name = raw_input.target_agent
            raw_input = raw_input.payload
            if (
                self.prompt_provider is not None
                and _resolve_provider_agent(self.prompt_provider, target_agent_name) is None
            ):
                self.reducer.add_notice(
                    "warning",
                    f"Discarded background wake for unavailable agent '{target_agent_name}'",
                )
                self.store.world.phase = "idle"
                self.store.notify()
                return 0
        if isinstance(raw_input, str):
            stripped = raw_input.strip()
            leading_file = (
                is_leading_file_mention(
                    stripped,
                    known_agents=self.available_agents,
                    cwd=self.resolve_active_cwd(target_agent_name),
                )
                if stripped.startswith("#")
                else False
            )
            if stripped.startswith(("/", "@", "!")) or (
                stripped.startswith("#") and not stripped.startswith("###") and not leading_file
            ):
                outcome = await self._invoke_slash_command(
                    stripped,
                    mode=mode,
                    command_io=command_io,
                    is_turn_active=is_turn_active,
                    is_turn_active_fn=is_turn_active_fn,
                )
                forwarded = self.apply_slash_outcome(
                    outcome, command_io=command_io, from_mid_turn=False
                )
                if outcome.should_exit:
                    self.store.world.phase = "idle"
                    self.store.notify()
                    return 0
                if outcome.requeue_text:
                    self.enqueue_input(
                        QueuedInputMessage(
                            queue_id=f"q-{uuid.uuid4().hex[:8]}",
                            text=outcome.requeue_text,
                            source="user",
                            sender=None,
                        )
                    )
                    self.store.world.phase = "idle"
                    self.store.notify()
                    return int(outcome.shell_exit_code or 0)
                if forwarded is not None:
                    raw_input = forwarded
                elif outcome.handled:
                    self.store.world.phase = "idle"
                    self.store.notify()
                    return int(outcome.shell_exit_code or 0)

        send_payload: Any = raw_input
        prompt_label = raw_input if isinstance(raw_input, str) else "[background event]"
        attachment_labels: list[str] = []
        if isinstance(raw_input, str):
            try:
                (
                    send_payload,
                    prompt_label,
                    attachment_labels,
                    mention_warnings,
                ) = await resolve_live_turn_input(
                    raw_input,
                    prompt_provider=self.prompt_provider,
                    agent_name=target_agent_name,
                )
                for w_msg in mention_warnings:
                    self.reducer.add_notice("warning", w_msg)
            except Exception as exc:
                self.reducer.add_notice("error", f"Failed to resolve resource mentions: {exc}")
                self.store.world.phase = "idle"
                self.store.notify()
                return 1

        self.reducer.begin_turn(
            prompt_label,
            agent_name=target_agent_name,
            attachments=attachment_labels,
        )
        record_message_images(
            self.reducer,
            send_payload,
            agent_name=target_agent_name,
            role="user",
        )
        exit_code = 0
        cancelled = False
        error_summary: str | None = None
        try:
            if self.send_func is not None:
                target_agent = (
                    _resolve_provider_agent(self.prompt_provider, target_agent_name)
                    if self.prompt_provider is not None
                    else None
                )
                input_source = (
                    queued_input_source(target_agent, self.reducer.take_mid_turn_messages)
                    if target_agent is not None
                    else nullcontext()
                )
                sig = inspect.signature(self.send_func)
                with input_source:
                    if len(sig.parameters) >= 2:
                        res = await self.send_func(send_payload, target_agent_name)
                    else:
                        res = await self.send_func(send_payload)
                if isinstance(res, str) and res.startswith("▲ **System Error:**"):
                    error_summary = _extract_legacy_system_error_detail(res)
                    exit_code = 1
                    self.reducer.add_notice("error", error_summary)
                elif isinstance(res, str):
                    self.last_response = res
        except asyncio.CancelledError:
            if cancel_uncancels_task:
                cur = asyncio.current_task()
                if cur is not None and cur.cancelling():
                    cur.uncancel()
                cancelled = True
                exit_code = 130
            else:
                cancelled = True
                exit_code = 130
                raise
        except InteractiveTurnFailure as exc:
            error_summary = exc.detail
            exit_code = 1
            self.reducer.add_notice("error", error_summary)
        except Exception as exc:
            error_summary = str(exc)
            exit_code = 1
            self.reducer.add_notice("error", error_summary)
        finally:
            self.reducer.end_turn(
                exit_code=exit_code,
                cancelled=cancelled,
                error_summary=error_summary,
            )
            if self.prompt_provider is not None:
                self.sync_world()
        return exit_code
