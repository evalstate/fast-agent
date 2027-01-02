"""Shared live-session controller, background pumps, and frontend view protocol.

Both ``runner.py`` (Stream mode) and ``workbench_app.py`` (Workbench mode) depend on this
module without importing each other.
"""

from __future__ import annotations

import asyncio
import inspect
import uuid
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, runtime_checkable

from fast_agent.core.queued_input import queued_input_source
from fast_agent.human_input.tool_review_prompt import (
    ToolReviewDecision,
    ToolReviewOutcome,
    ToolReviewRequest,
    ToolReviewSessionRules,
    run_with_session_rules,
)
from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.interfaces import BackgroundWakeCapable
from fast_agent.mcp.background_wake import is_mcp_wake_message
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.trace import current_capture
from fast_agent.ui.live.background_monitor import IdleCacheWarming
from fast_agent.ui.live.background_monitor import (
    idle_cache_and_wake_status_pump as idle_cache_and_wake_status_pump,
)
from fast_agent.ui.live.command_io import (
    LiveCommandIO,
    LiveSlashOutcome,
    dispatch_live_slash_command,
)
from fast_agent.ui.live.display_adapter import record_message_images
from fast_agent.ui.live.draft_tokens import is_leading_file_mention
from fast_agent.ui.live.model import (
    BoundWakePayload,
    ElicitationResponsePayload,
    ElicitationSheetRequest,
    LivePhase,
    QueuedInputMessage,
    SessionActivityStore,
    SheetKind,
)
from fast_agent.ui.live.plugin_keymap import PluginKeymap, build_plugin_keymap
from fast_agent.ui.live.reducer import _resolve_provider_agent
from fast_agent.ui.message_display_helpers import build_user_message_display
from fast_agent.ui.prompt.attachment_tokens import append_attachment_tokens

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from fast_agent.mcp.oauth_prompt import OAuthCallbackPromptRequest
    from fast_agent.mcp.server_config import McpServerConfig
    from fast_agent.ui.live.harness_sheet import HarnessSheet
    from fast_agent.ui.live.reducer import ActivityReducer
    from fast_agent.ui.live.styles import DisclosureLevel


class ShortcutCallbacks(TypedDict):
    """Typed shortcut callback mapping passed into both StreamSession and WorkbenchApp."""

    on_cycle_service_tier: Callable[[], str | None]
    on_cycle_agent_mode: Callable[[], str | None]
    on_cycle_reasoning: Callable[[], str | None]
    on_toggle_persistent: Callable[[], str | None]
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
        kind: SheetKind = "user",
    ) -> Any: ...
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
            snapshot = getattr(cur, "snapshot", None)
            return cur.session_id, snapshot.metadata.title if snapshot is not None else None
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
    agent = _resolve_provider_agent(prompt_provider, agent_name)
    return agent, getattr(agent, "llm", None)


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

    from fast_agent.mcp.helpers.resource_links import resource_name_from_url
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
            from fast_agent.ui.prompt.shell_context import resolve_shell_working_dir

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
            labels.append(resource_name_from_url(mention.resource_uri))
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
    """Build model and session shortcuts synced to ``store.world``."""

    eff_sm = session_manager or getattr(harness_session, "session_manager", None)

    def _sync() -> None:
        sid, stitle = _current_session_meta(session_manager, harness_session)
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
        from fast_agent.ui.model_shortcuts import cycle_service_tier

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
        agents = list(available_agents or reducer.store.world.available_agents)
        if len(agents) > 1 and set_agent_name is not None:
            cur = get_agent_name()
            idx = (agents.index(cur) + 1) % len(agents) if cur in agents else 0
            nxt = agents[idx]
            set_agent_name(nxt)
            _sync()
            return f"agent: {nxt}"
        return None

    def change_reasoning(*, toggle_persistent: bool = False) -> str | None:
        from fast_agent.commands.model_capabilities import (
            resolve_reasoning_effort,
            resolve_reasoning_effort_spec,
            set_reasoning_effort,
        )
        from fast_agent.llm.reasoning_effort import ReasoningEffortSetting, persistent_budget_label
        from fast_agent.ui.model_shortcuts import cycle_reasoning_setting

        agent_name = get_agent_name()
        _, llm = _resolve_active_agent_and_llm(prompt_provider, agent_name)
        if llm is None:
            return None
        session = getattr(eff_sm, "current_session", None)
        spec = resolve_reasoning_effort_spec(llm)
        current = resolve_reasoning_effort(llm)
        if spec is None:
            return "reasoning not configurable"

        previous = reducer.store.effort_before_persistent
        key = None
        if "persistent" in (spec.allowed_efforts or ()):
            session_id = session.session_id if session is not None else None
            key = (session_id, agent_name, llm.provider, llm.model_name)

        if not toggle_persistent:
            next_setting = cycle_reasoning_setting(current, spec)
        elif key is None:
            return "persistent reasoning not supported"
        elif current is not None and current.value == "persistent":
            next_setting = previous.get(key, spec.default)
        else:
            next_setting = ReasoningEffortSetting(kind="effort", value="persistent")
        if next_setting is None:
            return "reasoning not configurable"
        try:
            set_reasoning_effort(llm, next_setting)
        except ValueError as exc:
            return str(exc)
        if key is not None:
            if next_setting.value == "persistent" and current is not None:
                previous[key] = current
            else:
                previous.pop(key, None)
        if session is not None:
            session.remember_reasoning(agent_name, llm)
        _sync()
        label = reducer.store.world.reasoning_effort or "default"
        if label == "persistent":
            return f"{persistent_budget_label(llm.provider)} · higher usage possible · Esc to stop"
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
        from fast_agent.commands.model_capabilities import (
            resolve_web_search_enabled,
            resolve_web_search_supported,
            set_web_search_enabled,
        )

        _, llm = _resolve_active_agent_and_llm(prompt_provider, get_agent_name())
        if llm is None or not resolve_web_search_supported(llm):
            return "web search not supported"
        with suppress(ValueError):
            set_web_search_enabled(llm, not resolve_web_search_enabled(llm))
        _sync()
        return f"web search: {'on' if reducer.store.world.web_search_enabled else 'off'}"

    def on_cycle_web_fetch() -> str | None:
        from fast_agent.commands.model_capabilities import (
            resolve_web_fetch_enabled,
            resolve_web_fetch_supported,
            set_web_fetch_enabled,
        )

        _, llm = _resolve_active_agent_and_llm(prompt_provider, get_agent_name())
        if llm is None or not resolve_web_fetch_supported(llm):
            return "web fetch not supported"
        with suppress(ValueError):
            set_web_fetch_enabled(llm, not resolve_web_fetch_enabled(llm))
        _sync()
        return f"web fetch: {'on' if reducer.store.world.web_fetch_enabled else 'off'}"

    return {
        "on_cycle_service_tier": on_cycle_service_tier,
        "on_cycle_agent_mode": on_cycle_agent_mode,
        "on_cycle_reasoning": change_reasoning,
        "on_toggle_persistent": lambda: change_reasoning(toggle_persistent=True),
        "on_cycle_verbosity": on_cycle_verbosity,
        "on_cycle_web_search": on_cycle_web_search,
        "on_cycle_web_fetch": on_cycle_web_fetch,
    }


async def background_wake_pump(
    *,
    prompt_provider: Any,
    get_agent_name: Callable[[], str],
    is_idle: Callable[[], bool],
    dispatch_wake_payload: Callable[[Any], None],
    reducer: ActivityReducer | None = None,
    idle_cache_warming: IdleCacheWarming | None = None,
) -> None:
    """Watch ``BackgroundWakeCapable`` agents while idle and trigger wake turns automatically."""
    warm_task = (
        asyncio.create_task(
            idle_cache_and_wake_status_pump(
                prompt_provider=prompt_provider,
                reducer=reducer,
                get_agent_name=get_agent_name,
                is_idle=is_idle,
                idle_cache_warming=idle_cache_warming,
            )
        )
        if reducer is not None
        else None
    )
    try:
        while True:
            agent_name = get_agent_name()
            agent = _resolve_provider_agent(prompt_provider, agent_name)
            if not isinstance(agent, BackgroundWakeCapable) or not is_idle():
                await asyncio.sleep(0.25)
                continue
            source = agent.background_wake
            try:
                await asyncio.wait_for(source.wait_for_wake(), timeout=0.5)
            except TimeoutError:
                continue
            except Exception:
                await asyncio.sleep(0.5)
                continue

            # Never drain a stale source after a reload, agent switch, or user turn.
            if not is_idle() or get_agent_name() != agent_name:
                continue
            current_agent = _resolve_provider_agent(prompt_provider, agent_name)
            if getattr(current_agent, "background_wake", None) is not source:
                await asyncio.sleep(0)
                continue
            messages = source.take_wake_messages()
            if not messages:
                continue
            payload = (
                messages[0]
                if len(messages) == 1
                else PromptMessageExtended(
                    role="user",
                    content=[block for message in messages for block in message.content],
                )
            )
            dispatch_wake_payload(
                BoundWakePayload(payload=payload, target_agent=agent_name, source=source)
            )
            await asyncio.sleep(0.1)
    finally:
        if warm_task is not None:
            warm_task.cancel()
            with suppress(asyncio.CancelledError):
                await warm_task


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
        self.idle_cache_warming = IdleCacheWarming()
        self.session_manager = session_manager
        self.harness_session = harness_session
        # Snapshot the run handle in the interactive owner, not in a frontend callback
        # whose task may not inherit the capture context.
        self._trace_capture = current_capture()
        self.current_agent: str = current_agent
        self.available_agents: list[str] = (
            list(available_agents) if available_agents else [current_agent]
        )
        if self.current_agent not in self.available_agents:
            self.available_agents.insert(0, self.current_agent)
        self.exit_requested = False
        self.last_response: str = ""
        self.last_response_turn_id: str | None = None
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
                from fast_agent.ui.prompt.shell_context import resolve_shell_working_dir

                resolved = resolve_shell_working_dir(
                    agent_name=target,
                    agent_provider=self.prompt_provider,
                )
                if resolved is not None:
                    return resolved
        return Path.cwd()

    def set_available_agents(self, agents: Sequence[str]) -> None:
        self.available_agents[:] = agents  # Keep the shortcut callbacks on the live roster.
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

    def build_harness_sheet(
        self,
        command_io: LiveCommandIO,
        is_turn_active: Callable[[], bool],
        *,
        from_mcp: bool = False,
    ) -> HarnessSheet:
        from fast_agent.ui.live.command_io import build_live_skill_capability_sheet
        from fast_agent.ui.live.harness_sheet import HarnessSheet
        from fast_agent.ui.live.skill_sheet import SkillSheetResult

        view = self.active_view
        name = self.current_agent
        agent = _resolve_provider_agent(self.prompt_provider, name)

        def is_current() -> bool:
            return (
                view is self.active_view
                and name == self.current_agent
                and _resolve_provider_agent(self.prompt_provider, name) is agent
            )

        async def open_skills() -> bool:
            """Open the /skills picker without submitting the draft. Staging exits both sheets."""
            if view is None or not is_current():
                return False
            sheet = await build_live_skill_capability_sheet(
                command_io.command_context(self.prompt_provider, name, self.session_manager),
                prompt_provider=self.prompt_provider,
                agent_name=name,
                reducer=self.reducer,
                is_turn_active=lambda: is_turn_active() or not is_current(),
                in_subview=True,
            )
            if not is_current():
                return False
            result = await view.run_sheet(sheet, kind="nested")
            if (
                not isinstance(result, SkillSheetResult)
                or not result.buffer_prefill
                or not is_current()
            ):
                return False
            prefix = result.buffer_prefill
            view.set_buffer_with_caret(prefix + view.get_buffer(), len(prefix) + view.get_caret())
            return True

        async def connect(server: McpServerConfig) -> str:
            from fast_agent.commands.handlers.mcp_runtime import handle_mcp_connect_selected
            from fast_agent.mcp.failures import MCPFailure

            # /mcp already owns the foreground lease; standalone F5 must acquire it.
            scope = nullcontext() if from_mcp else self.idle_cache_warming.foreground()
            async with scope:
                if not is_current():
                    raise ValueError("Agent changed. Reopen the harness.")
                if is_turn_active():
                    raise ValueError("Wait for the active turn to finish.")
                outcome = await handle_mcp_connect_selected(
                    command_io.command_context(self.prompt_provider, name, self.session_manager),
                    manager=self.prompt_provider.mcp_runtime,
                    agent_name=name,
                    server=server,
                )
                for message in outcome.messages:
                    if isinstance(failure := message.metadata.get("mcp_failure"), MCPFailure):
                        # The full diagnostic can include a private command line or URL.
                        raise ValueError(f"{failure.summary} {failure.remediation or ''}".strip())
                    await command_io.emit(message)
                return outcome.messages[0].plain_text()

        manager = self.session_manager or getattr(self.harness_session, "session_manager", None)
        sheet = HarnessSheet(
            name,
            agent,
            session=getattr(manager, "current_session", None),
            capture=self._trace_capture,
            is_turn_active=is_turn_active,
            is_current=is_current,
            on_change=self.sync_world,
            open_skills=open_skills,
            connect=connect if getattr(self.prompt_provider, "mcp_runtime", None) else None,
        )
        if self.store.inspector_open and self.store.inspector_tab == "mcp":
            sheet.focus_mcp()
        return sheet

    async def open_mcp_config(
        self,
        command_io: LiveCommandIO,
        is_turn_active: Callable[[], bool],
        server_key: str | None,
    ) -> str | None:
        """Keep the calling /mcp inspector and composer intact under the harness."""
        view = self.active_view
        if view is None:
            return None
        sheet = self.build_harness_sheet(command_io, is_turn_active, from_mcp=True)
        sheet.focus_mcp(server_key, in_subview=True)
        await view.run_sheet(sheet, kind="nested")
        return sheet.selected_mcp_key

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
        self, request: ElicitationSheetRequest
    ) -> ElicitationResponsePayload:
        async with self._blocking_prompt_lock:
            view = self.active_view
            if view is None:
                return ElicitationResponsePayload(action="cancel")
            token = object()
            self._push_modal_waiter(
                token, f"{request.server_name or request.agent_name} needs input"
            )
            try:
                return await view.request_elicitation(request)
            finally:
                self._pop_modal_waiter(token)

    async def handle_oauth_callback_prompt(
        self,
        request: OAuthCallbackPromptRequest,
    ) -> str | None:
        """Open ``OAuthCallbackSheet`` in the active live view without touching raw stdin."""
        view = self.active_view
        if view is None:
            # Not a dismissal: let the caller show the link another way.
            raise RuntimeError("No live view can show the authorization prompt")

        from fast_agent.ui.live.oauth_sheet import OAuthCallbackSheet

        async with self._blocking_prompt_lock:
            token = object()
            self._push_modal_waiter(token, f"authorize {request.server_name}")
            try:
                sheet = OAuthCallbackSheet(
                    request,
                    copy_fn=view.copy_text,
                    show_url_fn=lambda url: self.reducer.add_notice("info", url),
                )
                if request.on_shown is not None:
                    request.on_shown()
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
            self.exit_requested = True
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
        if outcome.history_navigated:
            self.last_response = ""
            self.last_response_turn_id = None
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
        if outcome.clear_attachments and view is not None:
            from fast_agent.ui.prompt.attachment_tokens import strip_local_attachment_tokens

            view.set_buffer(strip_local_attachment_tokens(view.get_buffer()))
        if outcome.buffer_prefill is not None and view is not None:
            prefill = str(outcome.buffer_prefill)
            if outcome.history_navigated and view.get_buffer():
                # The editor stays live while the branch checkout is in progress.
                view.set_toast("Kept your newer draft.")
            elif outcome.append_prefill:
                view.set_buffer(append_attachment_tokens(view.get_buffer(), [prefill]))
            else:
                view.set_buffer(prefill)
        if outcome.toast and view is not None:
            view.set_toast(outcome.toast)
        if outcome.disclosure is not None and view is not None:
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
        command_io: LiveCommandIO,
        is_turn_active: bool = False,
        is_turn_active_fn: Callable[[], bool] | None = None,
    ) -> LiveSlashOutcome:
        # Idle slash commands can also request inference (e.g. /warm ping).
        # Immediate mid-turn controls must not wait on their own turn's lease.
        scope = nullcontext() if is_turn_active else self.idle_cache_warming.foreground()
        async with scope:
            session = getattr(self.session_manager, "current_session", None)
            journal = getattr(session, "journal", None)
            agent = self.current_agent
            before = journal.view.agents.get(agent) if journal is not None else None
            command = dispatch_live_slash_command(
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
                review_rules=self.review_rules,
                plugin_keymap=self.plugin_keymap,
            )
            try:
                return await command
            except asyncio.CancelledError:
                # Session.navigate defers cancellation across publication and install.
                # Only a committed move needs repainting; cancelling a sheet is inert.
                if (
                    journal is not None
                    and before is not None
                    and getattr(self.session_manager, "current_session", None) is session
                    and self.current_agent == agent
                    and journal.view.agents[agent].selected != before.selected
                ):
                    self.reducer.rehydrate_from_agent(self.prompt_provider, agent)
                    self.apply_slash_outcome(
                        LiveSlashOutcome(history_navigated=True, clear_review_rules=True),
                        command_io=command_io,
                        from_mid_turn=False,
                    )
                raise

    async def dispatch_slash(
        self,
        raw_cmd: str,
        *,
        command_io: LiveCommandIO,
        is_turn_active: bool = False,
        is_turn_active_fn: Callable[[], bool] | None = None,
    ) -> tuple[LiveSlashOutcome, str | None]:
        outcome = await self._invoke_slash_command(
            raw_cmd,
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
        command_io: LiveCommandIO,
        is_turn_active_fn: Callable[[], bool] | None = None,
    ) -> LiveSlashOutcome:
        outcome, _ = await self.dispatch_slash(
            raw_cmd,
            command_io=command_io,
            is_turn_active=True,
            is_turn_active_fn=is_turn_active_fn,
        )
        return outcome

    async def execute_turn(
        self,
        raw_input: Any,
        *,
        command_io: LiveCommandIO,
        cancel_uncancels_task: bool = False,
        is_turn_active: bool = False,
        is_turn_active_fn: Callable[[], bool] | None = None,
    ) -> int:
        """Execute one live user/wake turn or slash command end-to-end."""
        target_agent_name = self.current_agent
        bound_wake = raw_input if isinstance(raw_input, BoundWakePayload) else None
        if bound_wake is not None:
            target_agent_name = bound_wake.target_agent
            raw_input = bound_wake.payload
            target = _resolve_provider_agent(self.prompt_provider, target_agent_name)
            if self.prompt_provider is not None and (
                target is None
                or (
                    bound_wake.source is not None
                    and getattr(target, "background_wake", None) is not bound_wake.source
                )
            ):
                self.reducer.add_notice(
                    "warning",
                    f"Discarded background wake for unavailable agent '{target_agent_name}'",
                )
                self.store.world.phase = "idle"
                self.store.notify()
                return 0
        if bound_wake is None and isinstance(raw_input, str):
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
                    target_agent_name = self.current_agent
                    raw_input = forwarded
                elif outcome.handled:
                    self.store.world.phase = "idle"
                    self.store.notify()
                    return int(outcome.shell_exit_code or 0)

        is_wake = bound_wake is not None or (
            isinstance(raw_input, PromptMessageExtended) and is_mcp_wake_message(raw_input)
        )
        send_payload: Any = raw_input
        prompt_label = ""
        attachment_labels: list[str] = []
        authored_text: str | None = None
        if not is_wake and isinstance(raw_input, str):
            authored_text = raw_input
            raw_input = command_io.prepare_prompt(raw_input)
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

        if is_wake:
            turn = self.reducer.begin_wake_turn(send_payload, agent_name=target_agent_name)
        else:
            if isinstance(raw_input, PromptMessageExtended):
                prompt_label, structured_attachments = build_user_message_display([raw_input])
                attachment_labels = structured_attachments or []
                if raw_input.role == "user":
                    authored_text = raw_input.first_text()
            turn = self.reducer.begin_turn(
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
                if isinstance(target_agent, BackgroundWakeCapable):
                    if is_wake:
                        target_agent.background_wake.record_wake_turn()
                    elif authored_text is not None and not is_hc_message(authored_text):
                        target_agent.background_wake.reset_wake_budget()
                # The turn, not an individual inference or tool call, owns this input path.
                turn.accepts_mid_turn_input = (
                    target_agent is not None and target_agent_name == self.current_agent
                )
                if turn.accepts_mid_turn_input:
                    self.store.notify()
                input_source = (
                    queued_input_source(
                        target_agent,
                        self.reducer.take_mid_turn_messages,
                        on_background_wake=self.reducer.record_mcp_wake_delivery,
                        reserve_steer=self.reducer.reserve_steer,
                    )
                    if turn.accepts_mid_turn_input
                    else nullcontext()
                )
                sig = inspect.signature(self.send_func)
                # Drain idle warming before the runner reads usage offsets or
                # installs the foreground request and stream observers.
                async with self.idle_cache_warming.foreground():
                    with input_source:
                        if len(sig.parameters) >= 2:
                            res = await self.send_func(send_payload, target_agent_name)
                        else:
                            res = await self.send_func(send_payload)
                if isinstance(res, str):
                    self.last_response = res
                    self.last_response_turn_id = turn.turn_id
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
