"""Live CommandIO adapter, MCP Elicitation schema normalization, and slash-command dispatch."""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, redirect_stderr, suppress
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from rich.text import Text

from fast_agent.command_actions.models import TerminalInteractionUnavailable
from fast_agent.commands.context import AgentProvider, CommandContext, StaticAgentProvider
from fast_agent.commands.results import CommandMessage, CommandOutcome
from fast_agent.config import get_settings
from fast_agent.types.view_mode import (
    DEFAULT_VIEW_MODE,
    VIEW_MODE_NAMES,
    VIEW_MODES,
    LiveDetailLevel,
)
from fast_agent.ui.command_payloads import (
    A2ACommand,
    AttachCommand,
    ClearCommand,
    ClearSessionsCommand,
    CommandError,
    CommandPayload,
    CompactCommand,
    CreateSessionCommand,
    DiscoverCommand,
    EventsCommand,
    ForkSessionCommand,
    HashAgentCommand,
    ImageGenCommand,
    InterruptCommand,
    ListSkillsCommand,
    ListToolsCommand,
    McpCacheCommand,
    McpConnectCommand,
    McpListCommand,
    ModelSwitchCommand,
    PinSessionCommand,
    ResumeSessionCommand,
    ShellCommand,
    ShowMcpStatusCommand,
    SkillsCommand,
    SwitchAgentCommand,
    SwitchSessionCommand,
    TitleSessionCommand,
    UnknownCommand,
    UnpinSessionCommand,
    WarmCommand,
)
from fast_agent.ui.live.draft_tokens import (
    _DRAFT_TOKEN_RE as _DRAFT_TOKEN_RE,
)
from fast_agent.ui.live.draft_tokens import (
    DraftToken as DraftToken,
)
from fast_agent.ui.live.draft_tokens import (
    _local_attachment_exists as _local_attachment_exists,
)
from fast_agent.ui.live.draft_tokens import (
    draft_token_style_slot as draft_token_style_slot,
)
from fast_agent.ui.live.draft_tokens import (
    extract_mentioned_paths as extract_mentioned_paths,
)
from fast_agent.ui.live.draft_tokens import (
    format_draft_pill as format_draft_pill,
)
from fast_agent.ui.live.draft_tokens import (
    is_leading_file_mention as is_leading_file_mention,
)
from fast_agent.ui.live.draft_tokens import (
    resolve_missing_draft_file_refs as resolve_missing_draft_file_refs,
)
from fast_agent.ui.live.draft_tokens import (
    scan_draft_tokens as scan_draft_tokens,
)
from fast_agent.ui.live.history_formatters import (
    _extract_history_assistant_text as _extract_history_assistant_text,
)
from fast_agent.ui.live.history_formatters import (
    _extract_history_user_text as _extract_history_user_text,
)
from fast_agent.ui.live.history_formatters import (
    _fmt_ms_compact as _fmt_ms_compact,
)
from fast_agent.ui.live.history_formatters import (
    _format_history_overview_markdown as _format_history_overview_markdown,
)
from fast_agent.ui.live.history_formatters import (
    _format_history_turn_markdown as _format_history_turn_markdown,
)
from fast_agent.ui.live.history_formatters import (
    _format_usage_report_markdown as _format_usage_report_markdown,
)
from fast_agent.ui.live.history_formatters import (
    _safe_fence as _safe_fence,
)
from fast_agent.ui.live.history_formatters import (
    _truncate_lines_and_chars as _truncate_lines_and_chars,
)
from fast_agent.ui.live.model import (
    AssistantProseItem,
    ElicitationFieldSpec,
    ElicitationResponsePayload,
    ImageBlockItem,
    LifecycleNoticeItem,
    LivePhase,
    SessionActivityStore,
    TurnRecord,
    UserPromptItem,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.styles import (
    render_trusted_markup_ansi16,
    sanitize_display_text,
    sanitize_rich_text_ansi16,
)
from fast_agent.ui.prompt.parser import parse_special_input, plugin_command_parts

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractContextManager

    from fast_agent.commands.handlers import events as events_handlers
    from fast_agent.commands.mcp_command_intents import ToolsCacheQuery
    from fast_agent.llm.usage_tracking import UsageAccumulator
    from fast_agent.skills.mcp_runtime import McpSkillListSkillsResult, McpSkillRuntimeManager
    from fast_agent.skills.models import SkillUpdateInfo
    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.events_picker import EventsPickerController
    from fast_agent.ui.live.composer_sheets import QueueSheet
    from fast_agent.ui.live.picker_sheets import ToolCapabilitySheet
    from fast_agent.ui.live.skill_sheet import SkillCapabilitySheet
    from fast_agent.ui.model_picker_common import ProviderActivation
    from fast_agent.ui.tool_capabilities import ToolEntry, ToolStagingResult


def parse_elicitation_schema(
    schema: dict[str, Any] | None,
    *,
    default_prompt: str = "",
) -> list[ElicitationFieldSpec]:
    """Convert an MCP Elicitation JSON Schema into normalized ``ElicitationFieldSpec`` items."""
    from fast_agent.human_input.elicitation_validation import parse_elicitation_field_specs

    return parse_elicitation_field_specs(schema, default_prompt=default_prompt)


def format_elicitation_result(
    payload: ElicitationResponsePayload,
    *,
    has_schema: bool,
) -> str:
    """Format an inline ``ElicitationResponsePayload`` for ``elicitation_handler.py``."""
    if payload.action == "accept":
        data = payload.data or {}
        if has_schema:
            return json.dumps(data)
        return str(data.get("response", ""))
    if payload.action == "decline":
        return "__DECLINED__"
    if payload.action == "disable_server":
        return "__DISABLE_SERVER__"
    return "__CANCELLED__"


class LiveCommandIO:
    """``CommandIO`` implementation bridging shared command handlers into the live UI."""

    def __init__(
        self,
        *,
        store: SessionActivityStore | None = None,
        reducer: ActivityReducer | None = None,
        emit_callback: Callable[[CommandMessage], Awaitable[None] | None] | None = None,
        prompt_text_callback: (
            Callable[[str, str | None, bool], Awaitable[str | None]] | None
        ) = None,
        prompt_selection_callback: (
            Callable[[str, Sequence[str], bool, str | None], Awaitable[str | None]] | None
        ) = None,
        run_sheet_callback: Callable[[Any], Awaitable[Any]] | None = None,
        interactive_shell_callback: Callable[[ShellCommand], Awaitable[Any]] | None = None,
        terminal_interaction_callback: Callable[[], AbstractContextManager[None]] | None = None,
        terminal_width_provider: Callable[[], int] | None = None,
        agent_name: str = "fast-agent",
    ) -> None:
        self.store = store
        self.reducer: ActivityReducer | None = (
            reducer
            if reducer is not None
            else (ActivityReducer(store) if store is not None else None)
        )
        self._emit_callback = emit_callback
        self._prompt_text_callback = prompt_text_callback
        self._prompt_selection_callback = prompt_selection_callback
        self._run_sheet_callback = run_sheet_callback
        self._interactive_shell_callback = interactive_shell_callback
        self._terminal_interaction_callback = terminal_interaction_callback
        self._terminal_width_provider = terminal_width_provider
        self.agent_name = agent_name
        self.emitted_messages: list[CommandMessage] = []
        self._suppress_history_overview: bool = False
        self._recent_models: list[str] = []
        self._last_selected_model: str | None = None
        self._session_manager: Any | None = None
        self._is_turn_active_fn: Callable[[], bool] | None = None

    @property
    def prompt_text_callback(
        self,
    ) -> Callable[[str, str | None, bool], Awaitable[str | None]] | None:
        return self._prompt_text_callback

    @property
    def has_sheet_host(self) -> bool:
        return self._run_sheet_callback is not None

    @property
    def terminal_width(self) -> int:
        if self._terminal_width_provider is not None:
            with suppress(Exception):
                return max(40, int(self._terminal_width_provider()))
        return max(40, shutil.get_terminal_size((80, 24)).columns)

    async def run_sheet(self, sheet: Any) -> Any:
        if self._run_sheet_callback is None:
            return None
        return await self._run_sheet_callback(sheet)

    def terminal_interaction(self) -> AbstractContextManager[None]:
        if self._terminal_interaction_callback is None:
            raise TerminalInteractionUnavailable("This live session cannot hand off the terminal.")
        return self._terminal_interaction_callback()

    async def run_interactive_shell(self, payload: ShellCommand) -> Any:
        if self._interactive_shell_callback is None:
            return None
        return await self._interactive_shell_callback(payload)

    async def pick_tools(self, surface: Any) -> Sequence[str] | None:
        if self._run_sheet_callback is None:
            return None
        from fast_agent.ui.live.picker_sheets import ToolCapabilitySheet
        from fast_agent.ui.tool_capabilities import ToolStagingResult, build_tool_capability_model

        discovered = self.store.discovered_tools if self.store is not None else ()
        model = build_tool_capability_model(None, surface, discovered=discovered)
        res = await self._run_sheet_callback(ToolCapabilitySheet(model, intent="stage"))
        if isinstance(res, ToolStagingResult):
            return res.added or None
        return None

    async def pick_events(
        self,
        *,
        manager: Any,
        descriptors_by_server: Any,
        is_turn_active: Callable[[], bool] | None = None,
    ) -> events_handlers.EventsPickerResult | None:
        if self._run_sheet_callback is None:
            return None
        from fast_agent.ui.live.picker_sheets import EventsPickerSheet

        turn_active_fn = is_turn_active if is_turn_active is not None else self._is_turn_active_fn
        return await self._run_sheet_callback(
            EventsPickerSheet(
                manager=manager,
                descriptors_by_server=descriptors_by_server,
                is_turn_active=turn_active_fn,
            )
        )

    async def emit(self, message: CommandMessage) -> None:
        self.emitted_messages.append(message)
        if self._emit_callback is not None:
            result = self._emit_callback(message)
            if result is not None:
                await result
            return
        if self.store is None:
            return
        self._append_to_store(message)

    def _get_or_create_cmd_turn(self, agent_name: str) -> TurnRecord:
        assert self.store is not None
        now = time.monotonic()
        turn_kwargs: dict[str, Any] = {
            "turn_id": f"cmdturn-{uuid.uuid4().hex[:8]}",
            "turn_number": 0,
            "agent_name": agent_name,
            "phase": "done",
            "started_at": now,
            "ended_at": now,
        }
        if any(f.name == "kind" for f in fields(TurnRecord)):
            turn_kwargs["kind"] = "command"
        cmd_turn = TurnRecord(**turn_kwargs)
        self.store.append_turn(cmd_turn)
        return cmd_turn

    def _record_command_image(
        self,
        *,
        agent_name: str,
        data: bytes,
        mime_type: str,
        label: str,
        uri: str | None,
        caption: str,
        width: int | str | None = None,
        height: int | str | None = None,
        target_turn: TurnRecord | None = None,
    ) -> TurnRecord | None:
        assert self.store is not None
        if self.reducer is not None and target_turn is None:
            item = self.reducer.record_command_image(
                data,
                mime_type,
                label=label,
                uri=uri,
                agent_name=agent_name,
                notify=False,
            )
            if caption:
                item.caption = sanitize_display_text(caption, preserve_newlines=False)
            if width is not None:
                item.width = width
            if height is not None:
                item.height = height
            return self.store.turns[-1] if self.store.turns else None
        if target_turn is None:
            target_turn = self._get_or_create_cmd_turn(agent_name)
        img_item = ImageBlockItem(
            item_id=f"cmd-img-{uuid.uuid4().hex[:8]}",
            turn_id=target_turn.turn_id,
            data=data,
            mime_type=mime_type,
            label=sanitize_display_text(label, preserve_newlines=False),
            uri=sanitize_display_text(uri, preserve_newlines=False) if uri else None,
            caption=sanitize_display_text(caption, preserve_newlines=False),
            width=width,
            height=height,
        )
        self.store.register_item(target_turn, img_item)
        return target_turn

    def _record_command_markdown(
        self,
        *,
        agent_name: str,
        markdown_text: str,
        plain_text: str,
        rich_text: Text | None = None,
        target_turn: TurnRecord | None = None,
    ) -> TurnRecord | None:
        assert self.store is not None
        if rich_text is None and self.reducer is not None and target_turn is None:
            self.reducer.record_command_markdown(
                markdown_text,
                agent_name=agent_name,
                notify=False,
            )
            return self.store.turns[-1] if self.store.turns else None
        if target_turn is None:
            target_turn = self._get_or_create_cmd_turn(agent_name)
        from fast_agent.ui.live.reducer import _extract_code_fences

        item = AssistantProseItem(
            item_id=f"cmd-{uuid.uuid4().hex[:8]}",
            turn_id=target_turn.turn_id,
            agent_name=agent_name,
            markdown_text=markdown_text,
            plain_text=plain_text,
            code_fences=[] if rich_text is not None else _extract_code_fences(markdown_text),
            streaming=False,
            finalized=True,
            rich_text=rich_text,
        )
        self.store.register_item(target_turn, item)
        return target_turn

    def _record_command_notice(
        self,
        *,
        agent_name: str,
        kind: Literal["info", "warning", "error"],
        notice_text: str,
    ) -> None:
        assert self.store is not None
        active_turn = self.store.active_turn
        if self.reducer is not None:
            if active_turn is None and not self.store.turns:
                self.reducer.add_notice(kind, notice_text)
            else:
                self.reducer.record_command_notice(kind, notice_text, agent_name=agent_name)
            return
        if active_turn is not None:
            notice = LifecycleNoticeItem(
                item_id=f"cmd-{uuid.uuid4().hex[:8]}",
                turn_id=active_turn.turn_id,
                kind=kind,
                message=notice_text,
            )
            self.store.register_item(active_turn, notice)
        elif self.store.turns:
            cmd_turn = self._get_or_create_cmd_turn(agent_name)
            notice = LifecycleNoticeItem(
                item_id=f"cmd-{uuid.uuid4().hex[:8]}",
                turn_id=cmd_turn.turn_id,
                kind=kind,
                message=notice_text,
            )
            self.store.register_item(cmd_turn, notice)
        else:
            self.store.pre_turn_notices.append(
                LifecycleNoticeItem(
                    item_id=f"cmd-{uuid.uuid4().hex[:8]}",
                    turn_id=None,
                    kind=kind,
                    message=notice_text,
                )
            )
        self.store.notify()

    def _append_to_store(self, message: CommandMessage) -> None:
        assert self.store is not None
        target_agent = message.agent_name or self.agent_name
        active_turn = self.store.active_turn
        plugin_images = message.metadata.get("plugin_images")
        plugin_base_dir = message.metadata.get("plugin_base_dir")
        target_turn: TurnRecord | None = active_turn

        if isinstance(plugin_images, list) and plugin_images:
            from fast_agent.ui.terminal_images.renderer import _artifact_from_plugin_image

            resolved_base = plugin_base_dir if isinstance(plugin_base_dir, Path) else Path.cwd()
            for img in plugin_images:
                art = _artifact_from_plugin_image(img, base_dir=resolved_base)
                if art is None:
                    continue
                target_turn = self._record_command_image(
                    agent_name=target_agent,
                    data=art.data,
                    mime_type=art.mime_type,
                    label=art.label,
                    uri=art.uri,
                    caption=getattr(img, "label", None) or art.label,
                    width=art.width,
                    height=art.height,
                    target_turn=target_turn,
                )
            self.store.notify()

        history_images = message.metadata.get("history_images")

        def _append_history_images(dest_turn: TurnRecord | None) -> None:
            if not isinstance(history_images, list) or not history_images:
                return
            for art in history_images:
                data = getattr(art, "data", None)
                if not isinstance(data, (bytes, bytearray)) or not data:
                    continue
                dest_turn = self._record_command_image(
                    agent_name=target_agent,
                    data=bytes(data),
                    mime_type=str(getattr(art, "mime_type", None) or "image/png"),
                    label=str(getattr(art, "label", "") or ""),
                    uri=str(art.uri) if getattr(art, "uri", None) else None,
                    caption="",
                    target_turn=dest_turn,
                )

        if message.verbatim:
            raw_verbatim = (
                message.text.plain if isinstance(message.text, Text) else str(message.text)
            ).strip("\n")
            if not raw_verbatim.strip():
                return
            max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", raw_verbatim)), default=2)
            fence = "`" * max(3, max_ticks + 1)
            header = f"**{message.title}**\n\n" if message.title else ""
            body = f"{header}{fence}markdown\n{raw_verbatim}\n{fence}"
            self._record_command_markdown(
                agent_name=target_agent,
                markdown_text=body,
                plain_text=raw_verbatim,
                target_turn=target_turn,
            )
            self.store.notify()
            return

        is_rich_markup = bool(message.metadata.get("rich_markup"))
        is_styled_text = isinstance(message.text, Text) and (
            not message.render_markdown or bool(message.text.spans)
        )
        if is_styled_text or is_rich_markup:
            rich_t = (
                sanitize_rich_text_ansi16(message.text)
                if isinstance(message.text, Text)
                else render_trusted_markup_ansi16(str(message.text))
            )
            plain_rich = rich_t.plain.strip("\n")
            if not plain_rich.strip():
                return
            if rich_t.plain != plain_rich:
                lead = len(rich_t.plain) - len(rich_t.plain.lstrip("\n"))
                rich_t = rich_t[lead : lead + len(plain_rich)]
            if message.title:
                titled = Text()
                titled.append(f"{message.title}\n\n", style="bold")
                titled.append_text(rich_t)
                rich_t = sanitize_rich_text_ansi16(titled)
                plain_rich = rich_t.plain
            self._record_command_markdown(
                agent_name=target_agent,
                markdown_text=plain_rich,
                plain_text=plain_rich,
                rich_text=rich_t,
                target_turn=target_turn,
            )
            self.store.notify()
            return

        if message.render_markdown:
            raw_text = (
                message.text.plain.strip()
                if isinstance(message.text, Text)
                else str(message.text).strip()
            )
        else:
            raw_text = message.plain_text().strip()
        plain = message.plain_text().strip()
        if not plain and message.title:
            plain = message.title
            raw_text = message.title
        if not plain:
            return

        if message.render_markdown or "\n" in plain:
            header = f"**{message.title}**\n\n" if message.title else ""
            body = f"{header}{raw_text}"
            target_turn = self._record_command_markdown(
                agent_name=target_agent,
                markdown_text=body,
                plain_text=plain,
                target_turn=target_turn,
            )
            _append_history_images(target_turn)
            self.store.notify()
            return

        _append_history_images(target_turn)
        notice_text = f"{message.title}: {plain}" if message.title else plain
        self._record_command_notice(
            agent_name=target_agent,
            kind=self._channel_to_notice_kind(message.channel),
            notice_text=notice_text,
        )

    @staticmethod
    def _channel_to_notice_kind(
        channel: str,
    ) -> Literal["info", "warning", "error"]:
        if channel == "warning":
            return "warning"
        if channel == "error":
            return "error"
        return "info"

    async def prompt_text(
        self,
        prompt: str,
        *,
        default: str | None = None,
        allow_empty: bool = True,
    ) -> str | None:
        if self._prompt_text_callback is not None:
            return await self._prompt_text_callback(prompt, default, allow_empty)
        return None

    async def prompt_selection(
        self,
        prompt: str,
        *,
        options: Sequence[str],
        allow_cancel: bool = False,
        default: str | None = None,
    ) -> str | None:
        if self._prompt_selection_callback is not None:
            return await self._prompt_selection_callback(prompt, options, allow_cancel, default)
        return None

    async def prompt_selection_sheet(
        self,
        title: str,
        *,
        items: Sequence[Any],
        allow_cancel: bool = False,
        default: str | None = None,
    ) -> str | None:
        if not self.has_sheet_host:
            return None
        from fast_agent.ui.live.sheet_host import ListItem, ListSheet

        list_items = [
            ListItem(
                key=str(item.value),
                label=str(item.label or item.value),
                value=str(item.value),
                meta=str(item.meta or ""),
            )
            for item in items
        ]
        if not list_items:
            return None
        return await self.run_sheet(
            ListSheet(
                title,
                list_items,
                allow_cancel=allow_cancel,
                default_key=default,
            )
        )

    def record_recent_model(self, model_spec: str) -> None:
        """Record a successfully switched model spec into session-scoped recents."""
        cleaned = model_spec.strip()
        if not cleaned:
            return
        if self.store is not None:
            self.store.record_recent_model(cleaned)
        self._recent_models = [
            cleaned,
            *(m for m in self._recent_models if m != cleaned),
        ][:12]

    def _collect_recent_models(self) -> tuple[str, ...]:
        seen: list[str] = []

        def _add(model_spec: str | None) -> None:
            if not model_spec:
                return
            cleaned = str(model_spec).strip()
            if cleaned and cleaned not in seen:
                seen.append(cleaned)

        if self.store is not None:
            for spec in self.store.recent_models:
                _add(spec)
        for spec in self._recent_models:
            _add(spec)
        # Only recorded selections identify a route. The status bar and session
        # metadata can contain bare wire IDs shared by several providers.
        return tuple(seen)

    async def activate_model_provider(self, activation: ProviderActivation) -> bool:
        from fast_agent.auth.providers import get_oauth_provider
        from fast_agent.core.exceptions import ProviderKeyError, format_fast_agent_error
        from fast_agent.llm.provider_types import Provider

        if activation.provider == Provider.COPILOT:
            import httpx

            from fast_agent.auth.credentials import save_oauth_credential
            from fast_agent.config import CopilotSettings
            from fast_agent.llm.provider.copilot.broker import CopilotBroker
            from fast_agent.llm.provider.copilot.oauth import (
                COPILOT_PROVIDER_ID,
                poll_copilot_device_code,
                request_copilot_device_code,
            )

            payload = get_settings().model_dump()
            copilot_settings = CopilotSettings.model_validate(payload.get("copilot") or {})
            broker = CopilotBroker(copilot_settings)

            async def _run_copilot_login() -> bool:
                if await broker.has_credentials():
                    return True
                if "COPILOT_GITHUB_TOKEN" in os.environ:
                    raise ProviderKeyError(
                        "Copilot environment credential is unavailable.",
                        "Check COPILOT_GITHUB_TOKEN or unset it to use saved OAuth credentials. "
                        "Device login will not replace an explicit environment token.",
                    )
                await self.emit(
                    CommandMessage(
                        text="Starting GitHub Copilot device-code login… (Esc/Ctrl+C to cancel)",
                        channel="info",
                        agent_name=self.agent_name,
                    )
                )
                async with httpx.AsyncClient(
                    timeout=30, follow_redirects=False, trust_env=False
                ) as client:
                    device = await request_copilot_device_code(client)
                    await self.emit(
                        CommandMessage(
                            text=(
                                f"Open {device.verification_uri} and enter code {device.user_code}."
                            ),
                            channel="info",
                            agent_name=self.agent_name,
                        )
                    )
                    credential = await poll_copilot_device_code(client, device)
                await asyncio.to_thread(save_oauth_credential, COPILOT_PROVIDER_ID, credential)
                if not await broker.has_credentials():
                    raise ProviderKeyError(
                        "Copilot credential is unavailable after GitHub login.",
                        "Check the fast-agent credential store and retry selection.",
                    )
                await self.emit(
                    CommandMessage(
                        text="GitHub Copilot login complete.",
                        channel="info",
                        agent_name=self.agent_name,
                    )
                )
                return True

            login_task = asyncio.create_task(_run_copilot_login())
            try:
                return await login_task
            except asyncio.CancelledError:
                login_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await login_task
                return False
            except ProviderKeyError as exc:
                await self.emit(
                    CommandMessage(
                        text=format_fast_agent_error(exc),
                        channel="error",
                        agent_name=self.agent_name,
                    )
                )
                return False
            except (EOFError, KeyboardInterrupt):
                await self.emit(
                    CommandMessage(
                        text="Copilot login cancelled.",
                        channel="warning",
                        agent_name=self.agent_name,
                    )
                )
                return False
            except Exception as exc:
                await self.emit(
                    CommandMessage(
                        text=f"Copilot activation failed: {exc}",
                        channel="error",
                        agent_name=self.agent_name,
                    )
                )
                return False

        handler = get_oauth_provider(activation.provider.config_name)
        await self.emit(
            CommandMessage(
                text=f"Starting {handler.display_name} OAuth login…",
                channel="info",
                agent_name=self.agent_name,
            )
        )

        def _login_quiet() -> None:
            captured = io.StringIO()
            with redirect_stderr(captured):
                handler.login()

        oauth_task = asyncio.create_task(asyncio.to_thread(_login_quiet))
        try:
            await oauth_task
        except asyncio.CancelledError:
            oauth_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await oauth_task
            return False
        except ProviderKeyError as exc:
            await self.emit(
                CommandMessage(
                    text=format_fast_agent_error(exc),
                    channel="error",
                    agent_name=self.agent_name,
                )
            )
            return False
        except (EOFError, KeyboardInterrupt):
            await self.emit(
                CommandMessage(
                    text=f"{handler.display_name} OAuth login cancelled.",
                    channel="warning",
                    agent_name=self.agent_name,
                )
            )
            return False
        except Exception as exc:
            await self.emit(
                CommandMessage(
                    text=f"{handler.display_name} OAuth login failed: {exc}",
                    channel="error",
                    agent_name=self.agent_name,
                )
            )
            return False

        await self.emit(
            CommandMessage(
                text=f"{handler.display_name} OAuth login complete.",
                channel="info",
                agent_name=self.agent_name,
            )
        )
        return True

    async def prompt_model_selection(
        self,
        *,
        initial_provider: str | None = None,
        default_model: str | None = None,
        is_turn_active: Callable[[], bool] | bool = False,
    ) -> str | None:
        self._last_selected_model = None
        if self.has_sheet_host:
            from fast_agent.paths import resolve_home_dir, resolve_settings_start_path
            from fast_agent.ui.live.model_picker_sheet import run_live_model_selection
            from fast_agent.ui.model_recents import load_recents

            settings = get_settings()
            config_path = getattr(settings, "_config_file", None)
            env_dir = resolve_settings_start_path(settings)
            home = None if settings._fast_agent_no_home else resolve_home_dir(settings)
            recents = await asyncio.to_thread(load_recents, home)
            kwargs: dict[str, Any] = {
                "config_path": config_path,
                "env_dir": env_dir,
                "initial_provider": initial_provider,
                "default_model": default_model,
                "recent_models": tuple(dict.fromkeys((*self._collect_recent_models(), *recents))),
                "activate_provider_fn": self.activate_model_provider,
                "agent_name": self.agent_name,
            }
            if "is_turn_active" in inspect.signature(run_live_model_selection).parameters:
                kwargs["is_turn_active"] = is_turn_active
            selected = await run_live_model_selection(self.run_sheet, **kwargs)
            self._last_selected_model = (
                selected.strip() if isinstance(selected, str) and selected.strip() else None
            )
            return selected

        prompt = "Model spec"
        if initial_provider:
            prompt = f"Model spec ({initial_provider})"
        selected = await self.prompt_text(prompt, default=default_model, allow_empty=False)
        self._last_selected_model = (
            selected.strip() if isinstance(selected, str) and selected.strip() else None
        )
        return selected

    async def prompt_argument(
        self,
        arg_name: str,
        *,
        description: str | None = None,
        required: bool = True,
    ) -> str | None:
        label = f"{arg_name}: {description}" if description else f"Enter {arg_name}"
        return await self.prompt_text(label, default=None, allow_empty=not required)

    async def display_history_turn(
        self,
        agent_name: str,
        turn: list[PromptMessageExtended],
        *,
        turn_index: int | None = None,
        total_turns: int | None = None,
    ) -> None:
        heading = f"History turn {turn_index or '?'}"
        if total_turns:
            heading += f" of {total_turns}"
        body, artifacts = _format_history_turn_markdown(turn)
        metadata: dict[str, Any] = {}
        if artifacts:
            metadata["history_images"] = artifacts
        await self.emit(
            CommandMessage(
                text=body or "(empty turn)",
                title=f"{heading} ({agent_name})",
                agent_name=agent_name,
                render_markdown=True,
                metadata=metadata,
            )
        )

    async def display_history_overview(
        self,
        agent_name: str,
        history: list[PromptMessageExtended],
        usage: UsageAccumulator | None = None,
    ) -> None:
        if self._suppress_history_overview:
            return
        body = _format_history_overview_markdown(agent_name, history, usage)
        await self.emit(
            CommandMessage(
                text=body,
                title=f"History ({agent_name})",
                agent_name=agent_name,
                render_markdown=True,
            )
        )

    async def display_usage_report(self, agents: dict[str, object]) -> None:
        body = _format_usage_report_markdown(agents)
        await self.emit(
            CommandMessage(
                text=body,
                title="Usage",
                render_markdown=True,
            )
        )

    async def display_system_prompt(
        self,
        agent_name: str,
        system_prompt: str,
        *,
        server_count: int = 0,
    ) -> None:
        title = f"System prompt ({agent_name}"
        if server_count:
            title += f", {server_count} MCP servers"
        title += ")"
        await self.emit(
            CommandMessage(
                text=system_prompt or "(empty system prompt)",
                title=title,
                agent_name=agent_name,
                render_markdown=True,
            )
        )


_FALLBACK_STATIC_PROVIDER = StaticAgentProvider()


def _resolve_agent_provider(prompt_provider: Any) -> AgentProvider:
    if prompt_provider is not None and hasattr(prompt_provider, "_agent"):
        return cast("AgentProvider", prompt_provider)
    return _FALLBACK_STATIC_PROVIDER


def _resolve_no_home(prompt_provider: Any) -> bool:
    if prompt_provider is None:
        return False
    return bool(
        getattr(prompt_provider, "no_home_mode", getattr(prompt_provider, "_no_home_mode", False))
    )


_VIEW_USAGE = f"/view {'|'.join(VIEW_MODES)}"

LIVE_EXTRA_COMMANDS: dict[str, str] = {
    "image-gen": "Configure built-in image generation (/image-gen [auto|off|status|<model>])",
    "copy": "Copy latest code or response block (picker when multiple; Alt+Y)",
    "clear": "Clear conversation history and transcript",
    "inspector": "Toggle live inspector drawer (F4)",
    "view": f"Set View Mode: {', '.join(VIEW_MODES)} (F3)",
    "queue": "Inspect, reorder, edit, or drop queued mid-turn inputs (Alt+Q)",
    "status": "Show live session status summary",
    "exit": "Exit fast-agent",
    "quit": "Exit fast-agent",
}


def collect_prompt_history(
    history: Sequence[str],
    store: SessionActivityStore,
) -> list[str]:
    """Collect user prompts from transcript ``UserPromptItem`` entries plus session ``history``."""
    from fast_agent.integrations.hc_children import is_hc_message

    out: list[str] = []
    for turn in store.turns:
        for item in turn.items:
            if (
                isinstance(item, UserPromptItem)
                and isinstance(item.text, str)
                and item.text.strip()
                and not is_hc_message(item.text)
            ):
                out.append(item.text)
    out.extend(history)
    return out


def history_initial_query_for_draft(draft: str) -> str:
    """Seed Ctrl+R history search only when the draft is a single short token."""
    stripped = draft.strip()
    if stripped and len(stripped) <= 24 and " " not in stripped and "\n" not in draft:
        return stripped
    return ""


def create_queue_sheet(
    store: SessionActivityStore,
    reducer: ActivityReducer | None = None,
) -> QueueSheet:
    """Construct a live-safe ``QueueSheet`` keyed by ``queue_id``."""
    from fast_agent.ui.live.composer_sheets import QueueSheet

    editor = reducer if reducer is not None else ActivityReducer(store)
    return QueueSheet(
        lambda: store.queued_inputs,
        on_pop_by_id=editor.remove_queued_input_by_id,
        on_reorder_by_id=editor.reorder_queued_input_by_id,
        on_restore=editor.insert_queued_input,
    )


def _live_help_markdown(
    mode: Literal["fullscreen", "scrollback"] = "scrollback",
    *,
    plugin_keymap: Any | None = None,
) -> str:
    common_cmds = (
        "- Input (`Ctrl+T` toggles multiline): in normal mode, `Enter` sends and `Ctrl+J` inserts a newline; in multiline mode, `Enter` inserts a newline and `Ctrl+J` sends.\n"
        "- `/clear` clear transcript · `/inspector` or `F4` toggle inspector · `/copy` or `Ctrl+Y` copy latest · `/queue` or `Alt+Q` mid-turn queue · `/exit` quit\n"
        f"- View Mode: `{_VIEW_USAGE}` (default: {VIEW_MODE_NAMES[DEFAULT_VIEW_MODE]}) · `F3` or `Ctrl+x 3` cycles forward · `Shift+F3` cycles backwards\n"
        "- Model references: `^m:` / `^model:` or `Ctrl+Space` after “model ” · `^delegate:` Herdr snippet · `Ctrl+x i` insert a model · `Ctrl+x m` switch chat model\n"
        "- Herdr terminals: `^h:` / `^herdr:` · `Tab` insert address · `Ctrl+P` peek · `Ctrl+G` go to\n"
        "- Composer & search: `Alt+T` stage `^tool:` functions · `Ctrl+P` find file · `Ctrl+R` history search · `Ctrl+E` external editor · `Tab` / `Ctrl+Space` complete · `Ctrl+A` attach file as `^file:` · `Ctrl+W` pop path segment · `F10` clear attachments\n"
        "- MCP: `/mcp` servers · `/mcp cache` tool catalog cache · `/mcp connect <target> [--name <n>]` (alias `/connect`) · `/mcp attach|disconnect|reconnect <server>` · `/a2a` remote agents\n"
        "- Standard commands: `/model` / `/model switch`, `/image-gen`, `/tools` / `/tools select`, `/a2a`, `/tasks`, `/events`, `/process`, `/skills`, `/session`, `/compact`, `/warm`, `/prompts`, `/system`, `/usage`, `/subagents`, `/card`, `/agent`, `/plugins` (`/plugins review`), `/reload`, `/attach`, `!` / `!cmd` / `!!` / `!!!cmd`\n"
        "- Model shortcuts: `Shift+Tab` service tier · `F5` agent mode · `F6` reasoning · `F7` verbosity · `F8` web search · `F9` web fetch\n"
    )
    newline_aliases = (
        "- Newline shortcuts: `Shift+Enter` and `Alt+Enter` (`Option+Enter` on Mac) insert a newline in either mode when reported distinctly. So does a distinct `Ctrl+M`.\n"
        "  Legacy terminal input often merges `Ctrl+M` with `Enter`, so its existing mode-dependent `Enter` behavior is preserved.\n"
    )
    plugin_line = ""
    bindings = getattr(plugin_keymap, "bindings", None)
    if bindings:
        from fast_agent.ui.live.plugin_keymap import format_key_sequence

        parts = [f"`{format_key_sequence(b.sequence)}` `{b.command}`" for b in bindings]
        plugin_line = "\n- Plugin shortcuts: " + " · ".join(parts)
    if mode == "scrollback":
        return (
            "Live stream commands & keys:\n"
            + common_cmds
            + newline_aliases
            + "- Keys: `Ctrl+O` full-screen view · `Ctrl+Z` undo · `Alt+R` reflow · `Ctrl+L` redraw · `Esc` stop/close"
            + plugin_line
        )
    return (
        "Live transcript / workbench commands & keys:\n"
        + common_cmds
        + newline_aliases
        + "- Keys: `Ctrl+O` stream view · `Shift+Up` focus transcript · `F4` inspector · `Ctrl+Y` copy latest · `Alt+Y` copy picker · `Ctrl+L` clear screen · `Ctrl+G`/`F5` cycle agent · `Esc` stop/close"
        + plugin_line
    )


@dataclass(slots=True)
class LiveSlashOutcome:
    """Typed result of ``dispatch_live_slash_command`` with dict-like access compatibility."""

    handled: bool = True
    should_exit: bool = False
    switch_agent: str | None = None
    available_agents: list[str] | None = None
    send_message: str | None = None
    buffer_prefill: str | None = None
    append_prefill: bool = False
    tool_staging: ToolStagingResult | None = None
    stop_turn: bool = False
    disclosure: LiveDetailLevel | None = None
    toast: str | None = None
    copy_latest: bool = False
    toggle_inspector: bool = False
    shell_exit_code: int = 0
    requeue_text: str | None = None
    refresh_plugin_keymap: bool = False
    clear_review_rules: bool = False


_LIVE_SLASH_OUTCOME_FIELDS: frozenset[str] = frozenset(f.name for f in fields(LiveSlashOutcome))


async def _emit_outcome(
    io: LiveCommandIO,
    outcome: CommandOutcome,
    *,
    extra: dict[str, Any] | None = None,
) -> LiveSlashOutcome:
    for msg in outcome.messages:
        await io.emit(msg)
    kwargs: dict[str, Any] = {
        "handled": outcome.handled,
        "should_exit": bool(outcome.halt_loop),
        "switch_agent": outcome.switch_agent,
        "send_message": None,
        "buffer_prefill": outcome.buffer_prefill,
    }
    if extra:
        for key, value in extra.items():
            if key in _LIVE_SLASH_OUTCOME_FIELDS:
                kwargs[key] = value
    return LiveSlashOutcome(**kwargs)


_DEFER_ACTIVE_TURN_WARNING = (
    "Wait for the active turn to finish (or press Esc) before running this command."
)


def _defer_active_turn_outcome() -> CommandOutcome:
    outcome = CommandOutcome()
    outcome.add_message(_DEFER_ACTIVE_TURN_WARNING, channel="warning")
    return outcome


async def _handle_live_mcp_status(
    context: CommandContext,
    *,
    prompt_provider: Any,
    agent_name: str,
    open_cache: bool = False,
    is_turn_active: Callable[[], bool] | bool = False,
    extra_meta: dict[str, Any] | None = None,
) -> CommandOutcome:
    from fast_agent.commands.handlers import mcp_runtime as mcp_runtime_handlers

    turn_active_fn: Callable[[], bool] = (
        is_turn_active if callable(is_turn_active) else (lambda: bool(is_turn_active))
    )
    outcome = CommandOutcome()
    agent_obj: Any = None
    with suppress(Exception):
        agent_obj = context.agent_provider._agent(agent_name)

    # Cache inspection must never initialize a cold server. Agents without a
    # local diagnostics reader can still show the metadata-only report.
    status_method = "get_local_server_status" if open_cache else "get_server_status"
    read_status = getattr(agent_obj, status_method, None)
    if (
        isinstance(context.io, LiveCommandIO)
        and context.io.has_sheet_host
        and callable(read_status)
    ):
        agg = getattr(agent_obj, "aggregator", None)

        with suppress(Exception):
            statuses = await read_status()
            if isinstance(statuses, dict):
                from fast_agent.ui.live.mcp_inspector import (
                    render_mcp_report_text,
                    template_expects_server_instructions,
                )
                from fast_agent.ui.live.picker_sheets import McpServerSheet

                tmpl_expected = template_expects_server_instructions(agent_obj)

                async def _reconnect(srv: str) -> str | None:
                    rec_out = await mcp_runtime_handlers.handle_mcp_reconnect(
                        context,
                        manager=prompt_provider,
                        agent_name=agent_name,
                        server_name=srv,
                        attached_keys=getattr(agg, "attached_server_keys", None),
                    )
                    for m in rec_out.messages:
                        txt = m.plain_text().strip()
                        if m.channel in ("warning", "error"):
                            raise RuntimeError(txt)
                        if txt:
                            return txt
                    return f"reconnected {srv}"

                has_surfaces = callable(getattr(agent_obj, "cached_mcp_tool_surfaces", None))
                store = context.io.store

                async def _read_tools(srv: str) -> tuple[ToolEntry, ...]:
                    from fast_agent.commands.tool_summaries import build_tools_listing
                    from fast_agent.ui.tool_capabilities import build_tool_capability_model

                    surface = (await agent_obj.cached_mcp_tool_surfaces()).get(srv)
                    if surface is None:
                        return ()
                    listing = build_tools_listing(agent_obj, surface)
                    model = build_tool_capability_model(
                        listing,
                        surface,
                        discovered=store.discovered_tools if store is not None else (),
                    )
                    # Keep the function signature and staging target for shared tools,
                    # but also show why the model receives the direct tool.
                    direct = {e.name: e for e in model.entries if e.tier == "sent"}
                    functions = [e for e in model.entries if e.tier in ("callable", "searchable")]
                    for index, entry in enumerate(functions):
                        if sent := direct.pop(entry.name, None):
                            functions[index] = replace(
                                entry, direct_reason=sent.direct_reason or "sent to model"
                            )
                    return (*direct.values(), *functions)

                list_prompts_fn: Callable[[str], Awaitable[Sequence[Any]]] | None = None
                if callable(getattr(agent_obj, "list_prompts", None)):

                    async def _list_prompts(srv: str) -> Sequence[Any]:
                        mapping = await agent_obj.list_prompts(namespace=srv)
                        if not isinstance(mapping, Mapping):
                            return ()
                        if srv in mapping:
                            return list(mapping[srv] or ())
                        items: list[Any] = []
                        for entries in mapping.values():
                            if entries:
                                items.extend(entries)
                        return items

                    list_prompts_fn = _list_prompts

                async def _cache_action(query: ToolsCacheQuery) -> str:
                    from fast_agent.commands.handlers.tools import apply_tool_cache_change

                    assert agg is not None
                    return str(
                        await apply_tool_cache_change(agg, query, compact=True, selected=True)
                    )

                has_agg_resources = agg is not None and callable(
                    getattr(agg, "server_supports_feature", None)
                )
                has_agent_resources = callable(getattr(agent_obj, "list_resources", None))
                list_resources_fn: Callable[[str], Awaitable[Sequence[Any]]] | None = None
                if has_agg_resources or has_agent_resources:

                    async def _list_resources(srv: str) -> Sequence[Any]:
                        cur_agg = getattr(agent_obj, "aggregator", None)
                        if cur_agg is not None and callable(
                            getattr(cur_agg, "server_supports_feature", None)
                        ):
                            from fast_agent.mcp import aggregator_resources

                            resolve_key = getattr(cur_agg, "resolve_server_key", None)
                            server_key = resolve_key(srv) if callable(resolve_key) else srv
                            resources, templates = await asyncio.gather(
                                aggregator_resources.list_resources_from_server(
                                    cur_agg, server_key
                                ),
                                aggregator_resources.list_resource_templates_from_server(
                                    cur_agg, server_key
                                ),
                            )
                            return [*resources, *templates]
                        list_res = getattr(agent_obj, "list_resources", None)
                        if callable(list_res):
                            mapping = await list_res(namespace=srv)
                            if not isinstance(mapping, Mapping):
                                return ()
                            if srv in mapping:
                                return list(mapping[srv] or ())
                            items: list[Any] = []
                            for entries in mapping.values():
                                if entries:
                                    items.extend(entries)
                            return items
                        return ()

                    list_resources_fn = _list_resources

                skill_runtime: McpSkillRuntimeManager | None = getattr(agg, "mcp_skills", None)
                if not getattr(getattr(agent_obj, "config", None), "mcp_skills", True):
                    skill_runtime = None

                def _require_attached(srv: str) -> None:
                    # Exact match: the runtime's lenient lookup could reach a neighbour.
                    if agg is None or srv not in agg.server_names:
                        raise RuntimeError(f"MCP server '{srv}' is not attached.")

                # The events property creates a manager. Defer that and the session
                # checkpoint until a server's Events tab is actually opened.
                has_events = inspect.getattr_static(agg, "events", None) is not None
                event_manager = None

                async def _load_events(srv: str) -> EventsPickerController:
                    from fast_agent.commands.handlers.events import persist_event_changes
                    from fast_agent.ui.events_picker import EventsPickerController

                    nonlocal event_manager
                    _require_attached(srv)
                    if event_manager is None:
                        assert agg is not None
                        event_manager = agg.events
                        await sheet_scope.enter_async_context(
                            persist_event_changes(context, agent_obj, event_manager)
                        )
                    descriptors = await event_manager.list_descriptors(srv, refresh=True)
                    return EventsPickerController(
                        manager=event_manager,
                        descriptors_by_server={srv: descriptors},
                        server_key=srv,
                    )

                async def _list_skills(srv: str, refresh: bool) -> McpSkillListSkillsResult:
                    assert skill_runtime is not None
                    _require_attached(srv)
                    if refresh:
                        skill_runtime.mark_stale(srv)
                    return await skill_runtime.list_skills(srv)

                async def _preview_skill(srv: str, uri: str) -> str:
                    assert skill_runtime is not None
                    _require_attached(srv)
                    return await skill_runtime.preview_skill_markdown(srv, uri)

                sheet = McpServerSheet(
                    statuses,
                    refresh_status=read_status,
                    reconnect_server=_reconnect,
                    cache_action=_cache_action if agg is not None else None,
                    read_context=getattr(agent_obj, "cached_mcp_tool_context", None),
                    read_tools=_read_tools if has_surfaces else None,
                    list_prompts=list_prompts_fn,
                    list_resources=list_resources_fn,
                    load_events=_load_events if has_events else None,
                    event_snapshot=getattr(agg, "event_server_snapshot", None),
                    list_skills=_list_skills if skill_runtime else None,
                    preview_skill=_preview_skill if skill_runtime else None,
                    is_skill_active=skill_runtime.is_skill_active if skill_runtime else None,
                    template_expected=tmpl_expected,
                    is_turn_active=turn_active_fn,
                )
                if open_cache:
                    await sheet.open_cache()
                async with AsyncExitStack() as sheet_scope:
                    followup = await context.io.run_sheet(sheet)
                if (
                    followup == "/tools"
                    and extra_meta is not None
                    and (tool := sheet.current_tool())
                ):
                    tools = await build_live_tool_capability_sheet(
                        prompt_provider, agent_name, store=store, is_turn_active=turn_active_fn
                    )
                    if tools is not None:
                        tools.focus_tool(tool)
                        return await _run_live_tool_sheet(context.io, tools, extra_meta)
                if isinstance(followup, str) and followup.startswith("@print:"):
                    if turn_active_fn():
                        return _defer_active_turn_outcome()
                    target_srv = followup[len("@print:") :].strip()
                    latest_statuses = await read_status()
                    report = render_mcp_report_text(
                        latest_statuses if isinstance(latest_statuses, dict) else statuses,
                        template_expected=tmpl_expected,
                        only=target_srv or None,
                    )
                    outcome.add_message(
                        f"```\n{report}\n```",
                        agent_name=agent_name,
                        render_markdown=True,
                    )
                    return outcome
                if isinstance(followup, str) and followup.startswith("@prefill:"):
                    outcome.buffer_prefill = followup[len("@prefill:") :]
                    return outcome
                if isinstance(followup, str) and followup.strip() and extra_meta is not None:
                    extra_meta["followup_command"] = followup.strip()
                return outcome

    if open_cache:
        return await _local_cache_report(context, agent_name, turn_active_fn())

    if turn_active_fn():
        return _defer_active_turn_outcome()

    if agent_obj is not None and callable(getattr(agent_obj, "get_server_status", None)):
        with suppress(Exception):
            from fast_agent.ui.live.mcp_inspector import (
                render_mcp_report_text,
                template_expects_server_instructions,
            )

            statuses_fb = await agent_obj.get_server_status()
            if isinstance(statuses_fb, dict) and statuses_fb:
                rendered = render_mcp_report_text(
                    statuses_fb,
                    template_expected=template_expects_server_instructions(agent_obj),
                )
                if rendered and "No MCP status available" not in rendered:
                    outcome.add_message(
                        f"```\n{rendered}\n```",
                        agent_name=agent_name,
                        render_markdown=True,
                    )
                    return outcome
    return await mcp_runtime_handlers.handle_mcp_list(
        context, manager=prompt_provider, agent_name=agent_name
    )


def _set_live_phase(
    store: SessionActivityStore | None,
    reducer: Any | None,
    phase: LivePhase,
    detail: str,
) -> None:
    if reducer is not None and hasattr(reducer, "set_phase"):
        reducer.set_phase(phase, detail)
        return
    if store is not None:
        store.world.phase = phase
        store.world.phase_detail = detail
        store.notify()


async def _handle_live_mcp_connect(
    payload: McpConnectCommand,
    *,
    raw_input: str = "",
    context: CommandContext,
    prompt_provider: Any,
    current_agent: str,
    store: SessionActivityStore | None,
    reducer: Any | None = None,
) -> CommandOutcome:
    from fast_agent.commands.handlers import mcp_runtime as mcp_runtime_handlers

    outcome = CommandOutcome()
    is_bare_connect = raw_input.strip().lower() in ("/connect", "/mcp connect")
    if (
        is_bare_connect
        and isinstance(context.io, LiveCommandIO)
        and context.io.prompt_text_callback is not None
    ):
        entered = await context.io.prompt_text(
            "Connect MCP server (URL, npx/uvx command, or configured name)",
            allow_empty=False,
        )
        if not entered or not entered.strip():
            return outcome
        reparsed = parse_special_input(
            f"/connect {entered.strip()}"
            if payload.resolve_configured_name
            else f"/mcp connect {entered.strip()}"
        )
        if isinstance(reparsed, McpConnectCommand):
            payload = reparsed

    if payload.error:
        outcome.add_message(payload.error, channel="error", right_info="mcp")
        return outcome
    if payload.request is None:
        outcome.add_message("Connection target is required.", channel="error", right_info="mcp")
        return outcome

    from fast_agent.mcp.connect_targets import infer_server_name
    from fast_agent.mcp.oauth_prompt import resolve_live_oauth_callback_prompt

    request = payload.request
    label = request.target.server_name or infer_server_name(request.target)
    attached_before: set[str] = set()
    with suppress(Exception):
        attached_before = set(await prompt_provider.list_attached_mcp_servers(current_agent))

    oauth_shown = False
    prev_phase = store.world.phase if store is not None else "idle"
    prev_detail = store.world.phase_detail if store is not None else ""

    async def _on_progress(msg: str) -> None:
        nonlocal oauth_shown
        if msg.startswith("Open this link to authorize:"):
            auth_url = msg.split(":", 1)[1].strip()
            if auth_url:
                oauth_shown = True
                await context.io.emit(
                    CommandMessage(
                        text=f"**Open this link to authorize:**\n{auth_url}",
                        channel="info",
                        agent_name=current_agent,
                        render_markdown=True,
                    )
                )
                return
        _set_live_phase(store, reducer, "waiting", msg)

    _set_live_phase(store, reducer, "waiting", f"Connecting MCP server '{label}'…")

    try:
        connect_outcome = await mcp_runtime_handlers.handle_mcp_connect(
            context,
            manager=prompt_provider,
            agent_name=current_agent,
            request=request,
            resolve_configured_name=payload.resolve_configured_name,
            # The progress hook takes over OAuth with a URL-only handler for the
            # lifetime of the connection. Prefer the live sheet, including on step-up.
            on_progress=None if resolve_live_oauth_callback_prompt() else _on_progress,
        )
    except asyncio.CancelledError:
        if label and label not in attached_before:
            with suppress(Exception, asyncio.CancelledError):
                await prompt_provider.detach_mcp_server(current_agent, label)
        cancel_out = CommandOutcome()
        cancel_out.add_message("MCP connect cancelled.", channel="warning", right_info="mcp")
        return cancel_out
    finally:
        _set_live_phase(store, reducer, prev_phase, prev_detail)

    if oauth_shown:
        connect_outcome.messages = [
            m
            for m in connect_outcome.messages
            if not str(m.text).startswith("OAuth authorization link:")
        ]
    return connect_outcome


def _optional_session_manager(context: CommandContext) -> Any:
    try:
        return context.resolve_session_manager()
    except RuntimeError:
        return None


async def _try_execute_plugin_command(
    command_name: str,
    arguments: str,
    *,
    context: CommandContext,
    prompt_provider: Any,
    current_agent: str,
) -> CommandOutcome | None:
    if prompt_provider is None:
        return None
    from fast_agent.command_actions import (
        PluginCommandActionContext,
        PluginCommandActionRegistry,
        PluginRuntimeFacade,
    )
    from fast_agent.commands.handlers.plugins import (
        get_plugin_tools_state,
        set_plugin_tools_enabled,
    )
    from fast_agent.session.subagent_runs import with_hc_child_user_turn_usage

    get_agent = getattr(prompt_provider, "get_agent", None) or getattr(
        prompt_provider, "_agent", None
    )
    if not callable(get_agent):
        return None
    try:
        agent_obj = get_agent(current_agent)
    except Exception:
        return None
    if agent_obj is None:
        return None

    spec = None
    base_path: Path | None = None
    agent_cfg = getattr(agent_obj, "config", None)
    agent_cmds = getattr(agent_cfg, "commands", None) if agent_cfg is not None else None
    if agent_cmds is not None:
        spec = agent_cmds.get(command_name)
        source_path = getattr(agent_cfg, "source_path", None) if agent_cfg is not None else None
        if spec is not None and isinstance(source_path, Path):
            base_path = source_path.parent
    if spec is None:
        plugin_cmds = getattr(prompt_provider, "plugin_commands", None)
        if plugin_cmds is not None:
            spec = plugin_cmds.get(command_name)
            base_path = getattr(prompt_provider, "plugin_command_base_path", None)
    if spec is None:
        return None

    runtime = PluginRuntimeFacade(
        current_agent_name=getattr(agent_obj, "name", current_agent),
        attach_mcp_server_callback=prompt_provider.attach_mcp_server,
        detach_mcp_server_callback=prompt_provider.detach_mcp_server,
        list_attached_mcp_servers_callback=prompt_provider.list_attached_mcp_servers,
        list_configured_detached_mcp_servers_callback=(
            prompt_provider.list_configured_detached_mcp_servers
        ),
        get_plugin_tools_state_callback=lambda plugin_name: get_plugin_tools_state(
            context, plugin_name=plugin_name
        ),
        set_plugin_tools_enabled_callback=lambda plugin_name, enabled: set_plugin_tools_enabled(
            context, plugin_name=plugin_name, enabled=enabled
        ),
    )
    live_io = cast("LiveCommandIO", context.io)
    plugin_ctx = PluginCommandActionContext(
        command_name=command_name,
        arguments=arguments.strip(),
        agent=agent_obj,
        settings=context.settings,
        session_cwd=Path.cwd(),
        runtime=runtime,
        is_tui=True,
        terminal_interaction=live_io.terminal_interaction,
        run_sheet=live_io.run_sheet if live_io.has_sheet_host else None,
        user_turn_usage=with_hc_child_user_turn_usage(
            getattr(prompt_provider, "user_turn_usage", ()),
            _optional_session_manager(context),
        ),
    )
    registry = PluginCommandActionRegistry.from_specs({command_name: spec}, base_path=base_path)
    action_result = await registry.execute(command_name, plugin_ctx)
    if action_result is None:
        return CommandOutcome()
    outcome = CommandOutcome(
        buffer_prefill=action_result.buffer_prefill,
        switch_agent=action_result.switch_agent,
        requires_refresh=action_result.refresh_agents,
    )
    img_meta: dict[str, object] = {}
    if action_result.images:
        img_meta["plugin_images"] = list(action_result.images)
        img_meta["plugin_base_dir"] = plugin_ctx.session_cwd

    if action_result.markdown:
        outcome.add_message(
            action_result.markdown,
            render_markdown=True,
            markdown_styles=action_result.markdown_styles,
            metadata=img_meta or None,
        )
    elif action_result.message:
        outcome.add_message(
            action_result.message,
            metadata={**img_meta, "rich_markup": True},
        )
    elif img_meta:
        outcome.add_message("", metadata=img_meta)
    return outcome


def _format_shell_command_outcome(
    *,
    cmd: str,
    code: int,
    output: str,
    output_to_prompt: bool,
    include_output_fence: bool,
) -> CommandOutcome:
    import re

    outcome = CommandOutcome()
    if output_to_prompt:
        outcome.buffer_prefill = f"$ {cmd}\n{output}".strip() if output else f"$ {cmd}"
        outcome.add_message(
            f"`!{cmd}` exit {code} (copied output into prompt draft).",
            channel="info" if code == 0 else "warning",
            render_markdown=True,
        )
        return outcome
    body = f"**`$ {cmd}`** · exit {code}"
    if include_output_fence and output:
        max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", output)), default=2)
        fence = "`" * max(3, max_ticks + 1)
        body += f"\n\n{fence}text\n{output}\n{fence}"
    outcome.add_message(
        body,
        channel="info" if code == 0 else "warning",
        render_markdown=True,
    )
    return outcome


def _resolve_nonlocal_shell_runtime(prompt_provider: Any, current_agent: str) -> Any | None:
    getter = getattr(prompt_provider, "_agent", None) or getattr(prompt_provider, "get_agent", None)
    if not callable(getter):
        return None
    with suppress(Exception):
        agent_obj = getter(current_agent)
        shell_runtime = getattr(agent_obj, "shell_runtime", None)
        runtime_info_fn = getattr(shell_runtime, "runtime_info", None)
        exec_fn = getattr(shell_runtime, "execute_direct_shell", None)
        if callable(runtime_info_fn) and callable(exec_fn):
            info = runtime_info_fn()
            if getattr(info, "kind", "local") != "local":
                return shell_runtime
    return None


async def _handle_live_shell_command(
    payload: ShellCommand,
    *,
    io: LiveCommandIO | None = None,
    prompt_provider: Any = None,
    current_agent: str = "fast-agent",
    mode: Literal["fullscreen", "scrollback"] = "scrollback",
    extra_meta: dict[str, Any] | None = None,
) -> CommandOutcome:
    from fast_agent.ui.live.styles import sanitize_display_text

    outcome = CommandOutcome()
    cmd = payload.command.strip()
    if not cmd:
        outcome.add_message("No shell command specified.", channel="warning")
        return outcome

    if not payload.local:
        remote_runtime = _resolve_nonlocal_shell_runtime(prompt_provider, current_agent)
        if remote_runtime is not None:
            info = remote_runtime.runtime_info()
            if payload.interactive:
                env_label = (
                    getattr(info, "environment_name", None)
                    or getattr(info, "provider", None)
                    or getattr(info, "kind", "remote")
                )
                outcome.add_message(
                    f"Interactive shell is not available for `{env_label}`, use `!!` to start a local shell.",
                    channel="warning",
                    render_markdown=True,
                )
                return outcome
            remote_res = await remote_runtime.execute_direct_shell(cmd)
            remote_out = sanitize_display_text(
                remote_res.stdout.rstrip() or remote_res.stderr.rstrip()
            ).rstrip()
            if extra_meta is not None:
                extra_meta["shell_exit_code"] = int(remote_res.exit_code or 0)
            return _format_shell_command_outcome(
                cmd=cmd,
                code=int(remote_res.exit_code or 0),
                output=remote_out,
                output_to_prompt=payload.output_to_prompt,
                include_output_fence=True,
            )

    if io is not None:
        shell_outcome = await io.run_interactive_shell(payload)
        if shell_outcome is not None:
            code = int(shell_outcome.result.exit_code or 0)
            if extra_meta is not None:
                extra_meta["shell_exit_code"] = code
            saw_alt = bool(shell_outcome.saw_alt_screen)
            used_pty = bool(shell_outcome.used_pty)
            clean_output = (
                ""
                if (payload.interactive or saw_alt)
                else sanitize_display_text(shell_outcome.result.stdout).rstrip()
            )
            include_fence = (
                not (mode == "scrollback" and used_pty) and not payload.interactive and not saw_alt
            )
            return _format_shell_command_outcome(
                cmd=cmd,
                code=code,
                output=clean_output,
                output_to_prompt=payload.output_to_prompt,
                include_output_fence=include_fence,
            )

    if payload.interactive:
        outcome.add_message(
            "Interactive shell requires an attached TTY. Pass a command, e.g. `!git status`.",
            channel="warning",
            render_markdown=True,
        )
        return outcome

    import os
    import signal

    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        stdout_bytes, _ = await proc.communicate()
    except asyncio.CancelledError:
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.5)
            except TimeoutError:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        raise
    output = sanitize_display_text((stdout_bytes or b"").decode("utf-8", errors="replace")).rstrip()
    code = int(proc.returncode or 0)
    if extra_meta is not None:
        extra_meta["shell_exit_code"] = code
    return _format_shell_command_outcome(
        cmd=cmd,
        code=code,
        output=output,
        output_to_prompt=payload.output_to_prompt,
        include_output_fence=True,
    )


_INACTIVE_PHASES: frozenset[str] = frozenset({"idle", "error", "cancelled", "done"})


async def dispatch_live_slash_command(
    raw_line: str,
    *,
    prompt_provider: Any,
    current_agent: str,
    available_agents: list[str],
    io: LiveCommandIO,
    session_manager: Any | None = None,
    store: SessionActivityStore | None = None,
    reducer: Any | None = None,
    quiet_send_func: Callable[[Any, str], Awaitable[str]] | None = None,
    is_turn_active: bool = False,
    is_turn_active_fn: Callable[[], bool] | None = None,
    mode: Literal["fullscreen", "scrollback"] = "scrollback",
    review_rules: Any | None = None,
    plugin_keymap: Any | None = None,
) -> LiveSlashOutcome:
    """Dispatch built-in live commands and standard fast-agent slash commands."""
    from fast_agent.ui.live.slash_policy import (
        LEGACY_VIEW_COMMANDS,
        classify_live_slash_input,
        normalize_live_command_input,
    )

    phase_active_at_entry = (
        bool(is_turn_active) and store is not None and store.world.phase not in _INACTIVE_PHASES
    )

    def _live_is_turn_active() -> bool:
        if is_turn_active_fn is not None:
            return bool(is_turn_active_fn())
        if store is not None and phase_active_at_entry:
            return store.world.phase not in _INACTIVE_PHASES
        return bool(is_turn_active)

    entry_turn_active = (
        bool(is_turn_active_fn()) if is_turn_active_fn is not None else bool(is_turn_active)
    )

    if session_manager is not None:
        io._session_manager = session_manager
    effective_reducer = reducer if reducer is not None else io.reducer
    stripped = normalize_live_command_input(raw_line).strip()
    if not stripped:
        return LiveSlashOutcome(handled=False)

    lower = stripped.lower()
    head, *args = stripped.split(maxsplit=1)
    rest = args[0] if args else ""
    head_lower = head.lower()

    if head_lower in ("/exit", "/quit"):
        return LiveSlashOutcome(handled=True, should_exit=True)

    if head_lower == "/stop" and not rest.strip():
        return LiveSlashOutcome(handled=True, stop_turn=True)

    live_cwd = Path(store.world.cwd) if (store is not None and store.world.cwd) else Path.cwd()
    leading_file_mention = is_leading_file_mention(
        stripped,
        known_agents=available_agents,
        cwd=live_cwd,
    )
    is_special = stripped.startswith(("/", "@", "!")) or (
        stripped.startswith("#") and not stripped.startswith("###") and not leading_file_mention
    )
    if (
        entry_turn_active
        and is_special
        and classify_live_slash_input(stripped, is_turn_active=True) == "DEFER"
    ):
        await io.emit(
            CommandMessage(
                text="Wait for the active turn to finish (or press Esc) before running this command.",
                channel="warning",
            )
        )
        return LiveSlashOutcome(handled=True)

    if head_lower == "/clear" and not rest.strip():
        if entry_turn_active:
            await io.emit(
                CommandMessage(
                    text="Cannot clear history while a turn is active (press Esc to stop first).",
                    channel="warning",
                )
            )
            return LiveSlashOutcome(handled=True)
        if prompt_provider is None:
            _clear_transcript(store, effective_reducer)
            await io.emit(CommandMessage(text="Transcript cleared.", channel="info"))
            return LiveSlashOutcome(handled=True)

    if head_lower == "/inspector":
        if effective_reducer is not None and hasattr(effective_reducer, "toggle_inspector"):
            effective_reducer.toggle_inspector()
        elif store is not None:
            store.inspector_open = not store.inspector_open
            store.notify()
        return LiveSlashOutcome(handled=True, toggle_inspector=True)

    if head_lower == "/view":
        level = VIEW_MODES.get(rest.strip().casefold())
        if level is None:
            return LiveSlashOutcome(handled=True, toast=f"Usage: {_VIEW_USAGE}")
        return LiveSlashOutcome(handled=True, disclosure=level)

    if head_lower in LEGACY_VIEW_COMMANDS:
        return LiveSlashOutcome(handled=True, disclosure=LEGACY_VIEW_COMMANDS[head_lower])

    if head_lower == "/copy":
        return LiveSlashOutcome(handled=True, copy_latest=True)

    if head_lower == "/queue":
        if store is None:
            if entry_turn_active:
                await io.emit(CommandMessage(text=_DEFER_ACTIVE_TURN_WARNING, channel="warning"))
                return LiveSlashOutcome(handled=True)
            await io.emit(CommandMessage(text="Queue unavailable.", channel="info"))
            return LiveSlashOutcome(handled=True)
        if io.has_sheet_host:
            from fast_agent.ui.live.composer_sheets import QueueActionResult

            sheet = create_queue_sheet(store, effective_reducer)
            res = await io.run_sheet(sheet)
            if isinstance(res, QueueActionResult) and res.action == "edit":
                return LiveSlashOutcome(handled=True, buffer_prefill=res.text)
            return LiveSlashOutcome(handled=True)
        if entry_turn_active:
            await io.emit(CommandMessage(text=_DEFER_ACTIVE_TURN_WARNING, channel="warning"))
            return LiveSlashOutcome(handled=True)
        if not store.queued_inputs:
            await io.emit(CommandMessage(text="Queue is empty.", channel="info"))
        else:
            lines = [
                f"{idx}. [{item.source}] {item.text}"
                for idx, item in enumerate(store.queued_inputs, start=1)
            ]
            await io.emit(CommandMessage(text="\n".join(lines), title="Queue"))
        return LiveSlashOutcome(handled=True)

    if head_lower == "/status" and not rest.strip():
        w = store.world if store is not None else None
        if w is not None:
            mcp_summary = (
                ", ".join(f"{name} ({srv.state})" for name, srv in w.mcp_servers.items())
                if w.mcp_servers
                else "none"
            )
            status_md = (
                f"- **Agent**: `{w.agent_name}` · **Model**: `{w.model or 'default'}`"
                + (f" (`{w.reasoning_effort}`)" if w.reasoning_effort else "")
                + f"\n- **MCP servers**: {mcp_summary}"
                + (f"\n- **Session**: `{w.session_id}`" if w.session_id else "")
                + f"\n- **Workspace**: `{w.cwd}`"
            )
            await io.emit(CommandMessage(text=status_md, title="Status", render_markdown=True))
            return LiveSlashOutcome(handled=True)

    if head_lower == "/plugins":
        sub = rest.strip()
        sub_parts = sub.split()
        if sub_parts and sub_parts[0].lower() == "review":
            action = sub_parts[1].lower() if len(sub_parts) > 1 else "list"
            if review_rules is None:
                await io.emit(
                    CommandMessage(
                        text="Tool-call review rules are not active in this session.",
                        channel="info",
                    )
                )
                return LiveSlashOutcome(handled=True)
            if action == "clear":
                clear_all = len(sub_parts) > 2 and sub_parts[2].lower() in ("all", "--all")
                removed = review_rules.clear(None if clear_all else current_agent)
                scope = "all agents" if clear_all else f"agent '{current_agent}'"
                await io.emit(
                    CommandMessage(
                        text=f"Cleared {removed} session tool-review rule(s) for {scope}.",
                        channel="info",
                    )
                )
                return LiveSlashOutcome(handled=True)
            rules_map = review_rules.list_rules()
            if not rules_map:
                await io.emit(
                    CommandMessage(
                        text="No active session tool-review rules. Use `a` in a review sheet to allow a pattern for this session.",
                        channel="info",
                    )
                )
                return LiveSlashOutcome(handled=True)
            lines = ["Active session tool-review rules (`/plugins review clear [--all]`):"]
            for (ag_name, plug_name), patterns in sorted(rules_map.items()):
                joined = ", ".join(f"`{p}`" for p in patterns)
                lines.append(f"- **{ag_name}** · `{plug_name}`: {joined}")
            await io.emit(
                CommandMessage(
                    text="\n".join(lines), title="Plugin Review Rules", render_markdown=True
                )
            )
            return LiveSlashOutcome(handled=True)

    if head_lower == "/help" and (not rest.strip() or rest.strip().lower() == "status"):
        await io.emit(
            CommandMessage(
                text=_live_help_markdown(mode=mode, plugin_keymap=plugin_keymap),
                title="Help",
                render_markdown=True,
            )
        )
        return LiveSlashOutcome(handled=True)

    if stripped.startswith("@"):
        at_body = stripped[1:].strip()
        target, _, msg_rest = at_body.partition(" ")
        msg_rest = msg_rest.strip()
        if target in available_agents:
            await io.emit(CommandMessage(text=f"Switched agent to {target}.", channel="info"))
            return LiveSlashOutcome(
                handled=True,
                switch_agent=target,
                send_message=msg_rest or None,
            )
        if not msg_rest:
            await io.emit(CommandMessage(text=f"Agent '{target}' not found.", channel="warning"))
            return LiveSlashOutcome(handled=True)
        return LiveSlashOutcome(handled=False)

    if not stripped.startswith(("/", "!")) and not (
        stripped.startswith("#") and not stripped.startswith("###") and not leading_file_mention
    ):
        return LiveSlashOutcome(handled=False)

    parsed: Any = (
        ModelSwitchCommand(value=None)
        if head_lower == "/models" and not rest.strip()
        else parse_special_input(stripped)
    )
    if isinstance(parsed, str):
        if parsed == "EXIT":
            return LiveSlashOutcome(handled=True, should_exit=True)
        if parsed == "STOP":
            return LiveSlashOutcome(handled=True, stop_turn=True)
        if parsed in ("HELP", "HELP:STATUS"):
            await io.emit(
                CommandMessage(
                    text=_live_help_markdown(mode=mode, plugin_keymap=plugin_keymap),
                    title="Help",
                    render_markdown=True,
                )
            )
            return LiveSlashOutcome(handled=True)
        if lower.startswith("/"):
            await io.emit(CommandMessage(text=f"Unknown command: {head}", channel="warning"))
            return LiveSlashOutcome(handled=True)
        return LiveSlashOutcome(handled=False)

    context = CommandContext(
        agent_provider=_resolve_agent_provider(prompt_provider),
        current_agent_name=current_agent,
        io=io,
        settings=get_settings(),
        no_home=_resolve_no_home(prompt_provider),
        session_manager=session_manager,
    )

    is_manual_compact = isinstance(parsed, CompactCommand) and parsed.action == "run"
    if (
        is_manual_compact
        and effective_reducer is not None
        and hasattr(effective_reducer, "set_phase")
    ):
        effective_reducer.set_phase("compacting", "")
    extra_meta: dict[str, Any] = {}
    try:
        outcome = await _execute_payload(
            parsed,
            raw_input=stripped,
            context=context,
            prompt_provider=prompt_provider,
            current_agent=current_agent,
            available_agents=available_agents,
            store=store,
            reducer=effective_reducer,
            quiet_send_func=quiet_send_func,
            is_turn_active=entry_turn_active,
            is_turn_active_fn=_live_is_turn_active,
            mode=mode,
            extra_meta=extra_meta,
        )
    except Exception as exc:
        await io.emit(CommandMessage(text=f"Command failed: {exc}", channel="error"))
        return LiveSlashOutcome(handled=True)
    finally:
        target_store = store if store is not None else getattr(effective_reducer, "store", None)
        if (
            is_manual_compact
            and target_store is not None
            and target_store.world.phase == "compacting"
            and effective_reducer is not None
            and hasattr(effective_reducer, "set_phase")
        ):
            effective_reducer.set_phase("idle", "")

    if outcome is None:
        return LiveSlashOutcome(handled=False)
    if not entry_turn_active:
        from fast_agent.ui.prompt.parser import deprecated_history_alias_notice

        if deprecation_notice := deprecated_history_alias_notice(head_lower):
            await io.emit(CommandMessage(text=deprecation_notice, channel="warning"))
    followup = extra_meta.pop("followup_command", None)
    emitted = await _emit_outcome(io, outcome, extra=extra_meta)
    if isinstance(followup, str) and followup.strip():
        return await dispatch_live_slash_command(
            followup.strip(),
            prompt_provider=prompt_provider,
            current_agent=current_agent,
            available_agents=available_agents,
            io=io,
            session_manager=session_manager,
            store=store,
            reducer=effective_reducer,
            quiet_send_func=quiet_send_func,
            is_turn_active=_live_is_turn_active(),
            is_turn_active_fn=_live_is_turn_active,
            mode=mode,
            review_rules=review_rules,
            plugin_keymap=plugin_keymap,
        )
    if head_lower == "/plugins":
        emitted.refresh_plugin_keymap = True
    if isinstance(
        parsed,
        (
            CreateSessionCommand,
            ResumeSessionCommand,
            SwitchSessionCommand,
            ForkSessionCommand,
        ),
    ) or (isinstance(parsed, ClearCommand) and parsed.kind == "clear_history"):
        emitted.clear_review_rules = True
    if session_manager is not None and isinstance(
        parsed,
        (
            CreateSessionCommand,
            SwitchSessionCommand,
            ResumeSessionCommand,
            TitleSessionCommand,
            ForkSessionCommand,
            ClearSessionsCommand,
            PinSessionCommand,
            UnpinSessionCommand,
            ClearCommand,
        ),
    ):
        from fast_agent.integrations.herdr_session import report_current_session

        next_agent = str(emitted.switch_agent or current_agent)

        def _lookup_agent() -> Any:
            if prompt_provider is None:
                return None
            registered = getattr(prompt_provider, "registered_agents", None)
            if callable(registered):
                agents_map = registered()
                if isinstance(agents_map, dict):
                    return agents_map.get(next_agent)
            return None

        report_current_session(
            session_manager,
            agent_lookup=_lookup_agent,
        )
    return emitted


def _refresh_live_agents(
    prompt_provider: Any,
    current_agent: str,
    outcome: CommandOutcome,
    extra_meta: dict[str, Any],
) -> None:
    visible_fn = getattr(prompt_provider, "visible_agent_names", None)
    if not callable(visible_fn):
        return
    with suppress(Exception):
        names = list(visible_fn())
        if names:
            extra_meta["available_agents"] = names
            if outcome.switch_agent is None and current_agent not in names:
                outcome.switch_agent = names[0]


def _clear_transcript(
    store: SessionActivityStore | None,
    reducer: Any | None,
    *,
    prompt_provider: Any | None = None,
    agent_name: str | None = None,
) -> None:
    if (
        isinstance(reducer, ActivityReducer)
        and prompt_provider is not None
        and agent_name is not None
    ):
        # The history reset has already updated the accumulators. The current
        # session may still own paid child attempts, even with no visible rows.
        reducer.clear_transcript(notify=False)
        reducer.sync_world_from_provider(prompt_provider, agent_name)
        return
    if reducer is not None and hasattr(reducer, "clear_transcript"):
        reducer.clear_transcript()
        return
    if store is None:
        return
    store.clear_transcript_data()
    store.notify()


def _rehydrate_store_from_agent(
    prompt_provider: Any,
    agent_name: str,
    store: SessionActivityStore | None,
    reducer: Any | None,
) -> None:
    if reducer is not None and hasattr(reducer, "rehydrate_from_agent"):
        reducer.rehydrate_from_agent(prompt_provider, agent_name)
        return
    if store is None or reducer is None or not hasattr(reducer, "hydrate_from_history"):
        return
    _clear_transcript(store, reducer)
    getter = getattr(prompt_provider, "_agent", None)
    if callable(getter):
        with suppress(Exception):
            agent_obj = getter(agent_name)
            history = getattr(agent_obj, "message_history", None)
            if isinstance(history, (list, tuple)) and history:
                reducer.hydrate_from_history(history, agent_name=agent_name)
    store.notify()


@dataclass(frozen=True, slots=True)
class _LiveDispatchArgs:
    context: CommandContext
    prompt_provider: Any
    current_agent: str
    available_agents: list[str]
    raw_input: str
    store: SessionActivityStore | None
    reducer: Any | None
    quiet_send_func: Callable[[Any, str], Awaitable[str]] | None
    is_turn_active: bool
    is_turn_active_fn: Callable[[], bool]
    mode: Literal["fullscreen", "scrollback"]
    meta: dict[str, Any]


_LivePayloadHandler = Callable[[Any, _LiveDispatchArgs], Awaitable[CommandOutcome | None]]


async def _live_switch_agent(
    payload: SwitchAgentCommand, args: _LiveDispatchArgs
) -> CommandOutcome:
    target = payload.agent_name
    outcome = CommandOutcome()
    if target in args.available_agents:
        outcome.switch_agent = target
        outcome.add_message(f"Switched agent to {target}.", channel="info")
    else:
        outcome.add_message(f"Agent '{target}' not found.", channel="warning")
    return outcome


async def _live_hash_agent(payload: HashAgentCommand, args: _LiveDispatchArgs) -> CommandOutcome:
    outcome = CommandOutcome()
    if payload.agent_name not in args.available_agents:
        outcome.add_message(f"Agent '{payload.agent_name}' not found.", channel="warning")
        return outcome
    if not payload.message:
        outcome.switch_agent = payload.agent_name
        outcome.add_message(f"Switched agent to {payload.agent_name}.", channel="info")
        return outcome
    if args.quiet_send_func is None:
        outcome.add_message(
            f"`#{payload.agent_name}` delegation requires an active session runner.",
            channel="warning",
            render_markdown=True,
        )
        return outcome
    reply = await args.quiet_send_func(payload.message, payload.agent_name)
    if not payload.quiet and reply:
        outcome.buffer_prefill = reply
    outcome.add_message(
        f" queried `{payload.agent_name}`"
        + (" (response placed in prompt draft)." if (not payload.quiet and reply) else "."),
        channel="info",
        render_markdown=True,
    )
    return outcome


async def _live_shell_command(payload: ShellCommand, args: _LiveDispatchArgs) -> CommandOutcome:
    return await _handle_live_shell_command(
        payload,
        io=args.context.io if isinstance(args.context.io, LiveCommandIO) else None,
        prompt_provider=args.prompt_provider,
        current_agent=args.current_agent,
        mode=args.mode,
        extra_meta=args.meta,
    )


async def _live_show_mcp_status(
    payload: ShowMcpStatusCommand | McpListCommand | McpCacheCommand, args: _LiveDispatchArgs
) -> CommandOutcome:
    if isinstance(payload, McpCacheCommand) and payload.argument.subaction != "status":
        from fast_agent.commands.handlers.tools import handle_mcp_cache

        if args.is_turn_active_fn():
            return _defer_active_turn_outcome()
        return await handle_mcp_cache(
            args.context, agent_name=args.current_agent, argument=payload.argument
        )
    return await _handle_live_mcp_status(
        args.context,
        open_cache=isinstance(payload, McpCacheCommand),
        prompt_provider=args.prompt_provider,
        agent_name=args.current_agent,
        is_turn_active=args.is_turn_active_fn,
        extra_meta=args.meta,
    )


async def _local_cache_report(
    context: CommandContext, agent_name: str, turn_active: bool
) -> CommandOutcome:
    from fast_agent.commands.handlers.tools import handle_mcp_cache

    io = context.io
    has_sheet = isinstance(io, LiveCommandIO) and io.has_sheet_host
    if not has_sheet and turn_active:
        return _defer_active_turn_outcome()

    outcome = await handle_mcp_cache(context, agent_name=agent_name)
    if has_sheet:
        from fast_agent.ui.live.mcp_cache_sheet import McpCacheSheet

        await io.run_sheet(McpCacheSheet(outcome.messages[0].text))
        return CommandOutcome()
    return outcome


async def _live_mcp_connect(payload: McpConnectCommand, args: _LiveDispatchArgs) -> CommandOutcome:
    return await _handle_live_mcp_connect(
        payload,
        raw_input=args.raw_input,
        context=args.context,
        prompt_provider=args.prompt_provider,
        current_agent=args.current_agent,
        store=args.store,
        reducer=args.reducer,
    )


async def _live_events(payload: EventsCommand, args: _LiveDispatchArgs) -> CommandOutcome:
    from fast_agent.commands.handlers import events as events_handlers

    ev_arg = (payload.argument or "").strip()
    live_io = args.context.io if isinstance(args.context.io, LiveCommandIO) else None
    has_sheet = live_io is not None and live_io.has_sheet_host
    if ev_arg.lower() in ("", "select"):
        if has_sheet:
            assert live_io is not None
            prev_turn_fn = live_io._is_turn_active_fn
            live_io._is_turn_active_fn = args.is_turn_active_fn
            try:
                out = await events_handlers.handle_events(
                    args.context, agent_name=args.current_agent, argument="select"
                )
            finally:
                live_io._is_turn_active_fn = prev_turn_fn
            if args.is_turn_active_fn() and any(m.render_markdown for m in out.messages):
                return _defer_active_turn_outcome()
            return out
        if args.is_turn_active_fn():
            return _defer_active_turn_outcome()
    elif args.is_turn_active_fn():
        return _defer_active_turn_outcome()
    return await events_handlers.handle_events(
        args.context, agent_name=args.current_agent, argument=payload.argument
    )


def format_tool_staging_toast(result: ToolStagingResult) -> str:
    """Format a concise status/toast line for a ``ToolStagingResult``."""
    parts: list[str] = []
    if result.added:
        staged = ", ".join(f"^tool:{name}" for name in result.added)
        parts.append(f"● staged {staged}")
    if result.removed:
        unstaged = ", ".join(result.removed)
        parts.append(f"○ unstaged {unstaged}")
    return " · ".join(parts)


def _read_agent_cache_states(agent_obj: Any) -> tuple[Any, ...]:
    aggregator = getattr(agent_obj, "aggregator", None) if agent_obj is not None else None
    if aggregator is None:
        return ()
    getter = getattr(aggregator, "get_tool_cache_states", None)
    if callable(getter):
        with suppress(Exception):
            states = getter()
            if states:
                return tuple(states)
    raw = getattr(aggregator, "server_tool_cache_states", None)
    if raw:
        with suppress(Exception):
            return tuple(raw)
    return ()


def _resolve_plugin_manifest_defaults(settings: Any) -> dict[str, bool]:
    defaults: dict[str, bool] = {}
    with suppress(Exception):
        from fast_agent.commands.handlers.plugins import (
            enabled_plugins_by_scope,
            installed_plugin_roots,
            list_local_plugins,
            resolve_home_paths,
        )

        home_enabled, project_enabled = enabled_plugins_by_scope(settings)
        home_paths = resolve_home_paths(settings)
        roots = dict(installed_plugin_roots(settings, project_plugins=home_paths.plugins))
        ordered_roots: list[tuple[str, Path]] = []
        if "project" in roots:
            ordered_roots.append(("project", roots["project"]))
        if "global" in roots:
            ordered_roots.append(("global", roots["global"]))
        for scope, root in ordered_roots:
            scope_enabled = project_enabled if scope == "project" else home_enabled
            for entry in list_local_plugins(destination_root=root):
                manifest = entry.manifest
                if manifest is None or manifest.name in defaults:
                    continue
                if scope_enabled and manifest.name not in scope_enabled:
                    continue
                defaults[manifest.name] = bool(manifest.tools_enabled)
    return defaults


def _read_agent_plugin_states(agent_obj: Any) -> tuple[Any, ...]:
    with suppress(Exception):
        from fast_agent.command_actions.runtime import PluginToolsState

        ctx_obj = getattr(agent_obj, "context", None) if agent_obj is not None else None
        settings = getattr(ctx_obj, "config", None) or get_settings()
        plugins_cfg = getattr(settings, "plugins", None)
        if plugins_cfg is None:
            return ()
        enabled_list = list(getattr(plugins_cfg, "enabled", ()) or ())
        tools_enabled_map = dict(getattr(plugins_cfg, "tools_enabled", {}) or {})
        plugin_tools = list(getattr(settings, "_plugin_tools", ()) or ())
        names = list(
            dict.fromkeys(
                [
                    *enabled_list,
                    *tools_enabled_map.keys(),
                    *(
                        getattr(spec, "plugin_name", "")
                        for spec in plugin_tools
                        if getattr(spec, "plugin_name", "")
                    ),
                ]
            )
        )
        if not names:
            return ()
        manifest_defaults = _resolve_plugin_manifest_defaults(settings)
        states: list[PluginToolsState] = []
        for pname in names:
            tool_names = tuple(
                spec.name for spec in plugin_tools if getattr(spec, "plugin_name", None) == pname
            )
            default_enabled = manifest_defaults.get(pname, True)
            eff_enabled = bool(tools_enabled_map.get(pname, default_enabled))
            states.append(
                PluginToolsState(
                    plugin_name=pname,
                    enabled=eff_enabled,
                    tool_names=tool_names,
                    config_path=None,
                )
            )
        return tuple(states)
    return ()


def tool_sheet_has_stageable_tools(sheet: Any) -> bool:
    """Return True when a ``ToolCapabilitySheet`` exposes at least one stageable tool."""
    if sheet is None:
        return False
    prop = getattr(sheet, "has_stageable_tools", None)
    if isinstance(prop, bool):
        return prop
    model = getattr(sheet, "model", None) or getattr(sheet, "_model", None)
    if model is None:
        return False
    return any(entry.stageable for entry in getattr(model, "entries", ()))


def tool_sheet_has_disabled_plugin_tools(sheet: Any) -> bool:
    """Return True when a ``ToolCapabilitySheet`` contains disabled plugin tools."""
    if sheet is None:
        return False
    prop = getattr(sheet, "has_disabled_plugin_tools", None)
    if isinstance(prop, bool):
        return prop
    model = getattr(sheet, "model", None) or getattr(sheet, "_model", None)
    if model is None:
        return False
    for group in getattr(model, "groups", ()):
        plugin = getattr(group, "plugin", None)
        if (
            plugin is not None
            and not plugin.enabled
            and (getattr(plugin, "tool_names", ()) or getattr(group, "entries", ()))
        ):
            return True
    return False


def resolve_live_tool_replace_partial(
    sheet: Any,
    pre_open_draft: str,
    live_draft: str,
    *,
    added: Sequence[str],
) -> tuple[int, int] | None:
    """Validate a pre-open partial ``^tool:`` span against the current live draft."""
    if not added or sheet is None:
        return None
    span = getattr(sheet, "replace_partial", None)
    if span is None:
        span = getattr(sheet, "_replace_partial", None)
    if (
        not isinstance(span, tuple)
        or len(span) != 2
        or not isinstance(span[0], int)
        or not isinstance(span[1], int)
    ):
        return None
    start, end = span
    expected = getattr(sheet, "partial_token_text", None)
    if expected is None and 0 <= start <= end <= len(pre_open_draft):
        expected = pre_open_draft[start:end]
    if not isinstance(expected, str):
        return None
    if 0 <= start <= end <= len(live_draft) and live_draft[start:end] == expected:
        return (start, end)
    return None


async def build_live_tool_capability_sheet(
    prompt_provider: Any,
    agent_name: str,
    *,
    store: SessionActivityStore | None = None,
    intent: Literal["explore", "stage"] = "explore",
    draft: str = "",
    caret: int | None = None,
    surface_override: Any = None,
    is_turn_active: Callable[[], bool] | bool = False,
) -> ToolCapabilitySheet | None:
    """Build a unified ``ToolCapabilitySheet`` for ``/tools``, ``/tools select``, and ``Alt+T``."""
    from fast_agent.commands.tool_summaries import build_tools_listing
    from fast_agent.tools.tool_surface import resolve_tool_surface
    from fast_agent.ui.live.picker_sheets import ToolCapabilitySheet
    from fast_agent.ui.prompt.attachment_tokens import find_partial_tool_mention_at_caret
    from fast_agent.ui.tool_capabilities import build_tool_capability_model

    agent_obj = None
    if prompt_provider is not None:
        with suppress(Exception):
            agent_obj = prompt_provider._agent(agent_name)
    if agent_obj is None and surface_override is None:
        return None

    async def _resolve_surface(*, force_refresh: bool = False) -> Any:
        if surface_override is not None:
            return surface_override
        if agent_obj is None:
            return None
        if not force_refresh:
            cached_fn = getattr(agent_obj, "cached_tool_surface", None)
            if callable(cached_fn):
                with suppress(Exception):
                    cached = await cached_fn()
                    if cached is not None:
                        return cached
            with suppress(Exception):
                sig = inspect.signature(resolve_tool_surface)
                if "refresh" in sig.parameters:
                    return await resolve_tool_surface(agent_obj, refresh=False)
        with suppress(Exception):
            return await resolve_tool_surface(agent_obj)
        return None

    async def _build_model(*, force_refresh: bool = False) -> Any:
        surface = await _resolve_surface(force_refresh=force_refresh)
        listing = None
        if agent_obj is not None:
            with suppress(Exception):
                listing = build_tools_listing(agent_obj, surface)
        cache_states = _read_agent_cache_states(agent_obj)
        plugin_states = _read_agent_plugin_states(agent_obj)
        discovered = store.discovered_tools if store is not None else ()
        return build_tool_capability_model(
            listing,
            surface,
            discovered=discovered,
            draft=draft,
            cache_states=cache_states,
            plugin_states=plugin_states,
        )

    model = await _build_model(force_refresh=False)
    if model.is_empty:
        return None

    partial = find_partial_tool_mention_at_caret(draft, caret) if caret is not None else None
    stageable_names = {
        entry.python_name for entry in model.entries if entry.stageable and entry.python_name
    }
    if partial is not None and partial[2] in stageable_names:
        partial = None
    initial_query = partial[2] if partial is not None else ""
    replace_partial = (partial[0], partial[1]) if partial is not None else None

    async def _on_toggle_plugin_tools(plugin_name: str, enabled: bool) -> Any:
        from fast_agent.commands.handlers import plugins as plugins_handlers

        ctx_obj = getattr(agent_obj, "context", None) if agent_obj is not None else None
        settings = getattr(ctx_obj, "config", None) or get_settings()
        cmd_ctx = CommandContext(
            agent_provider=cast(
                "AgentProvider",
                prompt_provider
                if prompt_provider is not None and hasattr(prompt_provider, "_agent")
                else StaticAgentProvider({agent_name: agent_obj} if agent_obj is not None else {}),
            ),
            current_agent_name=agent_name,
            io=LiveCommandIO(store=store, agent_name=agent_name),
            settings=settings,
        )
        await plugins_handlers.set_plugin_tools_enabled(
            cmd_ctx,
            plugin_name=plugin_name,
            enabled=enabled,
        )
        return await _build_model(force_refresh=False)

    async def _on_refresh_mcp_cache(server_name: str) -> tuple[bool, Any, str]:
        from fast_agent.commands.handlers.tools import apply_tool_cache_change
        from fast_agent.commands.mcp_command_intents import ToolsCacheQuery

        aggregator = getattr(agent_obj, "aggregator", None)
        if aggregator is None or not callable(getattr(aggregator, "refresh_tool_cache", None)):
            return (False, None, f"MCP cache refresh unavailable for '{server_name}'.")
        try:
            await apply_tool_cache_change(
                aggregator, ToolsCacheQuery("refresh", server_name=server_name), compact=True
            )
        except Exception as exc:
            return (False, None, f"MCP cache refresh failed for '{server_name}': {exc}")

        refreshed_model = await _build_model(force_refresh=False)
        return (True, refreshed_model, f"{server_name} tools refreshed")

    turn_active_fn: Callable[[], bool] = (
        is_turn_active if callable(is_turn_active) else (lambda: bool(is_turn_active))
    )
    sheet_kwargs: dict[str, Any] = {
        "intent": intent,
        "draft": draft,
        "caret": caret,
        "initial_query": initial_query,
        "replace_partial": replace_partial,
        "on_toggle_plugin_tools": _on_toggle_plugin_tools,
        "on_refresh_mcp_cache": _on_refresh_mcp_cache,
    }
    if "is_turn_active" in inspect.signature(ToolCapabilitySheet.__init__).parameters:
        sheet_kwargs["is_turn_active"] = turn_active_fn

    return ToolCapabilitySheet(model, **sheet_kwargs)


async def _run_live_tool_sheet(
    io: LiveCommandIO, sheet: ToolCapabilitySheet, meta: dict[str, Any]
) -> CommandOutcome:
    from fast_agent.ui.tool_capabilities import ToolStagingResult

    res = await io.run_sheet(sheet)
    outcome = CommandOutcome()
    if isinstance(res, ToolStagingResult) and (res.added or res.removed):
        meta["tool_staging"] = res
        toast = format_tool_staging_toast(res)
        if toast:
            outcome.add_message(toast, channel="info", right_info="tools")
    return outcome


async def _live_list_tools(payload: ListToolsCommand, args: _LiveDispatchArgs) -> CommandOutcome:
    from fast_agent.commands.handlers import tools as tools_handlers

    arg = (payload.argument or "").strip().lower()
    if (
        arg in ("", "select", "browse", "explore")
        and isinstance(args.context.io, LiveCommandIO)
        and args.context.io.has_sheet_host
    ):
        intent: Literal["explore", "stage"] = "stage" if arg == "select" else "explore"
        sheet = await build_live_tool_capability_sheet(
            args.prompt_provider,
            args.current_agent,
            store=args.store,
            intent=intent,
            is_turn_active=args.is_turn_active_fn,
        )
        if sheet is not None:
            return await _run_live_tool_sheet(args.context.io, sheet, args.meta)
    if args.is_turn_active_fn():
        return _defer_active_turn_outcome()
    out = await tools_handlers.handle_list_tools(
        args.context, agent_name=args.current_agent, argument=payload.argument
    )
    if out.buffer_prefill:
        args.meta["append_prefill"] = True
    return out


def _sync_after_skill_mutation(
    *,
    prompt_provider: Any,
    current_agent: str,
    reducer: Any | None,
    managed_dir: Path | None = None,
) -> None:
    if reducer is not None:
        if hasattr(reducer, "sync_world_from_provider"):
            reducer.sync_world_from_provider(prompt_provider, current_agent)
        if hasattr(reducer, "notify_file_mutated"):
            reducer.notify_file_mutated(str(managed_dir) if managed_dir is not None else "")


async def build_live_skill_capability_sheet(
    context: CommandContext,
    *,
    prompt_provider: Any,
    agent_name: str,
    initial_tab: Literal["installed", "available", "registries"] = "installed",
    initial_query: str = "",
    registry_override: str | None = None,
    reducer: Any | None = None,
    is_turn_active: Callable[[], bool] | bool = False,
) -> SkillCapabilitySheet:
    """Build a unified ``SkillCapabilitySheet`` for interactive ``/skills`` workflows."""
    from fast_agent.commands.handlers import skills as skills_handlers
    from fast_agent.marketplace.update_status import is_update_applied
    from fast_agent.skills.configuration import get_marketplace_url
    from fast_agent.skills.operations import check_skill_updates, remove_local_skill
    from fast_agent.skills.scope import resolve_skills_management_scope
    from fast_agent.skills.source_resolver import SkillSourceResolver
    from fast_agent.ui.live.skill_sheet import SkillCapabilitySheet
    from fast_agent.ui.skill_capabilities import (
        CatalogSkillEntry,
        InstalledSkillEntry,
        SkillCapabilityModel,
        build_skill_capability_model,
    )

    def _resolve_agent_obj() -> Any:
        if prompt_provider is not None and hasattr(prompt_provider, "_agent"):
            with suppress(Exception):
                return prompt_provider._agent(agent_name)
        with suppress(Exception):
            return context.agent_provider._agent(agent_name)
        return None

    settings = context.resolve_settings()
    scope = resolve_skills_management_scope(settings)
    managed_dir = scope.managed_directory
    current_override: list[str | None] = [registry_override]
    cached_updates: list[list[SkillUpdateInfo] | None] = [None]
    catalog_was_loaded: list[bool] = [False]

    async def _rebuild_model(
        *,
        load_catalog: bool = False,
        updates: Sequence[SkillUpdateInfo] | None = None,
    ) -> SkillCapabilityModel:
        resolver = SkillSourceResolver(context, agent_name=agent_name)
        mcp_registries: Sequence[Any] = ()
        with suppress(Exception):
            mcp_registries = await resolver.mcp_registries()

        eff_settings = context.resolve_settings()
        active_url = (
            current_override[0]
            or context.active_skill_source(agent_name)
            or get_marketplace_url(eff_settings)
        )
        catalog_entries: Sequence[Any] | None = None
        catalog_error: str | None = None
        if load_catalog:
            resolution = await resolver.active_source(override=current_override[0])
            if resolution.source is None:
                catalog_error = resolution.error or "Skill source is not available."
            else:
                try:
                    catalog_entries = await resolution.source.list_skills()
                    catalog_was_loaded[0] = True
                except Exception as exc:
                    catalog_error = f"Failed to load skills: {exc}"

        return build_skill_capability_model(
            settings=eff_settings,
            agent_obj=_resolve_agent_obj(),
            active_registry_url=active_url,
            mcp_registries=mcp_registries,
            catalog_entries=catalog_entries,
            catalog_error=catalog_error,
            updates=updates if updates is not None else cached_updates[0],
        )

    initial_model = await _rebuild_model(load_catalog=False)

    async def _fetch_catalog() -> SkillCapabilityModel:
        return await _rebuild_model(load_catalog=True)

    async def _install_skill(
        entry: CatalogSkillEntry,
    ) -> tuple[bool, SkillCapabilityModel | None, str]:
        resolver = SkillSourceResolver(context, agent_name=agent_name)
        resolution = await resolver.active_source(override=current_override[0])
        if resolution.source is None:
            return (False, None, resolution.error or "Skill source is not available.")
        try:
            installed = await resolution.source.install_skill(
                entry.name,
                destination_root=managed_dir,
            )
        except Exception as exc:
            return (False, None, f"Install failed: {exc}")

        with suppress(Exception):
            await skills_handlers._refresh_agent_skills(context, agent_name)
        _sync_after_skill_mutation(
            prompt_provider=prompt_provider,
            current_agent=agent_name,
            reducer=reducer,
            managed_dir=managed_dir,
        )
        refreshed = await _rebuild_model(load_catalog=True)
        extra_note = (
            " · SHA-256 verified (unverified publisher)"
            if resolution.source.ref.kind == "mcp"
            else ""
        )
        return (True, refreshed, f"installed {installed.name}{extra_note}")

    async def _remove_skill(
        entry: InstalledSkillEntry,
    ) -> tuple[bool, SkillCapabilityModel | None, str]:
        try:
            remove_local_skill(entry.skill_dir, destination_root=managed_dir)
        except Exception as exc:
            return (False, None, f"Remove failed: {exc}")

        with suppress(Exception):
            await skills_handlers._refresh_agent_skills(context, agent_name)
        _sync_after_skill_mutation(
            prompt_provider=prompt_provider,
            current_agent=agent_name,
            reducer=reducer,
            managed_dir=managed_dir,
        )
        refreshed = await _rebuild_model(load_catalog=catalog_was_loaded[0])
        return (True, refreshed, f"removed {entry.name}")

    async def _check_updates() -> tuple[bool, SkillCapabilityModel | None, str]:
        try:
            raw = check_skill_updates(destination_root=managed_dir)
            checked = await skills_handlers._check_skill_update_sources(
                context, agent_name=agent_name, updates=raw
            )
        except Exception as exc:
            return (False, None, f"Update check failed: {exc}")

        cached_updates[0] = checked
        refreshed = await _rebuild_model(load_catalog=catalog_was_loaded[0], updates=checked)
        updatable = sum(1 for u in checked if u.status == "update_available")
        dirty = sum(1 for u in checked if u.status in ("skipped_dirty", "local_modifications"))
        if updatable:
            msg = f"{updatable} update(s) available"
            if dirty:
                msg = f"{msg} · {dirty} dirty"
        elif dirty:
            msg = f"{dirty} skill(s) have local edits (press F to force)"
        elif not checked:
            msg = "no managed skills to check"
        else:
            msg = f"all {len(checked)} managed skill(s) up to date"
        return (True, refreshed, msg)

    async def _apply_update(
        target: InstalledSkillEntry | None,
        force: bool,
    ) -> tuple[bool, SkillCapabilityModel | None, str]:
        try:
            raw = check_skill_updates(destination_root=managed_dir)
            checked = await skills_handlers._check_skill_update_sources(
                context, agent_name=agent_name, updates=raw
            )
            if target is not None:
                selected = [u for u in checked if u.name.casefold() == target.name.casefold()]
            else:
                selected = [
                    u
                    for u in checked
                    if u.status == "update_available"
                    or (force and u.status in ("skipped_dirty", "local_modifications"))
                ]
            if not selected:
                cached_updates[0] = checked
                refreshed = await _rebuild_model(
                    load_catalog=catalog_was_loaded[0], updates=checked
                )
                return (True, refreshed, "nothing to update")

            applied = await skills_handlers._apply_skill_update_sources(
                context,
                agent_name=agent_name,
                updates=selected,
                force=force,
            )
        except Exception as exc:
            return (False, None, f"Update failed: {exc}")

        applied_n = sum(1 for r in applied if is_update_applied(r.status))
        if applied_n > 0:
            with suppress(Exception):
                await skills_handlers._refresh_agent_skills(context, agent_name)
            _sync_after_skill_mutation(
                prompt_provider=prompt_provider,
                current_agent=agent_name,
                reducer=reducer,
                managed_dir=managed_dir,
            )
        post_raw = check_skill_updates(destination_root=managed_dir)
        post_checked = await skills_handlers._check_skill_update_sources(
            context, agent_name=agent_name, updates=post_raw
        )
        cached_updates[0] = post_checked
        refreshed = await _rebuild_model(load_catalog=catalog_was_loaded[0], updates=post_checked)
        if target is not None and applied:
            st = applied[0].status
            if is_update_applied(st):
                return (True, refreshed, f"updated {target.name}")
            detail = applied[0].detail or st
            return (False, refreshed, f"{target.name}: {detail}")
        return (True, refreshed, f"updated {applied_n} skill(s)")

    async def _set_registry(selector: str) -> tuple[bool, SkillCapabilityModel | None, str]:
        silent_ctx = CommandContext(
            agent_provider=context.agent_provider,
            current_agent_name=agent_name,
            io=LiveCommandIO(store=None, agent_name=agent_name),
            settings=context.resolve_settings(),
            no_home=context.no_home,
            persist_skill_source_overrides=context.persist_skill_source_overrides,
        )
        out = await skills_handlers.handle_set_skills_registry(
            silent_ctx,
            agent_name=agent_name,
            argument=selector,
        )
        err_msgs = [
            m.plain_text().strip()
            for m in out.messages
            if m.channel in ("error", "warning") and m.plain_text().strip()
        ]
        if err_msgs:
            return (False, None, err_msgs[0].splitlines()[0])

        current_override[0] = None
        refreshed = await _rebuild_model(load_catalog=True)
        return (
            True,
            refreshed,
            f"registry set to {refreshed.active_registry_display} · {refreshed.catalog_count} skills",
        )

    async def _reload() -> SkillCapabilityModel:
        with suppress(Exception):
            await skills_handlers._refresh_agent_skills(context, agent_name)
        _sync_after_skill_mutation(
            prompt_provider=prompt_provider,
            current_agent=agent_name,
            reducer=reducer,
            managed_dir=managed_dir,
        )
        return await _rebuild_model(load_catalog=catalog_was_loaded[0])

    turn_active_fn: Callable[[], bool] = (
        is_turn_active if callable(is_turn_active) else (lambda: bool(is_turn_active))
    )

    async def _fetch_mcp_skill(entry: Any) -> tuple[bool, str | None, str]:
        server_name = getattr(entry, "mcp_server", None)
        remote_uri = getattr(entry, "remote_uri", None)
        if not server_name or not remote_uri:
            return False, None, "MCP skill URI is unavailable"
        agent_obj = _resolve_agent_obj()
        mcp_runtime = getattr(getattr(agent_obj, "aggregator", None), "mcp_skills", None)
        if mcp_runtime is None:
            return False, None, "MCP skills runtime is unavailable"
        try:
            raw_md = await mcp_runtime.preview_skill_markdown(str(server_name), str(remote_uri))
        except Exception as exc:
            return False, None, f"Failed to fetch SKILL.md: {exc}"
        try:
            import frontmatter as _fm

            parsed_md = _fm.loads(raw_md)
            body = str(parsed_md.content or "")
        except Exception:
            body = raw_md
        return True, body, f"fetched {entry.name} SKILL.md"

    return SkillCapabilitySheet(
        initial_model,
        initial_tab=initial_tab,
        initial_query=initial_query,
        fetch_catalog_fn=_fetch_catalog,
        install_skill_fn=_install_skill,
        remove_skill_fn=_remove_skill,
        check_updates_fn=_check_updates,
        apply_update_fn=_apply_update,
        set_registry_fn=_set_registry,
        reload_fn=_reload,
        fetch_mcp_skill_fn=_fetch_mcp_skill,
        is_turn_active=turn_active_fn,
    )


async def _run_live_skill_sheet(
    args: _LiveDispatchArgs,
    *,
    initial_tab: Literal["installed", "available", "registries"] = "installed",
    initial_query: str = "",
    registry_override: str | None = None,
) -> CommandOutcome:
    from fast_agent.ui.live.skill_sheet import SkillSheetResult

    assert isinstance(args.context.io, LiveCommandIO)
    sheet = await build_live_skill_capability_sheet(
        args.context,
        prompt_provider=args.prompt_provider,
        agent_name=args.current_agent,
        initial_tab=initial_tab,
        initial_query=initial_query,
        registry_override=registry_override,
        reducer=args.reducer,
        is_turn_active=args.is_turn_active_fn,
    )
    res = await args.context.io.run_sheet(sheet)
    outcome = CommandOutcome()
    if isinstance(res, SkillSheetResult):
        if res.buffer_prefill:
            outcome.buffer_prefill = res.buffer_prefill
        if res.message:
            outcome.add_message(res.message, channel="info", right_info="skills")
    return outcome


async def _live_skills_command(
    payload: SkillsCommand,
    args: _LiveDispatchArgs,
) -> CommandOutcome | None:
    from fast_agent.commands.command_catalog import normalize_command_action
    from fast_agent.commands.handlers._marketplace_argument_parsing import (
        optional_selector,
        parse_add_argument,
    )
    from fast_agent.commands.handlers._marketplace_common import is_help_flag
    from fast_agent.commands.payload_routes import dispatch_standard_command_payload
    from fast_agent.skills.command_support import parse_skills_catalog_options

    raw_action = (payload.action or "list").strip()
    raw_arg = payload.argument
    act = normalize_command_action("skills", raw_action) or raw_action.lower()

    if (
        not is_help_flag(raw_action)
        and not is_help_flag(raw_arg)
        and isinstance(args.context.io, LiveCommandIO)
        and args.context.io.has_sheet_host
    ):
        if act == "list" and not (raw_arg or "").strip():
            return await _run_live_skill_sheet(args, initial_tab="installed")

        if act == "available":
            opts = parse_skills_catalog_options(raw_arg)
            if (
                opts.error is None
                and not opts.argument
                and opts.output == "auto"
                and not opts.page_explicit
                and opts.limit is None
            ):
                return await _run_live_skill_sheet(
                    args,
                    initial_tab="available",
                    registry_override=opts.registry,
                )

        if act == "search":
            opts = parse_skills_catalog_options(raw_arg)
            if (
                opts.error is None
                and opts.output == "auto"
                and not opts.page_explicit
                and opts.limit is None
            ):
                return await _run_live_skill_sheet(
                    args,
                    initial_tab="available",
                    initial_query=opts.argument,
                    registry_override=opts.registry,
                )

        if act == "registry" and optional_selector(raw_arg) is None:
            return await _run_live_skill_sheet(args, initial_tab="registries")

        if act == "add":
            add_opts = parse_add_argument(raw_arg, allow_force=False)
            if add_opts.error is None and add_opts.selector is None and add_opts.skills_dir is None:
                return await _run_live_skill_sheet(
                    args,
                    initial_tab="available",
                    registry_override=add_opts.registry,
                )

        if act == "remove":
            rm_opts = parse_add_argument(raw_arg, allow_registry=False, allow_force=False)
            if rm_opts.error is None and rm_opts.selector is None and rm_opts.skills_dir is None:
                return await _run_live_skill_sheet(args, initial_tab="installed")

    if args.is_turn_active_fn():
        return _defer_active_turn_outcome()

    out = await dispatch_standard_command_payload(
        payload,
        context=args.context,
        prompt_provider=args.prompt_provider,
        current_agent=args.current_agent,
        quiet_send_func=args.quiet_send_func,
        on_agents_refreshed=lambda res: _refresh_live_agents(
            args.prompt_provider, args.current_agent, res, args.meta
        ),
    )
    if (
        out is not None
        and act in ("add", "remove", "update")
        and not any(m.channel == "error" for m in out.messages)
    ):
        _sync_after_skill_mutation(
            prompt_provider=args.prompt_provider,
            current_agent=args.current_agent,
            reducer=args.reducer,
        )
    return out


async def _live_list_skills(
    _payload: ListSkillsCommand,
    args: _LiveDispatchArgs,
) -> CommandOutcome | None:
    return await _live_skills_command(SkillsCommand(action="list", argument=None), args)


async def _live_attach(payload: AttachCommand, args: _LiveDispatchArgs) -> CommandOutcome:
    outcome = CommandOutcome()
    if payload.error:
        outcome.add_message(payload.error, channel="error")
        return outcome
    if payload.clear:
        outcome.buffer_prefill = ""
        outcome.add_message("Cleared prompt attachments.", channel="info")
        return outcome
    paths = list(payload.paths)
    if not paths:
        prompted = await args.context.io.prompt_text(
            "Attach file path or HTTP(S) URL:", allow_empty=False
        )
        if not prompted:
            return outcome
        paths = [prompted.strip()]

    from fast_agent.ui.prompt.attachment_tokens import (
        build_local_attachment_token,
        build_remote_attachment_token,
        is_remote_attachment_reference,
    )

    tokens: list[str] = []
    for raw_p in paths:
        with suppress(Exception):
            tok = (
                build_remote_attachment_token(raw_p)
                if is_remote_attachment_reference(raw_p)
                else build_local_attachment_token(raw_p)
            )
            if tok:
                tokens.append(tok)
                continue
        tokens.append(
            f"^url:{raw_p}" if raw_p.startswith(("http://", "https://")) else f"^file:{raw_p}"
        )
    outcome.buffer_prefill = " ".join(tokens)
    args.meta["append_prefill"] = True
    outcome.add_message(f"Staged {len(tokens)} attachment(s) in prompt draft.", channel="info")
    return outcome


def _extract_agents_map(
    prompt_provider: Any,
    available_agents: Sequence[str],
) -> dict[str, Any]:
    if prompt_provider is not None:
        reg_fn = getattr(prompt_provider, "registered_agents", None)
        if callable(reg_fn):
            with suppress(Exception):
                reg = reg_fn()
                if isinstance(reg, dict):
                    return reg
                if reg is not None:
                    return dict(reg)
        raw_agents = getattr(prompt_provider, "_agents", None)
        if isinstance(raw_agents, dict):
            return raw_agents
        if raw_agents is not None:
            with suppress(Exception):
                return dict(raw_agents)
    mapping: dict[str, Any] = {}
    if prompt_provider is not None:
        for name in available_agents:
            with suppress(Exception):
                mapping[name] = prompt_provider._agent(name)
    return mapping


def _extract_visible_agents_map(
    prompt_provider: Any,
    available_agents: Sequence[str],
) -> dict[str, Any]:
    full_map = _extract_agents_map(prompt_provider, available_agents)
    visible_fn = (
        getattr(prompt_provider, "visible_agent_names", None)
        if prompt_provider is not None
        else None
    )
    if callable(visible_fn):
        with suppress(Exception):
            visible_names = set(visible_fn())
            return {name: agent for name, agent in full_map.items() if name in visible_names}
    return full_map


def _build_register_agent_fn(
    prompt_provider: Any,
    agents_map: dict[str, Any],
    available_agents: list[str],
    meta: dict[str, Any],
) -> Callable[[str, Any], None] | None:
    reg_method = (
        getattr(prompt_provider, "register_agent", None) if prompt_provider is not None else None
    )
    raw_agents = getattr(prompt_provider, "_agents", None) if prompt_provider is not None else None
    if not callable(reg_method) and not isinstance(raw_agents, dict):
        return None

    def _register(name: str, remote_agent: Any) -> None:
        if callable(reg_method):
            reg_method(name, remote_agent)
        elif isinstance(raw_agents, dict):
            raw_agents[name] = remote_agent
        apply_registry = getattr(prompt_provider, "_apply_agent_registry", None)
        if callable(apply_registry):
            apply_registry()
        agents_map[name] = remote_agent
        if name not in available_agents:
            available_agents.append(name)
        meta["available_agents"] = list(dict.fromkeys([*available_agents, name]))

    return _register


async def _live_a2a(payload: A2ACommand, args: _LiveDispatchArgs) -> CommandOutcome:
    from fast_agent.commands.handlers import a2a as a2a_handlers
    from fast_agent.ui.live.a2a_sheet import (
        A2AAgentSheet,
        A2AConnectFormInput,
        A2ASheetResult,
    )

    if payload.error:
        outcome = CommandOutcome()
        outcome.add_message(payload.error, channel="error", right_info="a2a")
        return outcome

    provider = (
        args.prompt_provider if args.prompt_provider is not None else args.context.agent_provider
    )
    agents_map = _extract_agents_map(provider, args.available_agents)
    register_agent = _build_register_agent_fn(
        provider, agents_map, args.available_agents, args.meta
    )

    raw_tokens = args.raw_input.strip().split()
    action_lower = (payload.action or "").strip().lower()
    is_bare_a2a = (not action_lower) or (len(raw_tokens) == 1 and raw_tokens[0].lower() == "/a2a")
    is_browse_action = action_lower in ("list", "status")
    is_detail_action = action_lower in ("tasks", "card", "transport")
    is_interactive_connect = (
        action_lower == "connect"
        and not (payload.argument or "").strip()
        and not args.is_turn_active_fn()
    )

    if (
        (is_bare_a2a or is_browse_action or is_detail_action or is_interactive_connect)
        and isinstance(args.context.io, LiveCommandIO)
        and args.context.io.has_sheet_host
    ):

        def _current_summaries() -> list[a2a_handlers.A2AAgentSummary]:
            visible_map = _extract_visible_agents_map(provider, args.available_agents)
            return a2a_handlers.list_a2a_agent_summaries(visible_map)

        async def _refresh_summaries() -> list[a2a_handlers.A2AAgentSummary]:
            return _current_summaries()

        async def _reset_fn(target_agent: str) -> str | None:
            if args.is_turn_active_fn():
                raise RuntimeError("Wait for the active turn to finish before resetting A2A state.")
            cur_map = _extract_agents_map(provider, args.available_agents)
            remote = cur_map.get(target_agent)
            if remote is None or not hasattr(remote, "reset_a2a_state"):
                raise RuntimeError(f"Agent '{target_agent}' is not an A2A agent.")
            remote.reset_a2a_state()
            return f"● reset a2a state for {target_agent}"

        async def _connect_fn(form: A2AConnectFormInput) -> str | None:
            if args.is_turn_active_fn():
                raise RuntimeError(
                    "Wait for the active turn to finish before connecting a new A2A agent."
                )
            if register_agent is None:
                raise RuntimeError("A2A agent registration is unavailable in this session.")
            cur_map = _extract_agents_map(provider, args.available_agents)
            existing = set(args.available_agents) | set(cur_map.keys())
            connect_out, remote = await a2a_handlers.connect_a2a_remote_agent(
                request=form.request,
                existing_names=existing,
                register_agent=register_agent,
                auth_token=form.auth_token,
            )
            if remote is None:
                err = (
                    connect_out.messages[0].plain_text()
                    if connect_out.messages
                    else "Unable to connect to A2A agent."
                )
                raise RuntimeError(err)
            _refresh_live_agents(provider, args.current_agent, connect_out, args.meta)
            target_name = connect_out.switch_agent or form.name
            if target_name:
                avail = list(args.meta.get("available_agents") or args.available_agents)
                if target_name not in avail:
                    avail.append(target_name)
                args.meta["available_agents"] = avail
            return target_name

        target_arg = (payload.argument or "").strip().lstrip("@")
        sheet_kwargs: dict[str, Any] = {
            "refresh_summaries": _refresh_summaries,
            "reset_fn": _reset_fn,
            "connect_fn": _connect_fn,
            "open_connect": is_interactive_connect,
        }
        if is_detail_action:
            sheet_kwargs["initial_view"] = action_lower
            sheet_kwargs["initial_agent"] = target_arg or args.current_agent
        elif action_lower == "status" and target_arg:
            sheet_kwargs["initial_agent"] = target_arg
        if "is_turn_active" in inspect.signature(A2AAgentSheet.__init__).parameters:
            sheet_kwargs["is_turn_active"] = args.is_turn_active_fn

        sheet = A2AAgentSheet(_current_summaries(), **sheet_kwargs)
        res = await args.context.io.run_sheet(sheet)
        outcome = CommandOutcome()
        if isinstance(res, A2ASheetResult) and res.action in ("switch_agent", "connected"):
            still_active = args.is_turn_active_fn()
            _refresh_live_agents(provider, args.current_agent, outcome, args.meta)
            avail = list(args.meta.get("available_agents") or args.available_agents)
            if res.agent_name not in avail:
                avail.append(res.agent_name)
            args.meta["available_agents"] = avail
            if still_active:
                outcome.switch_agent = None
                args.meta["requeue_text"] = f"@{res.agent_name}"
                if res.action == "switch_agent":
                    outcome.add_message(
                        f"Queued switch to @{res.agent_name} for next turn.",
                        channel="info",
                        right_info="a2a",
                    )
            else:
                outcome.switch_agent = res.agent_name
                outcome.requires_refresh = True
                if res.action == "switch_agent":
                    outcome.add_message(
                        f"Switched agent to {res.agent_name}.",
                        channel="info",
                        right_info="a2a",
                    )
        return outcome

    if args.is_turn_active_fn():
        return _defer_active_turn_outcome()

    action_name = payload.action or "list"
    visible_agents_map = (
        _extract_visible_agents_map(provider, args.available_agents)
        if action_name == "list"
        else agents_map
    )
    out = await a2a_handlers.handle_a2a(
        action=action_name,
        argument=payload.argument,
        error=payload.error,
        current_agent=args.current_agent,
        agents_map=visible_agents_map,
        available_names=list(dict.fromkeys([*args.available_agents, *agents_map.keys()])),
        register_agent=register_agent,
    )
    if out.requires_refresh:
        _refresh_live_agents(provider, args.current_agent, out, args.meta)
        if out.switch_agent:
            avail = list(args.meta.get("available_agents") or args.available_agents)
            if out.switch_agent not in avail:
                avail.append(out.switch_agent)
            args.meta["available_agents"] = avail
    return out


async def _live_discover(payload: DiscoverCommand, args: _LiveDispatchArgs) -> CommandOutcome:
    from fast_agent.commands.handlers import discover as discover_handlers

    if payload.error:
        outcome = CommandOutcome()
        outcome.add_message(payload.error, channel="error", right_info="discover")
        return outcome

    provider = (
        args.prompt_provider if args.prompt_provider is not None else args.context.agent_provider
    )
    outcome = await discover_handlers.handle_discover_command(
        args.context,
        agent_name=args.current_agent,
        argument=payload.argument,
        preset_kind=payload.preset_kind,
        authority="human_interactive",
        manager=provider,
        is_turn_active_fn=args.is_turn_active_fn,
    )
    if (
        outcome.requires_refresh
        and args.reducer is not None
        and hasattr(args.reducer, "sync_world_from_provider")
    ):
        args.reducer.sync_world_from_provider(args.prompt_provider, args.current_agent)

    if any(m.metadata and m.metadata.get("open_mcp_inspector") for m in outcome.messages):
        mcp_outcome = await _handle_live_mcp_status(
            args.context,
            prompt_provider=args.prompt_provider,
            agent_name=args.current_agent,
            is_turn_active=args.is_turn_active_fn,
            extra_meta=args.meta,
        )
        outcome.messages.extend(mcp_outcome.messages)
        if mcp_outcome.requires_refresh:
            outcome.requires_refresh = True

    return outcome


async def _live_image_gen(payload: ImageGenCommand, args: _LiveDispatchArgs) -> CommandOutcome:
    from fast_agent.core.exceptions import AgentConfigError, ProviderKeyError
    from fast_agent.tools.image_gen import IMAGE_GEN_AUTO_SPEC
    from fast_agent.ui.live.image_gen_sheet import (
        ImageGenSheet,
        ImageGenSheetResult,
        format_image_gen_error,
        format_image_gen_status,
        format_resolved_overrides,
    )

    if payload.error:
        outcome = CommandOutcome()
        outcome.add_message(payload.error, channel="error", right_info="image-gen")
        return outcome

    if payload.action == "help":
        if args.is_turn_active_fn():
            return _defer_active_turn_outcome()
        outcome = CommandOutcome()
        outcome.add_message(
            "Usage: /image-gen [status|off|auto|<model>] — open picker, inspect status, disable, or select a model.",
            channel="info",
            right_info="image-gen",
        )
        return outcome

    provider = (
        args.prompt_provider if args.prompt_provider is not None else args.context.agent_provider
    )
    agent_obj: Any = None
    if provider is not None and hasattr(provider, "_agent"):
        with suppress(Exception):
            agent_obj = provider._agent(args.current_agent)
    if agent_obj is None and hasattr(args.context.agent_provider, "_agent"):
        with suppress(Exception):
            agent_obj = args.context.agent_provider._agent(args.current_agent)

    if (
        agent_obj is None
        or not callable(getattr(agent_obj, "set_image_gen", None))
        or not getattr(agent_obj, "image_gen_supported", True)
    ):
        if args.is_turn_active_fn():
            return _defer_active_turn_outcome()
        outcome = CommandOutcome()
        outcome.add_message(
            f"Image generation is not available for agent '{args.current_agent}'.",
            channel="error",
            right_info="image-gen",
        )
        return outcome

    def _lookup_credential_sync(target_spec: str | None) -> str | None:
        if not target_spec:
            return None
        opts_fn = getattr(agent_obj, "image_gen_model_options", None)
        if not callable(opts_fn):
            return None
        with suppress(Exception):
            opts = opts_fn()
            for opt in opts:
                if not opt.is_auto and opt.spec == target_spec and opt.credential:
                    return opt.credential
            for opt in opts:
                if opt.resolved is not None and opt.resolved.spec == target_spec and opt.credential:
                    return opt.credential
        return None

    def _sync_world() -> None:
        if args.reducer is not None and hasattr(args.reducer, "sync_world_from_provider"):
            args.reducer.sync_world_from_provider(args.prompt_provider, args.current_agent)

    live_io = args.context.io if isinstance(args.context.io, LiveCommandIO) else None
    if payload.action == "sheet" and live_io is not None and live_io.has_sheet_host:
        sheet = ImageGenSheet(agent_obj, is_turn_active=args.is_turn_active_fn)
        res = await live_io.run_sheet(sheet)
        outcome = CommandOutcome()
        if isinstance(res, ImageGenSheetResult) and res.changed:
            _sync_world()
            outcome.requires_refresh = True
            outcome.add_message(
                format_image_gen_status(res.spec, res.credential),
                channel="info",
                right_info="image-gen",
            )
        return outcome

    if args.is_turn_active_fn():
        return _defer_active_turn_outcome()

    if payload.action in ("status", "sheet"):
        raw_cur = getattr(agent_obj, "image_gen_model", None)
        current = raw_cur if isinstance(raw_cur, str) and raw_cur else None
        cred = await asyncio.to_thread(_lookup_credential_sync, current) if current else None
        outcome = CommandOutcome()
        outcome.add_message(
            format_image_gen_status(current, cred),
            channel="info",
            right_info="image-gen",
        )
        return outcome

    if payload.action == "off":
        try:
            await asyncio.to_thread(agent_obj.set_image_gen, None)
        except (ProviderKeyError, ValueError, AgentConfigError) as exc:
            outcome = CommandOutcome()
            outcome.add_message(
                format_image_gen_error(exc),
                channel="error",
                right_info="image-gen",
            )
            return outcome
        _sync_world()
        outcome = CommandOutcome(requires_refresh=True)
        outcome.add_message(
            format_image_gen_status(None),
            channel="info",
            right_info="image-gen",
        )
        return outcome

    target_spec = payload.spec or IMAGE_GEN_AUTO_SPEC

    def _apply_spec() -> tuple[Any, str | None]:
        resolved = agent_obj.set_image_gen(target_spec)
        resolved_spec = (
            resolved.spec if resolved is not None else getattr(agent_obj, "image_gen_model", None)
        )
        cred = _lookup_credential_sync(resolved_spec)
        return resolved, cred

    try:
        resolved, cred = await asyncio.to_thread(_apply_spec)
    except (ProviderKeyError, ValueError, AgentConfigError) as exc:
        outcome = CommandOutcome()
        outcome.add_message(
            format_image_gen_error(exc),
            channel="error",
            right_info="image-gen",
        )
        return outcome

    _sync_world()
    final_spec = (
        resolved.spec if resolved is not None else getattr(agent_obj, "image_gen_model", None)
    )
    overrides = format_resolved_overrides(resolved)
    outcome = CommandOutcome(requires_refresh=True)
    outcome.add_message(
        format_image_gen_status(final_spec, cred, overrides=overrides),
        channel="info",
        right_info="image-gen",
    )
    return outcome


async def _live_model_switch(
    payload: ModelSwitchCommand,
    args: _LiveDispatchArgs,
) -> CommandOutcome | None:
    from fast_agent.commands.payload_routes import dispatch_standard_command_payload

    effective_payload = payload
    live_io = args.context.io if isinstance(args.context.io, LiveCommandIO) else None

    if not (payload.value or "").strip() and (args.is_turn_active or args.is_turn_active_fn()):
        if live_io is None or not live_io.has_sheet_host:
            return _defer_active_turn_outcome()
        initial_provider: str | None = None
        default_model: str | None = None
        if args.prompt_provider is not None:
            with suppress(Exception):
                agent_obj = args.prompt_provider._agent(args.current_agent)
                llm = getattr(agent_obj, "llm", None)
                if llm is not None:
                    prov = getattr(llm, "provider", None)
                    initial_provider = getattr(prov, "config_name", None) or (
                        str(prov) if prov else None
                    )
                    from fast_agent.commands.model_capabilities import resolve_resolved_model

                    resolved = resolve_resolved_model(llm)
                    default_model = (
                        resolved.selected_model_name
                        if resolved
                        else getattr(llm, "model_name", None)
                    )
        if default_model is None and args.store is not None:
            default_model = args.store.world.model
            initial_provider = initial_provider or args.store.world.provider or None

        if live_io is not None:
            selected = await live_io.prompt_model_selection(
                initial_provider=initial_provider,
                default_model=default_model,
                is_turn_active=args.is_turn_active_fn,
            )
        else:
            selected = await args.context.io.prompt_model_selection(
                initial_provider=initial_provider,
                default_model=default_model,
            )
        if not selected or not selected.strip():
            outcome = CommandOutcome()
            outcome.add_message("Model switch cancelled.", channel="warning", right_info="model")
            return outcome

        cleaned_spec = selected.strip()
        still_active = args.is_turn_active_fn()
        if still_active:
            queued_cmd = f"/model switch {cleaned_spec}"
            args.meta["requeue_text"] = queued_cmd
            outcome = CommandOutcome()
            outcome.add_message(
                f"○ {queued_cmd} queued · applies next turn",
                channel="info",
                right_info="model",
            )
            return outcome
        effective_payload = ModelSwitchCommand(value=cleaned_spec)

    out = await dispatch_standard_command_payload(
        effective_payload,
        context=args.context,
        prompt_provider=args.prompt_provider,
        current_agent=args.current_agent,
        quiet_send_func=args.quiet_send_func,
        on_agents_refreshed=lambda res: _refresh_live_agents(
            args.prompt_provider, args.current_agent, res, args.meta
        ),
        on_history_mutated=lambda agent_name: _rehydrate_store_from_agent(
            args.prompt_provider, agent_name, args.store, args.reducer
        ),
        on_history_cleared_all=lambda agent_name: _clear_transcript(
            args.store, args.reducer, prompt_provider=args.prompt_provider, agent_name=agent_name
        ),
    )
    if out is not None and not any(m.channel == "error" for m in out.messages):
        switched_spec = (effective_payload.value or "").strip()
        if not switched_spec and live_io is not None and live_io._last_selected_model:
            switched_spec = live_io._last_selected_model
        if switched_spec:
            if live_io is not None:
                from fast_agent.paths import resolve_home_dir
                from fast_agent.ui.model_recents import record_recent

                live_io.record_recent_model(switched_spec)
                settings = get_settings()
                if not settings._fast_agent_no_home:
                    await asyncio.to_thread(
                        record_recent, resolve_home_dir(settings), switched_spec
                    )
            elif args.store is not None:
                args.store.record_recent_model(switched_spec)
    return out


async def _live_command_error(payload: CommandError, _args: _LiveDispatchArgs) -> CommandOutcome:
    outcome = CommandOutcome()
    outcome.add_message(payload.message, channel="error")
    return outcome


async def _live_interrupt(_payload: InterruptCommand, args: _LiveDispatchArgs) -> CommandOutcome:
    args.meta["stop_turn"] = True
    return CommandOutcome()


async def _live_resume_or_switch_session(
    payload: ResumeSessionCommand | SwitchSessionCommand,
    args: _LiveDispatchArgs,
) -> CommandOutcome | None:
    from fast_agent.commands.payload_routes import dispatch_standard_command_payload

    will_rehydrate = (
        args.store is not None
        and args.reducer is not None
        and (
            hasattr(args.reducer, "rehydrate_from_agent")
            or hasattr(args.reducer, "hydrate_from_history")
        )
    )
    live_io = args.context.io if isinstance(args.context.io, LiveCommandIO) else None
    if will_rehydrate and live_io is not None:
        live_io._suppress_history_overview = True
    try:
        out = await dispatch_standard_command_payload(
            payload,
            context=args.context,
            prompt_provider=args.prompt_provider,
            current_agent=args.current_agent,
            quiet_send_func=args.quiet_send_func,
            on_history_mutated=lambda agent_name: _rehydrate_store_from_agent(
                args.prompt_provider, agent_name, args.store, args.reducer
            ),
        )
    finally:
        if live_io is not None:
            live_io._suppress_history_overview = False
    if out is not None and will_rehydrate and args.store is not None and args.store.turns:
        out.messages = [
            m
            for m in out.messages
            if (m.title or "").strip().lower() != "last assistant message"
            and not m.plain_text().strip().startswith("Agents have shell")
        ]
    return out


async def _live_warm(payload: WarmCommand, args: _LiveDispatchArgs) -> CommandOutcome | None:
    from fast_agent.commands.payload_routes import dispatch_standard_command_payload

    out = await dispatch_standard_command_payload(
        payload,
        context=args.context,
        prompt_provider=args.prompt_provider,
        current_agent=args.current_agent,
    )
    if args.reducer is not None and hasattr(args.reducer, "sync_world_from_provider"):
        args.reducer.sync_world_from_provider(args.prompt_provider, args.current_agent)
    return out


_LIVE_PAYLOAD_OVERRIDES: dict[type[CommandPayload], _LivePayloadHandler] = {
    SwitchAgentCommand: _live_switch_agent,
    HashAgentCommand: _live_hash_agent,
    ShellCommand: _live_shell_command,
    ShowMcpStatusCommand: _live_show_mcp_status,
    McpListCommand: _live_show_mcp_status,
    McpCacheCommand: _live_show_mcp_status,
    McpConnectCommand: _live_mcp_connect,
    EventsCommand: _live_events,
    ListSkillsCommand: _live_list_skills,
    ListToolsCommand: _live_list_tools,
    SkillsCommand: _live_skills_command,
    ModelSwitchCommand: _live_model_switch,
    AttachCommand: _live_attach,
    A2ACommand: _live_a2a,
    ImageGenCommand: _live_image_gen,
    DiscoverCommand: _live_discover,
    CommandError: _live_command_error,
    InterruptCommand: _live_interrupt,
    ResumeSessionCommand: _live_resume_or_switch_session,
    SwitchSessionCommand: _live_resume_or_switch_session,
    WarmCommand: _live_warm,
}


async def _execute_payload(
    payload: CommandPayload,
    *,
    context: CommandContext,
    prompt_provider: Any,
    current_agent: str,
    available_agents: list[str],
    raw_input: str = "",
    store: SessionActivityStore | None = None,
    reducer: Any | None = None,
    quiet_send_func: Callable[[Any, str], Awaitable[str]] | None = None,
    is_turn_active: bool = False,
    is_turn_active_fn: Callable[[], bool] | None = None,
    mode: Literal["fullscreen", "scrollback"] = "scrollback",
    extra_meta: dict[str, Any] | None = None,
) -> CommandOutcome | None:
    from fast_agent.commands.payload_routes import dispatch_standard_command_payload

    meta = extra_meta if extra_meta is not None else {}
    plugin_request = plugin_command_parts(payload)
    if plugin_request is not None:
        plugin_outcome = await _try_execute_plugin_command(
            *plugin_request,
            context=context,
            prompt_provider=prompt_provider,
            current_agent=current_agent,
        )
        if plugin_outcome is not None:
            if plugin_outcome.requires_refresh:
                _refresh_live_agents(prompt_provider, current_agent, plugin_outcome, meta)
            return plugin_outcome
    if isinstance(payload, UnknownCommand):
        outcome = CommandOutcome()
        outcome.add_message(f"Unknown command: {payload.command}", channel="warning")
        return outcome

    live_active_fn = (
        is_turn_active_fn if is_turn_active_fn is not None else (lambda: is_turn_active)
    )
    override = _LIVE_PAYLOAD_OVERRIDES.get(type(payload))
    if override is not None:
        return await override(
            payload,
            _LiveDispatchArgs(
                context=context,
                prompt_provider=prompt_provider,
                current_agent=current_agent,
                available_agents=available_agents,
                raw_input=raw_input,
                store=store,
                reducer=reducer,
                quiet_send_func=quiet_send_func,
                is_turn_active=is_turn_active,
                is_turn_active_fn=live_active_fn,
                mode=mode,
                meta=meta,
            ),
        )

    outcome = await dispatch_standard_command_payload(
        payload,
        context=context,
        prompt_provider=prompt_provider,
        current_agent=current_agent,
        quiet_send_func=quiet_send_func,
        on_agents_refreshed=lambda out: _refresh_live_agents(
            prompt_provider, current_agent, out, meta
        ),
        on_history_mutated=lambda agent_name: _rehydrate_store_from_agent(
            prompt_provider, agent_name, store, reducer
        ),
        on_history_cleared_all=lambda agent_name: _clear_transcript(
            store, reducer, prompt_provider=prompt_provider, agent_name=agent_name
        ),
    )
    if outcome is not None:
        return outcome

    fallback = CommandOutcome()
    fallback.add_message(
        f"Command '{type(payload).__name__}' is not yet supported in live mode.",
        channel="warning",
    )
    return fallback
