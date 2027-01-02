"""F5: inspect the active agent, its capabilities and its MCP configuration."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from rich.text import Text

from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.subagent_tool import set_subagent_tool_enabled, subagent_tool_enabled
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.commands.mcp_command_intents import configured_connect_command
from fast_agent.config.discovery import resolve_effective_discovery_settings
from fast_agent.core.agent_capabilities import (
    agent_capability_mode_supported,
    resolve_agent_capability_mode,
)
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.harness_tools import (
    GET_RESOURCE_TOOL_NAME,
    SLASH_COMMAND_TOOL_NAME,
    harness_tools_enabled,
    set_harness_tools,
)
from fast_agent.mcp.server_config import McpConnectionDisplay, McpServerConfig
from fast_agent.mcp.server_lifecycle import server_inventory_for
from fast_agent.session import display_session_name
from fast_agent.skills import SKILLS_DEFAULT
from fast_agent.skills.scope import get_manager_directory
from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.mcp_auth import auth_line
from fast_agent.ui.live.mcp_entry import McpEntryEditor
from fast_agent.ui.live.sheet_host import (
    InputEvent,
    KeyEvent,
    SheetStep,
    TextEvent,
    compact_viewport,
    detail_scroll_delta,
    is_space_event,
    step_list_cursor,
    step_tab_index,
)
from fast_agent.ui.sheet_hints import PRIO_ANCHOR, action_hint, esc_hint, list_hints
from fast_agent.ui.sheet_primitives import SheetDetail, SheetFrame, SheetRow, SheetTab
from fast_agent.ui.skill_capabilities import format_compact_skill_path
from fast_agent.utils.text import sanitize_display_text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fast_agent.session.session_manager import Session
    from fast_agent.trace import Capture


@dataclass(frozen=True, slots=True)
class _Item:
    row: SheetRow
    lines: tuple[str | Text, ...]
    set_enabled: Callable[[bool], object] | None = None
    server: McpServerConfig | None = None
    connection: McpConnectionDisplay | None = None


@dataclass(slots=True)
class _PendingAction:
    status: str
    task: asyncio.Task[None] | None = None


def _state(enabled: bool) -> str:
    return "on" if enabled else "off"


def _switch(
    key: str,
    label: str,
    enabled: bool,
    setter: Callable[[bool], object],
    *lines: str,
    locked: str = "",
) -> _Item:
    row = SheetRow(
        key,
        label,
        marked=enabled if not locked else None,
        square_mark=True,
        trail=f"{_state(enabled)} · locked" if locked else _state(enabled),
        trail_slot="state.ok_tick" if enabled else "text",
    )
    return _Item(row, (locked, *lines) if locked else lines, None if locked else setter)


def _capabilities(agent: object) -> list[_Item]:
    if not isinstance(agent, ToolAgent):
        return []

    config = agent.config
    role = agent.herdr_role if isinstance(agent, McpAgent) else "off"
    locked = "" if agent_capability_mode_supported(agent) else "Read-only for this agent."
    source = config.subagent_activation_source
    subagent_lock = locked
    if config.subagents is False and source in {"configuration", "cli"}:
        subagent_lock = f"Subagents are disabled by {source}."
    delegation = "Use subagent for short, self-contained tasks."
    if role == "coordinator":
        delegation += (
            " Herdr can replace subagent for interactive or long-running work. "
            "Use herdr_delegate to start a worker you can message again."
        )
    items = [
        _switch(
            "subagents",
            "Subagents",
            subagent_tool_enabled(agent),
            lambda enabled: set_subagent_tool_enabled(agent, enabled),
            delegation,
            "",
            f"subagents: {'default' if config.subagents is None else _state(config.subagents)}"
            + (f" · {source}" if source else ""),
            f"Model override: {'configured' if config.subagent_model else 'none'}",
            locked=subagent_lock,
        ),
        _switch(
            "harness_tools",
            "Harness tools",
            harness_tools_enabled(agent),
            lambda enabled: set_harness_tools(agent, enabled),
            "The model can read resources, attach or detach MCP servers and change "
            "skills using supported commands.",
            "",
            f"Tools: {SLASH_COMMAND_TOOL_NAME}, {GET_RESOURCE_TOOL_NAME}",
            f"harness_tools: {_state(config.harness_tools)}",
            locked=locked,
        ),
    ]
    if not isinstance(agent, McpAgent):
        return items

    settings = agent.context.config if agent.context else None
    discovery = resolve_effective_discovery_settings(settings) if settings else None
    search = (
        (
            f"discovery.tools_enabled: {_state(discovery.tools_enabled)} (configured)",
            f"Registries: {len(discovery.registry_urls)} · sites: {len(discovery.sites)}",
            f"Live search: {discovery.live_search} · localhost: {_state(discovery.allow_local)}",
            f"Private origins allowed: {len(discovery.allow_private_origins)}",
        )
        if discovery
        else ()
    )
    items.append(
        _switch(
            "discovery",
            "Agent resource discovery",
            agent.discovery_tools_enabled,
            agent.set_discovery_tools_enabled,
            "Search registries and sites with discover_search. The model can also "
            "connect servers (discover_connect_mcp) and install skills (discover_fetch_skill).",
            "",
            *search,
            locked=locked,
        )
    )
    return items


def _session_runtime(session: Session | None, capture: Capture | None) -> list[_Item]:
    if session is None:
        history_state = "Not saved"
        history_lines = (
            "No saved session is attached. This history won't be available to resume.",
            "To save history next time, enable session_history and omit --no-home.",
            "With --atif2, also pass --atif2-with-session.",
        )
    else:
        history_state = "Journal v9" if session.journal is not None else "Legacy v8"
        label = display_session_name(
            session.session_id, session_format=session.snapshot.schema_version
        )
        history_lines = (
            "Conversation history is saved for this session.",
            f"Session: {sanitize_display_text(label, preserve_newlines=False)}",
            f"Storage: {sanitize_display_text(str(session.directory), preserve_newlines=False)}",
            "To start without saved history next time, pass --no-home.",
        )

    recording = capture is not None and capture.active
    if capture is None or (not recording and capture.error is None):
        atif_state = "Off"
        atif_lines = (
            "No live ATIF v2 capture is active for this run.",
            "To record next time, launch with --atif2 PATH.",
            "Add --atif2-with-session to also save resumable history.",
        )
    else:
        atif_state = "Recording" if recording else "Failed"
        description = (
            "Recording this run as it happens, independently of saved session history."
            if recording
            else "ATIF v2 capture stopped after an error."
        )
        atif_lines = (
            description,
            f"Output: {sanitize_display_text(str(capture.context.output), preserve_newlines=False)}",
            "Tool error output: omitted (error codes kept)"
            if capture.exclude_tool_errors
            else "Tool error output: included",
        )
    return [
        _Item(
            SheetRow(
                "session_history",
                "Session history",
                trail=history_state,
                trail_slot="text",
                section="Runtime",
            ),
            history_lines,
        ),
        _Item(SheetRow("atif2", "ATIF v2", trail=atif_state, trail_slot="text"), atif_lines),
    ]


def _agent_runtime(agent: McpAgent) -> list[_Item]:
    role = agent.herdr_role
    settings = agent.context.config if agent.context else None
    herdr = {
        "coordinator": "Use herdr_delegate for ongoing work in another terminal. "
        "Follow up with herdr_send, check progress with herdr_list or herdr_read, "
        "then finish with herdr_close.",
        "worker": "This worker can report to its parent with herdr_send, not start workers.",
        "off": "No Herdr tools are active. They require a Herdr terminal and host shell access.",
    }
    herdr_settings = [herdr[role], ""]
    if settings:
        herdr_settings.append(f"herdr.enabled: {str(settings.herdr.enabled).lower()}")
    if agent.config.herdr is not None:
        herdr_settings.append(f"Agent override: {_state(agent.config.herdr)}")
    ptc = settings.ptc if settings else None
    ptc_settings = (
        (
            f"Type checking: {_state(ptc.type_check)}",
            f"Function persistence: {ptc.function_persistence}",
            f"Sandbox: {ptc.max_memory_mb} MB · {ptc.max_duration_seconds:g}s compute",
        )
        if ptc
        else ()
    )
    return [
        _Item(
            SheetRow("herdr", "Herdr", trail=role, trail_slot="text"),
            tuple(herdr_settings),
        ),
        _Item(
            SheetRow(
                "ptc",
                "Programmatic tools (PTC)",
                trail=_state(agent.ptc_enabled),
                trail_slot="text",
            ),
            (
                "Call tools from Python in exec_sandbox. This does not grant extra tools.",
                "",
                f"Tool search allowed: {_state(agent.ptc_search_enabled)}",
                *ptc_settings,
            ),
        ),
        _Item(
            SheetRow(
                "shell", "Shell", trail=_state(agent.shell_runtime_enabled), trail_slot="text"
            ),
            (
                "Shell access lets the model run commands in the configured environment.",
                "",
                f"Activation: {', '.join(agent.shell_access_modes) or 'none'}",
            ),
        ),
        _skills(agent),
    ]


def _server_item(agent: object, server: McpServerConfig) -> _Item:
    lines: list[str | Text] = []
    display = None
    if server.transport is not None:
        transport = f"stdio ({server.launcher})" if server.launcher else server.transport
        if isinstance(agent, McpAgent) and server.transport in ("http", "sse"):
            display = agent.mcp_config.connection_display(server)
            if display.endpoint:
                lines.append(f"URL: {display.endpoint}")
            if display.auth_mode == "headers_auto":
                lines.append("HTTP headers: configured")
        lines.append(f"Source: {'project' if server.source == 'central' else server.source}")
        if server.source in ("global", "central", "card"):
            startup = (
                "Auto-connect"
                if server.auto_connect
                else ("When selected" if server.load_on_start else "Manual")
            )
            lines.append(f"Startup: {startup}")
        if server.protocol_mode and server.protocol_mode != "auto":
            transport += f" · protocol: {server.protocol_mode}"
        lines.append(f"Transport: {transport}")
        if not server.include_instructions:
            lines.append("Server instructions: off")
        if not server.definition_cache:
            lines.append("Definition cache: off")
        if server.tools is not None:
            lines.append(f"Server tool filter: {', '.join(server.tools) or 'no tools'}")
    if isinstance(agent, McpAgent):
        for label, filters in (
            ("tools", agent.config.tools),
            ("resources", agent.config.resources),
            ("prompts", agent.config.prompts),
        ):
            if server.name in filters:
                lines.append(f"Agent filter patterns for {label}: {len(filters[server.name])}")
    if server.source == "runtime" and server.state == "attached":
        lines.extend(("", "Press e to edit or save this connection."))
    elif server.state == "failed":
        lines.extend(("", "Use /mcp to retry or dismiss this connection."))
    elif server.state == "attached":
        lines.extend(("", "Use /mcp disconnect before changing the target."))
    elif server.target_editable:
        lines.extend(("", f"Options: {configured_connect_command(server.key)}"))
    else:
        lines.extend(("", "Use /mcp to manage connections."))
    row = SheetRow(
        server.key,
        server.label,
        meta=display.host if display else "",
        trail=server.state,
        trail_slot="text",
    )
    return _Item(row, tuple(lines), server=server, connection=display)


def _servers(agent: object) -> list[_Item]:
    if isinstance(agent, McpAgent):
        return [_server_item(agent, server) for server in agent.mcp_config.servers()]
    inventory = server_inventory_for(agent)
    if inventory is None:
        return []
    return [
        _server_item(agent, McpServerConfig(s.key, s.name, s.label, s.phase.name.lower()))
        for s in inventory.servers
    ]


def _skills(agent: McpAgent) -> _Item:
    # Read the runtime snapshot, not the marketplace or a fresh scan of skill directories.
    local = len(agent.skill_manifests)
    registries = agent.runtime_mcp_skill_registries()
    mcp = sum(len(reg.skills) for reg in registries)
    source = "inherited" if agent.config.skills is SKILLS_DEFAULT else "agent override"
    settings = agent.context.config if agent.context else None
    lines = [f"Local skills: {local} loaded · {source}"]
    if settings:
        managed = get_manager_directory(settings)
        lines.append(f"Managed directory: {format_compact_skill_path(managed)}")
    lines.append(f"Agent mcp_skills: {_state(agent.config.mcp_skills)}")
    if settings:
        lines.extend(
            (
                f"skills.mcp.enabled: {_state(settings.skills.mcp.enabled)}",
                f"skills.mcp.allow_dynamic: {_state(settings.skills.mcp.allow_dynamic)}",
            )
        )
    servers = sum(bool(reg.skills) for reg in registries)
    lines.extend(
        (
            f"MCP skills: {mcp} cached from {servers} {'server' if servers == 1 else 'servers'}",
            "Enter  Browse and manage skills (/skills)",
        )
    )
    return _Item(
        SheetRow("skills", "Skills", trail=f"{local} local · {mcp} MCP", trail_slot="text"),
        tuple(lines),
    )


class HarnessSheet:
    """Inspect one agent. Changes take effect immediately, never mid-turn or after reload."""

    def __init__(
        self,
        name: str,
        agent: object,
        *,
        session: Session | None,
        capture: Capture | None,
        is_turn_active: Callable[[], bool],
        is_current: Callable[[], bool],
        on_change: Callable[[], None],
        open_skills: Callable[[], Awaitable[bool]],
        connect: Callable[[McpServerConfig], Awaitable[str]] | None,
    ) -> None:
        self._name = name
        self._agent = agent
        self._session = session
        self._capture = capture
        self._is_turn_active = is_turn_active
        self._is_current = is_current
        self._on_change = on_change
        self._open_skills = open_skills
        self._connect = connect
        self._pending: _PendingAction | None = None
        self._notice = ""
        self._login_status: dict[McpServerConfig, str] = {}
        self._opening_skills = False
        self._in_subview = False
        self._finish: Callable[[None], None] | None = None
        self._tab = self._cursor = self._scroll = 0
        self._show_detail = True
        self._compact = False
        self._status = ""
        self._groups = [self._capability_items(), _servers(agent)]
        self._editor: McpEntryEditor | None = None

    def _capability_items(self) -> list[_Item]:
        items = _capabilities(self._agent)
        items.extend(_session_runtime(self._session, self._capture))
        if isinstance(self._agent, McpAgent):
            items.extend(_agent_runtime(self._agent))
        return items

    def focus_mcp(self, key: str | None = None, *, in_subview: bool = False) -> None:
        """Jump directly to MCP Config without changing the normal F5 default."""
        self._in_subview = in_subview
        self._tab = 1
        self._cursor = next((i for i, item in enumerate(self._groups[1]) if item.row.key == key), 0)
        self._scroll = 0

    @property
    def selected_mcp_key(self) -> str | None:
        if self._tab == 1 and self._groups[1]:
            return self._groups[1][self._cursor].row.key
        return None

    def set_finish_callback(self, callback: Callable[[None], None]) -> None:
        self._finish = callback

    async def _browse_skills(self) -> None:
        try:
            staged = await self._open_skills()
        finally:
            self._opening_skills = False
        if staged and self._finish:
            self._finish(None)
        elif self._is_current():
            self._groups[0] = self._capability_items()
        else:
            self._status = "Agent changed. Reopen the harness."

    def set_viewport(self, cols: int, rows: int) -> None:
        self._compact = compact_viewport(cols, rows)

    def _on_skills_row(self) -> bool:
        if self._tab != 0 or not self._groups[0]:
            return False
        return self._groups[0][self._cursor].row.key == "skills"

    def _can_edit_servers(self) -> bool:
        return (
            self._tab == 1
            and isinstance(self._agent, McpAgent)
            and agent_capability_mode_supported(self._agent)
            and not self._is_turn_active()
        )

    def _refresh_servers(self, key: str) -> None:
        servers = self._groups[1] = _servers(self._agent)
        self._cursor = next(
            (i for i, item in enumerate(servers) if item.row.key == key),
            min(self._cursor, max(0, len(servers) - 1)),
        )
        self._editor = None
        self._scroll = 0
        self._on_change()

    def _server_action(self, key: str, item: _Item) -> SheetStep[None]:
        server = item.server
        if not server or self._is_turn_active() or not isinstance(self._agent, McpAgent):
            return SheetStep()
        if not self._is_current():
            self._status = "Agent changed. Reopen the harness."
            return SheetStep()
        config = self._agent.mcp_config
        connect = self._connect if key == "c" else None
        if key == "c":
            if not connect or not self._can_edit_servers() or not server.target_editable:
                return SheetStep()
            pending = _PendingAction(f"Connecting to {server.label}…")
        elif item.connection and item.connection.oauth_storage == "keyring":
            pending = _PendingAction("Checking saved login in the OS keyring…")
        else:
            return SheetStep()
        self._pending = pending

        async def run() -> None:
            if self._pending is not pending:  # Cancelled before the effect started.
                return
            pending.task = asyncio.current_task()
            try:
                if connect:
                    self._login_status.clear()
                    self._notice = await connect(server)
                else:
                    result = await config.check_saved_login(server)
                    self._login_status[server] = {
                        "saved": "Found in keyring",
                        "missing": "None found in keyring",
                        "unavailable": "Keyring unavailable",
                    }[result]
                    if self._compact or not self._show_detail:
                        self._notice = f"Saved login: {self._login_status[server]}"
            except ValueError as exc:
                self._status = str(exc)
            finally:
                self._pending = None
                if not self._is_current():
                    self._status = "Agent changed. Reopen the harness."
                elif connect:
                    self._refresh_servers(server.key)

        return SheetStep(effect=run)

    def _start_server_edit(self, shortcut: str, server: McpServerConfig | None) -> None:
        if not self._can_edit_servers() or not isinstance(self._agent, McpAgent):
            return
        if not self._is_current():
            self._status = "Agent changed. Reopen the harness."
            return
        config = self._agent.mcp_config
        try:
            if shortcut == "a":
                self._editor = McpEntryEditor(config, "add")
            elif shortcut == "r":
                self._refresh_servers(config.restore_hidden().key)
            elif server and server.transport is not None:
                if shortcut == "e":
                    self._editor = McpEntryEditor(config, "edit", server)
                elif not server.target_editable:
                    self._status = "Only detached client definitions can be edited."
                elif shortcut == "x":
                    self._editor = McpEntryEditor(config, "remove", server)
        except ValueError as exc:
            self._status = str(exc)

    def _handle_server_edit(self, editor: McpEntryEditor, event: InputEvent) -> None:
        self._status = ""
        try:
            action = editor.handle(event)
            if action == "cancel":
                self._editor = None
            elif action == "save":
                if not self._is_current():
                    self._status = "Agent changed. Reopen the harness."
                elif not self._can_edit_servers():
                    self._status = "Wait for the active turn to finish."
                else:
                    self._refresh_servers(editor.commit())
                    self._notice = editor.receipt()
        except ValueError as exc:
            self._status = str(exc)

    def _toggle(self, item: _Item) -> None:
        if self._is_turn_active():
            return
        if not self._is_current():
            self._status = "Agent changed. Reopen the harness."
            return
        if item.set_enabled is None:
            self._status = "Read-only. See details for this setting."
            return
        enabled = not item.row.marked
        try:
            item.set_enabled(enabled)
        except AgentConfigError as exc:
            self._status = exc.message
            return
        self._groups[0] = self._capability_items()
        if self._groups[0][self._cursor].row.marked != enabled:
            self._status = f"{item.row.label} unavailable. Check for a conflicting tool name."
            return
        self._status = ""
        self._on_change()

    def frame(self, *, cols: int = 80) -> SheetFrame:
        capabilities, servers = self._groups
        items = self._groups[self._tab]
        item = items[self._cursor] if items else None
        server = item.server if item else None
        if self._editor is not None:
            editor = self._editor.frame()
            return replace(
                editor,
                summary=editor.summary or "this agent · this session",
                status=self._status or editor.status,
                status_kind="warning" if self._status else "info",
                tall=True,
                fill_height=True,
            )
        connection = item.connection if item else None
        can_connect = bool(
            not self._pending
            and self._connect
            and server
            and server.target_editable
            and self._can_edit_servers()
        )
        busy = self._is_turn_active()
        check_login = bool(not busy and connection and connection.oauth_storage == "keyring")
        stacked = cols < 96 and not self._compact
        rows = [entry.row for entry in items]
        if stacked and self._tab == 0:
            # Keep the whole list visible above the detail pane at 80×24.
            rows = [replace(row, section="") if row.section else row for row in rows]
        detail = None
        if (self._show_detail or self._compact) and item:
            width = max(1, int(cols * 0.56) - 6 if cols >= 96 else cols - 4)
            info: list[str | Text] = []
            if server:
                state = "Not connected" if server.target_editable else server.state
                info.append(f"State: {state}" + (" · c connect now" if can_connect else ""))
                if connection and (auth := auth_line(connection)):
                    info.append(auth)
                    if check_login:
                        login = self._login_status.get(server, "Not checked · v check keyring")
                        info.append(f"Saved login: {login}")
                    elif connection.oauth_storage == "memory":
                        info.append("Login storage: Session only")
                info.append("")
            lines = [
                part
                for line in (*info, *item.lines)
                for part in _wrap_cell_text(Text(line) if isinstance(line, str) else line, width)
            ]
            if server:
                # Reserve a single summary line and spacer so State and Source never move.
                description = (
                    Text(server.description)
                    if server.description
                    else Text("No description", style="dim")
                )
                if description.cell_len > width:
                    lines.extend((Text(""), Text("Full description:")))
                    lines.extend(_wrap_cell_text(description, width))
                    description = description.copy()
                    description.truncate(width, overflow="ellipsis")
                lines[:0] = [description, Text("")]
            detail = SheetDetail(
                title=item.row.label,
                meta="session override" if server and server.description_overridden else "",
                lines=lines,
                scroll=self._scroll,
            )
        summary = "read-only"
        if self._tab == 0 and capabilities and agent_capability_mode_supported(self._agent):
            mode = resolve_agent_capability_mode(self._agent).value.replace("_", " ")
            summary = f"this session · {mode}"
        status = self._status or self._notice
        if self._opening_skills:
            status = "Opening skills…"
        elif busy:
            status = "Turn in progress · inspect only"
        skills_row = self._on_skills_row()
        enter = "inspect" if self._compact and item else None
        if skills_row:
            enter = "/skills"
        actions = []
        if self._can_edit_servers() and isinstance(self._agent, McpAgent):
            summary = "this session"
            if can_connect:
                actions.append(action_hint("c", "connect", priority=PRIO_ANCHOR))
            actions.append(action_hint("a", "add", priority=4))
            if server and server.transport is not None:
                if server.source in ("central", "global"):
                    scope = "project" if server.source == "central" else "global"
                    summary = f"{scope} config"
                actions.append(action_hint("e", "edit", priority=4))
                if server.target_editable:
                    verb = "remove" if server.source == "session" else "hide"
                    actions.append(action_hint("x", verb, priority=4))
            if self._agent.mcp_config.last_hidden:
                actions.append(action_hint("r", "restore", priority=4))
        if check_login:
            actions.append(action_hint("v", "check login" if cols >= 64 else "check"))
        if self._tab == 0 and not skills_row and isinstance(self._agent, McpAgent):
            actions.append(action_hint("s", "skills"))
        return SheetFrame(
            title=f"Harness · {self._name}",
            summary=summary,
            tabs=(
                SheetTab("Capabilities"),
                SheetTab("MCP Config", badge=str(len(servers))),
            ),
            active_tab=self._tab,
            rows=rows,
            cursor=self._cursor,
            detail=detail,
            status=self._pending.status if self._pending else status,
            status_kind="warning" if self._status or busy else "info",
            empty_message=(
                "Harness controls unavailable for this agent.",
                "No configured MCP servers. Press a to add one."
                if self._can_edit_servers()
                else "No configured MCP servers.",
            )[self._tab],
            enter_inspects=not skills_row,
            hints=(esc_hint("cancel"),)
            if self._pending
            else list_hints(
                enter=enter,
                actions=actions,
                space="toggle" if item and item.set_enabled and not busy else None,
                detail=bool(item),
                show_scroll=detail is not None,
                move=bool(items),
                in_subview=self._in_subview,
            ),
            # Reserve the same height from the first frame, including on short/empty tabs.
            fill_height=True,
            min_list_rows=len(capabilities),
            tall=True,
        )

    def handle(self, event: InputEvent) -> SheetStep[None]:
        if self._editor is not None:
            self._handle_server_edit(self._editor, event)
            return SheetStep()
        key = event.name if isinstance(event, KeyEvent) else ""
        if key in ("escape", "ctrl_c", "ctrl_d", "f5"):
            if pending := self._pending:
                # Stay on this row until cancellation has released the transport. Otherwise
                # the /mcp parent could refresh while the server is still connecting.
                self._notice = "Cancelled."
                if pending.task is None:
                    self._pending = None
                elif not pending.task.cancelling():
                    pending.status = "Cancelling…"
                    pending.task.cancel()
                return SheetStep()
            return SheetStep(done=True)
        if self._opening_skills or self._pending:
            return SheetStep()
        items = self._groups[self._tab]
        self._status = self._notice = ""
        shortcut = event == TextEvent("s") or key == "s"
        if isinstance(self._agent, McpAgent) and (
            shortcut or (key == "enter" and self._on_skills_row())
        ):
            self._opening_skills = True
            return SheetStep(effect=self._browse_skills)
        action = event.text if isinstance(event, TextEvent) else key
        if self._tab == 1 and items and action in ("c", "v"):
            return self._server_action(action, items[self._cursor])
        if self._tab == 1 and action in ("a", "e", "x", "r"):
            self._start_server_edit(action, items[self._cursor].server if items else None)
        elif (tab := step_tab_index(self._tab, len(self._groups), event)) is not None:
            self._tab, self._cursor, self._scroll = tab, 0, 0
            if tab == 1:
                self._groups[tab] = _servers(self._agent)
        elif is_space_event(event) and items:
            self._toggle(items[self._cursor])
        elif key in ("f1", "?", "enter") or event == TextEvent("?"):
            self._show_detail = not self._show_detail
            self._scroll = 0
        elif (delta := detail_scroll_delta(event)) is not None:
            self._scroll = max(0, self._scroll + delta)
        elif isinstance(event, KeyEvent):
            cursor = step_list_cursor(self._cursor, len(items), key, row_index=event.row_index)
            if cursor is not None:
                self._cursor, self._scroll = cursor, 0
        return SheetStep()
