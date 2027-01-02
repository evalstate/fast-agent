"""Phase 5 behavior tests: mid-turn slash commands never print into the running stream."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from fast_agent.commands.mcp_command_intents import ToolsCacheQuery
from fast_agent.mcp.aggregator_status import ToolCacheSnapshot
from fast_agent.mcp.definition_tags import ServerToolCacheState
from fast_agent.mcp.events_subscriptions import EventDescriptor, EventSubscription
from fast_agent.mcp.mcp_aggregator import ServerStatus
from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
from fast_agent.ui.live.mcp_cache_sheet import McpCacheSheet
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.picker_sheets import EventsPickerSheet, McpServerSheet
from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent, layout_frame
from fast_agent.ui.live.slash_policy import classify_live_slash_input
from fast_agent.ui.sheet_hints import format_hints_plain


class _FakeEventsManager:
    def __init__(self, initial: list[EventSubscription] | None = None) -> None:
        self._subs: dict[str, EventSubscription] = {s.key: s for s in (initial or [])}
        self.subscribed: list[tuple[str, str]] = []
        self.unsubscribed: list[str] = []
        self.polled: list[str] = []
        self.wake_toggles: list[tuple[str, bool]] = []

    def subscriptions(self) -> list[EventSubscription]:
        return list(self._subs.values())

    def display_server_name(self, server_name: str) -> str:
        return server_name

    def can_push(self, server_name: str) -> bool:
        del server_name
        return True

    async def subscribe(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        wake: bool = False,
        once: bool = False,
        min_poll_ms: int | None = None,
        delivery: str | None = None,
        origin: str = "user",
    ) -> EventSubscription:
        self.subscribed.append((server_name, name))
        sub = EventSubscription(
            server_name=server_name,
            name=name,
            arguments=arguments or {},
            status="active",
            delivered=0,
            wake=wake,
        )
        self._subs[sub.key] = sub
        return sub

    async def unsubscribe(self, key: str) -> bool:
        self.unsubscribed.append(key)
        return self._subs.pop(key, None) is not None

    async def set_wake(self, key: str, wake: bool) -> EventSubscription | None:
        self.wake_toggles.append((key, wake))
        sub = self._subs.get(key)
        if sub is not None:
            sub.wake = wake
        return sub

    def poll_now(self, key: str) -> bool:
        self.polled.append(key)
        return key in self._subs

    async def list_descriptors(
        self, server_name: str, *, refresh: bool = False
    ) -> list[EventDescriptor]:
        return []

    def persistable_subscriptions(self) -> list[EventSubscription]:
        return []


class _FakeEventsAggregator:
    def __init__(
        self,
        manager: _FakeEventsManager,
        descriptors: dict[str, list[EventDescriptor]],
    ) -> None:
        self.events = manager
        self._descriptors = descriptors
        self.server_names = list(descriptors.keys())

    async def supports_events(self, name: str) -> bool:
        return name in self._descriptors

    async def list_descriptors(
        self, server_name: str, *, refresh: bool = False
    ) -> list[EventDescriptor]:
        del refresh
        return list(self._descriptors.get(server_name, ()))


class _FakeAgent:
    def __init__(
        self,
        *,
        statuses: dict[str, ServerStatus] | None = None,
        aggregator: Any = None,
    ) -> None:
        self._statuses = statuses or {}
        self.aggregator = aggregator

    async def get_server_status(self) -> dict[str, ServerStatus]:
        return dict(self._statuses)


class _FakeProvider:
    def __init__(self, agents: dict[str, Any]) -> None:
        self._agents = agents

    def _agent(self, name: str) -> Any:
        return self._agents[name]

    def agent_names(self) -> list[str]:
        return list(self._agents.keys())


@pytest.mark.parametrize(
    "cmd",
    [
        "/help",
        "/status",
        "/usage",
        "/system",
        "/markdown",
        "/environment",
        "/commands",
        "/check",
        "/warm",
        "/warm status",
        "/warm off",
        "/history",
        "/history show",
        "/history overview",
        "/history detail",
        "/compact",
        "/clear",
        "/session new",
        "/session here sqlite",
        "/session",
        "/session list",
        "/model",
        "/model status",
        "/model switch gpt-5",
        "/model reasoning high",
        "/model verbosity low",
        "/model fast on",
        "/models doctor",
        "/events list",
        "/events status",
        "/events unsubscribe all",
        "/events subscribe foo",
        "/events clear",
        "/tools\nlist",
        "/tools list",
        "/tools view foo",
        "/tools ptc",
        "/tools cache",
        "/tools cache status",
        "/tools cache refresh",
        "/mcp connect srv",
        "/mcp cache refresh",
        "/skills registry hf",
        "/skills add foo",
        "/skills remove foo",
        "/skills update",
        "/skills help",
        "/skills --help",
        "/skills -h",
        "/skills ?",
        "/skills list --help",
        "/skills available --help",
        "/a2a help",
        "/process",
        "/process list",
        "/process status",
        "/process terminate 1",
        "/process stop 1",
        "/processes",
        "/processes list",
        "/processes terminate 1",
        "/tasks",
        "/tasks list",
        "/tasks status",
        "/tasks clear",
        "/tasks cancel 1",
        "/subagents",
        "/subagents list",
        "/subagents status",
        "/subagents off",
        "/subagents on",
        "!ls",
        "@other hi",
        "#other hi",
        "/custom_plugin_cmd",
    ],
)
def test_text_and_mutating_commands_are_deferred_mid_turn(cmd: str) -> None:
    assert classify_live_slash_input(cmd, is_turn_active=True) == "DEFER"
    assert classify_live_slash_input(cmd, is_turn_active=False) == "IMMEDIATE"


@pytest.mark.parametrize(
    "cmd",
    [
        "/stop",
        "/none",
        "/minimal",
        "/calm",
        "/detail",
        "/inspector",
        "/copy",
        "/queue",
        "/mcp",
        "/mcp status",
        "/mcp list",
        "/mcp cache",
        "/events",
        "/events select",
        "/tools",
        "/tools select",
        "/tools\nselect",
        "/tools browse",
        "/tools explore",
        "/skills",
        "/skills list",
        "/skills available",
        "/skills available --registry demo",
        "/skills marketplace",
        "/skills browse",
        "/skills search docker",
        "/skills find docker",
        "/skills registry",
        "/skills source",
        "/model switch",
        "/models",
        "/a2a",
        "/a2a list",
        "/a2a status",
        "/a2a status researcher",
        "/a2a tasks",
        "/a2a tasks researcher",
        "/a2a card",
        "/a2a card researcher",
        "/a2a transport",
        "/a2a transport researcher",
    ],
)
def test_ui_and_sheet_commands_remain_immediate_mid_turn(cmd: str) -> None:
    assert classify_live_slash_input(cmd, is_turn_active=True) == "IMMEDIATE"
    assert classify_live_slash_input(cmd, is_turn_active=False) == "IMMEDIATE"


@pytest.mark.asyncio
async def test_mcp_server_sheet_guards_mutations_mid_turn_and_lifts_when_turn_ends() -> None:
    turn_active = True
    reconnect_calls: list[str] = []
    refresh_calls = 0
    copied: list[str] = []

    statuses = {
        "github": ServerStatus(
            server_name="github",
            transport="stdio",
            is_connected=True,
            mcp_skills_enabled=True,
        ),
    }

    async def _reconnect(srv: str) -> str | None:
        reconnect_calls.append(srv)
        return f"reconnected {srv}"

    async def _refresh() -> dict[str, ServerStatus]:
        nonlocal refresh_calls
        refresh_calls += 1
        return statuses

    sheet = McpServerSheet(
        statuses,
        refresh_status=_refresh,
        reconnect_server=_reconnect,
        copy_fn=lambda text, label: (copied.append(label) or True, f"copied {label}"),
        is_turn_active=lambda: turn_active,
    )

    # Hints hide guarded actions while turn is active
    list_hints_active = format_hints_plain(sheet.frame().hints)
    assert "r reconnect" not in list_hints_active
    assert "c connect" not in list_hints_active
    assert "a activity" in list_hints_active

    # Guarded keys stay open, set wait warning, and never call mutator
    for key in ("r", "d", "c", "p"):
        step = sheet.handle(TextEvent(key))
        assert step is not None
        assert step.done is False
        assert step.effect is None
        frame = sheet.frame()
        assert "wait for active turn" in frame.status.lower()
        assert frame.status_kind == "warning"
    assert reconnect_calls == []

    # Read-only actions still work mid-turn: open detail, switch tabs, refresh, copy
    sheet.handle(KeyEvent("enter"))
    detail_hints_active = format_hints_plain(sheet.frame().hints)
    assert "r reconnect" not in detail_hints_active
    assert "ctrl+r refresh" in detail_hints_active
    assert "ctrl+y copy" in detail_hints_active

    step_refresh = sheet.handle(KeyEvent("ctrl_r"))
    assert step_refresh is not None and step_refresh.effect is not None
    await step_refresh.effect()
    assert refresh_calls == 1

    sheet.handle(KeyEvent("ctrl_y"))
    assert copied == ["github diagnostics"]

    # Sheet-opening follow-up jumps stay allowed mid-turn
    assert sheet.handle(TextEvent("t")) == McpServerSheet(statuses).handle(TextEvent("t"))
    step_s = sheet.handle(TextEvent("s"))
    assert step_s is not None and step_s.done is True
    assert step_s.result == "/skills available --registry github"
    step_e = sheet.handle(TextEvent("e"))
    assert step_e is not None and step_e.done is True
    assert step_e.result == "/events select"

    # Turn ends while sheet is still open -> guard lifts & hints update
    turn_active = False
    detail_hints_idle = format_hints_plain(sheet.frame().hints)
    assert "r reconnect" in detail_hints_idle

    step_rec = sheet.handle(TextEvent("r"))
    assert step_rec is not None and step_rec.effect is not None
    await step_rec.effect()
    assert reconnect_calls == ["github"]

    step_disc = sheet.handle(TextEvent("d"))
    assert step_disc is not None and step_disc.done is True
    assert step_disc.result == "/mcp disconnect github"

    step_conn = sheet.handle(TextEvent("c"))
    assert step_conn is not None and step_conn.done is True
    assert step_conn.result == "/connect"

    step_print = sheet.handle(TextEvent("p"))
    assert step_print is not None and step_print.done is True
    assert step_print.result == "@print:github"


@pytest.mark.asyncio
async def test_events_picker_sheet_guards_mutations_mid_turn_and_lifts_when_turn_ends() -> None:
    turn_active = True
    descriptors = {
        "jobs": [
            EventDescriptor(
                name="job.heartbeat",
                description="Worker heartbeat",
                delivery=["poll"],
            ),
            EventDescriptor(
                name="job.status_changed",
                description="Job stage transition",
                delivery=["poll"],
                input_schema={
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}},
                    "required": ["job_id"],
                },
            ),
            EventDescriptor(
                name="job.ping",
                description="Simple ping",
                delivery=["poll"],
            ),
        ]
    }
    initial_sub = EventSubscription(
        server_name="jobs",
        name="job.heartbeat",
        arguments={},
        status="active",
        delivered=1,
        wake=True,
    )
    mgr = _FakeEventsManager([initial_sub])
    sheet = EventsPickerSheet(
        manager=mgr,
        descriptors_by_server=descriptors,
        is_turn_active=lambda: turn_active,
    )

    # On subscribed tab while turn active: hints hide space unsub, w wake, p poll
    sub_hints_active = format_hints_plain(sheet.frame().hints)
    assert "w wake" not in sub_hints_active
    assert "p poll" not in sub_hints_active
    assert "unsub" not in sub_hints_active

    # Guarded keys on subscribed row: space, ctrl+space, x, delete, w, p
    for ev in (
        KeyEvent("space"),
        KeyEvent("ctrl_space"),
        TextEvent("x"),
        KeyEvent("delete"),
        TextEvent("w"),
        TextEvent("p"),
    ):
        step = sheet.handle(ev)
        assert step is not None
        assert step.done is False
        assert step.effect is None
        frame = sheet.frame()
        assert "wait for active turn" in frame.status.lower()
        assert frame.status_kind == "warning"

    assert mgr.unsubscribed == []
    assert mgr.wake_toggles == []
    assert mgr.polled == []

    # Switch to server tab ("jobs") — navigation works mid-turn
    sheet.handle(KeyEvent("tab"))
    # Move to job.status_changed (required_args) -> enter prefill IS allowed mid-turn
    sheet.handle(KeyEvent("down"))
    prefill_hints = format_hints_plain(sheet.frame().hints)
    assert "enter prefill" in prefill_hints
    step_prefill = sheet.handle(KeyEvent("enter"))
    assert step_prefill is not None and step_prefill.done is True
    assert step_prefill.result is not None
    assert step_prefill.result.buffer_prefill is not None

    # Move to job.ping (no required args) -> subscribe via enter/space is guarded
    sheet.handle(KeyEvent("down"))
    avail_hints_active = format_hints_plain(sheet.frame().hints)
    assert "enter subscribe" not in avail_hints_active
    assert "space sub" not in avail_hints_active

    for ev in (KeyEvent("enter"), KeyEvent("space")):
        step = sheet.handle(ev)
        assert step is not None and step.done is False and step.effect is None
        assert "wait for active turn" in sheet.frame().status.lower()
    assert mgr.subscribed == []

    # Turn ends while sheet stays open -> hints update and mutations work
    turn_active = False
    avail_hints_idle = format_hints_plain(sheet.frame().hints)
    assert "enter subscribe" in avail_hints_idle
    assert "space sub" in avail_hints_idle

    step_sub = sheet.handle(KeyEvent("space"))
    assert step_sub is not None and step_sub.effect is not None
    await step_sub.effect()
    assert ("jobs", "job.ping") in mgr.subscribed


@pytest.mark.asyncio
@pytest.mark.parametrize("cmd", ["/mcp", "/mcp status", "/mcp list"])
async def test_mcp_command_opens_sheet_mid_turn_instead_of_printing(cmd: str) -> None:
    store = SessionActivityStore()
    opened: list[Any] = []

    async def _run_sheet(sheet: Any) -> Any:
        opened.append(sheet)
        return None

    agent = _FakeAgent(
        statuses={
            "github": ServerStatus(server_name="github", transport="stdio", is_connected=True)
        }
    )
    provider = _FakeProvider({"dev": agent})
    emitted = []
    io_obj = LiveCommandIO(
        emit_callback=emitted.append, store=store, agent_name="dev", run_sheet_callback=_run_sheet
    )

    res = await dispatch_live_slash_command(
        cmd,
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io_obj,
        store=store,
        is_turn_active=True,
        is_turn_active_fn=lambda: True,
    )
    assert res.handled is True
    assert len(opened) == 1
    assert isinstance(opened[0], McpServerSheet)
    assert opened[0]._turn_active() is True
    assert emitted == []


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_active", [False, True])
async def test_mcp_cache_sheet_reads_local_snapshot_without_printing(turn_active: bool) -> None:
    state = ServerToolCacheState(
        server_name="github",
        tool_count=3,
        last_decision="Reused the attached catalog for the first model step; no list required",
        model_reuses=1,
    )
    opened: list[McpCacheSheet] = []

    async def _run_sheet(sheet: McpCacheSheet) -> None:
        opened.append(sheet)

    agent = SimpleNamespace(aggregator=SimpleNamespace(get_tool_cache_states=lambda: [state]))
    provider = _FakeProvider({"dev": agent})
    store = SessionActivityStore()
    emitted = []
    io = LiveCommandIO(
        emit_callback=emitted.append, store=store, agent_name="dev", run_sheet_callback=_run_sheet
    )
    res = await dispatch_live_slash_command(
        "/mcp cache",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
        is_turn_active=turn_active,
    )

    assert res.handled
    assert emitted == []
    assert len(opened) == 1
    sheet = opened[0]
    assert isinstance(sheet, McpCacheSheet)

    def rendered(*, rows: int) -> str:
        return "\n".join(line.plain for line, _ in layout_frame(sheet.frame(cols=40), 40, rows))

    report = rendered(rows=30)
    assert "github" in report
    assert "policy: per connection" in report
    assert "model reuses: 1" in report
    assert "no list required" in report  # The decision wraps rather than being cropped.
    assert "/tools cache" in report
    assert sheet.handle(KeyEvent("ctrl_r")) is None
    sheet.handle(KeyEvent("end"))
    assert "refreshes=0" in rendered(rows=6)
    step = sheet.handle(KeyEvent("escape"))
    assert step is not None and step.done


@pytest.mark.asyncio
@pytest.mark.parametrize("cmd", ["/events", "/events select"])
async def test_events_command_opens_sheet_mid_turn_instead_of_printing(cmd: str) -> None:
    store = SessionActivityStore()
    opened: list[Any] = []

    async def _run_sheet(sheet: Any) -> Any:
        opened.append(sheet)
        return None

    descriptors = {
        "jobs": [EventDescriptor(name="job.ping", description="Ping", delivery=["poll"])]
    }
    mgr = _FakeEventsManager()
    agg = _FakeEventsAggregator(mgr, descriptors)
    # Give events manager list_descriptors matching agg
    mgr.list_descriptors = agg.list_descriptors  # type: ignore[method-assign]
    agent = _FakeAgent(aggregator=agg)
    provider = _FakeProvider({"dev": agent})
    emitted = []
    io_obj = LiveCommandIO(
        emit_callback=emitted.append, store=store, agent_name="dev", run_sheet_callback=_run_sheet
    )

    res = await dispatch_live_slash_command(
        cmd,
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io_obj,
        store=store,
        is_turn_active=True,
        is_turn_active_fn=lambda: True,
    )
    assert res.handled is True
    assert len(opened) == 1
    assert isinstance(opened[0], EventsPickerSheet)
    assert opened[0]._turn_active() is True
    assert emitted == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cmd",
    [
        "/mcp",
        "/mcp cache",
        "/events",
        "/tools",
        "/skills",
        "/a2a",
        "/queue",
        "/model switch",
        "/skills available --json",
        "/skills available --limit 5",
        "/skills search foo --json",
    ],
)
async def test_no_sheet_host_or_text_fallback_flags_defer_mid_turn(cmd: str) -> None:
    store = SessionActivityStore()
    agent = _FakeAgent(
        statuses={
            "github": ServerStatus(server_name="github", transport="stdio", is_connected=True)
        }
    )
    provider = _FakeProvider({"dev": agent})

    # Even with a sheet host, /skills flag combos that fall back to text must defer;
    # without a sheet host, sheet commands themselves must defer rather than print.
    async def _noop_sheet(_s: Any) -> None:
        return None

    has_host = cmd.startswith("/skills ")
    emitted = []
    io_obj = LiveCommandIO(
        emit_callback=emitted.append,
        store=store,
        agent_name="dev",
        run_sheet_callback=_noop_sheet if has_host else None,
    )

    res = await dispatch_live_slash_command(
        cmd,
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io_obj,
        store=store,
        is_turn_active=True,
        is_turn_active_fn=lambda: True,
    )
    assert res.handled is True
    assert len(emitted) == 1
    msg = emitted[0]
    assert msg.channel == "warning"
    assert "Wait for the active turn" in msg.plain_text()


def test_skills_output_flags_are_queued_mid_turn_while_registry_flag_opens_sheet() -> None:
    from fast_agent.ui.live.slash_policy import classify_live_slash_input

    def classify(text: str) -> str:
        return classify_live_slash_input(text, is_turn_active=True)

    assert classify("/skills available --json") == "DEFER"
    assert classify("/skills search pdf --limit 5") == "DEFER"
    assert classify("/skills available --registry mcp:hf") == "IMMEDIATE"


@pytest.mark.asyncio
async def test_cache_actions_target_selected_server_and_recheck_active_turn() -> None:
    active = False
    actions: list[ToolsCacheQuery] = []

    async def act(query: ToolsCacheQuery) -> str:
        actions.append(query)
        return "done"

    statuses = {
        name: ServerStatus(
            server_name=name,
            tool_cache=ToolCacheSnapshot.from_state(ServerToolCacheState(server_name=name)),
        )
        for name in ("one", "two")
    }
    sheet = McpServerSheet(statuses, cache_action=act, is_turn_active=lambda: active)
    await sheet.open_cache()
    sheet.handle(TextEvent("]"))
    hints = format_hints_plain(sheet.frame().hints)
    assert "ctrl+r refresh catalog" in hints and "ctrl+d clear disk" in hints
    sheet.handle(TextEvent("m"))
    assert "optimistic" in format_hints_plain(sheet.frame().hints)
    sheet.handle(KeyEvent("escape"))
    assert not actions
    step = sheet.handle(KeyEvent("ctrl_r"))
    assert step and step.effect
    await step.effect()
    assert actions == [ToolsCacheQuery("refresh", server_name="two")]

    sheet.handle(TextEvent("m"))
    active = True
    for event in (TextEvent("b"), KeyEvent("ctrl_d"), KeyEvent("ctrl_r"), TextEvent("m")):
        blocked = sheet.handle(event)
        assert blocked and not blocked.effect and not blocked.done
        assert "active turn" in sheet.frame().status
    assert "ctrl+d" not in format_hints_plain(sheet.frame().hints)
    assert actions == [ToolsCacheQuery("refresh", server_name="two")]


@pytest.mark.asyncio
async def test_mcp_cache_does_not_initialize_cold_servers_and_reports_refresh_failure() -> None:
    opened: list[McpServerSheet] = []
    state = ServerToolCacheState(server_name="github", tool_count=1)

    async def capture(sheet: Any) -> None:
        opened.append(sheet)

    async def load_servers() -> None:
        pytest.fail("cache inspection must not initialize servers")

    async def local_status() -> dict[str, ServerStatus]:
        return {
            "github": ServerStatus(
                server_name="github",
                tool_cache=ToolCacheSnapshot.from_state(state, persisted=False),
            ),
        }

    async def refresh(server: str) -> list[Any]:
        assert server == "github"
        state.invalidate("refresh failed")
        return [SimpleNamespace(ok=False, error="offline")]

    agent = SimpleNamespace(
        aggregator=SimpleNamespace(refresh_tool_cache=refresh),
        get_local_server_status=local_status,
        get_server_status=load_servers,
    )
    store = SessionActivityStore()
    io = LiveCommandIO(store=store, agent_name="dev", run_sheet_callback=capture)
    await dispatch_live_slash_command(
        "/mcp cache",
        prompt_provider=_FakeProvider({"dev": agent}),
        current_agent="dev",
        available_agents=["dev"],
        io=io,
        store=store,
    )
    (sheet,) = opened
    step = sheet.handle(KeyEvent("ctrl_r"))
    assert step and step.effect
    with pytest.raises(RuntimeError, match="offline") as exc:
        await step.effect()
    sheet.on_effect_error(exc.value)
    frame = sheet.frame()
    assert frame.status_kind == "error" and "offline" in frame.status
    assert frame.detail and any("invalidated" in line.plain for line in frame.detail.lines)


@pytest.mark.asyncio
async def test_live_cache_command_executes_only_after_turn() -> None:
    cleared: list[str] = []

    async def clear(server: str) -> list[str]:
        cleared.append(server)
        return [server]

    agent = SimpleNamespace(aggregator=SimpleNamespace(clear_tool_cache=clear))
    store = SessionActivityStore()
    io = LiveCommandIO(store=store, agent_name="dev")
    for active in (True, False):
        await dispatch_live_slash_command(
            '/mcp cache clear "Docs Team"',
            prompt_provider=_FakeProvider({"dev": agent}),
            current_agent="dev",
            available_agents=["dev"],
            io=io,
            store=store,
            is_turn_active=active,
        )
        assert cleared == ([] if active else ["Docs Team"])
