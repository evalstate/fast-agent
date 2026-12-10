"""Phase 2C contract and layout tests for ``commands/handlers/a2a.py`` and ``A2AAgentSheet``."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from a2a.types import AgentCard, AgentInterface, AgentProvider, AgentSkill
from rich.cells import cell_len

from fast_agent.a2a.config import A2AAgentConfig
from fast_agent.a2a.remote_agent import A2ARemoteAgent
from fast_agent.agents.agent_types import AgentConfig, AgentType
from fast_agent.commands.handlers.a2a import (
    A2AAgentSummary,
    connect_a2a_remote_agent,
    default_a2a_agent_name,
    handle_a2a,
    list_a2a_agent_summaries,
    list_a2a_agents,
    summarize_a2a_agent,
)
from fast_agent.ui.live.a2a_sheet import (
    A2AAgentSheet,
    A2AConnectFormInput,
    A2ASheetResult,
)
from fast_agent.ui.live.sheet_host import (
    KeyEvent,
    PasteEvent,
    SheetHost,
    SheetStep,
    TextEvent,
    layout_frame,
)


class _DummyTransportClient:
    pass


def _make_remote_agent(
    *,
    name: str = "researcher",
    url: str = "https://agents.example.com/research",
    transport: str | None = "JSONRPC",
    resolved_card: bool = True,
    pending: int = 1,
) -> A2ARemoteAgent:
    agent = A2ARemoteAgent(
        config=AgentConfig(name=name, agent_type=AgentType.A2A, use_history=True),
        a2a_config=A2AAgentConfig(url=url, transport=transport),
    )
    agent.context_id = "ctx_8f2100001234"
    agent.current_task_id = "tsk_19a000005678"
    agent.last_task_state = "TASK_STATE_WORKING"
    agent.last_event_kind = "status-update"
    agent.task_states = {"tsk_done_1": "TASK_STATE_COMPLETED"}
    for i in range(pending):
        agent.task_states[f"tsk_pending_{i}"] = "TASK_STATE_WORKING"
    if resolved_card:
        agent.remote_card = AgentCard(
            name="Research Assistant",
            description="Deep research remote A2A agent.",
            provider=AgentProvider(organization="tests", url="https://example.com"),
            version="1.4",
            supported_interfaces=[
                AgentInterface(
                    protocol_binding="JSONRPC",
                    protocol_version="0.3",
                    url=f"{url}/jsonrpc",
                ),
                AgentInterface(
                    protocol_binding="HTTP+JSON",
                    protocol_version="0.3",
                    url=f"{url}/rest",
                ),
            ],
            skills=[
                AgentSkill(
                    id="search",
                    name="Web Search",
                    description="Searches the web",
                    tags=["search"],
                )
            ],
        )
    agent._client = _DummyTransportClient()
    return agent


class _FakeConnectAgent(A2ARemoteAgent):
    """Test double for ``A2ARemoteAgent`` tracking ``initialize`` and ``shutdown``."""

    def __init__(
        self,
        config: AgentConfig,
        a2a_config: A2AAgentConfig,
        *,
        fail_init: BaseException | None = None,
    ) -> None:
        super().__init__(config=config, a2a_config=a2a_config)
        self.fail_init = fail_init
        self.init_called = False
        self.shutdown_called = False

    async def initialize(self) -> None:
        self.init_called = True
        if self.fail_init is not None:
            raise self.fail_init
        self.remote_card = AgentCard(
            name="Connected Remote",
            description="Connected test remote",
            version="2.0",
            supported_interfaces=[
                AgentInterface(
                    protocol_binding="JSONRPC",
                    protocol_version="0.3",
                    url=self.a2a_config.url,
                )
            ],
        )

    async def shutdown(self) -> None:
        self.shutdown_called = True


# ---------------------------------------------------------------------------
# commands/handlers/a2a.py tests
# ---------------------------------------------------------------------------


def test_list_and_summarize_a2a_agents_uses_isinstance_discovery() -> None:
    researcher = _make_remote_agent(name="researcher")
    translator = _make_remote_agent(
        name="translator",
        url="https://agents.example.com/translate",
        transport="HTTP+JSON",
        resolved_card=False,
        pending=0,
    )
    agents_map: dict[str, Any] = {
        "translator": translator,
        "local": object(),
        "researcher": researcher,
    }

    discovered = list_a2a_agents(agents_map)
    assert [name for name, _ in discovered] == ["researcher", "translator"]

    filtered = list_a2a_agents(agents_map, allowed_names={"translator", "local"})
    assert [name for name, _ in filtered] == ["translator"]

    summaries = list_a2a_agent_summaries(agents_map)
    assert len(summaries) == 2
    r_sum, t_sum = summaries
    assert r_sum.ready is True
    assert r_sum.card_resolved is True
    assert r_sum.remote_title == "Research Assistant"
    assert r_sum.version == "1.4"
    assert r_sum.done_count == 1
    assert r_sum.pending_count == 1
    assert len(r_sum.interfaces) == 2
    assert r_sum.skills_summary == ("Web Search",)

    assert t_sum.ready is False
    assert t_sum.card_resolved is False
    assert t_sum.done_count == 1
    assert t_sum.pending_count == 0


def test_default_a2a_agent_name_increments() -> None:
    assert default_a2a_agent_name(set()) == "a2a_remote"
    assert default_a2a_agent_name({"a2a_remote"}) == "a2a_remote_2"
    assert default_a2a_agent_name({"a2a_remote", "a2a_remote_2"}) == "a2a_remote_3"


@pytest.mark.asyncio
async def test_handle_a2a_inspection_help_and_reset_actions() -> None:
    remote = _make_remote_agent(name="researcher")
    unresolved = _make_remote_agent(name="bare", resolved_card=False, pending=0)
    agents = {"researcher": remote, "bare": unresolved, "local": object()}

    help_out = await handle_a2a(action="help", current_agent="researcher", agents_map=agents)
    assert help_out.messages and help_out.messages[0].title == "A2A commands"
    assert "/a2a connect" in help_out.messages[0].plain_text()

    list_out = await handle_a2a(action="list", current_agent="researcher", agents_map=agents)
    assert "  • researcher" in list_out.messages[0].plain_text()
    assert "local" not in list_out.messages[0].plain_text()

    empty_list = await handle_a2a(
        action="list", current_agent="local", agents_map={"local": object()}
    )
    assert empty_list.messages[0].channel == "warning"

    status_out = await handle_a2a(action="status", current_agent="researcher", agents_map=agents)
    assert status_out.messages[0].title == "A2A status: researcher"
    assert "Tasks: 1 finished, 1 pending" in status_out.messages[0].plain_text()

    tasks_out = await handle_a2a(
        action="tasks", argument="researcher", current_agent="local", agents_map=agents
    )
    assert tasks_out.messages[0].title == "A2A tasks: researcher"
    assert "Pending tasks: tsk_pending_0" in tasks_out.messages[0].plain_text()

    card_out = await handle_a2a(
        action="card", argument="researcher", current_agent="researcher", agents_map=agents
    )
    assert card_out.messages[0].title == "A2A card: Research Assistant"
    assert "Version: 1.4" in card_out.messages[0].plain_text()

    bare_card = await handle_a2a(
        action="card", argument="bare", current_agent="bare", agents_map=agents
    )
    assert bare_card.messages[0].channel == "warning"
    assert "has not resolved a remote card yet" in bare_card.messages[0].plain_text()

    transport_out = await handle_a2a(
        action="transport", argument="researcher", current_agent="researcher", agents_map=agents
    )
    assert transport_out.messages[0].title == "A2A transport: researcher"
    assert "Selected client: _DummyTransportClient" in transport_out.messages[0].plain_text()

    reset_out = await handle_a2a(
        action="reset", argument="researcher", current_agent="researcher", agents_map=agents
    )
    assert reset_out.messages[0].channel == "info"
    assert remote.context_id is None
    assert remote.task_states == {}

    non_a2a = await handle_a2a(
        action="status", argument="local", current_agent="local", agents_map=agents
    )
    assert non_a2a.messages[0].channel == "error"
    assert "not an A2A agent" in non_a2a.messages[0].plain_text()

    missing = await handle_a2a(
        action="status", argument="ghost", current_agent="local", agents_map=agents
    )
    assert missing.messages[0].channel == "error"


@pytest.mark.asyncio
async def test_connect_a2a_remote_agent_success_and_cleanup_on_errors() -> None:
    registered: dict[str, A2ARemoteAgent] = {}
    created: list[_FakeConnectAgent] = []

    def _factory(cfg: AgentConfig, a2a_cfg: A2AAgentConfig) -> A2ARemoteAgent:
        agent = _FakeConnectAgent(cfg, a2a_cfg)
        created.append(agent)
        return agent

    outcome, agent = await connect_a2a_remote_agent(
        arguments="https://agents.example.com/research --name researcher --transport jsonrpc",
        existing_names=set(),
        register_agent=lambda n, a: registered.__setitem__(n, a),
        auth_token="secret-tok",
        agent_factory=_factory,
    )
    assert agent is not None
    assert outcome.switch_agent == "researcher"
    assert outcome.requires_refresh is True
    assert "researcher" in registered
    assert created[-1].a2a_config.headers == {"Authorization": "Bearer secret-tok"}

    # Failure in initialize() triggers shutdown()
    failed_agents: list[_FakeConnectAgent] = []

    def _fail_factory(cfg: AgentConfig, a2a_cfg: A2AAgentConfig) -> A2ARemoteAgent:
        inst = _FakeConnectAgent(cfg, a2a_cfg, fail_init=RuntimeError("boom"))
        failed_agents.append(inst)
        return inst

    err_outcome, err_agent = await connect_a2a_remote_agent(
        arguments="https://agents.example.com/bad --name bad",
        existing_names=set(),
        register_agent=lambda n, a: registered.__setitem__(n, a),
        agent_factory=_fail_factory,
    )
    assert err_agent is None
    assert err_outcome.messages[0].channel == "error"
    assert failed_agents[0].shutdown_called is True

    # Failure in register_agent() triggers shutdown()
    reg_fail_agents: list[_FakeConnectAgent] = []

    def _reg_fail_factory(cfg: AgentConfig, a2a_cfg: A2AAgentConfig) -> A2ARemoteAgent:
        inst = _FakeConnectAgent(cfg, a2a_cfg)
        reg_fail_agents.append(inst)
        return inst

    def _broken_register(_n: str, _a: A2ARemoteAgent) -> None:
        raise ValueError("registry full")

    reg_outcome, reg_agent = await connect_a2a_remote_agent(
        arguments="https://agents.example.com/regfail --name regfail",
        existing_names=set(),
        register_agent=_broken_register,
        agent_factory=_reg_fail_factory,
    )
    assert reg_agent is None
    assert reg_outcome.messages[0].channel == "error"
    assert reg_fail_agents[0].shutdown_called is True

    # CancelledError during initialize() calls shutdown() and re-raises
    cancel_agents: list[_FakeConnectAgent] = []

    def _cancel_factory(cfg: AgentConfig, a2a_cfg: A2AAgentConfig) -> A2ARemoteAgent:
        inst = _FakeConnectAgent(cfg, a2a_cfg, fail_init=asyncio.CancelledError())
        cancel_agents.append(inst)
        return inst

    with pytest.raises(asyncio.CancelledError):
        await connect_a2a_remote_agent(
            arguments="https://agents.example.com/cancel --name cancel",
            existing_names=set(),
            register_agent=lambda n, a: registered.__setitem__(n, a),
            agent_factory=_cancel_factory,
        )
    assert cancel_agents[0].shutdown_called is True


# ---------------------------------------------------------------------------
# A2AAgentSheet tests
# ---------------------------------------------------------------------------


def _sample_summaries() -> list[A2AAgentSummary]:
    return [
        summarize_a2a_agent("researcher", _make_remote_agent(name="researcher")),
        summarize_a2a_agent(
            "translator",
            _make_remote_agent(
                name="translator",
                url="https://agents.example.com/translate",
                transport="HTTP+JSON",
                resolved_card=False,
                pending=0,
            ),
        ),
    ]


@pytest.mark.asyncio
async def test_a2a_sheet_detail_tabs_navigation_reset_and_switch_agent() -> None:
    summaries = _sample_summaries()
    reset_calls: list[str] = []

    async def _reset(name: str) -> str | None:
        reset_calls.append(name)
        return None

    async def _refresh() -> list[A2AAgentSummary]:
        refreshed = _make_remote_agent(name="researcher", pending=0)
        refreshed.reset_a2a_state()
        return [summarize_a2a_agent("researcher", refreshed), summaries[1]]

    sheet = A2AAgentSheet(summaries, refresh_summaries=_refresh, reset_fn=_reset)

    # Initial frame: flat list with 2 rows (no fold triangles, no child rows, no tabs)
    f0 = sheet.frame()
    assert len(f0.rows) == 2
    assert all(row.folded is None and row.depth == 0 for row in f0.rows)
    assert f0.tabs == ()

    # Left/Right do nothing in the flat browse list
    sheet.handle(KeyEvent("right"))
    assert sheet.frame().title == "a2a"
    sheet.handle(KeyEvent("left"))
    assert sheet.frame().title == "a2a"

    # Space opens detail view on overview tab with 4 real tabs and pending badge on tasks
    step = sheet.handle(TextEvent(" "))
    assert isinstance(step, SheetStep)
    f_det = sheet.frame()
    assert f_det.title == "a2a · researcher"
    assert [t.label for t in f_det.tabs] == ["overview", "tasks", "card", "transport"]
    assert f_det.active_tab == 0
    assert f_det.tabs[1].badge == "1"
    assert f_det.tabs[1].badge_slot == "state.attention"
    assert f_det.detail is not None
    assert any("url" in ln.plain for ln in f_det.detail.lines)

    # Switch tabs via shortcuts t (tasks), c (card), x (transport), and wrap back to overview via tab
    sheet.handle(TextEvent("t"))
    f_tasks = sheet.frame()
    assert f_tasks.active_tab == 1 and f_tasks.detail is not None
    tasks_txt = "\n".join(ln.plain for ln in f_tasks.detail.lines)
    assert "tasks" in tasks_txt and "pending" in tasks_txt

    sheet.handle(TextEvent("c"))
    f_card = sheet.frame()
    assert f_card.active_tab == 2 and f_card.detail is not None
    card_txt = "\n".join(ln.plain for ln in f_card.detail.lines)
    assert "remote" in card_txt and "skills" in card_txt

    sheet.handle(TextEvent("x"))
    f_trans = sheet.frame()
    assert f_trans.active_tab == 3 and f_trans.detail is not None
    trans_txt = "\n".join(ln.plain for ln in f_trans.detail.lines)
    assert "requested" in trans_txt and "client" in trans_txt

    # Tab wraps from transport (3) back to overview (0); Left wraps back to transport (3)
    sheet.handle(KeyEvent("tab"))
    assert sheet.frame().active_tab == 0
    sheet.handle(KeyEvent("left"))
    assert sheet.frame().active_tab == 3
    sheet.handle(KeyEvent("right"))
    assert sheet.frame().active_tab == 0

    # '[' and ']' step to next/prev agent while staying on the same tab
    sheet.handle(TextEvent("c"))
    assert sheet.frame().active_tab == 2
    sheet.handle(TextEvent("]"))
    f_next = sheet.frame()
    assert f_next.title == "a2a · translator"
    assert f_next.active_tab == 2
    assert f_next.tabs[1].badge == ""  # translator has 0 pending tasks

    # Esc returns to browse list with cursor preserved on translator (1)
    esc_step = sheet.handle(KeyEvent("escape"))
    assert esc_step.done is False
    assert sheet.frame().title == "a2a"
    assert sheet.frame().cursor == 1

    # Move up with k / down with j
    sheet.handle(TextEvent("k"))
    assert sheet.frame().cursor == 0
    sheet.handle(TextEvent("j"))
    assert sheet.frame().cursor == 1
    sheet.handle(TextEvent("k"))
    assert sheet.frame().cursor == 0

    # Reset requires two-step confirmation via 'r' then 'r'
    arm_step = sheet.handle(TextEvent("r"))
    assert isinstance(arm_step, SheetStep)
    assert arm_step.effect is None
    assert "press r again to reset researcher" in sheet.frame().status

    reset_step = sheet.handle(TextEvent("r"))
    assert isinstance(reset_step, SheetStep)
    assert reset_step.effect is not None
    await reset_step.effect()
    assert reset_calls == ["researcher"]
    assert sheet.frame().status == "reset a2a state for researcher"

    # Enter switches agent from detail view too
    sheet.handle(KeyEvent("space"))
    assert sheet.frame().title == "a2a · researcher"
    enter_step = sheet.handle(KeyEvent("enter"))
    assert isinstance(enter_step, SheetStep)
    assert enter_step.done is True
    assert enter_step.result == A2ASheetResult(action="switch_agent", agent_name="researcher")


@pytest.mark.asyncio
async def test_a2a_sheet_empty_state_and_inline_connect_form() -> None:
    received: list[A2AConnectFormInput] = []
    receipts: list[str] = []

    async def _connect(form_input: A2AConnectFormInput) -> str:
        received.append(form_input)
        return form_input.name

    sheet = A2AAgentSheet([], connect_fn=_connect)
    f_empty = sheet.frame()
    assert f_empty.rows == ()
    assert "no A2A remote agents registered" in f_empty.empty_message

    host = SheetHost(
        sheet,
        on_redraw=lambda: None,
        on_receipt=receipts.append,
    )

    # Press 'n' to enter inline connect form
    assert host.handle_event(TextEvent("n")) is True
    assert sheet.frame().title == "a2a · connect"
    assert all(row.folded is None for row in sheet.frame().rows)

    # Paste URL into field 0
    assert host.handle_event(PasteEvent("https://agents.example.com/research")) is True
    # Tab to name field
    assert host.handle_event(KeyEvent("tab")) is True
    assert host.handle_event(TextEvent("my_agent")) is True
    # Tab to transport field and cycle auto -> jsonrpc -> http+json
    assert host.handle_event(KeyEvent("tab")) is True
    assert host.handle_event(TextEvent(" ")) is True
    assert host.handle_event(KeyEvent("right")) is True
    # Tab to auth_token field and enter secret (must be masked in frame)
    assert host.handle_event(KeyEvent("tab")) is True
    assert host.handle_event(TextEvent("tok123")) is True
    token_row = sheet.frame().rows[3]
    assert "tok123" not in token_row.meta
    assert "••••••" in token_row.meta

    # Shift+Tab back to transport and verify navigation works both ways
    assert host.handle_event(KeyEvent("shift_tab")) is True
    assert sheet.frame().cursor == 2

    # Submit via Enter -> triggers async connect_fn effect and finishes host
    assert host.handle_event(KeyEvent("enter")) is True
    result = await asyncio.wait_for(host.future, timeout=2.0)

    assert result == A2ASheetResult(action="connected", agent_name="my_agent")
    assert len(received) == 1
    assert received[0].url == "https://agents.example.com/research"
    assert received[0].name == "my_agent"
    assert received[0].transport == "HTTP+JSON"
    assert received[0].auth_token == "tok123"
    assert receipts == ["a2a my_agent connected"]


def test_a2a_sheet_connect_form_validation_and_esc_behavior() -> None:
    sheet = A2AAgentSheet([], open_connect=True)
    # Submitting empty URL shows validation error and stays open
    step = sheet.handle(KeyEvent("enter"))
    assert isinstance(step, SheetStep)
    assert step.done is False
    assert sheet.frame().status_kind == "error"

    # Esc closes when opened directly into connect mode with 0 agents
    esc_step = sheet.handle(KeyEvent("escape"))
    assert isinstance(esc_step, SheetStep)
    assert esc_step.done is True
    assert esc_step.result is None

    # When opened in browse mode with agents, n -> Esc returns to browse mode
    browse_sheet = A2AAgentSheet(_sample_summaries())
    assert isinstance(browse_sheet.handle(TextEvent("n")), SheetStep)
    assert browse_sheet.frame().title == "a2a · connect"
    back_step = browse_sheet.handle(KeyEvent("escape"))
    assert isinstance(back_step, SheetStep)
    assert back_step.done is False
    assert browse_sheet.frame().title == "a2a"


@pytest.mark.parametrize("cols", [120, 72, 40])
def test_a2a_sheet_layout_frame_widths_list_detail_and_connect(cols: int) -> None:
    sheet = A2AAgentSheet(_sample_summaries())

    # Flat browse list
    browse_frame = sheet.frame(cols=cols)
    assert all(row.folded is None and row.depth == 0 for row in browse_frame.rows)
    for text, _is_cursor in layout_frame(browse_frame, cols=cols, max_rows=20):
        assert cell_len(text.plain) <= cols

    # Each detail tab
    sheet.handle(KeyEvent("space"))
    for _ in range(4):
        det_frame = sheet.frame(cols=cols)
        assert det_frame.tabs and det_frame.detail is not None
        det_lines = layout_frame(det_frame, cols=cols, max_rows=20)
        assert det_lines
        for text, _is_cursor in det_lines:
            assert cell_len(text.plain) <= cols
        sheet.handle(KeyEvent("tab"))

    # Return to browse and verify connect form layout at every width
    sheet.handle(KeyEvent("escape"))
    assert isinstance(sheet.handle(TextEvent("n")), SheetStep)
    form_frame = sheet.frame(cols=cols)
    assert all(row.folded is None for row in form_frame.rows)
    form_lines = layout_frame(form_frame, cols=cols, max_rows=20)
    assert form_lines
    for text, _is_cursor in form_lines:
        assert cell_len(text.plain) <= cols


def test_a2a_sheet_handle_never_returns_none() -> None:
    sheet = A2AAgentSheet(_sample_summaries())
    events = [
        KeyEvent("up"),
        KeyEvent("down"),
        KeyEvent("page_up"),
        KeyEvent("page_down"),
        KeyEvent("home"),
        KeyEvent("end"),
        KeyEvent("space"),
        KeyEvent("right"),
        KeyEvent("left"),
        TextEvent("j"),
        TextEvent("k"),
        TextEvent("t"),
        TextEvent("c"),
        TextEvent("x"),
        TextEvent("z"),
        PasteEvent("ignored"),
        TextEvent("n"),
        TextEvent("https://example.com"),
        KeyEvent("tab"),
        KeyEvent("shift_tab"),
        KeyEvent("backspace"),
        KeyEvent("escape"),
    ]
    for ev in events:
        res = sheet.handle(ev)
        assert isinstance(res, SheetStep), f"Expected SheetStep for {ev!r}, got {res!r}"


def test_a2a_sheet_invalid_ipv6_url_does_not_raise_value_error() -> None:
    from fast_agent.ui.live.sheet_host import CARET_SENTINEL

    sheet = A2AAgentSheet([], open_connect=True)
    # Focused field uses CARET_SENTINEL instead of fake '_' or '|'.
    url_row = sheet.frame().rows[0]
    assert CARET_SENTINEL in url_row.meta
    assert "_" not in url_row.meta and "|" not in url_row.meta

    # Entering an invalid IPv6 URL like http://[x must return an error status, never raise ValueError!
    sheet.handle(TextEvent("http://[x"))
    step = sheet.handle(KeyEvent("enter"))
    assert isinstance(step, SheetStep)
    assert step.done is False
    assert sheet.frame().status_kind == "error"
    assert "Invalid URL" in sheet.frame().status


def test_a2a_sheet_facet_toggle_pageup_pagedown_mid_turn_and_hints() -> None:
    summaries = _sample_summaries()
    turn_active = True
    sheet = A2AAgentSheet(
        summaries,
        is_turn_active=lambda: turn_active,
    )

    # Pressing 't' opens detail directly on tasks tab; Esc returns to flat browse list.
    sheet.handle(TextEvent("t"))
    f_open = sheet.frame()
    assert f_open.title == "a2a · researcher"
    assert f_open.active_tab == 1
    assert f_open.tabs[1].label == "tasks"

    sheet.handle(KeyEvent("escape"))
    f_closed = sheet.frame()
    assert f_closed.title == "a2a"
    assert all(row.folded is None for row in f_closed.rows)

    # Both pageup/pagedown and page_up/page_down work in browse mode.
    sheet.handle(KeyEvent("pagedown"))
    assert sheet.frame().cursor == 1
    sheet.handle(KeyEvent("pageup"))
    assert sheet.frame().cursor == 0

    # Mid-turn active blocks 'n' and 'r' with calm info status.
    sheet.handle(TextEvent("n"))
    assert sheet.frame().title == "a2a"
    assert sheet.frame().status == "wait for active turn to finish"
    assert sheet.frame().status_kind == "info"

    sheet.handle(TextEvent("r"))
    assert sheet.frame().status == "wait for active turn to finish"
    assert sheet.frame().status_kind == "info"

    # When idle, 72-col layout keeps "n connect".
    turn_active = False
    from fast_agent.ui.live.styles import resolve_glyph_set

    rendered_72 = layout_frame(
        sheet.frame(), cols=72, max_rows=20, glyphs=resolve_glyph_set("unicode")
    )
    plains_72 = [ln.plain for ln, _ in rendered_72]
    assert any("n connect" in p for p in plains_72)


def test_a2a_visible_names_filtering() -> None:
    a1 = _make_remote_agent(name="visible_a2a")
    a2 = _make_remote_agent(name="tool_only_a2a")
    agents_map = {"visible_a2a": a1, "tool_only_a2a": a2}

    all_agents = list_a2a_agents(agents_map)
    assert [n for n, _ in all_agents] == ["tool_only_a2a", "visible_a2a"]

    visible_only = list_a2a_agent_summaries(agents_map, visible_names={"visible_a2a"})
    assert [s.name for s in visible_only] == ["visible_a2a"]


def test_a2a_shared_chrome_hints_order_and_connect_form() -> None:
    from fast_agent.ui.sheet_hints import format_hints_plain
    from fast_agent.ui.sheet_primitives import SheetHint

    summaries = list_a2a_agent_summaries({"researcher": _make_remote_agent(name="researcher")})
    turn_active = False

    async def _reset(name: str) -> str | None:
        return None

    sheet = A2AAgentSheet(
        summaries,
        reset_fn=_reset,
        is_turn_active=lambda: turn_active,
    )

    f_idle = sheet.frame()
    assert isinstance(f_idle.hints, tuple)
    idle_hints = [h for h in f_idle.hints if isinstance(h, SheetHint)]
    assert len(idle_hints) == len(f_idle.hints)
    idle_keys = [h.key for h in idle_hints]
    assert "ctrl+c" not in idle_keys
    assert "←→" not in idle_keys
    assert "space" in idle_keys
    assert format_hints_plain(f_idle.hints).endswith("esc close")

    # Detail view hints: no tab/←→/ctrl+c, truthful esc back, enter switch
    sheet.handle(KeyEvent("space"))
    f_det = sheet.frame()
    det_keys = [h.key for h in f_det.hints]
    assert "enter" in det_keys
    assert "←→" not in det_keys
    assert "tab" not in det_keys
    assert "ctrl+c" not in det_keys
    assert format_hints_plain(f_det.hints).endswith("esc back")
    sheet.handle(KeyEvent("escape"))

    turn_active = True
    f_active = sheet.frame()
    assert isinstance(f_active.hints, tuple)
    active_hints = [h for h in f_active.hints if isinstance(h, SheetHint)]
    assert len(active_hints) == len(f_active.hints)
    active_keys = [h.key for h in active_hints]
    # Relative order of shared hints must not change between idle and turn-active
    shared_in_idle = [k for k in idle_keys if k in active_keys]
    assert shared_in_idle == active_keys

    # Connect form uses tab_fields_hint, shows space transport only on transport field, truthful esc back
    turn_active = False
    sheet.handle(TextEvent("n"))
    f_conn = sheet.frame()
    plain_conn = format_hints_plain(f_conn.hints)
    assert "tab next field" in plain_conn
    assert "space transport" not in plain_conn
    assert plain_conn.endswith("esc back")

    # Tab twice to transport field
    sheet.handle(KeyEvent("tab"))
    sheet.handle(KeyEvent("tab"))
    assert "space transport" in format_hints_plain(sheet.frame().hints)

    # Opened directly in connect mode with 0 agents: esc closes/cancels
    empty_connect = A2AAgentSheet([], open_connect=True)
    assert format_hints_plain(empty_connect.frame().hints).endswith("esc cancel")
