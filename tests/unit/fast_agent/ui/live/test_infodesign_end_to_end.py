"""End-to-end integration tests for the information-design tidy-up.

Covers:
1. Live turn R2 Words receipt, Copilot `≈$` pricing, `hc` child conservation watermarks (`+` while running),
   `F3` disclosure tiers (`minimal` -> `calm` -> `detail`), and `usage-tracker` `core_rendered` deduplication.
2. `--resume` immediate rehydration across Anthropic and Copilot sessions into `store.world` and the
   protected bottom-left Option A Braille context + compaction trigger gauge, plus cache-warmth bar rules.
3. Live session costs include previous workers without attributing their work to a new turn.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.constants import FAST_AGENT_TIMING, FAST_AGENT_USAGE
from fast_agent.core.agent_app import AgentApp
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    InferenceTiming,
    PromptTokenUsage,
    TurnUsage,
    UsageAccumulator,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompts.prompt_load import rehydrate_usage_from_history
from fast_agent.plugins.models import PluginPostUserTurnSpec
from fast_agent.session import (
    SessionChildLinkSnapshot,
    SessionUsageSummarySnapshot,
)
from fast_agent.session.inspection import inspect_session
from fast_agent.session.session_manager import Session, SessionManager
from fast_agent.session.snapshot import SessionAgentContextSnapshot, SessionExecutionStatus
from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import PluginPostTurnItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_inspector_lines, render_turn_receipt_lines
from fast_agent.ui.live.runner import (
    _finalize_turn_telemetry,
    _receipt_watermark,
    _record_turn_usage_hops,
)
from fast_agent.ui.live.status_bar import render_status_bar
from fast_agent.ui.live.styles import render_conduit_context_gauge


def _make_turn_usage(
    *,
    provider: Provider = Provider.COPILOT,
    model: str = "claude-sonnet-4-5",
    prompt_total: int = 100_000,
    cache_read: int = 80_000,
    cache_write: int = 5_000,
    completion_total: int = 500,
    tool_calls: int = 2,
    duration_ms: float = 2_400.0,
    ttft_ms: float = 600.0,
    current_context_tokens: int | None = None,
) -> TurnUsage:
    schema = (
        UsageSchema.ANTHROPIC if provider is Provider.ANTHROPIC else UsageSchema.OPENAI_RESPONSES
    )
    ctx_tok = current_context_tokens if current_context_tokens is not None else prompt_total
    return TurnUsage(
        provider=provider,
        usage_schema=schema,
        model=model,
        prompt=PromptTokenUsage(
            total=prompt_total,
            cache_read=cache_read,
            cache_write=cache_write,
        ),
        completion=CompletionTokenUsage(total=completion_total),
        tool_calls=tool_calls,
        context_tokens=ctx_tok,
        timing=InferenceTiming(duration_ms=duration_ms, ttft_ms=ttft_ms),
    )


def _assistant_msg_with_usage(
    text: str,
    attempts: list[TurnUsage],
    *,
    start_s: float = 100.0,
    end_s: float = 102.4,
    ttft_ms: float = 600.0,
) -> PromptMessageExtended:
    usage_payload = {
        "schema": "fast-agent.usage/v2",
        "provider_attempts": [att.model_dump(mode="json") for att in attempts],
    }
    timing_payload = {
        "start_time": start_s,
        "end_time": end_s,
        "duration_ms": (end_s - start_s) * 1000.0,
        "ttft_ms": ttft_ms,
    }
    return PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text=text)],
        channels={
            FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(usage_payload))],
            FAST_AGENT_TIMING: [TextContent(type="text", text=json.dumps(timing_payload))],
        },
    )


def _manager(tmp_path: Path) -> SessionManager:
    return SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )


async def _save_hc_child_state(
    child: Session,
    attempts: list[TurnUsage],
    *,
    status: SessionExecutionStatus,
    worker: LlmAgent | None = None,
) -> LlmAgent:
    if worker is None:
        worker = LlmAgent(AgentConfig("worker", model="passthrough"))
        await worker.attach_llm(
            lambda agent, **kwargs: PassthroughLLM(agent=agent, **kwargs), model="passthrough"
        )
    usage = worker.usage_accumulator
    assert usage is not None
    for attempt in attempts[len(usage.turns) :]:
        usage.add_turn(attempt)
    worker.load_message_history(
        [
            message
            for idx, attempt in enumerate(attempts, 1)
            for message in (
                Prompt.user(f"review {idx}"),
                _assistant_msg_with_usage(f"step {idx}", [attempt]),
            )
        ]
    )
    assert await child.save_history(worker)

    def save_status(snapshot) -> None:
        snapshot.execution.status = status
        snapshot.analysis.usage_summary = SessionUsageSummarySnapshot(
            prompt_tokens=sum(a.prompt.total or 0 for a in attempts),
            completion_tokens=sum(a.completion.total or 0 for a in attempts),
            provider_attempts=len(attempts),
            model=attempts[-1].model,
        )

    child.patch_snapshot(save_status)
    return worker


class _FakeAgent:
    def __init__(
        self,
        name: str = "lead",
        *,
        context_window: int = 200_000,
        display: Any = None,
    ) -> None:
        self.name = name
        self.config = SimpleNamespace(model="copilot.claude-sonnet-4-5")
        self.display = display
        self.usage_accumulator = UsageAccumulator()
        self.usage_accumulator.set_context_window_size(context_window)
        self.subagent_usage_accumulator = UsageAccumulator()
        self.llm = SimpleNamespace(
            model_name="claude-sonnet-4-5",
            provider=Provider.COPILOT,
            model_info=SimpleNamespace(context_window=context_window, supports_vision=True),
            usage_accumulator=self.usage_accumulator,
            compact_at_override=None,
            resolved_model=None,
        )
        self.message_history: list[PromptMessageExtended] = []

    def clear(self, *, clear_prompts: bool = False) -> None:
        self.message_history.clear()
        self.usage_accumulator.reset()
        self.subagent_usage_accumulator.reset()

    def load_message_history(self, messages: list[PromptMessageExtended] | None) -> None:
        self.message_history = list(messages or ())
        rehydrate_usage_from_history(cast("Any", self), self.message_history)

    def pop_last_message(self) -> PromptMessageExtended | None:
        return self.message_history.pop() if self.message_history else None


class _FakeProvider:
    def __init__(self, agent: _FakeAgent | McpAgent) -> None:
        self._agents = {agent.name: agent}

    def _agent(self, name: str) -> _FakeAgent | McpAgent:
        return self._agents[name]

    def registered_agents(self) -> dict[str, _FakeAgent | McpAgent]:
        return dict(self._agents)


@pytest.mark.asyncio
async def test_end_to_end_live_turn_r2_receipt_conservation_watermark_and_usage_tracker_dedup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    manager = _manager(tmp_path)
    parent = manager.create_session()

    child = manager.create_child_session(
        parent,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="lead",
            tool_name="hc",
            hc_terminal_id="t9",
            hc_name="reviewer",
        ),
    )

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    live_disp = LiveDisplay(store=store, reducer=reducer)
    agent = _FakeAgent("lead", context_window=200_000, display=live_disp)
    provider = _FakeProvider(agent)

    usage_tracker_path = Path(
        "/home/ssmith/source/card-packs/plugins/usage-tracker/usage_tracker.py"
    )
    plugin_specs: tuple[PluginPostUserTurnSpec, ...] = ()
    usage_data_dir = tmp_path / "usage-db"
    plugin_cfg: dict[str, Any] = {}
    if usage_tracker_path.exists():
        plugin_specs = (
            PluginPostUserTurnSpec(
                plugin_name="usage-tracker",
                handler=f"{usage_tracker_path}:on_post_user_turn",
            ),
        )
        plugin_cfg = {
            "usage-tracker": {
                "data_dir": str(usage_data_dir),
                "pricing_auto_update": False,
                "show_cost": True,
                "show_perf": True,
            }
        }

    app = AgentApp(
        cast("Any", {"lead": agent}),
        plugin_post_user_turn=plugin_specs,
        plugin_config=plugin_cfg,
    )

    watermarks_by_session: dict[str, Any] = {}

    # ---- Turn 1: Copilot main + 1 subagent + running `hc` child `reviewer` ----
    t1_main = _make_turn_usage(
        provider=Provider.COPILOT,
        model="claude-sonnet-4-5",
        prompt_total=120_000,
        cache_read=100_000,
        cache_write=10_000,
        completion_total=400,
        tool_calls=3,
        current_context_tokens=120_000,
    )
    t1_sub = _make_turn_usage(
        provider=Provider.COPILOT,
        model="claude-sonnet-4-5",
        prompt_total=40_000,
        cache_read=30_000,
        cache_write=0,
        completion_total=150,
        tool_calls=1,
    )
    t1_hc_1 = _make_turn_usage(
        provider=Provider.COPILOT,
        model="claude-sonnet-4-5",
        prompt_total=80_000,
        cache_read=60_000,
        cache_write=0,
        completion_total=300,
        tool_calls=2,
    )
    worker = await _save_hc_child_state(child, [t1_hc_1], status="running")

    start_indices = app.capture_user_turn_start("lead")
    reducer.begin_turn("audit the repo", agent_name="lead")
    agent.usage_accumulator.add_turn(t1_main)
    agent.subagent_usage_accumulator.add_turn(t1_sub)
    agent.message_history.extend(
        [
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="audit the repo")],
            ),
            _assistant_msg_with_usage("Dispatched reviewer.", [t1_main]),
        ]
    )
    await app._show_plugin_post_user_turn("lead", start_indices, session_id=parent.session_id)
    _record_turn_usage_hops(reducer, agent, agent_name="lead", start_offset=0)
    hc_children = reducer.sync_world_from_provider(
        provider,
        "lead",
        session_id=parent.session_id,
        session_manager=manager,
    )
    _finalize_turn_telemetry(
        reducer=reducer,
        agent_after=agent,
        hc_children=hc_children,
        turns_before=0,
        sub_turns_before=0,
        session_manager=manager,
        watermarks_by_session=watermarks_by_session,
    )
    r1 = reducer.end_turn(exit_code=0)
    assert r1 is not None

    # Verify `usage-tracker` honored `core_rendered` (zero duplicate Cost:/Perf lines, SQLite still recorded!)
    t1_plugins = [it for it in store.turns[0].items if isinstance(it, PluginPostTurnItem)]
    assert t1_plugins == []
    if plugin_specs:
        assert (usage_data_dir / "usage.sqlite3").exists()

    # Verify R2 Words receipt across disclosure tiers (`minimal` -> `calm` -> `detail`)
    assert r1.cost_is_approx is True
    assert r1.cost_accruing is True
    assert r1.cost_usd is not None and r1.cost_usd > 0

    # Tools/in/out remain main-model only (3 tools, 120.0k in, 400 out), while cost uses Option B 1-line sum!
    assert r1.tool_calls == 3
    assert r1.input_tokens == 120_000
    assert r1.output_tokens == 400
    min_lines = [ln.plain for ln in render_turn_receipt_lines(r1, cols=140, disclosure="minimal")]
    assert len(min_lines) == 1
    assert "3 tools · 120.0k in, 83% cached · 400 out · ctx 60%" in min_lines[0]
    assert "+ 2 workers ≈$" in min_lines[0]
    assert min_lines[0].rstrip().endswith("+)") or min_lines[0].rstrip().endswith("+")
    assert "⑂" not in min_lines[0]

    calm_lines = [ln.plain for ln in render_turn_receipt_lines(r1, cols=120, disclosure="calm")]
    assert any("stream" in ln or "ttft" in ln for ln in calm_lines)

    detail_lines = [ln.plain for ln in render_turn_receipt_lines(r1, cols=120, disclosure="detail")]
    assert any("cache " in ln and "hit" in ln and "miss" in ln for ln in detail_lines)

    # Command refreshes without an explicit manager still include the real child's
    # disk ledger and the in-process delegate, without re-adding the visible rows.
    for _ in range(3):
        reducer.sync_world_from_provider(provider, "lead")
        assert store.world.total_cost_usd == pytest.approx(r1.cost_usd)
        assert store.world.total_input_tokens == 240_000
        assert store.world.total_cached_tokens == 190_000
        assert store.world.total_output_tokens == 850
        assert store.world.total_cost_is_approx

    # Verify watermark persisted to the parent journal profile
    persisted_after_t1 = parent.load_snapshot_unlocked()
    assert persisted_after_t1.analysis.receipt_watermark == {child.session_id: 1}

    # ---- Turn 2: `reviewer` finished with a 2nd attempt; simulate fresh watermark load ----
    t2_hc_2 = _make_turn_usage(
        provider=Provider.COPILOT,
        model="claude-sonnet-4-5",
        prompt_total=90_000,
        cache_read=75_000,
        cache_write=0,
        completion_total=450,
        tool_calls=1,
    )
    await _save_hc_child_state(child, [t1_hc_1, t2_hc_2], status="completed", worker=worker)
    manager.close()

    t2_main = _make_turn_usage(
        provider=Provider.COPILOT,
        model="claude-sonnet-4-5",
        prompt_total=140_000,
        cache_read=125_000,
        cache_write=0,
        completion_total=350,
        tool_calls=0,
        current_context_tokens=140_000,
    )
    fresh_manager = _manager(tmp_path)
    resumed_parent = fresh_manager.load_session(parent.session_id)
    assert resumed_parent is not None
    fresh_watermarks: dict[str, Any] = {}

    reducer.begin_turn("summarize findings", agent_name="lead")
    agent.usage_accumulator.add_turn(t2_main)
    agent.message_history.extend(
        [
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="summarize findings")],
            ),
            _assistant_msg_with_usage("All clear.", [t2_main], start_s=200.0, end_s=201.8),
        ]
    )
    _record_turn_usage_hops(reducer, agent, agent_name="lead", start_offset=1)
    hc_children = reducer.sync_world_from_provider(
        provider,
        "lead",
        session_id=resumed_parent.session_id,
        session_manager=fresh_manager,
    )
    _finalize_turn_telemetry(
        reducer=reducer,
        agent_after=agent,
        hc_children=hc_children,
        turns_before=1,
        sub_turns_before=1,
        session_manager=fresh_manager,
        watermarks_by_session=fresh_watermarks,
    )
    r2 = reducer.end_turn(exit_code=0)
    assert r2 is not None
    assert r2.cost_accruing is False
    assert r1.cost_usd is not None and r2.cost_usd is not None and r2.session_cost_usd is not None
    # Conservation law: Turn 1 delta + Turn 2 delta == cumulative Session total!
    assert (r1.cost_usd + r2.cost_usd) == pytest.approx(r2.session_cost_usd)
    r2_min_lines = [
        ln.plain for ln in render_turn_receipt_lines(r2, cols=120, disclosure="minimal")
    ]
    assert "of ≈$" in r2_min_lines[0]
    assert not r2_min_lines[0].rstrip().endswith("+")

    for _ in range(3):
        [worker] = reducer.sync_world_from_provider(provider, "lead")
        assert [turn.prompt.total for turn in worker.attempts] == [80_000, 90_000]
        assert store.world.total_input_tokens == 470_000
        assert store.world.total_cached_tokens == 390_000
        assert store.world.total_output_tokens == 1650
        assert store.world.total_cost_usd == pytest.approx(r2.session_cost_usd)
    fresh_manager.close()


@pytest.mark.asyncio
async def test_session_accounting_after_clear_and_scope_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    manager = _manager(tmp_path)
    parent = manager.create_session()
    child = manager.create_child_session(
        parent,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="lead",
            tool_name="hc",
            hc_name="reviewer",
        ),
    )
    paid = _make_turn_usage(prompt_total=100, cache_read=20, cache_write=0)
    paid.cost_usd = 0.625
    unknown = _make_turn_usage(model="unknown-model", prompt_total=500, cache_read=0, cache_write=0)
    await _save_hc_child_state(child, [paid, unknown], status="completed")
    lead = McpAgent(AgentConfig("lead", model="passthrough", shell=False, skills=[]))
    llm = await lead.attach_llm(
        lambda agent, **kwargs: PassthroughLLM(agent=agent, **kwargs), model="passthrough"
    )
    lead.load_message_history(
        [Prompt.user("previous turn"), _assistant_msg_with_usage("ok", [paid])]
    )
    usage = llm.usage_accumulator
    assert usage is not None
    usage.add_turn(paid)
    other = _FakeAgent("other")
    other.usage_accumulator.add_turn(paid)
    provider = _FakeProvider(lead)
    provider._agents[other.name] = other
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.sync_world_from_provider(provider, "lead", session_manager=manager)
    world = store.world
    assert world.total_cost_usd == pytest.approx(1.25)
    assert world.total_cost_status == "partial"
    assert world.unpriced_calls == 1
    assert world.total_input_tokens == 700

    # Agent changes stop charging the lead's child ledger, even without a manager arg.
    reducer.sync_world_from_provider(provider, "other")
    assert world.total_cost_usd == pytest.approx(0.625)
    assert world.total_cost_status == "priced"
    assert world.unpriced_calls == 0
    assert world.total_input_tokens == 100
    reducer.sync_world_from_provider(provider, "lead")
    assert world.total_cost_usd == pytest.approx(1.25)

    # /history clear starts an empty live branch without erasing spent attempts.
    outcome = await dispatch_live_slash_command(
        "/history clear",
        prompt_provider=provider,
        current_agent="lead",
        available_agents=["lead", "other"],
        io=LiveCommandIO(store=store, reducer=reducer, agent_name="lead"),
        store=store,
        reducer=reducer,
        session_manager=manager,
    )
    assert outcome.handled
    assert not lead.message_history
    assert len(usage.turns) == 1
    assert world.total_cost_usd == pytest.approx(1.25)
    assert world.total_cost_status == "partial"
    assert world.total_input_tokens == 700
    assert any(
        "≥$1.2500" in row.plain for row in render_inspector_lines(store, cols=78, tab="cost")
    )

    # Reusing the same agent name after /session new must not carry the old child's spend.
    new_session = manager.create_session()
    lead.clear()
    reducer.sync_world_from_provider(provider, "lead", session_id=new_session.session_id)
    assert world.total_cost_usd == 0.0
    assert world.total_cost_status == "unpriced"
    assert world.unpriced_calls == 0
    assert world.total_input_tokens == 0
    await lead.shutdown()
    manager.close()


@pytest.mark.parametrize(
    ("provider_enum", "expect_approx"),
    [
        (Provider.ANTHROPIC, False),
        (Provider.COPILOT, True),
    ],
)
@pytest.mark.asyncio
async def test_end_to_end_resume_rehydrates_conduit_braille_gauge_and_warmth_rules(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider_enum: Provider,
    expect_approx: bool,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    # 1. Persist a completed turn and the latest context state
    manager = _manager(tmp_path)
    sess = manager.create_session()
    att = _make_turn_usage(
        provider=provider_enum,
        model="claude-sonnet-4-5",
        prompt_total=90_000,
        cache_read=70_000,
        cache_write=10_000,
        completion_total=600,
        current_context_tokens=90_000,
    )
    # Some providers report zero when no per-request bill is available.
    if expect_approx:
        att.cost_usd = 0.0
    # An earlier billed attempt may report no tokens and have no request timing.
    # It still belongs in the ledger, without inheriting the successful retry's timing.
    retry = _make_turn_usage(
        provider=provider_enum,
        model="previous-attempt",
        prompt_total=0,
        cache_read=0,
        cache_write=0,
        completion_total=0,
        tool_calls=0,
    ).model_copy(update={"cost_usd": 0.125, "timing": None})
    saved_msgs = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="hello")]),
        _assistant_msg_with_usage("hi there", [retry, att]),
    ]
    lead = LlmAgent(AgentConfig("lead", model="passthrough"))
    lead.load_message_history(saved_msgs)
    assert await sess.save_history(lead)
    sess.patch_snapshot(
        lambda snapshot: snapshot.analysis.context_state.update(
            lead=SessionAgentContextSnapshot(
                context_tokens=90_000,
                context_window=200_000,
                compaction_trigger_tokens=160_000,
            )
        )
    )
    manager.close()

    # 2. Simulate `--resume` into a fresh agent + UsageAccumulator + ActivityReducer BEFORE Turn 1
    resumed_manager = _manager(tmp_path)
    resumed_sess = resumed_manager.load_session(sess.session_id)
    assert resumed_sess is not None

    rehydrated_msgs = inspect_session(resumed_sess.directory, workspace=tmp_path).messages("lead")
    resumed_agent = _FakeAgent("lead", context_window=200_000)
    resumed_agent.llm.provider = provider_enum
    rehydrate_usage_from_history(cast("Any", resumed_agent), rehydrated_msgs)
    assert len(resumed_agent.usage_accumulator.turns) == 2
    assert resumed_agent.usage_accumulator.current_context_tokens == 90_000
    resumed_agent.message_history = rehydrated_msgs
    resumed_provider = _FakeProvider(resumed_agent)

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.hydrate_from_history(rehydrated_msgs, agent_name="lead")
    reducer.sync_world_from_provider(
        resumed_provider,
        "lead",
        session_id=resumed_sess.session_id,
        session_manager=resumed_manager,
    )

    # 3. Verify immediate idle world rehydration + Option A Braille gauge + warmth rules
    world = store.world
    assert world.context_tokens_used == 90_000
    assert world.context_window_max == 200_000
    assert world.context_used_pct == pytest.approx(45.0)
    assert world.compaction_trigger_tokens is not None and world.compaction_trigger_tokens > 0
    assert world.total_cost_usd > 0
    assert world.total_cost_is_approx is expect_approx
    retry_hop, final_hop = store.turns[-1].hops
    assert retry_hop.cost_usd == 0.125
    assert not retry_hop.cost_is_approx
    assert retry_hop.duration_s == 0.0
    assert retry_hop.ttft_s is None
    assert final_hop.duration_s == pytest.approx(2.4)
    assert final_hop.ttft_s == pytest.approx(0.6)
    assert final_hop.cost_usd is not None and final_hop.cost_usd > 0
    assert final_hop.cost_is_approx is expect_approx
    expected_total = 0.125 + final_hop.cost_usd
    for _ in range(2):
        reducer.sync_world_from_provider(resumed_provider, "lead")
        assert world.total_cost_usd == pytest.approx(expected_total)
    expected_price = f"${expected_total:.4f}"
    for tab in ("inference", "cost"):
        rows = render_inspector_lines(store, cols=78, tab=tab)
        # Session header and completed turn account for both attempts.
        prices = [row.plain for row in rows if expected_price in row.plain]
        assert len(prices) == 2
        assert all(("≈" in row) == expect_approx for row in prices)
        if tab == "inference":
            assert any("$0.1250" in ln.plain for ln in rows)
    resumed_manager.close()

    # Cold/expired cache (`cache_warm_remaining_s <= 0`) must NOT show "cache cold"
    world.phase = "idle"
    world.cache_warm_remaining_s = -10.0
    world.cache_warm_state = "off"
    idle_bar_cold = render_status_bar(world, cols=120, no_color=False)
    expected_gauge = render_conduit_context_gauge(world, cells=7, no_color=False)
    assert expected_gauge.plain in idle_bar_cold.plain
    assert "cache cold" not in idle_bar_cold.plain
    assert "ctx " not in idle_bar_cold.plain

    # Active warmth (`cache 4:32`) MUST be retained on the bar
    world.cache_warm_remaining_s = 272.0
    idle_bar_warm = render_status_bar(world, cols=120, no_color=False)
    assert "cache 4:32" in idle_bar_warm.plain
    assert expected_gauge.plain in idle_bar_warm.plain


@pytest.mark.asyncio
async def test_live_receipt_keeps_prior_worker_cost_in_session_total(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    manager = _manager(tmp_path)
    parent = manager.create_session()
    child = manager.create_child_session(
        parent,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="lead",
            tool_name="hc",
            hc_terminal_id="t5",
            hc_name="worker-1",
        ),
    )
    await _save_hc_child_state(
        child,
        [_make_turn_usage(provider=Provider.COPILOT, prompt_total=50_000, cache_read=40_000)],
        status="completed",
    )
    await child.close_cleanly()

    agent = _FakeAgent("lead", context_window=200_000)
    agent.usage_accumulator.add_turn(
        _make_turn_usage(
            provider=Provider.COPILOT,
            prompt_total=100_000,
            cache_read=90_000,
            current_context_tokens=100_000,
        )
    )
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("current turn", agent_name="lead")
    children = reducer.sync_world_from_provider(
        _FakeProvider(agent),
        "lead",
        session_id=parent.session_id,
        session_manager=manager,
    )
    watermarks = {}
    _receipt_watermark(watermarks, parent, children)
    _finalize_turn_telemetry(
        reducer=reducer,
        agent_after=agent,
        hc_children=children,
        turns_before=0,
        sub_turns_before=0,
        session_manager=manager,
        watermarks_by_session=watermarks,
    )
    receipt = reducer.end_turn(exit_code=0)
    manager.close()
    assert receipt is not None
    assert receipt.cost_is_approx is True
    assert receipt.session_cost_usd is not None and receipt.cost_usd is not None
    assert receipt.session_cost_usd > receipt.cost_usd
    line = render_turn_receipt_lines(receipt, cols=140, disclosure="minimal")[0].plain
    assert "of ≈$" in line
    assert "ctx 50%" in line


@pytest.mark.asyncio
async def test_legacy_usage_tracker_output_is_suppressed_while_preserving_herdr_session_usage(
    tmp_path: Path,
) -> None:
    """Even an un-updated `usage-tracker <= 0.2.10` that ignores `ctx.core_rendered` must not double-print."""
    from fast_agent.plugins.post_user_turn import (
        load_plugin_post_user_turn_handlers,
        run_plugin_post_user_turn,
    )

    legacy_mod = tmp_path / "legacy_usage_tracker.py"
    legacy_mod.write_text(
        "from fast_agent.plugins import PluginPostUserTurnOutput\n"
        "async def on_post_user_turn(ctx):\n"
        "    return PluginPostUserTurnOutput(\n"
        "        display='[dim]Cost:[/dim] [cyan]$0.05[/cyan] last · $0.94 session\\n'"
        "'[dim]Perf [/dim]▰▰▱ wait 1.2s · stream 0.8s\\n'"
        "'[dim]TTFT [/dim]▁▃▆ p50 400ms',\n"
        "        session_usage='$0.94',\n"
        "    )\n",
        encoding="utf-8",
    )
    handlers = load_plugin_post_user_turn_handlers(
        (
            PluginPostUserTurnSpec(
                plugin_name="usage-tracker", handler=f"{legacy_mod}:on_post_user_turn"
            ),
        )
    )
    displayed: list[str] = []
    reported_usage: list[str] = []
    await run_plugin_post_user_turn(
        handlers,
        agent_name="lead",
        turn_usage=(),
        session_usage=(),
        config={},
        display=displayed.append,
        report_session_usage=reported_usage.append,
        core_rendered=frozenset({"usage", "cost", "perf"}),
    )
    assert displayed == []
    assert reported_usage == ["$0.94"]
