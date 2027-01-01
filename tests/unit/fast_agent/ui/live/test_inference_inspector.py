"""Request-boundary updates and the F4 cost ledger."""

from __future__ import annotations

import asyncio
import io
import json
from datetime import UTC, datetime
from time import perf_counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import TextContent

from fast_agent.constants import FAST_AGENT_USAGE
from fast_agent.llm import pricing
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.response_telemetry import RequestTimingCapture
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.turn_summary import ReceiptWatermark, build_turn_summary
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.subagent_runs import HcChildLedgerSnapshot
from fast_agent.ui.live import runner
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_inspector_lines

if TYPE_CHECKING:
    from fast_agent.ui.live.controller import LiveSessionController


def _cost(store: SessionActivityStore, cols: int = 80) -> str:
    lines = render_inspector_lines(store, cols=cols, tab="cost")
    assert all(line.cell_len <= cols for line in lines)
    return "\n".join(line.plain for line in lines)


def test_cost_ledger_breaks_down_delegated_turn() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    def attempt(cost: float) -> TurnUsage:
        return TurnUsage(
            provider=Provider.OPENAI,
            usage_schema=UsageSchema.OPENAI_CHAT,
            model="test",
            prompt=PromptTokenUsage(total=100, cache_read=40),
            completion=CompletionTokenUsage(total=20),
            cost_usd=cost,
        )

    main = attempt(0.2)
    reviewer = HcChildLedgerSnapshot("a", "review", False, (attempt(1.0), attempt(0.3)))
    summary = build_turn_summary(
        main_turn_attempts=[main],
        subagent_turn_attempts=[attempt(0.04), attempt(0.06)],
        hc_children=[reviewer],
        watermark=ReceiptWatermark({"a": 1}),  # Its first dollar belongs to a previous turn.
    )
    reducer.begin_turn("review")
    reducer.record_hop_metrics(
        input_tokens=100, cached_input_tokens=40, output_tokens=20, cost_usd=0.2
    )
    reducer.set_pending_turn_summary(summary)
    reducer.end_turn()

    ledger = _cost(store)

    def amounts(label: str) -> list[str]:
        return next(line.split()[-5:] for line in ledger.splitlines() if label in line)

    assert amounts("agent total") == ["4", "400", "160", "80", "$0.6000"]
    assert amounts("main") == ["1", "100", "40", "20", "$0.2000"]
    assert amounts("hc:review") == ["1", "100", "40", "20", "$0.3000"]
    assert amounts("subagents") == ["2", "200", "80", "40", "$0.1000"]
    assert "hc:review" in _cost(store, 42)
    assert "$0.6000" in _cost(store, 42)
    assert any("incl. workers" in t.plain for t in render_inspector_lines(store, cols=78))


def test_cost_ledger_distinguishes_worker_harnesses_and_missing_cost() -> None:
    from rich.console import Console

    from fast_agent.ui.live.cost_inspector import render_cost
    from fast_agent.ui.live.styles import UNICODE_GLYPHS

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    worker = TurnUsage(
        provider=Provider.ANTHROPIC,
        usage_schema=UsageSchema.ANTHROPIC,
        model="unknown",
        prompt=PromptTokenUsage(total=1),
        completion=CompletionTokenUsage(total=1),
    )
    children = [
        HcChildLedgerSnapshot("a", "review", False, (worker,), harness="fast-agent"),
        HcChildLedgerSnapshot("b", "research", False, (), harness="claude"),
        HcChildLedgerSnapshot("c", "build", False, (worker,), harness="codex"),
        HcChildLedgerSnapshot("d", "legacy", False, (), harness="retired-adapter"),
    ]
    watermark = ReceiptWatermark()
    busy = HcChildLedgerSnapshot("e", "working", True, (), harness="claude")
    summary = build_turn_summary(hc_children=[*children, busy], watermark=watermark)
    assert summary.turn_cost.total_calls == 2
    assert summary.cost_accruing
    assert not build_turn_summary(hc_children=children, watermark=watermark).delegated
    reducer.begin_turn("delegate")
    reducer.set_pending_turn_summary(summary)
    reducer.end_turn()
    ledger = _cost(store)
    assert "hc:legacy" in ledger
    assert next(line for line in ledger.splitlines() if "Claude · working" in line).endswith(
        "pending"
    )
    assert next(line for line in ledger.splitlines() if "Claude · research" in line).endswith(
        "unavailable"
    )
    assert next(line for line in ledger.splitlines() if "Codex · build" in line).endswith(
        "unpriced"
    )
    console = Console(color_system="truecolor")
    for no_color in (False, True):
        rows = render_cost(store, cols=90, glyphs=UNICODE_GLYPHS, no_color=no_color)
        for name in ("fast-agent · review", "Claude · research", "Codex · build"):
            row = next(r for r in rows if name in r.plain)
            title = row.get_style_at_offset(console, row.plain.index(name))
            assert (title.color is None) == no_color
            assert not title.dim
            assert row.get_style_at_offset(console, row.plain.index("·")).dim


def test_history_keeps_full_prices_and_separate_cache_column_across_resize() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("test")
    for price in (0.0814, 0.0875):
        reducer.record_hop_metrics(
            input_tokens=185400,
            cached_input_tokens=185400,
            output_tokens=187,
            reasoning_tokens=8,
            stop_reason="max_output_tokens",
            cost_usd=price,
        )
    reducer.end_turn()

    for cols in (78, 42, 82):
        lines = render_inspector_lines(store, cols=cols, tab="inference")
        assert all(line.cell_len <= cols for line in lines)
        heading, header, newest, oldest = (line.plain for line in lines[-4:])
        assert heading.endswith("$0.1689")
        assert newest.split()[:4] == ["2", "185.4k", "100%", "187"]
        assert oldest.split()[0] == "1"
        if cols >= 78:
            assert header.endswith("cost")
            assert newest.endswith("$0.0875")
            assert oldest.endswith("$0.0814")
            assert len(newest) == len(oldest) == len(heading)


def test_restored_legacy_usage_is_priced_at_message_time(monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = pricing.parse_catalog(
        {
            "schema": "fast-agent.pricing/v1",
            "catalog_version": "test",
            "currency": "USD",
            "unit": "usd_per_million_tokens",
            "rules": [
                {
                    "id": "expired-rate",
                    "match": {"model": {"values": ["old-model"]}},
                    "effective": {"until": "2020-02-01T00:00:00Z"},
                    "rates": {"input": "2.00", "cache_read": "0.20", "output": "10.00"},
                }
            ],
        }
    )
    monkeypatch.setattr(pricing, "active_catalog", lambda: catalog)
    response = Prompt.assistant("saved")
    response.timestamp = datetime(2020, 1, 1, tzinfo=UTC)
    legacy = {
        "turn": {
            "provider": "responses",
            "model": "old-model",
            "input_tokens": 100_000,
            "output_tokens": 10_000,
        }
    }
    response.channels = {FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(legacy))]}
    store = SessionActivityStore()
    ActivityReducer(store).hydrate_from_history([Prompt.user("hello"), response])
    (hop,) = store.turns[-1].hops
    assert hop.cost_usd == pytest.approx(0.30)
    assert hop.input_tokens == 100_000
    assert "$0.3000" in _cost(store)


@pytest.mark.parametrize("cols", [22, 34, 45, 57, 96])
def test_status_slot_stays_put_through_tools_first_token_and_finish(cols: int) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    turn = reducer.begin_turn("test")
    reducer.record_hop_metrics(agent_name="agent", input_tokens=1200, output_tokens=35)

    def frame() -> list[str]:
        lines = render_inspector_lines(store, cols=cols)
        assert all(line.cell_len <= cols and "\n" not in line.plain for line in lines)
        return [line.plain for line in lines]

    tool = frame()
    start = perf_counter() - 5
    turn.active_request = RequestTimingCapture(start_time=start)
    waiting = frame()
    turn.active_request.first_activity_time = start + 0.15
    streaming = frame()
    turn.active_request = None
    assert "last" in tool[1]
    assert "waiting" in waiting[1]
    assert "streaming" in streaming[1]
    if cols >= 45:
        assert "TTFT 150ms" in streaming[1]
    assert tool[2:] == waiting[2:] == streaming[2:] == frame()[2:]
    reducer.record_hop_metrics(agent_name="agent", input_tokens=1500, output_tokens=60)
    reducer.end_turn()
    assert frame()[2] == tool[2]
    assert "last" in frame()[1]


@pytest.mark.asyncio
async def test_live_runner_projects_finished_calls_before_send_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr("sys.stdout", Tty())
    monkeypatch.setenv("TERM", "xterm-256color")
    store: SessionActivityStore

    class Probe(PassthroughLLM):
        async def _apply_prompt_provider_specific(self, *args: Any, **kwargs: Any) -> Any:
            turn = store.active_turn
            assert turn is not None and turn.active_request is not None
            assert turn.active_request.ttft_ms is None
            self._notify_stream_listeners(StreamChunk(text="answer", is_reasoning=False))
            assert turn.active_request.ttft_ms is not None
            if cancel:
                raise asyncio.CancelledError
            self.usage_accumulator.add_turn(
                TurnUsage(
                    provider=Provider.OPENAI,
                    usage_schema=UsageSchema.OPENAI_CHAT,
                    model="test",
                    prompt=PromptTokenUsage(total=1200, cache_read=600),
                    completion=CompletionTokenUsage(total=35),
                    cost_usd=0.012,
                )
            )
            return await super()._apply_prompt_provider_specific(*args, **kwargs)

    model = Probe()
    agent = SimpleNamespace(
        name="probe",
        llm=model,
        usage_accumulator=model.usage_accumulator,
        display=model.display,
        message_history=[],
    )
    provider = SimpleNamespace(registered_agents=lambda: {"probe": agent}, _agent=lambda _: agent)
    cancel = False

    async def send(message: str, name: str) -> str:
        await model.generate([Prompt.user(message)])
        turn = store.active_turn
        assert turn is not None and turn.active_request is None
        assert len(turn.hops) == 1 and turn.hops[0].ttft_s is not None
        assert store.world.total_input_tokens == 1200
        assert store.world.total_cached_tokens == 600
        assert "$0.0120" in _cost(store)
        await model.generate([Prompt.user("continue")])
        return "done"

    async def drive(*, controller: LiveSessionController, **kwargs: Any) -> runner.HostHandoff:
        nonlocal store, cancel
        store = controller.store
        turn = controller.reducer.begin_turn("test", agent_name="probe")
        assert controller.send_func is not None
        await controller.send_func("test", "probe")
        receipt = controller.reducer.end_turn()
        assert receipt is not None and receipt.hop_count == len(turn.hops) == 2
        assert receipt.output_tokens == store.world.total_output_tokens == 70
        assert receipt.cost_usd == pytest.approx(0.024)
        assert "$0.0240" in _cost(store)
        cancel = True
        turn = controller.reducer.begin_turn("cancel", agent_name="probe")
        with pytest.raises(asyncio.CancelledError):
            await controller.send_func("cancel", "probe")
        assert turn.active_request is None
        assert not turn.hops
        return runner.HostHandoff()

    monkeypatch.setattr(runner, "_run_stream_mode", drive)
    await runner.run_live_interactive(
        prompt_provider=provider,
        send_func=send,
        default_agent="probe",
        available_agents=["probe"],
        live_mode="scrollback",
    )


def test_cost_ledger_keeps_all_turns_and_marks_partial_costs() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for _ in range(5):
        reducer.begin_turn("question", agent_name="tester")
        reducer.record_hop_metrics(agent_name="tester", provider="openai", cost_usd=0.1)
        reducer.end_turn()
    reducer.begin_turn("more", agent_name="tester")
    reducer.record_hop_metrics(agent_name="tester", provider="openai", cost_usd=0.123)
    reducer.record_hop_metrics(agent_name="tester", provider="openai")
    for cols in (42, 78):
        ledger = _cost(store, cols)
        assert "1 unpriced" in ledger
        assert "≥$0.6230" in ledger
        assert "≥$0.1230" in ledger
        assert ledger.index("6 · tester") < ledger.index("1 · tester")
    reducer.end_turn()
    assert "≥$0.1230" in _cost(store)
    reducer.clear_transcript()
    assert "No completed calls yet" in _cost(store)
