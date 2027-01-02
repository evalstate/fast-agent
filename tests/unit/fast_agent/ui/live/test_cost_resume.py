"""Realistic regression tests for F4 Cost breakdown preservation across session resume."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast

import pytest
from mcp.types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.constants import FAST_AGENT_TIMING, FAST_AGENT_USAGE
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageAccumulator,
    UsageReport,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.snapshot import SessionChildLinkSnapshot
from fast_agent.session.subagent_runs import NativeWorkerLedger
from fast_agent.types import PromptMessageExtended
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_inspector_lines
from fast_agent.ui.live.runner import _finalize_turn_telemetry, _record_turn_usage_hops

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.llm.turn_summary import ReceiptWatermark
    from fast_agent.session.format import SessionVersion
    from fast_agent.session.session_manager import Session

_BASE = datetime(2027, 1, 1, 10, 0, 0, tzinfo=UTC)


def _attempt(
    cost: float,
    inp: int,
    cached: int,
    out: int,
    *,
    model: str = "test-model",
    provider: Provider = Provider.OPENAI,
    schema: UsageSchema = UsageSchema.OPENAI_CHAT,
) -> TurnUsage:
    return TurnUsage(
        provider=provider,
        usage_schema=schema,
        model=model,
        cost_usd=cost,
        prompt=PromptTokenUsage(total=inp, cache_read=cached),
        completion=CompletionTokenUsage(total=out),
    )


def _asst(text: str, attempts: list[TurnUsage], at: datetime) -> PromptMessageExtended:
    return PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text=text)],
        channels={
            FAST_AGENT_USAGE: [
                TextContent(
                    type="text",
                    text=json.dumps(UsageReport(provider_attempts=attempts).to_payload()),
                )
            ],
            FAST_AGENT_TIMING: [
                TextContent(type="text", text=json.dumps({"duration_ms": 1200.0, "ttft_ms": 250.0}))
            ],
        },
    ).ensure_timestamp(at=at)


class _PersistedAgent:
    def __init__(self, name: str = "lead") -> None:
        self.name, self.instruction = name, "coordinate work"
        self.config = AgentConfig(name, model="passthrough")
        self.llm = PassthroughLLM(name=name)
        self.usage_accumulator = self.llm.usage_accumulator
        self.usage_accumulator.set_context_window_size(200_000)
        self.subagent_usage_accumulator = UsageAccumulator()
        self.message_history: list[PromptMessageExtended] = []

    def clear(self, *, clear_prompts: bool = False) -> None:
        self.message_history.clear()
        self.usage_accumulator.reset()
        self.subagent_usage_accumulator.reset()

    def load_message_history(self, messages: list[PromptMessageExtended] | None) -> None:
        self.message_history = list(messages or ())

    def merge_subagent_usage_from(self, other: _PersistedAgent) -> None:
        """Exercise real UsageAccumulator.add_subagent_turn so subagent markers match production."""
        for turn in other.usage_accumulator.turns:
            self.usage_accumulator.add_subagent_turn(turn, self.subagent_usage_accumulator)


def _provider(agent: _PersistedAgent) -> object:
    agents = {agent.name: agent}
    return type(
        "_P",
        (),
        {
            "_agent": staticmethod(agents.__getitem__),
            "registered_agents": staticmethod(agents.copy),
        },
    )()


def _cost_tab(store: SessionActivityStore, cols: int = 90) -> str:
    lines = render_inspector_lines(store, cols=cols, tab="cost")
    assert all(line.cell_len <= cols for line in lines)
    return "\n".join(line.plain for line in lines)


def _row(ledger: str, label: str) -> list[str]:
    return next(line.split()[-5:] for line in ledger.splitlines() if label in line)


class _Harness:
    def __init__(self, tmp_path: Path, *, session_format: SessionVersion | None = None) -> None:
        self.tmp_path, self.home = tmp_path, tmp_path / ".fast-agent"
        self.manager = SessionManager(
            cwd=tmp_path,
            home_override=self.home,
            respect_env_override=False,
            session_format=session_format,
        )
        self.session = self.manager.create_session()
        self.lead = _PersistedAgent("lead")
        self.store = SessionActivityStore()
        self.reducer = ActivityReducer(self.store)
        self.provider = _provider(self.lead)
        self.watermarks: dict[str, ReceiptWatermark] = {}
        self._step = 0

    def next_at(self) -> datetime:
        self._step += 1
        return _BASE + timedelta(minutes=self._step)

    async def save_child_turn(
        self,
        child_session: Session,
        agent: _PersistedAgent,
        prompt: str,
        reply: str,
        attempt: TurnUsage,
    ) -> None:
        at = self.next_at()
        agent.usage_accumulator.add_turn(attempt)
        agent.message_history.extend(
            [
                Prompt.user(prompt).ensure_timestamp(at=at),
                _asst(reply, [attempt], at + timedelta(seconds=2)),
            ]
        )
        await child_session.save_history(cast("AgentProtocol", agent))

    async def run_turn(
        self,
        prompt: str,
        reply: str,
        attempts: list[TurnUsage],
        *,
        on_turn: Callable[[], None] | None = None,
    ) -> None:
        at = self.next_at()
        t0, s0 = (
            len(self.lead.usage_accumulator.turns),
            len(self.lead.subagent_usage_accumulator.turns),
        )
        self.reducer.begin_turn(prompt, agent_name="lead")
        for att in attempts:
            self.lead.usage_accumulator.add_turn(att)
        if on_turn:
            on_turn()
        self.lead.message_history.extend(
            [
                Prompt.user(prompt).ensure_timestamp(at=at),
                _asst(reply, attempts, at + timedelta(seconds=5)),
            ]
        )
        _record_turn_usage_hops(self.reducer, self.lead, agent_name="lead", start_offset=t0)
        hc = self.reducer.sync_world_from_provider(
            self.provider, "lead", session_id=self.session.session_id, session_manager=self.manager
        )
        _finalize_turn_telemetry(
            reducer=self.reducer,
            agent_after=self.lead,
            hc_children=hc,
            turns_before=t0,
            sub_turns_before=s0,
            session_manager=self.manager,
            watermarks_by_session=self.watermarks,
        )
        self.reducer.end_turn()
        await self.session.save_history(cast("AgentProtocol", self.lead))

    async def close_and_resume_ledger(self) -> str:
        sid = self.session.session_id
        self.manager.close()
        resumed_mgr = SessionManager(
            cwd=self.tmp_path,
            home_override=self.home,
            respect_env_override=False,
            session_format=self.manager.format_version,
        )
        try:
            lead = _PersistedAgent("lead")
            assert await resumed_mgr.resume_session_agents_async(
                {"lead": cast("AgentProtocol", lead)}, sid, fallback_agent_name="lead"
            )
            store = SessionActivityStore()
            ActivityReducer(store).rehydrate_from_agent(
                _provider(lead), "lead", session_manager=resumed_mgr
            )
            return _cost_tab(store)
        finally:
            resumed_mgr.close()


@pytest.mark.asyncio
async def test_main_only_multi_turn_cost_breakdown_survives_real_session_resume(
    tmp_path: Path,
) -> None:
    h = _Harness(tmp_path)
    await h.run_turn("step 1", "ok 1", [_attempt(0.12, 100, 40, 20), _attempt(0.08, 150, 60, 30)])
    await h.run_turn("step 2", "ok 2", [_attempt(0.05, 200, 100, 10)])
    live = _cost_tab(h.store)
    assert "$0.2500" in live and _row(live, "1 · lead") == ["2", "250", "100", "50", "$0.2000"]
    assert await h.close_and_resume_ledger() == live


@pytest.mark.asyncio
async def test_delegated_hc_workers_per_turn_cost_breakdown_survives_resume(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    child_mgr = SessionManager(cwd=tmp_path, home_override=h.home, respect_env_override=False)
    try:
        link = SessionChildLinkSnapshot(
            parent_session_id=h.session.session_id,
            parent_agent_name="lead",
            tool_name="hc",
            hc_terminal_id="t2",
            hc_name="review",
        )
        review_sess = child_mgr.create_hc_child_session(
            h.session.directory, h.session.session_id, link, alias_slug="review", label="review"
        )
        review = _PersistedAgent("review")
        await h.save_child_turn(review_sess, review, "r1", "lgtm1", _attempt(0.30, 200, 80, 50))
        claude = _attempt(
            0.15,
            150,
            50,
            30,
            model="claude-sonnet-4-5",
            provider=Provider.ANTHROPIC,
            schema=UsageSchema.ANTHROPIC,
        )
        NativeWorkerLedger(harness="claude", agent="lead", name="research", attempts=[claude]).save(
            h.session.directory, "research"
        )
        await h.run_turn("delegate", "t1", [_attempt(0.20, 100, 40, 20)])
        await h.save_child_turn(review_sess, review, "r2", "lgtm2", _attempt(0.25, 120, 60, 40))
        await h.run_turn("follow-up", "t2", [_attempt(0.10, 80, 20, 10)])
    finally:
        child_mgr.close()

    live = _cost_tab(h.store)
    assert "$1.0000" in live and _row(live, "2 · lead total") == ["2", "200", "80", "50", "$0.3500"]
    assert _row(live, "1 · lead total") == ["3", "450", "170", "100", "$0.6500"]
    assert await h.close_and_resume_ledger() == live


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_in_process_subagent_cost_and_session_total_survive_resume(
    tmp_path: Path, legacy: bool
) -> None:
    h = _Harness(tmp_path)
    sub_link = SessionChildLinkSnapshot(
        parent_session_id=h.session.session_id,
        parent_agent_name="lead",
        parent_tool_call_id="call_sub_1",
        tool_name="subagent",
    )
    sub_sess = h.manager.create_child_session(
        h.session, sub_link, alias_slug="helper", label="helper"
    )
    sub = _PersistedAgent("lead_subagent")
    await h.save_child_turn(sub_sess, sub, "summarize", "summary", _attempt(0.12, 300, 100, 60))
    await h.run_turn(
        "use subagent",
        "done",
        [_attempt(0.20, 100, 40, 20)],
        on_turn=lambda: h.lead.merge_subagent_usage_from(sub),
    )

    live = _cost_tab(h.store)
    assert "$0.3200" in live and _row(live, "1 · lead total") == [
        "2",
        "400",
        "140",
        "80",
        "$0.3200",
    ]
    assert _row(live, "main") == ["1", "100", "40", "20", "$0.2000"]
    assert _row(live, "subagents") == ["1", "300", "100", "60", "$0.1200"]
    if legacy:
        h.session.patch_snapshot(lambda snap: snap.metadata.extras.clear())
        resumed = await h.close_and_resume_ledger()
        assert _row(resumed, "Session · lead")[-1] == "$0.3200"
        assert "Worker totals · included in session" in resumed
        assert _row(resumed, "subagents") == _row(live, "subagents")
        assert "1 · lead total" not in resumed
    else:
        assert await h.close_and_resume_ledger() == live


@pytest.mark.asyncio
async def test_delegated_receipts_use_v8_extension_not_a_new_analysis_field(tmp_path: Path) -> None:
    h = _Harness(tmp_path, session_format=8)
    NativeWorkerLedger(
        harness="codex", agent="lead", name="review", attempts=[_attempt(0.14, 100, 20, 15)]
    ).save(h.session.directory, "review")
    await h.run_turn("delegate", "done", [_attempt(0.11, 90, 20, 50)])

    # Older v8 readers reject extra fields in analysis but preserve metadata extras.
    payload = json.loads((h.session.directory / "session.json").read_text())
    assert "turn_costs" not in payload["analysis"]
    assert await h.close_and_resume_ledger() == _cost_tab(h.store)


@pytest.mark.asyncio
async def test_reused_assistant_timestamp_does_not_reuse_a_receipt(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    worker = NativeWorkerLedger(
        harness="codex", agent="lead", name="review", attempts=[_attempt(0.14, 100, 20, 15)]
    )
    worker.save(h.session.directory, "review")
    await h.run_turn("first", "done", [_attempt(0.11, 90, 20, 50)])
    worker.attempts.append(_attempt(0.18, 140, 10, 35))
    worker.save(h.session.directory, "review")
    h._step = 0  # Simulate imported history with coarse or repeated wall-clock stamps.
    await h.run_turn("second", "done", [_attempt(0.17, 110, 40, 30)])
    assert h.lead.message_history[1].timestamp == h.lead.message_history[3].timestamp

    live = _cost_tab(h.store)
    assert _row(live, "1 · lead total")[-1] == "$0.2500"
    assert _row(live, "2 · lead total")[-1] == "$0.3500"
    assert await h.close_and_resume_ledger() == live


@pytest.mark.asyncio
async def test_identical_replies_show_worker_totals_instead_of_guessing(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    worker = NativeWorkerLedger(harness="codex", agent="lead", name="review", attempts=[])
    attempt = _attempt(0.11, 90, 20, 50)  # Same provider timestamp as well as wall time.
    for prompt in ("first", "second"):
        h._step = 0
        worker.attempts.append(_attempt(0.14, 100, 20, 15))
        worker.save(h.session.directory, "review")
        await h.run_turn(prompt, "done", [attempt.model_copy(deep=True)])

    resumed = await h.close_and_resume_ledger()
    assert _row(resumed, "Session · lead")[-1] == "$0.5000"
    assert _row(resumed, "Codex · review")[-1] == "$0.2800"
    assert "lead total" not in resumed


@pytest.mark.asyncio
@pytest.mark.parametrize("ledger", ["missing", "rewritten", "late work"])
async def test_worker_receipts_and_ledgers_contribute_once_per_worker(
    tmp_path: Path, ledger: str
) -> None:
    h = _Harness(tmp_path)
    worker = NativeWorkerLedger(
        harness="codex", agent="lead", name="review", attempts=[_attempt(0.14, 100, 20, 15)]
    )
    worker.save(h.session.directory, "review")
    await h.run_turn("first", "done", [_attempt(0.11, 90, 20, 50)])
    if ledger == "missing":
        (h.session.directory / "hc-usage" / "review.json").unlink()
    else:
        if ledger == "rewritten":
            worker.attempts[:] = [_attempt(0.01, 45, 11, 8)]
        else:
            worker.attempts.append(_attempt(0.18, 140, 10, 35))
        worker.save(h.session.directory, "review")

    # New work from a different worker must not mask the loss of the first.
    NativeWorkerLedger(
        harness="codex", agent="lead", name="build", attempts=[_attempt(0.30, 115, 10, 25)]
    ).save(h.session.directory, "build")
    resumed = await h.close_and_resume_ledger()
    expected = "$0.7300" if ledger == "late work" else "$0.5500"
    assert _row(resumed, "Session · lead")[-1] == expected
    assert _row(resumed, "1 · lead total")[-1] == "$0.2500"
    assert _row(resumed, "Codex · build")[-1] == "$0.3000"
    review = _row(resumed, "Codex · review")
    if ledger == "late work":
        assert review == ["2", "240", "30", "50", "$0.3200"]
    else:
        assert review == ["1", "100", "20", "15", "$0.1400"]


@pytest.mark.asyncio
async def test_missing_turn_does_not_assign_worker_costs_to_its_successor(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    NativeWorkerLedger(
        harness="codex", agent="lead", name="review", attempts=[_attempt(0.25, 100, 20, 10)]
    ).save(h.session.directory, "review")
    await h.run_turn("delegate", "done", [_attempt(0.10, 200, 50, 30)])
    await h.run_turn("continue", "next", [_attempt(0.05, 80, 20, 10)])
    del h.lead.message_history[:2]
    await h.session.save_history(cast("AgentProtocol", h.lead))

    resumed = await h.close_and_resume_ledger()
    assert "Worker totals · included in session" in resumed
    assert _row(resumed, "Codex · review") == ["1", "100", "20", "10", "$0.2500"]
    assert _row(resumed, "1 · lead") == ["1", "80", "20", "10", "$0.0500"]
    assert "1 · lead total" not in resumed


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="private POSIX journal")
async def test_explicit_saves_preserve_paid_attempts_once_across_resume_and_fork(
    tmp_path: Path,
) -> None:
    from fast_agent.session.journal.conversation import read_spend

    h = _Harness(tmp_path, session_format=9)
    try:
        # Two identical paid calls cannot be deduplicated by value or timestamp.
        attempt = _attempt(0.11, 90, 20, 50)
        h.lead.usage_accumulator.add_turn(attempt)
        h.lead.usage_accumulator.add_turn(attempt.model_copy(deep=True))
        h.lead.usage_accumulator.add_subagent_turn(
            _attempt(0.31, 300, 10, 20), h.lead.subagent_usage_accumulator
        )
        h.lead.message_history = [Prompt.user("go"), _asst("done", [attempt], h.next_at())]
        lead = cast("AgentProtocol", h.lead)
        await asyncio.gather(h.session.save_history(lead), h.session.save_history(lead))
        sid = h.session.session_id
        h.manager.release_session(h.session)
        resumed = await h.manager.resume_session_agents_async(
            {lead.name: lead}, sid, fallback_agent_name=lead.name
        )
        assert resumed is not None
        assert [t.cost_usd for t in h.lead.usage_accumulator.turns] == [0.11, 0.11]

        # A save after hydration is not an inference. Another paid attempt can
        # arrive without a new visible message, and must survive that same save.
        session = h.manager.current_session
        assert session is not None and session.journal is not None
        await session.save_history(lead)
        h.lead.usage_accumulator.add_turn(_attempt(0.07, 10, 0, 8))
        await session.save_history(lead)
        assert [t.cost_usd for t in read_spend(session.journal.snapshot).turns] == [
            0.11,
            0.11,
            0.07,
        ]

        fork = h.manager.fork_current_session()
        assert fork is not None and fork.journal is not None
        await fork.save_history(lead)
        assert not read_spend(fork.journal.snapshot).turns
    finally:
        h.manager.close()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="private POSIX journal")
async def test_only_the_initial_preloaded_history_can_seed_spend(tmp_path: Path) -> None:
    from fast_agent.constants import FAST_AGENT_SYNTHETIC_FINAL_CHANNEL
    from fast_agent.session.journal.conversation import read_spend

    h = _Harness(tmp_path, session_format=9)
    try:
        paid = _asst("done", [_attempt(0.21, 100, 20, 10)], h.next_at())
        synthetic = paid.model_copy(
            update={"channels": {**(paid.channels or {}), FAST_AGENT_SYNTHETIC_FINAL_CHANNEL: []}}
        )
        h.lead.message_history = [Prompt.user("go"), paid, synthetic]
        lead = cast("AgentProtocol", h.lead)
        await h.session.save_history(lead)
        h.lead.message_history = [_asst("edited", [_attempt(0.35, 120, 20, 10)], h.next_at())]
        await h.session.save_history(lead)
        assert h.session.journal is not None
        assert [t.cost_usd for t in read_spend(h.session.journal.snapshot).turns] == [0.21]
    finally:
        h.manager.close()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="private POSIX journal")
async def test_seeded_history_does_not_consume_new_paid_inferences(tmp_path: Path) -> None:
    from fast_agent.session.journal.conversation import read_spend

    h = _Harness(tmp_path, session_format=9)
    try:
        h.lead.message_history = [_asst("seed", [_attempt(0.21, 90, 20, 10)], h.next_at())]
        lead = cast("AgentProtocol", h.lead)
        await h.session.save_history(lead)
        assert not h.lead.usage_accumulator.turns
        h.lead.usage_accumulator.add_turn(_attempt(0.32, 100, 20, 10))
        await asyncio.gather(h.session.save_history(lead), h.session.save_history(lead))
        assert h.session.journal is not None
        paid = read_spend(h.session.journal.snapshot)
        assert [t.cost_usd for t in paid.turns] == [0.21, 0.32]

        # Restoring the ledger replaces the live accumulator's list. It now
        # contains the seed, so the next save must not count that prefix twice.
        paid.install(lead)
        h.lead.usage_accumulator.add_turn(_attempt(0.43, 100, 20, 10))
        await h.session.save_history(lead)
        assert [t.cost_usd for t in read_spend(h.session.journal.snapshot).turns] == [
            0.21,
            0.32,
            0.43,
        ]
    finally:
        h.manager.close()
