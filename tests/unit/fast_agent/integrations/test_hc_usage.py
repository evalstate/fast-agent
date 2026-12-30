"""Native harness callbacks through the same watermark and receipt as Live F4."""

from __future__ import annotations

import io
import json
import sys
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from fast_agent.integrations import hc_usage
from fast_agent.llm.turn_summary import ReceiptWatermark, build_turn_summary
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.subagent_runs import collect_hc_child_ledger_snapshots
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_inspector_lines

if TYPE_CHECKING:
    from pathlib import Path


def _start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: str
) -> tuple[SessionManager, Path]:
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path, respect_env_override=False)
    session = manager.create_session()
    dest = session.directory / "hc-usage"
    dest.mkdir()
    ledger = dest / "worker.jsonl"
    ledger.write_text(
        json.dumps(dict(harness=harness, agent="main", name="tester", terminal="t5")) + "\n"
    )
    monkeypatch.setenv("HC_TERMINAL_ID", "t5")
    monkeypatch.setenv("FAST_AGENT_HC_LEDGER", str(ledger))
    return manager, ledger


def test_claude_stop_selects_prompt_and_deduplicates_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, ledger = _start(tmp_path, monkeypatch, "claude")
    sid, prompt = str(uuid4()), str(uuid4())
    path = tmp_path / f"{sid}.jsonl"
    block = {
        "type": "assistant",
        "requestId": "request",
        "message": {
            "model": "claude-haiku-5-5",
            "content": "private output",
            "usage": {
                "input_tokens": 2,
                "cache_creation_input_tokens": 607,
                "cache_read_input_tokens": 3241,
                "output_tokens": 7,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 0,
                    "ephemeral_1h_input_tokens": 607,
                },
            },
        },
    }
    rows = [
        {"type": "user", "promptId": str(uuid4())},
        dict(block, requestId="old"),
        {"type": "user", "promptId": prompt},
        block,
        block,
        dict(block, requestId="other", isSidechain=True),
    ]
    path.write_text("".join(json.dumps(dict(row, sessionId=sid)) + "\n" for row in rows))
    event = {
        "hook_event_name": "Stop",
        "transcript_path": str(path),
        "prompt_id": prompt,
        "session_id": sid,
    }
    for _ in range(2):
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(event)))
        hc_usage._record()
    assert "private output" not in ledger.read_text()
    assert str(path) not in ledger.read_text()
    assert not collect_hc_child_ledger_snapshots(manager, parent_agent_name="other")
    [worker] = collect_hc_child_ledger_snapshots(manager, parent_agent_name="main")
    [request] = worker.attempts
    assert (request.prompt.total, request.prompt.cache_read, request.prompt.cache_write) == (
        3850,
        3241,
        607,
    )
    assert request.completion.total == 7
    assert worker.harness == "claude"
    receipt = build_turn_summary(hc_children=[worker])
    assert receipt.turn_cost.is_approx
    assert receipt.delegated[0].calls == 1


def test_codex_notify_counts_only_new_calls_per_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, ledger = _start(tmp_path, monkeypatch, "codex")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    sid = str(uuid4())
    folder = tmp_path / "sessions/2026/01/02"
    folder.mkdir(parents=True)
    rollout = folder / f"rollout-date-{sid}.jsonl"
    rollout.write_text(json.dumps({"type": "session_meta", "payload": {"id": sid}}) + "\n")
    wm = ReceiptWatermark()
    total = 0
    for calls in (1, 2):
        turn = str(uuid4())
        rows = [{"type": "turn_context", "payload": {"turn_id": turn, "model": "gpt-6.2-astra"}}]
        for _ in range(calls):
            total += 105
            info = {
                "total_token_usage": {"total_tokens": total},
                "last_token_usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 75,
                    "output_tokens": 5,
                    "reasoning_output_tokens": 3,
                },
            }
            event = {"type": "event_msg", "payload": {"type": "token_count", "info": info}}
            rows.extend([event, event])
        rows.append({"type": "event_msg", "payload": {"type": "task_complete", "turn_id": turn}})
        with rollout.open("a") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
        notify = {"thread-id": sid, "turn-id": turn, "input-messages": ["private prompt"]}
        monkeypatch.setattr(sys, "argv", ["hook", "--record", json.dumps(notify)])
        hc_usage._record()
        children = collect_hc_child_ledger_snapshots(manager)
        summary = build_turn_summary(hc_children=children, watermark=wm)
        [item] = summary.delegated
        assert item.harness == "codex"
        assert (item.calls, item.input_tokens, item.cached_input_tokens, item.output_tokens) == (
            calls,
            100 * calls,
            75 * calls,
            5 * calls,
        )
        assert summary.total_input_tokens + summary.total_output_tokens == total
        assert not build_turn_summary(hc_children=children, watermark=wm).delegated
    assert "private prompt" not in ledger.read_text()


@pytest.mark.parametrize(
    ("harness", "label"), [("claude", "Claude"), ("codex", "Codex"), (None, "hc:claude")]
)
def test_inspector_only_tints_recognized_harnesses(harness, label):
    from fast_agent.session.subagent_runs import HcChildLedgerSnapshot

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("job")
    worker = HcChildLedgerSnapshot("w", "claude", True, (), harness=harness)
    reducer.set_pending_turn_summary(build_turn_summary(hc_children=[worker]))
    reducer.end_turn()
    for no_color in (False, True):
        lines = render_inspector_lines(store, cols=80, tab="cost", no_color=no_color)
        line = next(line for line in lines if label in line.plain)
        colored = [s for s in line.spans if getattr(s.style, "color", None)]
        if no_color or not harness:
            assert not colored
        else:
            assert [line.plain[s.start : s.end] for s in colored] == [label]
