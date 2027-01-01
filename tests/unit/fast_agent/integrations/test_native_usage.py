"""Passive CLI metering: identity first, then append-only usage, never prompt matching."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.integrations import hc_usage
from fast_agent.integrations.harnesses import (
    HARNESSES,
    Harness,
    claude,
    codex,
    discover_usage,
    identify_harness,
)
from fast_agent.llm.pricing import price_turn_usage
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.turn_summary import ReceiptWatermark, build_turn_summary
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.subagent_runs import collect_hc_child_ledger_snapshots

if TYPE_CHECKING:
    from pathlib import Path

SID = "019424b8-be98-7100-a52f-0e7ad752ef54"
CREATED = 1767225600000
BEFORE = "2025-12-31T23:59:59.000Z"
AFTER = "2026-01-01T00:00:01.000Z"


def _pointer(root: Path, pointer_pid: int = 123, **overrides: Any) -> Path:
    pointer = root / "sessions" / f"{pointer_pid}.json"
    pointer.parent.mkdir(exist_ok=True)
    fields = dict(pid=pointer_pid, sessionId=SID, startedAt=CREATED, cwd="/work/a.b")
    pointer.write_text(json.dumps(fields | overrides))
    return pointer


def _assistant(request: str, **overrides: Any) -> dict[str, Any]:
    return {
        "type": "assistant",
        "timestamp": AFTER,
        "sessionId": SID,
        "requestId": request,
        "message": {
            "model": "claude-haiku-5-5",
            "content": "PRIVATE",
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 20,
                "cache_creation_input_tokens": 30,
                "cache_creation": {"ephemeral_1h_input_tokens": 30, "ephemeral_5m_input_tokens": 0},
                "output_tokens": 7,
            },
        },
        **overrides,
    }


def _append(path: Path, *records: object) -> None:
    with path.open("a") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")


def test_claude_keeps_exact_id_after_process_exit_and_tails_complete_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(claude, "sys", SimpleNamespace(platform="darwin"))
    pointer = _pointer(tmp_path, procStart="not-linux-ticks")
    reader = discover_usage("claude", 123, CREATED)
    assert reader and reader.identified and reader.read_new() == []
    pointer.unlink()  # print mode has already exited by the time the transcript is flushed
    path = tmp_path / "projects" / "shortened-slug" / f"{SID}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"bad JSON\n")
    _append(
        path,
        _assistant("old", timestamp=BEFORE),
        _assistant("a", isSidechain=True),
        _assistant("x", sessionId="another"),
        _assistant("a"),
        _assistant("a"),
    )
    with path.open("a") as stream:
        stream.write(json.dumps(_assistant("b")))
    [call] = reader.read_new()
    assert (call.prompt.total, call.prompt.cache_read, call.prompt.cache_write) == (60, 20, 30)
    assert call.completion.total == 7
    assert price_turn_usage(call).is_approx
    assert reader.read_new() == []
    with path.open("a") as stream:
        stream.write("\n")
    assert len(reader.read_new()) == 1
    assert reader.read_new() == []


@pytest.mark.parametrize(
    "fields", [{"pid": 124}, {"startedAt": CREATED - 1}, {"sessionId": "../out"}]
)
def test_claude_rejects_mismatched_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any]
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    _pointer(tmp_path, **fields)
    assert discover_usage("claude", 123, CREATED) is None


def _rollout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "Codex home"
    monkeypatch.setenv("CODEX_HOME", str(root))
    path = root / "sessions" / "2026/01/01" / f"rollout-2026-01-01T00-00-01-{SID}.jsonl"
    path.parent.mkdir(parents=True)
    path.touch()
    return path


def test_darwin_lsof_accepts_one_open_rollout_or_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _rollout(tmp_path, monkeypatch)
    monkeypatch.setattr(codex, "sys", SimpleNamespace(platform="darwin"))
    one = b"p123\x00\nn/tmp/not-a-session\x00\nn" + os.fsencode(path) + b"\x00\n"
    data = one

    def lsof(cmd: list[str], **kwargs: Any) -> bytes:
        assert cmd[0] == "/usr/sbin/lsof" and cmd[cmd.index("-p") + 1] == "123"
        assert kwargs["timeout"] > 0
        return data

    monkeypatch.setattr(subprocess, "check_output", lsof)
    reader = discover_usage("codex", 123, CREATED)
    assert isinstance(reader, codex.CodexUsage) and reader.path == path and not reader.identified
    other = path.with_name(path.name.replace(SID, "419424b8-be98-7100-a52f-0e7ad752ef54"))
    other.touch()
    data += b"n" + os.fsencode(other) + b"\x00\n"
    assert discover_usage("codex", 123, CREATED) is None
    data = one.replace(b"p123", b"p999")
    assert discover_usage("codex", 123, CREATED) is None

    def denied(*args: Any, **kwargs: Any) -> bytes:
        raise PermissionError

    monkeypatch.setattr(subprocess, "check_output", denied)
    assert discover_usage("codex", 123, CREATED) is None


@pytest.mark.skipif(sys.platform != "linux", reason="requires procfs")
def test_linux_codex_uses_only_open_descriptors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _rollout(tmp_path, monkeypatch)
    with path.open("a"):
        reader = discover_usage("codex", os.getpid(), CREATED)
        assert isinstance(reader, codex.CodexUsage) and reader.path == path
    assert discover_usage("codex", os.getpid(), CREATED) is None


def _event(total: int, timestamp: str = AFTER) -> dict[str, Any]:
    return {
        "type": "event_msg",
        "timestamp": timestamp,
        "payload": {
            "type": "token_count",
            "info": {
                "total_token_usage": {"total_tokens": total},
                "last_token_usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 60,
                    "output_tokens": 10,
                    "reasoning_output_tokens": 4,
                },
            },
        },
    }


def test_codex_confirms_session_and_does_not_rebill_history_or_rate_updates(tmp_path: Path) -> None:
    path = tmp_path / "rollout.jsonl"
    reader = codex.CodexUsage(path, SID, CREATED)
    context = {"type": "turn_context", "payload": {"model": "gpt-6.2-astra"}, "timestamp": AFTER}
    _append(
        path,
        {"type": "session_meta", "payload": {"id": "wrong", "source": "cli"}},
        context,
        _event(110),
    )
    assert not reader.read_new() and not reader.identified
    _append(
        path,
        {"type": "session_meta", "payload": {"id": SID, "source": "cli"}},
        _event(220, BEFORE),
        context,
        _event(220),
        _event(330),
        _event(330),
    )
    [call] = reader.read_new()
    assert reader.identified
    assert (
        call.prompt.total,
        call.prompt.cache_read,
        call.completion.total,
        call.completion.reasoning,
    ) == (100, 60, 10, 4)
    assert price_turn_usage(call).is_approx
    _append(path, _event(330), {**context, "payload": {"model": "not-in-catalog"}}, _event(440))
    [later] = reader.read_new()
    assert later.model == "not-in-catalog" and price_turn_usage(later).status == "unpriced"


@pytest.fixture
def hc_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SessionManager:
    if os.name != "posix":
        pytest.skip("local CLI metering")
    monkeypatch.setenv("HC_TERMINAL_ID", "t1")
    monkeypatch.setenv("HC_TERMINAL_SOCKET", "test.sock")
    monkeypatch.delenv("FAST_AGENT_DISABLE_NATIVE_USAGE", raising=False)
    return SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )


def test_recognizing_an_executable_does_not_require_a_usage_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(HARNESSES, "demo", Harness("Demo", aliases=("demo-cli",)))
    assert identify_harness("/opt/bin/demo-cli") == "demo"
    assert identify_harness("demo") == "demo"
    assert identify_harness("demo-helper") is None
    assert identify_harness("sh -c demo") is None
    assert discover_usage("demo", 123, CREATED) is None
    assert discover_usage("unknown", 123, CREATED) is None


@pytest.mark.asyncio
async def test_new_harness_can_meter_without_jsonl_or_changes_to_accounting(
    hc_manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = hc_manager.create_session()
    created = time.time_ns() // 1_000_000 + 1000
    published = asyncio.Event()
    observed = []

    class Meter:
        session_id = "meter-session"
        identified = True

        def __init__(self, pid: int, created_ms: int) -> None:
            observed.append((pid, created_ms))
            self.pending = [
                TurnUsage(
                    provider=Provider.OPENAI,
                    usage_schema=UsageSchema.OPENAI_CHAT,
                    model="demo-provider",
                    cost_usd=0.15,
                    prompt=PromptTokenUsage(total=12),
                    completion=CompletionTokenUsage(total=3),
                )
            ]

        def read_new(self) -> list[TurnUsage]:
            calls, self.pending = self.pending, []
            return calls

    monkeypatch.setitem(HARNESSES, "demo", Harness("Demo", aliases=("demo-cli",), usage=Meter))

    async def events(*args: Any):
        yield (
            "created",
            "t2",
            dict(parent="t1", argv=["/bin/demo-cli"], pid=123, created_ms=created, name="review"),
        )
        await published.wait()
        yield "finished", "t2", {}

    monkeypatch.setattr(hc_usage, "child_events", events)
    await asyncio.wait_for(
        hc_usage.monitor_native_usage(
            lambda: (session.directory, "lead"),
            published.set,
            running=hc_manager.running_native_workers,
        ),
        timeout=3,
    )
    assert observed == [(123, created)]
    # The saved key outlives both the executable and the adapter.
    monkeypatch.delitem(HARNESSES, "demo")
    children = collect_hc_child_ledger_snapshots(hc_manager, parent_agent_name="lead")
    [entry] = build_turn_summary(hc_children=children).delegated
    assert (entry.harness, entry.name, entry.calls, entry.cost_usd) == ("demo", "review", 1, 0.15)


@pytest.fixture
def claude_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    path = tmp_path / "projects" / "-work-a-b" / f"{SID}.jsonl"
    path.parent.mkdir(parents=True)
    return path


def _launch(root: Path, pid: int = 123) -> dict[str, Any]:
    created = time.time_ns() // 1_000_000 + 1000
    _pointer(root, pid, startedAt=created)
    return dict(parent="t1", argv=["/opt/bin/claude", "PRIVATE"], pid=pid, created_ms=created)


def _call(request: str) -> dict[str, Any]:
    return _assistant(
        request, timestamp=datetime.fromtimestamp(time.time() + 2, tz=UTC).isoformat()
    )


@pytest.mark.parametrize("shell_exec", [False, True])
@pytest.mark.asyncio
async def test_monitor_attributes_only_direct_launch_and_only_new_calls_per_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shell_exec: bool,
    hc_manager: SessionManager,
    claude_log: Path,
) -> None:
    manager = hc_manager
    session = manager.create_session()
    _append(claude_log, _call("first"))
    changed = asyncio.Event()
    watermark = ReceiptWatermark()

    def summarize():
        children = collect_hc_child_ledger_snapshots(manager, parent_agent_name="lead")
        return build_turn_summary(hc_children=children, watermark=watermark)

    agent = "lead"

    async def events(*args: Any):
        nonlocal agent
        launch = dict(_launch(tmp_path), name="review")
        yield "created", "t2", dict(launch, argv=["python", "claude"])
        yield "foreground", "t2", {"pid": 125, "name": "claude"}
        yield "created", "remote/t3", launch
        yield "created", "t4", dict(launch, parent="t2")
        yield "created", "t5", dict(launch, created_ms=0)
        yield "created", "t6", dict(launch, labels={"role": "service"})
        yield "created", "t7", dict(launch, argv=["sh", "-c", "PRIVATE"]) if shell_exec else launch
        agent = "other"  # The user can switch before the shell execs the CLI.
        yield "foreground", "t7", {"pid": 123, "name": "claude"}
        await changed.wait()
        yield "turn", "t7", {}
        await finished.wait()
        yield "finished", "t7", {}

    finished = asyncio.Event()
    monkeypatch.setattr(hc_usage, "child_events", events)
    async with asyncio.TaskGroup() as group:
        group.create_task(
            hc_usage.monitor_native_usage(
                lambda: (session.directory, agent),
                changed.set,
                running=manager.running_native_workers,
            )
        )
        await asyncio.wait_for(changed.wait(), timeout=3)
        first = summarize()
        _append(claude_log, _call("second"))
        finished.set()
    [entry] = first.delegated
    assert (entry.name, entry.harness, entry.calls) == ("review", "claude", 1)
    assert first.turn_cost.is_approx
    second = summarize()
    assert second.turn_cost.total_calls == 1 and second.session_cost.total_calls == 2
    assert not summarize().delegated
    assert not collect_hc_child_ledger_snapshots(manager, parent_agent_name="other")
    [file] = (session.directory / "hc-usage").glob("*.json")
    assert "PRIVATE" not in file.read_text()
    file.write_text("{")
    assert not summarize().delegated


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["cancel", "socket_error", "eof"])
async def test_monitor_drains_unannounced_calls_on_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hc_manager: SessionManager,
    claude_log: Path,
    stop: str,
) -> None:
    session = hc_manager.create_session()
    published = asyncio.Event()
    disconnect = asyncio.Event()

    async def events(*args: Any):
        yield "created", "t2", _launch(tmp_path)
        await disconnect.wait()
        if stop == "socket_error":
            raise ConnectionResetError

    monkeypatch.setattr(hc_usage, "child_events", events)
    monitor = asyncio.create_task(
        hc_usage.monitor_native_usage(
            lambda: (session.directory, "lead"),
            published.set,
            running=hc_manager.running_native_workers,
        )
    )
    async with asyncio.timeout(3):
        await published.wait()
        [live] = collect_hc_child_ledger_snapshots(hc_manager)
        assert live.running and not live.attempts
        watermark = ReceiptWatermark()
        assert build_turn_summary(hc_children=[live], watermark=watermark).cost_accruing
        # The CLI flushed its usage but hc has not sent a status/turn event yet.
        _append(claude_log, _call("last"))
        if stop == "cancel":
            monitor.cancel()
            with pytest.raises(asyncio.CancelledError):
                await monitor
        else:
            disconnect.set()
            await monitor

    [final] = collect_hc_child_ledger_snapshots(hc_manager)
    assert not final.running
    assert build_turn_summary(hc_children=[final], watermark=watermark).turn_cost.total_calls == 1
    assert not build_turn_summary(hc_children=[final], watermark=watermark).delegated


@pytest.mark.asyncio
async def test_idle_interactive_worker_only_accrues_when_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hc_manager: SessionManager,
    claude_log: Path,
) -> None:
    session = hc_manager.create_session()
    changed = asyncio.Event()
    summaries = []
    watermark = ReceiptWatermark()

    async def events(*args: Any):
        _append(claude_log, _call("first"))
        yield "created", "t2", _launch(tmp_path)
        for state in ("idle", "working", "done"):
            await changed.wait()
            changed.clear()
            summaries.append(
                build_turn_summary(
                    hc_children=collect_hc_child_ledger_snapshots(hc_manager), watermark=watermark
                )
            )
            yield "status", "t2", {"status": {"state": state}}
        await changed.wait()
        yield "finished", "t2", {}

    monkeypatch.setattr(hc_usage, "child_events", events)
    async with asyncio.timeout(4):
        await hc_usage.monitor_native_usage(
            lambda: (session.directory, "lead"),
            changed.set,
            running=hc_manager.running_native_workers,
        )
    first, idle, working = summaries
    assert first.cost_accruing and first.turn_cost.total_calls == 1
    assert not idle.cost_accruing and not idle.delegated
    assert working.cost_accruing and working.delegated[0].calls == 0
    assert working.session_cost.total_calls == 1


@pytest.mark.asyncio
async def test_shutdown_does_not_wait_indefinitely_for_an_unresponsive_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hc_manager: SessionManager,
    claude_log: Path,
) -> None:
    import threading

    session = hc_manager.create_session()
    published = asyncio.Event()
    release = threading.Event()
    reading = threading.Event()

    def read_new(reader):
        if published.is_set():
            reading.set()
            release.wait(timeout=5)
        return []

    async def events(*args: Any):
        yield "created", "t2", _launch(tmp_path)
        await published.wait()

    monkeypatch.setattr(claude.ClaudeUsage, "read_new", read_new)
    monkeypatch.setattr(hc_usage, "child_events", events)
    monkeypatch.setattr(hc_usage, "_DRAIN_TIMEOUT", 0.1)
    try:
        async with asyncio.timeout(2):
            await hc_usage.monitor_native_usage(
                lambda: (session.directory, "lead"),
                published.set,
                running=hc_manager.running_native_workers,
            )
        assert reading.is_set()
        [worker] = collect_hc_child_ledger_snapshots(hc_manager)
        assert not worker.running
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("other_agent", [False, True])
async def test_overlapping_resumes_share_one_meter_only_within_one_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hc_manager: SessionManager,
    claude_log: Path,
    other_agent: bool,
) -> None:
    session = hc_manager.create_session()
    agent = "lead"
    published = asyncio.Event()

    async def events(*args: Any):
        nonlocal agent
        _append(claude_log, _call("first"))
        yield "created", "t2", _launch(tmp_path)
        await published.wait()
        published.clear()
        if other_agent:
            agent = "other"
        yield "created", "t3", _launch(tmp_path, 456)
        _append(claude_log, _call("shared"))
        await published.wait()
        published.clear()
        # Closing the original terminal must not stop an overlapping resume.
        yield "finished", "t2", {}
        _append(claude_log, _call("last"))
        yield "turn", "t3", {"state": "done"}
        if not other_agent:
            await published.wait()
        yield "finished", "t3", {}

    monkeypatch.setattr(hc_usage, "child_events", events)
    async with asyncio.timeout(4):
        await hc_usage.monitor_native_usage(
            lambda: (session.directory, agent),
            published.set,
            running=hc_manager.running_native_workers,
        )
    [worker] = collect_hc_child_ledger_snapshots(hc_manager)
    assert not worker.running
    assert not collect_hc_child_ledger_snapshots(hc_manager, parent_agent_name="other")
    expected = 1 if other_agent else 3
    summary = build_turn_summary(hc_children=[worker])
    assert summary.turn_cost.total_calls == summary.session_cost.total_calls == expected
    [file] = (session.directory / "hc-usage").glob("*.json")
    assert SID not in file.read_text()


@pytest.mark.asyncio
async def test_sequential_resume_during_final_read_keeps_owners_and_time_windows_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hc_manager: SessionManager, claude_log: Path
) -> None:
    session = hc_manager.create_session()
    agent = "lead"
    ready = asyncio.Event()
    resumed = asyncio.Event()

    def updated() -> None:
        ready.set()
        if collect_hc_child_ledger_snapshots(hc_manager, parent_agent_name="other"):
            resumed.set()

    async def events(*args: Any):
        nonlocal agent
        first = _launch(tmp_path)
        start = first["created_ms"]

        def write(offset: int) -> None:
            stamp = datetime.fromtimestamp((start + offset) / 1000, tz=UTC).isoformat()
            _append(claude_log, _assistant(str(offset), timestamp=stamp))

        yield "created", "t2", first
        write(10)
        await ready.wait()
        yield "status", "t2", {"status": {"state": "idle"}}
        await asyncio.sleep(0)  # Let the first reader start waiting for the CLI flush.
        write(20)
        yield "finished", "t2", {"finished_ms": start + 30}
        agent = "other"
        _pointer(tmp_path, 456, startedAt=start + 40)
        yield "created", "t3", dict(first, pid=456, created_ms=start + 40)
        write(50)
        await resumed.wait()
        yield "finished", "t3", {"finished_ms": start + 60}

    monkeypatch.setattr(hc_usage, "child_events", events)
    async with asyncio.timeout(3):
        await hc_usage.monitor_native_usage(
            lambda: (session.directory, agent), updated, running=hc_manager.running_native_workers
        )
    [first] = collect_hc_child_ledger_snapshots(hc_manager, parent_agent_name="lead")
    [second] = collect_hc_child_ledger_snapshots(hc_manager, parent_agent_name="other")
    assert (first.display_name, len(first.attempts)) == ("t2", 2)
    assert (second.display_name, len(second.attempts)) == ("t3", 1)
