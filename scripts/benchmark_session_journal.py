"""Compare explicit v8 sessions with the POSIX default (v9), offline.

    uv run --frozen --offline --no-sync scripts/benchmark_session_journal.py
    uv run --frozen --offline --no-sync scripts/benchmark_session_journal.py --turns 8 --reads 2 --creates 2 --live 2
    uv run --frozen --offline --no-sync scripts/benchmark_session_journal.py --managed --turns 8 --reads 2
    uv run --no-sync python -m scripts.benchmark_session_journal --io --turns 64
    uv run --no-sync python -m scripts.benchmark_session_journal --live-memory --turns 48

All sessions, local keys and state live in a fresh private temporary directory.
No provider, credentials, external tools, helper activation or user configuration.
--io requires Linux and the repo test fixtures. It measures a warmed v9 session
using offline scripted model replies, with and without two local sandbox calls
per turn. Reports real file/directory fsync calls and /proc/self/io deltas for
the host process, not hardware writes. rchar includes the counter read itself;
wchar also counts pipes and terminal output. read_bytes/write_bytes reflect
kernel storage accounting, not filesystem metadata, journal traffic or SSD wear.
--live-memory runs only the scripted tools workload with 256 extra stable
stored keys. Samples of live Linux RSS after GC include the whole host process.
Sample collection contributes to phase totals, but not individual send times.

Chat uses two 1 KiB texts per turn. Mixed cycles through 128–1024 byte user
and 512–4096 byte assistant texts, adding an 8/16 KiB synthetic tool exchange
every fourth turn. Its store holds a stable 64 KiB string and a 4 KiB string
updated every fifth turn. Batch saves this same history every four turns.

JSON lines: timing pairs are [median, nearest-rank p95] in milliseconds; sizes
are bytes. Alternate format order, discard warmups and use fresh managers for
each create and read. Save times cover save_history(checkpoint=True). Live reads
precede clean close; read (unleased) and lease measurements follow it. Total
includes open and full hydration, not setup, round-trip checks or close. OS
caches are not flushed. File counts and sizes include the closed session cache,
not cumulative bytes written. Paths in session metadata vary with the temp root.

--managed selects only offline chat via McpAgent.send and the stock save hook.
A local PassthroughLLM echoes one 1 KiB user message each turn. The v9 report
counts journal attempts, commits and retained bytes after close, bypassing
the checkpoint cache. v8 has no journal; attempts count live model responses.
Resume times cover opening and hydrating a fresh owned session; one extra
post-resume send verifies continuation outside the measurements.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
import sys
import tempfile
from contextlib import (
    AsyncExitStack,
    ExitStack,
    asynccontextmanager,
    chdir,
    closing,
    contextmanager,
)
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.llm.internal.passthrough import PassthroughLLM
    from fast_agent.session.session_manager import Session, SessionManager
    from fast_agent.types import PromptMessageExtended


class _Agent:
    """Only the history and state surface needed by save and hydration."""

    name = "main"
    llm = usage_accumulator = aggregator = None
    shell_runtime_enabled = False

    def __init__(self, mixed: bool) -> None:
        from fast_agent.agents.agent_types import AgentConfig
        from fast_agent.ptc.store import SandboxStore

        self.config = AgentConfig(name=self.name, model=None)
        self.instruction: str | None = None
        self.message_history: list[PromptMessageExtended] = []
        self.ptc_store = SandboxStore() if mixed else None

    def clear(self, *, clear_prompts: bool = False) -> None:
        self.message_history.clear()

    def set_instruction(self, value: str) -> None:
        self.instruction = value

    def load_message_history(self, messages: list[PromptMessageExtended]) -> None:
        self.message_history = list(messages)

    def set_model(self, value: str) -> None:
        pass


@dataclass
class _Trial:
    session: Session
    agent: _Agent
    saves: list[float] = field(default_factory=list)
    cpu: list[float] = field(default_factory=list)


def _messages(n: int, mixed: bool) -> list[PromptMessageExtended]:
    from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent

    from fast_agent.mcp.prompt import Prompt
    from fast_agent.types import LlmStopReason, PromptMessageExtended

    user = (128, 256, 512, 1024)[(n - 1) % 4] if mixed else 1024
    assistant = (512, 1024, 2048, 4096)[(n - 1) % 4] if mixed else 1024
    messages = [Prompt.user(f"User message {n}: ".ljust(user, "u"))]
    if mixed and n % 4 == 0:
        key = f"call-{n}"
        call = CallToolRequest(
            params=CallToolRequestParams(name="lookup", arguments={"id": n, "field": "report"})
        )
        messages.append(
            Prompt.assistant(
                "Look up a synthetic record.",
                stop_reason=LlmStopReason.TOOL_USE,
                tool_calls={key: call},
            )
        )
        text = f"Record {n}: ".ljust(8192 if n % 8 else 16384, "r")
        result = CallToolResult(content=[TextContent(text=text)])
        messages.append(PromptMessageExtended(role="user", tool_results={key: result}))
    messages.append(
        Prompt.assistant(
            f"Assistant message {n}: ".ljust(assistant, "a"), stop_reason=LlmStopReason.END_TURN
        )
    )
    return messages


def _manager(workspace: Path, version: int) -> SessionManager:
    from fast_agent.session.session_manager import SessionManager

    manager = SessionManager(
        cwd=workspace,
        home_override=workspace / ".fast-agent",
        respect_env_override=False,
        session_format=8 if version == 8 else None,
    )
    assert manager.format_version == version
    return manager


def _order(i: int) -> tuple[int, int]:
    return (8, 9) if i % 2 == 0 else (9, 8)


def _ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1e6


def _stats(values: list[float]) -> list[float]:
    return [round(median(values), 2), round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 2)]


def _report(case: str, **metrics: object) -> None:
    if not case.startswith("warmup"):
        print(json.dumps({"case": case, **metrics}), flush=True)


async def _create(root: Path, pairs: int) -> None:
    samples: dict[int, list[float]] = {8: [], 9: []}
    for i in range(-2, pairs):
        workspace = root / f"create{i}"
        workspace.mkdir()
        for version in _order(i):
            with closing(_manager(workspace, version)) as manager:
                start = perf_counter_ns()
                session = manager.create_session()
                elapsed = _ms(start)
                if i >= 0:
                    samples[version].append(elapsed)
                await session.close_cleanly()
    _report("create", pairs=pairs, v8=_stats(samples[8]), v9=_stats(samples[9]))


async def _reads(workspace: Path, trials: dict[int, _Trial], mode: str, pairs: int) -> None:
    from fast_agent.session.hydrator import SessionHydrator
    from fast_agent.session.session_manager import Session

    samples: dict[int, list[tuple[float, float]]] = {8: [], 9: []}
    for i in range(-1, pairs):
        for version in _order(i):
            trial = trials[version]
            source = trial.agent
            agent = _Agent(source.ptc_store is not None)
            hydrator = SessionHydrator()
            with closing(_manager(workspace, version)) as manager:
                load = manager.load_session if mode == "lease" else manager.read_session
                gc.collect()
                start = perf_counter_ns()
                stored = load(trial.session.session_id)
                opened = _ms(start)
                assert stored is not None
                result = await hydrator.hydrate_session(
                    session=stored,
                    agents={agent.name: cast("AgentProtocol", agent)},
                    fallback_agent_name=agent.name,
                )
                total = _ms(start)
                if i >= 0:
                    samples[version].append((opened, total))
                assert not result.warnings and not result.missing_history_files, result
                assert agent.message_history == source.message_history
                if source.ptc_store is not None:
                    assert agent.ptc_store is not None
                    assert agent.ptc_store.to_state() == source.ptc_store.to_state()
                if isinstance(stored, Session):
                    if trial.session.journal is not None:
                        assert stored.journal is not None
                        assert stored.journal.view.sequence == trial.session.journal.view.sequence
                    await stored.close_cleanly()

    for version, values in samples.items():
        _report(
            f"{workspace.name}-{mode}-v{version}",
            pairs=pairs,
            open=_stats([opened for opened, _ in values]),
            total=_stats([total for _, total in values]),
            hydrate=_stats([total - opened for opened, total in values]),
        )


async def _finish(trial: _Trial, label: str) -> None:
    from fast_agent.session.journal import checkpoint, local

    session = trial.session
    times = trial.saves
    quarter = max(1, len(times) // 4)
    journal = {}
    if session.journal is not None:
        snapshot = session.journal.snapshot
        assert snapshot.view.sequence == 1 + len(times)
        journal = dict(
            sequence=snapshot.view.sequence,
            reachable_bytes=snapshot.retained,
            objects=len(snapshot.reachable),
        )
    _report(
        f"{label}-save-v{session.format_version}",
        messages=len(trial.agent.message_history),
        saves=len(times),
        save=_stats(times),
        cpu=_stats(trial.cpu),
        first_quarter=_stats(times[:quarter]),
        last_quarter=_stats(times[-quarter:]),
        sum_ms=round(sum(times), 1),
        **journal,
    )
    start = perf_counter_ns()
    await session.close_cleanly()
    elapsed = _ms(start)
    files = [p.stat() for p in session.directory.rglob("*") if p.is_file()]
    cache = {}
    if session.journal is not None:
        path = session.directory / checkpoint.NAME
        cache = dict(
            cached_sequence=local.recover(session.directory).cached_sequence,
            checkpoint_bytes=path.stat().st_size if path.exists() else 0,
        )
    _report(
        f"{label}-footprint-v{session.format_version}",
        close=round(elapsed, 2),
        files=len(files),
        logical=sum(f.st_size for f in files),
        allocated=sum(f.st_blocks * 512 for f in files)
        if hasattr(os.stat_result, "st_blocks")
        else None,
        **cache,
    )


async def _run(
    workspace: Path, turns: int, mixed: bool, stride: int, reads: int, live: int = 0
) -> None:
    workspace.mkdir()
    trials: dict[int, _Trial] = {}
    with ExitStack() as stack:
        for version in _order(turns + stride):
            manager = stack.enter_context(closing(_manager(workspace, version)))
            trial = _Trial(manager.create_session(), _Agent(mixed))
            if trial.agent.ptc_store is not None:
                await trial.agent.ptc_store.functions()["store"]("stable", "v" * 65536)
            trials[version] = trial
        for n in range(1, turns + 1):
            messages = _messages(n, mixed)
            for version in _order(n // stride):
                trial = trials[version]
                trial.agent.message_history.extend(messages)
                store = trial.agent.ptc_store
                if store is not None and n % 5 == 0:
                    await store.functions()["store"]("rolling", f"Output {n}: ".ljust(4096, "w"))
                if n % stride == 0 or n == turns:
                    cpu = process_time_ns()
                    start = perf_counter_ns()
                    saved = await trial.session.save_history(
                        cast("AgentProtocol", trial.agent), checkpoint=True
                    )
                    trial.saves.append(_ms(start))
                    trial.cpu.append((process_time_ns() - cpu) / 1e6)
                    assert saved
        if live:
            await _reads(workspace, trials, "live", live)
        for trial in trials.values():
            await _finish(trial, workspace.name)
    await _reads(workspace, trials, "read", reads)
    await _reads(workspace, trials, "lease", reads)


@asynccontextmanager
async def _managed_agent(
    manager: SessionManager,
) -> AsyncGenerator[tuple[McpAgent, PassthroughLLM]]:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.config import LoggerSettings, ProgrammaticToolCallingSettings, Settings
    from fast_agent.context import Context
    from fast_agent.core.direct_factory import _apply_session_history_hook
    from fast_agent.llm.internal.passthrough import PassthroughLLM

    context = Context(
        session_manager=manager,
        config=Settings(
            session_history=True,
            logger=LoggerSettings(show_chat=False),
            ptc=ProgrammaticToolCallingSettings(enabled=False),
        ),
    )
    agent = McpAgent(
        AgentConfig("main", servers=[], model="passthrough", shell=False, skills=[]),
        context=context,
    )
    try:
        llm = await agent.attach_llm(
            lambda agent, **kwargs: PassthroughLLM(agent=agent, **kwargs), model="passthrough"
        )
        assert isinstance(llm, PassthroughLLM)
        _apply_session_history_hook(agent)
        yield agent, llm
    finally:
        await agent.shutdown()


@dataclass
class _ManagedTrial:
    session: Session
    agent: McpAgent
    llm: PassthroughLLM
    sends: list[float] = field(default_factory=list)
    cpu: list[float] = field(default_factory=list)
    resumes: list[float] = field(default_factory=list)


def _chat_messages(messages: list[PromptMessageExtended]) -> list[tuple[str, str]]:
    return [(m.role, m.first_text()) for m in messages]


def _managed_cold(session: Session, agent: McpAgent, turns: int) -> dict[str, int]:
    from fast_agent.session.journal import catalog, local

    if session.journal is None:
        return {}
    snapshot = local.recover(session.directory, use_checkpoint=False)
    pinned = catalog.Pinned(snapshot, agent.name)
    assert not pinned.history.head().in_progress
    assert len(pinned.history.turns()) == len(snapshot.view.attempts) == turns
    assert [m.model_dump(mode="json") for m in pinned.messages()] == [
        m.model_dump(mode="json") for m in agent.message_history
    ]
    return {
        "attempts": len(snapshot.view.attempts),
        "commits": snapshot.manifest.depth,
        "objects": len(snapshot.reachable),
        "retained_bytes": snapshot.retained,
    }


async def _run_managed(workspace: Path, turns: int, reads: int) -> None:
    from fast_agent.session.hydrator import SessionHydrator

    workspace.mkdir()
    prompts = [f"User message {i}: ".ljust(1024, "u") for i in range(1, turns + 1)]
    expected = [(role, text) for text in prompts for role in ("user", "assistant")]
    trials: dict[int, _ManagedTrial] = {}
    async with AsyncExitStack() as stack:
        for version in _order(turns):
            manager = stack.enter_context(closing(_manager(workspace, version)))
            agent, llm = await stack.enter_async_context(_managed_agent(manager))
            trials[version] = _ManagedTrial(manager.create_session(), agent, llm)
        for n, text in enumerate(prompts):
            for version in _order(n):
                trial = trials[version]
                cpu = process_time_ns()
                start = perf_counter_ns()
                reply = await trial.agent.send(text)
                trial.sends.append(_ms(start))
                trial.cpu.append((process_time_ns() - cpu) / 1e6)
                assert reply == text
        for version, trial in trials.items():
            assert trial.llm.chat_turn() - 1 == turns
            assert _chat_messages(trial.agent.message_history) == expected
            await trial.session.close_cleanly()
            journal = {
                "attempts": trial.llm.chat_turn() - 1,
                "commits": None,
                **_managed_cold(trial.session, trial.agent, turns),
            }
            files = [p.stat() for p in trial.session.directory.rglob("*") if p.is_file()]
            quarter = max(1, turns // 4)
            _report(
                f"{workspace.name}-send-v{version}",
                turns=turns,
                messages=len(expected),
                send=_stats(trial.sends),
                cpu=_stats(trial.cpu),
                first_quarter=_stats(trial.sends[:quarter]),
                last_quarter=_stats(trial.sends[-quarter:]),
                sum_ms=round(sum(trial.sends), 1),
                files=len(files),
                logical=sum(f.st_size for f in files),
                **journal,
            )

    for i in range(-1, reads):
        for version in _order(i):
            trial = trials[version]
            with closing(_manager(workspace, version)) as manager:
                async with _managed_agent(manager) as (agent, llm):
                    gc.collect()
                    start = perf_counter_ns()
                    session = manager.load_session(trial.session.session_id)
                    assert session is not None
                    result = await SessionHydrator().hydrate_session(
                        session=session, agents={agent.name: agent}, fallback_agent_name=agent.name
                    )
                    elapsed = _ms(start)
                    if i >= 0:
                        trial.resumes.append(elapsed)
                    assert not result.warnings and not result.missing_history_files, result
                    assert _chat_messages(agent.message_history) == expected
                    assert llm.chat_turn() == 1
                    if i == reads - 1:
                        text = "Continuation after clean close"
                        assert await agent.send(text) == text
                        assert _chat_messages(agent.message_history) == [
                            *expected,
                            ("user", text),
                            ("assistant", text),
                        ]
                    await session.close_cleanly()
                    if i == reads - 1:
                        _managed_cold(session, agent, turns + 1)
    for version, trial in trials.items():
        _report(f"{workspace.name}-resume-v{version}", pairs=reads, total=_stats(trial.resumes))


def _io_counters() -> dict[str, int]:
    return {
        key: int(value)
        for line in Path("/proc/self/io").read_text().splitlines()
        for key, value in [line.split(":")]
    }


@contextmanager
def _io_phase(name: str) -> Generator[None]:
    import stat
    from threading import Lock

    fsync = os.fsync
    counts = {"file_sync": 0, "dir_sync": 0}
    lock = Lock()

    def sync(fd: int) -> None:
        kind = "dir_sync" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file_sync"
        with lock:
            counts[kind] += 1
        fsync(fd)

    before = _io_counters()
    start = perf_counter_ns()
    cpu = process_time_ns()
    with patch.object(os, "fsync", sync):
        yield
    wall_ms = _ms(start)
    cpu_ms = (process_time_ns() - cpu) / 1e6
    io = {key: value - before[key] for key, value in _io_counters().items()}
    _report(name, wall_ms=round(wall_ms, 1), cpu_ms=round(cpu_ms, 1), **counts, **io)


def _live_memory(turn: int) -> None:
    gc.collect()
    lines = Path("/proc/self/smaps_rollup").read_text().splitlines()
    rss = next(int(line.split()[1]) for line in lines if line.startswith("Rss:"))
    _report("live-memory", turn=turn, rss=rss * 1024)


async def _run_io(root: Path, turns: int, *, tools: bool, memory: bool = False) -> None:
    from fast_agent.core.direct_factory import _apply_session_history_hook
    from fast_agent.session.journal import local
    from tests.support.journal import Reply, scripted_agent

    label = "tools" if tools else "chat"
    workspace = root / label
    workspace.mkdir()
    replies: list[Reply] = ['await store("stable", "a"*65536)', None] if tools else [None]
    for i in range(turns):
        if tools:
            replies.extend([f'await store("n",{i})\nlen(await load("stable"))', 'print("x"*4096)'])
        replies.append(None)
    with closing(_manager(workspace, 9)) as manager:
        async with scripted_agent(*replies, enabled=tools) as (agent, llm):
            context = agent.context
            assert context is not None and context.config is not None
            context.session_manager = manager
            context.config.session_history = True
            context.config.logger.show_chat = context.config.logger.show_tools = False
            agent.set_session_history_persistence_enabled(True)
            _apply_session_history_hook(agent)
            session = manager.create_session()
            journal = session.journal
            assert journal is not None
            if memory:
                assert agent.ptc_store is not None
                store_key = agent.ptc_store.functions()["store"]
                for k in range(256):
                    await store_key(f"v{k}", f"entry-{k}")
            await agent.send("warm up")
            if memory:
                _live_memory(0)
            with _io_phase(f"{label}-idle"):
                await asyncio.sleep(1)
            start = journal.view.sequence
            times = []
            with _io_phase(f"{label}-active"):
                for i in range(turns):
                    t = perf_counter_ns()
                    assert await agent.send(f"Question {i}".ljust(1024, "u")) == "done"
                    times.append(_ms(t))
                    if memory and ((i + 1) % 16 == 0 or i + 1 == turns):
                        _live_memory(i + 1)
            assert llm.calls == len(replies)
            if tools:
                store = agent.ptc_store
                assert store is not None
                load = store.functions()["load"]
                assert await load("stable") == "a" * 65536
                assert await load("n") == turns - 1
            _report(
                label,
                turns=turns,
                commits=journal.view.sequence - start,
                send=_stats(times),
                retained=journal.snapshot.retained,
            )
            with _io_phase(f"{label}-close"):
                await session.close_cleanly()
            with _io_phase(f"{label}-recover"):
                warm = local.recover(session.directory)
            with _io_phase(f"{label}-uncached"):
                cold = local.recover(session.directory, use_checkpoint=False)
            assert warm == cold == journal.snapshot
            assert len(warm.view.attempts) == llm.calls


async def _benchmark(root: Path, args: argparse.Namespace) -> None:
    _report("setup", python=sys.version, **vars(args))
    if args.live_memory:
        await _run_io(root, args.turns, tools=True, memory=True)
        return
    if args.io:
        for tools in (False, True):
            await _run_io(root, args.turns, tools=tools)
        return
    if args.managed:
        await _run_managed(root / "warmup-managed", 8, 1)
        await _run_managed(root / "managed", args.turns, args.reads)
        return
    await _create(root, args.creates)
    await _run(root / "warmup", 8, True, 1, 1)
    await _run(root / "chat", args.turns, False, 1, args.reads)
    await _run(root / "mixed", args.turns, True, 1, args.reads, args.live)
    await _run(root / "batch", args.turns, True, 4, args.reads)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live-memory", action="store_true", help="measure live v9 tools RSS")
    modes.add_argument("--io", action="store_true", help="profile v9 process I/O on Linux")
    modes.add_argument(
        "--managed", action="store_true", help="benchmark only real offline agent chat"
    )
    parser.add_argument("--turns", type=int, default=200, help="turns per history (200)")
    parser.add_argument("--reads", type=int, default=24, help="pairs per post-close read mode (24)")
    parser.add_argument("--creates", type=int, default=32, help="creation pairs (32)")
    parser.add_argument("--live", type=int, default=20, help="mixed live read pairs (20; 0 skips)")
    args = parser.parse_args()
    if args.live_memory and not Path("/proc/self/smaps_rollup").is_file():
        parser.error("--live-memory needs Linux /proc/self/smaps_rollup")
    if (args.io or args.live_memory) and not Path("/proc/self/io").is_file():
        parser.error("--io needs Linux process I/O accounting")
    if os.name != "posix" or not __debug__:
        parser.error("use a POSIX system with Python assertions enabled")
    if min(args.turns, args.reads, args.creates) < 1 or args.live < 0:
        parser.error("turns, reads and creates must be positive; live must be nonnegative")

    # Isolate before importing fast_agent. tempfile already cached its original directory.
    with tempfile.TemporaryDirectory(prefix="session-bench-") as tmp:
        root = Path(tmp).resolve()
        env = {
            "PATH": os.defpath,
            "GIT_CEILING_DIRECTORIES": str(root),
            "GIT_CONFIG_NOSYSTEM": "1",
            "FAST_AGENT_HOME": str(root / "home" / ".fast-agent"),
            "FAST_AGENT_DISABLE_PROGRAM_STATUS": "1",
        }
        for key in (
            "HOME",
            "TMPDIR",
            "XDG_STATE_HOME",
            "XDG_CACHE_HOME",
            "XDG_DATA_HOME",
            "XDG_CONFIG_HOME",
            "XDG_RUNTIME_DIR",
        ):
            directory = root / key.lower()
            directory.mkdir(mode=0o700)
            env[key] = str(directory)
        with (
            chdir(root),
            patch.dict(os.environ, env, clear=True),
            patch.object(tempfile, "tempdir", env["TMPDIR"]),
            patch.object(sys, "dont_write_bytecode", True),
        ):
            asyncio.run(_benchmark(root, args))


if __name__ == "__main__":
    main()
