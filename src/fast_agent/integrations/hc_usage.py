"""Best-effort usage collection for direct, local Herdr CLI workers in Live."""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fast_agent.integrations.harnesses import HARNESSES, discover_usage, identify_harness
from fast_agent.integrations.herdr_terminals import child_events
from fast_agent.session.subagent_runs import NativeWorkerLedger
from fast_agent.utils.env import is_truthy_env_value

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fast_agent.integrations.harnesses import UsageReader


_DRAIN_TIMEOUT = 1.0
type _Owner = tuple[Path, str]


@dataclass(slots=True)
class _Worker:
    pid: int
    created_ms: int
    name: str
    owner: _Owner
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    busy: bool = True
    finished: bool = False
    before_ms: int | None = None

    def update(self, data: dict[str, object]) -> None:
        status = data.get("status")
        state = status.get("state") if isinstance(status, dict) else data.get("state")
        if state in ("working", "blocked"):
            self.busy = True
        elif state in ("idle", "done", "error"):
            self.busy = False
        self.changed.set()

    def finish(self, finished_ms: object = None) -> None:
        self.finished = True
        if type(finished_ms) is int and self.created_ms <= finished_ms < 2**64:
            self.before_ms = finished_ms + 1  # hc timestamps are millisecond buckets.
        self.busy = False
        self.changed.set()

    async def _discover(self, harness: str) -> UsageReader | None:
        # The PID metadata can appear a second after launch and disappear
        # on exit. Retry briefly at startup and when an idle CLI starts work.
        while not self.finished:
            self.changed.clear()
            deadline = time.monotonic() + 4
            while not self.finished and time.monotonic() < deadline:
                reader = await asyncio.to_thread(discover_usage, harness, self.pid, self.created_ms)
                if reader is not None:
                    return reader
                await asyncio.sleep(0.15)
            await self.changed.wait()
        return None

    async def follow(
        self,
        harness: str,
        sources: dict[tuple[str, str], list[_Worker]],
        running: set[str],
        refresh: Callable[[], None],
    ) -> None:
        reader = await self._discover(harness)
        if reader is None:
            return

        # Overlapping resumes tail the same calls. Route all their wakeups to
        # one reader until the last terminal exits, not just the first one.
        source = (harness, reader.session_id)
        if previous := sources.get(source):
            if any(not w.finished for w in previous):
                self.changed = previous[0].changed
                previous.append(self)
                self.changed.set()
                return
            # A sequential resume can start during the previous final read.
            # Give it its own owner and exclude its records from that read.
            for worker in previous:
                worker.before_ms = min(worker.before_ms or self.created_ms, self.created_ms)

        peers = sources[source] = [self]
        directory, agent = self.owner
        ledger = NativeWorkerLedger(harness=harness, agent=agent, name=self.name)
        # Use the launch identity, not an adapter-supplied filename or session ID.
        key = f"{harness}-{self.created_ms}-{self.pid}"
        published = False
        try:
            while True:
                self.changed.clear()
                # Status changes can slightly precede the CLI's JSONL flush.
                if not all(w.finished for w in peers):
                    await asyncio.sleep(0.2)
                final = all(w.finished for w in peers)
                try:
                    calls = await asyncio.to_thread(reader.read_new)
                except Exception:
                    # A missing log or failed adapter must not cancel the other readers.
                    calls = []
                if calls and all(w.before_ms is not None for w in peers):
                    cutoff = max(w.before_ms or 0 for w in peers) / 1000
                    calls = [c for c in calls if c.timestamp is None or c.timestamp < cutoff]
                # A shared transcript cannot tell us which agent made a call.
                # Keep earlier receipts, but never guess across owners.
                ambiguous = any(w.owner != self.owner for w in peers)
                busy = reader.identified and not ambiguous and any(w.busy for w in peers)
                changed = busy != (key in running)
                if busy:
                    running.add(key)
                else:
                    running.discard(key)
                if reader.identified and not ambiguous and (calls or not published):
                    ledger.attempts.extend(calls)
                    try:
                        await asyncio.to_thread(ledger.save, directory, key)
                    except OSError:
                        published = False
                    else:
                        published = True
                        changed = True
                if changed and published:
                    refresh()
                if final:
                    return
                await self.changed.wait()
        finally:
            running.discard(key)
            if sources.get(source) is peers:
                del sources[source]


def _worker(
    caller: str,
    address: str,
    data: dict[str, object],
    since: int,
    owner: Callable[[], _Owner | None],
) -> _Worker | None:
    if not address or "/" in address or data.get("parent") != caller:
        return None
    labels = data.get("labels")
    if isinstance(labels, dict) and labels.get("role") == "service":
        return None
    pid, created = data.get("pid"), data.get("created_ms")
    if (
        type(pid) is not int
        or not 0 < pid < 2**31
        or type(created) is not int
        or not since <= created < 2**64
    ):
        return None
    name = data.get("name")
    scope = owner()
    if scope is None:
        return None
    worker = _Worker(pid, created, name[:128] if isinstance(name, str) and name else address, scope)
    worker.update(data)
    return worker


async def monitor_native_usage(
    owner: Callable[[], _Owner | None],
    refresh: Callable[[], None],
    *,
    running: set[str],
) -> None:
    """Bind each launch to its parent once. Never adopt old sessions on startup."""
    caller = os.getenv("HC_TERMINAL_ID")
    socket = os.getenv("HC_TERMINAL_SOCKET")
    if (
        not caller
        or not socket
        or os.name != "posix"
        or is_truthy_env_value(os.getenv("FAST_AGENT_DISABLE_NATIVE_USAGE"))
    ):
        return
    workers: dict[str, _Worker] = {}
    pending: dict[str, _Worker] = {}
    sources: dict[tuple[str, str], list[_Worker]] = {}
    followers: set[asyncio.Task[None]] = set()
    since = time.time_ns() // 1_000_000
    try:
        async with asyncio.TaskGroup() as tasks:
            try:
                async for kind, address, data in child_events(caller, socket):
                    if kind == "created" and address not in workers:
                        worker = _worker(caller, address, data, since, owner)
                        if worker is None:
                            continue
                        argv = data.get("argv")
                        harness = (
                            identify_harness(argv[0]) if isinstance(argv, list) and argv else None
                        )
                        if harness is None:
                            # A shell can exec the CLI in place. Capture its owner
                            # at creation, never by parsing the command text.
                            pending[address] = worker
                            continue
                    elif kind == "foreground" and address in pending:
                        worker = pending.pop(address)
                        harness = identify_harness(data.get("name"))
                        if data.get("pid") != worker.pid or harness is None:
                            continue
                    else:
                        if kind in ("finished", "removed", "lost"):
                            pending.pop(address, None)
                            if worker := workers.pop(address, None):
                                worker.finish(data.get("finished_ms"))
                        elif kind in ("status", "turn", "created") and address in workers:
                            workers[address].update(data)
                        continue

                    if HARNESSES[harness].usage is not None:
                        workers[address] = worker
                        task = tasks.create_task(worker.follow(harness, sources, running, refresh))
                        followers.add(task)
                        task.add_done_callback(followers.discard)
            finally:
                # Drain inside the group, before cancellation or a broken socket
                # can cancel its readers. Never race an in-flight read with another.
                for worker in workers.values():
                    worker.finish()
                if followers:
                    _, stalled = await asyncio.wait(followers, timeout=_DRAIN_TIMEOUT)
                    for task in stalled:
                        task.cancel()
    except Exception:
        # An unavailable Herdr socket or CLI schema is not a Live failure.
        # Never log event payloads, command lines or reader contents.
        return
