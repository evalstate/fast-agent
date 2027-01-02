"""Paired, offline v9 storage reads. No user session, model or configuration.

    uv run scripts/benchmark_journal_checkpoint.py
    uv run scripts/benchmark_journal_checkpoint.py --commits 4096 --tail 0 --reads 3
    uv run scripts/benchmark_journal_checkpoint.py --compare-packs --commits 256,1024

Use a warm filesystem but a new projection per read. This measures verification
and control replay, not process launch, lease acquisition or agent installation.
With --compare-packs, also time each commit through acknowledgement and count
all regular files in each session, including superseded loose segments.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from uuid import uuid4

from fast_agent.session.journal import checkpoint, local
from fast_agent.session.journal.packing import WIDTH
from fast_agent.session.journal.records import Batch, Cursor, Initialized, Ref, Revised, Root, Value
from fast_agent.session.journal.storage import Journal

_AGENT = "synthetic"
_VALUE = b"v" * 65536


@dataclass
class _Store:
    name: str
    writer: Journal
    commits: list[float] = field(default_factory=list)


def _chunk(n: int) -> bytes:
    # Eight numbered 1 KiB messages per chunk. Replace only the unfinished one.
    messages = [
        {
            "role": "user" if i % 2 else "assistant",
            "content": [{"type": "text", "text": f"message {i}: ".ljust(1024, "x")}],
        }
        for i in range(n - (n - 1) % 8, n + 1)
    ]
    return json.dumps({"version": 1, "messages": messages}, separators=(",", ":")).encode()


def _batch(
    journal: Journal, n: int, operation: str, chunk: bytes, values: tuple[Value, ...]
) -> Batch:
    instance = journal.view.instance
    if n == 1:
        cursor = Cursor(instance=instance, agent=_AGENT, branch="b1", tip="r0", generation=1)
        root = Root()
    else:
        cursor = journal.view.cursor(_AGENT)
        root = journal.view.root(_AGENT)
    revision = Revised(
        cursor=cursor,
        revision=f"r{n}",
        cause="prompt" if n % 2 else "completed",
        turn=f"turn{(n + 1) // 2}",
        root=Root(messages=(*root.messages[: (n - 1) // 8], Ref.of(chunk)), values=values),
    )
    events = (
        (Initialized(agent=_AGENT, revision="r0", root=root), revision) if n == 1 else (revision,)
    )
    return Batch(instance=instance, operation=operation, events=events)


async def _grow(stores: list[_Store], target: int) -> None:
    values = (Value(key="stable", data=Ref.of(_VALUE)),)
    for n in range(stores[0].writer.view.sequence + 1, target + 1):
        chunk = _chunk(n)
        objects = (chunk, _VALUE) if n == 1 else (chunk,)
        operation = uuid4().hex
        # Alternate first writer, including at consecutive pack boundaries.
        for store in stores if (n + n // WIDTH) % 2 else reversed(stores):
            batch = _batch(store.writer, n, operation, chunk, values)
            start = perf_counter_ns()
            await store.writer.commit(batch, objects)
            store.commits.append((perf_counter_ns() - start) / 1e6)


def _stats(samples: list[float]) -> str:
    ordered = sorted(samples)
    p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
    return f"median {median(ordered):.2f} ms, p95 {p95:.2f} ms"


def _footprint(store: _Store) -> None:
    snapshot = store.writer.snapshot
    files = {path: path.stat() for path in snapshot.path.rglob("*") if path.is_file()}
    logical = sum(info.st_size for info in files.values())
    allocated = sum(info.st_blocks * 512 for info in files.values())
    loose = sum(path.suffix == ".jsonl" for path in files)
    packs = sum(path.suffix == ".pack" for path in files)
    boundaries = store.commits[WIDTH - 1 :: WIDTH]
    # All complete groups in this workload fit the pack size limit.
    pinned = sum(tip.pack is not None for tip in snapshot.chain)
    if pinned != (len(boundaries) if store.name == "packed" else 0) or packs != pinned:
        raise AssertionError("unexpected number of packs")
    old = loose - (len(snapshot.chain) - pinned * WIDTH)
    print(
        f"  {len(files):,} files ({loose:,} loose incl. {old:,} old, "
        f"{pinned:,} packs, {len(snapshot.reachable):,} objects), "
        f"{logical:,} logical bytes, {allocated:,} allocated bytes"
    )
    print(f"  commit (all {len(store.commits)}): {_stats(store.commits)}")
    print(f"  boundary (every {WIDTH}th, n={len(boundaries)}): {_stats(boundaries)}")


def _measure(stores: list[_Store], prefix: int, reads: int) -> None:
    snapshots = {store.name: store.writer.snapshot for store in stores}
    if len(stores) == 2:
        loose, packed = snapshots.values()
        # Independent instances have different IDs, timestamps and operation digests.
        # Compare every synthetic revision and referenced object across the pair.
        if (
            loose.view.sequence != packed.view.sequence
            or loose.view.agents != packed.view.agents
            or loose.reachable != packed.reachable
        ):
            raise AssertionError("loose and packed workloads differ")
    samples: dict[tuple[str, bool], list[float]] = {
        (name, use): [] for use in (False, True) for name in snapshots
    }
    for i in range(-1, reads):
        for name, use in samples if i % 2 else reversed(samples):
            expected = snapshots[name]
            gc.collect()
            start = perf_counter_ns()
            actual = local.recover(expected.path, use_checkpoint=use)
            elapsed = (perf_counter_ns() - start) / 1e6
            if actual != expected or actual.cached_sequence != (prefix if use else 0):
                raise AssertionError("checkpoint miss or incorrect recovery")
            del actual
            if i >= 0:  # warm up every path
                samples[name, use].append(elapsed)
    for store in stores:
        expected = snapshots[store.name]
        label = f"{store.name} " if len(stores) == 2 else ""
        print(
            f"{label}{expected.view.sequence} commits "
            f"({prefix} cached), {expected.retained:,} retained bytes, "
            f"{(expected.path / checkpoint.NAME).stat().st_size:,} cache bytes"
        )
        if len(stores) == 2:
            _footprint(store)
        for use in (False, True):
            print(f"  {'cached' if use else 'full':6} {_stats(samples[store.name, use])}")


async def _run(home: Path, commits: list[int], tail: int, reads: int, compare_packs: bool) -> None:
    stores = [_Store("loose", Journal.create(home))]
    try:
        if compare_packs:
            stores.append(_Store("packed", Journal.create(home, packed=True)))
        for n in commits:
            await _grow(stores, n)
            for store in stores:
                start = perf_counter_ns()
                await store.writer.aclose()
                elapsed = (perf_counter_ns() - start) / 1e6
                label = f"{store.name} " if compare_packs else ""
                print(f"{label}Close with refresh: {elapsed:.2f} ms")
            _measure(stores, n, reads)
            if tail or n < commits[-1]:
                for store in stores:
                    store.writer = Journal.open(home, store.writer.session_id)
                if tail:
                    await _grow(stores, n + tail)
                    _measure(stores, n, reads)
    finally:
        for store in stores:
            await store.writer.aclose(abort=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--commits", nargs="+", default=["64", "256", "1024"], help="space or comma separated"
    )
    parser.add_argument(
        "--compare-packs",
        action="store_true",
        help="pair loose and packed journals (requires Python 3.14+ with compression.zstd)",
    )
    parser.add_argument("--reads", type=int, default=20)
    parser.add_argument("--tail", type=int, default=7)
    args = parser.parse_args()
    try:
        commits = [int(n) for group in args.commits for n in group.split(",")]
    except ValueError:
        parser.error("commits must be integers")
    if args.reads < 1 or args.tail < 0:
        parser.error("use positive reads and nonnegative tail")
    previous = 0
    for n in commits:
        if n - previous < checkpoint.MIN_COMMITS or (previous and previous + args.tail >= n):
            parser.error("each target needs a new checkpoint interval, beyond the previous tail")
        previous = n
    with TemporaryDirectory() as tmp:
        os.environ["XDG_STATE_HOME"] = str(Path(tmp) / "state")
        asyncio.run(_run(Path(tmp), commits, args.tail, args.reads, args.compare_packs))


if __name__ == "__main__":
    main()
