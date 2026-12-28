import asyncio
import gc
import threading
import weakref
from contextvars import ContextVar
from pathlib import Path

import pytest

import fast_agent.tools.process_resources as process_resources
from fast_agent.tools.process_resources import (
    ProcessResourceObservationState,
    ProcessResourceSnapshot,
    observe_resource_changes,
)

GIB = 1024**3


def _snapshot(
    *,
    sampled_at: float = 1.0,
    disk_total: int = 10 * GIB,
    disk_free: int = 8 * GIB,
    memory_used: int = 2 * GIB,
    memory_limit: int = 10 * GIB,
    rss: int = GIB,
    cpu: float = 1.0,
    process_count: int = 1,
    cpu_capacity: float = 2.0,
) -> ProcessResourceSnapshot:
    return ProcessResourceSnapshot(
        sampled_at=sampled_at,
        disk_total_bytes=disk_total,
        disk_free_bytes=disk_free,
        memory_used_bytes=memory_used,
        memory_limit_bytes=memory_limit,
        process_rss_bytes=rss,
        process_cpu_seconds=cpu,
        process_count=process_count,
        cpu_capacity=cpu_capacity,
    )


def test_resource_observations_are_silent_for_small_changes() -> None:
    state = ProcessResourceObservationState()

    assert observe_resource_changes(state, _snapshot()) is None
    assert (
        observe_resource_changes(
            state,
            _snapshot(
                sampled_at=2.0,
                disk_free=15 * GIB // 2,
                memory_used=3 * GIB,
                rss=GIB + 100,
                cpu=1.5,
            ),
        )
        is None
    )


def test_resource_observation_reports_large_disk_decline_once() -> None:
    state = ProcessResourceObservationState()
    observe_resource_changes(state, _snapshot())

    observation = observe_resource_changes(
        state,
        _snapshot(sampled_at=2.0, disk_free=6 * GIB, cpu=1.2),
    )
    repeated = observe_resource_changes(
        state,
        _snapshot(sampled_at=3.0, disk_free=6 * GIB, cpu=1.4),
    )

    assert observation is not None
    assert "disk free 6.0 GiB/10.0 GiB" in observation
    assert "down 2.0 GiB" in observation
    assert repeated is None


def test_shared_host_disk_with_ample_free_space_is_silent() -> None:
    # HF sandboxes see a shared multi-terabyte host filesystem: under 20% free and
    # gigabyte-scale swings from other tenants, yet hundreds of GiB available.
    state = ProcessResourceObservationState()
    observe_resource_changes(state, _snapshot(disk_total=1700 * GIB, disk_free=280 * GIB))

    low_ratio = observe_resource_changes(
        state,
        _snapshot(sampled_at=2.0, disk_total=1700 * GIB, disk_free=272 * GIB, cpu=1.2),
    )
    large_decline = observe_resource_changes(
        state,
        _snapshot(sampled_at=3.0, disk_total=1700 * GIB, disk_free=250 * GIB, cpu=1.4),
    )

    assert low_ratio is None
    assert large_decline is None
    assert "disk" not in state.active_warnings


def test_disk_pressure_below_ample_free_space_still_reports_and_recovers() -> None:
    state = ProcessResourceObservationState()
    observe_resource_changes(state, _snapshot(disk_total=1000 * GIB, disk_free=30 * GIB))

    low = observe_resource_changes(
        state,
        _snapshot(sampled_at=2.0, disk_total=1000 * GIB, disk_free=15 * GIB, cpu=1.2),
    )
    recovered = observe_resource_changes(
        state,
        _snapshot(sampled_at=3.0, disk_total=1000 * GIB, disk_free=25 * GIB, cpu=1.4),
    )
    low_again = observe_resource_changes(
        state,
        _snapshot(sampled_at=4.0, disk_total=1000 * GIB, disk_free=15 * GIB, cpu=1.6),
    )

    assert low is not None and "disk free 15.0 GiB/1000.0 GiB (2%" in low
    assert recovered is None
    assert low_again is not None and "disk free 15.0 GiB/1000.0 GiB" in low_again


def test_resource_observation_reports_pressure_and_high_cpu() -> None:
    state = ProcessResourceObservationState()
    observe_resource_changes(state, _snapshot())

    observation = observe_resource_changes(
        state,
        _snapshot(
            sampled_at=2.0,
            disk_free=GIB,
            memory_used=9 * GIB,
            cpu=3.0,
            process_count=5,
        ),
    )

    assert observation is not None
    assert "disk free 1.0 GiB/10.0 GiB (10%" in observation
    assert "memory used 9.0 GiB/10.0 GiB (90%)" in observation
    assert "process tree CPU 100% of 2.0-core capacity, 5 processes" in observation


@pytest.mark.parametrize("cancel", [False, True], ids=["timeout", "cancel"])
def test_blocked_sample_does_not_pin_loop_or_spawn_more_workers(cancel: bool) -> None:
    started = threading.Event()
    release = threading.Event()
    workers: list[threading.Thread] = []

    def collect(_cwd: str, _pid: int | None) -> ProcessResourceSnapshot:
        workers.append(threading.current_thread())
        started.set()
        release.wait(timeout=5)
        return _snapshot()

    sampler = process_resources._ProcessResourceSampler(collect)

    async def request() -> weakref.ReferenceType[asyncio.AbstractEventLoop]:
        # A worker must not inherit application state on free-threaded Python.
        ContextVar("caller_loop").set(asyncio.get_running_loop())
        task = asyncio.create_task(
            sampler.sample("/workspace", 1, timeout_seconds=1 if cancel else 0.01)
        )
        assert await asyncio.to_thread(started.wait, 1)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await asyncio.wait_for(task, 1) is None
        # A stuck syscall must not accumulate more workers or stale requests.
        assert await sampler.sample("/workspace", 2) is None
        return weakref.ref(asyncio.get_running_loop())

    try:
        loop = asyncio.run(request())
        gc.collect()
        assert loop() is None
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=1)

    assert len(workers) == 1
    assert not workers[0].is_alive()
    assert asyncio.run(sampler.sample("/other", 3)) == _snapshot()


@pytest.mark.asyncio
async def test_sampler_swallows_collector_exception() -> None:
    def failed_collector(
        working_directory: str,
        pid: int | None,
    ) -> ProcessResourceSnapshot:
        del working_directory, pid
        raise OSError("unavailable")

    sampler = process_resources._ProcessResourceSampler(failed_collector)

    assert await sampler.sample("/workspace", 1, timeout_seconds=0.1) is None


def test_windows_collection_has_disk_only_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        process_resources.shutil,
        "disk_usage",
        lambda path: process_resources.shutil._ntuple_diskusage(
            10 * GIB,
            4 * GIB,
            6 * GIB,
        ),
    )

    snapshot = process_resources._collect_process_resource_snapshot(
        str(tmp_path),
        1234,
        platform_name="win32",
    )

    assert snapshot.disk_total_bytes == 10 * GIB
    assert snapshot.disk_free_bytes == 6 * GIB
    assert snapshot.process_rss_bytes is None
    assert snapshot.process_cpu_seconds is None
    assert snapshot.memory_limit_bytes is None
