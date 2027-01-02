"""Subprocess SIGKILL, multi-process contention, and crash-ordering tests (WP-0.2).

Verifies INV-2, INV-5, INV-7, and INV-8 using real child Python processes
(``subprocess.Popen`` + ``SIGKILL``, never ``multiprocessing.fork``) against the same v9 journal runtime as the host.
"""

from __future__ import annotations

import asyncio
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from filelock import FileLock
from mcp.types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageAccumulator,
    UsageSchema,
)
from fast_agent.ptc.store import SandboxStore
from fast_agent.session import session_manager as session_manager_module
from fast_agent.session import terminal_pointers as terminal_pointers_module
from fast_agent.session.inspection import inspect_session
from fast_agent.session.journal import _files, application
from fast_agent.session.journal.conversation import read_revision
from fast_agent.session.journal.sandbox import validated_value
from fast_agent.session.locking import SessionBusyError, SessionLockStore, SessionOwnerLease
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.snapshot import (
    SessionChildLinkSnapshot,
    SessionSnapshot,
)
from fast_agent.session.subagent_runs import (
    collect_hc_child_ledger_snapshots,
    collect_hc_child_usage_rollups,
    subagent_run_from_session,
)
from fast_agent.types import PromptMessageExtended

if TYPE_CHECKING:
    from types import TracebackType

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session.session_manager import Session


# ---------------------------------------------------------------------------
# Phase-1 / HEAD compatibility helpers
# ---------------------------------------------------------------------------


def _session_id(obj: object) -> str:
    sid = getattr(obj, "session_id", None)
    if isinstance(sid, str):
        return sid
    snapshot = getattr(obj, "snapshot", None)
    if snapshot is not None:
        snap_id = getattr(snapshot, "session_id", None)
        if isinstance(snap_id, str):
            return snap_id
    raise TypeError(f"Cannot extract session_id from {type(obj)!r}")


def _read_disk_snapshot(session_dir: Path) -> SessionSnapshot:
    return inspect_session(session_dir).snapshot


def _read_session_snapshot(manager: SessionManager, session_id: str) -> SessionSnapshot | None:
    stored = manager.read_session(session_id)
    return None if stored is None else stored.snapshot


def _is_session_owned_target(
    manager: SessionManager,
    session_dir: Path,
    fallback_session_id: str,
) -> bool:
    """Check ownership by directory identity (falling back to str only on pre-WP-1 HEAD)."""
    try:
        return manager.is_session_owned(cast("Any", session_dir))
    except TypeError:
        return manager.is_session_owned(fallback_session_id)


def _owns_session_target(
    manager: SessionManager,
    session_dir: Path,
    fallback_session: Session | str,
) -> bool:
    """Check in-process ownership by directory identity (falling back on pre-WP-1 HEAD)."""
    try:
        return manager.owns_session(cast("Any", session_dir))
    except TypeError:
        return manager.owns_session(fallback_session)


def _abort_session_abruptly(manager: SessionManager, session: Session) -> None:
    """Release ownership without clean close so running/active state remains on disk."""
    abort = getattr(session, "abort", None)
    if callable(abort):
        abort()
        return
    manager.release_session(session)


async def _close_session_cleanly(manager: SessionManager, session: Session) -> None:
    close_cleanly = getattr(session, "close_cleanly", None)
    if callable(close_cleanly):
        await close_cleanly()
        return
    await manager.close_terminal_binding_after_saves()
    manager.release_session(session)


@dataclass
class _StubAgent:
    name: str
    model: str = "test-model"
    ptc_store: SandboxStore | None = None

    def __post_init__(self) -> None:
        self.instruction = "test instruction"
        self.config = AgentConfig(self.name, model=self.model)
        self.llm = None
        self.message_history: list[PromptMessageExtended] = []
        self.usage_accumulator = UsageAccumulator()
        self.subagent_usage_accumulator = UsageAccumulator()

    def add_turn(
        self,
        turn_index: int,
        *,
        input_tokens: int = 120,
        output_tokens: int = 45,
    ) -> None:
        self.message_history.append(
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text=f"{self.name} user turn {turn_index}")],
            )
        )
        self.message_history.append(
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text=f"{self.name} assistant turn {turn_index}")],
            )
        )
        self.usage_accumulator.add_turn(
            TurnUsage(
                provider=Provider.RESPONSES,
                usage_schema=UsageSchema.OPENAI_RESPONSES,
                model=self.model,
                prompt=PromptTokenUsage(total=input_tokens, cache_read=20),
                completion=CompletionTokenUsage(total=output_tokens),
                tool_calls=1,
                cost_usd=0.005,
            )
        )


def _spawn_worker(
    args: list[str],
    *,
    env_extra: dict[str, str] | None = None,
) -> subprocess.Popen[str]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )


class _WorkerGroup:
    """Register every spawned subprocess immediately and guarantee leak-proof teardown."""

    def __init__(self) -> None:
        self._procs: list[subprocess.Popen[str]] = []

    def spawn(
        self,
        args: list[str],
        *,
        env_extra: dict[str, str] | None = None,
    ) -> subprocess.Popen[str]:
        proc = _spawn_worker(args, env_extra=env_extra)
        self._procs.append(proc)
        return proc

    def __enter__(self) -> _WorkerGroup:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        del exc_type, exc_val, exc_tb
        for proc in self._procs:
            _kill_and_reap(proc)


def _read_ready_line(proc: subprocess.Popen[str], *, timeout: float = 5.0) -> str:
    assert proc.stdout is not None
    result: list[str] = []

    def _reader() -> None:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        if line:
            result.append(line.strip())

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if not result:
        proc.kill()
        _, stderr = proc.communicate(timeout=2.0)
        raise AssertionError(
            f"Worker failed to emit READY within {timeout}s (returncode={proc.poll()}): {stderr}"
        )
    line = result[0]
    if not line.startswith("READY"):
        proc.kill()
        _, stderr = proc.communicate(timeout=2.0)
        raise AssertionError(f"Unexpected worker line {line!r} (stderr={stderr!r})")
    return line


def _assert_worker_alive_before_sigkill(proc: subprocess.Popen[str], label: str) -> None:
    """Fail loudly with worker stderr if a worker exited before SIGKILL was sent."""
    if proc.poll() is not None:
        stderr = ""
        if proc.stderr is not None:
            try:
                stderr = proc.stderr.read()
            except OSError:
                stderr = "<unavailable>"
        raise AssertionError(
            f"{label}: worker exited prematurely with returncode={proc.returncode}; stderr={stderr!r}"
        )


def _kill_and_reap(proc: subprocess.Popen[str]) -> int:
    if proc.poll() is None:
        try:
            os.kill(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
    assert proc.returncode is not None
    return proc.returncode


def _close_worker_cleanly(proc: subprocess.Popen[str]) -> int:
    try:
        if proc.poll() is None and proc.stdin is not None:
            try:
                proc.stdin.write("CLOSE\n")
                proc.stdin.flush()
            except BrokenPipeError:
                pass
            try:
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
    assert proc.returncode is not None
    return proc.returncode


def _assert_seeded_publication_intact(session_dir: Path, workspace: Path) -> int:
    """Read both agent histories and PTC values from one verified journal publication."""
    saved = application.read_snapshot(session_dir, workspace=workspace)
    for name in ("agent_a", "agent_b"):
        cursor = saved.view.cursor(name)
        conversation = read_revision(saved, workspace, name, cursor.tip)
        store = conversation.sandbox.store
        assert store is not None
        # Match the sandbox value against that same publication's latest turn.
        turn = conversation.messages[-2].first_text().rsplit(" ", 1)[-1]
        assert conversation.messages[-1].first_text() == f"{name} assistant turn {turn}"
        value = next(v for v in saved.view.agents[name].head().root.values if v.key == "turn")
        assert validated_value(saved.read(value.data)) == int(turn)
    assert saved.manifest.tip is not None
    return saved.manifest.tip.sequence


# ---------------------------------------------------------------------------
# INV-5: SIGKILL Crash Loop + Concurrent Lock-Free Reader
# ---------------------------------------------------------------------------


def test_sigkill_crash_loop_releases_lock_and_preserves_valid_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated SIGKILL mid-save releases ownership and leaves a valid committed journal."""
    runtime_dir = tmp_path / "run"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime_dir))
    home_dir = tmp_path / ".fast-agent"
    rng = random.Random(20261211)
    cycles = 3

    with _WorkerGroup() as group:
        workers: list[tuple[int, str, subprocess.Popen[str]]] = []
        for cycle in range(cycles):
            session_id = f"sigkill-top-level-{cycle}"
            proc = group.spawn(
                [
                    "--worker",
                    "crash-writer",
                    str(tmp_path),
                    str(home_dir),
                    "",
                    "",
                    session_id,
                ],
                env_extra={"XDG_RUNTIME_DIR": str(runtime_dir)},
            )
            workers.append((cycle, session_id, proc))

        for cycle, session_id, proc in workers:
            ready = _read_ready_line(proc)
            session_dir = Path(ready.split(" ", 1)[1])
            ready_sequence = _assert_seeded_publication_intact(session_dir, tmp_path)

            probe_mgr = SessionManager(
                cwd=tmp_path,
                home_override=home_dir,
                respect_env_override=False,
            )
            try:
                assert _is_session_owned_target(probe_mgr, session_dir, session_id), (
                    f"cycle {cycle}: expected session to be owned before SIGKILL"
                )
            finally:
                probe_mgr.close()

            deadline = time.monotonic() + rng.uniform(0.06, 0.12)
            hard_deadline = time.monotonic() + 5.0
            post_ready_progress = False
            while (
                (time.monotonic() < deadline or not post_ready_progress)
                and time.monotonic() < hard_deadline
                and proc.poll() is None
            ):
                observed = _assert_seeded_publication_intact(session_dir, tmp_path)
                post_ready_progress |= observed > ready_sequence

            _assert_worker_alive_before_sigkill(proc, f"cycle {cycle}")
            assert post_ready_progress, (
                f"cycle {cycle}: worker made no post-READY save progress before SIGKILL"
            )
            returncode = _kill_and_reap(proc)
            assert returncode == -signal.SIGKILL, (
                f"cycle {cycle}: expected SIGKILL ({-signal.SIGKILL}), got {returncode}"
            )

            # Fresh SessionManager must see session unowned, acquire owner.lock, and load valid state.
            fresh_mgr = SessionManager(
                cwd=tmp_path,
                home_override=home_dir,
                respect_env_override=False,
            )
            try:
                assert not _is_session_owned_target(fresh_mgr, session_dir, session_id), (
                    f"cycle {cycle}: session still reported owned after SIGKILL"
                )
                loaded = fresh_mgr.load_session(session_id)
                assert loaded is not None, f"cycle {cycle}: failed to load killed session"
                assert _session_id(loaded) == session_id
                assert _owns_session_target(fresh_mgr, loaded.directory, loaded)
                snap = _read_disk_snapshot(loaded.directory)
                assert snap.session_id == session_id
                assert (
                    _assert_seeded_publication_intact(loaded.directory, tmp_path) > ready_sequence
                )
            finally:
                fresh_mgr.close()


@pytest.mark.asyncio
async def test_sigkill_crash_loop_hc_child_lock_free_reader_never_sees_missing_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-5: Lock-free hc reader + deterministic rotation check see zero missing or torn history."""
    runtime_dir = tmp_path / "run"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime_dir))
    home_dir = tmp_path / ".fast-agent"

    parent_mgr = SessionManager(
        cwd=tmp_path,
        home_override=home_dir,
        respect_env_override=False,
    )
    try:
        parent = parent_mgr.create_session()
        parent_id = _session_id(parent)
        rng = random.Random(20261212)

        # Verify the selected transcript on both sides of the manifest publication seam.
        det_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
        try:
            det_child = det_mgr.create_hc_child_session(
                parent.directory,
                parent_id,
                SessionChildLinkSnapshot(
                    parent_session_id=parent_id,
                    parent_agent_name="main",
                    tool_name="hc",
                    hc_terminal_id="t-hc-rotation-det",
                    hc_name="hc-rotation-det",
                ),
                session_id="hc-rotation-det",
                alias_slug="rotation_det",
            )
            det_agent = _StubAgent("agent_a", model="gpt-test")
            det_agent.add_turn(1)
            await det_child.save_history(cast("AgentProtocol", det_agent))
            original = inspect_session(det_child.directory).messages("agent_a")
            det_agent.add_turn(2)
            expected = list(det_agent.message_history)
            real_replace = _files.replace
            seen = []

            def _spy_replace(src: Path, dst: str, *, dst_dir_fd: int) -> None:
                if dst == "session.json":
                    assert inspect_session(det_child.directory).messages("agent_a") == original
                real_replace(src, dst, dst_dir_fd=dst_dir_fd)
                if dst == "session.json":
                    seen.append(inspect_session(det_child.directory).messages("agent_a"))

            with monkeypatch.context() as patch:
                patch.setattr(_files, "replace", _spy_replace)
                await det_child.save_history(cast("AgentProtocol", det_agent))
            assert seen == [expected]
        finally:
            det_mgr.close()

        # 2. Fast multi-cycle real SIGKILL crash loop with concurrent lock-free hc reader polls.
        cycles = 3
        with _WorkerGroup() as group:
            workers: list[tuple[int, str, subprocess.Popen[str]]] = []
            for cycle in range(cycles):
                child_id = f"hc-crash-child-{cycle}"
                proc = group.spawn(
                    [
                        "--worker",
                        "crash-writer",
                        str(tmp_path),
                        str(home_dir),
                        str(parent.directory),
                        parent_id,
                        child_id,
                    ],
                    env_extra={"XDG_RUNTIME_DIR": str(runtime_dir)},
                )
                workers.append((cycle, child_id, proc))

            for cycle, child_id, proc in workers:
                ready = _read_ready_line(proc)
                child_dir = Path(ready.split(" ", 1)[1])
                ready_sequence = _assert_seeded_publication_intact(child_dir, tmp_path)
                assert _is_session_owned_target(parent_mgr, child_dir, child_id), (
                    f"cycle {cycle}: expected child session to be owned before SIGKILL"
                )

                deadline = time.monotonic() + rng.uniform(0.08, 0.14)
                hard_deadline = time.monotonic() + 5.0
                poll_count = 0
                post_ready_progress = False
                while (
                    (time.monotonic() < deadline or not post_ready_progress)
                    and time.monotonic() < hard_deadline
                    and proc.poll() is None
                ):
                    poll_count += 1
                    if poll_count % 25 == 0:
                        rollups = collect_hc_child_usage_rollups(parent_mgr, parent=parent)
                        assert isinstance(rollups, tuple)
                    observed = _assert_seeded_publication_intact(child_dir, tmp_path)
                    post_ready_progress |= observed > ready_sequence

                _assert_worker_alive_before_sigkill(proc, f"hc cycle {cycle}")
                assert post_ready_progress, (
                    f"hc cycle {cycle}: worker made no post-READY save progress before SIGKILL"
                )
                returncode = _kill_and_reap(proc)
                assert returncode == -signal.SIGKILL, (
                    f"hc cycle {cycle}: expected SIGKILL ({-signal.SIGKILL}), got {returncode}"
                )

                # After SIGKILL, owner lock must be released and snapshot + seeded files intact.
                assert not _is_session_owned_target(parent_mgr, child_dir, child_id), (
                    f"hc cycle {cycle}: child still reported owned after SIGKILL"
                )
                snap = _read_disk_snapshot(child_dir)
                assert snap.session_id == child_id
                assert _assert_seeded_publication_intact(child_dir, tmp_path) > ready_sequence
    finally:
        parent_mgr.close()


# ---------------------------------------------------------------------------
# INV-2 & Fork-Without-Owner-Lock: Multi-Process Contention
# ---------------------------------------------------------------------------


def test_multiprocess_owner_lock_blocks_load_and_delete_but_allows_fork(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-2: Active Process A blocks load/delete in Process B, but fork_session succeeds."""
    runtime_dir = tmp_path / "run"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime_dir))
    home_dir = tmp_path / ".fast-agent"
    session_id = "mp-owned-session"

    mgr_b = SessionManager(
        cwd=tmp_path,
        home_override=home_dir,
        respect_env_override=False,
        surface="process-b",
    )
    try:
        with _WorkerGroup() as group:
            proc = group.spawn(
                [
                    "--worker",
                    "hold-session",
                    str(tmp_path),
                    str(home_dir),
                    session_id,
                    "",
                ],
                env_extra={"XDG_RUNTIME_DIR": str(runtime_dir)},
            )
            ready = _read_ready_line(proc)
            parts = ready.split(" ", 2)
            worker_pid = int(parts[1])
            session_dir = Path(parts[2])
            assert worker_pid == proc.pid

            # 1. load_session raises SessionBusyError with Process A's PID and host diagnostics.
            with pytest.raises(SessionBusyError) as exc_info:
                mgr_b.load_session(session_id)
            err = exc_info.value
            assert err.owner is not None
            assert err.owner.pid == worker_pid
            assert err.owner.host == socket.gethostname()
            assert str(worker_pid) in str(err)
            assert socket.gethostname() in str(err)

            # 2. delete_session_result refuses deletion and leaves all files intact.
            before_files = sorted(p.name for p in session_dir.iterdir())
            delete_result = mgr_b.delete_session_result(session_id)
            assert delete_result.deleted is False
            assert delete_result.status == "busy"
            assert delete_result.owner is not None
            assert delete_result.owner.pid == worker_pid
            assert sorted(p.name for p in session_dir.iterdir()) == before_files

            # 3. fork_session succeeds while Process A actively owns the source session.
            forked = mgr_b.fork_session(session_id, title="Fork while owned")
            assert forked is not None
            forked_id = _session_id(forked)
            assert forked_id != session_id
            assert _owns_session_target(mgr_b, forked.directory, forked)
            forked_snap = _read_disk_snapshot(forked.directory)
            assert forked_snap.continuation.lineage.forked_from == session_id
            assert forked_snap.metadata.title == "Fork while owned"
            assert inspect_session(forked.directory).messages("main") == inspect_session(
                session_dir
            ).messages("main")

            # 4. Tell Process A to close cleanly; Process B can now load_session(session_id).
            returncode = _close_worker_cleanly(proc)
            assert returncode == 0

            loaded = mgr_b.load_session(session_id)
            assert loaded is not None
            assert _session_id(loaded) == session_id
            assert _owns_session_target(mgr_b, loaded.directory, loaded)
            loaded_snap = _read_session_snapshot(mgr_b, session_id)
            assert loaded_snap is not None
            assert loaded_snap.session_id == session_id
    finally:
        mgr_b.close()


# ---------------------------------------------------------------------------
# INV-7: Directory-Identity Lock Keying Across Same-ID Root, Children & Grandchild
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_directory_keyed_locks_isolate_same_id_hc_children_and_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-7: Same session_id across parent_a/children, parent_b/children, root, and nested grandchild must not collide."""
    runtime_dir = tmp_path / "run"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime_dir))
    home_dir = tmp_path / ".fast-agent"
    shared_id = "shared-child-id"
    grandchild_id = "grandchild-live"

    # 1. Create an interrupted (unowned, active=True) root session with id == shared_id.
    root_mgr = SessionManager(
        cwd=tmp_path,
        home_override=home_dir,
        respect_env_override=False,
    )
    try:
        root_session = root_mgr.create_session_with_id(shared_id)
        root_dir = root_session.directory
        root_mgr.bind_terminal("t-root", core_id="c1")
        root_agent = _StubAgent("main")
        root_agent.add_turn(1)
        await root_session.save_history(cast("AgentProtocol", root_agent))
        _abort_session_abruptly(root_mgr, root_session)
    finally:
        root_mgr.close()

    root_snap = _read_disk_snapshot(root_dir)
    assert root_snap.execution.terminal_attachment is not None
    assert root_snap.execution.terminal_attachment.active is True

    # 2. Create parent_a and parent_b.
    parent_mgr = SessionManager(
        cwd=tmp_path,
        home_override=home_dir,
        respect_env_override=False,
        retain_multiple=True,
    )
    try:
        parent_a = parent_mgr.create_session_with_id("parent-a")
        parent_b = parent_mgr.create_session_with_id("parent-b")

        # 3. Create an interrupted (abruptly aborted, unowned) child under
        #    parent_b/children/shared-child-id with status="running" and active=True on disk.
        child_b_mgr = SessionManager(
            cwd=tmp_path,
            home_override=home_dir,
            respect_env_override=False,
        )
        try:
            child_b = child_b_mgr.create_hc_child_session(
                parent_b.directory,
                _session_id(parent_b),
                SessionChildLinkSnapshot(
                    parent_session_id=_session_id(parent_b),
                    parent_agent_name="main",
                    tool_name="hc",
                    hc_terminal_id="t-child-b",
                    hc_name="worker-b",
                ),
                session_id=shared_id,
                alias_slug="worker_b",
            )
            child_b_dir = child_b.directory
            child_b_mgr.bind_terminal("t-child-b", core_id="c1")
            worker_b_agent = _StubAgent("worker", model="test-model")
            worker_b_agent.add_turn(1, input_tokens=100, output_tokens=30)
            await child_b.save_history(cast("AgentProtocol", worker_b_agent), checkpoint=True)
            _abort_session_abruptly(child_b_mgr, child_b)
        finally:
            child_b_mgr.close()

        child_b_snap = _read_disk_snapshot(child_b_dir)
        assert child_b_snap.execution.status == "running"
        assert child_b_snap.execution.terminal_attachment is not None
        assert child_b_snap.execution.terminal_attachment.active is True

        with _WorkerGroup() as group:
            # 4. Spawn subprocess holding active owner lease on parent_a/children/shared-child-id.
            proc_a = group.spawn(
                [
                    "--worker",
                    "hold-session",
                    str(tmp_path),
                    str(home_dir),
                    shared_id,
                    str(parent_a.directory),
                    _session_id(parent_a),
                    "t-child-a",
                    "worker-a",
                    "c1",
                    "",
                    "",
                ],
                env_extra={"XDG_RUNTIME_DIR": str(runtime_dir)},
            )
            ready_a = _read_ready_line(proc_a)
            child_a_dir = Path(ready_a.split(" ", 2)[2])

            # 5. Spawn real nested grandchild under live child_a (root -> child_a -> grandchild_a)
            #    verifying parent liveness of a nested child directory via expected_parent_terminal_id.
            proc_gc = group.spawn(
                [
                    "--worker",
                    "hold-session",
                    str(tmp_path),
                    str(home_dir),
                    grandchild_id,
                    str(child_a_dir),
                    shared_id,
                    "t-grandchild-a",
                    "grandchild-a",
                    "c1",
                    "t-child-a",
                    "c1",
                ],
                env_extra={"XDG_RUNTIME_DIR": str(runtime_dir)},
            )
            ready_gc = _read_ready_line(proc_gc)
            grandchild_a_dir = Path(ready_gc.split(" ", 2)[2])
            assert grandchild_a_dir.parent == child_a_dir / "children"

            # 6. Attempting to attach a grandchild to unowned child_b (same session_id as live child_a)
            #    must be rejected because child_b's directory is NOT owned.
            rejected_gc_mgr = SessionManager(
                cwd=tmp_path,
                home_override=home_dir,
                respect_env_override=False,
            )
            try:
                with pytest.raises(ValueError, match="no longer owned"):
                    rejected_gc_mgr.create_hc_child_session(
                        child_b_dir,
                        shared_id,
                        SessionChildLinkSnapshot(
                            parent_session_id=shared_id,
                            parent_agent_name="worker",
                            tool_name="hc",
                            hc_terminal_id="t-grandchild-b",
                            hc_name="grandchild-b",
                        ),
                        session_id="grandchild-rejected",
                        alias_slug="grandchild_b",
                        expected_parent_terminal_id="t-child-b",
                        expected_core_id="c1",
                    )
            finally:
                rejected_gc_mgr.close()

            # 7. INV-7 directory-targeted lock probes (no bare str fallback) must isolate all 4 paths.
            lock_store = SessionLockStore(parent_mgr.base_dir)
            assert lock_store.is_owned(cast("Any", child_a_dir)) is True
            assert lock_store.is_owned(cast("Any", grandchild_a_dir)) is True
            assert lock_store.is_owned(cast("Any", child_b_dir)) is False
            assert lock_store.is_owned(cast("Any", root_dir)) is False

            assert parent_mgr.is_session_owned(cast("Any", child_a_dir)) is True
            assert parent_mgr.is_session_owned(cast("Any", grandchild_a_dir)) is True
            assert parent_mgr.is_session_owned(cast("Any", child_b_dir)) is False
            assert parent_mgr.is_session_owned(cast("Any", root_dir)) is False

            # 8. Root session with the same id must still be found as interrupted (not falsely owned).
            inspector_mgr = SessionManager(
                cwd=tmp_path,
                home_override=home_dir,
                respect_env_override=False,
            )
            try:
                interrupted = inspector_mgr.find_interrupted_terminal_session(
                    "t-root", core_id="c1"
                )
                assert interrupted is not None
                assert _session_id(interrupted) == shared_id

                # Root session must be loadable without SessionBusyError collision.
                loaded_root = inspector_mgr.load_session(shared_id)
                assert loaded_root is not None
                inspector_mgr.release_session(loaded_root)
            finally:
                inspector_mgr.close()

            # 9. subagent_run_from_session and hc ledger/rollup snapshots must distinguish
            #    live child + live grandchild under parent_a from interrupted child_b under parent_b.
            children_a = parent_mgr.list_child_sessions(parent_a)
            children_b = parent_mgr.list_child_sessions(parent_b)
            assert len(children_a) == 1
            assert len(children_b) == 1
            grandchildren_a = parent_mgr.list_child_sessions(children_a[0])
            assert len(grandchildren_a) == 1

            run_a = subagent_run_from_session(parent_a, children_a[0])
            run_gc = subagent_run_from_session(children_a[0], grandchildren_a[0])
            run_b = subagent_run_from_session(parent_b, children_b[0])
            assert run_a is not None and run_a.status == "running"
            assert run_gc is not None and run_gc.status == "running"
            assert run_b is not None and run_b.status == "interrupted"

            ledgers_a = collect_hc_child_ledger_snapshots(parent_mgr, parent=parent_a)
            ledgers_b = collect_hc_child_ledger_snapshots(parent_mgr, parent=parent_b)
            assert len(ledgers_a) == 2
            assert {ledger.child_session_id for ledger in ledgers_a} == {shared_id, grandchild_id}
            assert all(ledger.running is True for ledger in ledgers_a)
            assert len(ledgers_b) == 1 and ledgers_b[0].running is False

            rollups_a = collect_hc_child_usage_rollups(parent_mgr, parent=parent_a)
            rollups_b = collect_hc_child_usage_rollups(parent_mgr, parent=parent_b)
            assert any(r.parent_agent_name == "main" and r.child_count == 2 for r in rollups_a)
            assert any(r.parent_agent_name == "main" and r.child_count == 1 for r in rollups_b)

            _close_worker_cleanly(proc_gc)
            _close_worker_cleanly(proc_a)
    finally:
        parent_mgr.close()


# ---------------------------------------------------------------------------
# INV-7: Non-Disruptive is_session_owned Probes & Lock File GC on Delete
# ---------------------------------------------------------------------------


def test_non_disruptive_is_session_owned_probes_under_contention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-7: Synchronized and tight background is_session_owned probes must never cause spurious SessionBusyError."""
    runtime_dir = tmp_path / "run"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime_dir))
    home_dir = tmp_path / ".fast-agent"
    session_id = "probe-contention-session"

    mgr = SessionManager(
        cwd=tmp_path,
        home_override=home_dir,
        respect_env_override=False,
    )
    session = mgr.create_session_with_id(session_id)
    session_dir = session.directory
    mgr.release_session(session)

    # 1. Deterministic synchronized probe-vs-acquire check:
    #    If is_session_owned acquires FileLock (LOCK_EX), pause briefly while holding it so
    #    a concurrent load_session deterministically hits HEAD's timeout=0 SessionBusyError,
    #    whereas WP-1 (non-disruptive probe and/or bounded acquire_owner retry) succeeds.
    det_probe_errors: list[BaseException] = []
    probe_ready_or_done = threading.Event()
    probe_release = threading.Event()
    probe_tid_holder: list[int] = []
    real_filelock_acquire = FileLock.acquire

    def _spy_filelock_acquire(lock_self: Any, *args: Any, **kwargs: Any) -> Any:
        result = real_filelock_acquire(lock_self, *args, **kwargs)
        if probe_tid_holder and threading.get_ident() == probe_tid_holder[0]:
            probe_ready_or_done.set()
            probe_release.wait(timeout=0.025)
        return result

    monkeypatch.setattr(FileLock, "acquire", _spy_filelock_acquire)
    try:

        def _single_probe() -> None:
            probe_tid_holder.append(threading.get_ident())
            det_probe_mgr = SessionManager(
                cwd=tmp_path,
                home_override=home_dir,
                respect_env_override=False,
                surface="det-probe-thread",
            )
            try:
                _is_session_owned_target(det_probe_mgr, session_dir, session_id)
            except BaseException as exc:
                det_probe_errors.append(exc)
            finally:
                probe_ready_or_done.set()
                det_probe_mgr.close()

        det_thread = threading.Thread(target=_single_probe, daemon=True)
        det_thread.start()
        try:
            assert probe_ready_or_done.wait(timeout=5.0), "Synchronized probe thread did not start"
            try:
                loaded_det = mgr.load_session(session_id)
            finally:
                probe_release.set()
            assert loaded_det is not None
            mgr.release_session(loaded_det)
        finally:
            probe_release.set()
            det_thread.join(timeout=3.0)
            assert not det_thread.is_alive(), "Synchronized probe thread hung"
    finally:
        monkeypatch.setattr(FileLock, "acquire", real_filelock_acquire)

    if det_probe_errors:
        raise det_probe_errors[0]

    # 2. Concurrent multi-thread contention loop with probe count and error propagation.
    stop = threading.Event()
    started = threading.Barrier(3)
    probe_errors: list[BaseException] = []
    probe_count_lock = threading.Lock()
    probe_count = 0

    def _probe_loop() -> None:
        nonlocal probe_count
        probe_mgr = SessionManager(
            cwd=tmp_path,
            home_override=home_dir,
            respect_env_override=False,
            surface="probe-thread",
        )
        local_count = 0
        try:
            started.wait(timeout=5.0)
            while not stop.is_set():
                _is_session_owned_target(probe_mgr, session_dir, session_id)
                local_count += 1
        except BaseException as exc:
            with probe_count_lock:
                probe_errors.append(exc)
        finally:
            with probe_count_lock:
                probe_count += local_count
            probe_mgr.close()

    threads = [threading.Thread(target=_probe_loop, daemon=True) for _ in range(2)]
    for t in threads:
        t.start()
    try:
        started.wait(timeout=5.0)
        spurious_busy = 0
        for _ in range(80):
            try:
                loaded = mgr.load_session(session_id)
                assert loaded is not None
                mgr.release_session(loaded)
            except SessionBusyError:
                spurious_busy += 1
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=3.0)
        mgr.close()

    if probe_errors:
        raise probe_errors[0]
    assert probe_count > 0, "Expected background threads to complete is_session_owned probes"
    assert spurious_busy == 0, (
        f"acquire_owner hit {spurious_busy} spurious SessionBusyError(s) due to is_session_owned probes"
    )


def test_delete_session_result_garbage_collects_lock_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-7: Deleting an unowned session removes its .locks/<key>.* files."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    home_dir = tmp_path / ".fast-agent"
    session_id = "gc-locks-target"

    mgr = SessionManager(
        cwd=tmp_path,
        home_override=home_dir,
        respect_env_override=False,
    )
    try:
        session = mgr.create_session_with_id(session_id)
        mgr.release_session(session)

        locks_dir = mgr.base_dir / ".locks"
        assert locks_dir.is_dir()
        before_locks = list(locks_dir.glob("*"))
        assert before_locks, "Expected lock files to exist before deletion"

        result = mgr.delete_session_result(session_id)
        assert result.deleted is True
        assert not (mgr.base_dir / session_id).exists()

        remaining_locks = [p for p in locks_dir.glob("*") if p.name != "_namespace.lock"]
        assert remaining_locks == [], f"Leftover lock files after delete: {remaining_locks}"
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# INV-8: Clean-Close Persistence Ordering
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_close_persists_inactive_and_completed_before_unlink_and_unlock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-8: publish inactive and completed before pointer unlink and lock release."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    home_dir = tmp_path / ".fast-agent"

    parent_mgr = SessionManager(
        cwd=tmp_path,
        home_override=home_dir,
        respect_env_override=False,
    )
    child_mgr = SessionManager(
        cwd=tmp_path,
        home_override=home_dir,
        respect_env_override=False,
    )
    try:
        parent = parent_mgr.create_session_with_id("order-parent")
        child = child_mgr.create_hc_child_session(
            parent.directory,
            _session_id(parent),
            SessionChildLinkSnapshot(
                parent_session_id=_session_id(parent),
                parent_agent_name="main",
                tool_name="hc",
                hc_terminal_id="t-order",
                hc_name="order-worker",
            ),
            session_id="order-child",
            alias_slug="order_worker",
        )
        child_mgr.bind_terminal("t-order", core_id="c1")

        # Save a checkpoint so the child has persisted content while staying execution.status="running".
        agent = _StubAgent("worker")
        agent.add_turn(1)
        await child.save_history(cast("AgentProtocol", agent), checkpoint=True)

        pre_close_snap = _read_disk_snapshot(child.directory)
        assert pre_close_snap.execution.status == "running"
        assert pre_close_snap.execution.terminal_attachment is not None
        assert pre_close_snap.execution.terminal_attachment.active is True

        observed_at_unlink: list[tuple[bool | None, str]] = []
        observed_at_release: list[tuple[bool | None, str]] = []

        real_remove_pointer = terminal_pointers_module.remove_terminal_pointer

        def _spy_remove_pointer(core_id: str, terminal_id: str, **kwargs: Any) -> None:
            snap = _read_disk_snapshot(child.directory)
            att = snap.execution.terminal_attachment
            observed_at_unlink.append(
                (att.active if att is not None else None, snap.execution.status)
            )
            real_remove_pointer(core_id, terminal_id, **kwargs)

        monkeypatch.setattr(session_manager_module, "remove_terminal_pointer", _spy_remove_pointer)
        monkeypatch.setattr(
            terminal_pointers_module, "remove_terminal_pointer", _spy_remove_pointer
        )

        real_release = SessionOwnerLease.release

        def _spy_release(lease_self: SessionOwnerLease) -> None:
            if lease_self.session_id == _session_id(child) or "order-child" in str(
                lease_self.metadata_path
            ):
                snap = _read_disk_snapshot(child.directory)
                att = snap.execution.terminal_attachment
                observed_at_release.append(
                    (att.active if att is not None else None, snap.execution.status)
                )
            real_release(lease_self)

        monkeypatch.setattr(SessionOwnerLease, "release", _spy_release)

        await _close_session_cleanly(child_mgr, child)

        assert observed_at_unlink, (
            "Expected remove_terminal_pointer to be invoked during clean close"
        )
        assert observed_at_release, (
            "Expected SessionOwnerLease.release to be invoked during clean close"
        )

        unlink_active, unlink_status = observed_at_unlink[0]
        assert unlink_active is False, (
            f"terminal_attachment.active was {unlink_active!r} on disk when terminal pointer was unlinked"
        )
        assert unlink_status == "completed", (
            f"execution.status was {unlink_status!r} on disk when terminal pointer was unlinked"
        )

        release_active, release_status = observed_at_release[0]
        assert release_active is False, (
            f"terminal_attachment.active was {release_active!r} on disk when owner.lock was released"
        )
        assert release_status == "completed", (
            f"execution.status was {release_status!r} on disk when owner.lock was released"
        )
    finally:
        child_mgr.close()
        parent_mgr.close()


# ---------------------------------------------------------------------------
# Subprocess Worker Entrypoints
# ---------------------------------------------------------------------------


def _stub_git_metadata() -> None:
    """Disable git subprocesses inside worker loops so saves run at high frequency."""
    from fast_agent.session import git_metadata

    def _no_git(cwd: Path) -> None:
        del cwd

    cast("Any", git_metadata).capture_git_metadata = _no_git


async def _run_crash_writer(
    cwd: Path,
    home_dir: Path,
    parent_dir: str,
    parent_id: str,
    session_id: str,
) -> None:
    _stub_git_metadata()

    manager = SessionManager(
        cwd=cwd,
        home_override=home_dir,
        respect_env_override=False,
        surface="crash-writer",
    )
    if parent_dir:
        session = manager.create_hc_child_session(
            Path(parent_dir),
            parent_id,
            SessionChildLinkSnapshot(
                parent_session_id=parent_id,
                parent_agent_name="main",
                tool_name="hc",
                hc_terminal_id=f"t-{session_id}",
                hc_name=session_id,
            ),
            session_id=session_id,
            alias_slug="crash_worker",
        )
    else:
        existing = manager.load_session(session_id)
        session = existing if existing is not None else manager.create_session_with_id(session_id)

    store_a = SandboxStore()
    store_b = SandboxStore()
    agent_a = _StubAgent("agent_a", model="gpt-test", ptc_store=store_a)
    agent_b = _StubAgent("agent_b", model="gpt-test", ptc_store=store_b)
    registry: dict[str, Any] = {"agent_a": agent_a, "agent_b": agent_b}

    # Publish one complete history and PTC value for each agent before READY.
    agent_a.add_turn(1)
    await store_a.functions()["store"]("turn", 1)
    await session.save_history(cast("AgentProtocol", agent_a), agent_registry=registry)

    agent_b.add_turn(1)
    await store_b.functions()["store"]("turn", 1)
    await session.save_history(cast("AgentProtocol", agent_b), agent_registry=registry)

    print(f"READY {session.directory}", flush=True)

    turn = 2
    while True:
        target = agent_a if turn % 2 == 0 else agent_b
        target_store = store_a if turn % 2 == 0 else store_b
        # Bound message history length so serialization stays fast and hits high save frequency.
        if len(target.message_history) > 12:
            target.message_history = target.message_history[-6:]
        target.add_turn(turn)
        await target_store.functions()["store"]("turn", turn)
        await session.save_history(cast("AgentProtocol", target), agent_registry=registry)
        turn += 1


async def _run_hold_session(
    cwd: Path,
    home_dir: Path,
    session_id: str,
    parent_dir: str,
    parent_id: str,
    hc_terminal_id: str = "t-child-a",
    hc_name: str = "worker-a",
    core_id: str = "",
    expected_parent_terminal_id: str = "",
    expected_core_id: str = "",
) -> None:
    _stub_git_metadata()

    manager = SessionManager(
        cwd=cwd,
        home_override=home_dir,
        respect_env_override=False,
        surface="hold-worker",
    )
    try:
        if parent_dir:
            session = manager.create_hc_child_session(
                Path(parent_dir),
                parent_id,
                SessionChildLinkSnapshot(
                    parent_session_id=parent_id,
                    parent_agent_name="main",
                    tool_name="hc",
                    hc_terminal_id=hc_terminal_id,
                    hc_name=hc_name,
                ),
                session_id=session_id,
                alias_slug=hc_name.replace("-", "_"),
                expected_parent_terminal_id=expected_parent_terminal_id or None,
                expected_core_id=expected_core_id or None,
            )
            if core_id:
                manager.bind_terminal(hc_terminal_id, core_id=core_id)
            agent = _StubAgent("worker", model="test-model")
            agent.add_turn(1, input_tokens=150, output_tokens=50)
            await session.save_history(cast("AgentProtocol", agent), checkpoint=True)
        else:
            session = manager.create_session_with_id(session_id)
            agent = _StubAgent("main", model="test-model")
            agent.add_turn(1)
            await session.save_history(cast("AgentProtocol", agent))

        print(f"READY {os.getpid()} {session.directory}", flush=True)
        sys.stdin.readline()
    finally:
        manager.close()


def _worker_main(argv: list[str]) -> None:
    mode = argv[0]
    if mode == "crash-writer":
        cwd, home_dir, parent_dir, parent_id, session_id = argv[1:6]
        asyncio.run(_run_crash_writer(Path(cwd), Path(home_dir), parent_dir, parent_id, session_id))
    elif mode == "hold-session":
        cwd = argv[1]
        home_dir = argv[2]
        session_id = argv[3]
        parent_dir = argv[4] if len(argv) > 4 else ""
        parent_id = argv[5] if len(argv) > 5 else ""
        hc_terminal_id = argv[6] if len(argv) > 6 and argv[6] else "t-child-a"
        hc_name = argv[7] if len(argv) > 7 and argv[7] else "worker-a"
        core_id = argv[8] if len(argv) > 8 else ""
        expected_parent_terminal_id = argv[9] if len(argv) > 9 else ""
        expected_core_id = argv[10] if len(argv) > 10 else ""
        asyncio.run(
            _run_hold_session(
                Path(cwd),
                Path(home_dir),
                session_id,
                parent_dir,
                parent_id,
                hc_terminal_id=hc_terminal_id,
                hc_name=hc_name,
                core_id=core_id,
                expected_parent_terminal_id=expected_parent_terminal_id,
                expected_core_id=expected_core_id,
            )
        )
    else:
        raise SystemExit(f"Unknown worker mode: {mode}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        _worker_main(sys.argv[2:])
