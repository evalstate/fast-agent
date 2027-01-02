"""Subprocess SIGKILL, multi-process contention, and crash-ordering tests (WP-0.2).

Verifies INV-2, INV-5, INV-7, and INV-8 using real child Python processes
(``subprocess.Popen`` + ``SIGKILL``, never ``multiprocessing.fork``) and zero
legacy info-view imports so the suite runs on HEAD and seamlessly validates
Phase-1 APIs after WP-1/WP-2.
"""

from __future__ import annotations

import asyncio
import json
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
from fast_agent.session.locking import SessionBusyError, SessionLockStore, SessionOwnerLease
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.snapshot import (
    SessionChildLinkSnapshot,
    SessionSnapshot,
    load_session_snapshot,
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
    raw = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    return load_session_snapshot(raw)


def _read_session_snapshot(manager: SessionManager, session_id: str) -> SessionSnapshot | None:
    read_session = getattr(manager, "read_session", None)
    if callable(read_session):
        stored = read_session(session_id)
        if stored is None:
            return None
        return cast("SessionSnapshot", cast("Any", stored).snapshot)
    session_dir = manager.base_dir / session_id
    if not (session_dir / "session.json").is_file():
        return None
    return _read_disk_snapshot(session_dir)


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


def _assert_seeded_files_intact(
    session_dir: Path,
    snap: SessionSnapshot,
    *,
    label: str,
) -> None:
    """Require all seeded/referenced history_file and ptc_store_file entries to exist and parse."""
    for agent_name in ("agent_a", "agent_b"):
        assert agent_name in snap.continuation.agents, f"{label}: missing {agent_name} in snapshot"
        agent_snap = snap.continuation.agents[agent_name]
        assert agent_snap.history_file is not None, f"{label}: {agent_name} history_file is None"
        hist_path = session_dir / agent_snap.history_file
        assert hist_path.is_file(), (
            f"{label}: referenced {agent_snap.history_file} missing after SIGKILL"
        )
        parsed = json.loads(hist_path.read_text(encoding="utf-8"))
        assert isinstance(parsed.get("messages"), list), (
            f"{label}: {agent_snap.history_file} missing messages list"
        )

        assert agent_snap.ptc_store_file is not None, (
            f"{label}: {agent_name} ptc_store_file is None"
        )
        ptc_path = session_dir / agent_snap.ptc_store_file
        assert ptc_path.is_file(), (
            f"{label}: referenced {agent_snap.ptc_store_file} missing after SIGKILL"
        )
        ptc_parsed = json.loads(ptc_path.read_text(encoding="utf-8"))
        assert isinstance(ptc_parsed, dict), f"{label}: {agent_snap.ptc_store_file} not a JSON dict"


# ---------------------------------------------------------------------------
# INV-5: SIGKILL Crash Loop + Concurrent Lock-Free Reader
# ---------------------------------------------------------------------------


def test_sigkill_crash_loop_releases_lock_and_preserves_valid_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated SIGKILL mid-save releases OS FileLock immediately and leaves valid JSON."""
    runtime_dir = tmp_path / "run"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime_dir))
    home_dir = tmp_path / ".fast-agent"
    rng = random.Random(20261211)
    json_errors: list[str] = []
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
            ready_snap = _read_disk_snapshot(session_dir)
            ready_last_activity = ready_snap.last_activity

            probe_mgr = SessionManager(
                cwd=tmp_path,
                home_override=home_dir,
                respect_env_override=False,
                session_format=8,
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
                try:
                    raw_snap = (session_dir / "session.json").read_text(encoding="utf-8")
                    polled_snap = load_session_snapshot(json.loads(raw_snap))
                    if polled_snap.last_activity > ready_last_activity:
                        post_ready_progress = True
                except json.JSONDecodeError as exc:
                    json_errors.append(f"cycle {cycle} session.json: {exc}")
                except FileNotFoundError:
                    json_errors.append(f"cycle {cycle} session.json missing")
                for agent_file in ("history_agent_a.json", "history_agent_b.json"):
                    path = session_dir / agent_file
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        if not isinstance(payload, dict) or "messages" not in payload:
                            json_errors.append(f"cycle {cycle} {agent_file}: invalid shape")
                    except FileNotFoundError:
                        pass
                    except json.JSONDecodeError as exc:
                        json_errors.append(f"cycle {cycle} {agent_file}: {exc}")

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
                session_format=8,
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
                _assert_seeded_files_intact(loaded.directory, snap, label=f"cycle {cycle}")
            finally:
                fresh_mgr.close()

    assert not json_errors, f"Observed torn/corrupt JSON during SIGKILL cycles: {json_errors[:5]}"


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
        session_format=8,
    )
    try:
        parent = parent_mgr.create_session()
        parent_id = _session_id(parent)
        rng = random.Random(20261212)
        missing_errors: list[str] = []
        json_errors: list[str] = []
        rotation_errors: list[str] = []

        # 1. Deterministic rotation-window check: after every os.replace touching the child
        #    directory during a rotating save, history_agent_a.json must remain present & valid.
        det_mgr = SessionManager(
            cwd=tmp_path,
            home_override=home_dir,
            respect_env_override=False,
            session_format=8,
        )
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
            assert (det_child.directory / "history_agent_a.json").is_file()

            real_replace = os.replace
            replace_checks = 0
            spying = True

            def _spy_replace(src: Any, dst: Any) -> None:
                nonlocal replace_checks
                real_replace(src, dst)
                if not spying:
                    return
                src_path = Path(os.fspath(src))
                dst_path = Path(os.fspath(dst))
                if (
                    src_path.parent != det_child.directory
                    and dst_path.parent != det_child.directory
                ):
                    return
                replace_checks += 1
                hist_path = det_child.directory / "history_agent_a.json"
                try:
                    parsed = json.loads(hist_path.read_text(encoding="utf-8"))
                    if not isinstance(parsed, dict) or not isinstance(parsed.get("messages"), list):
                        rotation_errors.append(
                            f"invalid history shape after replace({src_path.name} -> {dst_path.name})"
                        )
                except FileNotFoundError:
                    rotation_errors.append(
                        f"history_agent_a.json transiently missing after replace({src_path.name} -> {dst_path.name})"
                    )
                except json.JSONDecodeError as exc:
                    rotation_errors.append(
                        f"torn history JSON after replace({src_path.name} -> {dst_path.name}): {exc}"
                    )

            monkeypatch.setattr(os, "replace", _spy_replace)
            try:
                det_agent.add_turn(2)
                await det_child.save_history(cast("AgentProtocol", det_agent))
            finally:
                spying = False
                monkeypatch.setattr(os, "replace", real_replace)

            assert replace_checks > 0, "Expected os.replace spy to observe rotating history save"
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
                ready_snap = _read_disk_snapshot(child_dir)
                ready_last_activity = ready_snap.last_activity
                assert (child_dir / "history_agent_a.json").is_file()
                assert (child_dir / "history_agent_b.json").is_file()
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
                    for fname in ("session.json", "history_agent_a.json", "history_agent_b.json"):
                        fpath = child_dir / fname
                        try:
                            raw = fpath.read_text(encoding="utf-8")
                            parsed = json.loads(raw)
                            if fname == "session.json":
                                polled_snap = load_session_snapshot(parsed)
                                if polled_snap.last_activity > ready_last_activity:
                                    post_ready_progress = True
                        except FileNotFoundError:
                            missing_errors.append(
                                f"cycle {cycle} poll {poll_count}: missing {fname}"
                            )
                        except json.JSONDecodeError as exc:
                            json_errors.append(f"cycle {cycle} poll {poll_count}: {fname}: {exc}")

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
                _assert_seeded_files_intact(child_dir, snap, label=f"hc cycle {cycle}")

        assert not json_errors, f"Torn JSON observed: {json_errors[:5]}"
        assert not rotation_errors, (
            f"Deterministic rotation window exposed missing/torn history: {rotation_errors[:5]}"
        )
        assert not missing_errors, f"Transient FileNotFoundError observed: {missing_errors[:5]}"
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
        session_format=8,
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
            assert (forked.directory / "history_main.json").is_file()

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
        session_format=8,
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
        session_format=8,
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
            session_format=8,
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
                session_format=8,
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
                session_format=8,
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
    """INV-8: session.json must already have active=False and completed before pointer unlink and lock release."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    home_dir = tmp_path / ".fast-agent"

    parent_mgr = SessionManager(
        cwd=tmp_path,
        home_override=home_dir,
        respect_env_override=False,
        session_format=8,
    )
    child_mgr = SessionManager(
        cwd=tmp_path,
        home_override=home_dir,
        respect_env_override=False,
        session_format=8,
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

        def _spy_remove_pointer(
            core_id: str,
            terminal_id: str,
            *,
            expected_session_id: str | None = None,
        ) -> None:
            snap = _read_disk_snapshot(child.directory)
            att = snap.execution.terminal_attachment
            observed_at_unlink.append(
                (att.active if att is not None else None, snap.execution.status)
            )
            real_remove_pointer(core_id, terminal_id, expected_session_id=expected_session_id)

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
        session_format=8,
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

    # Initial turn for both agents so history_<agent>.json and ptc_store files exist before READY.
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
        session_format=8,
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
