"""Behavioral tests for atomic_io, directory-keyed locking, HistoryExporter, and terminal pointers."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import sys
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp.types import TextContent

from fast_agent.history.history_exporter import HistoryExporter
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import load_messages
from fast_agent.session.atomic_io import (
    atomic_stage_bytes,
    atomic_write_bytes,
    atomic_write_json,
    checkpoint_file,
    rotate_and_replace_history,
)
from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionClosedError,
    SessionLockStore,
)
from fast_agent.session.terminal_pointers import (
    HcTerminalPointer,
    read_terminal_pointer,
    write_terminal_pointer,
)

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@dataclass(frozen=True)
class _FakeStoredSession:
    directory: Path
    session_id: str


def _stub_agent(text: str = "hello world") -> AgentProtocol:
    msg = PromptMessageExtended(role="user", content=[TextContent(type="text", text=text)])
    return cast("AgentProtocol", SimpleNamespace(message_history=[msg]))


# ---------------------------------------------------------------------------
# atomic_io.py
# ---------------------------------------------------------------------------


def test_atomic_write_bytes_fsyncs_before_replace_and_sets_0600(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "nested" / "data.bin"
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def spy_replace(src: Any, dst: Any) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)

    atomic_write_bytes(target, b"payload-bytes")

    assert target.read_bytes() == b"payload-bytes"
    assert events == ["fsync", "replace"]
    if os.name == "posix":
        assert _mode(target) == 0o600
    assert list(target.parent.glob("*.tmp")) == []


def test_atomic_write_bytes_cleans_up_temp_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "keep.json"
    target.write_bytes(b"original")

    def boom(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)

    with pytest.raises(OSError, match="disk full"):
        atomic_write_bytes(target, b"replacement")

    assert target.read_bytes() == b"original"
    assert [p.name for p in tmp_path.iterdir()] == ["keep.json"]


def test_atomic_write_json_writes_valid_utf8_with_0600(tmp_path: Path) -> None:
    target = tmp_path / "meta.json"
    atomic_write_json(target, {"key": "value", "count": 3}, indent=None)

    assert json.loads(target.read_text(encoding="utf-8")) == {"key": "value", "count": 3}
    if os.name == "posix":
        assert _mode(target) == 0o600
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_stage_bytes_happy_path_and_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staging_dir = tmp_path / ".staging"

    # 1. Pre-cancelled event performs zero disk writes.
    pre_cancelled = threading.Event()
    pre_cancelled.set()
    assert atomic_stage_bytes(staging_dir, "hist", b"ignored", cancelled=pre_cancelled) is None
    assert not staging_dir.exists()

    # 2. Normal staging writes 0o600 file and returns its path.
    staged = atomic_stage_bytes(staging_dir, "hist", b"staged-data")
    assert staged is not None
    assert staged.is_file()
    assert staged.read_bytes() == b"staged-data"
    if os.name == "posix":
        assert _mode(staged) == 0o600
    staged.unlink()

    # 3. Cancellation triggered mid-write unlinks the temp file and returns None.
    mid_cancel = threading.Event()
    real_fsync = os.fsync

    def cancel_during_fsync(fd: int) -> None:
        real_fsync(fd)
        mid_cancel.set()

    monkeypatch.setattr(os, "fsync", cancel_during_fsync)
    assert atomic_stage_bytes(staging_dir, "hist", b"aborted", cancelled=mid_cancel) is None
    assert list(staging_dir.iterdir()) == []

    # 4. Exception during write/fsync cleans up temp file and re-raises.
    def fail_fsync(fd: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="fsync failed"):
        atomic_stage_bytes(staging_dir, "hist", b"boom")
    assert list(staging_dir.iterdir()) == []


@pytest.mark.parametrize("disable_hardlink", [False, True])
def test_rotate_and_replace_history_never_leaves_current_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disable_hardlink: bool,
) -> None:
    session_dir = tmp_path / "sess"
    current_path = session_dir / "history_main.json"
    previous_path = session_dir / "history_main_previous.json"

    # Initial commit (no existing current_path).
    staged_v1 = atomic_stage_bytes(session_dir, "hist", json.dumps({"v": 1}).encode("utf-8"))
    assert staged_v1 is not None
    rotate_and_replace_history(
        current_path=current_path,
        previous_path=previous_path,
        staged_path=staged_v1,
    )
    assert json.loads(current_path.read_text(encoding="utf-8")) == {"v": 1}
    assert not previous_path.exists()

    if disable_hardlink:

        def no_link(src: Any, dst: Any) -> None:
            raise OSError(errno.EXDEV, "hardlinks unsupported")

        monkeypatch.setattr(os, "link", no_link)

    # Spy on os.replace to assert current_path NEVER disappears at any intermediate step.
    real_replace = os.replace
    replace_count = 0
    observed_versions: list[int] = []

    def spy_replace(src: Any, dst: Any) -> None:
        nonlocal replace_count
        real_replace(src, dst)
        replace_count += 1
        assert current_path.is_file(), "current_path disappeared during rotation!"
        observed_versions.append(json.loads(current_path.read_text(encoding="utf-8"))["v"])

    monkeypatch.setattr(os, "replace", spy_replace)

    staged_v2 = atomic_stage_bytes(session_dir, "hist", json.dumps({"v": 2}).encode("utf-8"))
    assert staged_v2 is not None
    rotate_and_replace_history(
        current_path=current_path,
        previous_path=previous_path,
        staged_path=staged_v2,
    )

    assert replace_count == 2
    assert observed_versions == [1, 2]
    assert json.loads(previous_path.read_text(encoding="utf-8")) == {"v": 1}
    assert json.loads(current_path.read_text(encoding="utf-8")) == {"v": 2}
    if os.name == "posix":
        assert _mode(previous_path) == 0o600
        assert _mode(current_path) == 0o600
    assert list(session_dir.glob("*.tmp")) == []


@pytest.mark.parametrize("restore_fails", [False, True])
def test_checkpoint_keeps_last_good_history_on_copy_only_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_fails: bool
) -> None:
    current = tmp_path / "current"
    previous = tmp_path / "previous"
    staged = tmp_path / "staged"
    previous.write_bytes(b"old")
    current.write_bytes(b"committed")
    staged.write_bytes(b"new")

    def no_link(src: Any, dst: Any) -> None:
        raise OSError(errno.EXDEV, "hardlinks unsupported")

    def no_restore(src: Any, dst: Any) -> None:
        raise OSError("disk unavailable")

    monkeypatch.setattr(os, "link", no_link)
    with pytest.raises(OSError, match="snapshot failure") as failure:
        with checkpoint_file(current, staged, previous=previous):
            if restore_fails:
                monkeypatch.setattr(os, "replace", no_restore)
            raise OSError("snapshot failure")

    if restore_fails:
        assert previous.read_bytes() == b"committed"
        assert "disk unavailable" in failure.value.__notes__[0]
    else:
        assert current.read_bytes() == b"committed"
        assert previous.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------------------
# locking.py
# ---------------------------------------------------------------------------


def test_lock_store_directory_keyed_isolation_and_stored_session_targets(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    store = SessionLockStore(sessions_dir)

    root_shared = sessions_dir / "shared"
    p1_shared = sessions_dir / "parent_a" / "children" / "shared"
    p2_shared = sessions_dir / "parent_b" / "children" / "shared"
    gc_shared = p1_shared / "children" / "gc"

    keys = {
        store.lock_key_for("shared"),
        store.lock_key_for(p1_shared),
        store.lock_key_for(p2_shared),
        store.lock_key_for(gc_shared),
    }
    assert len(keys) == 4
    # String root target matches Path target and .directory holder target.
    stored_root = _FakeStoredSession(directory=root_shared, session_id="shared")
    assert store.lock_key_for("shared") == store.lock_key_for(root_shared)
    assert store.lock_key_for(stored_root) == store.lock_key_for(root_shared)

    # All four directories can hold independent owner leases simultaneously.
    leases = [
        store.acquire_owner(
            target, started_at="2026-01-01T00:00:00Z", surface="test", token=f"t{i}"
        )
        for i, target in enumerate([stored_root, p1_shared, p2_shared, gc_shared])
    ]
    try:
        for target in (root_shared, p1_shared, p2_shared, gc_shared):
            assert store.is_owned(target) is True

        # Releasing one does not affect the others.
        leases[1].release()
        assert store.is_owned(p1_shared) is False
        assert store.is_owned(root_shared) is True
        assert store.is_owned(p2_shared) is True
        assert store.is_owned(gc_shared) is True
    finally:
        for lease in leases:
            lease.release()


def test_is_owned_is_passive_non_creating_and_non_disruptive(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    store = SessionLockStore(sessions_dir)
    target = sessions_dir / "probe-me"

    # Passive probe must NOT create .owner.lock on disk.
    assert store.is_owned(target) is False
    assert list(store.directory.glob("*")) == []

    # Tight concurrent is_owned probes must never cause spurious SessionBusyError.
    stop = threading.Event()
    errors: list[BaseException] = []

    def probe_loop() -> None:
        try:
            while not stop.is_set():
                store.is_owned(target)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=probe_loop, daemon=True) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        for i in range(40):
            lease = store.acquire_owner(
                target,
                started_at="2026-01-01T00:00:00Z",
                surface="test",
                token=f"tok-{i}",
            )
            assert store.is_owned(target) is True
            lease.release()
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=3.0)

    assert errors == []


def test_acquire_owner_and_checkpoint_bounded_retry_and_timeout(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    store = SessionLockStore(sessions_dir)
    target = sessions_dir / "retry-target"

    # 1. acquire_owner retries and succeeds when released within timeout.
    lease1 = store.acquire_owner(
        target,
        started_at="2026-01-01T00:00:00Z",
        surface="holder",
        token="tok-1",
    )

    def release_later() -> None:
        time.sleep(0.03)
        lease1.release()

    releaser = threading.Thread(target=release_later, daemon=True)
    releaser.start()
    lease2 = store.acquire_owner(
        target,
        started_at="2026-01-01T00:00:01Z",
        surface="waiter",
        token="tok-2",
        timeout=0.5,
    )
    releaser.join(timeout=2.0)
    try:
        # 2. acquire_owner raises SessionBusyError when timeout expires.
        with pytest.raises(SessionBusyError) as busy_info:
            store.acquire_owner(
                target,
                started_at="2026-01-01T00:00:02Z",
                surface="blocked",
                token="tok-3",
                timeout=0.02,
            )
        assert busy_info.value.session_id == "retry-target"
        assert busy_info.value.owner is not None
        assert busy_info.value.owner.token == "tok-2"
    finally:
        lease2.release()

    # 3. checkpoint retries and succeeds when released within timeout.
    entered = threading.Event()

    def hold_checkpoint() -> None:
        with store.checkpoint(target, timeout=0.5):
            entered.set()
            time.sleep(0.03)

    holder = threading.Thread(target=hold_checkpoint, daemon=True)
    holder.start()
    assert entered.wait(timeout=2.0)
    with store.checkpoint(target, timeout=0.5):
        pass
    holder.join(timeout=2.0)

    # 4. checkpoint raises SessionCheckpointBusyError when timeout expires.
    with store.checkpoint(target, timeout=0.5):
        with pytest.raises(SessionCheckpointBusyError) as cp_info:
            with store.checkpoint(target, timeout=0.02):
                pass
        assert cp_info.value.session_id == "retry-target"


def test_cleanup_lock_files_and_session_closed_error(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "sessions"
    store = SessionLockStore(sessions_dir)
    target_a = sessions_dir / "sess-a"
    target_b = sessions_dir / "sess-b"

    lease_a = store.acquire_owner(
        target_a, started_at="2026-01-01T00:00:00Z", surface="a", token="ta"
    )
    with store.checkpoint(target_a):
        pass
    aux_a = store.auxiliary(target_a, "subagents")
    with aux_a:
        pass
    lease_a.release()

    lease_b = store.acquire_owner(
        target_b, started_at="2026-01-01T00:00:00Z", surface="b", token="tb"
    )
    try:
        key_a = store.lock_key_for(target_a)
        key_b = store.lock_key_for(target_b)
        assert list(store.directory.glob(f"{key_a}.*")) != []
        assert list(store.directory.glob(f"{key_b}.*")) != []

        store.cleanup_lock_files(target_a)
        assert list(store.directory.glob(f"{key_a}.*")) == []
        assert list(store.directory.glob(f"{key_b}.*")) != []
    finally:
        lease_b.release()

    err_default = SessionClosedError()
    assert isinstance(err_default, RuntimeError)
    assert err_default.session_id is None

    err_named = SessionClosedError("sess-closed")
    assert err_named.session_id == "sess-closed"
    assert "sess-closed" in str(err_named)


# ---------------------------------------------------------------------------
# HistoryExporter.save & write_terminal_pointer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_history_exporter_expands_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    saved = await HistoryExporter.save(_stub_agent(), "~/chat.json")

    assert saved == str(home / "chat.json")
    assert load_messages(saved)[0].content == [TextContent(type="text", text="hello world")]
    assert not (tmp_path / "~").exists()


@pytest.mark.asyncio
async def test_history_exporter_save_atomic_0600_json_and_delimited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _stub_agent("atomic export check")
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def spy_replace(src: Any, dst: Any) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)

    json_target = tmp_path / "conv.json"
    saved_json = await HistoryExporter.save(agent, str(json_target), compact=True)
    assert saved_json == str(json_target)
    assert events == ["fsync", "replace"]
    if os.name == "posix":
        assert _mode(json_target) == 0o600
    loaded_json = load_messages(str(json_target))
    assert len(loaded_json) == 1
    assert "atomic export check" in str(loaded_json[0].content)

    events.clear()
    md_target = tmp_path / "conv.md"
    saved_md = await HistoryExporter.save(agent, str(md_target))
    assert saved_md == str(md_target)
    assert events == ["fsync", "replace"]
    if os.name == "posix":
        assert _mode(md_target) == 0o600
    loaded_md = load_messages(str(md_target))
    assert len(loaded_md) == 1
    assert "atomic export check" in str(loaded_md[0].content)
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.asyncio
async def test_history_exporter_cancelled_save_never_clobbers_newer_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest = tmp_path / "conversation.json"
    agent_stale = _stub_agent("stale cancelled history")
    agent_newer = _stub_agent("newer authoritative history")

    first_in_fsync = threading.Event()
    release_first = threading.Event()
    fsync_calls = 0
    calls_lock = threading.Lock()
    real_fsync = os.fsync

    def coordinated_fsync(fd: int) -> None:
        nonlocal fsync_calls
        with calls_lock:
            fsync_calls += 1
            call_num = fsync_calls
        real_fsync(fd)
        if call_num == 1:
            first_in_fsync.set()
            assert release_first.wait(timeout=5.0)

    monkeypatch.setattr(os, "fsync", coordinated_fsync)

    first_task = asyncio.create_task(HistoryExporter.save(agent_stale, str(dest)))
    assert await asyncio.to_thread(first_in_fsync.wait, 5.0)

    first_task.cancel()
    # Yield so HistoryExporter.save enters its cancellation handler and signals abort.
    await asyncio.sleep(0)

    await HistoryExporter.save(agent_newer, str(dest))

    release_first.set()
    with pytest.raises(asyncio.CancelledError):
        await first_task

    assert dest.is_file()
    loaded = load_messages(str(dest))
    assert len(loaded) == 1
    assert "newer authoritative history" in str(loaded[0].content)
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*.tmp")) == []


def test_write_terminal_pointer_atomic_0600_and_oserror_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    pointer = HcTerminalPointer(
        core_id="core-1",
        terminal_id="term-1",
        home_dir=tmp_path / ".fast-agent",
        session_id="sess-1",
        session_dir=tmp_path / ".fast-agent" / "sessions-v9" / "sess-1",
        instance="1" * 32,
        owner_digest="2" * 64,
        agent_name="main",
    )

    written = write_terminal_pointer(pointer)
    assert written is not None
    assert written.is_file()
    if os.name == "posix":
        assert _mode(written) == 0o600
    assert list(written.parent.glob("*.tmp")) == []

    loaded = read_terminal_pointer("core-1", "term-1")
    assert loaded is not None
    assert loaded.session_id == "sess-1"
    assert loaded.agent_name == "main"

    # OSError during atomic write returns None instead of raising.
    def fail_write(*args: Any, **kwargs: Any) -> None:
        raise OSError("permission denied")

    writer = (
        "fast_agent.session.journal._windows_terminal.publish"
        if sys.platform == "win32"
        else "fast_agent.session.terminal_pointers.atomic_write_json"
    )
    monkeypatch.setattr(writer, fail_write)
    assert write_terminal_pointer(pointer) is None


def test_concurrent_delete_and_reacquire_preserves_mutual_exclusion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-7: Namespace-guarded lock GC never breaks POSIX flock mutual exclusion on same session_id."""
    from fast_agent.session.session_manager import SessionManager

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    home_dir = tmp_path / ".fast-agent"
    session_id = "race-gc-session"

    mgr_a = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    mgr_b = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    mgr_c = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    errors: list[BaseException] = []
    stop = threading.Event()

    def _deleter_creator() -> None:
        try:
            for _ in range(8):
                try:
                    s = mgr_a.create_session_with_id(session_id)
                except SessionBusyError:
                    time.sleep(0.002)
                    continue
                # Verify 3rd manager cannot also acquire while mgr_a owns it.
                with pytest.raises(SessionBusyError):
                    mgr_c.load_session(session_id)
                assert s.delete() is True
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop.set()

    def _contender() -> None:
        try:
            while not stop.is_set():
                try:
                    s = mgr_b.create_session_with_id(session_id)
                except SessionBusyError:
                    time.sleep(0.001)
                    continue
                # While mgr_b holds lease, mgr_c must NEVER acquire it.
                with pytest.raises(SessionBusyError):
                    mgr_c.load_session(session_id)
                s.abort()
        except BaseException as exc:
            errors.append(exc)

    try:
        t1 = threading.Thread(target=_deleter_creator)
        t2 = threading.Thread(target=_contender)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)
        assert not t1.is_alive() and not t2.is_alive()
        assert errors == []

        # cleanup_lock_files refuses to unlink locks for an existing or owned directory.
        live = mgr_a.create_session_with_id(session_id)
        key = mgr_a._locks.lock_key_for(live.directory)
        mgr_a._locks.cleanup_lock_files(live.directory)
        assert list(mgr_a._locks.directory.glob(f"{key}.*")) != []
        assert mgr_c.is_session_owned(session_id) is True
        live.abort()
    finally:
        mgr_c.close()
        mgr_b.close()
        mgr_a.close()
