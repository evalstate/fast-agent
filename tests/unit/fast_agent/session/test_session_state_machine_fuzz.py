"""Executable state-machine fuzzer and core invariant contracts for session persistence.

Covers INV-1..INV-6 and INV-9 (WP-0.1) using only public APIs, observable on-disk
files, and OS lease exclusivity via a second ``SessionManager`` instance.
"""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import copy
import dataclasses
import json
import os
import random
import subprocess
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp.types import TextContent

from fast_agent import session as session_package
from fast_agent.history import history_exporter as history_exporter_module
from fast_agent.history.history_exporter import HistoryExporter
from fast_agent.mcp import prompt_serialization as prompt_serialization_module
from fast_agent.ptc.store import SandboxStore
from fast_agent.session import git_metadata as git_metadata_module
from fast_agent.session import session_manager as session_manager_module
from fast_agent.session import snapshot as snapshot_module
from fast_agent.session.identity import SessionSaveIdentity
from fast_agent.session.locking import SessionBusyError
from fast_agent.session.session_manager import Session, SessionManager, ptc_store_filename
from fast_agent.session.snapshot import (
    SessionExecutionSnapshot,
    SessionMcpTaskSnapshot,
    SessionSnapshot,
    SessionTerminalAttachmentSnapshot,
    load_session_snapshot,
    set_session_receipt_watermark,
)
from fast_agent.session.trajectory import (
    TrajectoryRecord,
    new_trajectory_id,
    save_trajectory_record,
)
from fast_agent.types import PromptMessageExtended

if TYPE_CHECKING:
    from collections.abc import Generator

    from fast_agent.interfaces import AgentProtocol


# ---------------------------------------------------------------------------
# Future-proof adapter layer (zero hard coupling to legacy compatibility views)
# ---------------------------------------------------------------------------


def _has_phase1_api() -> bool:
    return hasattr(SessionManager, "read_session") and hasattr(Session, "patch_snapshot")


def _session_id(obj: Any) -> str:
    direct_id = getattr(obj, "session_id", None)
    if isinstance(direct_id, str):
        return direct_id
    snap = getattr(obj, "snapshot", None)
    if snap is not None and isinstance(getattr(snap, "session_id", None), str):
        return cast("str", snap.session_id)
    raise TypeError(f"Cannot extract session_id from {type(obj)!r}")


def _read_disk_snapshot(session_dir: Path) -> SessionSnapshot:
    raw = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    return load_session_snapshot(raw)


def _read_session_snapshot(manager: SessionManager, session_id: str) -> SessionSnapshot | None:
    stored = manager.read_session(session_id)
    if stored is None:
        return None
    return stored.snapshot


def _list_session_ids(manager: SessionManager, *, include_empty: bool = True) -> list[str]:
    entries = manager.list_sessions(include_empty=include_empty)
    return [_session_id(entry) for entry in entries]


async def _close_session_cleanly(manager: SessionManager, session: Session) -> None:
    close_cleanly = getattr(session, "close_cleanly", None)
    if callable(close_cleanly):
        await close_cleanly()
        return
    await session.wait_for_history_save()
    manager.release_session(session)


def _abort_or_release(manager: SessionManager, session: Session) -> None:
    abort_fn = getattr(session, "abort", None)
    if callable(abort_fn):
        abort_fn()
        return
    manager.release_session(session)


def _patch_title(session: Session, title: str) -> None:
    patch_fn = getattr(session, "patch_snapshot", None)
    if callable(patch_fn):

        def _apply(snap: SessionSnapshot) -> None:
            snap.metadata.title = title

        patch_fn(_apply)
        return
    session.set_title(title)


def _patch_pinned(session: Session, pinned: bool) -> None:
    patch_fn = getattr(session, "patch_snapshot", None)
    if callable(patch_fn):

        def _apply(snap: SessionSnapshot) -> None:
            snap.metadata.pinned = pinned

        patch_fn(_apply)
        return
    session.set_pinned(pinned)


def _get_session_closed_error_type() -> type[BaseException]:
    err_cls = getattr(session_manager_module, "SessionClosedError", None) or getattr(
        session_package, "SessionClosedError", None
    )
    assert isinstance(err_cls, type) and issubclass(err_cls, BaseException), (
        "SessionClosedError not exported from fast_agent.session or fast_agent.session.session_manager"
    )
    return err_cls


def _patch_unowned_title(manager: SessionManager, session_id: str, title: str) -> None:
    def _apply(snap: SessionSnapshot) -> None:
        snap.metadata.title = title

    manager.patch_unowned(session_id, _apply)


# ---------------------------------------------------------------------------
# Lightweight stubs & deterministic helpers
# ---------------------------------------------------------------------------


class _StubConfig:
    model = "claude-sonnet-4-5"
    default_request_params = None
    source_path = None


class _StubAgent:
    def __init__(
        self,
        name: str = "main",
        *,
        history: list[PromptMessageExtended] | None = None,
        ptc_store: SandboxStore | None = None,
    ) -> None:
        self.name = name
        self.config = _StubConfig()
        self.message_history: list[PromptMessageExtended] = list(history or [])
        self.llm = None
        self.usage_accumulator = None
        self.instruction = ""
        self._ptc_store = ptc_store

    @property
    def ptc_store(self) -> SandboxStore | None:
        return self._ptc_store


def _user_message(text: str) -> PromptMessageExtended:
    return PromptMessageExtended(role="user", content=[TextContent(type="text", text=text)])


def _assistant_message(text: str) -> PromptMessageExtended:
    return PromptMessageExtended(role="assistant", content=[TextContent(type="text", text=text)])


def _make_git_metadata(cwd: Path, commit: str = "deadbeef1234") -> git_metadata_module.GitMetadata:
    resolved = str(cwd.resolve())
    return git_metadata_module.GitMetadata(
        cwd=resolved,
        repository_root=resolved,
        commit=commit,
        captured_at=datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc),
        branch="main",
        dirty=False,
    )


def _staging_files(base_dir: Path) -> list[Path]:
    staging = base_dir / ".staging"
    if not staging.exists():
        return []
    return list(staging.iterdir())


def _snapshot_dir_state(directory: Path) -> dict[str, bytes | None]:
    """Capture relative file bytes and directory entries under ``directory``."""
    state: dict[str, bytes | None] = {}
    if not directory.exists():
        return state
    for entry in sorted(directory.rglob("*")):
        rel = entry.relative_to(directory).as_posix()
        if entry.is_file():
            state[rel] = entry.read_bytes()
        elif entry.is_dir():
            state[f"{rel}/"] = None
    return state


def _make_trajectory_record(session_id: str) -> TrajectoryRecord:
    return TrajectoryRecord(
        trajectory_id=new_trajectory_id(),
        session_id=session_id,
        parent_agent_name=None,
        agent_name="main",
        template_agent_name=None,
        tool_name="subagent",
        parent_tool_call_id="tc-1",
        use_history=False,
        started_at="2026-12-11T12:00:00Z",
        completed_at="2026-12-11T12:00:01Z",
        tool_input_schema=None,
        tool_arguments=None,
        effective_tool_arguments=None,
        rendered_child_input="hi",
        messages=[_user_message("hi"), _assistant_message("hello")],
    )


class _Stage2Barrier:
    """Bounded, loop-safe Stage-2 staging barrier compatible with both HEAD and WP-1.

    Supports pausing Stage-2 staging regardless of whether persistence uses:
    - ``HistoryExporter.save`` (async, HEAD and optionally WP-1),
    - worker-thread ``capture_git_metadata`` (non-checkpoint Stage-2 in WP-1), or
    - worker-thread ``to_json_bytes`` (direct atomic_io staging in WP-1).
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        loop_thread_id: int,
        *,
        timeout: float = 5.0,
    ) -> None:
        self._loop = loop
        self._loop_thread_id = loop_thread_id
        self._timeout = timeout
        self._lock = threading.Lock()
        self._paused_once = False
        self._started_async = asyncio.Event()
        self._release_async = asyncio.Event()
        self._release_thread = threading.Event()

    def _claim_pause(self) -> bool:
        with self._lock:
            if self._paused_once:
                return False
            self._paused_once = True
            return True

    def _signal_started(self) -> None:
        if threading.get_ident() == self._loop_thread_id:
            self._started_async.set()
        else:
            try:
                self._loop.call_soon_threadsafe(self._started_async.set)
            except RuntimeError:
                pass

    async def wait_started(self, timeout: float | None = None) -> None:
        await asyncio.wait_for(
            self._started_async.wait(),
            timeout=self._timeout if timeout is None else timeout,
        )

    def release(self) -> None:
        self._release_thread.set()
        if threading.get_ident() == self._loop_thread_id:
            self._release_async.set()
        else:
            try:
                self._loop.call_soon_threadsafe(self._release_async.set)
            except RuntimeError:
                pass

    def pause_worker_thread_if_applicable(self) -> None:
        if threading.get_ident() == self._loop_thread_id:
            return
        if self._claim_pause():
            self._signal_started()
            self._release_thread.wait(timeout=self._timeout)

    async def pause_async_if_applicable(self) -> None:
        if self._claim_pause():
            self._signal_started()
            await asyncio.wait_for(self._release_async.wait(), timeout=self._timeout)


@contextlib.contextmanager
def _pause_stage2(
    monkeypatch: pytest.MonkeyPatch,
    *,
    match_agent_name: str | None = None,
    timeout: float = 5.0,
) -> Generator[_Stage2Barrier]:
    """Temporarily pause the first matching Stage-2 staging operation via monkeypatch.context()."""
    loop = asyncio.get_running_loop()
    barrier = _Stage2Barrier(loop, threading.get_ident(), timeout=timeout)

    real_export_save = HistoryExporter.save
    real_to_json_bytes = prompt_serialization_module.to_json_bytes
    real_capture_git = git_metadata_module.capture_git_metadata

    async def _wrapped_export_save(
        agent: AgentProtocol,
        filename: str | None = None,
        *,
        compact: bool = False,
    ) -> str:
        agent_name = getattr(agent, "name", None)
        if match_agent_name is None or agent_name == match_agent_name:
            await barrier.pause_async_if_applicable()
        return await real_export_save(agent, filename, compact=compact)

    def _wrapped_to_json_bytes(*args: Any, **kwargs: Any) -> bytes:
        barrier.pause_worker_thread_if_applicable()
        return real_to_json_bytes(*args, **kwargs)

    def _wrapped_capture_git(cwd: Path) -> git_metadata_module.GitMetadata | None:
        barrier.pause_worker_thread_if_applicable()
        return real_capture_git(cwd)

    with monkeypatch.context() as mp:
        mp.setattr(HistoryExporter, "save", _wrapped_export_save)
        mp.setattr(prompt_serialization_module, "to_json_bytes", _wrapped_to_json_bytes)
        if hasattr(history_exporter_module, "to_json_bytes"):
            mp.setattr(history_exporter_module, "to_json_bytes", _wrapped_to_json_bytes)
        if hasattr(session_manager_module, "to_json_bytes"):
            mp.setattr(session_manager_module, "to_json_bytes", _wrapped_to_json_bytes)
        mp.setattr(git_metadata_module, "capture_git_metadata", _wrapped_capture_git)
        if hasattr(session_manager_module, "capture_git_metadata"):
            mp.setattr(session_manager_module, "capture_git_metadata", _wrapped_capture_git)
        try:
            yield barrier
        finally:
            barrier.release()


# ---------------------------------------------------------------------------
# Reference Oracle & Deterministic 100-Seed State-Machine Fuzzer
# ---------------------------------------------------------------------------


@dataclass
class _AgentOracle:
    history_file: str | None = None
    ptc_store_file: str | None = None
    resolved_prompt: str | None = None


@dataclass
class _SessionOracle:
    session_id: str
    directory: Path
    open_handle: Session | None = None
    deleted: bool = False
    title: str | None = None
    is_pinned: bool = False
    last_user_prompt: str | None = None
    cwd: str | None = None
    watermark: dict[str, int] = field(default_factory=dict)
    agents: dict[str, _AgentOracle] = field(default_factory=dict)


def _assert_session_disk_matches_oracle(oracle: _SessionOracle) -> None:
    if oracle.deleted:
        assert not oracle.directory.exists(), (
            f"Deleted session directory resurrected: {oracle.directory}"
        )
        return

    session_json = oracle.directory / "session.json"
    assert session_json.is_file(), f"Missing session.json for {oracle.session_id}"
    snap = _read_disk_snapshot(oracle.directory)
    assert snap.session_id == oracle.session_id
    assert snap.metadata.title == oracle.title, (
        f"Title mismatch for {oracle.session_id}: disk={snap.metadata.title!r} "
        f"oracle={oracle.title!r}"
    )
    assert snap.metadata.pinned is oracle.is_pinned, (
        f"Pinned mismatch for {oracle.session_id}: disk={snap.metadata.pinned!r} "
        f"oracle={oracle.is_pinned!r}"
    )
    if oracle.last_user_prompt is not None:
        assert snap.metadata.last_user_prompt == oracle.last_user_prompt, (
            f"last_user_prompt mismatch for {oracle.session_id}: "
            f"disk={snap.metadata.last_user_prompt!r} oracle={oracle.last_user_prompt!r}"
        )
    if oracle.cwd is not None:
        assert snap.continuation.cwd == oracle.cwd, (
            f"cwd mismatch for {oracle.session_id}: disk={snap.continuation.cwd!r} "
            f"oracle={oracle.cwd!r}"
        )
    assert snap.analysis.receipt_watermark == oracle.watermark, (
        f"receipt_watermark mismatch for {oracle.session_id}: "
        f"disk={snap.analysis.receipt_watermark!r} oracle={oracle.watermark!r}"
    )

    for agent_name, agent_oracle in oracle.agents.items():
        assert agent_name in snap.continuation.agents, (
            f"Missing agent {agent_name!r} in continuation.agents for {oracle.session_id}"
        )
        disk_agent = snap.continuation.agents[agent_name]
        assert disk_agent.history_file == agent_oracle.history_file, (
            f"history_file mismatch for {oracle.session_id}/{agent_name}: "
            f"disk={disk_agent.history_file!r} oracle={agent_oracle.history_file!r}"
        )
        assert disk_agent.ptc_store_file == agent_oracle.ptc_store_file, (
            f"ptc_store_file mismatch for {oracle.session_id}/{agent_name}: "
            f"disk={disk_agent.ptc_store_file!r} oracle={agent_oracle.ptc_store_file!r}"
        )
        if agent_oracle.resolved_prompt is not None:
            assert disk_agent.resolved_prompt == agent_oracle.resolved_prompt, (
                f"resolved_prompt mismatch for {oracle.session_id}/{agent_name}: "
                f"disk={disk_agent.resolved_prompt!r} oracle={agent_oracle.resolved_prompt!r}"
            )
        if agent_oracle.history_file is not None:
            history_path = oracle.directory / agent_oracle.history_file
            assert history_path.is_file(), f"Missing history file {history_path}"
            json.loads(history_path.read_text(encoding="utf-8"))
        if agent_oracle.ptc_store_file is not None:
            ptc_path = oracle.directory / agent_oracle.ptc_store_file
            assert ptc_path.is_file(), f"Missing ptc store file {ptc_path}"
            json.loads(ptc_path.read_text(encoding="utf-8"))


async def _assert_lease_exclusivity(
    probe_manager: SessionManager,
    oracle: _SessionOracle,
) -> None:
    if oracle.deleted:
        assert probe_manager.load_session(oracle.session_id) is None
        return
    if oracle.open_handle is not None:
        with pytest.raises(SessionBusyError):
            probe_manager.load_session(oracle.session_id)
    else:
        loaded = probe_manager.load_session(oracle.session_id)
        assert loaded is not None, f"Expected closed session {oracle.session_id} to be loadable"
        await _close_session_cleanly(probe_manager, loaded)


async def _run_fuzzer_seed(
    seed: int,
    base_tmp: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(seed)
    workspace = base_tmp / f"seed_{seed}"
    workspace.mkdir(parents=True, exist_ok=True)
    home = workspace / ".fast-agent"

    manager = SessionManager(
        cwd=workspace,
        home_override=home,
        respect_env_override=False,
        retain_multiple=True,
    )
    probe_manager = SessionManager(
        cwd=workspace,
        home_override=home,
        respect_env_override=False,
        retain_multiple=True,
    )

    oracles: dict[str, _SessionOracle] = {}
    stores: dict[tuple[str, str], SandboxStore] = {}
    agents: dict[tuple[str, str], _StubAgent] = {}
    step_counter = 0

    def _get_agent(sid: str, agent_name: str) -> _StubAgent:
        key = (sid, agent_name)
        if key not in agents:
            store = SandboxStore()
            stores[key] = store
            agents[key] = _StubAgent(name=agent_name, ptc_store=store)
        return agents[key]

    def _open_oracles() -> list[_SessionOracle]:
        return [o for o in oracles.values() if not o.deleted and o.open_handle is not None]

    def _closed_oracles() -> list[_SessionOracle]:
        return [o for o in oracles.values() if not o.deleted and o.open_handle is None]

    def _live_oracles() -> list[_SessionOracle]:
        return [o for o in oracles.values() if not o.deleted]

    try:
        # Always start with one created session.
        ops = [
            "create",
            "load",
            "save_turn_a",
            "save_turn_b",
            "save_concurrent_ab",
            "save_checkpoint",
            "cancel_save",
            "save_with_concurrent_patch",
            "set_title",
            "set_pinned",
            "persist_watermark",
            "patch_unowned_title",
            "fork",
            "close_cleanly",
            "close_cleanly_with_inflight",
            "abort_or_release",
            "abort_with_inflight",
            "delete",
            "delete_with_inflight",
            "list_sessions",
            "read_session",
        ]

        total_steps = 12
        for step in range(total_steps):
            step_counter += 1
            op = "create" if not _live_oracles() else rng.choice(ops)
            touched: list[_SessionOracle] = []

            if op == "create":
                title = f"seed-{seed}-t-{step}" if rng.random() < 0.5 else None
                sess = manager.create_session(name=title)
                sid = _session_id(sess)
                oracle = _SessionOracle(
                    session_id=sid,
                    directory=sess.directory,
                    open_handle=sess,
                    title=title,
                )
                oracles[sid] = oracle
                touched.append(oracle)

            elif op == "load":
                closed = _closed_oracles()
                if closed:
                    oracle = rng.choice(closed)
                    loaded = manager.load_session(oracle.session_id)
                    assert loaded is not None
                    oracle.open_handle = loaded
                    touched.append(oracle)

            elif op in ("save_turn_a", "save_turn_b", "save_checkpoint"):
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    agent_name = (
                        "agent_a"
                        if op == "save_turn_a"
                        else (
                            "agent_b" if op == "save_turn_b" else rng.choice(["agent_a", "agent_b"])
                        )
                    )
                    agent_a = _get_agent(oracle.session_id, "agent_a")
                    agent_b = _get_agent(oracle.session_id, "agent_b")
                    target_agent = agent_a if agent_name == "agent_a" else agent_b
                    prompt_text = f"u-{seed}-{step}-{agent_name}"
                    target_agent.message_history.append(_user_message(prompt_text))
                    target_agent.message_history.append(_assistant_message(f"a-{step}"))
                    use_ptc = rng.random() < 0.6
                    if use_ptc:
                        await stores[(oracle.session_id, agent_name)].functions()["store"](
                            f"k_{step}", f"v_{step}"
                        )
                    resolved_prompt = f"sys-{agent_name}-{step}"
                    is_ckpt = op == "save_checkpoint"
                    await oracle.open_handle.save_history(
                        cast("AgentProtocol", target_agent),
                        agent_registry={
                            "agent_a": cast("AgentProtocol", agent_a),
                            "agent_b": cast("AgentProtocol", agent_b),
                        },
                        identity=SessionSaveIdentity(
                            manager=manager,
                            session=oracle.open_handle,
                            created=False,
                            acp_session_id=None,
                            session_cwd=workspace,
                            session_store_scope="workspace",
                            session_store_cwd=workspace,
                        ),
                        resolved_prompts={agent_name: resolved_prompt},
                        checkpoint=is_ckpt,
                    )
                    has_ptc = len(stores[(oracle.session_id, agent_name)]) > 0
                    oracle.agents[agent_name] = _AgentOracle(
                        history_file=f"history_{agent_name}.json",
                        ptc_store_file=ptc_store_filename(agent_name) if has_ptc else None,
                        resolved_prompt=resolved_prompt,
                    )
                    oracle.last_user_prompt = prompt_text
                    oracle.cwd = str(workspace.resolve())
                    touched.append(oracle)

            elif op == "save_concurrent_ab":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    agent_a = _get_agent(oracle.session_id, "agent_a")
                    agent_b = _get_agent(oracle.session_id, "agent_b")
                    agent_a.message_history.append(_user_message(f"ca-{seed}-{step}"))
                    agent_a.message_history.append(_assistant_message("ra"))
                    agent_b.message_history.append(_user_message(f"cb-{seed}-{step}"))
                    agent_b.message_history.append(_assistant_message("rb"))
                    await stores[(oracle.session_id, "agent_a")].functions()["store"]("a", step)
                    await stores[(oracle.session_id, "agent_b")].functions()["store"]("b", step)
                    reg = {
                        "agent_a": cast("AgentProtocol", agent_a),
                        "agent_b": cast("AgentProtocol", agent_b),
                    }
                    ident = SessionSaveIdentity(
                        manager=manager,
                        session=oracle.open_handle,
                        created=False,
                        acp_session_id=None,
                        session_cwd=workspace,
                        session_store_scope="workspace",
                        session_store_cwd=workspace,
                    )
                    await asyncio.gather(
                        oracle.open_handle.save_history(
                            cast("AgentProtocol", agent_a),
                            agent_registry=reg,
                            identity=ident,
                            resolved_prompts={"agent_a": f"pa-{step}"},
                        ),
                        oracle.open_handle.save_history(
                            cast("AgentProtocol", agent_b),
                            agent_registry=reg,
                            identity=ident,
                            resolved_prompts={"agent_b": f"pb-{step}"},
                        ),
                    )
                    oracle.agents["agent_a"] = _AgentOracle(
                        history_file="history_agent_a.json",
                        ptc_store_file=ptc_store_filename("agent_a"),
                        resolved_prompt=f"pa-{step}",
                    )
                    oracle.agents["agent_b"] = _AgentOracle(
                        history_file="history_agent_b.json",
                        ptc_store_file=ptc_store_filename("agent_b"),
                        resolved_prompt=f"pb-{step}",
                    )
                    # Either agent's user prompt may win as last_user_prompt depending on order.
                    oracle.last_user_prompt = None
                    oracle.cwd = str(workspace.resolve())
                    touched.append(oracle)

            elif op == "cancel_save":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    agent_a = _get_agent(oracle.session_id, "agent_a")
                    saved_history_snapshot = list(agent_a.message_history)
                    agent_a.message_history.append(_user_message(f"cancelled-{step}"))
                    with _pause_stage2(monkeypatch, match_agent_name="agent_a") as barrier:
                        task = asyncio.create_task(
                            oracle.open_handle.save_history(cast("AgentProtocol", agent_a))
                        )
                        try:
                            await barrier.wait_started()
                            task.cancel()
                            barrier.release()
                            with pytest.raises(asyncio.CancelledError):
                                await asyncio.wait_for(task, timeout=5.0)
                        finally:
                            barrier.release()
                            if not task.done():
                                task.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await asyncio.wait_for(task, timeout=5.0)
                    agent_a.message_history = saved_history_snapshot
                    touched.append(oracle)

            elif op == "save_with_concurrent_patch":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    agent_a = _get_agent(oracle.session_id, "agent_a")
                    prompt_text = f"conc-patch-{seed}-{step}"
                    agent_a.message_history.append(_user_message(prompt_text))
                    agent_a.message_history.append(_assistant_message(f"ra-{step}"))
                    patched_title = f"stage2-title-{seed}-{step}"
                    with _pause_stage2(monkeypatch, match_agent_name="agent_a") as barrier:
                        task = asyncio.create_task(
                            oracle.open_handle.save_history(
                                cast("AgentProtocol", agent_a),
                                resolved_prompts={"agent_a": f"sp-{step}"},
                            )
                        )
                        try:
                            await barrier.wait_started()
                            _patch_title(oracle.open_handle, patched_title)
                            barrier.release()
                            await asyncio.wait_for(task, timeout=5.0)
                        finally:
                            barrier.release()
                            if not task.done():
                                task.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await asyncio.wait_for(task, timeout=5.0)
                    has_ptc = len(stores[(oracle.session_id, "agent_a")]) > 0
                    oracle.agents["agent_a"] = _AgentOracle(
                        history_file="history_agent_a.json",
                        ptc_store_file=ptc_store_filename("agent_a") if has_ptc else None,
                        resolved_prompt=f"sp-{step}",
                    )
                    oracle.title = patched_title
                    oracle.last_user_prompt = prompt_text
                    touched.append(oracle)

            elif op == "set_title":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    new_title = f"title-{seed}-{step}"
                    _patch_title(oracle.open_handle, new_title)
                    oracle.title = new_title
                    touched.append(oracle)

            elif op == "set_pinned":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    new_pinned = not oracle.is_pinned
                    _patch_pinned(oracle.open_handle, new_pinned)
                    oracle.is_pinned = new_pinned
                    touched.append(oracle)

            elif op == "persist_watermark":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    wm: dict[str, int] = {} if rng.random() < 0.4 else {f"c{step}": step}
                    oracle.open_handle.persist_receipt_watermark(wm)
                    oracle.watermark = dict(wm)
                    touched.append(oracle)

            elif op == "patch_unowned_title":
                closed = _closed_oracles()
                if closed:
                    oracle = rng.choice(closed)
                    new_title = f"unowned-{seed}-{step}"
                    _patch_unowned_title(manager, oracle.session_id, new_title)
                    assert _read_disk_snapshot(oracle.directory).metadata.title == new_title
                    assert not manager.owns_session(oracle.session_id)
                    oracle.title = new_title
                    touched.append(oracle)

            elif op == "fork":
                live = _live_oracles()
                if live:
                    src = rng.choice(live)
                    fork_title = f"fork-{seed}-{step}"
                    forked = manager.fork_session(src.session_id, title=fork_title)
                    assert forked is not None
                    fid = _session_id(forked)
                    fork_agents = {
                        k: _AgentOracle(
                            history_file=v.history_file,
                            ptc_store_file=v.ptc_store_file,
                            resolved_prompt=v.resolved_prompt,
                        )
                        for k, v in src.agents.items()
                    }
                    fork_oracle = _SessionOracle(
                        session_id=fid,
                        directory=forked.directory,
                        open_handle=forked,
                        title=fork_title,
                        is_pinned=src.is_pinned,
                        last_user_prompt=src.last_user_prompt,
                        cwd=src.cwd,
                        watermark={},  # INV-9: fork clears receipt_watermark
                        agents=fork_agents,
                    )
                    oracles[fid] = fork_oracle
                    touched.append(fork_oracle)

            elif op == "close_cleanly":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    await _close_session_cleanly(manager, oracle.open_handle)
                    oracle.open_handle = None
                    touched.append(oracle)

            elif op == "close_cleanly_with_inflight":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    handle = oracle.open_handle
                    agent_a = _get_agent(oracle.session_id, "agent_a")
                    p1 = f"drain1-{seed}-{step}"
                    p2 = f"drain2-{seed}-{step}"
                    agent_a.message_history.append(_user_message(p1))
                    agent_a.message_history.append(_assistant_message("d1"))
                    with _pause_stage2(monkeypatch, match_agent_name="agent_a") as barrier:
                        t1 = asyncio.create_task(
                            handle.save_history(
                                cast("AgentProtocol", agent_a),
                                resolved_prompts={"agent_a": f"dp1-{step}"},
                            )
                        )
                        t2: asyncio.Task[str | None] | None = None
                        close_task: asyncio.Task[None] | None = None
                        try:
                            await barrier.wait_started()
                            agent_a.message_history.append(_user_message(p2))
                            agent_a.message_history.append(_assistant_message("d2"))
                            t2 = asyncio.create_task(
                                handle.save_history(
                                    cast("AgentProtocol", agent_a),
                                    resolved_prompts={"agent_a": f"dp2-{step}"},
                                )
                            )
                            await asyncio.sleep(0)
                            close_task = asyncio.create_task(
                                _close_session_cleanly(manager, handle)
                            )
                            await asyncio.sleep(0)
                            barrier.release()
                            await asyncio.wait_for(
                                asyncio.gather(t1, t2, close_task),
                                timeout=5.0,
                            )
                        finally:
                            barrier.release()
                            for pending in (t1, t2, close_task):
                                if pending is not None and not pending.done():
                                    pending.cancel()
                                    with contextlib.suppress(asyncio.CancelledError):
                                        await asyncio.wait_for(pending, timeout=5.0)
                    has_ptc = len(stores[(oracle.session_id, "agent_a")]) > 0
                    oracle.agents["agent_a"] = _AgentOracle(
                        history_file="history_agent_a.json",
                        ptc_store_file=ptc_store_filename("agent_a") if has_ptc else None,
                        resolved_prompt=f"dp2-{step}",
                    )
                    oracle.last_user_prompt = p2
                    oracle.open_handle = None
                    touched.append(oracle)

            elif op == "abort_or_release":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    _abort_or_release(manager, oracle.open_handle)
                    oracle.open_handle = None
                    touched.append(oracle)

            elif op == "abort_with_inflight":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    handle = oracle.open_handle
                    agent_a = _get_agent(oracle.session_id, "agent_a")
                    saved_hist = list(agent_a.message_history)
                    agent_a.message_history.append(_user_message(f"abort1-{seed}-{step}"))
                    with _pause_stage2(monkeypatch, match_agent_name="agent_a") as barrier:
                        t1 = asyncio.create_task(
                            handle.save_history(cast("AgentProtocol", agent_a))
                        )
                        t2: asyncio.Task[str | None] | None = None
                        try:
                            await barrier.wait_started()
                            agent_a.message_history.append(_user_message(f"abort2-{seed}-{step}"))
                            t2 = asyncio.create_task(
                                handle.save_history(cast("AgentProtocol", agent_a))
                            )
                            await asyncio.sleep(0)
                            _abort_or_release(manager, handle)
                            barrier.release()
                            results = await asyncio.wait_for(
                                asyncio.gather(t1, t2, return_exceptions=True),
                                timeout=5.0,
                            )
                            for res in results:
                                if isinstance(res, BaseException):
                                    assert isinstance(res, asyncio.CancelledError), (
                                        f"Unexpected error on aborted save: {res!r}"
                                    )
                            # Queued save #2 must NOT have committed.
                            assert (
                                _read_disk_snapshot(oracle.directory).metadata.last_user_prompt
                                != f"abort2-{seed}-{step}"
                            )
                        finally:
                            barrier.release()
                            for pending in (t1, t2):
                                if pending is not None and not pending.done():
                                    pending.cancel()
                                    with contextlib.suppress(asyncio.CancelledError):
                                        await asyncio.wait_for(pending, timeout=5.0)
                    agent_a.message_history = saved_hist
                    oracle.open_handle = None
                    touched.append(oracle)

            elif op == "delete":
                live = _live_oracles()
                if live:
                    oracle = rng.choice(live)
                    if oracle.open_handle is not None:
                        oracle.open_handle.delete()
                    else:
                        assert manager.delete_session(oracle.session_id)
                    oracle.open_handle = None
                    oracle.deleted = True
                    touched.append(oracle)

            elif op == "delete_with_inflight":
                opened = _open_oracles()
                if opened:
                    oracle = rng.choice(opened)
                    assert oracle.open_handle is not None
                    handle = oracle.open_handle
                    agent_a = _get_agent(oracle.session_id, "agent_a")
                    agent_a.message_history.append(_user_message(f"del1-{seed}-{step}"))
                    with _pause_stage2(monkeypatch, match_agent_name="agent_a") as barrier:
                        t1 = asyncio.create_task(
                            handle.save_history(cast("AgentProtocol", agent_a))
                        )
                        t2: asyncio.Task[str | None] | None = None
                        try:
                            await barrier.wait_started()
                            agent_a.message_history.append(_user_message(f"del2-{seed}-{step}"))
                            t2 = asyncio.create_task(
                                handle.save_history(cast("AgentProtocol", agent_a))
                            )
                            await asyncio.sleep(0)
                            handle.delete()
                            barrier.release()
                            results = await asyncio.wait_for(
                                asyncio.gather(t1, t2, return_exceptions=True),
                                timeout=5.0,
                            )
                            for res in results:
                                if isinstance(res, BaseException):
                                    assert isinstance(res, asyncio.CancelledError), (
                                        f"Unexpected error on deleted save: {res!r}"
                                    )
                        finally:
                            barrier.release()
                            for pending in (t1, t2):
                                if pending is not None and not pending.done():
                                    pending.cancel()
                                    with contextlib.suppress(asyncio.CancelledError):
                                        await asyncio.wait_for(pending, timeout=5.0)
                    oracle.open_handle = None
                    oracle.deleted = True
                    touched.append(oracle)

            elif op == "list_sessions":
                listed = set(_list_session_ids(manager, include_empty=True))
                expected = {o.session_id for o in _live_oracles()}
                assert listed == expected, f"list_sessions mismatch: {listed} != {expected}"

            elif op == "read_session":
                live = _live_oracles()
                if live:
                    oracle = rng.choice(live)
                    snap = _read_session_snapshot(manager, oracle.session_id)
                    assert snap is not None
                    assert snap.session_id == oracle.session_id
                    assert snap.metadata.title == oracle.title
                    assert snap.metadata.pinned is oracle.is_pinned
                    touched.append(oracle)

            # Post-step invariant assertions (a)-(d):
            assert _staging_files(manager.base_dir) == [], (
                f"Leftover .staging/ files after {op} (seed={seed}, step={step})"
            )
            for o in oracles.values():
                _assert_session_disk_matches_oracle(o)
            for o in touched:
                await _assert_lease_exclusivity(probe_manager, o)

        # End-of-seed full lease sweep across all tracked sessions.
        for o in oracles.values():
            await _assert_lease_exclusivity(probe_manager, o)
    finally:
        probe_manager.close()
        manager.close()


@pytest.mark.asyncio
async def test_state_machine_fuzzer_100_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-1..INV-6, INV-9: 100-seed deterministic model checker against reference oracle."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )
    from fast_agent.session.locking import SessionLockStore

    orig_acquire_owner = SessionLockStore.acquire_owner

    def _fast_acquire_owner(
        self: SessionLockStore,
        target: Any,
        *,
        started_at: str,
        surface: str | None,
        token: str,
        timeout: float = 0.0,
        session_id: str | None = None,
    ) -> Any:
        del timeout
        return orig_acquire_owner(
            self,
            target,
            started_at=started_at,
            surface=surface,
            token=token,
            timeout=0.0,
            session_id=session_id,
        )

    for seed in range(100):
        if seed < 3:
            await _run_fuzzer_seed(seed, tmp_path, monkeypatch)
        else:
            with monkeypatch.context() as mp:
                mp.setattr(os, "fsync", lambda _fd: None)
                mp.setattr(SessionLockStore, "acquire_owner", _fast_acquire_owner)
                await _run_fuzzer_seed(seed, tmp_path, mp)


# ---------------------------------------------------------------------------
# Focused Deterministic Invariant Contracts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_1_metadata_mutations_do_not_clobber_fresh_save_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-1: set_title/set_pinned/set_last_user_prompt must not overwrite fresh git/cwd/agent."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(snapshot_module, "_git_aware_enabled", lambda: True)

    current_commit = "commit-1111"
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd, commit=current_commit),
    )

    cwd_one = tmp_path / "ws1"
    cwd_two = tmp_path / "ws2"
    cwd_one.mkdir()
    cwd_two.mkdir()
    home = tmp_path / ".fast-agent"

    manager = SessionManager(cwd=cwd_one, home_override=home, respect_env_override=False)
    try:
        session = manager.create_session()
        sid = _session_id(session)
        agent_a = _StubAgent(
            name="agent_a",
            history=[_user_message("turn 1"), _assistant_message("reply 1")],
        )
        await session.save_history(
            cast("AgentProtocol", agent_a),
            identity=SessionSaveIdentity(
                manager=manager,
                session=session,
                created=True,
                acp_session_id=None,
                session_cwd=cwd_one,
                session_store_scope="workspace",
                session_store_cwd=cwd_one,
            ),
        )
        await _close_session_cleanly(manager, session)

        # Reload session so in-memory handle state starts at turn 1 (agent_a, commit-1111, cwd_one).
        reloaded = manager.load_session(sid)
        assert reloaded is not None

        current_commit = "commit-2222"
        agent_b = _StubAgent(
            name="agent_b",
            history=[_user_message("turn 2"), _assistant_message("reply 2")],
        )
        await reloaded.save_history(
            cast("AgentProtocol", agent_b),
            identity=SessionSaveIdentity(
                manager=manager,
                session=reloaded,
                created=False,
                acp_session_id=None,
                session_cwd=cwd_two,
                session_store_scope="workspace",
                session_store_cwd=cwd_one,
            ),
        )

        # Mutate metadata on the handle; fresh save fields must remain intact.
        _patch_title(reloaded, "Important Session")
        _patch_pinned(reloaded, True)
        reloaded.set_last_user_prompt("follow-up prompt")

        snap = _read_disk_snapshot(reloaded.directory)
        assert snap.metadata.title == "Important Session"
        assert snap.metadata.pinned is True
        assert snap.metadata.last_user_prompt == "follow-up prompt"
        assert snap.continuation.active_agent == "agent_b"
        assert snap.continuation.cwd == str(cwd_two.resolve())
        assert snap.continuation.git is not None
        assert snap.continuation.git.current is not None
        assert snap.continuation.git.current.commit == "commit-2222"
        assert snap.continuation.agents["agent_a"].history_file == "history_agent_a.json"
        assert snap.continuation.agents["agent_b"].history_file == "history_agent_b.json"
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_p0_2_queued_multi_agent_save_preserves_sibling_agent_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-2: Queued save #2 (agent_b) must preserve agent_a's committed history & PTC store."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        session = manager.create_session()
        store_a = SandboxStore()
        store_b = SandboxStore()
        await store_a.functions()["store"]("a_key", "a_val")
        await store_b.functions()["store"]("b_key", "b_val")

        agent_a = _StubAgent(
            name="agent_a",
            history=[_user_message("hello a"), _assistant_message("hi a")],
            ptc_store=store_a,
        )
        agent_b = _StubAgent(
            name="agent_b",
            history=[_user_message("hello b"), _assistant_message("hi b")],
            ptc_store=store_b,
        )
        registry = {
            "agent_a": cast("AgentProtocol", agent_a),
            "agent_b": cast("AgentProtocol", agent_b),
        }

        with _pause_stage2(monkeypatch, match_agent_name="agent_a") as barrier:
            task1 = asyncio.create_task(
                session.save_history(
                    cast("AgentProtocol", agent_a),
                    agent_registry=registry,
                )
            )
            task2: asyncio.Task[str | None] | None = None
            try:
                await barrier.wait_started()

                # Enqueue save #2 while save #1 is paused in staging.
                task2 = asyncio.create_task(
                    session.save_history(
                        cast("AgentProtocol", agent_b),
                        agent_registry=registry,
                    )
                )
                await asyncio.sleep(0)

                barrier.release()
                await asyncio.wait_for(asyncio.gather(task1, task2), timeout=5.0)
            finally:
                barrier.release()
                for pending in (task1, task2):
                    if pending is not None and not pending.done():
                        pending.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.wait_for(pending, timeout=5.0)

        snap = _read_disk_snapshot(session.directory)
        assert snap.continuation.agents["agent_a"].history_file == "history_agent_a.json"
        assert snap.continuation.agents["agent_a"].ptc_store_file == ptc_store_filename("agent_a")
        assert snap.continuation.agents["agent_b"].history_file == "history_agent_b.json"
        assert snap.continuation.agents["agent_b"].ptc_store_file == ptc_store_filename("agent_b")
        assert (session.directory / "history_agent_a.json").is_file()
        assert (session.directory / ptc_store_filename("agent_a")).is_file()
        assert (session.directory / "history_agent_b.json").is_file()
        assert (session.directory / ptc_store_filename("agent_b")).is_file()
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_inv4_checkpoint_save_invokes_zero_git_subprocesses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-4: save_history(..., checkpoint=True) must invoke zero git subprocesses."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(snapshot_module, "_git_aware_enabled", lambda: True)

    git_calls: list[Path] = []
    subprocess_calls: list[Any] = []

    def _spy_git(cwd: Path) -> git_metadata_module.GitMetadata:
        git_calls.append(cwd)
        return _make_git_metadata(cwd)

    real_subprocess_run = subprocess.run

    def _spy_subprocess_run(*args: Any, **kwargs: Any) -> Any:
        subprocess_calls.append(args)
        return real_subprocess_run(*args, **kwargs)

    monkeypatch.setattr(git_metadata_module, "capture_git_metadata", _spy_git)
    monkeypatch.setattr(subprocess, "run", _spy_subprocess_run)

    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        session = manager.create_session()
        agent = _StubAgent(history=[_user_message("turn 1"), _assistant_message("reply 1")])
        # Initial full save captures git provenance once.
        await session.save_history(cast("AgentProtocol", agent), checkpoint=False)
        git_calls.clear()
        subprocess_calls.clear()

        # Subsequent checkpoint save must reuse cached git state with zero subprocesses.
        agent.message_history.append(_user_message("turn 2"))
        await session.save_history(cast("AgentProtocol", agent), checkpoint=True)

        assert git_calls == [], f"Expected zero capture_git_metadata calls, got {git_calls}"
        assert subprocess_calls == [], f"Expected zero subprocess.run calls, got {subprocess_calls}"
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_inv4_stage1_does_not_block_event_loop_with_git_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-4: capture_git_metadata must run off the event loop thread in Stage 2, never Stage 1."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(snapshot_module, "_git_aware_enabled", lambda: True)

    loop_thread_id = threading.get_ident()
    git_thread_ids: list[int] = []

    def _spy_git(cwd: Path) -> git_metadata_module.GitMetadata:
        git_thread_ids.append(threading.get_ident())
        return _make_git_metadata(cwd)

    monkeypatch.setattr(git_metadata_module, "capture_git_metadata", _spy_git)

    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        session = manager.create_session()
        agent = _StubAgent(history=[_user_message("turn 1"), _assistant_message("reply 1")])
        await session.save_history(cast("AgentProtocol", agent), checkpoint=False)

        assert git_thread_ids, "Expected capture_git_metadata to be invoked on non-checkpoint save"
        assert all(tid != loop_thread_id for tid in git_thread_ids), (
            "capture_git_metadata ran synchronously on the asyncio event loop thread"
        )
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_inv4_stage1_performs_zero_session_json_reads_before_save_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-4: Stage-1 (CAPTURED) must perform zero reads of session.json before acquiring _SaveGate."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        session = manager.create_session()
        agent_a = _StubAgent(
            name="agent_a",
            history=[_user_message("turn 1"), _assistant_message("reply 1")],
        )
        agent_b = _StubAgent(
            name="agent_b",
            history=[_user_message("turn 2"), _assistant_message("reply 2")],
        )
        session_json_path = (session.directory / "session.json").resolve()

        with _pause_stage2(monkeypatch, match_agent_name="agent_a") as barrier:
            task1 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent_a)))
            task2: asyncio.Task[str | None] | None = None
            try:
                await barrier.wait_started()

                # Save #1 now holds _SaveGate in Stage 2. Spy on all reads of session.json
                # while save #2 runs Stage 1 (CAPTURED) and queues behind _SaveGate.
                session_json_reads = 0
                real_read_text = Path.read_text
                real_read_bytes = Path.read_bytes
                real_path_open = Path.open
                real_builtin_open = builtins.open

                def _is_session_json(candidate: Any) -> bool:
                    try:
                        return Path(candidate).resolve() == session_json_path
                    except (OSError, TypeError, ValueError):
                        return False

                def _spy_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
                    nonlocal session_json_reads
                    if _is_session_json(self):
                        session_json_reads += 1
                    return real_read_text(self, *args, **kwargs)

                def _spy_read_bytes(self: Path) -> bytes:
                    nonlocal session_json_reads
                    if _is_session_json(self):
                        session_json_reads += 1
                    return real_read_bytes(self)

                def _spy_path_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
                    nonlocal session_json_reads
                    if "r" in mode and _is_session_json(self):
                        session_json_reads += 1
                    return real_path_open(self, mode, *args, **kwargs)

                def _spy_builtin_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
                    nonlocal session_json_reads
                    if "r" in mode and _is_session_json(file):
                        session_json_reads += 1
                    return real_builtin_open(file, mode, *args, **kwargs)

                with monkeypatch.context() as mp:
                    mp.setattr(Path, "read_text", _spy_read_text)
                    mp.setattr(Path, "read_bytes", _spy_read_bytes)
                    mp.setattr(Path, "open", _spy_path_open)
                    mp.setattr(builtins, "open", _spy_builtin_open)

                    task2 = asyncio.create_task(
                        session.save_history(cast("AgentProtocol", agent_b))
                    )
                    # Let Stage-1 run and park on _SaveGate.
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    stage1_reads = session_json_reads

                barrier.release()
                await asyncio.wait_for(asyncio.gather(task1, task2), timeout=5.0)
                assert stage1_reads == 0, (
                    f"Expected 0 session.json reads during Stage-1 capture, got {stage1_reads}"
                )
            finally:
                barrier.release()
                for pending in (task1, task2):
                    if pending is not None and not pending.done():
                        pending.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.wait_for(pending, timeout=5.0)
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_inv5_non_destructive_history_rotation_never_leaves_missing_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-5: history_main.json must exist and remain valid JSON at every point during rotation."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        session = manager.create_session()
        agent = _StubAgent(history=[_user_message("turn 1"), _assistant_message("reply 1")])
        await session.save_history(cast("AgentProtocol", agent))

        current_history = session.directory / "history_main.json"
        assert current_history.is_file()

        missing_observed = False
        invalid_json_observed = False
        real_path_replace = Path.replace
        real_os_replace = os.replace

        def _check_history_intact() -> None:
            nonlocal missing_observed, invalid_json_observed
            if not current_history.is_file():
                missing_observed = True
                return
            try:
                json.loads(current_history.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                invalid_json_observed = True

        def _wrapped_path_replace(self: Path, target: Path | str) -> Path:
            result = real_path_replace(self, target)
            if Path(target).parent == session.directory:
                _check_history_intact()
            return result

        def _wrapped_os_replace(src: Any, dst: Any) -> None:
            real_os_replace(src, dst)
            if Path(dst).parent == session.directory:
                _check_history_intact()

        monkeypatch.setattr(Path, "replace", _wrapped_path_replace)
        monkeypatch.setattr(os, "replace", _wrapped_os_replace)

        agent.message_history.extend([_user_message("turn 2"), _assistant_message("reply 2")])
        await session.save_history(cast("AgentProtocol", agent))

        assert not missing_observed, "history_main.json disappeared transiently during rotation"
        assert not invalid_json_observed, "history_main.json contained invalid JSON during rotation"
        assert (session.directory / "history_main_previous.json").is_file()
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_inv6_failed_session_json_replace_does_not_advance_ptc_tracking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-6: OSError on session.json replace must not mark PTC store revision as saved."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        session = manager.create_session()
        store = SandboxStore()
        await store.functions()["store"]("alpha", 42)
        agent = _StubAgent(
            name="main",
            history=[_user_message("turn 1"), _assistant_message("reply 1")],
            ptc_store=store,
        )

        fail_once = True
        real_path_replace = Path.replace
        real_os_replace = os.replace

        def _fault_path_replace(self: Path, target: Path | str) -> Path:
            nonlocal fail_once
            if fail_once and Path(target) == session.directory / "session.json":
                fail_once = False
                raise OSError("injected disk full on session.json replace")
            return real_path_replace(self, target)

        def _fault_os_replace(src: Any, dst: Any) -> None:
            nonlocal fail_once
            if fail_once and Path(dst) == session.directory / "session.json":
                fail_once = False
                raise OSError("injected disk full on session.json replace")
            real_os_replace(src, dst)

        monkeypatch.setattr(Path, "replace", _fault_path_replace)
        monkeypatch.setattr(os, "replace", _fault_os_replace)

        before_save_disk_bytes = (session.directory / "session.json").read_bytes()
        before_save_disk_snap = _read_disk_snapshot(session.directory)
        before_save_mem_snap = (
            copy.deepcopy(getattr(session, "snapshot", None))
            if hasattr(session, "snapshot")
            else None
        )

        with pytest.raises(OSError, match="injected disk full"):
            await session.save_history(cast("AgentProtocol", agent))

        # INV-6: Neither disk session.json nor in-memory session.snapshot may advance on failure.
        assert (session.directory / "session.json").read_bytes() == before_save_disk_bytes
        assert _read_disk_snapshot(session.directory) == before_save_disk_snap
        if hasattr(session, "snapshot"):
            assert getattr(session, "snapshot", None) == before_save_mem_snap, (
                "In-memory session.snapshot advanced despite failed save_history session.json replace"
            )

        # Remove any pre-committed ptc file so the retry MUST actually rewrite it
        # if in-memory tracking was properly left un-advanced on failure.
        ptc_path = session.directory / ptc_store_filename("main")
        ptc_path.unlink(missing_ok=True)

        # Retry without mutating SandboxStore (same revision): must rewrite ptc_store_main.json.
        await session.save_history(cast("AgentProtocol", agent))

        assert ptc_path.is_file(), (
            "PTC store file was not rewritten on retry because revision was prematurely marked saved"
        )
        snap = _read_disk_snapshot(session.directory)
        assert snap.continuation.agents["main"].ptc_store_file == ptc_store_filename("main")

        # INV-6: Failed os.replace on session.json during patch_snapshot must also leave
        # both disk session.json and in-memory session.snapshot equal to their before-images.
        before_patch_disk_bytes = (session.directory / "session.json").read_bytes()
        before_patch_disk_snap = _read_disk_snapshot(session.directory)
        before_patch_mem_snap = (
            copy.deepcopy(getattr(session, "snapshot", None))
            if hasattr(session, "snapshot")
            else None
        )
        fail_once = True
        with pytest.raises(OSError, match="injected disk full"):
            _patch_title(session, "should-not-advance-in-memory")

        assert (session.directory / "session.json").read_bytes() == before_patch_disk_bytes
        assert _read_disk_snapshot(session.directory) == before_patch_disk_snap
        if hasattr(session, "snapshot"):
            assert getattr(session, "snapshot", None) == before_patch_mem_snap, (
                "In-memory session.snapshot advanced despite failed patch_snapshot session.json replace"
            )
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_inv9_receipt_watermark_precedence_and_fork_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-9: In-memory/cleared watermark takes precedence on save; fork clears watermark/execution/mcp_tasks."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        retain_multiple=True,
    )
    try:
        session = manager.create_session()
        agent = _StubAgent(history=[_user_message("turn 1"), _assistant_message("reply 1")])
        await session.save_history(cast("AgentProtocol", agent))

        # 1. Persist non-empty watermark to disk.
        session.persist_receipt_watermark({"child-1": 3})
        assert _read_disk_snapshot(session.directory).analysis.receipt_watermark == {"child-1": 3}

        # 2. Update in-memory watermark to {} (empty) without direct disk overwrite, then save_history.
        # Empty dict {} must take precedence over stale disk {"child-1": 3}.
        set_session_receipt_watermark(session, {})
        agent.message_history.append(_user_message("turn 2"))
        await session.save_history(cast("AgentProtocol", agent))
        assert _read_disk_snapshot(session.directory).analysis.receipt_watermark == {}

        # 3. Seed non-default execution, non-empty mcp_tasks, and non-empty receipt_watermark
        # on the source session, then fork: fork must reset all three while source preserves them.
        non_default_execution = SessionExecutionSnapshot(
            resumable=True,
            status="running",
            started_at=datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc),
            terminal_attachment=SessionTerminalAttachmentSnapshot(
                core_id="core-1",
                terminal_id="term-1",
                active=True,
                updated_at=datetime(2026, 12, 11, 12, 0, 5, tzinfo=timezone.utc),
            ),
        )
        non_empty_task = SessionMcpTaskSnapshot(
            handle="t1",
            remote_task_id="remote-task-1",
            server="demo-server",
            tool_name="long_op",
            status="working",
            created_at="2026-12-11T12:00:00Z",
            last_updated_at="2026-12-11T12:00:05Z",
        )
        source_watermark = {"child-1": 7, "child-2": 2}
        patch_fn = getattr(session, "patch_snapshot", None)
        if callable(patch_fn):

            def _seed_source(snap: SessionSnapshot) -> None:
                snap.execution = non_default_execution.model_copy(deep=True)
                snap.continuation.agents["main"].mcp_tasks = [non_empty_task.model_copy(deep=True)]
                snap.analysis.receipt_watermark = dict(source_watermark)

            patch_fn(_seed_source)
        else:
            session.persist_receipt_watermark(source_watermark)
            seeded = _read_disk_snapshot(session.directory)
            seeded.execution = non_default_execution.model_copy(deep=True)
            seeded.continuation.agents["main"].mcp_tasks = [non_empty_task.model_copy(deep=True)]
            seeded.analysis.receipt_watermark = dict(source_watermark)
            (session.directory / "session.json").write_text(
                json.dumps(seeded.model_dump(mode="json"), indent=2),
                encoding="utf-8",
            )

        forked = manager.fork_session(_session_id(session), title="forked")
        assert forked is not None

        forked_snap = _read_disk_snapshot(forked.directory)
        assert forked_snap.analysis.receipt_watermark == {}
        assert forked_snap.execution == SessionExecutionSnapshot()
        assert "main" in forked_snap.continuation.agents
        for agent_snap in forked_snap.continuation.agents.values():
            assert agent_snap.mcp_tasks == []

        source_snap = _read_disk_snapshot(session.directory)
        assert source_snap.analysis.receipt_watermark == source_watermark
        assert source_snap.execution.status == "running"
        assert source_snap.execution.terminal_attachment is not None
        assert source_snap.execution.terminal_attachment.active is True
        assert source_snap.execution.terminal_attachment.terminal_id == "term-1"
        assert source_snap.continuation.agents["main"].mcp_tasks == [non_empty_task]
    finally:
        manager.close()


def test_p1_6_cross_event_loop_save_gate_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-6: Contended save_history on loop 1 followed by save_history on loop 2 must succeed."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        session = manager.create_session()
        agent = _StubAgent(history=[_user_message("loop 1"), _assistant_message("ok")])

        async def _contend_on_loop_one() -> None:
            with _pause_stage2(monkeypatch) as barrier:
                t1 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
                t2: asyncio.Task[str | None] | None = None
                try:
                    await barrier.wait_started()
                    t2 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
                    await asyncio.sleep(0)
                    barrier.release()
                    await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5.0)
                finally:
                    barrier.release()
                    for pending in (t1, t2):
                        if pending is not None and not pending.done():
                            pending.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await asyncio.wait_for(pending, timeout=5.0)

        with asyncio.Runner() as runner1:
            runner1.run(_contend_on_loop_one())

        agent.message_history.append(_user_message("loop 2"))

        async def _save_on_loop_two() -> None:
            with _pause_stage2(monkeypatch) as barrier:
                t1 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
                t2: asyncio.Task[str | None] | None = None
                try:
                    await barrier.wait_started()
                    t2 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
                    await asyncio.sleep(0)
                    barrier.release()
                    await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5.0)
                finally:
                    barrier.release()
                    for pending in (t1, t2):
                        if pending is not None and not pending.done():
                            pending.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await asyncio.wait_for(pending, timeout=5.0)

        with asyncio.Runner() as runner2:
            runner2.run(_save_on_loop_two())

        snap = _read_disk_snapshot(session.directory)
        assert snap.metadata.last_user_prompt == "loop 2"
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_inv2_inv3_phase1_stored_session_and_handle_lifecycle_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-2/INV-3: StoredSession is unleased & frozen; closed/aborted Session rejects writes."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    home = tmp_path / ".fast-agent"
    manager = SessionManager(
        cwd=tmp_path, home_override=home, respect_env_override=False, retain_multiple=True
    )
    probe = SessionManager(
        cwd=tmp_path, home_override=home, respect_env_override=False, retain_multiple=True
    )
    try:
        assert _has_phase1_api(), "Phase-1 API (read_session / patch_snapshot) not implemented yet"

        closed_error_cls = _get_session_closed_error_type()

        # 1. Create and cleanly close a session.
        session = manager.create_session()
        sid = _session_id(session)
        agent = _StubAgent(history=[_user_message("hello"), _assistant_message("world")])
        await session.save_history(cast("AgentProtocol", agent))

        session_any = cast("Any", session)
        await session_any.close_cleanly()

        # Machine A row 155 on CLOSED handle:
        # - save_history() returns None with zero disk writes
        # - patch_snapshot() and save_trajectory_record() raise SessionClosedError
        before_closed_dir = _snapshot_dir_state(session.directory)

        def _set_title(snap: SessionSnapshot) -> None:
            snap.metadata.title = "should-fail"

        assert await session.save_history(cast("AgentProtocol", agent)) is None
        with pytest.raises(closed_error_cls):
            session_any.patch_snapshot(_set_title)
        with pytest.raises(closed_error_cls):
            await save_trajectory_record(session, _make_trajectory_record(sid))
        assert _snapshot_dir_state(session.directory) == before_closed_dir
        assert _staging_files(manager.base_dir) == []

        # 2. read_session returns an immutable, unleased StoredSession.
        manager_any = cast("Any", manager)
        stored = manager_any.read_session(sid)
        assert stored is not None
        assert dataclasses.is_dataclass(stored)
        assert not hasattr(stored, "save_history")
        assert not hasattr(stored, "patch_snapshot")
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            stored.directory = tmp_path

        # Holding StoredSession must NOT block a second manager from acquiring the OS lease.
        other_handle = probe.load_session(sid)
        assert other_handle is not None
        await _close_session_cleanly(probe, other_handle)

        # 3. abort() transitions OPEN -> ABORTED -> CLOSED, releases lease, and enforces row 155.
        reopened = manager.load_session(sid)
        assert reopened is not None
        reopened_any = cast("Any", reopened)
        reopened_any.abort()

        before_aborted_dir = _snapshot_dir_state(reopened.directory)

        def _set_pinned(snap: SessionSnapshot) -> None:
            snap.metadata.pinned = True

        assert await reopened.save_history(cast("AgentProtocol", agent)) is None
        with pytest.raises(closed_error_cls):
            reopened_any.patch_snapshot(_set_pinned)
        with pytest.raises(closed_error_cls):
            await save_trajectory_record(reopened, _make_trajectory_record(sid))
        assert _snapshot_dir_state(reopened.directory) == before_aborted_dir
        assert _staging_files(manager.base_dir) == []

        reloaded_by_probe = probe.load_session(sid)
        assert reloaded_by_probe is not None
        await _close_session_cleanly(probe, reloaded_by_probe)
    finally:
        probe.close()
        manager.close()


@pytest.mark.asyncio
async def test_inflight_save_plus_queued_save_drains_on_close_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Machine A/C: close_cleanly() drains active + queued saves before closing & releasing lock."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    home = tmp_path / ".fast-agent"
    manager = SessionManager(
        cwd=tmp_path, home_override=home, respect_env_override=False, retain_multiple=True
    )
    probe = SessionManager(
        cwd=tmp_path, home_override=home, respect_env_override=False, retain_multiple=True
    )
    try:
        session = manager.create_session()
        sid = _session_id(session)
        agent = _StubAgent(
            name="main",
            history=[_user_message("turn-1"), _assistant_message("reply-1")],
        )

        with _pause_stage2(monkeypatch, match_agent_name="main") as barrier:
            save1 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
            save2: asyncio.Task[str | None] | None = None
            close_task: asyncio.Task[None] | None = None
            try:
                await barrier.wait_started()
                agent.message_history.extend(
                    [_user_message("turn-2-drained"), _assistant_message("reply-2")]
                )
                save2 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
                await asyncio.sleep(0)

                close_task = asyncio.create_task(_close_session_cleanly(manager, session))
                await asyncio.sleep(0)

                barrier.release()
                await asyncio.wait_for(asyncio.gather(save1, save2, close_task), timeout=5.0)
            finally:
                barrier.release()
                for pending in (save1, save2, close_task):
                    if pending is not None and not pending.done():
                        pending.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.wait_for(pending, timeout=5.0)

        snap = _read_disk_snapshot(session.directory)
        assert snap.metadata.last_user_prompt == "turn-2-drained"
        assert _staging_files(manager.base_dir) == []
        assert not manager.owns_session(sid)

        reloaded = probe.load_session(sid)
        assert reloaded is not None
        await _close_session_cleanly(probe, reloaded)
    finally:
        probe.close()
        manager.close()


@pytest.mark.asyncio
async def test_inflight_save_plus_queued_save_cancelled_on_abort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Machine A/C & INV-3: abort() cancels queued save, cleans .staging/, leaves valid JSON & releases lock."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    home = tmp_path / ".fast-agent"
    manager = SessionManager(
        cwd=tmp_path, home_override=home, respect_env_override=False, retain_multiple=True
    )
    probe = SessionManager(
        cwd=tmp_path, home_override=home, respect_env_override=False, retain_multiple=True
    )
    try:
        session = manager.create_session()
        sid = _session_id(session)
        agent = _StubAgent(
            name="main",
            history=[_user_message("committed-turn"), _assistant_message("ok")],
        )
        await session.save_history(cast("AgentProtocol", agent))

        agent.message_history.extend([_user_message("aborted-turn-1"), _assistant_message("no-1")])
        with _pause_stage2(monkeypatch, match_agent_name="main") as barrier:
            save1 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
            save2: asyncio.Task[str | None] | None = None
            try:
                await barrier.wait_started()
                agent.message_history.extend(
                    [_user_message("aborted-turn-2"), _assistant_message("no-2")]
                )
                save2 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
                await asyncio.sleep(0)

                _abort_or_release(manager, session)
                barrier.release()
                results = await asyncio.wait_for(
                    asyncio.gather(save1, save2, return_exceptions=True),
                    timeout=5.0,
                )
                for res in results:
                    if isinstance(res, BaseException):
                        assert isinstance(res, asyncio.CancelledError), (
                            f"Unexpected error from aborted save: {res!r}"
                        )
            finally:
                barrier.release()
                for pending in (save1, save2):
                    if pending is not None and not pending.done():
                        pending.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.wait_for(pending, timeout=5.0)

        assert _staging_files(manager.base_dir) == []
        snap = _read_disk_snapshot(session.directory)
        assert snap.metadata.last_user_prompt == "committed-turn"
        for json_file in session.directory.glob("*.json"):
            json.loads(json_file.read_text(encoding="utf-8"))
        assert not manager.owns_session(sid)

        reloaded = probe.load_session(sid)
        assert reloaded is not None
        await _close_session_cleanly(probe, reloaded)
    finally:
        probe.close()
        manager.close()


@pytest.mark.asyncio
async def test_inflight_save_plus_queued_save_aborted_on_delete_without_resurrection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Machine A/C & INV-3: delete() aborts active/queued saves, removes dir, cleans .staging/ & releases lock."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    home = tmp_path / ".fast-agent"
    manager = SessionManager(
        cwd=tmp_path, home_override=home, respect_env_override=False, retain_multiple=True
    )
    probe = SessionManager(
        cwd=tmp_path, home_override=home, respect_env_override=False, retain_multiple=True
    )
    try:
        session = manager.create_session()
        sid = _session_id(session)
        session_dir = session.directory
        agent = _StubAgent(
            name="main",
            history=[_user_message("delete-turn-1"), _assistant_message("ok")],
        )

        with _pause_stage2(monkeypatch, match_agent_name="main") as barrier:
            save1 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
            save2: asyncio.Task[str | None] | None = None
            try:
                await barrier.wait_started()
                agent.message_history.extend(
                    [_user_message("delete-turn-2"), _assistant_message("ok")]
                )
                save2 = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
                await asyncio.sleep(0)

                session.delete()
                barrier.release()
                results = await asyncio.wait_for(
                    asyncio.gather(save1, save2, return_exceptions=True),
                    timeout=5.0,
                )
                for res in results:
                    if isinstance(res, BaseException):
                        assert isinstance(res, asyncio.CancelledError), (
                            f"Unexpected error from deleted save: {res!r}"
                        )
            finally:
                barrier.release()
                for pending in (save1, save2):
                    if pending is not None and not pending.done():
                        pending.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.wait_for(pending, timeout=5.0)

        assert not session_dir.exists(), f"Deleted session directory resurrected: {session_dir}"
        assert _staging_files(manager.base_dir) == []
        assert not manager.owns_session(sid)
        assert probe.load_session(sid) is None
    finally:
        probe.close()
        manager.close()


@pytest.mark.asyncio
async def test_concurrent_patch_during_stage2_preserves_patch_and_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-4: Concurrent patch_snapshot during Stage-2 staging preserves both patch and staged turn."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        git_metadata_module,
        "capture_git_metadata",
        lambda cwd: _make_git_metadata(cwd),
    )

    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        session = manager.create_session()
        agent = _StubAgent(
            name="main",
            history=[_user_message("staged-turn"), _assistant_message("staged-reply")],
        )

        with _pause_stage2(monkeypatch, match_agent_name="main") as barrier:
            save_task = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
            try:
                await barrier.wait_started()
                _patch_title(session, "patched-during-stage2")
                barrier.release()
                await asyncio.wait_for(save_task, timeout=5.0)
            finally:
                barrier.release()
                if not save_task.done():
                    save_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.wait_for(save_task, timeout=5.0)

        snap = _read_disk_snapshot(session.directory)
        assert snap.metadata.title == "patched-during-stage2"
        assert snap.metadata.last_user_prompt == "staged-turn"
        assert snap.continuation.agents["main"].history_file == "history_main.json"
        assert (session.directory / "history_main.json").is_file()
        assert _staging_files(manager.base_dir) == []
    finally:
        manager.close()
