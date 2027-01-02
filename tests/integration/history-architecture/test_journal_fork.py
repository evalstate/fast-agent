"""Offline snapshot imports and independent local forks. No live sessions or providers."""

from __future__ import annotations

import json
import os
import shutil
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import to_json_bytes
from fast_agent.ptc.store import SandboxStore
from fast_agent.session.journal.legacy import read_baseline
from fast_agent.session.journal.local import list_sessions
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import Ref, SnapshotSource
from fast_agent.session.journal.runtime import LocalSession
from fast_agent.session.ptc_checkpoint import HelperScope
from tests.support.journal import request
from tests.support.journal import scripted_agent as _agent

if TYPE_CHECKING:
    from pathlib import Path


pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal and helper verification"),
]

_DEFINE = "@persist\ndef twice(n: int): return n * 2\n"
_HANDLE = "truncated_output_1"


def _copy(workspace: Path, *, pending: bool = False) -> Path:
    folder = workspace / "offline-copy"
    folder.mkdir()
    files = {"history_file": "history_coder.json", "ptc_store_file": "ptc_store_coder.json"}
    snapshot = {
        "schema_version": 8,
        "session_id": "original",
        "created_at": "2026-01-01T00:00:00Z",
        "last_activity": "2026-02-01T00:00:00Z",
        "continuation": {"agents": {"coder": files}},
    }
    (folder / "session.json").write_text(json.dumps(snapshot))
    reply = request(call='await store("unexpected", 5)') if pending else Prompt.assistant("done")
    (folder / files["history_file"]).write_bytes(to_json_bytes([Prompt.user("old"), reply]))
    store = SandboxStore()
    assert store.retain_output(21) == _HANDLE
    (folder / files["ptc_store_file"]).write_text(store.to_state())
    return folder


async def test_import_needs_explicit_repair_and_establishes_a_restore_floor(
    workspace: Path,
) -> None:
    home = workspace / ".fast-agent"
    folder = _copy(workspace, pending=True)
    baseline = read_baseline(folder, "coder")
    async with (
        _agent() as (agent, _),
        LocalSession.create(home, agent, workspace=workspace, baseline=baseline) as live,
    ):
        sid = live.session_id
        assert live.history.source == SnapshotSource(version=8, stripped_helpers=False)
        assert agent.message_history == baseline.messages
        assert live.history.head().pending == ("call",)
        with pytest.raises(Conflict, match="repair"):
            await live.send("blocked")

    shutil.rmtree(folder)
    async with (
        _agent(None) as (agent, _),
        LocalSession.open(home, sid, agent, workspace=workspace) as live,
    ):
        assert live.history.head().in_progress
        with patch.object(McpAgent, "run_tools") as dispatch:
            await live.repair()
            dispatch.assert_not_called()
        assert not live.view.attempts and not live.history.turns()
        (receipt,) = live.history.head().receipts
        assert (receipt.call, receipt.outcome) == ("call", "unknown")
        repaired = list(agent.message_history)
        results = repaired[-1].tool_results
        assert results and results["call"].is_error
        assert agent.ptc_store is not None and agent.ptc_store.keys() == (_HANDLE,)
        with pytest.raises(ValueError, match="restorable"):
            await live.rewind(1)
        await live.send("new")
        assert await live.rewind(1) == "new"
        assert agent.message_history == repaired


@pytest.mark.parametrize(
    "name,enabled,reason", [("other", True, "agent"), ("coder", False, "PTC disabled")]
)
async def test_incompatible_import_publishes_nothing(
    workspace: Path, name: str, enabled: bool, reason: str
) -> None:
    home = workspace / ".fast-agent"
    baseline = read_baseline(_copy(workspace), "coder")
    async with _agent(name=name, enabled=enabled) as (agent, _):
        with pytest.raises(ValueError, match=reason):
            async with LocalSession.create(home, agent, workspace=workspace, baseline=baseline):
                pytest.fail("incompatible baseline was installed")
        assert not agent.message_history
    index = list_sessions(home)
    assert not index.sessions and not index.unreadable


async def test_fork_reseals_selected_helpers_and_owns_its_data_and_spend(workspace: Path) -> None:
    home = workspace / ".fast-agent"
    baseline = read_baseline(_copy(workspace), "coder")
    remove = f'await forget("{_HANDLE}")\nawait forget_helper("twice")'
    other = 'await store("truncated_output_9", 9)\n' + remove
    async with (
        _agent(_DEFINE, None, other, None) as (agent, _),
        LocalSession.create(home, agent, workspace=workspace, baseline=baseline) as live,
    ):
        parent = live.snapshot.path
        await live.send("define")
        await live.send("other")
        assert await live.rewind(2) == "other"
        source = live.cursor
        root = live.history.head().root
        assert isinstance(root.registry, Ref)
        assert len(live.view.attempts) == 4 and live.history.output_index == 9
        child = await live.fork()
        assert live.cursor == source

    shutil.rmtree(parent)
    use = f'await store("result", twice(await load("{_HANDLE}")))\n' + remove
    async with (
        _agent(use, None) as (agent, _),
        LocalSession.open(home, child, agent, workspace=workspace) as live,
    ):
        assert live.history.source == source
        assert len(live.branches()) == 1 and not live.history.turns()
        assert not live.view.attempts
        usage = agent.usage_accumulator
        assert usage is not None and not usage.turns
        copied = live.history.head().root
        assert isinstance(copied.registry, Ref) and copied.registry != root.registry
        assert copied.messages == root.messages and copied.values == root.values
        assert copied.output_index == 9  # Includes the parent's unselected branch.
        store = agent.ptc_store
        assert store is not None and store.inventory().entries[0].kind == "output"
        await live.send("use")
        assert store.function_state is None
        assert store.keys() == ("result",) and await store.functions()["load"]("result") == 42
        assert await live.rewind(1) == "use"
        assert store.function_state is not None
        assert store.keys() == (_HANDLE,) and await store.functions()["load"](_HANDLE) == 21
        await live.switch("b1")
        assert store.keys() == ("result",) and store.function_state is None
        assert len(live.view.attempts) == 2
        assert [turn.cost_usd for turn in usage.turns] == [0.01, 0.01]


async def test_failed_reseal_never_publishes_a_child(workspace: Path) -> None:
    home = workspace / ".fast-agent"
    async with (
        _agent(_DEFINE, None) as (agent, _),
        LocalSession.create(home, agent, workspace=workspace) as live,
    ):
        await live.send("define")
        before = live.cursor
        with (
            patch.object(HelperScope, "seal", return_value=None),
            pytest.raises(ValueError, match="seal"),
        ):
            await live.fork()
        assert live.cursor == before and not live.paused
        index = list_sessions(home)
        assert not index.unreadable
        assert [item.session_id for item in index.sessions] == [live.session_id]
