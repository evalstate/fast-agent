"""A full-host fork is a self-contained copy of each selected conversation."""

from __future__ import annotations

import os
import shutil
from typing import TYPE_CHECKING
from unittest.mock import patch
from uuid import uuid4

import pytest

from fast_agent.config import ProgrammaticToolCallingSettings
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc import ProgrammaticToolRuntime
from fast_agent.ptc.catalog import PtcNameLedger
from fast_agent.ptc.store import SandboxStore
from fast_agent.session.journal import branch_copy, local, retention, wire
from fast_agent.session.journal.conversation import Objects
from fast_agent.session.journal.messages import decode_messages, encode_messages
from fast_agent.session.journal.records import (
    AttemptObserved,
    Batch,
    Initialized,
    Origin,
    Parked,
    Profiled,
    Ref,
    Revised,
    Root,
)
from fast_agent.session.journal.sandbox import (
    SandboxImage,
    SandboxScope,
    decode_sandbox,
    encode_sandbox,
)
from fast_agent.session.journal.storage import Journal
from fast_agent.session.ptc_checkpoint import HelperScope
from tests.support.journal import request

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="private POSIX journal"),
]


@pytest.fixture(autouse=True)
def private_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


async def test_selected_multi_agent_roots_are_independent_without_sibling_spend_or_mail(
    tmp_path: Path,
) -> None:
    target = wire.Manifest.empty(uuid4().hex, workspace=tmp_path)
    objects = Objects()
    history = encode_messages([Prompt.user("selected")], objects.put)
    archives = encode_messages([Prompt.assistant("archived")], objects.put)
    calls = encode_messages([request(z="do_not_run()", a="nor_this()")], objects.put)
    async with Journal.create(tmp_path) as writer:
        instance = writer.view.instance
        store = SandboxStore()
        store.retain_output("retained")
        scope = SandboxScope(tmp_path, writer.snapshot.path, "lead", instance, "base")
        root = encode_sandbox(store, None, scope, objects.put).model_copy(
            update={"messages": history, "archives": archives + history + archives}
        )
        events = (
            Initialized(agent="lead", revision="base", root=root),
            Initialized(
                agent="peer", revision="other", root=Root(messages=calls), pending=("z", "a")
            ),
            Profiled(profile=objects.put(b"source profile")),
        )
        await writer.commit(Batch(instance=instance, events=events), tuple(objects.data.values()))
        hidden = Objects()
        cursor = writer.view.cursor("lead")
        origin = Origin.at(cursor, "work")
        sibling = Root(
            messages=encode_messages([Prompt.user("sibling")], hidden.put), output_index=90
        )
        await writer.commit(
            Batch(
                instance=instance,
                events=(
                    AttemptObserved(
                        origin=origin, attempt="cost", observation=1, usage=hidden.put(b"usage")
                    ),
                    Parked(origin=origin, delivery="mail", message=hidden.put(b"mail")),
                    Revised(
                        cursor=cursor, revision="query", turn="T", cause="prompt", root=sibling
                    ),
                ),
            ),
            tuple(hidden.data.values()),
        )
        await writer.commit(
            Batch(
                instance=instance,
                events=(
                    Revised(
                        cursor=writer.view.cursor("lead"),
                        revision="reply",
                        turn="T",
                        cause="completed",
                        root=sibling.model_copy(update={"registry": "unavailable"}),
                    ),
                ),
            )
        )
        await writer.commit(Batch(instance=instance, events=(writer.view.rewind("lead", "T"),)))
        source = writer.snapshot
        (source.path / "history_lead.json").write_bytes(b"not a transcript")
        with retention.reading(source.path):
            inits, copied = branch_copy.prepare(source, tmp_path, target, workspace=tmp_path)
        assert [item.source for item in inits] == [source.view.cursor(n) for n in ("lead", "peer")]
        assert set(copied.data) == {ref for init in inits for ref in init.root.references()}
        assert (
            hidden.data.keys().isdisjoint(copied.data)
            and Ref.of(b"source profile") not in copied.data
        )
        assert not (source.path.parent / target.session_id).exists()

    shutil.rmtree(source.path)
    async with Journal._create_new(tmp_path, target) as fork:
        await fork.commit(
            Batch(instance=target.instance, events=tuple(inits)), tuple(copied.data.values())
        )
    restored = local.read_session(tmp_path, target.session_id)
    assert not restored.view.attempts and not restored.view.inbox and not restored.view.profile
    lead, peer = restored.view.agents.values()
    assert len(lead.tips) == 1 and not lead.turns()
    assert lead.head().root == root.model_copy(update={"output_index": 90})
    assert peer.head().in_progress and peer.head().pending == ("z", "a")
    with restored.reader() as read:
        assert [m.first_text() for m in decode_messages(lead.head().root.archives, read)] == [
            "archived",
            "selected",
            "archived",
        ]


async def test_fork_authenticates_before_resealing_without_activating_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pydantic_monty")
    target = wire.Manifest.empty("fork-1.2", workspace=tmp_path)
    destination = tmp_path / "sessions-v9" / target.session_id
    ledger = PtcNameLedger()
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, function_persistence="session"), ledger=ledger
    )

    async def no_dispatch(*args, **kwargs):
        pytest.fail("unexpected tool dispatch")

    try:
        runtime.model_tools(())
        result = await runtime.execute(
            {"code": "@persist\ndef twice(n): return n * 2"}, no_dispatch
        )
        assert not result.is_error
        original = runtime.store.function_state
        assert original is not None
        async with Journal.create(tmp_path) as writer:
            objects = Objects()
            scope = SandboxScope(tmp_path, writer.snapshot.path, "agent", writer.view.instance, "r")
            root = encode_sandbox(runtime.store, ledger.snapshot(), scope, objects.put)
            init = Initialized(agent="agent", revision="r", root=root)
            await writer.commit(
                Batch(instance=writer.view.instance, events=(init,)), tuple(objects.data.values())
            )
        source = writer.snapshot
    finally:
        await runtime.close()

    with retention.reading(source.path), patch.object(SandboxImage, "install") as install:
        (event,), copied = branch_copy.prepare(source, tmp_path, target, workspace=tmp_path)
        install.assert_not_called()
        assert isinstance(event.root.registry, Ref) and root.registry not in copied.data
        child_scope = SandboxScope(tmp_path, destination, "agent", target.instance, event.revision)
        verified = decode_sandbox(event.root, child_scope, copied.data.__getitem__, output_index=0)
        assert verified.store is not None and verified.store.function_state == original
        with pytest.raises(ValueError, match="unverified"):
            decode_sandbox(event.root, scope, copied.data.__getitem__, output_index=0)
        with (
            patch.object(HelperScope, "seal", return_value=None),
            pytest.raises(ValueError, match="seal"),
        ):
            branch_copy.prepare(source, tmp_path, target, workspace=tmp_path)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "another-user"))
        with pytest.raises(ValueError, match="unverified"):
            branch_copy.prepare(source, tmp_path, target, workspace=tmp_path)
    assert not destination.exists()


@pytest.mark.parametrize("problem", ["unavailable", "messages", "archives", "missing-request"])
async def test_bad_selected_payload_fails_instead_of_falling_back_to_files(
    tmp_path: Path, problem: str
) -> None:
    objects = Objects()
    root = Root()
    pending = ()
    if problem == "unavailable":
        root = Root(registry="unavailable")
    elif problem == "missing-request":
        pending = ("call",)
    else:
        root = root.model_copy(update={problem: (objects.put(b"not a chunk"),)})
    async with Journal.create(tmp_path) as writer:
        event = Initialized(agent="agent", revision="r", root=root, pending=pending)
        await writer.commit(
            Batch(instance=writer.view.instance, events=(event,)), tuple(objects.data.values())
        )
    source = writer.snapshot
    (source.path / "history_agent.json").write_text("[]")
    target = wire.Manifest.empty("new-session", workspace=tmp_path)
    with retention.reading(source.path), pytest.raises(ValueError):
        branch_copy.prepare(source, tmp_path, target, workspace=tmp_path)
    assert not (source.path.parent / target.session_id).exists()
