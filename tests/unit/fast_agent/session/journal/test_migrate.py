"""Locked import from synthetic snapshots. Never run a provider, helper or tool."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
from hashlib import sha256
from typing import TYPE_CHECKING

import pytest
from mcp_types import TextContent

from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL, FAST_AGENT_USAGE
from fast_agent.history.compaction import build_summary_message
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageReport,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import to_json_bytes
from fast_agent.ptc.catalog import PtcBindings, PtcCatalog, PtcNameLedger, ToolRoute
from fast_agent.ptc.helper_history import HelperCell
from fast_agent.ptc.session_helpers import HelperEnvironment, SessionHelpers
from fast_agent.ptc.store import SandboxStore
from fast_agent.session.journal import catalog, wire
from fast_agent.session.journal.conversation import read_revision
from fast_agent.session.journal.legacy import read_baseline
from fast_agent.session.journal.messages import decode_messages
from fast_agent.session.journal.migrate import import_checkpoint, import_session
from fast_agent.session.journal.records import Ref, SnapshotSource
from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionLockStore,
)
from fast_agent.session.ptc_checkpoint import HelperScope
from tests.support.journal import request

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal"),
]
_ID = "2601010000-aBc123"
_HISTORY = "history_dev.json"
_STORE = "ptc_store_dev.json"


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def _source(home: Path, *, sid: str = _ID, version: int = 8, **fields: object) -> Path:
    directory = home / "sessions" / sid
    directory.mkdir(parents=True)
    payload = {
        "schema_version": version,
        "session_id": sid,
        "created_at": "2026-01-01T00:00:00Z",
        "last_activity": "2026-02-01T00:00:00Z",
        "continuation": {"agents": {"dev": {"history_file": _HISTORY, **fields}}},
    }
    (directory / "session.json").write_text(json.dumps(payload))
    (directory / _HISTORY).write_bytes(
        b'{"messages":[{"role":"user","content":[{"type":"text","text":"selected"}]}]}'
    )
    return directory


def _reply(*models: str) -> PromptMessageExtended:
    report = UsageReport(
        provider_attempts=[
            TurnUsage(
                provider=Provider.OPENAI,
                usage_schema=UsageSchema.OPENAI_CHAT,
                model=model,
                prompt=PromptTokenUsage(total=10),
                completion=CompletionTokenUsage(total=2),
                timestamp=1000.0,
            )
            for model in models
        ]
    )
    reply = Prompt.assistant("response")
    reply.channels = {
        FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(report.to_payload()))]
    }
    return reply


@pytest.mark.parametrize("version", range(4, 9))
async def test_observed_independent_baseline(tmp_path: Path, version: int) -> None:
    home = tmp_path / "target"
    directory = _source(
        tmp_path,
        version=version,
        ptc_store_file=_STORE,
        ptc_bindings={
            "functions": {"inspect_data": {"origin": "local", "name": "inspect_data"}},
            "listed": {},
            "helper_names": ["retired"],
        },
    )
    messages = [
        Prompt.user("first"),
        _reply("retry", "final"),
        Prompt.user("next"),
        request(call='await store("do_not_run", 1)'),
    ]
    (directory / _HISTORY).write_bytes(to_json_bytes(messages))
    (directory / "history_dev_previous.json").write_text("not JSON")
    store = SandboxStore()
    data = (b"payload", {1: ["saved"]})
    await store.functions()["store"]("data", data)
    store.retain_output("visible")
    (directory / _STORE).write_text(store.to_state())
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()}

    sid = await import_session(home, _ID, workspace=tmp_path, source_home=tmp_path)
    assert sid != _ID and not (home / "sessions").exists()
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()}
    shutil.rmtree(directory)
    view = catalog.read(home, sid)
    assert view.snapshot.manifest.workspace == wire.workspace_id(tmp_path)
    assert view.snapshot.view.sequence == 1
    assert view.history.source == SnapshotSource(
        version=version, stripped_helpers=False, session_id=_ID
    )
    assert not view.history.turns() and view.history.head().pending == ("call",)
    assert view.history.head().in_progress and view.messages() == messages
    restored = read_revision(view.snapshot, tmp_path, "dev", view.cursor.tip)
    assert [turn.model for turn in restored.spend] == ["retry", "final"]
    assert restored.sandbox.bindings == PtcBindings(
        {"inspect_data": ToolRoute("local", "inspect_data")}, {}, ("retired",)
    )
    saved = restored.sandbox.store
    assert saved is not None and saved.keys() == ("data", "truncated_output_1")
    assert await saved.functions()["load"]("data") == data
    assert saved.retain_output("next") == "truncated_output_2"


async def test_rotated_backup_cannot_become_an_agent_baseline(tmp_path: Path) -> None:
    directory = _source(tmp_path)
    path = directory / "session.json"
    source = json.loads(path.read_text())
    name = "dev_previous"
    filename = "history_dev_previous.json"
    source["continuation"]["agents"][name] = {"history_file": filename}
    path.write_text(json.dumps(source))
    (directory / filename).write_bytes(to_json_bytes([Prompt.user("private rotated content")]))
    with pytest.raises(ValueError, match="filename"):
        await import_session(tmp_path, _ID, name=name, workspace=tmp_path)
    with pytest.raises(ValueError, match="filename"):
        read_baseline(directory, name)
    assert not (tmp_path / "sessions-v9").exists()


async def test_select_exact_agent_not_active_or_sibling(tmp_path: Path) -> None:
    directory = _source(tmp_path)
    path = directory / "session.json"
    doc = json.loads(path.read_bytes())
    doc["continuation"]["agents"]["other"] = {"history_file": "history_other.json"}
    doc["continuation"]["active_agent"] = "other"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="agent"):
        await import_session(tmp_path, _ID, workspace=tmp_path)
    with pytest.raises(ValueError, match="agent"):
        await import_session(tmp_path, _ID, workspace=tmp_path, name="de")
    assert not (tmp_path / "sessions-v9").exists()
    sid = await import_session(tmp_path, _ID, workspace=tmp_path, name="dev")
    assert catalog.read(tmp_path, sid).messages() == [Prompt.user("selected")]


@pytest.mark.parametrize(
    "sid", ["latest", "", ".", "..", ".locks", "../x", "/x", "x/y", "x\\y", "id\n"]
)
async def test_no_paths_or_aliases(tmp_path: Path, sid: str) -> None:
    with pytest.raises(ValueError, match="ID"):
        await import_session(tmp_path, sid, workspace=tmp_path)
    assert not (tmp_path / "sessions").exists() and not (tmp_path / "sessions-v9").exists()


@pytest.mark.parametrize(
    "issue", ["root", "link", "locks", "owner", "history", "id", "foreign", "store"]
)
async def test_unsafe_source_never_publishes(tmp_path: Path, issue: str) -> None:
    directory = _source(tmp_path)
    root = directory.parent
    other = tmp_path / "unrelated"
    other.write_text("unchanged")
    if issue in ("root", "link", "history"):
        target = {"root": root, "link": directory, "history": directory / _HISTORY}[issue]
        moved = tmp_path / "moved"
        target.rename(moved)
        target.symlink_to(moved)
    elif issue == "locks":
        (root / ".locks").symlink_to(tmp_path)
    elif issue == "owner":
        locks = SessionLockStore(root)
        (locks.directory / f"{locks.lock_key_for(directory)}.owner.lock").hardlink_to(other)
    else:
        path = directory / "session.json"
        doc = json.loads(path.read_bytes())
        if issue == "id":
            doc["session_id"] = "different"
        elif issue == "foreign":
            doc["continuation"]["agents"]["dev"]["history_file"] = "../unrelated"
        else:
            doc["continuation"]["agents"]["dev"]["ptc_store_file"] = _STORE
            (directory / _STORE).write_text('{"version":1,"values":{"bad":{"$invalid":1}}}')
        path.write_text(json.dumps(doc))
    with pytest.raises((ValueError, OSError)):
        await import_session(tmp_path, _ID, workspace=tmp_path, data_only=True)
    assert other.read_text() == "unchanged"
    assert not (tmp_path / "sessions-v9").exists()


async def test_no_short_id_resolution_or_destination_in_source_tree(tmp_path: Path) -> None:
    directory = _source(tmp_path)
    with pytest.raises(FileNotFoundError):
        await import_session(tmp_path, "aBc123", workspace=tmp_path)
    with pytest.raises(ValueError, match="outside"):
        await import_session(directory, _ID, workspace=tmp_path, source_home=tmp_path)
    assert not (directory.parent / ".locks").exists()
    assert not (directory / "sessions-v9").exists()


async def test_same_name_directory_replacement_while_pinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _source(tmp_path)
    original = os.open

    def substitute(path, *args, **kwargs):
        if path == directory:
            directory.rename(tmp_path / "moved")
            _source(tmp_path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", substitute)
    with pytest.raises(ValueError, match="changed"):
        await import_session(tmp_path, _ID, workspace=tmp_path)
    assert not (tmp_path / "sessions-v9").exists()
    assert not SessionLockStore(directory.parent).is_owned(directory)


async def test_over_capacity_preflight_allocates_no_target(tmp_path: Path) -> None:
    directory = _source(tmp_path, ptc_store_file=_STORE)
    (directory / _STORE).write_text(
        json.dumps({"version": 1, "values": {str(i): 0 for i in range(2049)}})
    )
    with pytest.raises(ValueError, match="index limit"):
        await import_session(tmp_path, _ID, workspace=tmp_path)
    assert not (tmp_path / "sessions-v9").exists()


async def test_owner_and_checkpoint_are_source_specific(tmp_path: Path) -> None:
    directory = _source(tmp_path)
    _source(tmp_path, sid="other")
    locks = SessionLockStore(directory.parent)
    lease = locks.acquire_owner(directory, started_at="now", surface="test", token="held")
    try:
        with pytest.raises(SessionBusyError):
            await import_session(tmp_path, _ID, workspace=tmp_path)
        await import_session(tmp_path, "other", workspace=tmp_path)
        assert locks.is_owned(directory)
    finally:
        lease.release()
    with locks.checkpoint(directory), pytest.raises(SessionCheckpointBusyError):
        await import_session(tmp_path, _ID, workspace=tmp_path)
    assert not locks.is_owned(directory) and len(catalog.list_sessions(tmp_path).sessions) == 1


async def test_locked_read_and_cancel_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _source(tmp_path)
    locks = SessionLockStore(directory.parent)
    entered, release = threading.Event(), threading.Event()
    original = os.open

    def block(name, *args, **kwargs):
        if name == _HISTORY:
            entered.set()
            assert release.wait(5)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(os, "open", block)
    task = asyncio.create_task(import_session(tmp_path, _ID, workspace=tmp_path))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert locks.is_owned(directory)
        with pytest.raises(SessionCheckpointBusyError), locks.checkpoint(directory, timeout=0):
            pytest.fail("checkpoint unlocked while reading")
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not locks.is_owned(directory) and not (tmp_path / "sessions-v9").exists()


def _sealed(tmp_path: Path) -> tuple[Path, str]:
    directory = _source(tmp_path, ptc_store_file=_STORE)
    store = SandboxStore()
    store.retain_output("ordinary")
    env = HelperEnvironment(PtcCatalog(), frozenset())
    registry = SessionHelpers(PtcNameLedger())
    plan = registry.plan("@persist\ndef twice(n): return n * 2", env, None)
    registry.receipt(plan, env)
    registry.commit(plan, HelperCell(1), store.helpers)
    state = registry.checkpoint(store.helpers, 1, "private-test-provider")
    assert state is not None
    document = HelperScope(tmp_path, directory, "dev").seal(store.to_state(), state)
    assert document is not None
    (directory / _STORE).write_text(document)
    return directory, state


async def test_original_helpers_resealed_in_new_scope_only(tmp_path: Path) -> None:
    directory, state = _sealed(tmp_path)
    with pytest.raises(ValueError, match="copied"):
        read_baseline(directory, "dev")
    sid = await import_session(tmp_path, _ID, workspace=tmp_path)
    view = catalog.read(tmp_path, sid)
    sealed = view.history.head().root.registry
    assert isinstance(sealed, Ref)
    with pytest.raises(ValueError, match="unverified"):
        HelperScope(tmp_path, directory, "dev").verify(json.loads(view.snapshot.read(sealed)))
    shutil.rmtree(directory)
    restored = read_revision(view.snapshot, tmp_path, "dev", view.cursor.tip)
    assert restored.sandbox.store and restored.sandbox.store.function_state == state
    with pytest.raises(ValueError, match="unverified"):
        read_revision(view.snapshot, tmp_path / "other", "dev", view.cursor.tip)


@pytest.mark.parametrize("issue", ["copied", "workspace", "tamper", "malformed", "seal"])
async def test_helper_failure_needs_explicit_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, issue: str
) -> None:
    directory, _ = _sealed(tmp_path)
    source, workspace = tmp_path, tmp_path
    if issue == "copied":
        source = tmp_path / "copy"
        shutil.copytree(directory, source / "sessions" / _ID)
    elif issue == "workspace":
        workspace = tmp_path / "other"
        workspace.mkdir()
    elif issue == "tamper":
        path = directory / _STORE
        path.write_text(path.read_text().replace("n * 2", "n * 3"))
    elif issue == "malformed":
        path = directory / _STORE
        data = json.loads(path.read_bytes())
        del data["functions"]["definitions"][0]["pins"]
        state = json.dumps(data["functions"], separators=(",", ":"))
        signed = HelperScope(tmp_path, directory, "dev").seal(
            '{"version":1,"values":{"truncated_output_1":"ordinary"}}', state
        )
        assert signed is not None
        path.write_text(signed)
    if issue == "seal":
        monkeypatch.setattr(HelperScope, "seal", lambda *args: None)
    else:

        def forbidden(*args):
            pytest.fail("re-sealed before authenticating and validating helper definitions")

        monkeypatch.setattr(HelperScope, "seal", forbidden)
    with pytest.raises(ValueError, match="helpers") as failure:
        await import_session(tmp_path, _ID, workspace=workspace, source_home=source)
    assert "twice" not in str(failure.value)
    assert not (tmp_path / "sessions-v9").exists()
    sid = await import_session(
        tmp_path, _ID, workspace=workspace, source_home=source, data_only=True
    )
    view = catalog.read(tmp_path, sid)
    assert view.history.source == SnapshotSource(version=8, stripped_helpers=True, session_id=_ID)
    assert view.history.head().root.registry is None
    restored = read_revision(view.snapshot, workspace, "dev", view.cursor.tip)
    assert restored.sandbox.store is not None
    assert await restored.sandbox.store.functions()["load"]("truncated_output_1") == "ordinary"


def _compact(
    directory: Path, serial: int, previous: list[PromptMessageExtended]
) -> list[PromptMessageExtended]:
    archive = directory / f"compacted_20260101-00000{serial}_{serial:032x}_dev.json"
    archive.write_bytes(to_json_bytes(previous))
    summary = build_summary_message(
        f"summary {serial}",
        prompt_text="summarize",
        instructions=None,
        messages_compacted=len(previous) - 1,
        tokens_before=100,
        context_window=200,
        model="test",
        archive_metadata={
            "archive_file": archive.name,
            "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
            "template_messages": 0,
            "retained_messages": 1,
            "summary_response": _reply(f"summary-{serial}").model_dump(mode="json", by_alias=True),
        },
    )
    return [summary, previous[-1], Prompt.user("more"), _reply(f"new-{serial}")]


async def test_passthrough_final_does_not_repeat_provider_attempts(tmp_path: Path) -> None:
    from unittest.mock import Mock

    from fast_agent.agents.tool_runner import ToolRunner
    from tests.unit.fast_agent.history.test_process_poll_folding import _poll_request, _poll_result

    directory = _source(tmp_path)
    call = _poll_request(1)
    call.channels = _reply("retry", "final").channels
    result = _poll_result(1, status="completed")
    runner = ToolRunner(agent=Mock(), messages=[])
    runner._last_message = call
    final = runner._synthesize_passthrough_assistant(result)
    messages = [Prompt.user("check"), call, result, final]
    (directory / _HISTORY).write_bytes(to_json_bytes(messages))

    sid = await import_session(tmp_path, _ID, workspace=tmp_path)
    view = catalog.read(tmp_path, sid)
    restored = read_revision(view.snapshot, tmp_path, "dev", view.cursor.tip)
    assert restored.messages == messages
    assert [turn.model for turn in restored.spend] == ["retry", "final"]


def _folded_polls(status: str) -> list[PromptMessageExtended]:
    from fast_agent.history.process_poll_folding import fold_managed_process_poll_history
    from tests.unit.fast_agent.history.test_process_poll_folding import _poll_request, _poll_result

    messages = [Prompt.user("check")]
    for index in range(1, 6):
        call = _poll_request(index)
        attempts = ["retry", "poll-1"] if index == 1 else [f"poll-{index}"]
        call.channels = _reply(*attempts).channels
        messages.append(call)
        result = _poll_result(
            index, status=status if index == 5 else "running", output_line_count=0
        )
        if folded := fold_managed_process_poll_history(messages, result):
            messages = [*folded.history, folded.tool_message]
        else:
            messages.append(result)
    return [*messages, _reply("answer")]


@pytest.mark.parametrize("status", ["completed", "failed"])
async def test_repeated_poll_folds_bill_removed_and_retained_once_after_compaction(
    tmp_path: Path, status: str
) -> None:
    directory = _source(tmp_path)
    polls = _folded_polls(status)
    # Some legacy poll results received their timestamp after folding.
    assert polls[-2].timestamp is None
    polls[-2].ensure_timestamp()
    messages = _compact(directory, 1, polls)
    (directory / _HISTORY).write_bytes(to_json_bytes(messages))

    sid = await import_session(tmp_path, _ID, workspace=tmp_path)
    view = catalog.read(tmp_path, sid)
    restored = read_revision(view.snapshot, tmp_path, "dev", view.cursor.tip)
    assert restored.messages == messages
    assert [turn.model for turn in restored.spend] == [
        "retry",
        "poll-1",
        "poll-2",
        "poll-3",
        "poll-4",
        "poll-5",
        "answer",
        "summary-1",
        "new-1",
    ]


async def test_compaction_can_split_a_pending_poll_from_its_folded_result(tmp_path: Path) -> None:
    directory = _source(tmp_path)
    polls = _folded_polls("failed")
    # ToolRunner folds the pending result before its mid-turn compaction, but
    # only commits that result on the subsequent inference.
    pending = [Prompt.user("old"), _reply("old"), *polls[:-2]]
    messages = [*_compact(directory, 1, pending)[:2], *polls[-2:]]
    (directory / _HISTORY).write_bytes(to_json_bytes(messages))

    sid = await import_session(tmp_path, _ID, workspace=tmp_path)
    view = catalog.read(tmp_path, sid)
    restored = read_revision(view.snapshot, tmp_path, "dev", view.cursor.tip)
    assert restored.messages == messages
    assert [turn.model for turn in restored.spend] == [
        "old",
        "retry",
        "poll-1",
        "poll-2",
        "poll-3",
        "poll-4",
        "poll-5",
        "summary-1",
        "answer",
    ]


@pytest.mark.parametrize("issue", ["retained", "foreign", "timestamp"])
async def test_poll_audit_must_describe_the_saved_poll_suffix(tmp_path: Path, issue: str) -> None:
    from fast_agent.constants import FAST_AGENT_PROCESS_POLL_FOLD

    directory = _source(tmp_path)
    messages = _folded_polls("completed")
    assert messages[-2].channels
    block = messages[-2].channels[FAST_AGENT_PROCESS_POLL_FOLD][0]
    assert isinstance(block, TextContent)
    if issue == "retained":
        messages[-3].channels = _reply("not the retained poll").channels
    else:
        data = json.loads(block.text)
        if issue == "timestamp":
            messages[-2].ensure_timestamp()
            retained = data["audit"]["retained_exchanges"][-1]
            retained["result"]["timestamp"] = "2021-12-31T12:00:00Z"
        else:
            removed = data["audit"]["removed_exchanges"][0]
            removed["request"]["tool_calls"]["call-1"]["params"]["name"] = "other"
        block.text = json.dumps(data)
    (directory / _HISTORY).write_bytes(to_json_bytes(messages))

    with pytest.raises(ValueError, match="poll"):
        await import_session(tmp_path, _ID, workspace=tmp_path)
    assert not (tmp_path / "sessions-v9").exists()


async def test_visible_only_import_never_follows_absent_archives(tmp_path: Path) -> None:
    directory = _source(tmp_path)
    messages = _compact(directory, 1, [Prompt.user("prior"), _reply("retained")])
    (directory / _HISTORY).write_bytes(to_json_bytes(messages))
    next(directory.glob("compacted_*")).unlink()

    with pytest.raises(ValueError, match="missing linked"):
        await import_session(tmp_path, _ID, workspace=tmp_path)
    assert not (tmp_path / "sessions-v9").exists()
    target = await import_session(tmp_path, _ID, workspace=tmp_path, visible_only=True)
    pinned = catalog.read(tmp_path, target)
    assert isinstance(pinned.history.source, SnapshotSource)
    assert pinned.history.source.visible_only
    assert not pinned.history.head().root.archives
    assert pinned.messages() == messages
    assert len(pinned.snapshot.view.attempts) == 3


async def test_archive_chain_keeps_snapshots_without_billing_retained_tails_twice(
    tmp_path: Path,
) -> None:
    directory = _source(tmp_path)
    first = [Prompt.user("earlier"), _reply("old"), Prompt.user("later"), _reply("retained")]
    second = _compact(directory, 1, first)
    latest = _compact(directory, 2, second)
    (directory / _HISTORY).write_bytes(to_json_bytes(latest))
    (directory / "compacted_unrelated_dev.json").write_text("unreferenced")
    sid = await import_session(tmp_path, _ID, workspace=tmp_path)
    shutil.rmtree(directory)
    view = catalog.read(tmp_path, sid)
    assert view.messages() == latest
    with view.snapshot.reader() as read:
        assert decode_messages(view.history.head().root.archives, read) == first + second
    restored = read_revision(view.snapshot, tmp_path, "dev", view.cursor.tip)
    assert [t.model for t in restored.spend] == [
        "old",
        "retained",
        "summary-1",
        "new-1",
        "summary-2",
        "new-2",
    ]


@pytest.mark.parametrize(
    "issue", ["escape", "symlink", "digest", "missing", "unlinked", "other", "mismatch"]
)
async def test_invalid_archive_never_downgrades_to_visible_only(tmp_path: Path, issue: str) -> None:
    directory = _source(tmp_path)
    messages = _compact(directory, 1, [Prompt.user("prior"), _reply("retained")])
    assert messages[0].channels
    block = messages[0].channels[FAST_AGENT_COMPACTION_CHANNEL][0]
    assert isinstance(block, TextContent)
    metadata = json.loads(block.text)
    archive = directory / metadata["archive_file"]
    if issue == "escape":
        archive.rename(tmp_path / archive.name)
        metadata["archive_file"] = "../../" + archive.name
    elif issue == "symlink":
        moved = archive.rename(tmp_path / "moved")
        archive.symlink_to(moved)
    elif issue == "digest":
        archive.write_bytes(archive.read_bytes() + b" ")
    elif issue == "missing":
        archive.unlink()
    elif issue == "unlinked":
        del metadata["archive_file"]
    elif issue == "other":
        metadata["archive_file"] = archive.rename(directory / "history_dev_previous.json").name
    else:
        messages[1] = _reply("not retained")
    block.text = json.dumps(metadata)
    (directory / _HISTORY).write_bytes(to_json_bytes(messages))
    with pytest.raises((ValueError, OSError)):
        await import_session(tmp_path, _ID, workspace=tmp_path, data_only=True)
    assert not (tmp_path / "sessions-v9").exists()


async def test_preview_never_creates_a_key_while_preflighting_verified_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, _ = _sealed(tmp_path)
    tag = HelperScope._tag

    def read_existing(self: HelperScope, state: str, *, create: bool) -> str:
        assert create is False
        return tag(self, state, create=create)

    monkeypatch.setattr(HelperScope, "_tag", read_existing)
    await import_checkpoint(tmp_path, directory.name, workspace=tmp_path, migration="preview")
    assert not (directory.parent / ".locks").exists()
    assert not (tmp_path / "sessions-v9").exists()
