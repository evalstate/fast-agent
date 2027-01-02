"""Offline v9 flows through the real root CLI, including command and store boundaries."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from fast_agent.cli.main import app
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import to_json_bytes
from fast_agent.session.journal import catalog
from fast_agent.session.locking import SessionLockStore
from fast_agent.types import LlmStopReason

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    def offline(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    user = tmp_path / "user"
    user.mkdir()
    monkeypatch.setenv("HOME", str(user))
    for name in ("STATE", "CONFIG", "CACHE", "DATA"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(user / name.lower()))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    return workspace / ".fast-agent"


def _run(*args: str, stdin: str = "", root: tuple[str, ...] = (), error: bool = False) -> str:
    result = CliRunner().invoke(
        app,
        [*root, "session", "journal", *args],
        input=stdin,
        catch_exceptions=False,
    )
    if error:
        assert result.exit_code == 1 and "Journal error:" in result.stderr, result.output
        return result.stderr
    assert result.exit_code == 0, result.output
    return result.stdout


def _listed(root: tuple[str, ...] = ()) -> list[str]:
    return [line.split()[0] for line in _run("list", root=root).splitlines()]


def _session(output: str) -> str:
    match = re.search(r"^Session ([0-9a-f]{32})\b", output, re.MULTILINE)
    assert match, output
    return match[1]


def test_scripted_chat_starts_fresh_and_resumes_only_on_request(home: Path) -> None:
    output = _run(
        "chat",
        "--name",
        "writer",
        "--model",
        "passthrough",
        "-m",
        "first",
        "--message",
        "second",
        "-m",
        "/session title Local work",
        "-m",
        "/history",
        "-m",
        "/usage",
        stdin="ignored\n",
    )
    first = _session(output)
    assert "journal v9 · b1 · offline passthrough" in output
    assert "1. first\n2. second" in output and "2 incurred attempts" in output
    assert "no price data (2 unpriced)" in output
    assert catalog.read(home, first).prompts() == ["first", "second"]

    second = _session(_run("chat", "-m", "fresh"))
    assert first != second
    assert _listed() == [second, first]
    assert _session(_run("chat", "--resume", "latest", "-m", "next")) == second
    assert _session(_run("chat", "--resume", first, "-m", "continued")) == first
    assert catalog.read(home, second).prompts() == ["fresh", "next"]
    saved = catalog.read(home, first)
    assert saved.name == "writer" and saved.snapshot.view.title == "Local work"
    assert saved.prompts() == ["first", "second", "continued"]
    assert not (home / "sessions").exists()


def test_failed_command_stops_script_and_releases_the_committed_session(home: Path) -> None:
    sid = _session(_run("chat", "-m", "before"))
    error = _run("chat", "--resume", sid, stdin="saved\n/unknown\nignored\n", error=True)
    assert "unknown journal command" in error
    output = _run("chat", "--resume", sid, stdin="/session fork\nafter\n")
    fork = re.search(r"^Forked ([0-9a-f]{32})$", output, re.MULTILINE)
    assert fork, output
    copy = _run("show", fork[1])
    assert "saved" in copy and "after" not in copy
    assert catalog.read(home, sid).prompts() == ["before", "saved", "after"]


def _incomplete_reply(monkeypatch: pytest.MonkeyPatch, stop: LlmStopReason) -> None:
    """Return a metered partial response instead of raising a transport exception."""

    async def respond(
        model: PassthroughLLM, *args: object, **kwargs: object
    ) -> PromptMessageExtended:
        model.usage_accumulator.add_turn(
            TurnUsage(
                provider=model.provider,
                usage_schema=UsageSchema.OPENAI_CHAT,
                model="offline",
                prompt=PromptTokenUsage(total=10),
                completion=CompletionTokenUsage(total=2),
                cost_usd=0.01,
                cost_is_approx=True,
            )
        )
        return Prompt.assistant("partial reply", stop_reason=stop)

    monkeypatch.setattr(PassthroughLLM, "_apply_prompt_provider_specific", respond)


@pytest.mark.parametrize(
    ("stop", "cause"), [(LlmStopReason.ERROR, "failed"), (LlmStopReason.CANCELLED, "cancelled")]
)
def test_incomplete_reply_stops_script(
    home: Path, monkeypatch: pytest.MonkeyPatch, stop: LlmStopReason, cause: str
) -> None:
    _incomplete_reply(monkeypatch, stop)
    result = CliRunner().invoke(
        app, ["session", "journal", "chat", "-m", "first", "-m", "ignored"], catch_exceptions=False
    )
    assert result.exit_code == 1 and f"turn {cause}" in result.stderr
    assert "partial reply" not in result.output
    sid = _session(result.stdout)
    saved = catalog.read(home, sid)
    assert saved.history.head().cause == cause and saved.prompts() == ["first"]
    usage = _run("chat", "--resume", sid, "-m", "/usage")
    assert "12 known tokens" in usage and "≈$0.010000 priced" in usage


def test_failed_delivery_stops_stdin_without_requeuing(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = _session(_run("chat", "-m", "start"))
    parked = _run("child", parent, "-m", "report", "--park")
    delivery = parked.split("Parked ")[1].strip()
    _incomplete_reply(monkeypatch, LlmStopReason.TIMEOUT)
    error = _run("chat", "--resume", parent, stdin=f"/deliver {delivery}\nignored\n", error=True)
    assert "turn failed" in error
    saved = catalog.read(home, parent)
    assert saved.history.head().cause == "failed" and saved.prompts() == ["start"]
    assert delivery in saved.snapshot.view.consumed and len(saved.snapshot.view.attempts) == 3


@pytest.mark.parametrize("park", [False, True])
def test_failed_child_collects_spend_without_parking(
    home: Path, monkeypatch: pytest.MonkeyPatch, park: bool
) -> None:
    parent = _session(_run("chat", "-m", "start"))
    _incomplete_reply(monkeypatch, LlmStopReason.MAX_TOKENS)
    options = ("--park",) if park else ()
    error = _run("child", parent, "-m", "work", *options, error=True)
    assert "turn failed" in error
    state = catalog.read(home, parent).snapshot.view
    assert not state.inbox and len(state.attempts) == 2
    (child,) = state.children
    _run("collect", parent, child)
    usage = _run("chat", "--resume", parent, "-m", "/usage")
    assert "2 incurred attempts" in usage and "≈$0.010000 priced (1 unpriced)" in usage


@pytest.mark.parametrize("stop", ["/exit", "/quit"])
def test_stdin_rewind_displays_draft_but_never_sends_it(home: Path, stop: str) -> None:
    output = _run("chat", stdin=f"first\n\nchange me\n/history rewind 2\n{stop}\nignored\n")
    sid = _session(output)
    assert "Unsent draft: change me" in output and "ignored" not in output
    saved = catalog.read(home, sid)
    assert saved.prompts() == ["first"] and len(saved.snapshot.view.attempts) == 2
    assert saved.prompts("b1") == ["first", "change me"]
    _run("chat", "--resume", sid, stdin="replacement\n")
    assert catalog.read(home, sid).prompts() == ["first", "replacement"]


def test_live_atif_captures_navigation_not_commands_or_drafts(tmp_path: Path) -> None:
    output = tmp_path / "run.atif.jsonl"
    _run(
        "chat",
        "--atif",
        str(output),
        stdin="one\ntwo\n/history rewind 2\nthree\n/history branch switch b1\n/usage\n",
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    moves = [
        ext["data"]
        for row in rows
        if (ext := row.get("extension")) and ext["data"]["kind"] == "session.navigation"
    ]
    assert [(m["reason"], m["origin_branch_id"], m["target_branch_id"]) for m in moves] == [
        ("rewind", "b1", "b2"),
        ("switch", "b2", "b1"),
    ]
    assert not any(m["gap"] for m in moves)
    users = [
        row["step"]["content"][0]["text"]
        for row in rows
        if row.get("step", {}).get("source") == "user"
    ]
    assert sorted(users) == ["one", "three", "two"]


@pytest.fixture
def branched() -> str:
    return _session(_run("chat", stdin="shared\noriginal\n/history rewind 2\nalternate\n"))


def test_readers_and_fork_pin_the_busy_source_without_switching(home: Path, branched: str) -> None:
    source = catalog.read(home, branched).snapshot
    locks = SessionLockStore(source.path.parent)
    lease = locks.acquire_owner(source.path, started_at="now", surface="test", token="held")
    try:
        assert branched in _run("list")
        assert "busy" in _run("chat", "--resume", branched, "-m", "blocked", error=True)
        preview = _run("branches", branched)
        assert "* b2" in preview and "b1" in preview and "1 shared" in preview
        original = _run("show", branched, "--branch", "b1")
        assert "user: original" in original and "alternate" not in original
        selected = _run("show", "latest")
        assert "assistant: alternate" in selected and "original" not in selected
        fork = _run("fork", branched).strip()
    finally:
        lease.release()
    assert catalog.read(home, branched).snapshot.manifest == source.manifest
    assert fork != branched
    shutil.rmtree(source.path)
    _run("chat", "--resume", fork, "-m", "independent")
    copy = _run("show", fork)
    assert "shared" in copy and "alternate" in copy and "independent" in copy
    assert "original" not in copy


def test_export_saved_branches_is_static_and_never_overwrites(
    home: Path, branched: str, tmp_path: Path
) -> None:
    atif, codex = tmp_path / "saved.json", tmp_path / "saved.jsonl"
    _run("export", branched, "--output", str(atif), "--branch", "b1")
    data = json.loads(atif.read_text())
    assert data["session_id"] == branched
    assert [s["message"] for s in data["steps"] if s["source"] == "user"] == ["shared", "original"]
    _run("export", branched, "--output", str(codex), "--format", "codex")
    rows = [json.loads(line) for line in codex.read_text().splitlines()]
    events = [row["payload"] for row in rows if row["type"] == "event_msg"]
    assert [e["message"] for e in events if e["type"] == "user_message"] == ["shared", "alternate"]
    assert "exists" in _run("export", branched, "--output", str(atif), error=True)
    assert json.loads(atif.read_text()) == data
    assert catalog.read(home, branched).cursor.branch == "b2"


def test_child_cost_collection_and_explicit_delivery_are_separate(home: Path) -> None:
    parent = _session(_run("chat", "-m", "parent prompt"))
    before = catalog.read(home, parent).snapshot
    _run("child", parent, "--message", "  ", error=True)
    assert catalog.read(home, parent).snapshot == before
    output = _run("child", parent, "--message", "not parked")
    child = output.splitlines()[0].removeprefix("Child ")
    assert re.fullmatch("[0-9a-f]{32}", child) and child not in _run("list")
    assert f"{child} · launched on b1" in _run("chat", "--resume", parent, "-m", "/children")
    _run("collect", parent, child)
    state = catalog.read(home, parent).snapshot.view
    assert not state.inbox and len(state.attempts) == 2

    parked = _run("child", parent, "--resume", child, "--message", "report", "--park")
    delivery = parked.split("Parked ")[1].strip()
    _run("collect", parent, child)
    assert delivery in _run("chat", "--resume", parent, "-m", "/pending")
    assert "report" not in _run("show", parent)
    delivered = _run("chat", "--resume", parent, "-m", f"/deliver {delivery}", "-m", "/pending")
    assert "report" in delivered and "No pending deliveries" in delivered
    saved = catalog.read(home, parent)
    assert saved.prompts() == ["parent prompt"] and len(saved.snapshot.view.attempts) == 4


def _legacy(home: Path, sid: str, *, unsigned_helpers: bool = False) -> Path:
    directory = home / "sessions" / sid
    directory.mkdir(parents=True)
    agent = {"history_file": "history_dev.json"}
    if unsigned_helpers:
        agent["ptc_store_file"] = "ptc_store_dev.json"
        (directory / agent["ptc_store_file"]).write_text('{"version":1,"values":{},"functions":{}}')
    payload = {
        "schema_version": 8,
        "session_id": sid,
        "created_at": "2026-01-01T00:00:00Z",
        "last_activity": "2026-02-01T00:00:00Z",
        "continuation": {"agents": {"dev": agent}},
    }
    (directory / "session.json").write_text(json.dumps(payload))
    history = [Prompt.user("legacy prompt"), Prompt.assistant("legacy reply")]
    (directory / "history_dev.json").write_bytes(to_json_bytes(history))
    return directory


def test_explicit_legacy_import_detaches_from_the_source(tmp_path: Path, home: Path) -> None:
    source = tmp_path / "legacy"
    legacy_id = "2601010000-aBc123"
    directory = _legacy(source, legacy_id, unsigned_helpers=True)
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    args = ("import", legacy_id, "--source-home", str(source))
    _run(*args, "--name", "missing", "--data-only", error=True)
    assert "unverified" in _run(*args, "--name", "dev", error=True)
    assert not _listed()
    sid = _run(*args, "--name", "dev", "--data-only").strip()
    assert before == {p.name: p.read_bytes() for p in directory.iterdir()}
    shutil.rmtree(source)
    assert catalog.read(home, sid).name == "dev" and not (home / "sessions").exists()
    assert "legacy reply" in _run("show", sid)
    info = _run("chat", "--resume", sid, "-m", "/usage", "-m", "continue")
    assert "pre-import coverage incomplete" in info
    assert catalog.read(home, sid).prompts() == ["continue"]


def test_missing_and_abbreviated_ids_never_fall_back_to_v8_or_create(home: Path) -> None:
    legacy_id = "a" * 32
    _legacy(home, legacy_id)
    assert not _run("list")
    for target in ("latest", legacy_id):
        _run("show", target, error=True)
        _run("fork", target, error=True)
        _run("chat", "--resume", target, "-m", "never", error=True)
    assert not (home / "sessions-v9").exists()
    sid = _session(_run("chat", "-m", "only"))
    for invalid in (legacy_id, sid[:12], "1", f"../{sid}"):
        _run("chat", "--resume", invalid, "-m", "never", error=True)
    assert _listed() == [sid]
    assert catalog.read(home, sid).prompts() == ["only"]


def test_global_store_and_workspace_isolation(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "neighbor"
    other.mkdir()
    env = tmp_path / "environment"
    store = tmp_path / "shared"
    monkeypatch.setenv("FAST_AGENT_HOME", str(env))
    env_id = _session(_run("chat", "-m", "from env"))
    root = ("--home", str(store), "--workspace", str(home.parent))
    neighbor = ("--home", str(store), "--workspace", str(other))
    sid = _session(_run("chat", "-m", "local", root=root))
    foreign = _session(_run("chat", "-m", "foreign", root=neighbor))
    assert _listed() == [env_id]
    assert _listed(root) == [sid] and _listed(neighbor) == [foreign]
    assert _session(_run("chat", "--resume", "latest", "-m", "more", root=root)) == sid
    _run("show", sid, root=neighbor, error=True)
    _run("chat", "--resume", foreign, root=root, error=True)
    assert catalog.read(store, sid).prompts() == ["local", "more"]
    assert catalog.read(env, env_id).prompts() == ["from env"]
    assert not home.exists() and not (other / ".fast-agent").exists()

    # An explicit workspace alone chooses its own local store over FAST_AGENT_HOME.
    local = _session(_run("chat", "-m", "scoped", root=("--workspace", str(other))))
    assert catalog.read(other / ".fast-agent", local).prompts() == ["scoped"]
    assert _listed() == [env_id]


def test_explicit_workspace_settings_do_not_fall_back_to_ambient_home(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ambient = home.parent.parent / "elsewhere"
    monkeypatch.setenv("FAST_AGENT_HOME", str(ambient))
    for directory, alias in ((ambient, "ambient"), (home, "local")):
        directory.mkdir(mode=0o700)
        (directory / "fast-agent.yaml").write_text(
            f"model_references:\n  team:\n    {alias}: passthrough\n"
        )
    root = ("--workspace", str(home.parent))
    _run("chat", "--model", "$team.ambient", "-m", "never", root=root, error=True)
    result = _run("chat", "--model", "$team.local", "-m", "here", root=root)
    assert _listed(root) == [_session(result)] and not _listed()


def test_acp_and_terminal_gates_refuse_before_starting_a_session(home: Path) -> None:
    assert "--exclusive-v9" in _run("acp", error=True)
    for flag in ("--hc", "--recover"):
        assert "terminal" in _run("chat", flag, "-m", "never", error=True)
    assert not (home / "sessions-v9").exists()


def test_pack_is_an_explicit_creation_policy(home: Path) -> None:
    pytest.importorskip("compression.zstd")
    raw = _session(_run("chat", "-m", "loose"))
    assert catalog.read(home, raw).snapshot.manifest.layout is None
    _run("chat", "--resume", raw, "--pack", error=True)
    sid = _session(_run("chat", "--pack", stdin="hello\n" * 32))
    packed = catalog.read(home, sid)
    assert packed.snapshot.chain[63].pack is not None
    assert _session(_run("chat", "--resume", sid, "-m", "/history rewind 32")) == sid
    selection = catalog.read(home, sid)
    assert selection.cursor.branch == "b2" and len(selection.prompts()) == 31
    forked = _run("fork", sid, "--pack").strip()
    assert catalog.read(home, forked).snapshot.manifest.layout == "zstd-64"
    _legacy(home, "prior")
    imported = _run("import", "prior", "--pack").strip()
    assert catalog.read(home, imported).snapshot.manifest.layout == "zstd-64"


def test_hc_cli_recovers_exact_branch_and_pending_item(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal
    import subprocess
    import sys
    from types import SimpleNamespace

    from fast_agent.integrations import hc_children

    # Real lease death, synthetic hc identity only. No terminal IPC or parent notices.
    program = """
import os, signal
from types import SimpleNamespace
from fast_agent.cli.commands import journal
from fast_agent.cli.main import app
from fast_agent.integrations import hc_children
from fast_agent.session.journal.records import Origin

hc_children.hc_environment = lambda: SimpleNamespace(terminal_id="t123")
hc_children.read_hc_core_id = lambda: "core"
interact = journal._interact
async def crash(live, messages):
    await interact(live, messages)
    await live.park(Origin.at(live.cursor, "action"), "late", "external")
    os.kill(os.getpid(), signal.SIGKILL)

journal._interact = crash
app(["session", "journal", "chat", "--hc", "-m", "initial", "-m", "next", "-m", "/history rewind 2"])
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        timeout=35,
        check=False,
        capture_output=True,
    )
    assert result.returncode == -signal.SIGKILL, result.stderr
    sid = _session(result.stdout.decode())
    monkeypatch.setattr(hc_children, "hc_environment", lambda: SimpleNamespace(terminal_id="t123"))
    monkeypatch.setattr(hc_children, "read_hc_core_id", lambda: "core")
    output = _run("chat", "--recover", "-m", "/pending")
    assert _session(output) == sid
    assert "b2" in output and "late" in output and "external" not in output
    assert catalog.read(home, sid).prompts() == ["initial"]
    _run("chat", "--recover", "-m", "never", error=True)
    assert _listed() == [sid]
