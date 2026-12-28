"""Offline CLI/ATIF contract tests. The fake is the model endpoint, not the agent."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import signal
import sys
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from aiohttp import web
from atif import consolidate, load, loads, validate, validate_bytes
from atif.findings import Finding, Severity
from atif.v1 import Trajectory
from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument
from watchfiles import awatch

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

PROMPT = "Run both probes and report back."
ANSWER = "Both probes completed."
TOOL = "probes__probe"
CALLS = {"call_first": "first", "call_second": "second"}
USAGE = [(17, 7), (29, 5)]
TIMEOUT = 30

PROBE_SERVER = """
import asyncio
import errno
import sys
from pathlib import Path

from fastmcp import FastMCP

mcp = FastMCP("probes")


@mcp.tool()
async def probe(text: str) -> str:
    if text not in {"first", "second"}:
        raise ValueError("unexpected probe input")
    with Path(f"{text}.calls").open("a", encoding="utf-8") as calls:
        calls.write("called\\n")
    if text == "second" and sys.argv[1] == "block":
        await asyncio.Event().wait()
    return f"probe:{text}"


mcp.run(show_banner=False)
"""


def _reply(index: int) -> str:
    prompt_tokens, completion_tokens = USAGE[index]
    if index == 0:
        delta = {
            "tool_calls": [
                {
                    "index": i,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": TOOL, "arguments": json.dumps({"text": text})},
                }
                for i, (call_id, text) in enumerate(CALLS.items())
            ],
        }
        finish = "tool_calls"
    else:
        delta = {"content": ANSWER}
        finish = "stop"

    def chunk(**fields: Any) -> str:
        payload = dict(
            id=f"completion-{index}",
            object="chat.completion.chunk",
            model="local-test",
            created=1,
            **fields,
        )
        return f"data: {json.dumps(payload)}\n\n"

    return (
        chunk(choices=[{"index": 0, "delta": {"role": "assistant", **delta}}])
        + chunk(choices=[{"index": 0, "delta": {}, "finish_reason": finish}])
        + chunk(
            choices=[],
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )
        + "data: [DONE]\n\n"
    )


@dataclass
class Run:
    directory: Path
    process: asyncio.subprocess.Process
    requests: list[dict[str, Any]]
    v1: Path = field(init=False)
    v2: Path = field(init=False)
    journal: Path = field(init=False)

    def __post_init__(self) -> None:
        self.v1 = self.directory / "trajectory.json"
        self.v2 = self.directory / "trajectory.atif.jsonl"
        self.journal = self.directory / "trajectory.atif-e.jsonl"

    def log(self) -> str:
        return (self.directory / "cli.log").read_text(encoding="utf-8")

    async def journal_through(self, marker: bytes, *, side_effect: Path | None = None) -> bytes:
        changes = awatch(self.directory, watch_filter=None, rust_timeout=250, yield_on_timeout=True)
        try:
            async with aclosing(changes), asyncio.timeout(TIMEOUT):
                while True:
                    assert self.process.returncode is None, self.log()
                    with suppress(FileNotFoundError):
                        prefix = self.journal.read_bytes().rpartition(b"\n")[0] + b"\n"
                        if marker in prefix and (
                            side_effect is None or side_effect.read_bytes().endswith(b"called\n")
                        ):
                            return prefix
                    # Recheck on the watcher's timeout too, to cover a change before registration.
                    await anext(changes)
        except TimeoutError as exc:
            raise AssertionError(
                f"Timed out waiting for {marker!r} in the journal.\n{self.log()}"
            ) from exc

    async def partial_batch(self) -> bytes:
        """Wait for A's actual receipt and blocked B's side effect, not elapsed time."""
        return await self.journal_through(
            b"probe:first", side_effect=self.directory / "second.calls"
        )


@asynccontextmanager
async def _launch(
    directory: Path, *, block: bool = False, tty: int | None = None
) -> AsyncGenerator[Run, None]:
    requests: list[dict[str, Any]] = []

    async def complete(request: web.Request) -> web.Response:
        body = await request.json()
        index = len(requests)
        requests.append(body)
        if index >= len(USAGE):
            raise web.HTTPBadRequest(text="unexpected completion request")
        return web.Response(text=_reply(index), content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]

        (directory / "probe.py").write_text(PROBE_SERVER, encoding="utf-8")
        config = {
            "session_history": False,
            "default_model": "generic.local-test",
            "generic": {"base_url": f"http://127.0.0.1:{port}/v1"},
            "mcp": {
                "servers": {
                    "probes": {
                        "command": sys.executable,
                        "args": ["probe.py", "block" if block else "finish"],
                    },
                },
            },
        }
        (directory / "fast-agent.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        home = directory / "home"
        home.mkdir()
        # Allowlist environment so the CLI and its MCP process cannot inherit credentials.
        env = {"HOME": str(home), "PATH": os.defpath, "TERM": "dumb", "PYTHONUTF8": "1"}
        if tty is None:
            mode = ["--isolated", "--message", PROMPT]
        else:
            mode = ["--no-subagents", "--no-shell", "--live", "--live-mode", "fullscreen"]
            env.update(
                TERM="xterm-256color",
                PROMPT_TOOLKIT_NO_CPR="1",  # PTY harness has no emulator to answer queries.
                FAST_AGENT_DISABLE_PROGRAM_STATUS="1",
            )
        with (directory / "cli.log").open("wb") as log:
            child = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "fast_agent.cli",
                "--no-update-check",
                "go",
                *mode,
                "--servers",
                "probes",
                "--trajectory-output",
                "trajectory.json",
                "--atif2" if tty is None else "--atif2-output",
                "trajectory.atif.jsonl",
                cwd=directory,
                env=env,
                start_new_session=tty is not None,
                stdin=asyncio.subprocess.DEVNULL if tty is None else tty,
                stdout=log if tty is None else tty,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                yield Run(directory, child, requests)
            finally:
                if child.returncode is None:
                    with suppress(ProcessLookupError):
                        child.kill()
                    await asyncio.wait_for(child.wait(), TIMEOUT)
    finally:
        await runner.cleanup()


def _only_errors(findings: list[Finding]) -> list[Finding]:
    return [finding for finding in findings if finding.severity == Severity.ERROR]


def _assert_v2(doc: AtifTrajectoriesDocument, *, complete: bool) -> None:
    (root,) = doc.trajectories
    (user,) = [step for step in root.steps if step.source == "user"]
    assert user.message_text == PROMPT
    replies = [step for step in root.steps if step.source == "agent"]
    assert [
        (reply.metrics.input_tokens, reply.metrics.output_tokens)
        for reply in replies
        if reply.metrics is not None
    ] == (USAGE if complete else USAGE[:1])
    assert len(replies) == (2 if complete else 1)
    if complete:
        totals = root.trajectory.final_metrics
        assert totals is not None
        assert (totals.total_input_tokens, totals.total_output_tokens) == (46, 12)
        assert totals.total_llm_calls == 2
        assert replies[1].message_text == ANSWER
        assert not replies[1].actions

    actions = replies[0].actions
    assert len({action.action_id for action in actions}) == 2
    assert [
        (action.extensions or {}).get("ai.fast-agent", {}).get("provider_call_id")
        for action in actions
    ] == list(CALLS)
    assert [(action.name, action.arguments) for action in actions] == [
        (TOOL, {"text": text}) for text in CALLS.values()
    ]
    for action in actions:
        assert action.canonical and action.canonical.type == "mcp_tool"
        route = action.canonical.mcp
        assert route and (route.server_name, route.tool_name) == ("probes", "probe")
    first, second = actions
    assert first.output_text == "probe:first"
    assert first.start_time and first.end_time
    assert first.errored is False
    assert second.start_time
    if complete:
        assert second.output_text == "probe:second"
        assert second.end_time
        assert second.errored is False
    else:
        assert not second.output
        assert second.end_time is None
        assert second.errored is None


def _assert_action_journal(events: AtifEventsDocument, *, complete: bool) -> None:
    # Consolidation can silently merge repeated declarations, so check the source tape too.
    declarations = [
        action
        for record in events.events
        if record.event.step is not None
        for action in record.event.step.actions
    ]
    updates = [record.event.action for record in events.events if record.event.action is not None]
    intents = [*declarations, *(update for update in updates if update.arguments is not None)]
    assert len(intents) == 2
    first, second = declarations
    assert first.action_id != second.action_id
    assert sorted(update.action_id for update in updates if update.start_time) == sorted(
        [first.action_id, second.action_id]
    )
    assert {update.action_id for update in updates} == {first.action_id, second.action_id}
    assert sorted(update.action_id for update in updates if update.end_time) == sorted(
        [first.action_id, second.action_id] if complete else [first.action_id]
    )


def _assert_probes_ran_once(directory: Path) -> None:
    for text in CALLS.values():
        assert (directory / f"{text}.calls").read_bytes() == b"called\n"


async def test_dual_atif_outputs_capture_one_tool_loop(tmp_path: Path) -> None:
    async with _launch(tmp_path) as run:
        assert await asyncio.wait_for(run.process.wait(), TIMEOUT) == 0, run.log()

    assert len(run.requests) == 2
    assert run.requests[0]["messages"][-1] == {"role": "user", "content": PROMPT}
    assert [tool["function"]["name"] for tool in run.requests[0]["tools"]] == [TOOL]
    assert {
        message["tool_call_id"]: json.loads(message["content"])["result"]
        for message in run.requests[1]["messages"]
        if message["role"] == "tool"
    } == {call_id: f"probe:{text}" for call_id, text in CALLS.items()}
    _assert_probes_ran_once(tmp_path)

    for path in (run.v1, run.v2, run.journal):
        assert not _only_errors(validate(path))
    v1 = load(run.v1)
    assert isinstance(v1, Trajectory)
    assert v1.schema_version == "ATIF-v1.8"
    assert [step.message for step in v1.steps if step.source == "user"] == [PROMPT]
    tool_step, final_step = [step for step in v1.steps if step.source == "agent"]
    assert final_step.message == ANSWER
    assert [call.tool_call_id for call in tool_step.tool_calls or []] == list(CALLS)
    assert tool_step.observation
    assert {result.source_call_id: result.content for result in tool_step.observation.results} == {
        call_id: f"probe:{text}" for call_id, text in CALLS.items()
    }

    v2, events = load(run.v2), load(run.journal)
    assert isinstance(v2, AtifTrajectoriesDocument)
    assert isinstance(events, AtifEventsDocument)
    assert v2.meta.schema_version == "ATIF-v2.0"
    assert v2.sessions[0].session_id == v1.session_id
    _assert_v2(v2, complete=True)
    _assert_v2(consolidate(events), complete=True)
    _assert_action_journal(events, complete=True)


@pytest.mark.skipif(sys.platform == "win32", reason="requires SIGKILL")
async def test_atif_hard_kill_leaves_a_readable_partial_tool_batch(tmp_path: Path) -> None:
    async with _launch(tmp_path, block=True) as run:
        prefix = await run.partial_batch()
        assert not run.v2.exists()
        assert not _only_errors(validate_bytes(prefix))
        events = loads(prefix)
        assert isinstance(events, AtifEventsDocument)
        _assert_v2(consolidate(events), complete=False)

        run.process.kill()
        assert await asyncio.wait_for(run.process.wait(), TIMEOUT) == -signal.SIGKILL

    assert len(run.requests) == 1  # The model never received a synthetic batch or continued.
    _assert_probes_ran_once(tmp_path)
    assert not run.v1.exists()
    assert not run.v2.exists()
    assert run.journal.read_bytes().startswith(prefix)
    assert not _only_errors(validate(run.journal))
    events = load(run.journal)
    assert isinstance(events, AtifEventsDocument)
    _assert_v2(consolidate(events), complete=False)
    _assert_action_journal(events, complete=False)


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="Live requires a POSIX PTY")
async def test_live_cancel_does_not_turn_synthetic_errors_into_receipts(tmp_path: Path) -> None:
    import fcntl
    import struct
    import termios

    master, slave = os.openpty()
    loop = asyncio.get_running_loop()
    terminal_output = bytearray()
    changed = asyncio.Event()

    def read_terminal() -> None:
        try:
            terminal_output.extend(os.read(master, 65536))
        except OSError as exc:
            if exc.errno != errno.EIO:  # Linux PTY hangup
                raise
            loop.remove_reader(master)
        changed.set()

    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 110, 0, 0))
        loop.add_reader(master, read_terminal)
        async with _launch(tmp_path, block=True, tty=slave) as run:
            try:
                async with asyncio.timeout(TIMEOUT):
                    # Fullscreen's bracketed-paste enable means Textual has started reading stdin.
                    while b"\x1b[?2004h" not in terminal_output:
                        changed.clear()
                        await changed.wait()
                os.write(master, PROMPT.encode() + b"\r")
                await run.partial_batch()

                os.write(master, b"\x03")  # Ctrl-C: cancel the turn, not the process.
                await run.journal_through(b"interrupted_tool_repair")
                os.write(master, b"/exit\r")
                assert await asyncio.wait_for(run.process.wait(), TIMEOUT) == 0
            except Exception as exc:
                exc.add_note(f"PTY tail: {bytes(terminal_output[-4000:])!r}")
                raise
    finally:
        loop.remove_reader(master)
        os.close(master)
        os.close(slave)

    assert len(run.requests) == 1
    _assert_probes_ran_once(tmp_path)
    for path in (run.journal, run.v2):
        assert not _only_errors(validate(path))
    events, v2 = load(run.journal), load(run.v2)
    assert isinstance(events, AtifEventsDocument)
    assert isinstance(v2, AtifTrajectoriesDocument)
    _assert_action_journal(events, complete=False)
    _assert_v2(v2, complete=False)
    (root,) = v2.trajectories
    assert root.trajectory.status == "cancelled"
    (pending,) = [action for step in root.steps for action in step.actions if not action.end_time]
    interrupted = [
        (record.extension.data.get("action_id"), record.extension.data.get("status"))
        for record in events.extensions
        if record.extension.namespace == "ai.fast-agent"
        and record.extension.data.get("kind") == "action.interrupted"
    ]
    assert interrupted == [(pending.action_id, "cancelled")]
