"""End-to-end PTY regression tests for immediate fullscreen WorkbenchApp startup."""

from __future__ import annotations

import errno
import json
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import closing, suppress
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.ui.live.stream_renderer import strip_ansi

if TYPE_CHECKING:
    from pathlib import Path

pty = pytest.importorskip("pty")
termios = pytest.importorskip("termios")

ENTER_ALT, LEAVE_ALT, CLEAR, PASTE = b"\x1b[?1049h", b"\x1b[?1049l", b"\x1b[2J", b"\x1b[?2004h"

FAKE_MCP = r"""
import json, os, select, sys
from pathlib import Path

ctl, mode = Path(sys.argv[1]), sys.argv[2]

def log(event, **kw):
    with (ctl / "events.jsonl").open("a") as output:
        print(json.dumps({"event": event, "pid": os.getpid(), **kw}), file=output)

for raw in sys.stdin:
    msg = json.loads(raw)
    if "id" not in msg:
        continue
    method = msg["method"]
    if method == "initialize":
        log("initialize_blocked")
        while not (ctl / "release").exists():
            if (ctl / "fail").exists():
                log("fail_exit")
                sys.exit(2)
            if select.select([sys.stdin], [], [], 0.02)[0] and not sys.stdin.readline():
                sys.exit(0)
        result = {
            "protocolVersion": msg["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "delayed", "version": "0.1"},
        }
    elif method == "tools/list":
        if mode == "question":
            question = {
                "message": "Choose workspace",
                "mode": "form",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"folder": {"type": "string"}},
                    "required": ["folder"],
                },
            }
            print(json.dumps({"jsonrpc": "2.0", "id": "q", "method": "elicitation/create",
                              "params": question}), flush=True)
            answer = json.loads(sys.stdin.readline())
            log("answer", response=answer)
        if mode == "disconnect":
            log("disconnect")
            print('{"jsonrpc":"2.0",', end="", flush=True)
            sys.exit(1)
        schema = {"type": "object", "properties": {"msg": {"type": "string"}}}
        result = {"tools": [{"name": "ping", "description": "ping", "inputSchema": schema}]}
    elif method == "tools/call":
        args = msg["params"]["arguments"]
        log("tools_call", args=args)
        result = {"content": [{"type": "text", "text": "PONG:" + args["msg"]}]}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
"""


def _wait_dead(pids: set[int], timeout: float = 5.0) -> list[int]:
    def alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
                s = fh.read()
            return s[s.rfind(")") + 2 : s.rfind(")") + 3] != "Z"
        except ProcessLookupError:
            return False
        except OSError:
            return True

    end = time.monotonic() + timeout
    while time.monotonic() < end and any(alive(p) for p in pids):
        time.sleep(0.05)
    return [p for p in pids if alive(p)]


class _PtyEnv:
    def __init__(self, tmp_path: Path, mode: str, *extra: str, picker: bool = False) -> None:
        self.work, self.ctl = tmp_path, tmp_path / "ctl"
        self.ctl.mkdir()
        self.script = tmp_path / "fake_mcp.py"
        self.script.write_text(FAKE_MCP, encoding="utf-8")
        args = json.dumps([str(self.script), str(self.ctl), mode])
        cfg = f"tui:\n  live: true\nmcp:\n  servers:\n    delayed:\n      command: {json.dumps(sys.executable)}\n      args: {args}\n"
        (self.work / "fastagent.config.yaml").write_text(cfg, encoding="utf-8")
        self.env = {
            "HOME": str(tmp_path),
            "PATH": os.environ["PATH"],
            "TERM": "xterm-256color",
            "FAST_AGENT_AUTH_FILE": str(tmp_path / "auth.json"),
            "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
            "FAST_AGENT_DISABLE_PROGRAM_STATUS": "1",
        }
        self.cli = [sys.executable, "-m", "fast_agent.cli", "--no-update-check"]
        self.servers = ["--servers", "delayed"]
        self.extra = extra if picker else ("--model", "passthrough", *extra)
        self.master, self.proc, self.out = None, None, bytearray()

    def __enter__(self) -> _PtyEnv:
        m, s = pty.openpty()
        termios.tcsetwinsize(s, (32, 108))
        self.master = m
        cmd = [*self.cli, "-x", *self.servers, *self.extra]
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=self.work,
                env=self.env,
                stdin=s,
                stdout=s,
                stderr=s,
                start_new_session=True,
            )
        finally:
            os.close(s)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.proc and self.proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait(timeout=5)
        if self.master is not None:
            os.close(self.master)
        for pid in self.pids():
            with suppress(OSError), open(f"/proc/{pid}/cmdline", "rb") as fh:
                if str(self.script).encode() in fh.read():
                    os.kill(pid, signal.SIGKILL)

    def events(self) -> list[dict[str, Any]]:
        p = self.ctl / "events.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines() if x] if p.exists() else []

    def pids(self) -> set[int]:
        return {int(e["pid"]) for e in self.events() if "pid" in e}

    def text(self) -> str:
        return strip_ansi(self.out.decode("utf-8", errors="replace"))

    def drain(self, sec: float = 0.3) -> None:
        end = time.monotonic() + sec
        while self.master is not None and time.monotonic() < end:
            rem = min(0.05, max(0.0, end - time.monotonic()))
            if not select.select([self.master], [], [], rem)[0]:
                if self.proc and self.proc.poll() is not None:
                    break
                continue
            try:
                chunk = os.read(self.master, 65536)
            except OSError as exc:
                if exc.errno in (errno.EIO, errno.EBADF):
                    break
                raise
            if not chunk:
                break
            self.out.extend(chunk)

    def wait_event(self, name: str, timeout: float = 15.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end and not any(e.get("event") == name for e in self.events()):
            # Keep consuming frames like a real terminal. A full PTY can block
            # startup before the fake server receives its initialize request.
            self.drain(0.02)
            if self.proc and self.proc.poll() is not None:
                break
        assert any(e.get("event") == name for e in self.events()), (
            f"Missing {name!r}; tail={self.text()[-400:]!r}"
        )

    def wait_for(self, marker: bytes | str, timeout: float = 15.0, *, after: int = 0) -> None:
        def seen() -> bool:
            if isinstance(marker, bytes):
                return self.out.find(marker, after) != -1
            return marker in strip_ansi(self.out[after:].decode("utf-8", errors="replace"))

        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if seen():
                return
            self.drain(0.08)
            if self.proc and self.proc.poll() is not None:
                break
        assert seen(), f"Missing {marker!r}; tail={self.text()[-400:]!r}"

    def wait_exit(self, timeout: float = 10.0) -> int:
        assert self.proc is not None
        end = time.monotonic() + timeout
        while self.proc.poll() is None and time.monotonic() < end:
            if self.master is None:
                time.sleep(0.05)
            else:
                self.drain(0.05)
        self.drain(0.1)
        assert self.proc.returncode is not None, f"Hung on exit; tail={self.text()[-400:]!r}"
        return self.proc.returncode

    def assert_one_screen(self) -> None:
        assert self.out.count(ENTER_ALT) == 1
        assert LEAVE_ALT not in self.out and CLEAR not in self.out

    def quit_workbench(self) -> None:
        assert self.master is not None
        # A response can render before the turn is idle. Confirm the exit if
        # the Workbench is still busy.
        os.write(self.master, b"\x04\x04")
        assert self.wait_exit() == 0

    def wait_connecting(self) -> None:
        self.wait_event("initialize_blocked")
        self.wait_for(PASTE)
        self.wait_for("enter queue")
        self.assert_one_screen()


def test_remote_startup_authorizes_inside_the_workbench(tmp_path: Path) -> None:
    env = _PtyEnv(tmp_path, "unused", picker=True)
    (tmp_path / "fastagent.config.yaml").write_text(
        "tui:\n  live: true\nmcp:\n  servers:\n    delayed:\n      url: https://example.com/mcp\n"
    )
    # Stand in for a remote login; never connect to the network.
    wrapper = """
from fast_agent.cli.__main__ import main
from fast_agent.cli.runtime import agent_setup
from fast_agent.mcp.oauth_prompt import (
    OAuthCallbackPromptRequest,
    resolve_live_oauth_callback_prompt,
)

async def auth(*args, **kwargs):
    callback = "http://localhost:3030/callback?code=c&state=s"
    request = OAuthCallbackPromptRequest(
        server_name="delayed",
        authorization_url="https://example.com/authorize",
        redirect_uri="http://localhost:3030/callback",
        abort_event=None,
        reason="test",
        awaiting_browser=True,
    )
    assert await resolve_live_oauth_callback_prompt()(request) == callback

agent_setup.run_cli_flow = auth
main()
"""
    env.cli = [sys.executable, "-c", wrapper, "--no-update-check"]
    with env:
        assert env.master is not None
        env.wait_for("Choose a model")
        os.write(env.master, b"\r")
        env.wait_for("waiting for browser")
        env.assert_one_screen()
        os.write(env.master, b"http://localhost:3030/callback?code=c&state=s")
        env.wait_for("callback•••")
        assert "code=c" not in env.text() and "state=s" not in env.text()
        os.write(env.master, b"\r")
        assert env.wait_exit() == 0


@pytest.mark.parametrize("picker", [False, True], ids=["direct", "picker"])
def test_first_prompt_reports_idle_only_after_startup(tmp_path: Path, picker: bool) -> None:
    env = _PtyEnv(tmp_path, "barrier", picker=picker)
    env.env.pop("FAST_AGENT_DISABLE_PROGRAM_STATUS")
    idle = b"\x1b]7501;state=idle"
    with env:
        assert env.master is not None
        if picker:
            env.wait_for("Choose a model")
            env.wait_for(b"\x1b]7501;state=blocked")
            os.write(env.master, b"\r")
            env.wait_for(b"\x1b]7501;state=working")
        env.wait_connecting()
        assert idle not in env.out
        (env.ctl / "release").touch()
        env.wait_for(idle)
        os.write(env.master, b"\x04")
        assert env.wait_exit() == 0


def test_startup_question_uses_workbench_and_preserves_draft(tmp_path: Path) -> None:
    with _PtyEnv(tmp_path, "question") as env:
        assert env.master is not None
        env.wait_connecting()
        os.write(env.master, b"kept")
        env.wait_for("kept")
        (env.ctl / "release").touch()
        env.wait_for("Choose workspace")
        os.write(env.master, b"\x1b")
        env.wait_event("answer")
        answer = next(e["response"] for e in env.events() if e["event"] == "answer")
        assert answer["result"]["action"] == "cancel"
        env.wait_for("passthrough")
        os.write(env.master, b"-draft")
        env.wait_for("kept-draft")
        env.assert_one_screen()
        os.write(env.master, b"\x03\x04")
        assert env.wait_exit() == 0


def test_no_servers_accepts_input_while_agent_is_loading(tmp_path: Path) -> None:
    env = _PtyEnv(tmp_path, "unused")
    env.servers = []
    # Hold the real runtime before it opens the session, not on a timing threshold.
    wrapper = """
import asyncio
from pathlib import Path
from fast_agent.cli.__main__ import main
from fast_agent.cli.runtime import agent_setup

run = agent_setup.run_cli_flow
async def delayed(*args, **kwargs):
    while not Path("ctl/release").exists():
        await asyncio.sleep(0.02)
    return await run(*args, **kwargs)
agent_setup.run_cli_flow = delayed
main()
"""
    env.cli = [sys.executable, "-c", wrapper, "--no-update-check"]
    with env:
        assert env.master is not None
        env.wait_for("enter queue")
        # The keybar can reach the PTY a frame before the startup screen.
        env.wait_for(f"fast-agent {version('fast-agent-mcp')}")
        assert "passthrough" in env.text()
        assert "Starting agent" not in env.text()
        assert "fast-agent dev" not in env.text()
        # Reports can arrive interleaved with typing; neither may consume the other.
        os.write(env.master, b"/he\x1b[6;16;8t\x1b[?62;4c\x1b_Gi=42;OK\x1b\\lp\r")
        env.wait_for("queued /help")
        assert "workbench commands" not in env.text()
        (env.ctl / "release").touch()
        env.wait_for("workbench commands")
        env.assert_one_screen()
        env.quit_workbench()


def _seed_resume_history(tmp_path: Path) -> None:
    """Seed the isolated CLI home without launching a second agent."""
    import asyncio

    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.session.session_manager import SessionManager

    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent")
    with closing(manager):
        session = manager.create_session()
        agent = LlmAgent(AgentConfig("agent", model="passthrough"))
        agent.load_message_history([Prompt.user("earlier-seed"), Prompt.assistant("earlier-reply")])
        asyncio.run(session.save_history(agent))


@pytest.mark.parametrize("resume", [False, True], ids=["fresh", "resume"])
def test_startup_workbench_queues_and_dispatches_once(tmp_path: Path, resume: bool) -> None:
    env = _PtyEnv(tmp_path, "barrier", *(["--resume"] if resume else []), picker=not resume)
    if resume:
        _seed_resume_history(tmp_path)
    with env:
        assert env.master is not None
        if not resume:
            env.wait_for("Choose a model")
            os.write(env.master, b"\r")
        env.wait_connecting()
        if resume:
            assert "Choose a model" not in env.text()
        tag = "resumed-once" if resume else "queued-once"
        # The next draft may be in the same read as Enter.
        first = f'***CALL_TOOL delayed__ping {{"msg":"{tag}"}}\r'
        second = '***CALL_TOOL delayed__ping {"msg":"follow-up"}\r'
        os.write(env.master, (first + second + "continued").encode())
        env.wait_for(tag)
        env.wait_for("continued")
        assert not [e for e in env.events() if e.get("event") == "tools_call"]
        assert f"PONG:{tag}" not in env.text()
        (env.ctl / "release").write_text("go\n", encoding="utf-8")
        env.wait_for(f"PONG:{tag}")
        env.wait_for("PONG:follow-up")
        if resume:
            env.wait_for("earlier-seed")
        env.assert_one_screen()
        os.write(env.master, b"-draft\r")
        env.wait_for("continued-draft")
        env.quit_workbench()
        assert LEAVE_ALT in env.out
        calls = [e for e in env.events() if e.get("event") == "tools_call"]
        assert [call["args"]["msg"] for call in calls] == [tag, "follow-up"]
        assert _wait_dead(env.pids()) == []


def test_startup_workbench_ctrl_c_cancels_hung_and_cleans_children(tmp_path: Path) -> None:
    with _PtyEnv(tmp_path, "hang") as env:
        env.wait_connecting()
        pids = env.pids()
        assert pids and env.master is not None and env.proc is not None
        os.write(env.master, b"\x03")
        env.drain(0.6)
        if env.proc.poll() is None:
            os.write(env.master, b"\x03")
        env.wait_for(LEAVE_ALT)
        env.wait_exit()
        assert _wait_dead(pids) == []


@pytest.mark.parametrize("interactive", [True, False], ids=["workbench", "one-shot"])
def test_uvx_crash_allows_interactive_retry_but_fails_one_shot(
    tmp_path: Path, interactive: bool
) -> None:
    env = _PtyEnv(tmp_path, "unused", *([] if interactive else ["--message", "hello"]))
    env.servers = ["--uvx", "concierge"]
    # Reproduce a failing package import without fetching or running a third-party package.
    launcher = tmp_path / "uvx"
    launcher.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "assert sys.argv[1:] == ['concierge']\n"
        "print('Traceback (most recent call last):', file=sys.stderr)\n"
        "print('    import pkg_resources', file=sys.stderr)\n"
        "print(\"ModuleNotFoundError: No module named 'pkg_resources'\", file=sys.stderr)\n"
        "sys.exit(1)\n"
    )
    launcher.chmod(0o700)
    env.env["PATH"] = str(tmp_path) + os.pathsep + env.env["PATH"]
    env.env["UV_OFFLINE"] = "1"
    with env:
        assert env.master is not None and env.proc is not None
        if not interactive:
            assert env.wait_exit() == 1
            assert "ModuleNotFoundError: No module named 'pkg_resources'" in env.text()
            assert ENTER_ALT not in env.out
            return

        env.wait_for("ModuleNotFoundError: No module named 'pkg_resources'")
        env.wait_for("/mcp for")
        assert "MCP server 'concierge' failed to start" in env.text()
        assert "import pkg_resources" not in env.text()
        env.assert_one_screen()

        # Merely looking at the diagnostics must not run the launcher again.
        launcher.write_text(launcher.read_text().replace("pkg_resources", "another_dependency"))
        os.write(env.master, b"/mcp\r")
        env.wait_for("0/1 connected")
        env.wait_for("r retry")
        os.write(env.master, b"\r")
        env.wait_for("import pkg_resources")
        assert "another_dependency" not in env.text()
        os.write(env.master, b"r")
        env.wait_for("import another_dependency")

        # Fix the launcher and use the newly discovered tool without restarting.
        launcher.write_text(
            f"#!{sys.executable}\nimport sys\nsys.argv = ['peer', {str(env.ctl)!r}, 'barrier']\n"
            + FAKE_MCP
        )
        (env.ctl / "release").touch()
        os.write(env.master, b"r")
        env.wait_for("concierge reconnected")
        os.write(env.master, b"\x1b")
        env.wait_for("1/1 connected")
        os.write(env.master, b"\x1b")
        env.drain()
        os.write(env.master, b'***CALL_TOOL concierge__ping {"msg":"retry-ok"}\r')
        env.wait_for("PONG:retry-ok")
        env.assert_one_screen()
        env.quit_workbench()
        assert env.out.count(LEAVE_ALT) == 1
        assert b"ModuleNotFoundError" not in env.out.split(LEAVE_ALT)[-1]
        assert _wait_dead(env.pids()) == []


@pytest.mark.parametrize("mode", ["fullscreen", "scrollback"])
def test_mcp_f5_connects_without_leaving_the_picker(tmp_path: Path, mode: str) -> None:
    # A headless WorkbenchApp doesn't exercise the CLI's startup controller handoff.
    env = _PtyEnv(tmp_path, "barrier", "--live-mode", mode)
    env.servers = []
    if mode == "scrollback":
        config = tmp_path / "fastagent.config.yaml"
        config.write_text(config.read_text() + "logger:\n  enable_prompt_marks: true\n")
    with env:
        assert env.master is not None
        env.wait_for("F3 view mode")
        os.write(env.master, b"/mcp")
        env.wait_for("/mcp")
        os.write(env.master, b"\r")
        env.wait_for("f5 MCP Config")
        os.write(env.master, b"\x1b[15~")
        env.wait_for("c connect now")
        assert not env.events()

        os.write(env.master, b"c")
        env.wait_event("initialize_blocked")
        env.wait_for("Connecting to delayed")
        (env.ctl / "release").touch()
        env.wait_for("delayed connected")
        env.wait_for("State: attached")
        os.write(env.master, b"\x1b")
        env.wait_for("1/1 connected")
        os.write(env.master, b"\x1b")
        env.drain()
        os.write(env.master, b'***CALL_TOOL delayed__ping {"msg":"from-f5"}')
        env.wait_for("from-f5")
        submitted_at = len(env.out)
        os.write(env.master, b"\r")
        env.wait_for("PONG:from-f5")
        assert len(env.pids()) == 1
        if mode == "scrollback":
            # Scrollback ignores Ctrl+D while busy. Wait for the next input
            # prompt, not just the response or an earlier prompt in the PTY.
            turn_start = b"\x1b]133;C\x07"
            env.wait_for(turn_start, after=submitted_at)
            env.wait_for(b"\x1b]133;A\x07", after=env.out.index(turn_start, submitted_at))
            os.write(env.master, b"\x04")
            assert env.wait_exit() == 0
        else:
            env.quit_workbench()
        assert _wait_dead(env.pids()) == []


def test_configured_server_can_be_detached_attached_and_reconnected(tmp_path: Path) -> None:
    with _PtyEnv(tmp_path, "barrier") as env:
        (env.ctl / "release").touch()
        env.wait_for("delayed connected")
        master = env.master
        assert master is not None

        def command(text: str, expected: str) -> None:
            os.write(master, (text + "\r").encode())
            env.wait_for(expected)

        command("/mcp disconnect delayed", "Disconnected MCP server 'delayed'")
        command("/mcp reconnect delayed", "is configured but not attached")
        command("/mcp attach delayed", "delayed attached")
        command('***CALL_TOOL delayed__ping {"msg":"attached"}', "PONG:attached")
        command("/mcp reconnect delayed", "delayed reconnected")
        command('***CALL_TOOL delayed__ping {"msg":"reconnected"}', "PONG:reconnected")

        calls = [e for e in env.events() if e["event"] == "tools_call"]
        assert [call["args"]["msg"] for call in calls] == ["attached", "reconnected"]
        assert calls[0]["pid"] != calls[1]["pid"]
        env.assert_one_screen()
        env.quit_workbench()
        assert _wait_dead(env.pids()) == []


def test_failed_cli_target_can_be_dismissed_and_replaced(tmp_path: Path) -> None:
    env = _PtyEnv(tmp_path, "barrier")
    env.servers = ["--stdio", str(tmp_path / "missing")]
    (env.ctl / "release").touch()
    with env:
        assert env.master is not None
        env.wait_for("MCP server 'missing' failed to start")
        os.write(env.master, b"/mcp\r")
        env.wait_for("d dismiss")
        os.write(env.master, b"d")
        env.wait_for("Dismissed failed MCP server 'missing'")
        os.write(
            env.master,
            f"/mcp connect --name missing {sys.executable} {env.script} {env.ctl} barrier\r".encode(),
        )
        env.wait_for("missing connected")
        os.write(env.master, b'***CALL_TOOL missing__ping {"msg":"replacement"}\r')
        env.wait_for("PONG:replacement")
        env.assert_one_screen()
        env.quit_workbench()
        assert _wait_dead(env.pids()) == []


def test_failed_startup_retry_keeps_healthy_server_and_queued_tool_call(tmp_path: Path) -> None:
    env = _PtyEnv(tmp_path, "barrier")
    missing = tmp_path / "missing"
    env.servers.extend(["--stdio", str(missing)])
    with env:
        env.wait_connecting()
        assert env.master is not None
        os.write(env.master, b'***CALL_TOOL delayed__ping {"msg":"queued"}\r')
        env.wait_for("queued")
        (env.ctl / "release").touch()
        env.wait_for("MCP server 'missing' failed to start")
        env.wait_for("PONG:queued")

        missing.write_text(
            f"#!{sys.executable}\nimport sys\nsys.argv = ['peer', {str(env.ctl)!r}, 'barrier']\n"
            + FAKE_MCP
        )
        missing.chmod(0o700)
        os.write(env.master, b"/mcp reconnect missing\r")
        env.wait_for("missing reconnected")
        os.write(env.master, b'***CALL_TOOL delayed__ping {"msg":"after-retry"}\r')
        env.wait_for("PONG:after-retry")
        calls = [e for e in env.events() if e["event"] == "tools_call"]
        assert [c["args"]["msg"] for c in calls] == ["queued", "after-retry"]
        assert calls[0]["pid"] == calls[1]["pid"]
        env.assert_one_screen()
        env.quit_workbench()
        assert _wait_dead(env.pids()) == []


def test_startup_workbench_can_submit_draft_after_server_failure(tmp_path: Path) -> None:
    with _PtyEnv(tmp_path, "barrier") as env:
        env.wait_connecting()
        assert env.master is not None
        os.write(env.master, b"precious-draft-42")
        env.wait_for("precious-draft-42")
        (env.ctl / "fail").touch()
        env.wait_event("fail_exit")
        env.wait_for("MCP server 'delayed' failed to start")
        os.write(env.master, b"-sent\r")
        env.wait_for("precious-draft-42-sent")
        env.assert_one_screen()
        env.quit_workbench()
        assert _wait_dead(env.pids()) == []


def test_early_terminal_loss_closes_hung_server(tmp_path: Path) -> None:
    with _PtyEnv(tmp_path, "hang") as env:
        env.wait_connecting()
        assert env.master is not None
        os.close(env.master)
        env.master = None
        env.wait_exit()
        assert _wait_dead(env.pids()) == []


def test_disconnect_during_discovery_restores_terminal(tmp_path: Path) -> None:
    with _PtyEnv(tmp_path, "disconnect") as env:
        env.wait_connecting()
        (env.ctl / "release").touch()
        env.wait_event("disconnect")
        env.wait_for("MCP server 'delayed' failed to start")
        env.assert_one_screen()
        assert env.master is not None
        os.write(env.master, b"\x04")
        assert env.wait_exit() == 0
        assert env.out.count(LEAVE_ALT) == 1
        assert _wait_dead(env.pids()) == []
