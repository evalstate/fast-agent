"""Offline CLI processes sharing only a local hc terminal hierarchy."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import aclosing, asynccontextmanager
from typing import TYPE_CHECKING

import atif
import pytest
from watchfiles import awatch

from fast_agent.session.terminal_pointers import read_terminal_pointer
from fast_agent.trace.writer import journal_path

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="fake hc uses a POSIX shebang"),
]


async def test_local_workers_inherit_only_live_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fake only the hc boundary. Neither CLI inherits credentials or a live socket.
    hc = tmp_path / "hc"
    hc.write_text(f"""#!{sys.executable}
import json, sys
if sys.argv[1] == "get":
    address = sys.argv[2]
    parents = {{"t2": "t1", "t3": "t2", "t4": "t1", "t5": "t2"}}
    print(json.dumps({{"address": address, "parent": parents.get(address)}}))
elif sys.argv[1] == "server":
    print('{{"core": {{"id": "offline"}}}}')
else:
    print('{{"terminals": []}}')
""")
    hc.chmod(0o700)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    home = tmp_path / "home"
    home.mkdir()
    output = tmp_path / "coordinator.atif.jsonl"

    @asynccontextmanager
    async def cli(address: str, *args: str) -> AsyncGenerator[None, None]:
        cwd = tmp_path / address
        cwd.mkdir()
        env = {
            "HOME": str(home),
            "PATH": f"{tmp_path}:{os.defpath}",
            "XDG_RUNTIME_DIR": str(runtime),
            "TERM": "dumb",
            "HC_TERMINAL_ID": address,
            "HC_TERMINAL_SOCKET": str(tmp_path / "fake.sock"),
            "PYTHONUTF8": "1",
        }
        log = cwd / "log"
        with log.open("wb") as stream:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "fast_agent.cli",
                "--no-update-check",
                "go",
                "--model",
                "passthrough",
                "--no-shell",
                "--no-subagents",
                "--home",
                str(home / ".fast-agent"),
                *args,
                cwd=cwd,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=stream,
                stderr=stream,
            )
            try:
                yield
                await asyncio.wait_for(proc.communicate(b"worker-turn\n/exit\n"), 30)
                assert proc.returncode == 0, log.read_text()
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

    async def ready(address: str) -> None:
        changes = awatch(runtime, watch_filter=None, rust_timeout=250, yield_on_timeout=True)
        async with aclosing(changes), asyncio.timeout(30):
            while True:
                pointer = read_terminal_pointer("offline", address)
                if pointer and pointer.trace_context:
                    break
                await anext(changes)

    explicit = tmp_path / "override.atif.jsonl"
    standalone = tmp_path / "standalone.atif.jsonl"
    async with cli(
        "t1", "--atif2", str(output), "--atif2-with-session", "--atif2-exclude-tool-errors"
    ):
        await ready("t1")
        async with cli("t2"):
            await ready("t2")
            async with cli("t3", "--atif2", str(explicit), "--atif2-with-session"):
                pass
            sessions = set(home.rglob("session.json"))
            assert sessions
            async with cli("t5", "--atif2", str(standalone)):
                pass
            assert set(home.rglob("session.json")) == sessions
        (worker,) = (tmp_path / "coordinator.children").glob("*.atif.jsonl")
        assert not output.exists()
        assert "worker-turn" in worker.read_text()
        assert "worker-turn" not in journal_path(output).read_text()

    def lineage(path: Path) -> dict[str, str]:
        assert not atif.validate(path)
        assert not atif.validate(journal_path(path))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        (session,) = [row["session"] for row in rows if row["type"] == "session"]
        return session["extensions"]["ai.fast-agent"]

    root, child = lineage(output), lineage(worker)
    assert child["parent_run_id"] == child["root_run_id"] == root["run_id"]
    assert child["run_id"] != root["run_id"]
    assert "parent_run_id" not in lineage(standalone)
    grandchild = lineage(explicit)
    assert grandchild["parent_run_id"] == child["run_id"]
    assert grandchild["root_run_id"] == root["run_id"]
    assert not read_terminal_pointer("offline", "t1")
    async with cli("t4"):
        pass
    assert set(worker.parent.iterdir()) == {worker, journal_path(worker)}
