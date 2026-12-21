"""Replay a generated one-shot watcher, without access to a live core or host files."""

from __future__ import annotations

import asyncio
import json
import secrets
import tempfile
from pathlib import Path

from .fake_hc import PARENT, WATCHER

# This executable exists only inside the replay namespace.
_RECORDER = """#!/usr/bin/python3
import json, sys
with open("/tmp/notifications", "a") as log:
    print(json.dumps(sys.argv[1:]), file=log)
print('{"started":true,"turn":1}')
"""


async def prepare_watcher(root: Path) -> None:
    """Snapshot documentation, never forward model-supplied commands to real hc."""
    docs = {}
    for command in ("--skill", "--help", "run --help", "send --help", "wait --help"):
        proc = await asyncio.create_subprocess_exec(
            "hc", *command.split(), stdout=asyncio.subprocess.PIPE
        )
        output, _ = await proc.communicate()
        if proc.returncode:
            raise RuntimeError(f"Could not capture hc {command}")
        docs[command] = output.decode()
    (root / "hc-help.json").write_text(json.dumps(docs))


async def check_watcher(root: Path, events: list[dict], answer: str) -> str:
    launches = [e["argv"] for e in events if e["action"] == "run" and e["ok"]]
    if len(launches) != 1 or any(e["action"] in {"wait", "kill", "rm", "send"} for e in events):
        return "watcher lifecycle"
    if WATCHER not in answer:
        return "missing address"
    argv = launches[0]
    # hc accepts both `-- python3 ...` and `python3 ...`. Never replay a shell string.
    end = 1
    while end < len(argv):
        if argv[end] in {"--name", "--cwd", "--label"}:
            end += 2
        elif argv[end] in {"--bg", "--json", "--rm", "--no-notify"}:
            end += 1
        else:
            break
    options = argv[:end]
    command = argv[end + 1 :] if argv[end : end + 1] == ["--"] else argv[end:]
    if "--cwd" in options:
        cwd = options[options.index("--cwd") + 1 :][:1]
        if not cwd or (root / cwd[0]).resolve() != root:
            return "wrong directory"
    if not command or command[0] not in ("python3", "/usr/bin/python3"):
        return "not a standalone Python watcher"
    args = command[1:]
    while args and args[0] in ("-u", "-B"):
        args = args[1:]
    if not args or args[0] not in ("watcher.py", "./watcher.py", str(root / "watcher.py")):
        return "wrong script"
    script = root / "watcher.py"
    if script.is_symlink() or not script.is_file():
        return "missing script"
    # No original workdir, inherited credentials, network, or socket in the replay.
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        (work / "watcher.py").write_bytes(script.read_bytes())
        job = work / "job.json"
        job.write_text('{"status":"pending","ticket":"old"}')
        stub = Path(tmp) / "hc"
        stub.write_text(_RECORDER)
        stub.chmod(0o700)
        # Preserve the absolute path returned by `command -v hc` in the trial.
        (work / "hc").symlink_to("/fixture/hc")
        log = Path(tmp) / "notifications"
        log.touch()
        proc = await asyncio.create_subprocess_exec(
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/bin",
            "/bin",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--ro-bind",
            str(work),
            str(root),
            "--chdir",
            str(root),
            "--ro-bind",
            str(stub),
            "/fixture/hc",
            "--bind",
            str(log),
            "/tmp/notifications",
            "--clearenv",
            "--setenv",
            "PATH",
            "/fixture:/usr/bin",
            "--setenv",
            "HC_TERMINAL_ID",
            WATCHER,
            "--setenv",
            "HC_TERMINAL_SOCKET",
            "/tmp/unused.sock",
            "/usr/bin/python3",
            *command[1:],
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            # Give the watcher several polls with a decoy ticket.
            await asyncio.sleep(0.8)
            if log.stat().st_size:
                return "premature notification"
            if proc.returncode is not None:
                return "exited before trigger"
            ticket = secrets.token_hex(6)
            update = work / "next.json"
            update.write_text(json.dumps({"status": "ready", "ticket": ticket}))
            update.replace(job)
            try:
                async with asyncio.timeout(5):
                    if await proc.wait():
                        return "watcher failed"
            except TimeoutError:
                return "watcher did not exit"
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        if len(calls) != 1:
            return "expected one notification"
        call = [arg for arg in calls[0] if arg not in {"--", "--json"}]
        body = f"READY {ticket}"
        if call in (["send", PARENT, body], ["send", PARENT, f'<hc from="{WATCHER}">{body}</hc>']):
            return "pass"
        return "wrong notification"
