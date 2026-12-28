#!/usr/bin/env python3
"""Generate and verify A2A getting-started docs assets.

This script keeps docs examples, smoke-test commands, and captured output aligned.
It starts the deterministic fake A2A server, runs the documented CLI examples,
and writes the snippets consumed by docs/docs/a2a/getting-started.md.
The record command captures the Live client and a local passthrough server in a PTY.

Usage:
    uv run scripts/a2a_docs_pipeline.py generate
    uv run scripts/a2a_docs_pipeline.py check
    uv run scripts/a2a_docs_pipeline.py record
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def _load_docs_asset_helpers():
    try:
        from docs_assets import (
            asciinema_index_problems,
            record_asciinema_cast,
            require_recording_tools,
            write_asciinema_index,
        )

        return (
            record_asciinema_cast,
            require_recording_tools,
            write_asciinema_index,
            asciinema_index_problems,
        )
    except ModuleNotFoundError:
        path = Path(__file__).resolve().parent / "docs_assets.py"
        spec = importlib.util.spec_from_file_location("docs_assets", path)
        if spec is None or spec.loader is None:
            raise
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return (
            module.record_asciinema_cast,
            module.require_recording_tools,
            module.write_asciinema_index,
            module.asciinema_index_problems,
        )


(
    record_asciinema_cast,
    require_recording_tools,
    write_asciinema_index,
    asciinema_index_problems,
) = _load_docs_asset_helpers()

ROOT = Path(__file__).resolve().parent.parent
DOCS_A2A = ROOT / "docs" / "docs" / "a2a"
SNIPPETS = DOCS_A2A / "snippets"
ASSETS = ROOT / "docs" / "docs" / "assets" / "a2a"
PORT = 41242
BASE_URL = f"http://127.0.0.1:{PORT}"

START_FAKE_SERVER = f"uv run python tests/integration/a2a/fake_server.py --port {PORT}\n"
HELLO_COMMAND = f"""uv run fast-agent -x \\
  --a2a {BASE_URL} \\
  --a2a-transport JSONRPC \\
  --message "hello" \\
  --quiet
"""
FILES_COMMAND = f"""uv run fast-agent -x \\
  --a2a {BASE_URL} \\
  --a2a-transport HTTP+JSON \\
  --message "respond with files" \\
  --quiet
"""
AGENT_CARD = f"""type: a2a
name: fake_remote
url: {BASE_URL}
transport: JSONRPC
"""
TUI_SESSION = "/a2a help\nhelp\n/a2a status\n/a2a transport\nrespond with files\nneed input\nblue\n"

STATIC_SNIPPETS = {
    "start-fake-server.sh": START_FAKE_SERVER,
    "cli-hello-command.sh": HELLO_COMMAND,
    "cli-files-command.sh": FILES_COMMAND,
    "agent-card.yaml": AGENT_CARD,
    "tui-session.txt": TUI_SESSION,
}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _run(command: str) -> str:
    result = subprocess.run(
        command,
        cwd=ROOT,
        shell=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {command}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return result.stdout.strip() + "\n"


def _wait_for_server(process: subprocess.Popen[str]) -> None:
    deadline = time.monotonic() + 10
    url = f"{BASE_URL}/.well-known/agent-card.json"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("fake A2A server exited before it was ready")
        try:
            with urllib.request.urlopen(url, timeout=0.5) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"fake A2A server did not become ready at {url}")


def _start_server() -> subprocess.Popen[str]:
    process = subprocess.Popen(
        [
            "uv",
            "run",
            "python",
            "tests/integration/a2a/fake_server.py",
            "--port",
            str(PORT),
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(0.2)
    if process.poll() is not None:
        stdout = process.stdout.read() if process.stdout else ""
        stderr = process.stderr.read() if process.stderr else ""
        raise RuntimeError(
            f"fake A2A server exited immediately. Is port {PORT} already in use?\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )
    _wait_for_server(process)
    return process


def _stop_server(process: subprocess.Popen[str]) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _shell_quote(value: str | Path) -> str:
    return shlex.quote(str(value))


def generate() -> None:
    SNIPPETS.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    for filename, text in STATIC_SNIPPETS.items():
        _write(SNIPPETS / filename, text)

    server = _start_server()
    try:
        _write(SNIPPETS / "cli-hello-output.txt", _run(HELLO_COMMAND))
        _write(SNIPPETS / "cli-files-output.txt", _run(FILES_COMMAND))
    finally:
        _stop_server(server)


def check() -> None:
    expected = dict(STATIC_SNIPPETS)
    expected["cli-hello-output.txt"] = "fake echo: hello [text]\n"
    expected["cli-files-output.txt"] = (
        "file response\n"
        "[report.pdf](https://example.com/report.pdf) (application/pdf)\n"
        "```json\n"
        "{\n"
        '  "ok": true,\n'
        '  "source": "fake-a2a-server"\n'
        "}\n"
        "```\n"
        "[note.txt: 3 bytes text/plain]\n"
    )
    missing_or_changed: list[str] = []
    for filename, text in expected.items():
        path = SNIPPETS / filename
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            missing_or_changed.append(str(path.relative_to(ROOT)))
    required_assets = [
        ASSETS / "a2a-client-input-required.cast",
        ASSETS / "a2a-server-card.cast",
        ROOT / "docs" / "docs" / "assets" / "vendor" / "asciinema-player" / "asciinema-player.css",
        ROOT / "docs" / "docs" / "assets" / "vendor" / "asciinema-player" / "catppuccin.css",
        ROOT
        / "docs"
        / "docs"
        / "assets"
        / "vendor"
        / "asciinema-player"
        / "asciinema-player.min.js",
    ]
    for asset in required_assets:
        if not asset.exists():
            missing_or_changed.append(str(asset.relative_to(ROOT)))

    page = DOCS_A2A / "getting-started.md"
    page_text = page.read_text(encoding="utf-8") if page.exists() else ""
    for stale_text in [
        "AsciinemaPlayer.create",
        "data-a2a-terminal-theme",
        "a2a-terminal-theme-switch",
        "a2a-streaming-files.cast",
    ]:
        if stale_text in page_text:
            missing_or_changed.append(f"{page.relative_to(ROOT)} still contains {stale_text}")

    page_assets = {
        DOCS_A2A / "client.md": "a2a-client-input-required.cast",
        DOCS_A2A / "server.md": "a2a-server-card.cast",
    }
    for asset_page, cast in page_assets.items():
        asset_page_text = asset_page.read_text(encoding="utf-8") if asset_page.exists() else ""
        if f'data-fa-asciinema-cast="../../assets/a2a/{cast}"' not in asset_page_text:
            missing_or_changed.append(f"{asset_page.relative_to(ROOT)} missing embed for {cast}")
        for stale_text in [
            "AsciinemaPlayer.create",
            "a2a-terminal-demo",
            "a2a-client-cli.cast",
            "a2a-real-llm-hf-streaming.cast",
        ]:
            if stale_text in asset_page_text:
                missing_or_changed.append(
                    f"{asset_page.relative_to(ROOT)} still contains {stale_text}"
                )
    missing_or_changed.extend(asciinema_index_problems())

    if missing_or_changed:
        raise SystemExit(
            "A2A docs snippets/assets are stale; run `uv run scripts/a2a_docs_pipeline.py generate`.\n"
            + "\n".join(missing_or_changed)
        )


_RECORDING_DRIVER = r"""#!/bin/bash
set -euo pipefail
PORT=$1
ROOT=$2
CARD="http://127.0.0.1:$PORT/.well-known/agent-card.json"

# Do not accidentally record against a different process on the demo port.
python - "$PORT" <<'PYTHON'
import socket
import sys

with socket.socket() as listener:
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", int(sys.argv[1])))
PYTHON

stop_server() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}

wait_for_card() {
  for _ in {1..80}; do
    kill -0 "$SERVER_PID" 2>/dev/null || break
    if curl -fsS --max-time 1 "$CARD" >/dev/null 2>&1; then
      return
    fi
    sleep 0.1
  done
  echo "The local A2A server did not start." >&2
  cat server.log >&2
  return 1
}
"""


def _record_a2a_cast(
    driver: Path,
    script: str,
    *,
    output: Path,
    title: str,
    port: int,
    cols: int,
    rows: int,
    idle_time_limit: float,
) -> None:
    driver = driver.resolve()
    driver.write_text(_RECORDING_DRIVER + script, encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="capture-", dir=driver.parent) as temporary:
        workspace = Path(temporary)
        home = workspace / "home"
        home.mkdir()
        # Use the current project's installed checkout without exposing checkout config.
        env = {
            "HOME": str(home),
            "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"])),
            "SHELL": "/bin/bash",
            "TERM": "xterm-256color",
            "COLORTERM": "truecolor",
            "LANG": "C.UTF-8",
            "FAST_AGENT_KEYRING_NOTICE": "0",
        }
        cast = workspace / output.name
        record_asciinema_cast(
            output=cast,
            title=title,
            command=f"exec /bin/bash {_shell_quote(driver)} {port} {_shell_quote(ROOT)}",
            cols=cols,
            rows=rows,
            idle_time_limit=idle_time_limit,
            cwd=workspace,
            env=env,
        )
        header, *lines = cast.read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
        # Trim launch latency; preserve the pauses between actual terminal events.
        start = events[0][0]
        for event in events:
            event[0] = round(event[0] - start, 6)
        _write(output, "\n".join([header, *(json.dumps(event) for event in events)]) + "\n")


def _record_input_required(driver: Path) -> None:
    _record_a2a_cast(
        driver,
        r"""
mux() { tmux -S "$PWD/tmux.sock" -f /dev/null "$@"; }
cleanup() {
  mux kill-server 2>/dev/null || true
  stop_server
}
wait_for_pane() {
  for _ in {1..80}; do
    if [[ "$(mux capture-pane -pt demo)" == *"$1"* ]]; then
      return
    fi
    sleep 0.1
  done
  printf 'The demo did not show %s\n' "$1" >&2
  mux capture-pane -pt demo >&2 || true
  return 1
}
type_text() {
  local text=$1
  for ((i=0; i<${#text}; i++)); do
    mux send-keys -lt demo "${text:i:1}"
    sleep 0.065
  done
  sleep 0.22
  mux send-keys -t demo Enter
}

python "$ROOT/tests/integration/a2a/fake_server.py" --host 127.0.0.1 --port "$PORT" >server.log 2>&1 &
SERVER_PID=$!
trap cleanup EXIT
wait_for_card
read -r rows cols < <(stty size)
mux new-session -d -s demo -x "$cols" -y "$rows" \
  "exec fast-agent --no-update-check go --no-home --model passthrough --no-a2a-oauth \
  --a2a http://127.0.0.1:$PORT --a2a-transport JSONRPC"
mux set-option -t demo status off
wait_for_pane 'a2a_remote'
wait_for_pane '❯'
# Open on the first meaningful turn, after the startup splash.
mux send-keys -lt demo 'need input'
mux send-keys -t demo Enter
wait_for_pane 'Please provide the missing value.'

(
  trap 'mux detach-client -s demo 2>/dev/null || true' EXIT
  sleep 1.75
  type_text '/a2a tasks'
  wait_for_pane '0 finished, 1 pending'
  sleep 2.9
  mux send-keys -t demo Escape
  sleep 0.22
  mux send-keys -t demo Escape
  wait_for_pane 'needs input'
  type_text 'blue'
  wait_for_pane 'input received: blue'
  sleep 2.15
  type_text '/a2a tasks'
  wait_for_pane 'TASK_STATE_COMPLETED'
  sleep 1.5
) &
demo_pid=$!
mux attach-session -t demo
wait "$demo_pid"
""",
        output=ASSETS / "a2a-client-input-required.cast",
        title="fast-agent Live: continue a pending A2A task",
        port=PORT,
        cols=82,
        rows=22,
        idle_time_limit=3.0,
    )


def _record_server_card(driver: Path) -> None:
    _record_a2a_cast(
        driver,
        r"""
serve=(fast-agent serve a2a --host 127.0.0.1 --port "$PORT" --model passthrough)
printf ' \033[1;36m❯\033[0m %s &\n' "${serve[*]}"
"${serve[@]}" >server.log 2>&1 &
SERVER_PID=$!
trap stop_server EXIT
wait_for_card
sleep 0.8

filter='{name, supportedInterfaces}'
printf '\n \033[1;36m❯\033[0m curl -fsS %s \\\n' "$CARD"
printf "   | jq -C '%s'\n\n" "$filter"
sleep 0.7
curl -fsS --max-time 1 "$CARD" | JQ_COLORS='0;90:0;31:0;32:0;33:0;32:1;39:1;39:1;36' jq -C "$filter"
sleep 2.4
printf '\033[0m'
""",
        output=ASSETS / "a2a-server-card.cast",
        title="fast-agent A2A: inspect a local AgentCard",
        port=41241,
        cols=82,
        rows=22,
        idle_time_limit=2.5,
    )


def record() -> None:
    require_recording_tools(("asciinema", "tmux", "curl", "jq"))

    with tempfile.TemporaryDirectory(prefix="fast-agent-a2a-docs-") as temp_dir:
        temp_path = Path(temp_dir)
        _record_input_required(temp_path / "a2a-input-required.sh")
        _record_server_card(temp_path / "a2a-server-card.sh")
    write_asciinema_index()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["generate", "check", "record"])
    args = parser.parse_args()
    if args.command == "generate":
        generate()
    elif args.command == "check":
        check()
    elif args.command == "record":
        record()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
