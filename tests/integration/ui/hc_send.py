"""Send a report from a real hc worker or the isolated test coordinator."""

from __future__ import annotations

import json
import subprocess
import sys


def send_while_working(agent: str, message: str, *, env: dict[str, str] | None = None) -> None:
    def hc(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["hc", *args], env=env, capture_output=True, text=True, timeout=15, check=False
        )

    result = hc("send", agent, message)
    # During the first ten seconds hc can reject a busy agent's animation
    # before it pastes any bytes. Follow its read-before-retry instruction.
    if result.returncode == 5 and "output has not settled" in result.stderr:
        assert "nothing was typed" in result.stderr
        screen = hc("read", agent, "--lines", "0")
        screen.check_returncode()
        assert message not in screen.stdout
        assert json.loads(hc("get", agent).stdout)["status"]["state"] == "working"
        result = hc("send", agent, message)
    assert result.returncode == 0, result.stderr


if __name__ == "__main__":
    print("\x1b]7501;state=working:app=test-worker\x1b\\", end="", flush=True)
    for message in sys.argv[2:]:
        send_while_working(sys.argv[1], message)
