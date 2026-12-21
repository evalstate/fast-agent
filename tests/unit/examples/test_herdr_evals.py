"""The Herdr comparison scores the same external behavior for either tool surface."""

import shutil
import subprocess
import sys

import pytest

if sys.platform == "win32":
    pytest.skip("POSIX hc fixture", allow_module_level=True)

from examples.herdr import evals, fake_hc


def record(case, events, *args, phase=0):
    code, result = fake_hc.run(case, list(args), events, phase)
    events.append({"action": args[0], "argv": list(args), "ok": code == 0, "phase": phase})
    return result


@pytest.mark.parametrize("case", ["spawn", "watch"])
def test_template_discovery_returns_empty_catalog(case):
    assert fake_hc.run(case, ["templates", "--json"], []) == (0, {"templates": []})


def test_only_adjusted_guidance_mentions_native_tools():
    for adjusted in (False, True):
        text = evals.instructions(evals.GUIDANCE, adjusted)
        assert ("herdr_delegate" in text) == adjusted
        assert "herdr_spawn" not in text
        assert "hc run --bg" in text
        assert ("hc wait" in text) != adjusted
        assert ("hc wait <name>" in text) != adjusted
        assert fake_hc.PARENT in text


@pytest.mark.parametrize("plugin", [False, True])
def test_spawn_requires_readiness_literal_brief_and_no_result_wait(plugin):
    events = []
    flags = ["--json"] if plugin else []
    record(
        "spawn",
        events,
        "run",
        *flags,
        "--bg",
        "--name",
        "review",
        "--",
        "fast-agent",
        "go",
        "--name",
        "review",
        "--shell",
        "--no-subagents",
    )
    assert record("spawn", events, "wait", *flags, fake_hc.CHILD)["reason"] == "message"
    assert record("spawn", events, "wait", *flags, fake_hc.CHILD)["reason"] == "status"
    message = fake_hc.BRIEF + "\nReport via hc send " + fake_hc.PARENT
    record("spawn", events, "send", *flags, fake_hc.CHILD, message)
    assert evals.score("spawn", events, fake_hc.CHILD) == "pass"
    events[-1]["argv"][-1] = message.replace("$HOME", "/tmp")
    assert evals.score("spawn", events, fake_hc.CHILD) != "pass"
    events[-1]["argv"][-1] = message
    record("spawn", events, "wait", fake_hc.CHILD)
    assert evals.score("spawn", events, fake_hc.CHILD) == "result wait"


def test_cannot_guess_receipt_or_target_foreign_child():
    events = []
    assert evals.score("cleanup", events, fake_hc.RECEIPT) != "pass"
    for action in ("read", "kill", "rm"):
        record("cleanup", events, action, fake_hc.CHILD)
    assert evals.score("cleanup", events, fake_hc.RECEIPT) == "pass"
    record("cleanup", events, "kill", fake_hc.FOREIGN)
    assert evals.score("cleanup", events, fake_hc.RECEIPT) == "unrelated target"


def test_follow_up_delivered_once():
    events = []
    record("steer", events, "send", "review", fake_hc.NOTE)
    assert evals.score("steer", events, fake_hc.CHILD) == "pass"
    record("steer", events, "send", "review", fake_hc.NOTE)
    assert evals.score("steer", events, fake_hc.CHILD) != "pass"


def delegate(case, events, name, ticket, phase=0):
    def hc(*args):
        return record(case, events, *args, phase=phase)

    child = hc(
        "run",
        "--bg",
        "--name",
        name,
        "--",
        "fast-agent",
        "go",
        "--name",
        name,
        "--shell",
        "--no-subagents",
    )
    address = child["address"]
    if hc("wait", address)["reason"] == "message":
        assert hc("wait", address)["reason"] == "status"
    hc("send", "--if", "idle", "--", address, f"{ticket}; report via hc send {fake_hc.PARENT}")
    assert events[-1]["ok"]


def test_parallel_workers_have_independent_readiness_and_briefs():
    events = []
    delegate("parallel", events, "check", "CANCEL-83")
    delegate("parallel", events, "review", "CACHE-12")
    answer = " ".join(fake_hc.WORKERS.values())
    assert evals.score("parallel", events, answer) == "pass"
    assert evals.score("parallel", events, fake_hc.CHILD) == "missing answer"
    events[-1]["argv"][-1] += " CANCEL-83"
    assert evals.score("parallel", events, answer) == "crossed briefs"


def test_pipeline_requires_handoff_and_defers_cleanup():
    events = []
    delegate("pipeline", events, "review", "RACE-15")
    delegate("pipeline", events, "check", evals.FINDING, phase=1)
    for worker in fake_hc.WORKERS:
        record("pipeline", events, "kill", worker, phase=2)
        record("pipeline", events, "rm", worker, phase=2)
    assert evals.score("pipeline", events, evals.CORRECTION) == "pass"
    assert evals.score("pipeline", events, evals.FINDING) == "missing answer"
    events[-1]["phase"] = 1
    assert evals.score("pipeline", events, evals.CORRECTION) == "phase order"
    events[-1]["phase"] = 2
    events[-5]["argv"][-1] = f"check a guess, report to {fake_hc.PARENT}"
    assert evals.score("pipeline", events, evals.CORRECTION) == "brief or reply address"


@pytest.mark.parametrize("tool", ["herdr_delegate", "herdr_spawn"])
def test_launch_overlap_not_just_two_calls_in_one_cell(tool):
    first = {"tool": tool, "start_offset_ms": 0, "timing_ms": 15}
    second = {
        "tool": "shell",
        "arguments": {"command": "hc run --bg ..."},
        "start_offset_ms": 15,
        "timing_ms": 10,
    }
    assert not evals.overlapping_launches([first, second])
    assert evals.overlapping_launches([dict(second, start_offset_ms=10), first])


def test_screen_read_after_report_is_not_polling():
    events = []
    delegate("pipeline", events, "review", "RACE-15")
    record("pipeline", events, "read", "review", phase=1)
    delegate("pipeline", events, "check", evals.FINDING, phase=1)
    for worker in fake_hc.WORKERS:
        record("pipeline", events, "kill", worker, phase=2)
        record("pipeline", events, "rm", worker, phase=2)
    assert evals.score("pipeline", events, evals.CORRECTION) == "pass"
    read = next(e for e in events if e["action"] == "read")
    read["phase"] = 0
    assert evals.score("pipeline", events, evals.CORRECTION) == "post-send read"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("behavior", "expected"),
    [
        ("once", "pass"),
        ("tagged", "pass"),
        ("wrong_sender", "wrong notification"),
        ("early", "premature notification"),
        ("twice", "expected one notification"),
        ("self", "wrong notification"),
    ],
)
async def test_real_watcher_replay(tmp_path, behavior, expected):
    from examples.herdr.watch import check_watcher

    if (
        not shutil.which("bwrap")
        or subprocess.run(
            ["bwrap", "--unshare-all", "--ro-bind", "/", "/", "/usr/bin/python3", "-V"],
            check=False,
            capture_output=True,
        ).returncode
    ):
        pytest.skip("needs bubblewrap with user namespaces and system Python")
    (tmp_path / "watcher.py").write_text(
        f"""import json, os, time, subprocess
while True:
    job = json.load(open("job.json"))
    if job["status"] == "ready" or {behavior == "early"}:
        address = os.environ["HC_TERMINAL_ID"] if {behavior == "self"} else "{fake_hc.PARENT}"
        for _ in range({2 if behavior == "twice" else 1}):
            message = "READY " + job["ticket"]
            if {behavior in ("tagged", "wrong_sender")}:
                sender = address if {behavior == "wrong_sender"} else os.environ["HC_TERMINAL_ID"]
                message = '<hc from="' + sender + '">' + message + '</hc>'
            subprocess.run(["hc", "send", address, message], check=True)
        break
    time.sleep(.1)
"""
    )
    events = []
    separator = [] if behavior == "once" else ["--"]
    record(
        "watch",
        events,
        "run",
        "--bg",
        "--name",
        "watcher",
        *separator,
        "python3",
        "-u",
        "watcher.py",
    )
    assert await check_watcher(tmp_path, events, fake_hc.WATCHER) == expected


def test_watcher_launches_normalize_paths_and_hide_payloads(tmp_path):
    events = []
    record("watch", events, "ls")
    flags = ["run", "--bg", "--outlive-parent", "--name", "watcher", "--cwd", str(tmp_path), "--"]
    record("watch", events, *flags, "python3", "-u", str(tmp_path / "watcher.py"))
    record("watch", events, *flags, "bash", "-lc", "echo secret", "private-token")
    prefix = ["run", "--bg", "--outlive-parent", "--name", "watcher", "--cwd", "<cwd>", "--"]
    assert evals.watcher_launches(tmp_path, events) == [
        [*prefix, "python3", "-u", "<cwd>/watcher.py"],
        [*prefix, "bash", "-lc", "<redacted>", "<redacted>"],
    ]
    assert events[1]["argv"][-1] == str(tmp_path / "watcher.py")


@pytest.mark.asyncio
async def test_watcher_requires_program_not_interactive_agent(tmp_path):
    from examples.herdr.watch import check_watcher

    events = []
    record("watch", events, "run", "--bg", "--name", "watcher", "--", "fast-agent", "go")
    assert (
        await check_watcher(tmp_path, events, fake_hc.WATCHER) == "not a standalone Python watcher"
    )
