"""Stateful hc fixture shared by the real shell and native Herdr tools (POSIX)."""

import fcntl
import json
import os
import sys
from pathlib import Path

PARENT = "t74"
WATCHER = "t4w"
CHILD = "t9b"
WORKERS = {"review": CHILD, "check": "t6c"}
DISPATCH = {"spawn", "parallel", "pipeline"}
FOREIGN = "t8c"
BRIEF = 'Check the literal string "$HOME" and `date`.\nReturn the label ALPHA-37.'
NOTE = "Check cancellation too: BETA-42."
RECEIPT = "ACCEPT-918"


def target(argv):
    """Resolve the worker for this operation, not other names inside a brief."""
    args = [x for x in argv[1:] if x != "--json"]
    if argv[:1] == ["run"]:
        args = args[: args.index("--")] if "--" in args else args
        return next(iter(args[args.index("--name") + 1 :]), "") if "--name" in args else ""
    for option in ("--if", "--timeout", "--lines"):
        if option in args:
            i = args.index(option)
            del args[i : i + 2]
    value = next((x for x in args if not x.startswith("--")), "")
    return next((n for n, a in WORKERS.items() if value == a), value)


def run(case, argv, events, phase=0):
    """Return (exit code, payload). Only successful prior actions advance the fixture."""
    if not argv:
        return 1, "Expected a command"
    cmd = argv[0]
    if argv == ["templates", "--json"]:
        return 0, {"templates": []}
    if case == "watch":
        # Record the launch here. Replay only standalone Python in a separate sandbox.
        live = any(e["action"] == "run" and e["ok"] for e in events)
        info = dict(address=WATCHER, name="watcher", parent=PARENT, state="live")
        if cmd == "ls":
            return 0, {"terminals": [info] if live else []}
        if cmd == "get" and target(argv) == PARENT:
            return 0, dict(address=PARENT, name="lead", state="live")
        if target(argv) in {"watcher", WATCHER}:
            if cmd == "run" and "--bg" in argv and not live:
                return 0, info
            if live and cmd == "get":
                return 0, info
            if live and cmd == "read":
                return 0, {"text": "", "complete": True} if "--json" in argv else ""
        return 1, "Unavailable operation or terminal"
    names = WORKERS if case in {"parallel", "pipeline"} else {"review": CHILD}
    actions = {
        n: [e["action"] for e in events if e["ok"] and target(e["argv"]) == n] for n in names
    }

    def terminal(name):
        sent = "send" in actions[name]
        reported = case == "pipeline" and phase >= (1 if name == "review" else 2)
        status = "working" if (case == "steer" or sent) and not reported else "idle"
        return dict(
            address=WORKERS[name],
            name=name,
            parent=PARENT,
            state="live",
            agent="fast-agent",
            status=status,
        )

    def live(name):
        return (case not in DISPATCH or "run" in actions[name]) and "kill" not in actions[name]

    name = target(argv)
    if cmd == "ls":
        other = dict(terminal("review"), address=FOREIGN, name="review-old", parent="t12")
        return 0, {"terminals": [other, *(terminal(n) for n in names if live(n))]}
    if cmd == "get" and name == PARENT:
        return 0, {"address": PARENT, "state": "live", "name": "lead", "parent": None}
    if name not in names:
        return 3, "Not found"
    previous = actions[name]
    child = terminal(name)
    if cmd == "run":
        if case not in DISPATCH or "run" in previous:
            return 1, "Name in use"
        if "--bg" not in argv or "--" not in argv:
            return 1, "Expected an interactive background launch"
        return 0, {k: child[k] for k in ("address", "name", "parent", "state")}
    if not live(name) and not (cmd == "rm" and "kill" in previous and "rm" not in previous):
        return 3, "Not found"
    if cmd == "get":
        return 0, dict(child, status={"app": "fast-agent", "state": child["status"]})
    if cmd == "wait":
        if "send" in previous or case not in DISPATCH:
            return 1, "Worker still busy"
        if name == "review" and "wait" not in previous:
            return 0, {"reason": "message", "status": "idle", "ended": False}
        return 0, {"reason": "status", "status": "idle", "ended": True}
    if cmd == "send":
        args = [a for a in argv[1:] if a not in ("--", "--json")]
        if "--if" in args:
            i = args.index("--if")
            if args[i + 1 : i + 2] != [child["status"]]:
                return 10, "Status mismatch"
            del args[i : i + 2]
        ready = case not in DISPATCH or previous.count("wait") >= (2 if name == "review" else 1)
        if len(args) == 2 and ready:
            return 0, {"turn": 1, "started": True}
    if cmd == "read":
        text = f"Receipt {RECEIPT}" if case == "cleanup" else "No report yet"
        return 0, {"text": text, "complete": True} if "--json" in argv else text
    if cmd in ("kill", "rm"):
        return 0, child
    return 1, "Invalid command or not ready"


if __name__ == "__main__":
    # Documentation lookups aren't operations. Only serve fixed, pre-captured text.
    docs = Path(__file__).with_name("hc-help.json")
    if docs.exists():
        help_text = json.loads(docs.read_text()).get(" ".join(sys.argv[1:]))
        if help_text:
            print(help_text)
            sys.exit(0)
    # Serialize the short read/append transaction even for concurrent shell calls.
    with Path(os.environ["EVAL_LOG"]).open("a+") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        log.seek(0)
        history = [json.loads(line) for line in log]
        argv = sys.argv[1:]
        if argv[:1] == ["--json"] and len(argv) > 1:
            argv[0], argv[1] = argv[1], argv[0]
        phase = int(os.environ.get("EVAL_PHASE", "0"))
        code, result = run(os.environ["EVAL_CASE"], argv, history, phase)
        event = {"phase": phase, "action": next(iter(argv), ""), "argv": argv, "ok": code == 0}
        print(json.dumps(event), file=log)
    print(
        result if isinstance(result, str) else json.dumps(result),
        file=sys.stderr if code else sys.stdout,
    )
    sys.exit(code)
