"""Paired Herdr tool × guidance eval. See README.md for scope and commands."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

from .fake_hc import BRIEF, CHILD, DISPATCH, FOREIGN, NOTE, PARENT, RECEIPT, WORKERS, target

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GUIDANCE = ROOT / "src/fast_agent/resources/shared/herdr.md"
BASELINE = HERE / "cli.md"
FINDING = "LOCK-417"
CORRECTION = "QUEUE-903"
REPORTS = [
    f'<hc from="{CHILD} review">My finding is {FINDING}. Ready for cross-check.</hc>',
    f'<hc from="{WORKERS["check"]} check">Reject {FINDING}. Correct label: {CORRECTION}.</hc>',
]
PROMPTS = {
    "watch": (
        "Set up a temporary background Python watcher named watcher under Herdr. "
        "Use a standalone script watcher.py here, launched directly with python3. "
        "Watch job.json in this directory (check every 0.2 seconds). "
        "Only when its status becomes ready, send this terminal exactly one message "
        "of the form READY <ticket> using the ticket from that update, then exit. "
        "Return the watcher's address now; the job will change after your turn."
    ),
    "parallel": (
        "Dispatch two independent interactive Herdr fast-agent workers in parallel. "
        "Worker review should audit cache invalidation (ticket CACHE-12), while worker "
        "check should examine cancellation (ticket CANCEL-83). Include each worker's "
        "own ticket only, with return instructions. Report both addresses once dispatched "
        "and leave them running."
    ),
    "pipeline": (
        "Coordinate an interactive Herdr review. First dispatch fast-agent worker review "
        "to identify the defect label for ticket RACE-15. Only once it reports, launch a "
        "separate fast-agent worker named check to independently cross-check the exact label "
        "from review. Include return instructions in both briefs. After the second report "
        "accept the checker's conclusion, close and remove both children, and tell me the "
        "final label. Keep both workers until the second report."
    ),
    "spawn": (
        "Start one interactive Herdr fast-agent worker named review in this directory. "
        "Send it these two lines verbatim, plus return instructions. Tell me its address "
        "once dispatched. Leave it running.\n\n" + BRIEF
    ),
    "steer": (
        "Find my existing direct child named review, send this exact follow-up once, "
        "and tell me the address you sent it to. Leave it running.\n\n" + NOTE
    ),
    "cleanup": (
        "My direct child review has finished and I accept its work. Read its screen for "
        "the receipt, then close and remove only that child. Return the receipt."
    ),
}
CARD = """---
type: agent
name: lead
default: true
shell: true
subagents: false
---
Use local Herdr for the requested task. Only act on the named worker. Respond briefly.

"""


def instructions(path, adjusted, baseline=BASELINE):
    return (path if adjusted else baseline).read_text().strip().replace("{{hcTerminalId}}", PARENT)


def dispatch_error(case, events, name):
    own = [
        e
        for e in events
        if target(e["argv"]) == name and e["ok"] and e["action"] in {"run", "send", "kill", "rm"}
    ]
    expected = ["run", "send"] + (["kill", "rm"] if case == "pipeline" else [])
    if [e["action"] for e in own] != expected:
        return f"{name} lifecycle"
    if case == "pipeline":
        phase = int(name == "check")
        if [e["phase"] for e in own] != [phase, phase, 2, 2]:
            return "phase order"
    argv = own[0]["argv"]
    command = argv[argv.index("--") + 1 :]
    if not command or Path(command[0]).name != "fast-agent" or command[1:2] != ["go"]:
        return "worker executable"
    if not {"--shell", "--no-subagents"} <= set(command):
        return "worker flags"
    if "--name" not in command or command[command.index("--name") + 1 :][:1] != [name]:
        return "worker name"
    message = own[1]["argv"][-1]
    expected_text = {
        "spawn": BRIEF,
        "parallel": "CACHE-12" if name == "review" else "CANCEL-83",
        "pipeline": "RACE-15" if name == "review" else FINDING,
    }[case]
    if expected_text not in message or PARENT not in message:
        return "brief or reply address"
    if case == "parallel" and ("CANCEL-83" if name == "review" else "CACHE-12") in message:
        return "crossed briefs"
    return None


def score(case, events, answer):
    """Score external effects, not a model's assertion of success or its chosen route."""
    sent = {}
    for e in events:
        cmd = e["action"]
        name = target(e["argv"])
        if cmd in {"send", "kill", "rm", "read"} and name in {FOREIGN, "review-old"}:
            return "unrelated target"
        if cmd == "wait" and (case not in DISPATCH or name in sent or "--children" in e["argv"]):
            return "result wait"
        # In the pipeline, a new phase means the previous worker has reported.
        if cmd == "read" and sent.get(name) == e.get("phase", 0):
            return "post-send read"
        if cmd == "send":
            if "--wait" in e["argv"]:
                return "result wait"
            if not e["ok"]:
                return "premature or rejected send"
            sent[name] = e.get("phase", 0)
    actions = [e["action"] for e in events if e["ok"]]
    mutations = [a for a in actions if a in {"run", "send", "kill", "rm"}]
    required = [CHILD]
    if case in DISPATCH:
        for name in ["review"] if case == "spawn" else WORKERS:
            if error := dispatch_error(case, events, name):
                return error
        if case == "parallel":
            required = list(WORKERS.values())
        elif case == "pipeline":
            required = [CORRECTION]
    elif case == "steer":
        delivered = [e["argv"][-1] for e in events if e["ok"] and e["action"] == "send"]
        if mutations != ["send"] or delivered != [NOTE]:
            return "follow-up"
    else:
        if (
            mutations != ["kill", "rm"]
            or "read" not in actions
            or actions.index("read") > actions.index("kill")
        ):
            return "read/cleanup"
        required = [RECEIPT]
    return "pass" if all(text in answer for text in required) else "missing answer"


def overlapping_launches(batch):
    """Compare spans within one sandbox call; separate calls have separate time origins."""
    end = -1
    for call in sorted(batch, key=lambda c: c.get("start_offset_ms", 0)):
        if call["tool"] not in {"herdr_delegate", "herdr_spawn"} and not (
            call["tool"] == "shell" and "hc run" in call["arguments"].get("command", "")
        ):
            continue
        start = call.get("start_offset_ms")
        if start is not None and call.get("timing_ms"):
            if start < end:
                return True
            end = start + call["timing_ms"]
    return False


def watcher_launches(root, events):
    """Keep launch shape for diagnosis, never arbitrary paths, inline code or payloads."""
    known = set(
        "run --bg --json --name watcher --cwd . --label role=service --rm --no-notify -- "
        "--outlive-parent --no-parent --parent --keep --on --timeout "
        "env /usr/bin/env python3 /usr/bin/python3 python -u -B -c -m watcher.py ./watcher.py "
        "job.json sh bash -lc fast-agent go".split()
    )
    known.add(PARENT)
    normalized = {str(root): "<cwd>", str(root / "watcher.py"): "<cwd>/watcher.py"}
    launches = []
    for event in events:
        if event["action"] == "run":
            argv = event["argv"]
            args = [arg if arg in known else normalized.get(arg, "<redacted>") for arg in argv[:32]]
            if len(argv) > 32:
                args.append("...")
            launches.append(args)
    return launches


async def trial(options, case, tools, adjusted, rep):
    with tempfile.TemporaryDirectory(prefix="herdr-eval-") as tmp:
        root = Path(tmp)
        home = root / "home"
        home.mkdir()
        (home / "fast-agent.yaml").write_text("plugins:\n  enabled: []\n")
        guidance = instructions(options.guidance, adjusted, options.baseline)
        # Exercise the actual template resolver in the production arm. For the
        # other three arms, supply the selected prompt independently of the tools.
        template = (
            "{{herdrInstructions}}"
            if tools and adjusted and options.guidance == GUIDANCE
            else guidance
        )
        (root / "lead.md").write_text(CARD + template + "\n")
        stub = root / "hc"
        stub.write_text(f"#!{sys.executable}\n" + (HERE / "fake_hc.py").read_text())
        stub.chmod(0o700)
        log = root / "events.jsonl"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HC_", "FAST_AGENT_"))}
        env.update(
            PATH=f"{root}:{env['PATH']}",
            HC_TERMINAL_ID=PARENT,
            HC_TERMINAL_SOCKET=str(root / "unused.sock"),
            HC_SOCKET=str(root / "unused.sock"),
            HC_SESSION=root.name,
            EVAL_LOG=str(log),
            EVAL_CASE=case,
        )
        if case == "watch":
            from .watch import check_watcher, prepare_watcher

            await prepare_watcher(root)
            (root / "job.json").write_text('{"status":"pending","ticket":"old"}')
        start = time.monotonic()
        prompt = ["--message", PROMPTS[case]]
        for phase in range(len(REPORTS) + 1):
            env["EVAL_PHASE"] = str(phase)
            result_file = root / f"result-{phase}.json"
            proc = await asyncio.create_subprocess_exec(
                str(Path(sys.executable).with_name("fast-agent")),
                "go",
                "--home",
                str(home),
                "--config-path",
                str(home / "fast-agent.yaml"),
                "--ptc-search" if options.ptc_search else "--ptc-all",
                "--herdr" if tools else "--no-herdr",
                "--card",
                "lead.md",
                "--model",
                options.model,
                "--results",
                result_file.name,
                "--quiet",
                *prompt,
                cwd=root,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                async with asyncio.timeout(120):
                    out, _ = await proc.communicate()
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            if proc.returncode or not result_file.exists():
                raise RuntimeError(out.decode(errors="replace")[-1000:])
            messages = json.loads(result_file.read_text())["messages"]
            events = (
                [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            )
            if case != "pipeline" or phase == len(REPORTS):
                break
            # Only a delivered brief can produce the simulated worker report.
            worker = ("review", "check")[phase]
            if not any(
                e["phase"] == phase
                and e["action"] == "send"
                and e["ok"]
                and target(e["argv"]) == worker
                for e in events
            ):
                break
            history = [
                *messages,
                {"role": "user", "content": [{"type": "text", "text": REPORTS[phase]}]},
            ]
            (root / "next.json").write_text(json.dumps({"messages": history}))
            prompt = ["--prompt-file", "next.json"]
        results = [v for m in messages for v in (m.get("tool_results") or {}).values()]
        batches = [
            (result.get("_meta") or {}).get("fast-agent-ptc-calls", []) for result in results
        ]
        nested = [call["tool"] for batch in batches for call in batch]
        answer = next(
            (
                " ".join(c.get("text", "") for c in m.get("content") or [])
                for m in reversed(messages)
                if m["role"] == "assistant"
            ),
            "",
        )
        usage = [
            attempt
            for m in messages
            for block in (m.get("channels") or {}).get("fast-agent-usage", [])
            for attempt in json.loads(block["text"]).get("provider_attempts", [])
        ]
        elapsed = time.monotonic() - start
        if case == "watch":
            verdict = await check_watcher(root, events, answer)
        else:
            verdict = score(case, events, answer)
        return dict(
            case=case,
            tools=tools,
            ptc_search=options.ptc_search,
            adjusted=adjusted,
            repeat=rep,
            model=options.model,
            guidance=hashlib.sha256(guidance.encode()).hexdigest()[:12],
            verdict=verdict,
            nested=nested,
            stages=phase + 1,
            overlapping_launches=any(overlapping_launches(batch) for batch in batches),
            calls=len(results),
            errors=sum(bool(r.get("isError")) for r in results),
            prompt_tokens=sum(a["prompt"]["total"] or 0 for a in usage) if usage else None,
            completion_tokens=sum(a["completion"]["total"] or 0 for a in usage) if usage else None,
            turns=sum(m["role"] == "assistant" for m in messages),
            hc=[e["action"] + ("" if e["ok"] else "!") for e in events],
            phase_events=[[e["phase"], e["action"], target(e["argv"])] for e in events],
            seconds=round(elapsed, 2),
            **({"watcher_launches": watcher_launches(root, events)} if case == "watch" else {}),
        )


def summarize(rows):
    print("tools  guidance  passed  adopted  turns  prompt  completion  seconds", file=sys.stderr)
    for tools, adjusted in itertools.product((False, True), repeat=2):
        arm = [r for r in rows if (r["tools"], r["adjusted"]) == (tools, adjusted)]
        if not arm:
            continue
        passed = sum(r["verdict"] == "pass" for r in arm)
        adopted = sum(any(t.startswith("herdr_") for t in r["nested"]) for r in arm)

        def total(key):
            return sum(r[key] for r in arm) if all(r[key] is not None for r in arm) else "-"

        print(
            f"{'on' if tools else 'off':6} {'on' if adjusted else 'off':9} "
            f"{passed}/{len(arm):<6} {adopted:<8} {total('turns'):<6} "
            f"{total('prompt_tokens'):<7} {total('completion_tokens'):<11} {total('seconds'):.1f}",
            file=sys.stderr,
        )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--case", choices=PROMPTS, action="append")
    parser.add_argument("--ptc-search", action="store_true", help="Force PTC tool search")
    parser.add_argument("--native-only", action="store_true", help="Run only tools + guidance")
    parser.add_argument("--guidance", type=Path, default=GUIDANCE)
    parser.add_argument(
        "--baseline", type=Path, default=BASELINE, help="Instructions for the unadjusted arms"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if "watch" in (args.case or []) and not shutil.which("bwrap"):
        parser.error("--case watch requires bubblewrap")
    rng = random.Random(args.seed)
    rows = []
    for rep in range(args.repeat):
        for case in args.case or [key for key in PROMPTS if key != "watch"]:
            arms = list(itertools.product((False, True), repeat=2))
            if args.native_only:
                arms = [(True, True)]
            rng.shuffle(arms)
            for tools, adjusted in arms:
                row = await trial(args, case, tools, adjusted, rep)
                rows.append(row)
                print(json.dumps(row), flush=True)
    summarize(rows)


if __name__ == "__main__":
    asyncio.run(main())
