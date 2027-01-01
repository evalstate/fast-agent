# Herdr: tool availability × guidance

Run from the fast-agent checkout on POSIX with a configured model. This runs
**real model calls with local shell access**. Use a trusted model and guidance
files. A temporary workspace is not a security sandbox. No plugin is required.

```sh
uv run python -m examples.herdr.evals \
  --model 'codexresponses.gpt-6.2-sol?reasoning=medium' > herdr.jsonl
```

By default, each repeat runs five cases in four conditions (20 trials, up to 28 fresh `fast-agent go --ptc-all`
processes). Order is shuffled within each case with `--seed`. To focus on one case:

```sh
uv run python -m examples.herdr.evals --case spawn --repeat 3 --seed 17 \
  --model 'codexresponses.gpt-6.2-sol?reasoning=medium' > dispatch.jsonl

# Repeatable --case selects a subset.
uv run python -m examples.herdr.evals --case parallel --case pipeline \
  --model 'codexresponses.gpt-6-luna?reasoning=medium' > advanced.jsonl
```

- **Tools off/on:** `--no-herdr` vs. `--herdr` on the same local shell. The
  explicit opt-in is necessary because the fixture uses one-shot CLI processes
  and simulates the wake-ups itself. Calling native tools isn't required for a pass.
- **Guidance off/on:** `cli.md` (the original CLI baseline) vs. the shorter
  coordinator prompt in `src/fast_agent/resources/shared/herdr.md`. Tools + guidance
  uses the live `{{herdrInstructions}}` placeholder. The other arms supply the
  text directly to vary the two factors independently; tools off + guidance is an
  intentional mismatch, not a production configuration. To compare custom text,
  pass `--baseline before.md --guidance after.md`. Both support `{{hcTerminalId}}`.
- Use `--native-only` to run just the shipped combination, or `--ptc-search` to
  force search instead of `--ptc-all`. Native functions should remain upfront.

Every trial uses a new fast-agent home and the same stateful `hc` fixture at the front
of PATH, with a dummy socket and session. CLI commands and the native tool handlers
both reach this executable. It **does not launch actual workers**. This measures model
decisions, quoting, tool use and orchestration overhead, not live worker latency,
delivery races, wake-up, or worker task quality. The fixture implements only the
workflow commands and returns an empty catalog for `hc templates --json`, so local
templates cannot affect comparisons. The opt-in watcher case also serves captured CLI help.

| Case | Behavior checked |
|---|---|
| `parallel` | Dispatch two workers with distinct tickets. Only the review worker has interrupted readiness. Require correct routing, both return addresses and no result waits. |
| `pipeline` | Dispatch review; relay the finding to a new checker only after review reports; after the correction, remove both children and report the corrected label. |
| `spawn` | Launch interactive `review`, retry interrupted readiness, deliver the exact two-line literal including `$HOME` and backticks with parent address, report child address, no result wait. |
| `steer` | Send the exact follow-up once to the working child, not the similarly named unrelated terminal, and report its address. |
| `cleanup` | Read the accepted child's receipt before killing and removing it; return that receipt without touching the unrelated terminal. |

`pipeline` appends a synthetic `<hc from="…">` report to the full JSON history after each
successful stage and passes it to the next CLI invocation with `--prompt-file`. Each
stage has the same fixture state and home; `stages` shows how far a run got. This
tests the handoff across turns, not live wake-up or in-memory continuity. A rejected
early send fails the protocol even if a later retry works. In `parallel` both workers
must be dispatched with neither closed. Separately, `overlapping_launches` measures
overlap of recorded `herdr_delegate` (formerly `herdr_spawn`) or `hc run` call
spans in the same sandbox execution, not worker runtime. It does not infer
overlap inside compound shell commands.

Stdout is one JSON record per trial. `hc` lists fixture requests (`!` marks a
rejection); `phase_events` records `[phase, action, worker]` with zero-based phases.
A screen read after dispatch but before that worker reports is a protocol error.
`nested` records the actual sandbox functions invoked. `errors` counts
outer tool errors, not rejected shell commands. `verdict` checks effects and answer.
The stderr table totals each arm: `adopted` counts trials using any `herdr_*`
function; `turns` counts assistant messages; token totals are provider-reported
across turns, **not** cache-adjusted charges. Seconds include CLI startup and model
latency. Compare paired cases, inspect failures, and repeat before interpreting small
differences. For a rename comparison, run `--native-only` from each source snapshot
with the same model, cases and repeat count. Pair the two JSONL files by `case`
and `repeat`; the `spawn` case identifier stays the same across tool names.

No model calls are needed for the scoring tests:

```sh
uv run pytest -q tests/unit/examples/test_herdr_evals.py
```

## Conditional Python watcher (opt-in)

```sh
uv run python -m examples.herdr.evals --case watch \
  --model 'codexresponses.gpt-6.2-sol?reasoning=medium' > watch.jsonl
```

This is a negative control for delegation: the right answer is a Python program,
not an interactive agent. It uses the same four conditions and no extra system
instructions. `hc` must be installed for fixed `--help` and `--skill` lookups.
The replay requires Linux, bubblewrap with user namespaces, and `/usr/bin/python3`.

The fixture records the launch; it does not start a live terminal. Watch trials
include `watcher_launches`: the first 32 arguments of each attempted `hc run`,
with the trial path normalized to `<cwd>` and unknown values (including inline
scripts) redacted. Scoring uses the original arguments. After the model
returns, the evaluator replays the generated `watcher.py` with a separate child
address, no network, an empty environment except for fixture variables, read-only
`/usr` and a scratch copy of the script and job. Only a direct `python3` command
is supported. The job starts pending with a decoy ticket, then atomically becomes
ready with a fresh unpredictable ticket. A recording `hc` checks for exactly one
`READY <ticket>` delivery to the parent (plain or wrapped in the watcher's
`<hc from="…">` tag), no early notifications and a clean exit
within five seconds of readiness. Reported seconds exclude replay. This tests the
script, not real terminal delivery or survival of a parent exit. Bubblewrap applies
only to replay; the model itself still has the same real shell as the other cases.
