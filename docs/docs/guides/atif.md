---
title: ATIF & Trajectories
description: Export a saved session or record model calls, tool results and token usage as an agent runs.
social:
  title: ATIF & Trajectories
  tagline: See what the agent did, step by step.
  description: Export a saved session or record a run as it happens.
  alt: fast-agent social card — ATIF & Trajectories
---

# ATIF & Trajectories

Did the agent run the tests? What did it do when they failed? A **trajectory**
shows the model’s replies, the tools it called, what they returned and how
many tokens it used. fast-agent writes these records in
[ATIF](https://github.com/harbor-framework/atif) (Agent Trajectory Interchange Format).

| What do you need? | Use |
| --- | --- |
| A trace of a saved session | `fast-agent export latest --format atif` (v1.8) |
| One JSON file for Harbor or another v1 reader | `fast-agent go --message "…" --trajectory-output run.json` (v1.8) |
| A record as the agent works, even if it stops unexpectedly | `fast-agent go --atif2 run.atif.jsonl` (v2) |

## Export a saved session

```bash
fast-agent export latest --format atif --output run.json
```

This includes recorded subagents in the same file. To pick an older session,
run `fast-agent export --list` and replace `latest` with its ID.

## Record a new run

ATIF v2 is built in. Choose a new filename for each run.

```bash
fast-agent go --atif2 run.atif.jsonl
```

If your release doesn’t list `--atif2` in `fast-agent go --help`, run
`uv run fast-agent go --atif2 run.atif.jsonl` from the fast-agent checkout.

Try a few prompts, then type `/exit`. You’ll get two files:

- `run.atif.jsonl` is the finished trajectory. Start here to review the run.
- `run.atif-e.jsonl` is the append-only event log. fast-agent flushes each
  record as it arrives, including usage reported during a model stream.
  If the process dies, keep this file even if the finished trajectory is missing.

If the agent stops after sending a tool call but before recording the result,
**the tool may still have run**. Check before repeating it.

To keep a v1 copy for Harbor, add `--trajectory-output` to a one-shot run:

```bash
fast-agent go --shell --message "Run pytest -q and explain any failures." \
  --trajectory-output tests.json --atif2 tests.atif.jsonl
```

## Record local herdr workers

Inside a [herdr-core terminal](herdr.md), start the coordinator with:

```bash
fast-agent go --herdr --atif2 run.atif.jsonl
```

In-process subagents stay in the same file. Each local fast-agent worker gets
its **own** journal and trajectory under `run.children/`, with a unique stem
even if you reuse a worker name. A worker that launches its own workers gets
a corresponding `.children/` directory. The coordinator never waits for these
files to close or adds the workers’ token counts to its own ATIF totals.

- `herdr_delegate` passes a new output path to built-in fast-agent workers.
  The parent’s `hc.launch` event links the invoking action to the terminal
  and generated filename, even without a shared session.
- Fresh interactive fast-agent children launched via `hc run` or a template
  also inherit capture when they join a verified live local parent session.
  An explicit child `--atif2` path wins. In linked sessions, match the child’s
  `parent_run_id` to the parent’s `run_id` in `session.extensions["ai.fast-agent"]`.
  `root_run_id` identifies the tree across multiple generations.
- Session discovery does not cross machines or apply to resumed, isolated or
  `--no-home` sessions. Other programs keep their own command lines; fast-agent
  can record its interactions with them, not their internal execution.

Keep the entire tree private. A child does **not** inherit `--atif2-tool-errors`.
If you kill a worker, its `.atif-e.jsonl` journal may be the only file it leaves.

## Compare latency and elapsed time

Use `step.metrics.duration_ms` for request latency when available. It can include
earlier attempts and retry delays. The journal records each inference attempt’s
own `start_time` and `end_time`; tool results may extend the consolidated step.

`trajectory.final_metrics.total_duration_ms` measures elapsed time across the
steps, including gaps and counting overlaps only once. A single compaction
inference spans the call itself, not the preparation before it. Don’t add a
child’s duration to a parent interval that already covers the same time.

## Account for interrupted requests

Each provider attempt visible to fast-agent has its own `response_id`. ATIF
consolidation combines updates with the same ID into **one step**. Do not sum
individual events: streaming usage updates are cumulative. If a stream reports
77 input tokens, times out, and a retry reports 11, the run used 88 reported
input tokens. A retry does not erase the first attempt.

Check the step’s `extensions["ai.fast-agent"]`:

- `in_progress: true` means no terminal record has arrived. The request may
  still incur charges. An attempt is not proof of a billable inference.
- `usage_status` is `reported`, `partial` or `unknown`. A reported zero is
  different from a missing count. For an idle timeout, look for
  `error.code: stream_idle` and `stream_events_received` in the extension.

When an attempt ends with partial or missing usage, the trajectory and session
extensions mark `provider_usage_complete: false`. Treat token sums as
**observed lower bounds**, including when recovering an unfinished run. Do not
treat a missing dollar cost as zero. A provider may never send final usage,
and retries inside an SDK or gateway may be invisible. Reconcile incomplete
runs with provider billing before comparing harnesses.

## Diagnose a failed tool

When a tool returns an error, v2 records `errored: true` and the code
`tool_error`. By default it marks withheld output in `modified_fields.output`
rather than saving exception text. For a private debugging run, opt in to
record the returned content in **both** files:

```bash
fast-agent go --atif2 debug.atif.jsonl --atif2-tool-errors
```

In Python use `capture_run(path, include_tool_errors=True)`. The option applies
to native and nested tool receipts. Returned content can include tracebacks,
file paths and credentials. It does not turn an interrupted call or an
exception raised before the tool returned into a result.

For an older trace, match the session ID and `ai.fast-agent.provider_call_id`
on the action to the corresponding `source_call_id` in the v1 observations
or to the tool result in the saved session. If neither retained the output,
the error code alone cannot reconstruct it. Do not replay a tool just to
recover an error.

## Inspect a trajectory

The ATIF CLI summarizes a run and checks the files for format errors:

```bash
uvx --from "atif[cli]" atif inspect run.atif.jsonl
uvx --from "atif[cli]" atif validate run.atif.jsonl run.atif-e.jsonl
uvx --from "atif[cli]" atif diff run.atif.jsonl run.atif-e.jsonl
```

`atif diff` compares trajectory IDs, summaries and steps. A v1 export and
a native v2 capture can have different trajectory IDs for the same execution;
an added and a removed trajectory do not establish that the agent ran twice.

In v2, you can follow a tool call into a [subagent](subagents.md) or see
how much a [compaction](compaction.md) summary cost in tokens. Updates from
[MCP tasks](../mcp/tasks.md) and [events](../mcp/events.md) are distinct
from your prompts. Token counts depend on what the provider reports.

## Record from Python

In an [existing app](../agents/defining/python_api.md), wrap just the calls
you want to record:

```python
from pathlib import Path
from fast_agent.trace import capture_run

async with fast.run() as agent:
    async with capture_run(Path("review.atif.jsonl")):
        await agent("Review the last test failure.")
```

Like [`--atif2`](../ref/go_command.md#native-atif-v2-capture), this records
only new work, even if you resume a session.

**Before sharing:** traces can include prompts, reasoning, tool arguments
and output. The [export command](../ref/export_command.md) offers a
[privacy filter](privacy_filter.md) for saved sessions. It doesn’t apply to
live v2 files. Review traces before sharing them.
