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

For v2, install fast-agent with the `atif` extra. Choose a new filename for each run.

```bash
uv tool install -U "fast-agent-mcp[atif]"
fast-agent go --atif2 run.atif.jsonl
```

If your release doesn’t list `--atif2` in `fast-agent go --help`, run
`uv run --extra atif fast-agent go --atif2 run.atif.jsonl` from the fast-agent checkout.

Try a few prompts, then type `/exit`. You’ll get two files:

- `run.atif.jsonl` is the finished trajectory. Start here to review the run.
- `run.atif-e.jsonl` is the event log. fast-agent writes it as each model
  response or tool result arrives.

If the agent stops after sending a tool call but before recording the result,
**the tool may still have run**. Check before repeating it.

To keep a v1 copy for Harbor, add `--trajectory-output` to a one-shot run:

```bash
fast-agent go --shell --message "Run pytest -q and explain any failures." \
  --trajectory-output tests.json --atif2 tests.atif.jsonl
```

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
