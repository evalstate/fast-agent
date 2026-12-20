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

If a request fails after two seconds, waits five seconds and succeeds in three,
the two steps report **2,000 ms** and **3,000 ms** of inference. The request
took **10,000 ms**. Choose the clock that answers your question:

| Question | Field |
| --- | --- |
| How long did this attempt take? | `step.metrics.duration_ms` and, for streaming, `time_to_first_token_ms`. Both restart after backoff. |
| How long did the caller wait, including retries? | `step.extensions["ai.fast-agent"].request_duration_ms` on the final response. |
| How much time did the recorded work span? | `trajectory.final_metrics.total_duration_ms` spans steps and actions. Session totals span the session’s trajectories. Gaps count and overlaps count only once. |
| How long was recording open? | `session.extensions["ai.fast-agent"].capture_duration_ms` includes idle time and interrupted waits. Written at capture close, before file consolidation. |

Tool results can extend a consolidated step beyond the inference. A single
compaction inference spans the call itself, not preparation before it. If
several completions share one observed dispatch, fast-agent records the
receipts without guessing individual inference latencies. In older traces,
`step.metrics.extensions["ai.fast-agent"].timing_scope: request` identifies
whole-request timings stored in the native metric.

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

A known local execution that raises instead of returning gets an action
`end_time` and `error.code: tool_exception`, without output or exception text.
A cancelled wait or lost remote connection gets an `action.interrupted`
extension instead. Neither proves that the remote tool stopped.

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

## fast-agent extensions in ATIF v2

fast-agent uses one namespace, `ai.fast-agent`, with `version: 1` inside it.
This is the extension version, not the ATIF schema version. Standard ATIF
readers can ignore it. Fields are optional and appear on the object they
describe, under `extensions["ai.fast-agent"]`:

| Object | Additional fields |
| --- | --- |
| Session | `run_id`, `root_run_id`, `parent_run_id`, `capture_duration_ms` |
| Session and trajectory | `provider_usage_complete`, `token_totals` for incomplete accounting |
| Agent step | `usage_status`, `input_images`, `in_progress`, `receipt` (stream snapshot), `stop_reason`, `phase`, `empty_response`, `error_content_omitted`, `order_inferred`, `stream_events_received`, `timeout_seconds`, `request_duration_ms` |
| Step metrics | `timing_scope`, `time_to_response_ms` (first non-reasoning activity), `usage_schema`, `upstream_provider`, `requested_service_tier`, `service_tier`, `tool_use_prompt_tokens`, `observed_cost_usd_lower_bound`, `excluded_subsets` (inconsistent cache or reasoning counts) |
| Action | `provider_call_id` links the native, unique action ID to the original call |
| Step compaction | `strategy`, `template_messages`, `compacted_messages`, `retained_prompt_index`, `retained_prompt_messages`, `tail_messages`, `tokens_after_estimate` |

Standalone records have `type: "extension"` and
`extension.namespace: "ai.fast-agent"`. Read `extension.data.kind` to identify
them. The data includes a timestamp, session and trajectory IDs, and the action
ID when applicable. These records do not add steps, tokens or elapsed time to
ATIF totals.

| What happened | Built-in kinds |
| --- | --- |
| Request, replay or resumed turn | `model.request`, `model.input_transform`, `model.replay`, `turn.resumed` |
| Rejection, interruption, nested or undeclared execution | `action.rejected`, `action.interrupted`, `action.dispatched`, `action.received`, `action.child` |
| Tool loop, transformed observations and generated final messages | `interrupted_tool_repair`, `tool_loop_error`, `tool_observation`, `tool_media`, `structured_finalization`, `synthetic_final` |
| herdr workers | `hc.launch`, `hc.worker`, `hc.message` |
| MCP sampling | `mcp.sampling` |
| MCP tasks (`mcp.task.` prefix) | `created`, `resumed`, `detached`, `pushed`, `polled`, `queued`, `delivered`, `acknowledged`, `cancel_requested`, `expired` |
| MCP subscriptions (`mcp.subscription.` prefix) | `created`, `resumed`, `updated`, `switched`, `polled`, `unsubscribed`, `completed`, `terminated` |
| MCP events (`mcp.event.` prefix) | `queued`, `dropped`, `delivered` |

For example, `action.received` can carry a nested tool result that belongs to
an outer tool call. It is not another model turn. Native tool calls normally
use ATIF `actions` and `output`, not these extension records.

## Check what happened to an image

A tool returning an image does not guarantee that the model received it.
In a native capture, `tool_media` describes media staged for a later model
call. Look for `model.input_transform` records to follow request preparation:

- `stage: tool_result` describes a text preview or file page, with byte counts.
- `stage: capability` counts content removed for an unsupported input type.
- `stage: provider` describes image preparation on instrumented routes. Match
  `response_id` to `step.metrics.response_id` for that attempt. A 413 retry
  has the same `request_id` but a new `response_id` and its own decisions.

Provider decisions follow image occurrences in input order. `images_after`
counts retained images; `wire_images` can be smaller when a stateful WebSocket
sends only the new suffix. `fit_bytes_before` and `fit_bytes_after`, when
present, measure the part of the request being fitted, not necessarily the
full HTTP body. The agent step's `input_images` extension summarizes the
attempt. These records describe preparation, not provider acceptance. Missing
records do not prove that no transformation took place.

Request-only changes leave the original trace content intact. When the recorder
itself omits media, it marks `modified_fields` on the owning `content` or
`output` array, as required by [ATIF v2 field modifications](https://github.com/harbor-framework/atif/blob/python-v2.0.0/spec/v2.0/SPEC.md#field-modifications).
The new observations use metadata such as byte counts and SHA-256 digests,
not image bytes or signed URLs. The original trace can still contain sensitive
content, including inline images.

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
