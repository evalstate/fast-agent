---
title: ATIF v2
description: Record and inspect ATIF v2 event logs and trajectories, including subagent calls, Herdr workers, retries and tool results.
social:
  title: ATIF v2
  tagline: Record model calls, tool results and worker trajectories.
  description: Inspect live event logs and consolidated trajectories from fast-agent.
  alt: fast-agent social card — ATIF v2
---

# ATIF v2

`fast-agent go --atif2` records an execution in the
[Agent Trajectory Interchange Format](https://github.com/harbor-framework/atif)
(ATIF v2.0). It writes events during the run and consolidates them into
trajectories when recording ends. A trajectory groups the steps and tool
actions of one agent. A single run can contain several trajectories.

[Download example recordings](#example-recordings) or
[record a new run](#record-a-new-run).

<a id="export-a-saved-session"></a>

Recording a resumed session captures only new work. To export previously
saved turns as ATIF v1.8, see [Agent Traces](agent-traces.md#export-atif-v18).

## Record a new run

```bash
fast-agent go --atif2 run.atif.jsonl
```

Enter prompts as usual and use `/exit` to finish. For a one-shot run, add
`-m "..."`. Recording is independent of the terminal interface and works
with `--no-home`.

By default, `go --atif2` (also `--atif2-output`) records **without saving
a resumable session**, even when `session_history: true`. The ATIF event
journal is not a session store. You can still request `--results` or
`--trajectory-output` on the same run.

To save both a recording and a session, add `--atif2-with-session`. This
enables session history for this invocation even if it is disabled in your
configuration. It requires a recording path and cannot be combined with
`--no-home` or `--isolated`. Use it with `--resume` to record a continuation:

```bash
fast-agent go --atif2 first.atif.jsonl --atif2-with-session
fast-agent go --resume latest --atif2 next.atif.jsonl --atif2-with-session
```

| File | Contents | Availability |
| --- | --- | --- |
| `run.atif-e.jsonl` | Append-only event journal, including intermediate usage reports and tool dispatches. | During and after execution. |
| `run.atif.jsonl` | Consolidated session, trajectories, steps, actions and metrics. | After fast-agent validates both files and publishes the result. |

When the run retains binary media, both files also depend on a sibling
`blobs/sha256/<first-two-hex-digits>/<sha256>` tree. The URI is relative to
the JSONL file, not the current directory. Each digest covers the decoded
bytes. Repeated occurrences can share a file. Older recordings can contain
inline data URIs instead.

The output name must end in `.atif.jsonl`. **Both paths must be unused.**
Use a local filesystem that supports hard links. The recorder creates the
journal exclusively and publishes the validated trajectory without overwriting
an existing file.

**Storage and privacy.** Both files may contain prompts, reasoning, tool
arguments, results (including [returned errors](#diagnose-a-failed-tool))
and references to **raw media**. Record each run in a private directory.
Keep that directory together when moving it, including any workers' own
blob trees. Without the blobs the JSONL still describes the media, but
does not contain the payload. Do not share a whole `blobs/` directory from
a shared output location: it can include other runs or interrupted writes.
The [privacy filter](privacy_filter.md)
for saved-session exports does not apply to live capture. Review the journal,
the trajectory, blobs and any worker files separately before sharing them.

Native images, audio, video and binary documents use ATIF content parts.
`source.media_type`, `size_bytes` and `digest` describe the retained bytes.
A part's `extensions["ai.fast-agent"]` carries `media_version: 1`, origin,
retention and an `occurrence_id` for this use of those bytes. The recorder
checks each referenced file before publication. The limits are 64 MiB per
blob and 256 MiB of distinct blobs per recording. Missing, changed or
oversized dependencies fail publication rather than silently dropping media.

**Filenames.** File mentions and binary `attach_media` calls keep the input
basename in `source.filename`, not the directory or a tool display label.
It is optional metadata, not a path. Two files with different names can
share a blob. Use `source.media_type` for the retained format: for example,
an input named `picture.bmp` may be stored as `image/png`. Clipboard
captures do not record the temporary filename. Review filenames along
with the rest of the trace before sharing.

**System prompts.** Starting in fast-agent 0.11.3, both files include the
resolved system prompt from each trajectory's first model request in
[`trajectory.agent.system_instructions`](https://github.com/harbor-framework/atif/blob/main/spec/v2.0/SPEC.md#agent-metadata).
Child trajectories record their own instructions. The field is absent if
there is no model request or the initial prompt is empty. Later changes do
not overwrite it. Check for private context from instruction templates before
sharing either file.

### Record a branch change in a local journal

Ordinary `go` sessions use the [v9 journal](sessions.md) by default on
local POSIX filesystems. The dedicated `session journal chat --atif` command
always keeps its session. To try a rewind without contacting a provider,
use this single-agent host with the offline passthrough model:

```bash
work=$(mktemp -d)
fast-agent --workspace "$work" session journal chat --atif "$work/run.atif.jsonl" \
  -m A -m B -m '/history rewind 2' -m C
fast-agent --workspace "$work" session journal branches latest
```

The selected branch `b2` contains A and C. The **live recording** also
contains B: rewind preserved the work and did not send the draft again.
Look for `session.navigation` in the event log to distinguish a switch from
a rewind. If the target predates capture, the link reports a gap instead
of inventing a parent event.

For a **saved ATIF v1.8 export** of only the original A, B conversation,
use a new output file. Export does not switch the selected branch.

```bash
fast-agent --workspace "$work" session journal export latest \
  --branch b1 --format atif --output "$work/original.json"
```

## Example recordings

The [ATIF examples bucket](https://huggingface.co/buckets/evalstate/atif-v2-demo)
contains 14 groups of offline examples with synthetic inputs and mock provider responses.
Choose a directory to browse its recordings or follow a walkthrough for
commands and expected results. The numbers identify topics, not fast-agent
versions. The [bucket README](https://huggingface.co/buckets/evalstate/atif-v2-demo#download-and-verify)
lists the version used for the recordings.

| Directory | Walkthrough | What to compare |
| --- | --- | --- |
| [01-tool-truncation](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/01-tool-truncation) | [File paging](https://huggingface.co/buckets/evalstate/atif-v2-demo#1-tool-output-limits-and-file-paging) | The full tool result in v2 and the page saved in v1.8 from the same run. |
| [02-image-fitting](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/02-image-fitting) | [Image fitting](https://huggingface.co/buckets/evalstate/atif-v2-demo#2-images-in-a-provider-request) | Staged images and the images sent before and after an HTTP 413 retry. |
| [03-stream-retry](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/03-stream-retry) | [Streaming retries](https://huggingface.co/buckets/evalstate/atif-v2-demo#3-streaming-failures-and-usage) | A failed attempt with reported usage and one with unknown usage. |
| [04-compaction](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/04-compaction) | [Compaction](https://huggingface.co/buckets/evalstate/atif-v2-demo#4-context-compaction) | Summary calls with and without a committed context replacement. |
| [05-interrupted-tools](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/05-interrupted-tools) | [Interrupted tools](https://huggingface.co/buckets/evalstate/atif-v2-demo#5-interrupted-tool-batches) | The same two calls on completion, Ctrl-C and `SIGKILL`. |
| [06-subagents](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/06-subagents) | [Subagents](https://huggingface.co/buckets/evalstate/atif-v2-demo#6-in-process-subagents) | A successful delegation and a failed spawn. |
| [07-herdr](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/07-herdr) | [Herdr workers](https://huggingface.co/buckets/evalstate/atif-v2-demo#7-herdr-workers) | A coordinator and two generations of workers recorded in separate processes. |
| [08-code-mode](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/08-code-mode) | [Code Mode](https://huggingface.co/buckets/evalstate/atif-v2-demo#8-code-mode) | One declared action and the tool calls nested inside it. |
| [09-mcp-events](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/09-mcp-events) | [MCP events](https://huggingface.co/buckets/evalstate/atif-v2-demo#9-mcp-events-tasks-and-sampling) | Event delivery, task resumption and sampling. |
| [10-capture-metadata](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/10-capture-metadata) | [Capture metadata](https://huggingface.co/buckets/evalstate/atif-v2-demo#10-direct-capture-and-first-request-instructions) | The producer declaration and the instructions resolved for the first request. |
| [11-tool-failures](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/11-tool-failures) | [Tool failures](https://huggingface.co/buckets/evalstate/atif-v2-demo#11-rejected-calls-returned-errors-and-exceptions) | Rejected calls, returned errors and exceptions, with and without error output. |
| [12-attachments](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/12-attachments) | [Retained attachments](https://huggingface.co/buckets/evalstate/atif-v2-demo#12-retained-attachments) | The [PNG and PDF previews](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/12-attachments/previews), retained blobs and mock provider requests. |
| [13-repetition-guard](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/13-repetition-guard) | [Repetition guard](https://huggingface.co/buckets/evalstate/atif-v2-demo#13-repetition-guard) | A discarded reasoning loop, streaming recovery and an exhausted retry budget. |
| [14-canonical-actions](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/14-canonical-actions) | [Canonical actions](https://huggingface.co/buckets/evalstate/atif-v2-demo#14-canonical-actions) | The original request and the operation the tool attempted. |

Download all examples and verify them with the single checksum file at the root:

```bash
hf buckets sync hf://buckets/evalstate/atif-v2-demo ./atif-v2-demo
(cd atif-v2-demo && sha256sum -c SHA256SUMS)
```

To [regenerate the examples locally](https://huggingface.co/buckets/evalstate/atif-v2-demo#generate-and-inspect-locally),
use the reproduction script with a fast-agent source checkout.

## Inspect a trajectory

Use the [ATIF CLI](https://github.com/harbor-framework/atif) to inspect a
completed run, validate both files and compare the consolidated steps with
the journal:

```bash
uvx --from "atif[cli]" atif inspect run.atif.jsonl
uvx --from "atif[cli]" atif validate run.atif.jsonl run.atif-e.jsonl
uvx --from "atif[cli]" atif diff run.atif.jsonl run.atif-e.jsonl
```

Each line is a JSON object. In the consolidated file, select records by
`type`. For example, this `jq` command prints one row per trajectory:

```bash
jq -r 'select(.type == "trajectory") |
  [.trajectory_id, .trajectory.agent.role, .trajectory.status,
   .trajectory.step_count] | @tsv' run.atif.jsonl
```

`trajectory.agent.name` identifies the harness (`fast-agent`).
`trajectory.agent.role` identifies the configured agent or worker.
Use `trajectory_id` to select the corresponding `step` records. Step numbers
are local to a trajectory. The `meta` record also contains a manifest; do not
count its entries again. A [v1.8 export and a v2 recording](agent-traces.md#record-atif-v2)
of the same execution can have different trajectory IDs.

Each `step.event_ids` entry refers to an `event.event_id` in the journal.
Use those IDs to locate the original updates. The order of steps in a
consolidated file does not show how concurrent agents interleaved their work.

### Compare tool calls across agents

`step.actions[].name` and `arguments` preserve what the model requested.
The optional [canonical action](https://atif.harborframework.com/spec/v2.0/references/canonical-actions)
describes the operation at execution time. For example, two differently named
shell tools can both report `shell_command`. Read the exit code there rather
than guessing it from the command's output. Commands, working directories,
script source and delegated prompts may contain private information.

```bash
jq -c 'select(.type == "step") | .step.actions[]? |
  {name, operation: .canonical.type, server: .canonical.mcp.server_name,
   exit: .canonical.shell_command.exit_code, errored}' run.atif.jsonl
```

### Canonical action mapping

These are examples of tool names, not a name-based classifier. fast-agent
records what the implementation attempted. Check the receipt and error fields
for the outcome. An unknown tool or a request rejected before dispatch may
have no mapping.

| fast-agent operation | `canonical.type` | What to look for |
| --- | --- | --- |
| `read_text_file` | `file_read` | Requested path and inclusive line range, when specified. |
| `write_text_file`, `edit_file` | `file_write` | Path and, when known, whether the tool created or edited the file. |
| `apply_patch` | `file_write`, `file_move`, `file_delete` or `multi` | A successful patch with several hunks has ordered `multi.actions`, not extra tool calls. |
| Shell, e.g. `terminal`, `exec`, `shell` | `shell_command` | Command, working directory, timeout, process handle or observed exit code. No inferred file operations. |
| Process list, poll/read or stop | `task_list`, `task_status`, `task_stop` | Use the process ID to follow a running command. |
| `exec_sandbox` | `script_exec` | The outer Python program, separate from its inner calls. |
| `search_tools` | `resource_discovery` | Tool discovery query. |
| MCP server call | `mcp_tool` | `canonical.mcp` identifies the resolved server and tool. It can also accompany a more specific operation. |
| `read_skill`, `read_mcp_skill` | `skill_activate`, `skill_reference` | A successful read of the registered manifest versus another file in the skill. |
| `generate_image`, `edit_image` | `generate_media` | The requested generation, not proof that an image was returned. |
| Built-in subagent, named agent tool, `herdr_delegate` | `subagent` | In-process `trajectory_id` or an external worker `uri` when available. |
| `herdr_send` | `message_send` | Sender and recipient; submission is not proof of delivery. |
| `herdr_list`, `herdr_read`, `herdr_close` | `task_list`, `task_status`, `task_stop` | Worker lifecycle, using the terminal ID for status and stop. |

For nested Code Mode calls, match the latest `action.canonical` extension to
`action.dispatched` by trajectory and `action_id`. Count the call once, not
once per update. See the [worked examples](https://huggingface.co/buckets/evalstate/atif-v2-demo#14-canonical-actions).

### Discover local captures with the ATIF CLI

Install fast-agent and the ATIF CLI in the **same Python environment**.
Point the CLI at one private recording directory; it does not search your
home directory or reconstruct saved chat sessions.

```bash
umask 077
export FAST_AGENT_ATIF_DIR="$PWD/recordings"
atif agents fast-agent
atif sessions fast-agent
atif convert --from fast-agent --latest -o latest.atif.jsonl
```

Select a particular recording with `--session RUN_ID` instead of `--latest`.
The store lists matching pairs directly in that directory, not subdirectories
or interrupted journals. Listing is not full validation.
Conversion reserializes the events and does not copy `blobs/` or worker files.
For a portable copy, keep the original directory together.

### Recover an interrupted recording

An abrupt exit can leave only the journal. fast-agent flushes each event to
the operating system but does not call `fsync` for every record. The last
line may be incomplete. Preserve the original and consolidate to a new file:

```bash
uvx --from "atif[cli]" atif consolidate run.atif-e.jsonl -o recovered.atif.jsonl
uvx --from "atif[cli]" atif validate recovered.atif.jsonl
```

Check the CLI diagnostics for discarded or incomplete records. A valid
recovered file can still describe unfinished work. **A dispatch without a
result has an unknown outcome.** Check the target system before repeating
an action with side effects.

## Record in-process subagents

Enable the built-in `subagent` tool on the parent:

```bash
fast-agent go --subagents --atif2 review.atif.jsonl
```

`--subagents` makes the tool available; the model decides whether to call
it. For example, give the parent this instruction:

> Use a subagent to identify a missing boundary test for `return age >= 18`.
> Return the subagent's proposed input and expected result.

Each call creates a child trajectory in the same recording. This also
applies to a [named agent exposed as a tool](subagents.md#2-user-defined).
No child recording flag is required.

List the subagent trajectories and their calling actions:

```bash
jq -r 'select(.type == "trajectory" and .trajectory.parent_reason == "subagent") |
  [.trajectory_id, .trajectory.parent_trajectory_id,
   .trajectory.parent_step_id, .trajectory.parent_action_id] | @tsv' review.atif.jsonl
```

1. Find the parent trajectory by `parent_trajectory_id`. Within it, locate
   the step whose `step.step_id` matches `parent_step_id`.
2. Match `parent_action_id` to `step.actions[].action_id`. The action's
   `output` records the tool result before
   [preview limits or hook edits](#tool-output-and-model-input).
   The child's steps contain the delegated input, model calls and tool results.
3. Check the child's `trajectory.status` separately. A failed spawn can
   produce a child trajectory even if the child made no model calls.

You can also follow `action.canonical.subagent.trajectory_id` from the
parent to an in-process child. For a separately recorded Herdr worker,
`canonical.subagent.uri` can point to the expected file relative to the
parent recording. A launch does not guarantee that file was finalized.

For a nested call through [Code Mode](ptc.md), `parent_action_id`
on the child points to the nearest declared ATIF action. To identify the
exact inner dispatch, find `canonical.subagent.trajectory_id` on its
`action.canonical` record. Only links not represented there, such as a
second child of the same dispatch, use `child_trajectory_id` on an
`action.child` record.

`session.final_metrics` includes the in-process trajectories. Do not add
child token counts to the session total a second time.

## Record local Herdr workers

A Herdr worker runs in a separate process. In a
[Herdr terminal](herdr.md#built-in-worker-tools) with `hc` on `PATH`,
start the coordinator with local shell access:

```bash
fast-agent go --shell --herdr --atif2 coordinator.atif.jsonl --atif2-with-session
```

Request a worker explicitly, for example:

> Use `herdr_delegate` to start a worker named `review`. Ask it to check
> the current diff for missing tests and report back without editing files.

`herdr_delegate` returns after delivering the brief. The worker reports
back separately. Keep the coordinator interactive to receive the reply;
a one-shot command does not wait for it.

### Worker files and lifecycle

For a built-in fast-agent worker, `herdr_delegate` passes a new `--atif2`
path to the child and passes `--atif2-with-session` when the coordinator
also saves a session. Without that flag, both processes still write ATIF
files, but there is no live session to link them. Each launch gets a unique
filename, even if the name `review` is reused. The default layout for one
worker is:

```text
coordinator.atif-e.jsonl
coordinator.atif.jsonl
coordinator.children/
    <id>.atif-e.jsonl
    <id>.atif.jsonl
```

The worker publishes its trajectory on exit, not when it sends a reply.
While it runs, or if it was killed, only the journal may be present. The
coordinator can exit first. Its totals exclude worker usage. To count
tokens across processes, sum each recording's session totals once.

Built-in delegated workers can reply but cannot delegate again. For a
nested coordinator, the next level of files goes in `<id>.children/`.
Let fast-agent create these directories. On POSIX they must be
owned by the current user and inaccessible to group and other users.
Symbolic links are not accepted.

### Link a worker to the coordinator

The launch action carries the worker terminal ID in `task_id`. For a built-in
worker, `canonical.subagent.uri` points to the expected trajectory relative
to the coordinator recording. Template launches can have no URI. To list
worker launches, including calls inside Code Mode:

```bash
jq -r '
  if .type == "step" then .step.actions[]?
  elif .type == "extension" and .extension.namespace == "ai.fast-agent"
    then .extension.data | select(.kind == "action.canonical" or .kind == "hc.launch")
  else empty end
  | if .kind == "hc.launch" then [.action_id, .terminal_id, .uri]
    elif .canonical.type == "subagent" and .task_id
      then [.action_id, .task_id, .canonical.subagent.uri]
    else empty end | @tsv
' coordinator.atif.jsonl | sort -u
```

A launch does not establish completion. A launch without its own action,
such as an additional worker started by the same call, uses `hc.launch`
with `terminal_id` and an optional relative `uri` instead.

When fast-agent verifies the live parent session, the recordings also
contain run IDs. Compare the coordinator and its direct children:

```bash
jq -r 'select(.type == "session") | .session.extensions["ai.fast-agent"] |
  [input_filename, .run_id, .parent_run_id, .root_run_id] | @tsv' \
  coordinator.atif.jsonl coordinator.children/*.atif.jsonl
```

Match the child's `parent_run_id` to the coordinator's `run_id`.
`root_run_id` groups linked recordings across generations. These IDs
identify recordings, not terminal names or filenames.

### Templates and independent launches

fast-agent does not rewrite a template's command line. A fresh interactive
fast-agent process started by a template or `hc run` can inherit capture
when it joins a verified live local parent session. This inherited capture
does not turn off the child's session. An explicit child `--atif2` path
takes precedence and records independently unless you also pass
`--atif2-with-session` to the child.

Automatic discovery does not apply to a remote, resumed, isolated or
`--no-home` child. Use an explicit recording path for independent captures.
Other programs do not inherit ATIF recording. The coordinator records its
interactions with them, not their internal work. `--atif2-exclude-tool-errors`
only affects the process that receives it. Workers record returned errors
by default, even when the coordinator excludes them.

## Compare latency and elapsed time

A provider request can include several attempts. For example, a two-second
failed attempt, five seconds of backoff and a three-second successful attempt
produce two inference durations (2,000 and 3,000 ms) and one request duration
(10,000 ms).

| Interval | Field | Scope |
| --- | --- | --- |
| Inference | `step.metrics.duration_ms` | One observed attempt. Tool execution can extend the step beyond this interval. |
| First token | `step.metrics.time_to_first_token_ms` | Time from the start of the streaming attempt. Resets on retry. |
| Request | `step.extensions["ai.fast-agent"].request_duration_ms` | Includes retries and backoff. Recorded on the final response. |
| Recorded work | `final_metrics.total_duration_ms` on the trajectory or session | Span from first to last recorded work. Includes gaps and counts overlapping intervals once. |
| Capture | `session.extensions["ai.fast-agent"].capture_duration_ms` | Includes idle time and interrupted waits. Ends before consolidation. |

If several completions share one observed dispatch, fast-agent records
the responses without assigning an inferred duration to each. Older traces
can have `step.metrics.extensions["ai.fast-agent"].timing_scope: request`;
in those traces `duration_ms` covers the request, not the attempt.

## Account for interrupted requests

A provider attempt has a `step.metrics.response_id`. Streaming events for
the same ID update one step. Usage snapshots are cumulative: **do not sum
journal events**. A retry has a new ID. If a timed-out attempt reports 77
input tokens and its retry reports 11, the consolidated total is 88.

Inspect `step.extensions["ai.fast-agent"]` alongside the native metrics:

- `in_progress: true` means the recorder has not observed a terminal result.
  A stream idle timeout appears as `step.error.code: stream_idle`, with
  `stream_events_received` and `timeout_seconds` in the extension.
- `usage_status` is `reported`, `partial` or `unknown`. A missing count is
  distinct from a reported zero. Input totals already include cache tokens;
  output totals already include reasoning tokens.

When `provider_usage_complete` is `false` on the trajectory or session
extension, token totals are **observed lower bounds**. Treat unfinished
journals the same way. A missing cost does not mean the request was free.
SDK or gateway retries may not be visible to fast-agent. Use provider
billing records to reconcile incomplete usage.

### Identify a reasoning loop

The [repetition guard](../ref/config_file.md#runaway-reasoning) records
`step.extensions["ai.fast-agent"].repetition_guard` on guarded attempts.
Its presence alone **doesn't mean a loop was detected**. Look for
`discarded: true` and `step.error.code: repetition`. The discarded text
and tool calls are omitted. A `visible_observation` is diagnostic only.

```bash
jq 'select(.type == "step") | .step |
  .extensions["ai.fast-agent"].repetition_guard as $g |
  select($g.discarded and .error.code == "repetition") |
  {response_id: .metrics.response_id, usage: .extensions["ai.fast-agent"].usage_status,
   match: $g}' run.atif.jsonl
```

- `period` is the length of the repeating pattern, `window` the minimum
  exact span required for that period and `stride` the spacing between
  checks. `offset` is the exclusive end of the match within one continuous
  reasoning run for `choice`. On Responses this is the output index
  (or zero if only the item ID is present). Only raw reasoning text deltas,
  not summaries or encrypted items, can establish a Responses loop.
  `received` includes the rest of the triggering frame. All lengths are
  Unicode code points, not tokens.
- `output_complete: true` means the full response was received before it
  was discarded. Check `usage_status` separately for accounting.
- Group attempts by `request_id`. A replacement has `cause: repetition`, a
  higher `generation` and a `last_rejected_id` linking to the discarded
  `metrics.response_id`. A provider fallback can increase `attempt` without
  increasing `generation`. `hint_index: 0` means no recovery note.

### Diagnose an output limit

A Chat Completions `length` finish and a Responses `incomplete` result with
reason `max_output_tokens` both map to `step.stop_reason: max_tokens`
(fast-agent `maxTokens`). This is not evidence of a reasoning loop, a context-window
overflow, or the agent's turn limit. Check `step.metrics.output_tokens`
and `reasoning_tokens` alongside the content and actions: a partial answer
is different from spending the whole budget reasoning. A terminal
`max_tokens` gives the trajectory `status: failed`. An intermediate
`max_tokens` does not override a later successful response. Neither status
is a verifier reward.

With [reasoning exhaustion recovery](../ref/config_file.md#reasoning-exhaustion-recovery)
(on by default), inspect `step.extensions["ai.fast-agent"].repetition_guard` on
**both** attempts. This policy shares the guard's replay safety checks, not
its exact-pattern test.

| Observation | Meaning |
| --- | --- |
| `max_tokens`, `discarded: true`, `discard_reason: reasoning_exhaustion` | The first response finished (`output_complete: true`) but was withheld for recovery. `modified_fields.content.redactions` records a policy omission. No invented empty answer, action, or `error.code: repetition`. |
| `cause: reasoning_exhaustion` | A replacement was dispatched. Same `request_id`, new `metrics.response_id`; `last_rejected_id` points to the first response. `hint_kind: reasoning_exhaustion`, `hint_index: 1` identifies the temporary user-role note, not a new user turn. |
| `max_tokens`, `discarded: false`, `length_recovery_skip` | No recovery for this step. `recovery_disabled` appears only when the step was otherwise eligible but the option is off. Other reasons name the first exclusion, whether or not the option is on: for example `explicit_limit` preserves a requested cap, `visible_content` preserves partial text, `no_tools` means the request offered no tools, `incomplete_receipt` means no complete usage receipt, `token_threshold` means the reported counts didn't qualify, and `recovery_exhausted` means the one replacement also hit the limit with reasoning alone. |

For Responses, a complete usage receipt can identify reasoning exhaustion
even when reasoning text is hidden. `unsafe_replay` can indicate a stateful
continuation, a hosted tool or evidence of a tool action. The guard does
not replay such requests.

On Chat Completions, `length_trailer: repeated_length` means the provider repeated `length`
on an empty choice after the first stop. `empty_delta` means an empty
choice followed without another finish marker. Neither is a new inference;
a usage-only frame with no choices needs no such marker.

The skip reason is the first applicable exclusion on a guarded streamed
request, not provider text. Missing guard metadata (guard
disabled, non-streamed, or another API) or an older trace with no skip
reason cannot establish why a retry was skipped. Check the replacement's own stop and error fields: a dispatch
does **not** imply success. Each observed attempt contributes its own
usage, even when discarded. These are separate inference steps, not
transport retries.

```bash
jq -c 'select(.type == "step") | .step |
  .extensions["ai.fast-agent"].repetition_guard as $g |
  select(.stop_reason == "max_tokens" or $g.cause == "reasoning_exhaustion") |
  {id: .metrics.response_id, request: $g.request_id, previous: $g.last_rejected_id,
   stop: .stop_reason, cause: $g.cause, discarded: $g.discarded,
   skip: $g.length_recovery_skip, trailer: $g.length_trailer, output: .metrics.output_tokens,
   reasoning: .metrics.reasoning_tokens}' run.atif.jsonl
```

## Context compaction

A summary inference has its own child trajectory (`parent_reason: compaction`).
The child accounts for the summary tokens, even if the context
replacement later fails. A committed replacement adds a system step to the
parent. Follow `step.compaction.compaction_trajectory_id` to the summary
trajectory. Its inference duration excludes preparation time.

The [compaction](compaction.md) offsets describe the message history before
replacement, not ATIF step numbers. This matters when the agent resumed with
history from before capture. `tokens_after_estimate` is an estimate of context
size, not a provider usage report.

## Diagnose a failed tool

| Outcome | Recorded evidence |
| --- | --- |
| Tool unavailable before dispatch | `errored: true`, `error.code: tool_unavailable`, reason `unavailable`. |
| Tool-call review denied the request | `errored: true`, `error.code: tool_review_denied`, reason `review`. |
| Tool returned an error | `errored: true` and `error.code: tool_error`. `modified_fields.output` marks any withheld result. |
| Local executor raised before returning | The native action has `end_time` and `error.code: tool_exception`, without a result or exception text. |
| Wait cancelled or remote connection lost | An `action.interrupted` extension. The remote operation may still be running. |

A pre-dispatch rejection updates the original action, preserving the requested
name and arguments. Its `extensions["ai.fast-agent"]` includes
`dispatch_status: "rejected"`, `reason` and the original `provider_call_id`.
There is no execution `start_time`, dispatch or receipt. The action's `output`
is the rejection shown to the model. Consolidation can derive an `end_time`
from that output; it does not mean the tool ran.

Only a rejection without a matching native declaration uses a standalone
`action.rejected` record. A nested rejection identifies the enclosing
dispatch by `parent_action_id`. Do not match its `call_id` to other actions:
provider IDs can repeat.

By default, both files include rejection messages and returned
error output for native and nested calls. Returned errors have been included
by default since 0.11.2. This can include credentials, paths and
tracebacks. To omit this output while retaining the error status, code and
a `modified_fields.output` omission marker:

```bash
fast-agent go --atif2 run.atif.jsonl --atif2-exclude-tool-errors
```

This option only affects the recorded result. The agent still receives
the error and may quote it in a later message. An exception that produces
no result has no output to record.

For an older recording, match the session and the action's
`extensions["ai.fast-agent"].provider_call_id` to the v1 observation's
`source_call_id` or the saved tool result. If neither retained the output,
the error code alone cannot reconstruct it.

<a id="check-what-happened-to-an-image"></a>

## Tool output and model input

`action.output` records the tool result. The input to a later model call can
differ. For example, `tool_media` records that fast-agent staged an image,
not that the provider received it. The tool receipt stays text; staging
does not add a second human turn.

For binary `attach_media` inputs, including Code Mode, the recorder saves
the **prepared attachment** in the sibling blob tree. In the `ai.fast-agent`
extension with `kind: tool_media`, look for `media[].retention: blob`.
Resolve that item's `source.uri` relative to the JSONL file and verify
`source.digest` and `source.size_bytes`. Match `occurrence_id` to provider
decisions. The attachment may differ from the original file or a resized
provider input; their transform descriptors do not archive extra copies.
Treat the prepared bytes as sensitive even if no request was sent.

Remote links and older `digest_only` observations do not carry a file.
When tool error output is excluded, a batch containing an error withholds
the staged media rather than saving bytes from a potentially excluded result.

`media.generated` distinguishes the saved original, a returned
preview and a display-only preview. Only an actual media result is retained
as tool output. Descriptors alone cannot recover the original.

The `model.input_transform` extension identifies changes at these stages:

| `stage` | Evidence |
| --- | --- |
| `tool_result` | Text preview or file page, with byte counts. |
| `capability` | Content removed because the model does not accept that input type. |
| `converter` | Observed omissions and placeholders, including unsupported audio and documents. Positions are local to conversion, not the final request. |
| `provider` | Image fitting on instrumented routes. Match `response_id` to `step.metrics.response_id`. A retry after an image-count rejection (`http_400_image_count`) or oversized body (`http_413`) has the same `request_id` but a new `response_id`. |

For `stage: tool_result`, match `call_id` to the action's
`extensions["ai.fast-agent"].provider_call_id` within that batch.
`before_bytes` and `after_bytes` measure UTF-8 text, excluding attachments.
The preview size includes any recovery notice. A `file_paging` preview
keeps whole lines and identifies the next line to read. `text_truncation`
keeps a head and tail. The byte counts alone cannot reconstruct the preview.
A `tool_observation` can also record an edit by an `after_tool_call` hook.

Provider decisions follow image occurrences in input order. `images_after`
counts retained images. `wire_images` can be smaller when a stateful WebSocket
sends only the new suffix. `fit_bytes_before` and `fit_bytes_after` measure
the portion being fitted, not necessarily the full HTTP body.
`step.extensions["ai.fast-agent"].input_images` summarizes the attempt.
For count-only fitting, both the provider event and this summary include
`max_images`, the limit used on that attempt.

`phase: prepared` describes an observed request, not delivery or acceptance.
`coverage` describes the observed preparation; `occurrence_coverage` describes
links back to input parts. Match by `occurrence_id`, not digest. Missing
links and partial coverage are possible, for example after conversion or
an upload that substitutes a URL.

Image fitting records use byte counts and SHA-256 digests rather than
image bytes or signed URLs. A missing record does not establish
that the input was unchanged. Request preparation does not rewrite the
original trace content. If the recorder itself omits media, it marks the
affected `content` or `output` array in
[`modified_fields`](https://github.com/harbor-framework/atif/blob/python-v2.0.0/spec/v2.0/SPEC.md#field-modifications).

## Record from Python

Use `capture_run` to limit recording to calls inside an async context.
Exiting the context finalizes the recording. In an
[existing fast-agent app](../agents/defining/python_api.md):

```python
from pathlib import Path
from fast_agent.trace import capture_run

async with fast.run() as agent:
    async with capture_run(Path("review.atif.jsonl")):
        await agent("Review the last test failure.")
```

Set `exclude_tool_errors=True` on `capture_run` to omit returned tool
error output. The same file naming and privacy rules apply as for
[`fast-agent go --atif2`](../ref/go_command.md#native-atif-v2-capture).

## Identify a direct recording

The live recorder writes this declaration at
`event.session.extensions["ai.fast-agent"].producer` in the journal and
`session.extensions["ai.fast-agent"].producer` in the consolidated file:

```json
{"name":"fast-agent","version":"0.11.6","capture_mode":"direct","event_producer":true}
```

`producer.version` is the installed `fast-agent-mcp` distribution version
(`"unknown"` if no distribution metadata is available). The surrounding
namespace's `version: 1` is the extension schema version, not the
producer version. Session patches for timing or incomplete usage keep the
producer declaration, lineage and media version.

`direct` means fast-agent emitted the events as the run happened.
Consolidating that event journal does not change its origin. An adaptation
from `native_logs` builds an ATIF representation from a runner's own logs;
a major-version conversion translates an existing ATIF document, for example
v1.8 → v2. Neither creates evidence of direct capture. Importers and converters
should not add this declaration or use a copied declaration to label their
derived output direct. If it is absent, the origin is not stated here (older
fast-agent recordings can still be direct). This is a fast-agent extension,
not a standard ATIF field or cryptographic proof of origin.

## fast-agent extensions in ATIF v2

fast-agent uses one namespace, `ai.fast-agent`, with `version: 1` inside it.
This is the extension version, not the ATIF schema version. Standard ATIF
readers can ignore it. Fields are optional and appear on the object they
describe, under `extensions["ai.fast-agent"]`:

| Object | Additional fields |
| --- | --- |
| Session | [`producer`](#identify-a-direct-recording), `media_version`, `run_id`, `root_run_id`, `parent_run_id`, `capture_duration_ms` |
| Session and trajectory | `provider_usage_complete`, `token_totals` for incomplete accounting |
| Agent step | [`repetition_guard`](#identify-a-reasoning-loop), `usage_status`, `input_images`, `in_progress`, `receipt` (stream snapshot), `stop_reason`, `phase`, `empty_response`, `error_content_omitted`, `order_inferred`, `stream_events_received`, `timeout_seconds`, `request_duration_ms` |
| Step metrics | `timing_scope`, `time_to_response_ms` (first non-reasoning activity), `usage_schema`, `upstream_provider`, `requested_service_tier`, `service_tier`, `tool_use_prompt_tokens`, `observed_cost_usd_lower_bound`, `excluded_subsets` (inconsistent cache or reasoning counts) |
| Action | `provider_call_id` links the native, unique action ID to the original call; `dispatch_status` and `reason` identify pre-dispatch rejections |
| Step compaction | `strategy`, `template_messages`, `compacted_messages`, `retained_prompt_index`, `retained_prompt_messages`, `tail_messages`, `tokens_after_estimate` |

Standalone records have `type: "extension"` and
`extension.namespace: "ai.fast-agent"`. Read `extension.data.kind` to identify
them. The data includes a timestamp, session and trajectory IDs, and the action
ID when applicable. These records do not add steps, tokens or elapsed time to
ATIF totals.

| Source | Built-in kinds |
| --- | --- |
| Request, replay or resumed turn | `model.request`, `model.input_transform`, `model.replay`, `turn.resumed` |
| [Local journal](#record-a-branch-change-in-a-local-journal) | `session.navigation`, `session.continuation`, `session.child`, `session.attempt` |
| Reasoning guard | `repetition.dispatch`, `repetition.cleanup`, `repetition.terminated` |
| Rejection, interruption, nested or undeclared execution | `action.interrupted`, `action.dispatched`, `action.canonical`, `action.received`; `action.rejected` and `action.child` only for otherwise unrepresented events |
| Tool loop, transformed observations and generated final messages | `interrupted_tool_repair`, `tool_loop_error`, `tool_observation`, `tool_media`, `media.generated`, `structured_finalization`, `synthetic_final` |
| Herdr workers | `hc.worker`, `hc.message`, `hc.launch` (fallback only) |
| MCP sampling | `mcp.sampling` |
| MCP tasks (`mcp.task.` prefix) | `created`, `resumed`, `detached`, `pushed`, `polled`, `queued`, `delivered`, `acknowledged`, `cancel_requested`, `expired` |
| MCP subscriptions (`mcp.subscription.` prefix) | `created`, `resumed`, `updated`, `switched`, `polled`, `unsubscribed`, `completed`, `terminated` |
| MCP events (`mcp.event.` prefix) | `queued`, `dropped`, `delivered` |

A native tool call normally appears in `step.actions[]`. For a nested call
without a native action, match `action.dispatched` to `action.received` by
`action_id`. A receipt is not another model turn. Similarly, `hc.message`
and deliveries from [MCP tasks](../mcp/tasks.md) or [events](../mcp/events.md)
are not additional user prompts.
