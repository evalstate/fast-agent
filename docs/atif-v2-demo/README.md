# fast-agent ATIF trace examples

[Recording reference](https://fast-agent.ai/guides/atif/) ·
[Hugging Face bucket](https://huggingface.co/buckets/evalstate/atif-v2-demo) ·
[Reproduction script](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/reproduce.py)

These are **unmodified files written by fast-agent 0.11.0** at
[a1d273db7](https://github.com/evalstate/fast-agent/tree/a1d273db73bb8e26801c8c9979269d5d0d17b56e).
The inputs are synthetic. No hosted model was called. The CLI examples run
local processes. The focused tests exercise individual runtime paths with
controlled inputs, mock transports, simulated usage and, in the timing
example, a simulated clock. Model names, token counts, costs and timings
are test data, not benchmark results.

| Directory | What to inspect |
| --- | --- |
| [01-tool-truncation](#1-tool-output-limits-and-file-paging) | Full result, bounded page, structured output and hook edit |
| [02-image-fitting](#2-images-in-a-provider-request) | Staging, capability filtering, fitting and HTTP 413 recovery |
| [03-stream-retry](#3-streaming-failures-and-usage) | Cumulative usage, backoff, idle timeout and unknown usage |
| [04-compaction](#4-context-compaction) | Summary generation with and without context replacement |
| [05-interrupted-tools](#5-interrupted-tool-batches) | Completion, cancellation and a hard kill |
| [06-subagents](#6-in-process-subagents) | Successful delegation and a failed spawn |
| [07-herdr](#7-herdr-workers) | Session lineage across three CLI processes |
| [08-code-mode](#8-code-mode) | Nested calls from one declared action |
| [09-mcp-events](#9-mcp-events-tasks-and-sampling) | Queueing, delivery, task resumption and sampling |

## Download and inspect

```bash
hf buckets sync hf://buckets/evalstate/atif-v2-demo ./atif-v2-demo
cd atif-v2-demo
sha256sum -c SHA256SUMS
```

Run the `jq` commands below from the download directory. Each
`*.atif.jsonl` trajectory has a matching `*.atif-e.jsonl` journal. Match
`step.event_ids` to `event.event_id` to inspect updates. The killed
process left only its journal. `trajectory.json` is a v1.8 export from
the **same execution** where both formats were enabled. The focused v2
tests do not generate v1.8 exports. No missing files have been reconstructed.

The comparisons describe fast-agent's exporter. Other v1.8 writers can
store additional facts in `extra`. In v2, fast-agent adds fields under
`extensions["ai.fast-agent"]` and writes separate
[extension records](https://fast-agent.ai/guides/atif/#fast-agent-extensions-in-atif-v2) for events
such as `model.input_transform`.

## 1. Tool output limits and file paging

**CLI comparison:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/01-tool-truncation/cli/trajectory.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/01-tool-truncation/cli/trajectory.atif.jsonl) / [v1.8](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/01-tool-truncation/cli/trajectory.json)

The local `passthrough` model requests `read_text_file` on a generated
400-line file. The tool reads 38,400 bytes. fast-agent keeps 166 whole
lines (15,936 bytes) and adds a notice to continue with `line=167`.
The resulting page is 16,079 bytes. The v2 receipt and the v1.8 observation
therefore differ even though the tool ran once.

```bash
jq '.steps[].observation.results[]?.content | utf8bytelength' \
  01-tool-truncation/cli/trajectory.json
jq 'select(.type == "step") | .step.actions[]?.output[]
  | select(.type == "text") | .text | utf8bytelength' \
  01-tool-truncation/cli/trajectory.atif.jsonl
```

For a large text result, fast-agent normally keeps the beginning and end,
with a notice between them. This works for a build log where the command
and the final error are both useful. For a file read, the next line number
is usually more useful than the end of the file.

### Read a file in pages

**Small file fixture:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/01-tool-truncation/page/run.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/01-tool-truncation/page/run.atif.jsonl)

Consider a file with 12 lines, each containing 30 copies of `é` and a
newline. Each line occupies 61 UTF-8 bytes. With a 200-byte content budget,
`read_text_file` can return three complete lines to the model. fast-agent
appends this notice:

```text
[File read truncated: showing lines 1-3 of 1-12 (183 of 732 bytes). Continue with line=4, or use line and limit for a narrower range.]
```

The model can request `read_text_file` again with `line=4`. If even the
first line exceeds the budget, fast-agent falls back to the general text
preview.

**ATIF v2.** The action's `output` contains the execution result.
The `model.input_transform` extension describes the page prepared for the
model. For this example, the relevant fields of `extension.data` are:

```json
{
  "kind": "model.input_transform",
  "stage": "tool_result",
  "call_id": "call-1",
  "reason": "file_paging",
  "before_bytes": 732,
  "after_bytes": 317,
  "recovery_kind": "file_line"
}
```

`after_bytes` includes the 183 bytes of file content **and** the 134-byte
notice. To find the action, match `call_id` to the action's
`extensions["ai.fast-agent"].provider_call_id` in the same tool batch.
Provider IDs can recur on later turns. Use the native `action_id` to follow
that execution through the journal.

**ATIF v1.8.** `observation.results[]` contains the result saved in history,
identified by `source_call_id`. For a paged read this can be the page and
notice. The omitted lines cannot be recovered from that observation alone.

### Truncate text while preserving attachments

**Structured result:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/01-tool-truncation/text/run.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/01-tool-truncation/text/run.atif.jsonl) · **Hook edit:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/01-tool-truncation/hook/edited.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/01-tool-truncation/hook/edited.atif.jsonl)

The structured result fixture supplies `structuredContent`, a different
short rendering in `content` and a placeholder media block labeled PNG. fast-agent
serializes the structured object as compact JSON with sorted keys. It
applies the byte limit to that UTF-8 text, excluding the short rendering
and the base64 image. The bounded result contains the preview and the media block.
Removing `structuredContent` from this copy prevents a later conversion
from reintroducing the full object. Provider image limits apply separately.

In v2, inspect the original structured object in the action's `data`
output part. The v1.8 observation exports the saved `content` blocks.

| Result | fast-agent handling | v2 evidence |
| --- | --- | --- |
| Oversized text | Keep a head/tail preview. If the full result was retained, include recovery instructions. | `reason: text_truncation`; `recovery_kind: retained_result` when available. |
| Local process preview | The process tool has already selected the output and supplied recovery instructions. Skip the generic text limit. | No second `tool_result` transformation for that preview. |
| An `after_tool_call` hook edits a result | Apply the edit before the next model call. | `tool_observation` records the changed observation. The action still has its original result. |

In the hook fixture, the action contains `original receipt` and the
`tool_observation` contains `edited observation`. The `synthetic_final`
record uses the edited result.

A transform's byte counts alone cannot reconstruct the exact preview.
When comparing with v1.8, check the saved observation before treating a
difference from `action.output` as a change in tool behavior. A hook edit
does not count as another tool execution.

### Retained results, blobs and omissions

A retained-result path tells the **running agent** how to read more output.
Copying the trace to another machine does not copy that file.

[ATIF v2](https://github.com/harbor-framework/atif/blob/python-v2.0.0/spec/v2.0/SPEC.md)
defines `BlobReference` for trace content located by digest or URI.
[ATIF v1.8](https://github.com/harbor-framework/atif/blob/python-v2.0.0/spec/v1.8/SPEC.md)
can reference media by URI but lacks the v2 blob type. fast-agent writes
supported inline images as data URIs in both formats. It does not
automatically move large receipts into an external blob store. A SHA-256
in an image transformation identifies the bytes used for comparison;
it does not supply a download location.

If the recorder withholds content, check `modified_fields` on the owning
step or action. For example, a returned tool error can have
`modified_fields.output` even though the agent received the error text.
The recorder includes returned errors by default. Use
[`--atif2-exclude-tool-errors`](https://fast-agent.ai/guides/atif/#diagnose-a-failed-tool)
to omit them. The v1.8 exporter can include error text present in the saved
result. Before sharing, review each file independently: a model input
limit does not redact the original receipt.

## 2. Images in a provider request

**Staged media:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/02-image-fitting/staged/staged.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/02-image-fitting/staged/staged.atif.jsonl) · **Unsupported content:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/02-image-fitting/capability/run.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/02-image-fitting/capability/run.atif.jsonl)

The staging fixture uses a local tool to stage four items, including
two occurrences with the same digest. The capability fixture removes one
vision input and one document for a text-only model. These fixtures use
placeholder media. The budget and retry tests below use generated PNGs
and check the serialized HTTP requests against a mock transport.

### Attach a frame from Code Mode

Inside [`exec_sandbox`](https://fast-agent.ai/guides/ptc/), this call stages an image immediately:

```python
await attach_media(source="frame.png")
```

The return value is a receipt. The image remains staged even if the script
subsequently raises. A tool that returns a `media_id` handle works
differently: include the handle in the script's final expression to select
that image. Printing the handle only prints its identifier.

**ATIF v2.** `tool_media` lists staged items in order. For inline images,
compare the decoded byte count and SHA-256. `call_ids` identifies the batch;
it does not assign each image to an individual tool. fast-agent passes the
attachments on a continuation message without counting another human
prompt. If the selected model cannot accept images, look for
`model.input_transform` with `stage: capability`, `reason: unsupported_content`
and `removed_counts`.

**ATIF v1.8.** The exporter can include images and recover pending media
from a completed tool result even if the next inference failed. Finding the
image in history establishes neither provider acceptance nor the dimensions
used in a particular request.

### Fit images to the request budget

[journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/02-image-fitting/budget/budget.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/02-image-fitting/budget/budget.atif.jsonl)

On the [Hugging Face router](https://fast-agent.ai/models/providers/huggingface/#inline-images-and-the-request-size-limit),
fast-agent scales large inline images and can re-encode them to reduce
size. If the request still exceeds the budget, it replaces older images
with text placeholders. It fits a copy of the request, so later requests
can use the original images.

For example, with a 64-pixel maximum edge and a 2,000-byte request budget:

| Input, in order | Decision | Prepared request |
| --- | --- | --- |
| Noisy 64 × 64 PNG | `omitted` | Text placeholder |
| 96 × 48 PNG | `resized` | 64 × 32 image |
| 8 × 8 PNG | `unchanged` | Original image |
| Remote image reference | `unchanged` | URL |

**ATIF v2.** The user step contains three images, and the request also
contains three images. They are different sets:

- The recorder keeps all three original PNGs. It omits the remote resource
  link and marks `modified_fields.content` on the user step.
- The provider adapter omits the first PNG and keeps the remote reference.
  The agent step's `input_images` extension reports `before: 4`, `after: 3`,
  `omitted: 1` and `resized: 1`.

On instrumented routes, `model.input_transform` with `stage: provider`
describes each occurrence in `decisions[]`. Compare `sha256` with
`output_sha256` and the input and output dimensions. A change in
`delivery` can also indicate an upload instead of inline transmission.
The decision record omits signed URLs and image bytes. The original step
can still contain sensitive media.

```bash
jq -c 'select(.type == "extension" and .extension.namespace == "ai.fast-agent")
  | .extension.data
  | select(.kind == "model.input_transform" and .stage == "provider")
  | {request_id, response_id, attempt, trigger, images_before, images_after,
     wire_images, actions: [.decisions[].action]}' \
  02-image-fitting/budget/budget.atif.jsonl 02-image-fitting/retry/retry.atif.jsonl
```

`images_after` counts the images retained in context. On a stateful
WebSocket, `wire_images` can be smaller because the client only sends
the new suffix. These records describe request preparation. Check the
attempt's outcome separately.

### Retry after HTTP 413

[journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/02-image-fitting/retry/retry.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/02-image-fitting/retry/retry.atif.jsonl)

In a second example, the mock router rejects a request with two inline images.
fast-agent tries to reduce the body to half its previous size by removing
older images, without recompressing the survivors. It retries once if the
result is smaller. The half-size target is an estimate: when most of the
request is text, removing the last image can be enough even if the result
still exceeds that target.

| Attempt | `trigger` | Image decisions | Outcome |
| --- | --- | --- | --- |
| 1 | `budget` | `unchanged`, `unchanged` | `request_too_large` |
| 2 | `http_413` | `omitted`, `unchanged` | Success |

Both records share a `request_id`. Match each `response_id` to
`step.metrics.response_id` to see which input succeeded. In this example
the successful attempt had only the second image available for comparison.

**ATIF v1.8.** The original attachments and retry metadata can be present.
fast-agent does not export per-attempt image decisions in v1.8. A missing
v2 transform on an uninstrumented route also leaves the prepared input
unknown.

## 3. Streaming failures and usage

**Simulated clock:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/03-stream-retry/timing/stream.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/03-stream-retry/timing/stream.atif.jsonl)

A stream produces a token, reports usage and then disconnects. fast-agent
waits five seconds before retrying. The second stream supplies an interim
input count of 8 and a final count of 11.

| Elapsed time | Activity | Input token reports | Time to first token |
| --- | --- | --- | --- |
| 0–2 s | Attempt 1, read error | 7 | 1 s |
| 2–7 s | Retry backoff | None | |
| 7–10 s | Attempt 2, success | 8, then 11 | 2 s |
| 10–15 s | Capture left open | None | |

**ATIF v2.** Updates with the same `response_id` belong to one attempt.
The second attempt contributes 11 input tokens. The two attempts together
account for **18 observed input tokens**. Sum consolidated attempt metrics
rather than the cumulative snapshots in the journal.

```bash
jq -c 'select(.type == "step" and .step.metrics.response_id)
  | .step | {id: .metrics.response_id, error: .error.code,
    input: .metrics.input_tokens, ms: .metrics.duration_ms,
    ttft: .metrics.time_to_first_token_ms,
    usage: .extensions["ai.fast-agent"].usage_status}' \
  03-stream-retry/timing/stream.atif.jsonl
```

Input totals already include cache reads and writes; output totals include
reasoning tokens. Adding those counts again overstates usage.

The inference durations are 2,000 and 3,000 ms. The final step's
`request_duration_ms` includes backoff, giving 10,000 ms. The session's
`capture_duration_ms` also includes the idle interval, giving 15,000 ms.
Both fields are fast-agent extensions. For overlapping tools or agents,
[elapsed time](https://fast-agent.ai/guides/atif/#compare-latency-and-elapsed-time) counts the overlap once.

**Idle timeout:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/03-stream-retry/timeout/retry.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/03-stream-retry/timeout/retry.atif.jsonl) · **Missing usage:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/03-stream-retry/unknown/retry.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/03-stream-retry/unknown/retry.atif.jsonl)

Look for `step.error.code: stream_idle`. In the first recording the
failed attempt reports 77 input tokens, so the total is 88. If the
first attempt supplied no usage, its input count is unknown. The 11 tokens
reported by the retry are a lower bound for the request. Check
`provider_usage_complete` before comparing session totals. Cancelling
during backoff leaves the failed attempt in the trace without starting a
second attempt.

**ATIF v1.8.** The exported step can include `extra.retry`, request timing
and `metrics.extra.raw_usage` for reported attempts. fast-agent also
preserves observed lower bounds where available. There is no live journal
of intermediate reports or separate first-token clock for each retry in
this export.

### Count model calls

**Cache warming:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/03-stream-retry/warming/warm.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/03-stream-retry/warming/warm.atif.jsonl)

- [Prompt-cache warming](https://fast-agent.ai/guides/cache_warming/) can incur usage while the user
  is idle. In v2, look for a `cache-warm` child trajectory. The call does
  not add a user turn.
- A provider can report usage for an empty completion. If fast-agent asks
  again, the first completion still contributes its reported usage.
- `model.replay`, `synthetic_final` and `structured_finalization` describe
  processing of existing results. Counting these extension records as
  inferences would inflate the total. The v1.8 exporter also excludes
  copied context and synthetic passthrough replies from inference counts.
  It cannot reconstruct a separate cache-warming call from the visible
  conversation alone.

## 4. Context compaction

**Committed:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/04-compaction/committed/summary.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/04-compaction/committed/summary.atif.jsonl) · **Archive failure:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/04-compaction/failed/summary.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/04-compaction/failed/summary.atif.jsonl)

In a six-message history, fast-agent summarizes the first four messages
and keeps the last two verbatim. The committed case runs without session
persistence. In the second case, persistence is enabled and the test
simulates an archive failure. fast-agent must archive the old history
before installing the new context. The summary call can succeed even if
the archive write fails.

| Evidence in v2 | Replacement committed | Archive failed |
| --- | --- | --- |
| Child trajectory with `parent_reason: compaction` | Present | Present |
| Summary call included in session usage | Once | Once |
| Parent system step with `compaction.boundary: replace` | Present | Absent |
| Context used on the next turn | Summary and retained messages | Original history |

Both children report 10 input tokens and 2 output tokens. The failed
case catches the archive error in the test harness. Both trajectories
can therefore say `completed`; only the parent boundary establishes
that fast-agent installed the summary.

Follow `step.compaction.compaction_trajectory_id` from the replacement to
the summary call. The fast-agent fields on `step.compaction` describe the
retention plan: `compacted_messages: 4`, `tail_messages: 2`. Indices such as
`retained_prompt_index` refer to the history **before** replacement. A
[resumed session](https://fast-agent.ai/guides/atif/#export-a-saved-session) may contain messages from
before recording started, so these indices cannot be used as step IDs.

`tokens_after_estimate` estimates the size of the replacement context.
Use the child's metrics for the cost of creating it. Check `strategy` before
interpreting the summary text: a [provider-native checkpoint](https://fast-agent.ai/guides/compaction/#openai-provider-native-checkpoints)
can contain opaque provider state rather than a readable handoff.

**ATIF v1.8.** The exporter reconstructs committed replacements from
archives, uses `extra.context_management` on the boundary and marks retained
steps with `is_copied_context`. It can embed the persisted summary call as
a subagent trajectory. A failed archive leaves no committed boundary from
which to reconstruct that call.

## 5. Interrupted tool batches

| CLI run | Files |
| --- | --- |
| Both probes complete | [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/05-interrupted-tools/complete/trajectory.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/05-interrupted-tools/complete/trajectory.atif.jsonl) / [v1.8](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/05-interrupted-tools/complete/trajectory.json) |
| Ctrl-C in the live terminal, then `/exit` | [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/05-interrupted-tools/cancelled/trajectory.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/05-interrupted-tools/cancelled/trajectory.atif.jsonl) / [v1.8](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/05-interrupted-tools/cancelled/trajectory.json) |
| `SIGKILL` after the first receipt | [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/05-interrupted-tools/killed/trajectory.atif-e.jsonl) |

The CLI uses a local HTTP endpoint that streams scripted model responses
and a real MCP server over stdio. The test waits for the first result
and the second probe’s local marker file before interrupting the CLI. In the two
interrupted runs the second probe blocks after writing its marker.

In the **cancelled** run, both v1.8 observations say
`**The user interrupted this tool call**`. In v2 the first action
retains `probe:first`. The second has no `end_time`. Look for
`action.interrupted` and `interrupted_tool_repair` in the extension records.

### Hard kill

The model requests two tools in one response. Both start. Tool A returns,
then the process is killed while fast-agent waits for B. Neither final
export is published. The v2 journal contains the two declarations, two
dispatches and A's result.

Inspect updates for native actions in the journal:

```bash
jq -c 'select(.type == "event" and .event.action)
  | .event.action | {action_id, start_time, end_time, errored,
                     has_output: has("output")}' \
  05-interrupted-tools/killed/trajectory.atif-e.jsonl
```

Match these updates by `action_id` to the declarations in
`event.step.actions[]`. A has an `end_time` and output. B has a
`start_time` only. Check the target system before retrying B if it could
have changed state. [Recovering the journal](https://fast-agent.ai/guides/atif/#recover-an-interrupted-recording)
cannot establish whether the remote operation finished.

| Outcome | Evidence |
| --- | --- |
| Rejected before execution | `action.rejected` extension, no dispatch |
| Tool returned an error | Native `errored: true`, `error.code: tool_error` |
| Local executor raised | Native `end_time`, `error.code: tool_exception`, no result |
| Caller cancelled a wait or lost the connection | `action.interrupted` if the recorder could still run; remote outcome unknown |

A graceful cancellation can require a synthetic tool result to repair
message history for the next turn. `interrupted_tool_repair` identifies
that operation separately from the original receipt.

**ATIF v1.8.** A completed export can associate results with calls and
include `extra.is_error` and tool timings. With a hard kill, a later export
can only recover what was saved before termination.

## 6. In-process subagents

**Built-in subagent:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/06-subagents/child/child.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/06-subagents/child/child.atif.jsonl) · **Failed named agent:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/06-subagents/failed/failed.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/06-subagents/failed/failed.atif.jsonl)

In the first recording, resolve `parent_trajectory_id`, `parent_step_id`
and `parent_action_id` on the child. The parent action returns `delegated`.
The child has its own input and inference in the same recording. Its
usage is included in the session total when reported.

In the second recording, the parent completes but its child has
`status: failed` and `step_count: 0`. The named worker failed to spawn.

**ATIF v1.8.** `subagent_trajectory_ref` can link a tool observation to a
recorded child. fast-agent can embed those children in `subagent_trajectories`.

## 7. Herdr workers

| Process | Files |
| --- | --- |
| Coordinator | [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/07-herdr/coordinator.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/07-herdr/coordinator.atif.jsonl) |
| Worker with inherited output path | [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/07-herdr/coordinator.children/b38d06cfdecd4163a347f76db0938660.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/07-herdr/coordinator.children/b38d06cfdecd4163a347f76db0938660.atif.jsonl) |
| Grandchild with explicit output path | [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/07-herdr/override.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/07-herdr/override.atif.jsonl) |

This test runs three fast-agent CLI processes with a simulated `hc`
terminal hierarchy. The test starts the processes directly rather than
calling `herdr_delegate`, so there is no `hc.launch` record in the coordinator.
Each process uses the local passthrough model. Inspect the session links:

```bash
jq -r 'select(.type == "session") | .session.extensions["ai.fast-agent"]
  | [input_filename, .run_id, .parent_run_id, .root_run_id] | @tsv' \
  07-herdr/*.atif.jsonl 07-herdr/coordinator.children/*.atif.jsonl
```

The worker's `parent_run_id` matches the coordinator's `run_id`. The
grandchild's `parent_run_id` matches the worker's `run_id`, even though
its output path is outside the worker's directory. All three share a
`root_run_id`. Sum each recording's usage once. The v1.8 exporter does
not assemble these independent recordings. For a delegation initiated
by a model, see [Herdr launches](https://fast-agent.ai/guides/atif/#link-a-worker-to-the-coordinator).

## 8. Code Mode

[journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/08-code-mode/nested/nested.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/08-code-mode/nested/nested.atif.jsonl)

The fixture submits one `exec_sandbox` action. The script calls
`search_tools` and then a local function. The authorization value in
the script is a test string. The nested dispatch records `[redacted]`.

**ATIF v2.** The outer call appears in `step.actions[]`. Each inner call
has an `action.dispatched` extension with `parent_action_id` pointing to
the outer action. Match its `action.received` by the inner `action_id`.
If an inner call starts a subagent, `action.child` links that dispatch to
`child_trajectory_id`. The native child points to the nearest declared
action, `exec_sandbox`.

**ATIF v1.8.** Inspect the outer result's
[`extra.ptc_calls`](https://fast-agent.ai/ref/export_command/#ptc-tool-call-metadata-in-atif)
for recorded inner calls. This metadata is available with the result;
the v2 journal can show a dispatch before the outer call completes.

## 9. MCP events, tasks and sampling

**Event:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/09-mcp-events/events/events.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/09-mcp-events/events/events.atif.jsonl) · **Task:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/09-mcp-events/tasks/tasks.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/09-mcp-events/tasks/tasks.atif.jsonl) · **Sampling:** [journal](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/09-mcp-events/sampling/sampling.atif-e.jsonl) / [v2](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/09-mcp-events/sampling/sampling.atif.jsonl)

These fixtures simulate MCP responses. The task trace shows a cancelled
task resuming under the same local handle, `task-1`. The sampling fixture
includes calls with and without a live parent action.

A subscription can finish after an event has been queued but before the
agent reads it. A typical v2 extension sequence is:

```text
mcp.subscription.polled
mcp.event.queued
mcp.subscription.completed
mcp.event.delivered
```

Match `subscription_id` and `event_id_hash` across the queue and delivery
records. A later poll can have no `action_id` because the originating
tool has returned. For [MCP tasks](https://fast-agent.ai/mcp/tasks/), use `handle` to
follow polling, resumption and delivery. For MCP sampling, `mcp.sampling`
identifies the child trajectory that performed the inference.

**ATIF v1.8.** Saved messages can contain delivered content. They do not
provide the separate [event queue](https://fast-agent.ai/mcp/events/) and delivery records
needed to measure how long that content waited.

## Reproduce locally

Download the bucket first. From its root, use a Linux checkout with
`uv`, a PTY and loopback networking. The tests start local servers and
processes; no API credentials are required.

```bash
git clone https://github.com/evalstate/fast-agent.git source
cd source
git checkout --detach a1d273db73bb8e26801c8c9979269d5d0d17b56e
uv run --frozen --python 3.15 python ../reproduce.py ../reproduced
```

[reproduce.py](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/reproduce.py)
lists the test ID for each recording, runs the CLI file read and copies
the generated files without rewriting them. Compare the behaviors above
rather than expecting byte-identical reruns. IDs, temporary paths, worker
names, timestamps and measured durations can change. `SHA256SUMS` applies
to the published snapshot only.
