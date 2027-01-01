# fast-agent ATIF v2 examples

[Recording reference](https://fast-agent.ai/guides/atif/) ·
[Examples bucket](https://huggingface.co/buckets/evalstate/atif-v2-demo) ·
[Reproduction script](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/reproduce.py)

Choose a **directory** to browse the files or a **walkthrough** to see what
to compare. For a first example, open `01-tool-truncation/cli/` and compare
the full tool result in v2 with the page saved in v1.8 from the same run.

| Directory | Walkthrough |
| --- | --- |
| [01-tool-truncation](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/01-tool-truncation) | [Full result, bounded page, structured output and hook edit](#1-tool-output-limits-and-file-paging) |
| [02-image-fitting](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/02-image-fitting) | [Staging, capability filtering, fitting and HTTP 413 recovery](#2-images-in-a-provider-request) |
| [03-stream-retry](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/03-stream-retry) | [Cumulative usage, backoff, idle timeout and unknown usage](#3-streaming-failures-and-usage) |
| [04-compaction](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/04-compaction) | [Summary generation with and without context replacement](#4-context-compaction) |
| [05-interrupted-tools](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/05-interrupted-tools) | [Completion, cancellation and a hard kill](#5-interrupted-tool-batches) |
| [06-subagents](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/06-subagents) | [Successful delegation and a failed spawn](#6-in-process-subagents) |
| [07-herdr](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/07-herdr) | [Session lineage across three CLI processes](#7-herdr-workers) |
| [08-code-mode](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/08-code-mode) | [Nested calls from one declared action](#8-code-mode) |
| [09-mcp-events](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/09-mcp-events) | [Queueing, delivery, task resumption and sampling](#9-mcp-events-tasks-and-sampling) |
| [10-capture-metadata](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/10-capture-metadata) | [Producer declaration and resolved system instructions](#10-direct-capture-and-first-request-instructions) |
| [11-tool-failures](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/11-tool-failures) | [Rejection, returned errors, executor exceptions and output policy](#11-rejected-calls-returned-errors-and-exceptions) |
| [12-attachments](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/12-attachments) | [Recoverable PNG and PDF attachments, request fitting, shared blobs and exclusion](#12-retained-attachments) |
| [13-repetition-guard](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/13-repetition-guard) | [Streaming recovery, a long cycle after fallback and exhausted replacements](#13-repetition-guard) |
| [14-canonical-actions](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/14-canonical-actions) | [Shell, task control, skill reads and nested MCP calls](#14-canonical-actions) |

## Download and verify

```bash
hf buckets sync hf://buckets/evalstate/atif-v2-demo ./atif-v2-demo
cd atif-v2-demo
sha256sum -c SHA256SUMS
```

Run the `jq` commands below from the downloaded directory. The recordings
are unmodified output from offline fixtures with synthetic inputs, local
processes, mock provider transports and simulated usage. Model names, token
counts, costs and timings are test data, not benchmark results.

All examples were recorded together with **fast-agent 0.11.6 development
source**. The numbers identify topics, not releases. Start with
[canonical actions](#14-canonical-actions) to compare different tool names
by the operation they represent.

## Generate and inspect locally

Run the commands below from the root of a matching fast-agent source checkout.
You need Linux with `uv`, a PTY and loopback networking. No provider credentials or hosted inference are
needed. `uv` may need to install dependencies.

```bash
umask 077
stage=$(mktemp -d)
uv run --frozen --python 3.15 python docs/atif-v2-demo/reproduce.py "$stage/recordings"
cd "$stage/recordings"
sha256sum -c SHA256SUMS
```

The same `jq` commands work here. Each consolidated
`*.atif.jsonl` has a sibling `*.atif-e.jsonl` journal. Match `step.event_ids`
to `event.event_id` to inspect updates. The hard-killed process left only
its journal; the generator does not recover or fill in missing files.
Where `trajectory.json` exists, it is a v1.8 export **from the same execution**
as the v2 files. See the paired CLI examples in groups 1 and 5, and the
paired Code Mode failure exports in group 11.

The generator runs the listed fixtures with an empty home and an allowlisted
environment, copies the trace bytes as written, and includes only blobs
referenced in those files. It validates their relative paths, byte lengths
and SHA-256 digests. The collection contains 50 journals,
49 consolidated files, five v1.8 exports, 15 blobs and seven byte-for-byte
copies in `12-attachments/previews/`. Compare behavior rather than expecting
byte-identical reruns: IDs, timestamps and measured durations can change.

The comparisons describe fast-agent's exporter. Other v1.8 writers can
store additional facts in `extra`. In v2, fast-agent adds fields under
`extensions["ai.fast-agent"]` and writes separate
[extension records](https://fast-agent.ai/guides/atif/#fast-agent-extensions-in-atif-v2) for events
such as `model.input_transform`.

## 1. Tool output limits and file paging

**CLI comparison:** `01-tool-truncation/cli/`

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

**Small file fixture:** `01-tool-truncation/page/run.atif.jsonl`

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

**Structured result:** `01-tool-truncation/text/run.atif.jsonl` · **Hook edit:** `01-tool-truncation/hook/edited.atif.jsonl`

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
a v1.8 export without the v2 sibling blob layout. In newer v2 recordings, retained media
parts have a canonical, trace-relative `source.uri` under `blobs/sha256/`,
plus `source.digest` and `source.size_bytes`. A digest-only observation or
preparation decision has no file to copy. Text and structured receipts
remain in the trace; this is not a general-purpose object store for large
results.

If the recorder withholds content, check `modified_fields` on the owning
step or action. For example, a returned tool error can have
`modified_fields.output` even though the agent received the error text.
Since 0.11.2, the recorder includes returned errors by default. Use
[`--atif2-exclude-tool-errors`](https://fast-agent.ai/guides/atif/#diagnose-a-failed-tool)
to omit them. The v1.8 exporter can include error text present in the saved
result. Before sharing, review each file independently: a model input
limit does not redact the original receipt.

## 2. Images in a provider request

**Staged media:** `02-image-fitting/staged/staged.atif.jsonl` · **Unsupported content:** `02-image-fitting/capability/run.atif.jsonl`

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

**ATIF v2.** `tool_media` lists staged items in order. For the inline items, compare
the byte counts and SHA-256 digests. This fixture injects synthetic blocks
without calling the attachment tool, so its descriptors are digest-only.
A [captured binary `attach_media` call](#12-retained-attachments) instead retains the prepared bytes at
`media[].source.uri` with `retention: blob`. Repeated attachments can share
one file. A transform descriptor alone does not retain another copy.
`call_ids` identifies the batch;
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

`02-image-fitting/budget/budget.atif.jsonl`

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

### Follow duplicate image occurrences across a retry

In `02-image-fitting/duplicate-retry/duplicate-413.atif.jsonl`, the user
supplies the same generated 96 × 48 PNG three times. Three distinct
`occurrence_id`s point to one original blob (`origin: user`,
`retention: blob`). The first prepared attempt resizes all three to
64 × 32. After HTTP 413, the second omits slots 0 and 1 and retains the
same resized image for slot 2, now at wire slot 0. Both attempts have
`phase: prepared` and `occurrence_coverage: complete`. Join decisions
to the content by `occurrence_id`, not the digest shared by the copies.
The resized representation is digest-only; it was not bundled as a blob.

```bash
trace=02-image-fitting/duplicate-retry/duplicate-413.atif.jsonl
jq -r 'select(.type == "step" and .step.source == "user")
  | .step.content[] | select(.type == "image")
  | [.extensions["ai.fast-agent"].occurrence_id, .source.uri] | @tsv' "$trace"
jq -c 'select(.type == "extension") | .extension.data
  | select(.stage == "provider")
  | {attempt, phase, trigger, decisions: [.decisions[]
      | {slot, wire_slot, occurrence_id, action}]}' "$trace"
```

Expect three rows with the same `source.uri` in the first command, and
decisions `resized, resized, resized` then `omitted, omitted, resized`
in the second. A prepared attempt is not evidence of provider acceptance.

### Retry after HTTP 413

`02-image-fitting/retry/retry.atif.jsonl`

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

**Simulated clock:** `03-stream-retry/timing/stream.atif.jsonl`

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

**Idle timeout:** `03-stream-retry/timeout/retry.atif.jsonl` · **Missing usage:** `03-stream-retry/unknown/retry.atif.jsonl`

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

**Cache warming:** `03-stream-retry/warming/warm.atif.jsonl`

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

**Committed:** `04-compaction/committed/summary.atif.jsonl` · **Archive failure:** `04-compaction/failed/summary.atif.jsonl`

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
[resumed session](https://fast-agent.ai/guides/agent-traces/#export-a-saved-session) may contain messages from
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
| Both probes complete | `05-interrupted-tools/complete/trajectory.atif.jsonl` and its journal |
| Ctrl-C in the live terminal, then `/exit` | `05-interrupted-tools/cancelled/trajectory.atif.jsonl` and its journal |
| `SIGKILL` after the first receipt | `05-interrupted-tools/killed/trajectory.atif-e.jsonl` |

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
dispatches, their MCP server and tool names, and A's result.

Inspect updates for native actions in the journal:

```bash
jq -c 'select(.type == "event" and .event.action)
  | .event.action | {action_id, start_time, end_time, route: .canonical.mcp, errored,
                     has_output: has("output")}' \
  05-interrupted-tools/killed/trajectory.atif-e.jsonl
```

Match these updates by `action_id` to the declarations in
`event.step.actions[]`. A has an `end_time` and output. B has a
`start_time` and a route but no result. Check the target system before retrying B if it could
have changed state. [Recovering the journal](https://fast-agent.ai/guides/atif/#recover-an-interrupted-recording)
cannot establish whether the remote operation finished.

| Outcome | Evidence |
| --- | --- |
| Rejected before execution | `dispatch_status: "rejected"` on the native action, no dispatch |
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

**Built-in subagent:** `06-subagents/child/child.atif.jsonl` · **Failed named agent:** `06-subagents/failed/failed.atif.jsonl`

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
| Coordinator | `07-herdr/coordinator.atif.jsonl` and its journal |
| Worker with inherited output path | `07-herdr/coordinator.children/*.atif.jsonl` and its journal |
| Grandchild with explicit output path | `07-herdr/override.atif.jsonl` and its journal |

This test runs three fast-agent CLI processes with a simulated `hc`
terminal hierarchy. The test starts the processes directly rather than
calling `herdr_delegate`, so the coordinator has no launch action.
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

`08-code-mode/nested/nested.atif.jsonl`

The fixture submits one `exec_sandbox` action. The script calls
`search_tools` and then a local function. The authorization value in
the script is a test string. The nested dispatch records `[redacted]`.

**ATIF v2.** The outer call appears in `step.actions[]`. Each inner call
has an `action.dispatched` extension with `parent_action_id` pointing to
the outer action. Match its `action.received` by the inner `action_id`.
For an inner subagent launch, look for `canonical.subagent.trajectory_id`
in the matching `action.canonical` extension. `action.child` only supplies
links that do not fit there, such as additional children of one dispatch.

**ATIF v1.8.** Inspect the outer result's
[`extra.ptc_calls`](https://fast-agent.ai/ref/export_command/#ptc-tool-call-metadata-in-atif)
for recorded inner calls. This metadata is available with the result;
the v2 journal can show a dispatch before the outer call completes.

## 9. MCP events, tasks and sampling

**Event:** `09-mcp-events/events/events.atif.jsonl` · **Task:** `09-mcp-events/tasks/tasks.atif.jsonl` · **Sampling:** `09-mcp-events/sampling/sampling.atif.jsonl`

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

## 10. Direct capture and first-request instructions

The `instructions` fixture resolves `Workspace: {{workspaceRoot}}` to
`Workspace: demo-fixture` before the first request. A second turn uses
replacement instructions but does not overwrite the trajectory's initial
`agent.system_instructions`. The journal contains the resolved value before
consolidation. This is the instruction snapshot, not a history of all
instruction changes.

```bash
jq -c 'select(.type == "session") | .session.extensions["ai.fast-agent"]
   | {version, media_version, producer}' \
   10-capture-metadata/instructions/instructions.atif.jsonl
jq -r 'select(.event.trajectory.agent.system_instructions)
   | .event.trajectory.agent.system_instructions' \
   10-capture-metadata/instructions/instructions.atif-e.jsonl
```

The commands return (one line each):

```text
{"version":1,"media_version":1,"producer":{"name":"fast-agent","version":"0.11.6","capture_mode":"direct","event_producer":true}}
Workspace: demo-fixture
```

The producer is a declaration by the live event writer, not a standard
ATIF field, authentication, or a claim that the run is complete. The
`SIGKILL` journal includes it even though the run never finished.
A `native_logs` adapter or major-version ATIF converter does not create a direct recording. Older direct captures can
lack the declaration. The [recording reference](https://fast-agent.ai/guides/atif/#fast-agent-extensions-in-atif-v2)
describes the extension namespace.

To see a subsequent session update keep the same producer while marking
usage as incomplete, inspect the recovered stream in group 13:

```bash
jq -c 'select(.event.session) | .event.session.extensions["ai.fast-agent"]
   | {producer, token_totals}' 13-repetition-guard/stream/recovered.atif-e.jsonl
```

The first patch has no `token_totals`; later patches report
`observed_lower_bounds`. Both formats may include resolved workspace
paths or other private instructions from real runs. This collection can
contain temporary fixture paths, not paths from a user's configuration.

## 11. Rejected calls, returned errors and exceptions

The same policy can hide two different kinds of output. A rejected action
was never started; a returned error belongs to a tool that was dispatched.

| Case | V2 code | Execution started? | Default output | Excluded output |
| --- | --- | --- | --- | --- |
| `rejected-*`: unavailable `absent` | `tool_unavailable` | No | Model-facing rejection | Policy omission marker |
| `rejected-*`: review denied `RESTRICTED` | `tool_review_denied` | No | Model-facing rejection | Policy omission marker |
| `returned-*`: native `exec_sandbox` and nested `lookup` | `tool_error` | Yes | Each returned diagnostic | Policy omission marker on both |
| `exception`: raised executor | `tool_exception` | Yes | None (no receipt) | Nothing to omit |

Inspect consolidated native actions and programmatic receipts without
dumping error text:

```bash
jq -c '
  def native: select(.type == "step") | .step.actions[]?;
  def nested: select(.type == "extension") | .extension.data
    | select(.kind == "action.received");
  (native, nested)
  | {file: input_filename, scope: (if .kind then "nested" else "native" end),
     code: .error.code,
     output_parts: (.output // [] | length),
     redactions: (.modified_fields.output.redactions // [])}
' 11-tool-failures/*/*.atif.jsonl
```

The default returned-error example records one text part each for the outer
action and nested receipt. The excluded example records zero for both and
marks each output `{"strategy":"omitted","reason":"policy"}`. The exception
has zero parts and **no** omission marker: the executor produced no result.
A rejection has no execution `start_time`, even if the consolidated action
has a derived `end_time`. In the journal, join `event.action` to the
declaration by `action_id`. Its `extensions["ai.fast-agent"]` gives the
rejection reason; no separate rejection record is needed. Match nested
receipts to `action.dispatched` by their own `action_id`.

Both `returned-*` directories contain a v1.8 export of saved messages
from the same respective run, written without re-executing the tool:

```bash
jq -r '.steps[].observation.results[]? | .content
  | contains("old moved; use new-name")' 11-tool-failures/returned-*/trajectory.json
```

Both print `true`. The v2 omission policy changes what the recorder writes,
not what the model sees or what v1.8 can export later. Even when using the
[CLI opt-out](https://fast-agent.ai/guides/atif/#diagnose-a-failed-tool), review
subsequent model messages, the journal and the media before sharing.

## 12. Retained attachments

These eight offline examples call `attach_media` with generated files.
The **prepared attachment** is what the tool stages, after any conversion
and before provider fitting. Its `source.uri` is relative to the recording,
not the original working directory. Keep the sibling `blobs/` tree when
copying a case. Each case has both a journal and a consolidated trace.

[Browse the seven retained files](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/12-attachments/previews)
or open `12-attachments/previews/` locally. These are exact copies, not thumbnails or
additional evidence. The two boards below show the staged PNGs **before**
provider fitting.

| Unchanged request | Resized request |
| --- | --- |
| ![48 by 48 board](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/12-attachments/previews/unchanged.png) | ![128 by 128 board](https://huggingface.co/buckets/evalstate/atif-v2-demo/resolve/12-attachments/previews/resized.png) |

`source.filename` is the original basename, not the display label, the
blob's location or a guarantee of its format. Follow `source.uri` for
the bytes and use `source.media_type` when choosing an extension. Never
use a filename supplied by a trace as an output path.

| Case | What the trace and files show |
| --- | --- |
| `unchanged/board.atif.jsonl` | The 48 × 48 PNG in the blob matches the image serialized by the mock SDK transport. |
| `resized/board.atif.jsonl` | The blob is the 128 × 128 PNG. The request uses a 64 × 64 variant, described but not saved separately. |
| `png-resave/attachment.atif.jsonl` | Re-saving strips a PNG comment. The pixels match, but the original digest differs. |
| `bmp-to-png/attachment.atif.jsonl` | `source.filename` is `picture #1.bmp`, but the retained file is `image/png`. |
| `document/document.atif.jsonl` | The retained bytes are a one-page PDF. |
| `parallel/parallel.atif.jsonl` | `first.png` and `second.png` have distinct action and occurrence IDs but share one blob. |
| `nested/nested.atif.jsonl` | Two Code Mode calls share one blob. Their `action_id` values identify the nested receipts, not the outer script. |
| `excluded/nested.atif.jsonl` | The script raises after both calls. With tool-error exclusion enabled, `reason` is `excluded_tool_error`, `media` is empty and there is no blob. |

From the parent of `12-attachments/`, compare the two boards:

```bash
for case in unchanged resized; do
  jq -c '
    select(.type == "extension" and .extension.namespace == "ai.fast-agent")
    | .extension.data
    | if .kind == "tool_media" then
        .media[] | {occurrence_id, retention, source}
      elif .kind == "model.input_transform" and .stage == "provider" then
        .decisions[] | {occurrence_id, action, output_width, output_height, output_sha256}
      else empty end
  ' "12-attachments/$case/board.atif.jsonl"
done
```

Match the two rows by `occurrence_id` within each run. Compare the hex
part of `source.digest` with `output_sha256`. The fixture checks the latter
against the actual serialized request at a mock HTTP endpoint. It does not
establish delivery to a live provider.

To inspect the retained board after verifying the collection checksums:

```bash
file 12-attachments/resized/blobs/sha256/*/*
sha256sum 12-attachments/resized/blobs/sha256/*/* 12-attachments/previews/resized.png
```

Both hashes match the blob filename. With a development build of
`atif-scan` that supports `--extract`, try the converted BMP:

```bash
atif-scan verify-media 12-attachments/bmp-to-png/attachment.atif.jsonl --extract ./converted
file converted/*.png
```

Use a new directory. The result is `<sha256>.png`, not `picture #1.bmp`.
A digest without a URI, as in the older staging example, cannot be used
to reconstruct missing bytes.
Excluding an error does not redact unrelated messages: the script itself
and later model text may still describe the failure.

## 13. Repetition guard

The mock Chat provider produces exact reasoning loops. Compare the
`repetition_guard` object on each agent step with the separate
`repetition.dispatch`, `repetition.cleanup` and `repetition.terminated`
records. The latter are diagnostics, not extra calls.

```bash
jq -r 'select(.type == "step" and .step.source == "agent") | .step |
  .extensions["ai.fast-agent"] as $ext | $ext.repetition_guard as $g |
  [$g.attempt, $g.generation, $g.cause, $g.hint_index, $g.discarded,
   $g.period, $g.window, $g.offset, $ext.usage_status] | @tsv' \
  13-repetition-guard/long-cycle/fallback.atif.jsonl
```

| Recording under `13-repetition-guard/` | What to look for |
| --- | --- |
| `long-cycle/fallback.atif.jsonl` | An empty stream leads to a non-streaming fallback. Attempt 2 is still generation 1. The guard rejects a 256-character cycle across 32,768 characters. `output_complete: true` means the full response was received, not accepted. Attempt 3 succeeds. |
| `stream/recovered.atif.jsonl` | Three interrupted streams repeat an eight-character pattern across 4,096 characters. Usage is partial, unknown, unknown, then reported on success. The first replacement is unchanged; the next two use different hints. |
| `exhausted/exhausted.atif.jsonl` | Four discarded generations, no accepted answer. The `repetition.terminated` record reports `repetition_exhausted`. |

Each recording has a matching `*.atif-e.jsonl` journal. In these exact-loop
examples, a discarded step has `error.code: repetition` and `discarded: true`,
but no discarded text or actions. The replacement links back to the rejected
`metrics.response_id` through `last_rejected_id`. Counts are in Unicode code
points, not tokens.

A reasoning-only output limit is different: the native stop is `max_tokens`,
not a repetition error. With the default
[reasoning exhaustion recovery](../docs/ref/config_file.md#reasoning-exhaustion-recovery),
a replacement, if sent, has `cause: reasoning_exhaustion`; otherwise a guarded
stream records a `length_recovery_skip` reason.

## 14. Canonical actions

Compare the raw call with its [standard operation](https://atif.harborframework.com/spec/v2.0/references/canonical-actions).
In the freeform shell example, `terminal` accepts a string with a working
directory and timeout directive. The managed shell fixture reports exit code
**7** even though its simulated stdout mentions 0.

```bash
jq -c 'select(.type == "step") | .step.actions[]? |
  {name, arguments, canonical}' 14-canonical-actions/shell/shell.atif.jsonl
```

| Fixture | Tool or operation | `canonical.type` | What to inspect |
| --- | --- | --- | --- |
| `files/` | `read_text_file` | `file_read` | A ranged read of `SKILL.md` is not evidence of skill activation. |
| `files/` | `write_text_file`, `edit_file` | `file_write` | Create versus edit when known. |
| `patch/` | `apply_patch` | `multi`, `file_delete` | The first patch has ordered `file_move`, `file_delete` and `file_write` effects, not additional calls. |
| `shell/`, `process/` | `terminal`, `exec` | `shell_command` | The actual command, working directory, timeout and observed exit code or process handle. |
| `process/` | `process` | `task_list`, `task_status`, `task_stop` | Follow the task ID from launch through status checks and a stop request. |
| `skills/` | `read_skill` | `skill_activate`, `skill_reference` | The registered manifest versus another file in the bundle. Denied or undecodable reads have no mapping. |
| `code-mode/` | `exec_sandbox` | `script_exec` | Outer Python script. |
| `code-mode/` | `search_tools`, `svc__read_file` | `resource_discovery`, `mcp_tool` | Inner calls. The name `read_file` alone does not prove a filesystem read. |

```bash
jq -c 'select(.type == "extension") | .extension.data |
  select(.kind == "action.canonical") | {action_id, canonical}' \
  14-canonical-actions/code-mode/script.atif.jsonl
```

Match the inner IDs to `action.dispatched` and `action.received`. Canonical
updates describe an existing call, not another execution. Compare the native
MCP calls in [group 5](#5-interrupted-tool-batches) and the subagent links
in [group 6](#6-in-process-subagents).
