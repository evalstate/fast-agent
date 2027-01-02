# Rewindable sessions and ATIF v2

**Assessment · 2027-01-01 · proposal, not a format change.** Investigated on the
0.12 working tree (base `48a613dee`, including the PTC store/forget changes)
with `atif==2.0.0`.

The [reviewed v9 plan](session-journal-v9.md) supersedes the initial design
below. In particular, it loads complete conversation roots by reference
instead of replaying sandbox deltas, and isolates v9 from the v8 store.

**Make rewind an append, not a deletion.** Record a stable state reference
immediately before each typed turn. Rewind selects that reference for one
agent and durably records the selection, even if the user exits without
sending another prompt. The next turn branches from there. No inverse for
`forget`, no parsing old Python, no rerunning tools.

Use **one set of runtime facts, two projections**:

- The private session answers **what can this agent continue from?** It needs
  exact messages, restorable sandbox state and local trust checks. Its active
  branch can change.
- The optional ATIF v2 recording answers **what actually ran?** It keeps
  displaced work, failures, child calls and spend. It should describe the
  same branch decision, not serve as a backup of the sandbox.

The session log should be authoritative for continuation. ATIF already has
an append-only wire format and a native branch operation. We need neither a
custom ATIF dialect nor a second execution engine.

## Reproduction: three incompatible answers today

I used an isolated session, real checked sandbox calls, checkpoint and
end-of-turn saves, the Live slash-command dispatcher, session export and a
fresh manager/hydrator. Model replies and usage were synthetic; no network.

1. **T1**: `await store("a", 1)`.
2. **T2**: persist a helper `twice`, `await forget("a")`, `await store("b", 2)`.
3. **`/history rewind 2`**: edit the second prompt, so the retained state
   should be **before** T2.
4. **T3**: send a replacement that only does `await store("c", 3)`.

| Observation | Current behavior | Proposed behavior |
| --- | --- | --- |
| Just after rewind | T1 in memory, but `b` and `twice` still present. Live event file grew by **0 bytes**. | T1, `a`, no `twice`; durable move and, if recording, an ATIF branch. |
| Saved `--format atif` before another save | T1, T2; only after an explicit save did it show T1. | T1 as soon as rewind succeeds. |
| Restart after T3 | T1, T3 with **`b`, `c`, `twice`**. | T1, T3 with **`a`, `c`**. |
| Live `--atif2` after T3 | Valid single linear trajectory T1, T2, T3. | Active T1, T3 plus displaced T2; charge all three. |

This is not a `forget()` bug. Overwrites, auto-retained results, helper
changes and any other state not recoverable from messages have the same
problem.

## Where the current format runs out

- [`session.json` v8](../../src/fast_agent/session/snapshot.py) is a strict
  latest snapshot: metadata, continuation, analysis and execution.
  `continuation.agents[name]` points at history and PTC store files and
  includes bindings, settings, subscriptions and tasks. There is no joint
  historical revision of these fields. `history_*_previous.json` is a save
  rotation, not a turn boundary or a paired PTC backup.
- [`Session.save_history`](../../src/fast_agent/session/session_manager.py)
  captures full history and the changed store, queues saves through
  `_SaveGate`, stages files, merges under the checkpoint lock and commit
  fence, replaces files, then publishes `session.json`. This handles ordinary
  errors, not an [atomic switch of all files](../../src/fast_agent/session/atomic_io.py)
  for a hard kill or an unlocked reader. `patch_snapshot` and `patch_unowned`
  have separate commit paths. Adding a JSONL write to the save hook alone
  would miss them and couldn't recover the reason for a history change.
- [Rewind](../../src/fast_agent/commands/handlers/history.py) trims to the
  preceding assistant/template boundary, calls `load_message_history` and
  prefills the prompt. That call [does not normally reset PTC](../../src/fast_agent/agents/mcp_agent.py).
  Compaction, poll folding and interrupted-call repair also rewrite history.
  Inferring rewind from a shortened list would corrupt those operations.
  [Save hooks](../../src/fast_agent/hooks/session_history.py) can run several
  times per turn and skip empty histories entirely.
- [Saved ATIF **v1.8**](../../src/fast_agent/session/trace_export_atif.py)
  reconstructs from saved messages, compaction archives, poll audits and
  child records. `trajectories/` holds stateless call records; `children/`
  holds separate sessions. Neither is the [live v2 recording](../docs/guides/atif.md).
  A capture can start after resume, run without persistence, or span a session
  switch. A session can outlive many recordings.

There is also write amplification. In a synthetic run with a 1 MiB stored
string, an unchanged checkpoint skipped the store. Changing one small integer
and appending a 4 KiB reply at each of 16 checkpoints staged **16,777,862
bytes** of store data (final store 1,048,617 bytes). History payloads totalled
569,352 bytes (final 66,897). These are logical bytes, not disk traffic or a
speed benchmark. An append-only sequence of full snapshots would **retain**
all that duplication.

## What should be shared?

Share **identity and transitions**, not the file or the timing of writes.
Give `turn.opened`, `action.finished`, `context.replaced` and `head.moved`
explicit producers. Pass their IDs through the runner and child contexts.
For example, a tool completion can immediately yield an ATIF action receipt;
its exact result and local effects belong to a private recovery commit. A
head move is different: publish it locally before announcing it to ATIF.

Making v2 the session database would require recording sensitive state even
with tracing off. Deriving v2 solely from session commits would lose attempts,
timing and intermediate observations that never became conversation state.
Keep the direct recorder at the execution boundaries. Don't add a generic
event bus or require both sinks to be enabled.

## Session proposal: one published log, per-agent heads

Keep the directory, ownership lease and a small strict **v9 `session.json`**
as the atomic publication point and listing index. Point it at immutable
commit batches, optional materialized checkpoints and private value/message
objects. Start with a versioned JSONL segment per batch, not a permanently
open shared file. The logical model doesn't depend on that choice.

Two references must not be conflated:

- **Published tip**: total commit order for this session. Each batch has a
  unique ID, monotonic sequence, previous tip, operation ID for retries,
  timestamp and typed records. Never move this cursor backwards.
- **Agent head**: the revision from which to build that agent's next
  conversation. Each new state revision references its **state parent**.
  A head move records the old and new revision, reason and selected turn.
  It advances the tip and changes the head, without creating an inverse delta.

```text
append order      record (simplified)                            coder head
1                 baseline                                        R0
2                 T1 opened at R0; messages, put a; close          R1
3                 T2 opened at R1; messages, forget a, put b,
                  verified helper registry changed; close         R2
4                 head_moved(from=R2, to=R1, selected=T2)          R1
5                 T3 opened at R1; messages, put c; close          R3
```

Batch 5 follows **4** in the audit log but R3 inherits **R1**, not R2.
Another agent's interleaved commits stay put. A checkpoint is a cache keyed
by revision, not a new cause of state. Resume loads the nearest checkpoint
**on the selected ancestry** and folds the remaining effects; blindly applying
the chronological suffix after R1 would resurrect T2.

The example groups each turn for clarity. A mid-turn checkpoint advances
the agent revision but keeps the same open turn and original base. Today's
[tool loop](../../src/fast_agent/agents/tool_runner.py) checkpoints on
`TOOL_USE`/`CONTINUE`, not necessarily after a result. If we promise recovery
of a completed tool, commit its receipt and effects together there, before
the next inference. Otherwise document the loss window. Retain uncommitted
deltas across failed saves; the next append, unlike a full snapshot, won't
implicitly repair a dropped batch.

### What to record and what to restore

| Scope | Records and rules |
| --- | --- |
| Conversation, per agent | Stable turn ID and pre-input base; message IDs and immutable rich payloads including required provider channels, tool pairs and attachments. Record explicit append, replace/compact, repair and reset operations. Rebuild previews, context estimates and prompt-visible inventories from the selected state. |
| Sandbox, same revision | Ordered puts with tagged value references, successful deletes, automatic retention/eviction, helper index, verified registry and binding changes. Restore the selected data and names together, then reconcile with currently available tools and policy. Do not roll back permissions. |
| Execution and accounting | Stable invocation, attempt and action IDs; observed usage, failures, child links, receipt watermarks and task lifecycle. Keep incurred usage separate from active-context usage. Never refund a retry, double-charge a shared prefix or reissue a side effect. |
| Session and live resources | Title, pin, active agent, model/settings choices, ownership, ACP/terminal identity, current subscriptions and external task state follow their own lifecycle, not the conversation head. Keep identifier high-water marks monotonic within a namespace. Invalidate stale provider continuations and transient handles; do not resurrect processes or media. |

Allocate turn identity **before** mutating input, even when session creation is
lazy. Follow [typed-turn grouping](../../src/fast_agent/history/turns.py):
consecutive prompts before a reply can be one turn; steering, tool results,
and later hc/MCP wakes don't each open a new rewind target. A typed turn can
span multiple model invocations and durable checkpoints. Turn numbers, message
offsets, timestamps and provider call IDs are not durable identities. Keep the
same in-memory semantics when saving is disabled, without creating files.

Record **resolved effects**, not requested Python operations. In
[`SandboxStore`](../../src/fast_agent/ptc/store.py) a write or successful
forget can survive a later exception in the cell; in the
[helper runtime](../../src/fast_agent/ptc/runtime.py) definition/removal
commits depend on success and usage observations can still change on failure.
Capture changes at those boundaries, including tool-output spooling outside
the cell. Batch them with the corresponding messages/result at a recovery
boundary. Preserve interrupted/unknown outcomes; never replay a call to fill a
gap. A whole, bounded helper registry reference on change is simpler than
replaying Python definitions.

Preserve the [helper verification boundary](../../src/fast_agent/session/ptc_checkpoint.py).
Today's MAC authenticates the functions document in workspace/directory/agent
scope, not arbitrary values or the transcript. Bind verified registry
references to the intended revision when introducing history. Verify before
activating, reserve verified names before binding tools, and verify/reseal
on fork. No import, inspector hint, ATIF record or unverified journal entry
may confer executable authority. Fail closed on unverifiable code.

### Commands must express intent

- **Rewind**: resolve a visible turn to its base, quiesce that agent, stage
  and validate restoration, publish the move, swap the live state, then
  prefill the original prompt. Success is durable even at turn one or with
  no replacement. On pre-publication failure keep the old state. If the live
  swap fails after publication, block further turns until rehydrated.
- **Compact**: commit a context replacement with source range, summary and
  retained references, preserving sandbox state and previous anchors.
  Summary attempts count even if replacement fails. Rewinding across it must
  restore the actual pre-turn context, not a summary of future work. A
  context compaction is not journal garbage collection.
- **Clear/load**: explicit reset/new baseline. A transcript import supplies
  messages, not executable state. Keep `clear last`, `fix` and poll folding
  as explicit message edits, not implicit full-turn rollbacks.
- **Fork/new**: fork from a pinned revision into an independent session with
  lineage and copied reachable objects; start with a baseline, not a live
  dependency on the source. Keep current resets for child tasks, watermarks,
  execution and terminal identity. New session starts empty. Neither moves
  the source head.

### Commit and retention contract

1. Preserve the existing lease, FIFO, drain/abort semantics and commit fence.
   Route *all* authoritative changes through one publication protocol,
   including synchronous metadata patches and maintenance writes. Carry the
   resolved session, agent and expected head generation through async work;
   fence late saves/results after a move, even if the same head is revisited.
2. Stage and sync immutable objects and the batch before publishing. Under
   the commit lock check the latest tip, preserve unrelated patches, reject
   stale state and deduplicate operation IDs. Atomically replace and sync
   the manifest and its directory. Only then advance caches. A crash leaves
   the old or new complete graph; unreachable staging files aren't commits.
   Readers pin one manifest generation. Validate paths, sizes, versions,
   references and ancestry; report corruption rather than mixing generations.
3. Keep checkpoints for bounded resume time and reuse unchanged value objects.
   Benchmark file count, sync latency and cold resume before packing segments
   or choosing a transactional database. A single JSONL tail is viable only
   with a committed byte boundary, writer fencing and torn-tail recovery.
4. **`forget` means absent from the current branch, not physical erasure.**
   Earlier revisions may restore it. The 64 MiB active store limit does not
   bound retained bytes. Set a per-session byte/age budget and expose the
   oldest restorable turn. Rebase at a verified checkpoint before pruning;
   retain objects needed by active heads, retained branches and pinned readers.
   Provide explicit purge semantics and explain that separate recordings,
   exports and independent forks are not deleted by rewind or forget.

## ATIF v2: use native branching, not synthetic steps

[`Capture`](../../src/fast_agent/trace/runtime.py) already produces live
events. [`Journal`](../../src/fast_agent/trace/writer.py) writes a fresh
`*.atif-e.jsonl`, flushes records (not a session durability barrier), then
validates, consolidates, verifies media and publishes `*.atif.jsonl` without
overwriting. Keep this path independent. At a successful head move append
one native event to the affected trajectory, **before** any replacement input:

```json
{
  "type": "event",
  "session_id": "S",
  "trajectory_id": "T",
  "event": {
    "event_id": "e-move",
    "timestamp": "2027-01-01T20:00:00Z",
    "branch": {"after_event_id": "e-last-retained", "reason": "rewind"}
  }
}
```

`after_event_id` is the last retained **branchable ATIF event** (step, action
or branch) earlier in this trajectory in this recording. Omit it to rewind
to the trajectory root. It is not the session revision, the first event of
the removed turn, a step number, metadata patch or extension. Let the writer
assign `seq`. Track this cursor per actual route at turn open;
`Capture.last_event_id` can refer to another scope or a patch, and
`input_event_id` is the prompt. Bind the command to the correct route even
outside `trace.invocation`; agent name alone is ambiguous.

### SDK findings

I inserted the native event into a **disposable copy** of the capture before
T3 and republished through `Journal` with fresh sequence numbers. Both wire
documents validated with zero findings. Default consolidation produced:

| View | Turns represented | Steps | Calls | Input / output tokens | Synthetic cost |
| --- | --- | ---: | ---: | ---: | ---: |
| Original trajectory, now active | T1 + T3 | 6 | 4 | 82 / 8 | $0.82 |
| Child, `parent_reason="rewind"` | T2 only | 3 | 2 | 41 / 4 | $0.41 |
| `session.final_metrics` | All work once | 9 | 6 | 123 / 12 | $1.23 |

The child points at the retained event and step 3, with
`parent_steps_excluded=true`. Do not add the prefix again. Root rewind with
no next input yielded a valid empty root and displaced child. Repeated moves
could produce siblings or nested branches; the total stayed fixed. A missing
target failed publication with `invalid-branch`.

**Validation alone missed two attribution problems:**

1. An explicit child linked by T2's `parent_action_id` followed T2 correctly.
   A synthetic compaction child linked only by trajectory stayed under the
   original root even though its replacement step moved. Giving it the actual
   spawning `parent_event_id` moved both together. Emit precise causal edges
   where available; retain `compaction_trajectory_id` on the replacement.
2. The standalone `ptc.helpers` extension kept its **original** trajectory ID
   while its native action `call2:0` moved. Resolve ownership from the
   consolidated action/step `event_ids` and run-scoped action identity. For
   [nested PTC calls](atif-canonical-plan.md), follow `action.dispatched` /
   `parent_action_id` to the native outer action; don't count receipts as new
   calls. No guessing by row order, generated suffix, status or provider ID.

A marker on `event.extensions` of the branch-only event was absent in the
simple consolidated case. A standalone `ai.fast-agent` extension survived.
For correlation not expressible natively, emit a small versioned link with
opaque turn/operation IDs, origin route, branch event and retained anchor.
Don't add store values, helper source, keys, MACs or private paths. Existing
prompts and tool payloads can already contain sensitive information.

**Gaps and failures:** when a target predates capture or is in another file,
never invent a cross-file pointer. Use a root move only if the whole observed
route is displaced; otherwise start a new segment with an explicit origin or
gap link. Treat session switches, resume and explicit fork as boundaries, not
rewinds. Never reopen a finished recording. Session publication and optional
trace output are not a distributed transaction: record a trace failure/gap,
never roll back a committed move or repeat a tool to repair telemetry.

Consumers should distinguish rewind branches from actual workers and summary
calls, and active-path context from all-work session metrics. Preserve unknown
usage as a lower bound and don't sum overlapping wall times. Keep saved v1.8
export on the selected lineage, including relevant archives and children;
don't union discarded histories. Use stable action identity rather than just
matching a child's provider call ID against surviving messages. Keep
[direct recording discovery](../../src/fast_agent/atif_store.py) restricted
to capture pairs, not session segments or post-hoc exports.

## Rollout

1. **First vertical slice:** stable turn bases, explicit head move and a
   projection shared by rewind and resume. Exercise it in memory and shadow
   the current saves with immutable revision references. Emit native ATIF
   branches from the same transition when recording. No per-key undo API.
2. **Opt-in v9:** import v4–8 as a verified baseline on explicit upgrade or
   fork. Old histories have no paired sandbox anchors; mark that floor and
   refuse an exact rewind across it rather than guessing. Keep legacy readers
   and writers on v8 until cutover. v8 forbids new fields; a shadow sidecar
   isn't authoritative and must be invalidated after a legacy write. Don't
   let an older writer silently mutate a v9 session.
3. **Cut over readers together:** hydration, latest-session selection,
   previews, CLI/Live/ACP and hc recovery, forks, subagent accounting, batch
   paths and export must read the same pinned projection. Treat fixed-name
   history files as derived compatibility exports only. Then optimize deltas,
   bound retention and remove redundant full-history saves.

**Release gate:** the T1/T2/T3 example must agree live, after immediate exit,
after restart and after fork. Add adversarial cases for failed cells,
unverified helpers, first/repeated rewind, compaction and wakes, interleaved
agents, cancellation and late saves, crash either side of publication,
pruned anchors and legacy imports. Exercise recording on/off independently of
persistence. Validate **and inspect** both ATIF files for branch membership,
child/extension attribution, media, no extra calls and conserved spend.
