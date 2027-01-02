# Session journal v9: keeping and navigating branches

**J5 · 2027-01-02.** v9 is now the default for local POSIX sessions.
[Interactive guide: what survives a restart?](session-journal-v9.html) ·
[Use, migrate and maintain sessions](../docs/guides/sessions.md) ·
[Release decision and budgets](#j5-release-decision-and-budgets) ·
[Try the isolated journal](#j4-using-the-isolated-journal) ·
[Optional segment packs and measurements](#optional-immutable-segment-packs) ·
[Evidence and current v8 behavior](session-event-log.md) ·
[ATIF v2 recording](../docs/guides/atif.md)

## 1. Decision

Keep an append-only journal of decisions and an immutable, complete
conversation state **by reference** at each revision. One publication order
per session, one revision tree per agent, and a set of branches into each
tree. **Rewind opens an alternative at a turn boundary. Switch selects an
existing tip. Neither erases work or calls a model.** A session fork is
still an independent copy.

The private journal owns continuation. The optional ATIF v2 recorder shares
causal IDs and observes the same decisions, but owns evidence of execution,
including work that never committed. Neither needs the other to run.

The release is local and single-writer. No merge,
distributed transactions, arbitrary time travel inside a tool batch, hidden
re-execution or global rollback of other agents, files, git, MCP servers,
jobs or spend. No requirement to record private reasoning for this feature.

## 2. What the user gets

`coder` starts on **main** (`b1`). In turn A it stores `a`. In B it forgets
`a`, stores `b` and defines `twice`. `/history rewind 2` opens **b2**
immediately before B and prefills B's prompt for editing. The user sends C,
which stores `c`. The revision tree now looks like this:

```text
R0 ─── R1  A   {a}
       ├── R2  B   {b}, twice    b1  main
       └── R3  C   {a,c}         b2  selected
```

| Published operation | b1 tip | b2 tip | Selected | Visible history | Executed calls¹ |
| --- | --- | --- | --- | --- | ---: |
| A, then B | R2 | — | b1 | A B | 2 |
| Rewind before B, even if we exit here | R2 | R1 | b2 | A | 2 |
| Send C | R2 | R3 | b2 | A C | 3 |
| Switch to b1 | R2 | R3 | b1 | A B | 3 |
| Send D | R4 (parent R2) | R3 | b1 | A B D | 4 |
| Switch to b2 | R4 | R3 | b2 | A C | 4 |

¹ One model call per letter for illustration. Tool calls and helper usage
are not extra model calls. Navigating back to b1 restores `twice` only
after verification; it does **not** run B again.

**Proposed command contract.** The J4 prototype implements the local
subset described [below](#j4-using-the-isolated-journal), not the full UI.

| Command | Result |
| --- | --- |
| `/history branches` | List this agent's branches, selected marker, stable ID, optional label, split point, last activity and whether restorable. |
| `/history branch show b1` | Preview the common prefix and differing turns at pinned revisions; report key/helper counts and outstanding external work. No checkout, helper activation, tool refresh or mutation. |
| `/history branch switch b1` | Select b1's current tip, durably. Next input extends b1. Switching to the already selected tip is a no-op. |
| `/history rewind N` | Resolve the Nth typed turn on the selected path. Create **and select** a new branch at its pre-turn base in one commit. Keep the old tip. No extra branch on retry. |
| `/history branch from b1:2` | Later: start a new branch **after** typed turn 2 on b1 without first switching. Only stable boundaries are eligible. |
| `/session fork` | Independent session, initially with the selected path of each agent as a baseline; source deletion cannot break it. |

Use the existing history review/picker surfaces: preview first, explicitly
confirm a switch, and show `coder · b2` whenever alternatives exist. Separate
the new branch picker from the session picker. No transcript text in labels
by default. Never silently overwrite an unsent draft; cancel or confirm its
replacement. The editor buffer is not a journaled user message. Show what
moves (context, sandbox) and what does not (workspace, tasks, cost).

A picker carries `(session instance, agent, selected branch, selected tip,
generation, target branch, target revision)`. Resolve numbers once when building it;
reject stale selection and refresh rather than interpreting the same number
on another path. Address exact IDs, not display names or ambiguous prefixes.
An empty selected branch with a populated sibling is **not** an empty
session. Base `is_empty`, listing and pruning on all branches, pending work
and child records, not just the active transcript or a creation record.
After an accidental rewind offer **Return to b1**. Reuse an untouched,
unlabelled alternative for an identical source/base/turn only if it has no
work, pending mail or other references. Cancelling the draft alone does
not silently move the selection.

## 3. Three independent coordinates

| Coordinate | Meaning | Rule |
| --- | --- | --- |
| `seq`, `commit_id`, `prev` | Publication order within one session instance | One monotonically increasing sequence. A batch follows the last published batch even on switch. `prev` links immutable batches. |
| `revision_id`, `parent` | Contents of one agent's conversation | A revision belongs to exactly one agent and has one earlier state parent or is an explicit baseline. Shared prefixes are immutable. |
| `branch_id`, `tip`, `selected`, `generation` | Where new work goes | A branch has an immutable fork point and an advancing tip. Selection changes without moving the old tip. Increment the agent generation on navigation/reset, even on A → B → A. |

IDs are opaque and scoped by a new session-instance ID, not the directory
name alone (ACP IDs can be reused). Use stable IDs for turns, messages,
invocations, attempts, actions and operations, allocated **before** effects.
The displayed `b1`, `b2` are agent-local handles minted at publication,
never recycled. No reliance on provider call IDs, serialised text, timestamps,
array positions, generated ATIF child IDs or current working directory.

**Replay control, load conversation.** Fold control records in publication
order to derive refs, global facts and accounting. Read the selected
revision's complete state root directly. Its parent determines ancestry,
not a list of mutations required to reconstruct the sandbox. This refines
the earlier delta proposal: losing an optional save must not make every
later save depend on a missing parent. Changes remain append-only; the
journal records *which* root was committed and *why*.

```text
revision = {agent, parent, turn, boundary, root: Ref}
root     = {ordered_message_chunks, typed_turn_index, context_and_archives,
            ordered_store_entries, auto_retention_order, helper_index,
            registry_status_and_ref, binding_intent, pending_requests}
Ref      = {object_id, kind, version, length, digest}
```

A root can share every message chunk and all but one value with its parent.
Start with bounded chunks plus a complete index of references; measure index
growth before adding persistent tree indexes. Use immutable packed values
(e.g. [`_Value`](../../src/fast_agent/ptc/store.py)) to reuse unchanged
payloads, not a mutable object's identity as proof of equality. Freeze new
message payloads; a helper-index change matters even if value bytes match.
The typed turn index maps IDs to input, original base and stable end; refer
to the containing revision implicitly, not via a circular content digest.

```text
             Turn / command owner (explicit session and agent)
                       │                         │
            resolved changes + IDs       attempts / receipts, same IDs
                       ▼                         ▼
              Session.commit                trace.Capture (optional)
                       │                         ▲
          publish once │── committed navigation ─┘
                       ▼
             manifest + immutable batches
               ├─ control fold → refs, ledger, settings, task links
               └─ selected root → messages, PTC, effective context
                                      │
                        preview / hydrate / fork / saved export
```

The projections are pure. Installing an agent is a separate operation.
Inspecting history cannot acquire an owner, execute code, or reconnect a
server. Disabled persistence uses the same transitions in memory with a
bounded window and no disk side effects. A stateless invocation is not
silently made resumable.

## 4. Proposed storage and record contract

Keep directory identity, the [owner lease and checkpoint lock](../../src/fast_agent/session/locking.py)
and a single **`session.json` publication point**. Start with immutable JSONL
segments per commit, not an ever-growing open file. This avoids torn-tail
repair and fits existing file staging and directory forks. Measure file-count
and sync costs before choosing packing or a transactional database. No second
writer, full snapshot per event or mandatory event bus.

```text
<session>/
  session.json                 strict v9 manifest; the only replaceable authority
  journal/<commit_id>.jsonl    one ordered, immutable batch per publication
  objects/<object_id>          private typed messages, values, registries, media
  baselines/<id>               authoritative retained control roots (later GC)
  checkpoint                   optional, disposable control cache (J2)
  children/  trajectories/     independent child sessions / stateless records
```

- **Manifest:** schema 9, session and instance IDs, UTC timestamps, current
  `{seq, commit_id, digest}`, retained root, optional checkpoint refs, bounded
  listing fields (title, active agent, selected branch/tip per agent, status,
  resumability, pin). The tip determines truth. Rebuild or verify derived
  fields; never accept separately edited heads. No unbounded event arrays.
- **Batch:** strict versioned header `{v, instance, seq, commit_id, prev,
  prev_digest, operation_id, request_digest, at, count}` and exactly `count`
  records. Link exact serialized bytes back to genesis or the authoritative
  retained baseline. Digest every referenced root and object. One batch may
  combine a receipt, state effects and cursor update. No user strings in
  paths. Reject unknown state-changing kinds/versions, cycles, foreign refs,
  invalid parent/owner pairs or malformed lengths before installation.
- **Objects:** immutable, private, session-local; reuse unchanged references.
  Preserve exact rich message channels and tagged PTC types. Avoid a shared
  global object pool or plaintext-value hashes as public identifiers.
  Digests detect corruption relative to the manifest, not malicious rewrites
  of an entire directory or rollback to an older valid manifest. They never
  authorize helpers. Optional caches bind source digest and projector version
  and must be safe to delete; an authoritative baseline is **not** a cache.

Illustrative navigation batch after B (readable IDs; digest values elided):

```jsonl
{"v":1,"instance":"S","seq":4,"commit_id":"J4","prev":"J3","prev_digest":"…","operation_id":"O4","request_digest":"…","at":"2027-01-01T20:00:00Z","count":2}
{"kind":"branch.created","agent":"coder","branch":"b2","source":"b1","base":"R1","turn":"B","boundary":"before"}
{"kind":"branch.selected","agent":"coder","from":"b1","from_rev":"R2","to":"b2","to_rev":"R1","generation":2,"reason":"rewind"}
```

`J5` for C has `prev=J4`; its state revision `R3` has `parent=R1`. A later
switch to b1 needs only `branch.selected`, not a copy of R2. Both rows of
J4 are visible or neither is. A branch can exist without a new turn.

### Record families and owners

| Family | Owner and minimum semantics |
| --- | --- |
| `session.started`, `baseline.imported`, `agent.initialized` | Manager: workspace scope, lineage, initial template/context and safe state, branch and restore floor. Initial session can be acquired lazily; carry pre-input state and IDs until then. |
| `turn.opened`, `turn.closed` | Turn owner: typed turn ID, original base revision, input message refs, outcome, last stable revision. Include failed/cancelled turns. A recovery checkpoint is not a new typed turn. |
| `revision.committed` | Conversation writer: expected branch, parent, new revision, complete root ref, cause and open-turn identity if any. Atomically advances only that tip. Explicit context replacement, repair and reset, not inference from list length. |
| `branch.created`, `branch.selected` | Navigation: verified fork point, old/new branch and tip, next generation and reason. No content mutation or charge. |
| `attempt.observed`, `action.pending`, `action.received`, `child.linked` | Runner: stable execution identity, originating branch/turn, outcome, usage or unknown, dispatch/receipt and causality. Correct incomplete observations by ID, never by summing repeated snapshots. |
| `inbox.parked`, `inbox.consumed`, `inbox.dismissed` | Wake coordinator: stable delivery ID, scope, originating revision/action, private payload ref and disposition. |
| `settings.changed`, `task.updated`, `receipt.advanced`, `execution.changed` | Session owner: typed patches for non-rewindable state. Preserve title, pin, model/shell choices, current permissions, subscriptions, task and output handle allocation, terminal/ACP binding, usage and child watermarks. |

### Typed turns survive context replacement

Apply [typed grouping](../../src/fast_agent/history/turns.py) once on
admission. Consecutive prompts before a reply can share a turn. Steering
and tool media don't open one; later hc/MCP wakes remain attached to the
preceding typed turn. Track invocation boundaries separately. Derive
review numbering from the retained **turn index**, not the first user-role
message left in a compacted list.

A probe of [today's compactor](../../src/fast_agent/history/compaction.py)
with prompt A, reply, hc wake, reply and `keep_turns=1` produced model
starts `[0, 2]` but typed starts `[0]`. The remaining wake became the first
reviewable prompt. Prefer cuts at typed boundaries. A necessary mid-turn
cut (including last-exchange retention) must carry the original turn ID,
not create a new navigable boundary. Keep tool calls paired with results.

Rewinding before C after `[summary(A,B), C]` selects C's original pre-input
root, including its **pre-C sandbox**. It can restore uncompacted A and B.
Show the resulting context size and warn if a new prompt would overflow;
require explicit compaction or a model change before sending. Never splice
a newer summary or post-C store into that base. Make a fragment with no
retained original base inspection-only. Record summary attempts, archive
ranges and committed replacements separately.

### Incurred usage never rewinds

Assign each attempt a stable `(origin instance, attempt_id)` with a monotonic
observation sequence, including corrections. Consume each child's
append-only attempt stream using `(child instance, through_seq)`, not its
message count. Upsert by attempt ID; advance that cursor in the same parent
batch as the attributed receipt. Retain original turn linkage for late or
unattributable work; don't charge the currently selected branch by default.
Never total both an imported roll-up and its source attempts.

In an isolated [watermark](../../src/fast_agent/llm/turn_summary.py) probe,
five charged attempts followed by a rewind to two and three new
attempts before the next observation produced **zero** new attempts instead
of three. [Live receipt sealing](../../src/fast_agent/ui/live/runner.py) and
[child collection](../../src/fast_agent/session/subagent_runs.py) must move
together. Each v9 child under `children/` has its own instance and journal;
read its control ledger, not a v8 history file. Preserve unknown coverage
for legacy children. Across restart or `/model` change, rebuild incurred
usage from that ledger, not [transcript rehydration](../../src/fast_agent/mcp/prompts/prompt_load.py).
Compute active context occupancy separately for the selected root/model.

## 5. Write and recovery protocol

Extend [`Session` and `_SaveGate`](../../src/fast_agent/session/session_manager.py).
A **session-owned committer** finishes accepted operations independently of
the caller's await. Do not put a best-effort listener behind the
[history hook](../../src/fast_agent/hooks/session_history.py): it skips
empty histories, and interruption can cancel the caller after a worker
thread already replaced a file.

### Admission and ordering

Replace `patch_snapshot(fn)` / `patch_unowned(fn)` on the v9 path with
typed intents. No arbitrary closure in a replayable record. Classify callers
before implementing the publisher:

| Lane | Current examples | Ordering |
| --- | --- | --- |
| Dependent | Turn/revision, navigation, action receipts, child links, receipt watermarks, context/identity changes | One FIFO. Switch is a barrier **after** previously admitted saves and dependent receipts. A failed prerequisite blocks the barrier until resolved. |
| Independent | Title, pin | May bypass FIFO under the same publication fence, updating only their fields against the latest tip. Never publish an old whole snapshot. |
| Lifecycle | Creation, acquisition, terminal attachment, close, maintenance | Same publisher under lease. Close stops admission, drains and publishes its final patch before pointer removal and unlock. |

Bind owner lifetime, instance, agent, branch, generation and an operation
token **before** asynchronous work. Allocate a commit ID before staging.
Check expected parent at dequeue against the last acknowledged revision;
never enqueue a dependency on an unpublished ID. Don't let a queued switch
invalidate the final save of the branch being left. No delayed write to an
inactive branch: prior admissions finish first, later stale callbacks are
rejected or become execution-only receipts. Independent patches cannot run
between publication and acknowledgement.

### One publication

1. **Capture** immutable input without disk I/O. Stage new objects privately
   outside the session directory, on the same filesystem, off the event
   loop. Validate containment, bounds, no-follow paths and private modes.
   Sync files and check the cancellation fence.
2. **Serialize** under `checkpoint.lock` then the handle's commit fence.
   Check lifetime, expected branch/generation/parent and the latest manifest.
   Assign `seq`, `prev` and `prev_digest` here. Preserve sibling commits.
   No `await` under the fence; never wait on an async operation from a sync
   patch. Publish objects and complete batch without clobbering; sync files
   and containing directories before publishing their references.
3. **Publish** by atomic replacement of the synced manifest, then sync its
   parent directory. This requires a new durability primitive:
   [today's helper](../../src/fast_agent/session/atomic_io.py) syncs the file
   only. Document weaker platform guarantees or decline durable mode.
4. **Acknowledge** caches and resolve the operation from the committer, not
   from the cancellable caller. Before replacement, an error leaves the old
   graph. After replacement, a lost acknowledgement or sync error blocks
   **all** publication until the tip is checked against the prepared commit
   ID. Re-sync or report uncertain durability; visible is not necessarily
   durable. On restart read the published tip, never the highest filename.
5. **Retry** an operation token only with its original input digest. Return
   the original outcome if already committed. Initially support retries in
   the current lease plus recovery of the immediately uncertain commit,
   not arbitrary old client requests across restarts. Reject expired tokens
   and require refreshing a picker. Durable attempt IDs are separate.

Preserve FIFO, `OPEN → DRAINING/ABORTED → CLOSED` and directory-keyed locks
for nested children. Before the publication fence, abort can discard staged
work. Once publication wins the fence, finish acknowledgement before
releasing ownership. No session writes after abort/delete wins. Ignore
unreachable staging on read. Rebuild disposable caches; on a broken retained
chain or required object, fail closed. Offer explicit recovery to a verified
boundary in a separate session, never a mixture of generations.

### Failure policy

A missed **optional** checkpoint can be superseded by a complete state root
at the next save, parented to the last committed tip. No navigation, attempt,
receipt or typed boundary can be silently dropped this way. Keep required
facts pending until acknowledged; pause on failure, retry the same operation
or stop durable mode explicitly. Never run a tool again to repair storage.

The [runner](../../src/fast_agent/agents/tool_runner.py) currently checkpoints
on `TOOL_USE`/`CONTINUE`, not necessarily after a result. Publish pending
requests before dispatch and receipts plus actual state before the next
inference. Preserve per-action identity, observed mutation order and partial
results in parallel batches. A durable pending request with no receipt is
**outcome unknown** on recovery, not permission to retry it. Reconcile by
explicit interrupted-turn repair, keeping the original pre-turn base; do
not claim exactly-once execution of external effects.

## 6. Switching is a transaction, not a second execution

1. Resolve the explicitly addressed agent and session through the same host
   [turn owner](../../src/fast_agent/ui/live/turn_supervisor.py) as send/resume.
   Reject a busy target or drain it first; don't navigate through an
   in-flight tool batch. Serialize queued wakes with selection. Keep other
   agents where they are.
2. Read and pin the target, project into a detached candidate, validate the
   complete message/sandbox pair and reconcile against **current** policy.
   Preview needs only inert metadata. Recheck the picker token under the
   commit fence. Fail without changing either view if the target is stale,
   missing or unrestorable.
3. Publish the branch operation. While still holding the host turn boundary,
   install the candidate, invalidate old cursors/caches and report the
   committed navigation to tracing. No new prompt may slip between them.
   If installation fails after publication, stop and rehydrate the published
   selection; never silently roll back. Only then prefill or accept input.
4. New prompts extend the selected tip. Late receipts retain their original
   identity and contribute to incurred usage once, without directly
   mutating conversation state.

### Pending input follows its origin

The current [task inbox](../../src/fast_agent/mcp/tasks_manager.py) drains
and prunes terminal entries on `take_wake_messages()`. Checking the agent
or wake source [at dispatch](../../src/fast_agent/ui/live/controller.py) is
too late: the same source survives a switch. Apply the rule both to idle
delivery and to [in-turn draining](../../src/fast_agent/agents/tool_runner.py):

- Stamp tasks, subscriptions and children with trusted origin metadata
  `(instance, agent, branch, revision, action)` or explicit session scope.
  A child of b1 belongs to b1 even if its launch is in a shared prefix.
  Never infer authority from text such as an `<hc>` tag. Surface unbound
  external messages for explicit routing.
- Persist a pending item by delivery ID **before** destructive draining.
  Claim only eligible items. Recheck branch and generation at admission;
  on a stale claim leave the item parked. Acknowledge consumption atomically
  with the revision accepting the input, or record explicit dismissal.
  Don't merge wake payloads across destinations.
- While b2 is selected, show b1's pending count without injecting content.
  Returning to b1 offers pending completions; switching alone never sends
  them or invokes a model. Bind a fresh delivery claim to the new generation.
  A session-scoped notice gets one destination on acceptance, not one per
  branch. If a source can't support durable handoff, gate branch switching
  with that source active until it can.

### Installation and trust

**Use a dedicated conversation installer.** Full
[hydration](../../src/fast_agent/session/hydrator.py) can reset tasks,
subscriptions and usage; refresh skips parts of PTC; bare history loading
leaves the old store. None is checkout. Share a pure `read_revision` and
a separate `install_conversation` between resume and switch; only resume
boots runtime resources. On switch, keep the control ledger, current settings and
allocator high-water marks. Restoring a branch with `truncated_output_2`
must not cause reuse of `truncated_output_3` issued elsewhere.

**What is restored.** Messages, compaction state, stored values, auto-output
membership and eviction order, helper index, verified function registry and
binding intent move together. Start from a fresh store with empty
`_literal_keys`; live checked-exec provenance cannot transfer between roots.
Capture **actual** effects from
[`SandboxStore`](../../src/fast_agent/ptc/store.py), the
[helper runtime](../../src/fast_agent/ptc/runtime.py) and tool-result spooling.
A successful `forget` can survive a later exception in a cell; helper
definition/removal has its own success rules. Keep output and task allocators
monotonic. Never reuse ephemeral media, process or provider response handles.
Rebuild effective instructions, context estimates, tool availability and
the store inspector. Don't reapply historical permissions or model choices.

**Helper trust.** Persist the registry as `absent`, `sealed` or `unavailable`.
Preserve [workspace, directory and agent binding](../../src/fast_agent/session/ptc_checkpoint.py)
and bind the instance, revision and registry reference even when reusing a
body. Only an owned session may install it. Verify before reserving names
and reconciling tools. No authority from raw stores, transcript hints or
ATIF. If sealing fails, retain ordinary data and the receipt but mark the
revision unavailable for exact continuation. Pause and offer retry from
trusted live state. After restart or failed verification allow inspection
or an explicit data-only copy; **never** silently advance a stripped branch.
Verify source and reseal on fork or rebase; stop if verification fails.

**Other operations.** `clear last`, `fix`, poll folding and compaction are
explicit context edits, not branch moves. Full clear and transcript load
start a fresh empty-sandbox baseline on a new branch. Warn that the old
branch remains; direct users wanting deletion to the purge flow.
A fork copies only content needed for the selected baseline and its archives
into a staged independent directory,
resets execution, live task IDs, child receipt watermarks and turn receipts,
and records origin IDs. No borrowed path, new charge or live child link.

## 7. Recording and export

Instrument the actual execution scope, not just saves. Track a capture-local
mapping `(run, route, revision) → last retained branchable event` at turn
boundaries. Include a root sentinel distinct from *unknown*. Keep mappings
for displaced tips. [`Capture.last_event_id`](../../src/fast_agent/trace/runtime.py)
alone can refer to metadata or another route. Agent names alone are ambiguous.

- After a committed rewind or switch with an exact same-trajectory anchor,
  append `event.branch = {"reason":"rewind","after_event_id":"…"}` to the
  original **wire** route, even when returning to a displaced event. Use
  its original event ID, never a generated trajectory suffix. Omit
  `after_event_id` only for a known root. No fabricated message or model
  call. If two revisions map to the same cursor, only the navigation link
  is needed.
- Emit a versioned standalone `ai.fast-agent` navigation link carrying opaque
  operation, branch and origin/target IDs and actual reason (`switch` versus
  `rewind`). `event.extensions` on a standalone branch is not sufficient.
  Avoid store keys, values, helper bodies, MACs and local paths.
- For a missing anchor, pre-capture target, cross-route jump or different
  session, retire the old root from reuse and start a new route with an
  explicit continuation/gap link. Replace `invocation()`'s idle-by-agent-name
  lookup with `(instance, agent, route_epoch)` plus the actual invocation
  binding for overlapping calls. Keep retired roots for finalization. Never
  point into another file or rewrite a published trace. Trace failure does
  not undo a session commit.
- Anchor children and summary attempts by their actual spawning action/event
  where possible. Join relocated native actions and PTC extensions by
  run-scoped causal IDs, not the original trajectory field. Preserve nested
  [PTC dispatch relationships](atif-canonical-plan.md).

**Checked with `atif==2.0.0` and the [real writer](../../src/fast_agent/trace/writer.py):**
A B → rewind to A → C → switch to B → D → switch to C consolidated to
active A C and displaced B and D, **four calls total**. The SDK can split
one logical branch into nested trajectories and reuse `#rewind-1` for a
different path after a switch. The trajectory tree is **not** our branch
directory. A generated check exercised all **120** ways to choose the parent
of each of four synthetic calls and then the final cursor (root or any
earlier call: `1 × 2 × 3 × 4 × 5`). In every case the selected path matched
the parent chain, each call appeared once across the consolidated steps,
and the call count and input token sum matched. This checks topology, not
tool races, multi-route attribution or crash recovery. Count incurred work
from session metrics (missing usage means a lower bound), not the selected
path or a sum of elapsed times.

Saved v1.8 and Codex-style exports default to a pinned selected lineage;
explicit branch export can be added without checkout. Filter child links
by stable invocation identity. Do not include sibling payloads or call a
post-hoc export a direct v2 capture. Full live recordings can contain
discarded work; warn before sharing.

## 8. Migration, retention and risk

- **No in-place conversion initially.** Keep [v4–8 loading](../../src/fast_agent/session/snapshot.py)
  intact. Use a separate opt-in v9 store root beside `sessions/`, with the
  same per-session layout and locks relative to that root. Resolve store
  scope explicitly for CLI, ACP and terminal recovery. Do not let older
  cleanup/delete code see v9 directories just because `session.json` exists.
  In a disposable store, changing only the snapshot version to 9 caused
  today's manager to skip it in listings and reject read/load/patch/fork,
  yet **explicit deletion by ID still succeeded**. Schema rejection is not
  isolation. Never create a different session when a requested ID can't be
  read.
- Scope manager caches, session lookups, locks and terminal pointers by
  `(store root, format, instance)`. [hc recovery](../../src/fast_agent/cli/runtime/hc_recovery.py)
  currently derives its lock store from `home.sessions`. Version its pointer
  and check the resolved directory against the corresponding allowed root,
  owner, attachment and instance. Don't follow an arbitrary pointer path.
  Resolve ACP saves by explicit ID and store, never by the last selected
  session.
- **ACP gate:** separate roots alone cannot protect a shared external ID.
  A v8 host seeing no directory can [create a new session](../../src/fast_agent/session/session_manager.py)
  under the same ID. Keep J1–J2 on generated local IDs. Before J4, require
  explicit store-aware routing and exclusive v9 ownership of the external
  ID namespace (all serving hosts upgraded, or an enforcing front door).
  Reject conflicts, unknown IDs on resume and mixed-version service;
  never rely on a deletable marker file in the v8 tree. If routing can't
  guarantee this, keep v9 ACP disabled.
- Import under a consistent source read into a **new** instance as one
  **observed** baseline. Under v8 a previous hard kill can leave history
  and store from different saves, even under a subsequent read lock. Verify
  individual artifacts but don't assert a joint historic revision. Preserve
  available transcripts, PTC and archive references, provenance and known
  usage; mark gaps. Prior typed turns may be inspectable, not exactly
  restorable. Never infer previous stores from
  `_previous.json`. Leave the source untouched; rollback means reopening it,
  not pretending v9-only changes are available there.

### Retention is not context compaction

`forget` removes a value from the selected branch, not older revisions.
Show retained bytes and the oldest restorable turn per branch. Before
general release require explicit branch removal and history purge with
confirmation. Separate forks, exports and traces survive local purge.
Dropping a reference is not physical erasure.

- **Disk pressure.** Don't remove reachable history automatically.
  Check that individual records are representable and publish intent
  before dispatch. A free-space observation is advisory, not a reservation:
  allocation or quota can still fail during publication. In that case,
  preserve acknowledged history and fence new effects until the pending
  write is reconciled or the interrupted turn is repaired.
- **Readers.** Short reads capture a manifest, validate referenced objects
  and retry on reclamation if the generation changed. Long reads (fork,
  export) hold a retention guard, not `checkpoint.lock`, while copying
  their immutable view. Use a separate OS lock outside the session for
  the whole top-level tree so parent deletion covers children. Start
  exclusive, allowing ordinary publication during long reads. No durable
  per-reader pin files. Maintenance takes ownership, then the retention
  guard, checkpoint lock, child lock if needed and commit fence, in that
  order. Never acquire another session's ownership while holding the guard.
- **GC, later.** Under the guard publish a new authoritative baseline
  before reclamation. Include control state, attempt cursors and corrections,
  allocator high-water marks, a retained revision directory and explicit
  ancestry floors. Keep every reachable branch, shared object, pending
  action, parked input and archive. Retain IDs for unchanged revisions.
  Verify and reseal registries for any new binding; fail before publication
  if impossible. The first batch in the new retained chain names the
  baseline digest and prior tip as provenance, not a dependency on deleted
  files. Keep sequence numbers increasing. Exclude active staging. A crash
  before the switch leaves the old graph; after it, only cleanup remains.

## 9. Delivery sequence and stop conditions

First PR: J0 only. Put the pure record types and transition rules under
`session/` with a reference test harness. Feed it a stream of typed intents,
not synthetic `SessionSnapshot` diffs. Check **every prefix** by comparing
live state with a clean control replay and the referenced roots. No v9
writer, CLI flag or change to default saves in that PR.

| Stage | Build | Gate to advance |
| --- | --- | --- |
| **J0 · executable contract** | Pure typed transitions and root projection, stable IDs, mutation-caller inventory, no disk format changes. | A–D scenario and generated interleavings agree live and after replay. Include real runner, store and compaction fixtures, not just idealized turns. |
| **J1 · isolated journal** | Strict schema, objects, batches, lease-owned committer and recovery on synthetic sessions. No GC, optional caches or packing yet. | Fault-inject every sync, publish and acknowledgement. Compare bytes, file count, p95 commit and cold resume with v8 and a single journal with committed byte offset. |
| **J2 · vertical slice** | One local agent, real PTC and compaction, pending/failed/cancelled calls, installer, rewind/list/show/switch and restart. Reject unsupported surfaces or active resources. | Repeated navigation preserves exact roots and spend, even on immediate exit. No model/tool effects on switch, stale wakes, leaked provenance or empty-branch deletion. |
| **J3 · ATIF** | Mapping and fixtures after J0; real branch emission depends on J2's committed navigation. | Inspect raw **and** consolidated files for membership, metrics, children, media and no synthetic turns. Exercise both sinks independently. |
| **J4 · readers and import** | One projection for latest/preview, fork, CLI/Live/ACP, hc recovery, children, saved export and explicit v8 import. | No fixed-filename fallback. Concurrent ACP, mixed versions, active-source fork, source deletion, child accounting, background inbox and terminal recovery pass. |
| **J5 · release decision** | Retention, purge, performance budgets and operational documentation. | Multi-process reader/GC and kill tests. No stale writes, activation of unverified code or cross-branch export leaks. Choose defaults from measured workloads. |

### Contract tests that should fail on a naïve implementation

1. **Order:** stall B at staging; submit a receipt, title change and rewind.
   B and its receipt publish before the move, title survives. Cancel the
   waiter on either side of replace; retry yields one branch. Drop every
   optional save except the last; the final root still equals live state.
2. **Recovery:** kill at each publication boundary and reopen. One complete
   generation or explicit corruption, never a mixed pair. Substitute an
   older valid batch, remove caches, corrupt a retained baseline. Only
   removing disposable caches is harmless.
3. **Turn identity:** A, wake, B, compact with one kept turn, rewind B.
   No promoted wake, no leaked B effects. Also compact mid-turn, cancel
   after an actual `forget` and fail a helper edit.
4. **Selection:** issue an output handle and start a task on b1, switch to
   b2 and change model. Completion while away is charged once and parked.
   Switch back after restart. No handle reuse, task reset, unsolicited
   inference or loss of the parked item.
5. **Accounting and trace:** after the 5 → 2 → 5 child case charge three
   new attempts. Switch to a pre-capture branch of the same agent and send
   again: a new route, not the old idle root. Verify active context versus
   total attempts after model change.
6. **Trust and retention:** remove the local key during save, resume, fork
   and rebase. Swap sibling registries. No silent downgrade. Race GC with
   export, hit quota between dispatch and receipt, and reopen after purge.

## 10. Design review and recommendation

Independent reviews of the initial draft on 2027-01-01. These are review
dispositions, **not** sign-off on an implementation.

| Reviewer | Findings incorporated | Remaining gate |
| --- | --- | --- |
| Gemini 4 Neon | Stable typed boundaries across compaction, origin-aware parked wakes, trace route retirement, child ledgers, registry resealing, empty-branch handling. | Supported J0–J1; require the navigation, trace and retention counterexamples to pass before release. |
| Claude Code | Complete shared roots instead of dependent deltas, committer-owned acknowledgement, FIFO barriers, digest chain, dedicated installer, legacy ID isolation, receipt reservation. | Supported J0; required the root, cancellation and ordering contracts before J1. Those are specified in §§3–5 and must be exercised in J0/J1. |

Two deliberate choices: finish admitted saves **before** navigation instead
of permitting late writes to inactive tips; gate mixed-version ACP rather
than writing v9 reservation stubs into the old store. Keep a single-file
journal as a measured alternative, not a second supported format.

**Original staging recommendation (before J5):** start with J0, then J1 under an isolated root. Leave v8 the default.
The open product decisions are the retention budget/expiry policy and how
much compacted history to expose in the initial picker. Retain stable
boundaries now even if the first UI only shows recent turns.

## Implementation notes

### J0 · mutation inventory and reference contract

The [experimental package](../../src/fast_agent/session/journal/) has no
v8 callers. The executable contract folds immutable `Batch` values, not
diffs of `SessionSnapshot`. In this prototype a `Revised` cause opens or
closes the typed turn with its root, and `Rewind` creates **and** selects
the branch as one event. These are indivisible transitions; the example in
§4 shows their logical effects, not an additional public wire format. The
root index is inline; its component bytes are opaque `Ref`s. None of this
authorizes loading code.

A first wake opens via `prompt`; later wakes use `wake`. Group consecutive
inputs before the first reply via `checkpoint` while the turn is open. A
recorded failure or cancellation closes the turn even if reply-less. A
failed helper seal allows only an explicit `reseal` of the same root from
trusted live state, or closing as failed/cancelled while still unavailable.
Consumption retains the delivery ID so a redelivery cannot reopen it.
`Rewind` pins the allocated branch ID and immutable base; an origin binds
the launching branch **even at a shared base**. A retry returns the original
sequence, not a new selection. A command with no effect writes no batch.

J0 does not model full reset/load, pending actions, dismissal, unscoped
mail, settings other than title, children, or any installer. These remain
later work, not fallbacks to `edit` or to the v8 history hook.

Migration inventory (all paths relative to `src/fast_agent/`; these are
**current v8 call sites**, not yet converted):

| Writer today | Intent and ordering needed on the v9 path |
| --- | --- |
| `core/agent_app.set_last_user_prompt` call, `hooks/session_history`, `Session.save_history`, `agents/tool_runner` | Admission/previews, replies, repair, checkpoint and cancellation: ordered typed boundaries, paired message/store root and receipts. A save hook alone misses empty history. |
| `commands/handlers/history`, `commands/handlers/shared`, `history/compaction`, `history/process_poll_folding` | Distinguish navigation, import, reset, context edit and compaction. No inference from message-list shrinkage. |
| `ptc/store`, `ptc/runtime`, `mcp/tool_result_spool` | Actual store, helper, binding and eviction effects including failed cells. Keep live literal provenance out of saved state. |
| `commands/session_runtime`, `commands/handlers/sessions`, `Session.set_title/set_pinned`, `SessionManager.patch_unowned` | Independent title and pin intents under ownership. Replace untyped patch callbacks; never let a stale cache issue a whole snapshot. |
| `commands/handlers/model`, `ui/live/controller`, `Session.remember_reasoning`, `tools/codex_web_search`, `session/identity` | Ordered settings, search identity and explicit workspace/ACP target changes, separate from conversation navigation. |
| `ui/live/runner`, `session/subagent_runs`, `Session.persist_receipt_watermark` | Parent receipt and child cursor together. Read immutable attempts, not positions in rewound histories. |
| `mcp/tasks_manager`, `mcp/background_wake`, `ui/live/controller`, `agents/tool_runner`, `ui/live/model` | Both idle and in-turn delivery need origin-aware claim/ack, not destructive drain followed by a UI filter. |
| `agents/subagent_tool`, `agents/workflow/agents_as_tools_agent`, `session/trajectory`, `integrations/herdr_session` | Child/application linkage, execution status, worker lifecycle and stateless artifacts. No second writer to a parent journal. |
| `SessionManager` create, explicit-ID acquisition, fork, retire, prune/delete; `Session` terminal attachment, close and abort; `session/terminal_pointers` | Lifecycle operations under lease. Preserve staged fork and attachment-before-pointer ordering. |
| `batch/traces`, `session/trace_export*`, `trace/runtime` | Synthetic export snapshots and direct recordings are not session commits. Keep both independent. |

### J1 · isolated writer and recovery

[Storage](../../src/fast_agent/session/journal/storage.py) is an internal
prototype for isolated local sessions. It requires
a trusted existing home on POSIX storage with hard links, atomic rename and
directory sync. Use `read_session(home, id)` for a pinned, verified prefix:
it does not create files or acquire a lease. `Journal.create(home)` and
`Journal.open(home, id)` are synchronous lease boundaries, **not** read
APIs. Open verifies and republishes identical manifest bytes to settle a
possible prior sync failure. Use `async with` for release.

- One thread per active lease, one FIFO including titles. The worker
  prepares immutable bytes against its acknowledged prefix, then compares
  the exact manifest under `checkpoint.lock` before linking anything. All
  dependencies are synced before the manifest replace. Abort competes at
  the pre-link check. Cancelling a waiter alone never revokes admission.
- `commit(batch, objects)` returns a sequence. Changed requests under
  the same ID conflict. Only retries from this lease and the tip found on
  open are supported. A no-op has no durable batch; its fingerprint and
  returned sequence are kept only for this lease, so a delayed retry cannot
  undo a later edit. Invalid inputs are rejected, not retried forever.
  On I/O failure, `Paused` blocks overtaking. The owner retains the
  prerequisite **and already admitted followers with their bytes**;
  `retry()` retries one head, never a tool. Only a standalone progress
  checkpoint can be optional. If a replace may have landed, reconcile the
  exact prepared tip before continuing. Re-publish the verified manifest
  rather than assuming another sync of an unchanged directory fixes EIO.
  Transient read errors during reconciliation preserve the queue. A broken
  manifest stops publication. `Stopped` requires ending the lease.
  Normal close attempts one final drain of the retained writes and reports
  any unresolved work, adding a note if another exception is unwinding.
  Explicit abort discards unpublished work. The queue itself is not a
  write-ahead log: only acknowledged operations are guaranteed on restart.
- No listing cache, import, external IDs, global deduplication, helper
  activation or compaction of the control log. The manifest holds only
  identity, times and tip. Canonical JSONL v1 links previous sequence,
  ID, length and digest. The publication covers the entire inline index;
  reference slots identify their role. Per-object application codecs and
  registry binding to revision/instance are **not** part of J1.
- J1 bounded a manifest to 4 KiB, a segment to 8 MiB, a batch to
  4,096 records and an object to 128 MiB. It also used temporary test
  ceilings of 4,096 commits and 256 MiB of reachable bytes; J6.1 removed
  both aggregate ceilings. An interrupted writer can leave private
  staging and orphans. The bounds on individual records do not bound
  total disk usage or memory.

**Review and fault checks.** Claude Code and `copilot.gemini-4-neon`
reviewed J0 and J1 independently. Regressions now cover shared-base
routing, mid-turn seal failure, pinned branch IDs, redelivery, a detached
receipt queued behind a failed prerequisite, and sync ordering. The
[crash suite](../../tests/integration/history-architecture/test_journal_crash.py)
kills a separate writer around creation/open and after each publication
sync, link, replace and acknowledgement. A process kill tests visibility,
**not** power-loss durability. The
[tool-loop fixture](../../tests/integration/history-architecture/test_journal_replay.py)
checks every prefix against replay and disk, including a real failed cell,
wake, compaction and reopening after rewind. It uses a test-only codec,
not a live installer.

#### Measurement · 2027-01-01

Linux/WSL2, local ext4, Python 3.15.1. Median of three runs. Alternate
numbered 1 KiB user/assistant text messages, one save per message, one
unchanged 64 KiB store value. v8 uses `Session.save_history(checkpoint=True)`
and its real snapshot, transcript and store readers. J1 retains **all**
revisions. Compare one message per reference with groups of up to eight
(rewrite only the unfinished group). The scratch offset comparator uses
the same objects, control fold, checksums, checkpoint lock and sync,
appending segment bytes to one file with the committed end in the manifest.
It has no production recovery path. File counts and allocated bytes exclude
locks and scratch space; written bytes use process `wchar`, not device I/O.
Cold means a fresh application projection and selected payload decode
(median of three reads per run), not flushed OS caches, process startup,
lease acquisition or agent setup. These are storage probes, not equivalent
feature sets or a release budget.

| Saves | Layout · group | Files | Retained KiB | Written KiB | Allocated KiB | p95 save ms | Cold ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | v8 | 4 | 204 | 2,484 | 212 | 5.66 | 0.74 |
| 64 | J1 · 1 | 131 | 383 | 405 | 704 | 10.71 | 20.71 |
| 64 | Offset · 1 | 67 | 383 | 408 | 576 | 7.35 | 18.26 |
| 64 | J1 · 8 | 131 | 496 | 518 | 812 | 9.49 | 12.06 |
| 64 | Offset · 8 | 67 | 496 | 521 | 640 | 7.12 | 12.13 |
| 256 | v8 | 4 | 618 | 36,241 | 628 | 7.82 | 1.74 |
| 256 | J1 · 1 | 515 | 3,498 | 3,587 | 4,728 | 11.61 | 170.38 |
| 256 | Offset · 1 | 259 | 3,498 | 3,600 | 4,228 | 8.37 | 164.10 |
| 256 | J1 · 8 | 515 | 2,061 | 2,150 | 3,020 | 9.55 | 59.92 |
| 256 | Offset · 8 | 259 | 2,061 | 2,163 | 2,604 | 7.79 | 62.01 |

At 256 saves, groups of eight reduced J1 recovery from 170 to 60 ms and
logical writes to about 6% of v8. They cost more retained bytes on the
short run. The offset file halves file count but does not remove index
growth or verification cost. Keep one segmented implementation for now.
Do not adopt per-message full indexes as the final format or change the
default. Test bounded message chunks with media and longer histories
before release.

A separate control-only probe replayed prepared batches (one baseline,
then alternating prompt/completion, one message reference each). Copying
the backing dict instead of unpacking a mapping proxy reduced median
4,096-batch replay from 887 to 201 ms. At 64, 256, 1,024 and 4,096 batches
the new fold took 1.5, 6.5, 33 and 201 ms respectively. Peak incremental
`tracemalloc` allocation at 4,096 batches was 1.27 MiB, **excluding** input
records, message bodies and disk decoding. Cumulative copy work still grows
quadratically. No additional index or cache has been introduced.

### J2 · opt-in local owner

[LocalSession](../../src/fast_agent/session/journal/runtime.py) is an
internal **Python test surface**, not a replacement for the v8 manager.
It owns one fresh, dedicated `McpAgent` with history enabled and attached
LLM, `session_history=False` and
`agent.set_session_history_persistence_enabled(False)`. No other caller
may mutate that agent. It refuses normal surface hooks, ACP, shell,
external tools, running tasks, subscriptions and queued wakes. Only a
local sandbox is eligible for dispatch. See the
[scripted fixture](../../tests/support/journal.py) for isolated setup.

```python
async with LocalSession.create(home, agent, workspace=workspace) as live:
    sid = live.session_id
    await live.send("A")
    await live.send("B")
    draft = await live.rewind(2)  # returns "B", does not send it
    await live.send("C")          # stays on b2
    await live.switch(live.show("b1"))
    child_id = await live.fork()  # independent copy of A, B

async with LocalSession.open(home, sid, fresh_agent, workspace=workspace) as live:
    assert live.cursor.branch == "b1"
    assert len(live.branches()) == 2
```

- `local.list_sessions(home)` reads **only manifests**. It reports broken
  entries separately, omits unpublished sessions and does not certify
  recoverability. `inspect_session(home, sid)` checks the retained graph
  but neither takes ownership nor authorizes helper code. `branches()`
  and `show()` use the pinned in-memory projection. Only checkout reads
  and installs the candidate. Picker tokens include the selection
  generation, so going away and back invalidates an old choice.
- [Turn](../../src/fast_agent/session/journal/turn.py) drives the real
  tool loop. One admitted input and its attempt precede inference.
  A tool request is durable before dispatch. The result, actual store
  and receipts publish before the next inference. The request revision
  disambiguates reused call IDs. On task cancellation, retain partial
  completions in observed order; after process death never infer an
  outcome from missing receipts. An interrupted tip requires explicit
  `repair()`; this pairs outstanding calls without executing them.
  Unknown spend is not zero. Explicit `compact(keep_turns=1)` admits
  a summary only after planning succeeds. Failed summaries retain
  observed spend but don't move the cursor. No automatic compaction,
  queued steering or background deliveries inside this owner.
- A failed I/O acknowledgement pauses progression. `retry()` resolves
  the retained request and reinstalls the acknowledged selection; an
  install failure retries only installation. A rejected operation or
  broken journal requires stopping, not blind retry. `abort()` ends
  the lease without draining unpublished work. A failed helper seal
  records an unavailable registry and blocks activation. Only the
  original live owner can retry the seal. Inspection is still possible
  after exit; there is no silent data-only restoration of such a tip.
- [Messages](../../src/fast_agent/session/journal/messages.py) use
  immutable chunks of up to eight messages (512 KiB packing target,
  a larger message alone). Each live checkpoint appends the changed
  suffix, not the whole prefix. [Sandbox checkout](../../src/fast_agent/session/journal/sandbox.py)
  restores tagged values and bindings, not live literal provenance;
  helper verification binds workspace, directory, agent, instance and
  revision. A switch preserves session spend and the output allocator.
  A fork copies the selected root, reseals helpers, carries the allocator
  floor and starts a **new** spend ledger. It does not depend on parent
  files, and it does not copy sibling branches.
- These are conservative prototype limits, not a GC policy: up to
  2,048 stored keys, 12,288 message/archive references, 64 calls per
  request and a combined 1 MiB sandbox output budget. The encoded
  prompt limit is 4 MiB; the input+reply suffix limit is 8 MiB.
  J2 estimated the space needed for the store, metadata, receipts, closure
  and resealing at admission. J6.1 removed those storage reservations.
  Real I/O failure can still interrupt publication; the journal does not
  provide exactly-once external execution.

#### Differential checks and startup measurements · 2027-01-01

The [parity](../../tests/integration/history-architecture/test_journal_parity.py),
[interruption](../../tests/integration/history-architecture/test_journal_interruption.py),
[publication](../../tests/integration/history-architecture/test_journal_fences.py)
and [fork](../../tests/integration/history-architecture/test_journal_fork.py)
fixtures use scripted inference, real agents and real local sandbox cells.
They compare v8 with v9 and check deliberate differences separately:
v9 retains incurred usage after compaction and keeps both alternatives
after rewind. The [owner](../../tests/integration/history-architecture/test_journal_owner.py),
[limits](../../tests/integration/history-architecture/test_journal_limits.py)
and [runtime](../../tests/integration/history-architecture/test_journal_runtime.py)
fixtures cover busy or stale requests, end-of-budget recovery, partial
parallel results, terminal replies, rendering failures and skipped/failed
summaries. No external inference is required. Independent follow-up reviews
by Claude Code and `copilot.gemini-4-neon` found no remaining blockers
for this **internal slice**, not for a default rollout.

A separate offline conversion exercise used **270 private copies**:
145 v8, 10 v7, 14 v6, 63 v5 and 38 v4. The
[baseline reader](../../src/fast_agent/session/journal/legacy.py) accepts
only a named agent from a stable offline copy. Supply its result as
`baseline=` to `create`. It imports the visible continuation, data and
observable attempts, not historical turn bases, referenced archive paths,
live resources or the rest of a multi-agent session. It refuses legacy
helper code unless the caller explicitly chooses to discard it. This
is a test bridge, **not** automatic migration.

The comparison with existing readers covered 26,202 messages, 13,271 tool
requests, 13,270 results and 80 stores. All 270 converted, resumed,
forked, reopened independently with the source moved away, accepted a
synthetic follow-up, rewound and switched after restart. One pending
request needed explicit repair. No saved code or prompts were replayed
and network access was blocked in the probes. All 620 original file
hashes matched after testing. Only aggregate results are retained.

As a separate check, use `SessionHydrator` with the v8 refresh policy,
a matching model name on the offline stub, and the v8 value reader
(no runtime reactivation). Compare **installed** state on both sides:
loading history normalizes old compaction notices. All 270 transcripts,
stores and effective PTC bindings matched, as did the 12,869 observed
attempts including 27 exact prices filled by the v8 catalog on restore.
These observations do not reconstruct attempts missing from old files.

Same copies, warm filesystem, fresh projection per read, no process launch,
agent construction or provider latency. Wall times in ms; p50 / p95:

| Operation | Before J2 read optimizations | After |
| --- | ---: | ---: |
| Verify graph and decode selected conversation, sandbox and spend | 12.36 / 161.60 | 8.60 / 103.58 |
| Open including lease, manifest re-publication and live install | 25.72 / 291.86 | 24.26 / 186.90 |

The decoder reuses directory descriptors and already detached JSON;
types, lengths, hashes and canonical bytes are still checked. Listing
**540** manifests (sources plus children) took 19.05 / 27.36 ms over 21
passes and does not import `McpAgent`. For scale, loading only the v8
snapshot, messages and values took 4.56 / 36.05 ms in the final run.
That omits the independent ledger, graph verification, lease and install;
**this is not a v9 speedup over v8**.

Two narrower comparisons help explain the changes:

- The shared usage reader validates current reports directly from JSON,
  retaining the unversioned translator. In an alternating-order parser
  probe over 12,869 usage blocks, serialized reports and field presence
  matched. Total decode time fell from 3.54 s to 1.24 s. This applies to
  ordinary v8 refresh too, not just the conversion exercise.
- Imported sessions have short journals. In a separate 256-commit
  synthetic run, hashing already-verified record lines instead of
  reserializing them cut median verified read time from 46.11 to
  42.75 ms over 16 paired runs. Long-running sessions still need
  replay and retention budgets.

**J2 boundary at that stage:** v8 stayed the default. No public CLI, ATIF
routing, active-source migration, resource reactivation, concurrent
multi-agent checkout or GC was enabled by J2. See J3–J4 below.

### J2 · disposable projection checkpoints

The [checkpoint](../../src/fast_agent/session/journal/checkpoint.py)
accelerates recovery of **long journals** in the opt-in runtime. It is
not a turn save, compaction, or a retained baseline. The manifest and
every published segment and object remain necessary and sufficient to
recover the control state. Installing helpers still requires their own key.
A freshly imported v4–8 transcript is just **one** commit, regardless of
message count. Neither v8 nor listing needs this file.

- After **64 commits since the last usable checkpoint**, the lease worker
  may replace one private `checkpoint` file on close. This requires a
  successful journal drain, not a successful model turn: interrupted
  turns can be cached too. Never on abort, unresolved work or individual
  commit. Stage privately, try the checkpoint lock without waiting,
  compare the manifest, check abort and replace atomically. Cache I/O
  failure does not change acknowledgement. Cap the file at 16 MiB extra
  per session; skip packing above 128 MiB of source segments.
- The versioned image contains the exact prefix manifest, ordered segment
  refs, **all** historical object refs, immutable control state and durable
  operation fingerprints. Repeated message and archive refs are integer
  indexes, not repeated digest strings or embedded payloads. Preserve
  insertion order (notably parked deliveries and attempts). Bump `_FORMAT`
  for codec changes and `_PROJECTOR` for any change in wire acceptance,
  transition rules or derived state.
- Authenticate the bounded bytes **before** JSON decoding using a dedicated
  per-user `journal-checkpoint.key` in the fast-agent state directory,
  outside the session. A session-local checksum alone would let edited
  state override history. Losing this key costs a full replay; it is
  independent of helper authorization. This does not defend against a
  process with access to the user's private keys.
- [Recovery](../../src/fast_agent/session/journal/local.py) pins one
  manifest. For an exact hit it must match the full saved manifest,
  including `updated`. Otherwise discover the chain backwards until the
  exact saved tip is reached, then fold only the suffix forwards. **Still verify the
  size, permissions and digest of every segment and object** including
  hidden branches and superseded usage. Recompute retained bytes with
  cross-boundary deduplication. This saves decoding and folding, not
  raw I/O. Uncertain publication always reconciles by full replay.
- A missing, divergent, edited, unsupported or unreadable checkpoint is
  a miss, never a reason to rewind or reconstruct missing journal data.
  `read_session` creates neither a key nor a cache. To force the reference
  path use `local.recover(path, use_checkpoint=False)`. Deleting just
  `checkpoint` while idle is safe; the next eligible owner close can
  regenerate it.

[Contract tests](../../tests/unit/fast_agent/session/journal/test_checkpoint.py)
compare hits and tails against full replay, including order, retries,
receipts, quota and damage. The [live test](../../tests/integration/history-architecture/test_journal_checkpoints.py)
covers helper key separation, compaction, allocator floors, branching
and independent forks. [Process kills](../../tests/integration/history-architecture/test_journal_crash.py)
before and after cache replacement preserve the same acknowledged tip.
An additional concurrency probe raced eight owners on first key creation
across different sessions, then four readers against repeated refreshes
of one session. Across three runs all 840 reads matched a complete prefix.

In an offline check, **50 private copies** (ten per version v4–8; 4,523
messages, 2,224 attempts, six stores) were imported and extended to 64
commits with control-only title changes. All matched full recovery,
reopened, accepted a scripted follow-up, rewound, switched after restart
and forked independently of the source. Two needed explicit interruption
repair. No saved code or prompts were executed. All 106 original file
hashes matched. These synthetic tails exercise correctness, not typical
legacy startup latency.

#### Measuring checkpoints · 2027-01-01

Run `uv run scripts/benchmark_journal_checkpoint.py` for the [paired
storage probe](../../scripts/benchmark_journal_checkpoint.py). CPython
3.15.1 on local Linux/WSL2, warm filesystem, one growing journal with
1 KiB numbered messages grouped by eight and one shared 64 KiB value.
Fresh projection on each read; one warm-up per path, 20 paired reads
alternating order, including comparison with the live snapshot **outside**
the timed region. Times are median / p95 ms, not process launch, lease
acquisition, selected-message decoding or agent installation. A +7 row
uses the same checkpoint with seven newer commits.

| Commits | Full replay | Checkpoint + suffix | Extra KiB | One close with refresh (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 10.33 / 11.47 | 2.85 / 3.25 | 30 | 6.60 |
| 64 + 7 | 11.31 / 21.32 | 4.23 / 7.07 | 30 | — |
| 256 | 51.73 / 57.73 | 10.53 / 10.96 | 132 | 7.47 |
| 256 + 7 | 44.20 / 48.04 | 10.68 / 11.56 | 132 | — |
| 1,024 | 323.33 / 389.57 | 42.06 / 46.04 | 721 | 27.37 |
| 1,024 + 7 | 355.15 / 381.73 | 48.85 / 62.89 | 721 | — |

At the prototype **4,096-commit** limit (`--commits 4096 --tail 0
--reads 3`), a separate stress run with the same layout measured **6,478
→ 331 ms** median verified recovery (three pairs). A separate traced read
peaked at **668 → 72 MiB** incremental Python allocations (`tracemalloc`,
not RSS). The cache added 6.64 MiB to 113 MiB of reachable files. Indexing
already verified references by digest rather than comparing full models
reduced the observed close with refresh from 1,016 to 266 ms. These are
synthetic v9 comparisons, not speedups over v8. The full scan still costs
one check per file and scales with bytes retained. Checkpoints do **not**
solve retention. These figures predate J6.1's incremental replay and
periodic index pages.

### J3 · branch-aware execution recording

The [ATIF runtime](../../src/fast_agent/trace/runtime.py) now has a separate
journal invocation binding. It indexes idle roots by exact session cursor,
keeps per-route revision anchors (including a known empty root) and keeps
displaced routes for finalization. Model/tool activity is execution evidence,
not a projection of the selected transcript. An acknowledged prompt records the
human input once. A failed save cannot move the recorded cursor. A late
acknowledgement belongs to its original capture, not whichever file happens
to be open on retry.

- A committed switch or rewind emits `ai.fast-agent` `session.navigation`
  with operation, reason, branches, revisions and gap status. A different
  known anchor on this route also moves the ATIF cursor using the *wire*
  event ID. For a pre-capture or cross-route target, start a new route with
  a gap instead of guessing. Moving inside another capture also breaks
  continuity. Never synthesize a user or assistant step to explain a move.
- A summary inference is real work even when it fails. Its context
  replacement is visible only after journal acknowledgement. A child
  launched inside the recording links to the launch revision, **not**
  whichever branch is selected at completion. A missing parent event
  produces a gap, not a made-up link.
- [Route tests](../../tests/unit/fast_agent/trace/test_journal_routes.py)
  and [execution tests](../../tests/integration/history-architecture/test_journal_atif.py)
  inspect raw and consolidated output, including repeated switches, terminal
  status, PTC action IDs, images, summary children, linked sessions, overlapping
  same-name owners, failed sinks and retries. A failed recording does not
  roll back the journal. A recording can include displaced work and sensitive
  content; it is **not** a branch-filtered export or a restart file.

### J4: using the isolated journal

**Local POSIX prototype, opt-in.** The regular CLI, v8 manager, standard ACP
server and v8 cleanup are unchanged routes. Use `session journal` explicitly.
This example uses offline passthrough, a fresh workspace and a new output
file. It creates b2 *before* B, continues on b2, then returns to b1.

```bash
work=$(mktemp -d)
journal() { uv run fast-agent --workspace "$work" session journal "$@"; }
journal chat --model passthrough --atif "$work/run.atif.jsonl" \
  -m A -m B -m '/history rewind 2' -m C -m '/history branch switch b1' -m D
journal list
journal branches latest
journal show latest --branch b2            # A, C; no checkout
journal export latest --branch b1 --format atif -o "$work/b1.json"
journal chat --resume latest -m /usage     # all four attempts
journal chat --resume latest               # Live in a terminal
```

- [CLI](../../src/fast_agent/cli/commands/journal.py) and
  [host](../../src/fast_agent/session/journal/host.py): `--home` overrides
  the workspace's `.fast-agent`; absent either explicit option the CLI
  honors `FAST_AGENT_HOME` before the cwd default. Journal data lives
  under `sessions-v9/`. The selected configuration home also applies to
  children, not their private data directories. Model selection is **per
  attachment**; pass `--model` on resume too. Default: offline passthrough.
  An explicit real model can send selected context to its provider. No
  automatic MCP, plugin, shell, hosted tools, external subscriptions or
  background dispatch. The local sandbox respects PTC disablement; persisting
  callable helpers requires opt-in.
- [Catalog](../../src/fast_agent/session/journal/catalog.py): exact local
  session ID or `latest` in this store and canonical workspace. List reads
  published manifests; `latest` refuses to guess if any are unreadable.
  No prefix, directory, v8 fallback or implicit create on resume. Legacy
  unscoped v9 prototypes are not exposed by the workspace host. Readers pin
  one published prefix. `fork ID` can copy it even while the source is
  active. The new session owns its objects and starts with no prior charges
  or rewindable turns. On resume, `/repair` closes a turn left open by a
  hard kill **without** repeating the request. `/retry` is for a paused
  owner, not another model attempt.
- [Commands](../../src/fast_agent/session/journal/commands.py): `/history`
  numbers typed prompts since the restore floor; `/history branches` and
  `/history branch show b1` preview counts, split, sandbox and pending
  state. `/history rewind N` and `/history branch switch b1` move the
  selection. `/session title NAME`, `/session fork`, `/usage`, `/compact`,
  `/pending`, `/deliver ID`, `/children` and `/help` use the same owner.
  `/compact` and `/deliver` can call the model. There is no `branch from`
  command or multi-agent checkout.
- [Live](../../src/fast_agent/ui/live/journal.py) uses the terminal
  composer, confirmation sheets and literal final replies. Rewind offers
  an editable, unsent draft; an edit during checkout wins. Scripted chat
  accepts repeated `-m` or one line per input, applies navigation directly
  and prints the unsent draft. Failed or cancelled model turns stop a
  script with a nonzero exit. `/exit` or `/quit` ends chat.
- [Children](../../src/fast_agent/session/journal/children.py): `child ID
  -m TASK [--park]` launches an independent journal. `--resume CHILD_ID`
  continues a linked child. `/children` lists links; `collect ID CHILD_ID`
  reconciles spend without sending a prompt. The parent verifies the child
  instance and acknowledged prefix, and copies receipts, including
  corrections, by stable child attempt identity. Child rewind never
  refunds charges. `--park` explicitly offers a completed text reply on
  the *launch* branch. `/pending` lists eligible IDs; `/deliver ID` consumes
  one as untrusted background data on an eligible typed conversation,
  not a new human turn. Switching branches alone never sends it.
- [Terminal recovery](../../src/fast_agent/session/journal/terminal.py):
  `chat --hc` binds this hc core and terminal. `chat --recover` is explicit
  consent to reattach to an interrupted journal, not a new-session fallback.
  A private v9 pointer, per-session attachment, instance, owner record and
  kernel lock state must agree. Clean release or intervening lease
  invalidates stale recovery. No v8 pointer or arbitrary saved path is used.
- [ACP](../../src/fast_agent/acp/server/journal.py): `acp --exclusive-v9`
  requires a trusted local stdio peer and **exclusive** routing of
  `journal-v9/<store-workspace-scope>/<id>/<instance>`. Do not enable it
  behind a mixed-version router. The flag is an operator assertion, not
  authentication. Fixed canonical cwd, one plain text block per prompt,
  independent attachments, list/new/load/resume/fork/cancel/close. Unknown,
  foreign and stale IDs fail. No server injection, mutable cwd or implicit
  last-session target. Load replays selected history, resume does not.

#### Migration and saved output

`journal import OLD_ID [--source-home OLD_HOME] [--name AGENT]` reads a
single v4–8 agent under a source lock. The
[importer](../../src/fast_agent/session/journal/migrate.py) prepares an
observed baseline and publishes a **new ID**. It does not edit old session
artifacts or reconstruct prior revisions. For a multi-agent source, select
the agent explicitly. A verified callable registry is resealed; `--data-only`
explicitly omits callable definitions. Linked compaction archives require
safe names, matching digests and verifiable retained boundaries. If links
are missing, choose `--visible-only` only if losing archived history and
usage is acceptable. It never follows archive paths. Neither option is an
automatic fallback.

The ledger retains known prior provider attempts, not a claim of complete
billing. A cumulative process-poll audit must refold to the visible suffix;
an older result can lack the timestamp assigned *after* the fold. A
conflicting timestamp or different result is rejected. A new provider
retry has a separate admission even without telemetry. Synchronous
provider-local replacements can only publish at the next asynchronous
fence. Unknown usage and unpriced attempts remain explicit; context size
is not accumulated spend.

`journal export ID --format atif|codex [--branch b2] -o NEW_FILE` uses
[one pinned lineage](../../src/fast_agent/session/journal/export.py), not
the live recorder. ATIF here is the saved v1.8 format. It follows journal
compaction ancestry, not filesystem hints, and does not splice in child
transcripts, sibling work, global spend or titles. An imported/forked
baseline can start with visible summary text. Export refuses folded polls
that could otherwise report misleading usage, empty histories, existing
destinations and paths inside the journal store.


#### Verification with existing session files · 2027-01-02

Offline replay used private, detached **copies** only. No provider, network,
old prompt or saved helper was run. The sample was limited to older,
bounded, single-agent, regular-file snapshots in the local v4–8 stores;
it was not a census of every directory. A broad scan caught two v5
post-fold timestamps, now covered by a
[regression](../../tests/unit/fast_agent/session/journal/test_migrate.py).
On the rerun, all **357** eligible copies imported and reopened without
inference (35,290 visible messages, 37,074 known attempts including linked
history, 113 stores). All used `--data-only`; 314 used strict archive
handling and 43 required an explicit visible-only choice. 52 included linked
archives. All 1,100 original file hashes matched on reread.

A deeper sample of **50** (ten per version; 4,188 visible messages,
2,628 known attempts, 14 stores) ran in **both** layouts. Seven required
explicit visible-only import; four needed interruption repair. In each
layout the check removed the copied legacy source, sent three scripted
prompts around a rewind and switch, advanced to commit 64, compared
checkpoint with full recovery, reopened, switched and forked, then reopened
the fork without its source. It produced 100 live recordings and 100
saved exports (ATIF and Codex from different branches). All 133 original
file hashes matched. These are compatibility checks, not performance
measurements. No copied session content is checked in.

#### Optional immutable segment packs

`chat --pack`, `fork ID --pack` and `import OLD_ID --pack` select the
`zstd-64` layout **at creation**, requiring Python 3.14+ with
`compression.zstd`. Use normal `chat --resume ID` thereafter. New sessions
remain loose by default. Older loose records do not gain format fields.
Checkpoints now use format/projector 2; older caches can be discarded.

The [writer](../../src/fast_agent/session/journal/storage.py) rereads and
verifies the previous 63 loose segments. Every 64th publication may stage
one immutable frame **instead of** its final loose segment. If the group
would exceed 8 MiB uncompressed or compression does not shrink it, the
group stays loose. The tip names and hashes the physical representation;
its own logical segment reference is unchanged. The same publish and
retry protocol covers both. No rewrite of an acknowledged pointer, no
fallback to another representation on damage. The first 63 loose files
**remain** for readers pinned before sealing.

The [reader](../../src/fast_agent/session/journal/packing.py) consumes the
reverse tip chain across pack and cache boundaries. It checks the frame
digest, bounded size/window, exact end, all individual segment lengths
and digests and all reachable objects, even on a cache hit. Message,
sandbox and usage objects are **not** packed. The original packing
benchmarks still used the former 4,096-commit and 256 MiB ceilings.
Disk usage includes obsolete loose files, caches and interrupted staging. [Corruption](../../tests/unit/fast_agent/session/journal/test_packing.py)
and [process tests](../../tests/integration/history-architecture/test_journal_packing.py)
cover mixed layouts, checkpoint seams, crashes, retry and pinned readers.

The 2027-01-02 run of `uv run scripts/benchmark_journal_checkpoint.py --compare-packs` used
the synthetic workload above, **two** growing journals, 20 paired reads,
warm local filesystem and alternating order. Median / p95 **ms** of
verified storage recovery; not user-perceived startup or a v8 comparison.

| Commits | Loose, cached | Packed, cached | Loose, full | Packed, full |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 2.30 / 2.91 | 1.94 / 2.25 | 9.34 / 11.10 | 8.80 / 10.08 |
| 256 | 8.39 / 9.39 | 6.79 / 7.59 | 45.90 / 54.70 | 44.45 / 48.35 |
| 1,024 | 41.91 / 48.79 | 33.76 / 36.91 | 343.07 / 372.69 | 335.16 / 380.14 |
| 1,024 + 7 | 45.18 / 55.94 | 39.34 / 45.32 | 373.49 / 395.72 | 350.12 / 407.79 |

At 1,024 commits the additional median saving was **19%** with a checkpoint,
**13%** with seven newer commits. Acknowledged commit p95 was 13.50 →
13.38 ms overall, but the 16 boundary commits cost 9.95 → 12.69 ms
median. Both layouts used 2,051 files; allocated bytes increased from
17,031,168 to 17,141,760. At the limit (`--commits 4096 --tail 0 --reads 3`
in addition to `--compare-packs`), cached median was 290.14 → 264.66 ms;
full replay was **slower**, 5,045 → 5,159 ms. A three-pair stress probe
is not a tail-latency estimate. Packing reduces the number of segment
opens for a new reader; it is not retention, GC or a general space saving.

### J5: release decision and budgets

The original J5 rollout (now superseded by W6 below) used v9 on POSIX
and a v8 writer elsewhere. Managers, pinned addresses and ACP never
fall back to another store. The
ordinary CLI alone handles an unpinned `--resume` miss by copying one
closed local v8 checkpoint, under lease, to the same public name in v9.
It reports the copy, pins the new instance and never opens a v8 writer.
No unverified helper activation or automatic expiry of reachable v9
history. See the [operations guide](../docs/guides/sessions.md).
The v8-only and opt-in descriptions above record the earlier stages.

The ordinary manager now owns the journal under the same session lease.
The application profile (metadata, settings and execution state) is a
referenced object, not a second mutable snapshot. The runner commits typed
input, attempts, tool intent, outcomes and context roots. Navigation
requires an idle agent; in particular it does not detach running jobs or
silently discard queued deliveries. Interrupted external effects are not
replayed. Clients needing their own attachment must open a new one rather
than retarget a live ACP tab.

**Retention.** Long readers hold a shared tree guard. Offline maintenance
takes the writer lease and an exclusive guard, checks the reviewed manifest,
publishes a verified authoritative baseline, then reclaims unreachable
objects, segments, packs and old baselines. Rebase preserves sequence,
instance, allocator floors and spent attempts; purge also places explicit
ancestry floors. A crash is either before publication or leaves cleanup for
a later sweep. Checkpoints remain disposable; referenced packs and baselines
are authoritative. Tests include separate processes, termination at the
cutover, reader/owner exclusion, stale IDs, helper verification and
independent forks after source removal.

**Compatibility probe.** On private copies of 64 local session checkpoints
(8 v5, 2 v7, 54 v8), checked 8,017 messages, 3,419 tool requests, 34 PTC
files and 1,662 linked archive chunks. Imported ordinary data, compared
visible messages and store, exercised manager load and uncached replay,
forked, rebased, purged to zero retained turns, then removed the imported
source and verified the independent fork. Two copies had helper definitions
explicitly stripped; eight required explicit visible-only import because
full archive evidence was incomplete. No provider, helper or tool calls.
All 64 passed; 230 original files were rechecked unchanged. This is a
compatibility sample, not a claim that arbitrary damaged histories import.

**Ordinary-manager benchmark.** Reproduce with
`uv run --frozen --offline --no-sync scripts/benchmark_session_journal.py`.
CPython 3.15.1, WSL2 ext4, separate warmup, alternating paired runs, 200
turns, `save_history(checkpoint=True)` every turn or every fourth turn
(batch). Read figures include a fresh manager, agent stub and full
`SessionHydrator` after clean close, 24 samples per mode. No OS cache
flush. The benchmark exercises persistence, not model latency, the full
managed dispatch loop, or a real provider.

- Chat: 1,024 bytes each of user and assistant text (400 messages, 409,600 bytes).
- Mixed: cycling 128/256/512/1,024 user and 512/1,024/2,048/4,096 assistant
  bytes. Every fourth turn includes a synthetic lookup and alternating
  8/16 KiB results (500 messages, 1,095,750 text bytes). A `SandboxStore`
  holds 64 KiB stable data and a rolling 4 KiB value updated every fifth turn.

| Workload | Format | Save p50/p95 ms | Read + hydrate p50/p95 ms | Lease + hydrate p50/p95 ms |
| --- | --- | ---: | ---: | ---: |
| Chat | v8 | 6.73 / 9.71 | 6.82 / 7.47 | 9.31 / 10.20 |
| Chat | v9 | 16.75 / 22.48 | 19.39 / 21.17 | 26.37 / 27.94 |
| Mixed | v8 | 8.70 / 13.66 | 10.23 / 11.46 | 12.62 / 15.14 |
| Mixed | v9 | 20.61 / 29.32 | 27.10 / 29.68 | 34.28 / 37.42 |
| Batch | v8 | 10.71 / 15.74 | 10.67 / 11.72 | 12.74 / 13.95 |
| Batch | v9 | 24.84 / 32.85 | 30.80 / 32.85 | 36.07 / 38.24 |

Creation (32 pairs) was 4.07 / 4.74 vs 15.79 / 16.57 ms. A mixed unleased
read + hydrate **before** the first clean close (20 pairs, no checkpoint)
was 10.17 / 10.92 vs 69.90 / 76.26 ms. Local regression budgets, nearest-rank
p95: create <30 ms, warmed save <50 ms, post-close read <60 ms or <75 ms
with a lease, live full replay <125 ms at this size. These are targets for
this workload on comparable storage, not worst-case bounds.

| Workload | Format | Files | Logical KiB | Allocated KiB | Save writes KiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Chat | v8 | 3 | 869 | 876 | 44,156 |
| Chat | v9 | 604 | 2,352 | 3,604 | 2,322 |
| Mixed | v8 | 4 | 2,295 | 2,304 | 114,411 |
| Mixed | v9 | 658 | 4,230 | 5,696 | 4,182 |
| Batch | v8 | 4 | 2,290 | 2,300 | 31,437 |
| Batch | v9 | 244 | 2,338 | 2,940 | 2,363 |

Writes are a separate Linux `wchar` observation over save calls, not
physical disk traffic. v9 trades more files, space and latency for
recoverable boundaries and fewer rewritten bytes. Batching reduced mixed
v9 total save time from 4,254 to 1,256 ms, but increased p95 per save.
Do not batch away mandatory admissions or receipts. Packs stay optional;
do not use them as a replacement for retention.

### J6: save and resume performance

**Historical scope.** J6 did not change the v9 wire format, the then-current
retention ceilings or the required publication boundaries. The managed runner still publishes admissions
before dispatch and results before the next effect. Managed baselines
and in-turn metadata hooks no longer write a new profile just to advance
the clock. A real settings change still commits. Provider calls copy
their inputs once per attempt, including the pending message.

Capture freezes canonical bytes before yielding. A per-lease comparison
cache retains at most 512 chunks and 4 MiB of **encoded** input (not a
Python heap bound). It never supplies restored messages. Each check
compares against detached decoded data as well as the canonical identity:
a lossy NaN must not pass as null, and an edit from `true` to `1` must
survive repacking. Stamps preserve chunk widths so one eviction or large
message does not invalidate the suffix. Only a synchronously verified
prefix can be reused; a hook, suspension or cancellation reconciliation
requires checking again.

Up to four independent staged files can sync concurrently. All staging
must finish before links, directory syncs, manifest replacement and the
final directory sync. On release, an idle host can write a disposable
checkpoint after admission closes, without retrying unfinished work.
Exact IDs avoid catalog scans and a multi-agent preview uses one recovered
prefix. Replay reuses the operation digest **after** checking canonical
wire records and the header. It still checks every retained segment and
object, even those on hidden branches.

**Historical measurements (pre-J6.1).** Same machine and explicit-save workloads as J5. These
are paired v8/v9 trials run against a pre-J6 source snapshot and then
the revised source, not a comparison with the earlier J5 table. Times
are local p50 / p95 milliseconds, not network or power-loss tests.

```sh
uv run --frozen --offline --no-sync scripts/benchmark_session_journal.py
uv run --frozen --offline --no-sync scripts/benchmark_session_journal.py --managed --reads 12
```

| v9 workload | Before J6 | After J6 |
| --- | ---: | ---: |
| Managed send, 200 turns | 82.09 / 119.42 | 39.36 / 53.74 |
| Managed lease + hydrate, 12 reads | 59.77 / 66.39 | 51.78 / 54.66 |
| Chat save | 17.53 / 24.09 | 12.39 / 15.26 |
| Mixed save | 25.90 / 32.04 | 17.01 / 20.57 |
| Batch save | 22.09 / 31.26 | 16.48 / 20.15 |
| Mixed live read + hydrate, no checkpoint | 74.31 / 79.90 | 57.87 / 61.95 |
| Mixed post-close read + hydrate | 28.44 / 31.31 | 28.62 / 29.86 |
| Mixed post-close lease + hydrate | 34.18 / 36.78 | 33.33 / 35.35 |

`--managed` uses the ordinary `McpAgent.send` and stock save hook, a
1 KiB offline passthrough echo, no PTC, and no outer harness save. It
checks full replay without a checkpoint, all 200 attempts, hydration
and a subsequent send. Managed v9 went from 802 commits and 2,007 files
to 403 commits and 1,209 files. It remains slower than v8 (14.64 / 22.11
ms for the final managed send trial). The final quarter of v9 was still
slower than the first (51.78 vs 26.45 ms median): checking mutable
history is not constant time. Do not extrapolate to large media or
tool-heavy runs. In a separate 403-commit idle release probe, writing a
due checkpoint cost 19.22 ms median vs 0.64 ms with an existing index
(seven samples each). ACP tab cleanup offloads this work.

On one private copy of an existing 413-commit journal (3,634 objects,
1,648 attempts, 115 MiB retained), median uncached recovery fell from
1,902 to 1,670 ms; cached recovery was essentially flat at 313 vs 309 ms
(five samples, warm filesystem). Cached and uncached projections matched,
and selected messages and typed prompts agreed across versions. No
provider, helper or tool was invoked by replay.

**Historical reservation policy.** J6 reduced a nested summary's store
allowance after a tool batch, then deferred a refused summary until the
parent released its receipt slots. This policy and its arithmetic no
longer apply.

### J6.1: long histories and filesystem pressure

- **No journal-wide byte or depth ceilings.** The 256 MiB logical and
  4,096-commit policy limits and maximum-size reservations are gone.
  The 4,096-*record* batch limit, other individual file/record limits,
  and the sandbox store's separate 64 MiB limit remain. The 256 MiB
  bound on the single v1 maintenance image is not a session cap: if a
  full rebase image won't fit, the journal can still append, recover,
  or run sweep-only GC. Logical bytes reported by `journal stats` are
  not physical space or quota.
- **Automatic, non-destructive indexing.** Every 64 acknowledged commits
  (relative to the current retention baseline), the writer can publish
  an authenticated, bounded `.index` page. An index skips header discovery
  for that group but not verification or replay. It works beyond the
  size envelope of the optional close-time projection cache. Missing,
  stale or damaged indexes fall back to the authoritative chain. An
  index write failure cannot change acknowledgement. This does not
  replace the manifest, invalidate reader pins, remove a branch or
  shorten rewind. Rebase, sweep and purge remain explicit, guarded
  maintenance operations.
- **Incremental verification and replay.** Discover ordered tips and fold
  from the baseline or cached projection, one segment at a time, with one
  bounded pack at a time. Hash each distinct referenced object without
  accumulating object bodies. Replay is not constant-memory: the tip list,
  retained references, operation IDs and projected historical metadata
  scale with the history. Materializing the active dialogue, fork or
  export also requires memory for its actual result, separately from
  verification. Every reachable byte is still verified.
- **Real failures, no speculative refusal.** Use the existing low-disk
  threshold on the journal's filesystem as a warning; it cannot predict
  quotas, concurrent writes, or the success of a directory sync. ENOSPC
  and EDQUOT on a required write retain the exact pending request. If
  manifest visibility or durability is uncertain, reconcile that
  original publication before accepting new work. Never retry the model
  or tool to regenerate the bytes. A surviving owner can retry after
  space is freed; after a restart, use the verified prefix and repair
  interrupted work rather than replaying uncertain effects. Pending
  in-memory requests are not themselves crash-durable. Keep physical
  space for staging, manifest replacement and cleanup even without a
  session-wide quota.

### J6.2: disk activity and hot-path CPU · 2027-01-02

Run from the repository root on Linux with the test dependencies installed:

```sh
uv run --no-sync python -m scripts.benchmark_session_journal --io --turns 64
uv run --no-sync python -m scripts.benchmark_session_journal --managed --turns 200 --reads 2
```

The I/O probe warms a private session, then measures idle, sends, close and
recovery separately. The scripted provider reports usage on every call.
Chat makes one call per turn. Tools makes three, with two local sandbox
steps, a stable 64 KiB value, an updated key and 4 KiB of output. Cached
and uncached recovery must agree with the writer. No real inference.

**Active phase, 64 turns.** CPython 3.15.1, WSL2 local ext4, alternating
`ccc9386e3` / candidate / candidate / `ccc9386e3` with the same probe.
Means across the two runs of each version; MiB are binary.

| Workload | Commits | File + directory fsync calls | Linux write_bytes | Wall time |
|---|---:|---:|---:|---:|
| Chat, before | 192 | 717 + 576 | 3.10 MiB | 2.75 s |
| Chat, after | 128 | 523 + 384 | 2.34 MiB | 2.26 s |
| Tools, before | 576 | 2,286 + 1,728 | 11.12 MiB | 13.45 s |
| Tools, after | 384 | 1,711 + 1,152 | 8.85 MiB | 12.47 s |

- The usage preview now travels with the receipt. The ordinary save hook
  still publishes real metadata changes, but no longer needs a separate
  commit just for that preview. Admissions and replies remain separate.
  Each required publication keeps its original syncs. Unchanged reachable
  object bodies are not staged again; each revision still writes its
  ordered references, so long histories are not constant-cost.
- Profile selection reuses the result of a single discovery pass, not a
  cached ownership check. Live commit preparation shares canonical event
  bytes and the request digest. A bounded packing hint checks both detached
  equality and exact bytes before reusing a full chunk boundary; mutable
  history still needs inspection. A derived index avoids searching all
  revisions for a retained floor's turn ID on each new prompt.
- Large disposable close-time checkpoints use a compressed envelope only
  when smaller. Authenticate before expanding, keep the original size
  bound, and accept old raw images. An older reader can replay without
  this cache. One private 731-commit copy produced an 8.48 MB raw versus
  1.07 MB compressed image. Compression costs CPU and **does not** remove
  verification of any authoritative file. This copy retained 164 MB;
  reopening it with its original partial cache read 176 MB logically,
  despite zero storage reads charged on a warm filesystem.
- Idle reported zero writes or syncs. A separate syscall trace found no
  journal activity in a warmed 6.2 s idle Live view, 3.2 s of spinner
  updates or 20 F5 builds. Listing/completion and child usage accounting
  are explicit reads, not free: a full world sync can replay each worker
  journal. Active durable shell supervisors independently publish status
  heartbeats roughly once per second. These are not journal commits.

`/proc/self/io` describes the host process, not the device. `wchar` includes
sandbox pipes; `write_bytes` is kernel storage accounting, not SSD wear or
all filesystem metadata. Real subprocesses and remote filesystems need
separate measurement. Latency varied: tool-turn p95 did not consistently
improve, and the 200-turn unmetered passthrough control showed no clear
end-to-end speedup (median send 39.7–44.2 ms before, 39.4–46.1 ms after).

### J6.3: large-session recovery · 2027-01-02

**Discovery is not recovery.** On eligible release, a host journal with
agents now writes a disposable `active.index` beside the checkpoint. It
contains the selected message references and pending call IDs per agent,
not message bodies or a second history. Bound construction to 8,192 slots
(agents, refs and pending IDs) and the file to 1 MiB. Authenticate under a
separate MAC domain before parsing, then require the current projector and
**exact** manifest. `--resume latest` can check assistant previews using
only selected chunks, including their digests, canonical encodings and
pending-call checks. A missing, foreign, stale or damaged index falls back
to one recovery for all agents; damaged selected objects are errors. An
owned open never consults this index and still verifies *all* retained
segments and objects. Corruption outside the preview may therefore be
detected at open rather than selection. No migration or wire change.

**Recovery CPU.** Consecutive revisions often repeat long, identical
lists of stored values. Reuse frozen values for exact runs within one
agent and object table. Order, key, reference index and automatic status
all participate. Each root is still validated. This also applies to the
shared baseline decoder. No inter-session cache.

**Long-running owners.** After 64 commits since the preceding checkpoint
or live attempt, one timer looks for two seconds without further commits.
It prepares an unsigned image from an immutable snapshot, with no disk or
key access. New submissions interrupt packing between revisions. Only the
owner's FIFO may sign and publish a still-current image, after checking
pending work, abort, close, sequence and the manifest. Admission never
waits for the timer interval. This is best effort, not a latency guarantee:
serialization can compete for CPU and the final file replacement still
runs on the worker. Release retains the previous checkpoint threshold
and covers a remaining short tail if already due. Idle is no longer
necessarily write-free when a checkpoint is due; there is no periodic
rewrite of unchanged state.

**Private-copy probe.** CPython 3.15.1 on WSL2, warm filesystem, same
731-commit journal (156 MiB retained, 4,546 objects, 464 revisions,
222,773 value entries but only 45 distinct lists), current checkpoint.
Medians of five reads in separate processes per version. The preview and
owned open were timed together without catalog scan, agent construction,
tool execution or UI hydration. Peak RSS covers that five-pair loop.

| Operation | `52cc69c14` | J6.3 |
|---|---:|---:|
| Verified `local.recover` | 831 ms | 353 ms |
| Assistant preview check | 838 ms | 10 ms |
| Preview + acquire owner + read profile | 1,631 ms | 392 ms |
| Peak RSS | 301 MiB | 194 MiB |

The active index was 1,977 bytes. With the original checkpoint only
covering 595 commits, verified recovery still took 813 ms: the suffix
requires canonical decoding. Current, partial and uncached recovery
agreed. These measurements describe one tool-heavy history, not cold
storage or end-to-end CLI startup.

In a separate collision probe, a title commit submitted at the start of
live checkpoint encoding took 271 ms with encoding on the FIFO versus
6.5 ms with interruptible preparation (ordinary commits around 6 ms).
These were individual probes, not tail-latency estimates. A 2 ms
event-loop pulse during three background encodes saw a longest interval
of 10.2 ms on the copy and 13.8 ms with the revision table expanded
synthetically to a 15 MB uncompressed image.

### J6.4: live revision memory · 2027-01-02

Reuse immutable entries from the selected parent when retaining a live
revision or replaying a segment. An unchanged list reuses its whole tuple.
For a changed list a temporary lookup matches complete entries, preserving
the incoming order and duplicates. Checkpoint decoding can also reuse
stored values across a partial change in the preceding list. No global
pool, parent dependency on disk or change to retry identity: the original
batch is still validated, encoded and checked against supplied objects.
Every root remains independently readable. Unique data, new revisions
and the tuples for changed lists still cost memory.

```sh
uv run --no-sync python -m scripts.benchmark_session_journal --live-memory --turns 48
```

Two runs per version on CPython 3.15.1, WSL2, with the same offline
agent and PTC workload. Start after warmup with 256 extra stable keys;
48 sends with two sandbox calls apiece produced 288 commits. Process RSS
growth after GC, before closing the owner, fell from **93.7–93.8 MiB**
on `132d5ef07` to **9.2 MiB**. Median send times were 190–198 ms before
and 183–188 ms after. Both cached and full replay matched the writer.

Two separate storage probes, not agent sends:

- On a private copy of the 731-commit session, appending 48 revisions
  with unchanged content grew live RSS by 32.8 MiB before and 2.4 MiB
  after. No restart was needed to share the newly written entries.
- Over 400 synthetic revisions with 512 values, one key changing every
  second revision, 256 archive references and a growing chunk list, RSS
  growth fell from 296 to 3.2 MiB. The lookup costs CPU: median commit
  time went from 12.3–12.5 to 13.0–13.8 ms. The retained journal size
  stayed identical. These results depend on repetition, not just length.

### W1: standalone Windows storage preview · 2027-01-02

**Development only, in a disposable, trusted local home.** W1 allowed
`windows_preview=True` on `Journal.create`, `Journal.open` and `read_session`
for isolated generated-ID tests. This still works independently of the
host preview below. Do not point different runtimes at the same live store.

This tests the existing v9 wire format, FIFO, verification and retry
protocol, not a new format. On fixed local NTFS and ReFS the adapter:

- Checks the owner and a narrow set of private DACLs from Python's
  `mkdir(0o700)`. Rejects reparse points below the trusted home, checks
  component spelling and holds directory handles without delete sharing.
  Uses persistent `LockFileEx` byte-range locks, not PID-based takeover.
- Syncs staged files, hard-links immutable dependencies without overwrite
  and requires `FlushFileBuffers` on their directories before switching
  `session.json`. Readers share delete. The writer uses `FileRenameInfoEx`
  with replace and POSIX semantics, never delete-then-rename. An incompatible
  external reader can block the switch even after bounded sharing retries.
- Acknowledges only after a successful final directory flush. On uncertain
  publication retry the **original** batch: verify and republish an already
  visible tip, or retry from the unchanged old prefix.

The native tests kill the writer after object linking, after segment
linking and after manifest replacement, before each respective directory
flush. These are **process termination** tests, not power-loss tests.
A successful Windows directory flush does not establish equivalent
persistence to POSIX directory fsync. Nor are component checks on paths
a defense against a malicious same-user process mutating the namespace
in place.

Run with native Windows Python in a scratch environment, setting `TEMP`
and `TMP` to the test volume. Tested with CPython 3.15.2 as a standard user:

```powershell
uv run --no-sync python -m pytest -q tests/unit/fast_agent/session/journal/test_windows_storage.py
```

### W2–W5: opt-in native Windows host · 2027-01-02

This historical stage used two preview switches, retired in W6. No wire
change or fallback on a storage failure.

- The manager, dedicated host, children and maintenance use one lock
  namespace. Case aliases contend even before a session exists; only the
  exact stored spelling is accepted. Byte-range locks persist as files,
  not as ownership. A reader pins the retention lock through its last
  immutable read. Exclusive deletion keeps this lock outside the target.
  V8 keeps its existing lock protocol, but preserves the Windows namespace
  marker so passive probes can see active v8 owners.
- Replays still validate the authoritative graph. Journal checkpoint keys
  are private, separate from PTC, under `XDG_STATE_HOME` or `LOCALAPPDATA`.
  Unsafe or missing caches do not prevent full replay. Migration pins v8
  inputs and checks the v8 lock byte. Preview creates nothing; apply may
  provision coordination files in `.locks`, not rewrite v8 checkpoints.
- Terminal hints do not grant a lease. The exclusive ACP endpoint reserves
  a separate output descriptor for the protocol. Local PTC remains POSIX
  only. Windows journal chat does not implicitly request it.
- Process interruption, ACL rejection, alias and junction rejection,
  migration, maintenance, key handling, terminal recovery, real ACP pipes,
  offline chat and resume tested on NTFS and ReFS. With shared-delete
  readers the old manifest can lose the inherited-ACE flag when retired;
  the reader still verifies the same three principals and grants. Directories
  must propagate private permissions to children.

### W6: one session runtime · 2027-01-02

Use the same journal on POSIX and [native Windows](../docs/guides/sessions.md#native-windows).
The Windows support boundary is **process interruption**, not a certified
power-loss guarantee. Check ownership and filesystem capabilities before
writing. A failure is an error, not a reason to select another writer.

Old formats are copy-only inputs. Ordinary unpinned CLI resume can upgrade
one eligible checkpoint on a miss; it reports the copy and pins the instance.
Migration builds a complete private journal before publishing the public ID.
An interrupted pending publication is rechecked against the original before
retry. An already published receipt prevents resurrection after deletion.
Managers, ACP and terminal pointers only open journals. No format flag or
environment variable can re-enable the legacy writer.
