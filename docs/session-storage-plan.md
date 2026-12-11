# Session Storage Architecture Review, State Machines & Refactoring Plan

**Date:** 11 December 2026  
**Branch Context:** `feat/live-tui` (pre-release stabilization for `--live` TUI + stepping stone toward streaming session / ATIF events)  
**Primary Scope:** `src/fast_agent/session/` (23 modules, 11,537 LOC), `tests/unit/fast_agent/session/` (19 `.py` files, 11,006 LOC), and caller/test boundaries across `hooks/`, `commands/`, `cli/runtime/`, `acp/`, `agents/`, `integrations/`, `tools/`, `core/`, and `ui/` (26 external `src/` files and 43 test files referencing `SessionInfo` / `.info` / `get_session`).

---

## Part I: Overall Architecture, Root-Cause Review & Defect Inventory

### 1.1 Current Footprint & Recent Churn Post-Mortem

The `fast_agent.session` package currently spans **11,537 lines**, dominated by two subsystems:
1. **`session_manager.py` (2,595 LOC)** — a central god-module mixing seven distinct concerns:
   - Persistence coordinator, save queue, OS locks, leases & atomic I/O (`401-878`, `1041-1093`, `1178-1342`, `2248-2300`, `2370-2413`, `2504-2535` — **825 LOC / 31.8%**)
   - CRUD, fork, hydration/resume & file copying (`1343-1440`, `1701-2122`, `2188-2247` — **580 LOC / 22.4%**)
   - Child sessions, `hc` hierarchy & terminal pointers (`1441-1644`, `2301-2369`, `2414-2503` — **363 LOC / 14.0%**)
   - Metadata mutators & compatibility merge shims (`879-1040`, `1094-1177` — **246 LOC / 9.5%**)
   - Path/ID sanitization, previews & windowing helpers (`96-298`, `365-400` — **239 LOC / 9.2%**)
   - Index, listing, pruning & ordinal resolution (`1645-1700`, `2123-2187` — **121 LOC / 4.7%**)
   - Imports, DTOs & process-global singleton (`1-95`, `299-364`, `2536-2595` — **221 LOC / 8.5%**)
2. **Supporting persistence & trace export modules:** `snapshot.py` (1,435 LOC), `hydrator.py` (1,227 LOC), `subagent_runs.py` (476 LOC), `locking.py` (229 LOC), `terminal_pointers.py` (200 LOC), `identity.py` (126 LOC), and the trace export subsystem (`trace_exporter.py`, `trace_export_{common,atif,codex,hf,models,errors}.py`, `atif_models.py`, `trajectory.py` — **4,426 LOC / 38.4% of the package**).

Across four commits in ~3 hours (`4e0838b61` → `3b6fd440f` → `ec01a29fa` → `746ccaf05`), `session_manager.py` grew from **1,987 to 2,595 lines (+608 net / ~1,380 gross insertions)** alongside 1,219 lines of concurrency regression tests:
- `4e0838b61`: Added `wait_for_history_save()` + `close_terminal_binding_after_saves()` after exit hit `SessionCheckpointBusyError`.
- `3b6fd440f`: Split `save_history` into off-lock `.staging/` writes + synchronous commit under `checkpoint` lock; added manual commit-time field merging so sync mutators would not collide or get clobbered.
- `ec01a29fa`: Added `_SessionPersistenceState`, `incarnation`, `pending_saves`, `deleted`, `retained`, `_release_state_lease`, `_invalidate_session_state`, 1.0s async commit-lock retry, and cancellable thread writes.
- `746ccaf05`: Added `_PreparedSaveRequest` (freeze before FIFO), re-keyed states by resolved directory across `_session_states` + `_live_states` (`WeakValueDictionary`), added `_is_directory_user_visible`, and added terminal invalidation on `close`/`release` with pending writers.

#### On-Disk Layout

```text
<fast-agent-home>/sessions/                          # SessionManager.base_dir
├── .locks/                                          # SessionLockStore (locking.py:126-193)
│   ├── <lock_key>.owner.lock                        # Exclusive FileLock for session ownership
│   ├── <lock_key>.owner.json                        # SessionOwner diagnostic JSON (host, pid, started_at, token, surface)
│   ├── <lock_key>.checkpoint.lock                   # Serializes session.json + history commits & forks
│   └── <lock_key>.subagents.lock                    # Serializes child creation/deletion under a parent
├── .staging/                                        # Off-lock staging (session_manager.py:608-614, 2061-2063)
│   ├── .<session_id>.<filename>.tmp-*               # Staged history / PTC store files
│   └── <new_session_id>-<token>/                    # Staged fork directory before atomic dir replace
└── <session_id>/                                    # YYMMDDHHMM-<6-char> or explicit ACP id
    ├── session.json                                 # SessionSnapshot (schema_version=8), atomically replaced
    ├── history_<sanitized_agent>.json               # Current agent transcript (PromptMessageExtended list)
    ├── history_<sanitized_agent>_previous.json      # 1-generation backup rotated on save
    ├── ptc_store_<sanitized_agent>.json             # SandboxStore persisted store() values
    ├── trajectories/                                # TrajectoryRecord JSONs for use_history=False runs
    └── children/<child_session_id>/                 # Recursive nested subagent & hc child sessions

$XDG_RUNTIME_DIR/fast-agent/hc-terminals/<core_id>/<terminal_id>.json  # Runtime pointer for hc child nesting
```

---

### 1.2 Four Root Causes of Architectural Spaghetti

1. **Unfinished Dual Data Model (`SessionInfo` vs. `SessionSnapshot`)**
   `snapshot.py:350-351` kept `SessionInfo` (`metadata: dict[str, Any]`) as a temporary compatibility view when introducing `SessionSnapshot`. Because `SessionInfo` was never retired, every `Session` handle holds its own mutable `self.info: SessionInfo` in memory while `session.json` stores `SessionSnapshot` on disk. Every mutator loads `SessionSnapshot`, mutates `self.info`, projects `self.info` back into a partial `SessionSnapshot` (`snapshot_from_session_info`), and merges them (`_merge_compatibility_continuation`)—causing data loss whenever multiple handles or paths touch the same session.
2. **`SessionManager` Conflates a Workspace Store with a Single-Slot `current_session` Pointer**
   Single-session hosts (CLI, Classic TUI, Live TUI) rely on `manager.current_session`, while multi-session hosts (ACP server with `retain_multiple=True`, concurrent subagents) share one `SessionManager` per workspace. Callers are forced into `if context.acp:` special cases, and wherever a caller forgets, concurrent sessions clobber each other.
3. **Unleased `Session` Handles (`get_session` / `list_child_sessions`) + Implicit Temporary Leases (`retain=False`) + Dual Sync/Async Mutators**
   `get_session()` (18 call sites across 11 `src/` files) and `list_child_sessions()` construct full `Session` objects with **no OS lease**. Calling mutators on those handles silently acquires and drops a temporary OS lease (`retain=False`). Meanwhile, `save_history()` is `async` (`save_lock` + 1.0s async `checkpoint` lock retry), while `set_title`, `set_pinned`, `set_last_user_prompt`, `set_execution_status`, `set_terminal_attachment`, `persist_receipt_watermark`, `_save_metadata`, `fork_session`, `delete_owned_session`, `_activate`, and `close` are synchronous (`timeout=0`, bypassing `save_lock`). Supporting detached handles + sync/async races forced `_session_states`, `_live_states`, `retained`, `pending_saves`, `deleted`, `incarnation`, and 75 lines of manual commit-time field merging.
4. **Unlayered God-Module & Multi-File Non-Atomic Commits**
   `session_manager.py` participates in runtime lazy-import cycles (`session_manager.py <-> snapshot.py <-> history_agent.py`, `session_manager.py -> hydrator.py`, `session_manager.py -> identity.py`, plus `TYPE_CHECKING` back-edges from `subagent_runs.py` and `trajectory.py`) patched via function-body imports, and commits `history_<agent>.json`, `ptc_store_<agent>.json`, and `session.json` via separate non-transactional file operations.

---

### 1.3 Verified Defect & Hazard Inventory

#### Critical / P0 — Live Data Corruption, Broken Leases & Cross-Session Races

| ID | Defect | Location(s) | Mechanism & Impact |
|---|---|---|---|
| **P0-1** | **Stale `Session.info` overwrites fresh `session.json` metadata & continuation fields** | `session_manager.py:884-891, 952-962, 1101-1126, 1152-1175`; `identity.py:126`; `tools/codex_web_search.py:148` | `_save_history_transaction` updates only 5 keys on the saving handle's `self.info.metadata` (`803-827`) and never updates `git`, `agent_name`, `cwd`, or sibling handles. Subsequent `set_title` / `set_pinned` / `set_last_user_prompt` call `_merge_compatibility_continuation(snapshot, snapshot_from_session_info(self.info))`, overwriting fresh `git`, `active_agent`, `cwd`, and `agents[k].history_file` on disk with stale `self.info` data. `_save_metadata_locked()` (`889`, called by `identity.py:126` and `codex_web_search.py:148`) replaces `snapshot.metadata = updated.metadata`, wiping `title`/`pinned`/`last_user_prompt` written via any other handle. |
| **P0-2** | **Queued multi-agent save #2 rolls back sibling agents committed by save #1** | `session_manager.py:528-535, 839-847`; `snapshot.py:478, 499` | `_capture_save_request` calls `capture_session_snapshot` **before** `state.save_lock`, reading pre-save-#1 `session.json` for all agents in `agent_registry`. When save #2 (Agent B) commits after save #1 (Agent A), `merged_agents.update(prepared_snapshot.continuation.agents)` (`840`) overwrites Agent A's newly committed `history_file` and `ptc_store_file` with stale pre-save-#1 values. |
| **P0-3** | **ACP `resolve_session_for_save` activates an unowned handle and drops `current_session` + lease every turn** | `identity.py:63-66`; `session_manager.py:595-597, 1091-1092, 1269-1270, 2386-2391` | When an ACP session exists on disk, `resolve_session_for_save` calls `manager.get_session(acp_session_id)` (no owner lease) + `manager.set_current_session(...)` → `_activate()`. Because `state.lease is None`, `state.retained` stays `False`. `_stamp_identity_metadata` and `save_history()` acquire a temporary lease (`retain=False`) and call `_release_state_lease()` on exit—releasing the OS lock between turns and setting `self._current_session = None` (`1270`). |
| **P0-4** | **ACP `/session new` silently fails to replace its own leased session and reloads old history** | `acp/slash/handlers/session.py:167-177`; `commands/session_runtime.py:88-90`; `session_manager.py:1416-1425, 1760-1762` | `SessionManagerCommandRuntime.create_session(replace_existing=True)` calls `manager.delete_session(session_id)` (ignoring `False` returned because this manager holds the lease at `1761-1762`) and then `create_session_with_id(session_id)`, which reloads the existing directory with old history files and old title on disk while clearing in-memory history. |
| **P0-5** | **Concurrent ACP sessions clobber each other via shared `manager.current_session`** | `acp/slash/handlers/session.py:130-207`; `agents/subagent_tool.py:839-868` | ACP `/session pin`, `/session unpin`, and `/session fork` act on `manager.current_session` rather than `handler.session_id`; `/session resume <other>` switches `manager.current_session` while `acp_context.session_id` stays fixed; `subagent_tool._create_child_session` (`852`) links child sessions to `manager.current_session` (or global `get_active_session_manager()`). |
| **P0-6** | **Live TUI `WorkbenchApp` runs idle `/session` commands outside `TurnOwner`** | `ui/live/workbench_app.py:1992-2011` vs `ui/live/stream_session.py:2505`; `ui/live/controller.py:1285-1309` | `StreamSession` routes idle slash commands through `TurnOwner.start(...)`. `WorkbenchApp` runs idle slash commands via `self.run_worker(..., exclusive=False)` outside `TurnOwner`, allowing background wakes or rapid submits to start a turn mid-hydration/mid-switch. Note also two parity gaps in `controller.execute_turn` (`1285-1309`) vs `_handle_slash_command` (`2287-2305`) that must be reconciled when routing through `TurnOwner`: `execute_turn` currently drops `outcome.requeue_text`, returns `0` on `outcome.should_exit` without exiting `WorkbenchApp`, and omits the `is_leading_file_mention` guard on `#`. |

#### High / P1 & Medium / P2 Hazards

- **P1-1 — Missing-file rotation window, un-fsynced history writes & premature cache updates** (`session_manager.py:758-865`, `history/history_exporter.py:25-27`):
  - `current_path.replace(previous_path)` (`762`) runs before `history_tmp.replace(current_path)` (`763`), creating a window where `history_<agent>.json` does not exist on disk (lock-free `hc` usage readers see `FileNotFoundError` / 0 usage; crash leaves missing history).
  - `HistoryExporter.save` never calls `os.fsync()` (unlike PTC store and `session.json`) and performs a redundant double temp-rename.
  - `self.info` (`756, 794-827`) and `saved_ptc_stores` (`777`) mutate *before* `_write_snapshot(snapshot)` (`864`).
- **P1-2 — Sync `timeout=0` checkpoint locks, `is_owned()` exclusive-lock probe & bare-ID child lock collisions** (`locking.py:161-171, 183`, `session_manager.py:1086, 1216-1220, 1558, 1569, 2041, 2379`, `cli/runtime/hc_recovery.py:414`, `session/subagent_runs.py:114, 418`):
  - All sync checkpoint lock callers use `timeout=0` with zero retry, raising `SessionCheckpointBusyError` against brief commits.
  - `SessionLockStore.is_owned()` acquires `LOCK_EX | LOCK_NB` on unowned sessions, causing concurrent `acquire_owner(timeout=0)` calls to spuriously fail with `SessionBusyError` and risking POSIX `fcntl` lock-drop on NFS/FUSE mounts.
  - `_lock_id_for_dir` intentionally ignores `directory` (`1216-1220`) because 4 cross-process/child call sites pass bare `session_id: str` instead of a session directory (`hc_recovery.py:414`, `session_manager.py:1558, 1569`, `subagent_runs.py:114, 418`). This collides across nested child directories with identical IDs, while changing `_lock_id_for_dir` without migrating all 4 sites would make nested `hc` children appear unowned (`"interrupted"`). `.locks/*` files are also never GC'd.
- **P1-3 — Ordinal index mismatch** (`commands/session_summaries.py:42`, `ui/prompt/completer.py:726` vs. `commands/handlers/sessions.py:370`, `session_manager.py:2148`):
  - `/session list` and completion filter `include_empty=False`, while `/session delete <N>` and `_resolve_session_name(<N>)` use `include_empty=True`—operating on the wrong session whenever an empty startup session exists.
- **P1-4 — `hc` receipt watermark precedence & fork leak** (`session_manager.py:849-854`, `snapshot.py:647-678`):
  - `_save_history_transaction` evaluates `existing_snapshot.analysis.receipt_watermark or session_receipt_watermark(self) or {}` (inverting `snapshot.py:507-510` and treating `{}` as falsy); `clone_session_snapshot_for_fork` leaks parent `receipt_watermark` into forks.
- **P1-5 — Hydration corrupt-snapshot fallback, event-loop `git` blocking & non-`LlmDecorator` prompt/task edge cases** (`hydrator.py:153-189, 221-246, 268-289, 518-550, 1088, 1152-1170`, `git_metadata.py:47-55`):
  - Corrupt `session.json` fallback (`1162-1170`) defaults `execution.resumable=True` (bypassing `NonResumableSessionError`).
  - `capture_git_metadata` runs up to 5 synchronous `git` subprocesses (`timeout=2` each) on the asyncio event loop during hydration (`156, 232`) and save capture (`session_manager.py:528`).
  - **Prompt ordering subtlety:** `_restore_agent_prompt` (`289`) *must* remain **after** `_restore_agent_model` (`525` → `llm_decorator.py:570`) and `_restore_mcp_attachments` (`544` → `mcp_agent.py:708`), because both re-render `_instruction_template` and overwrite `agent.instruction`. On `LlmDecorator`, `set_instruction(resolved_prompt)` (`llm_decorator.py:369-377`) already updates `_default_request_params.system_prompt` and `_llm.default_request_params.system_prompt`, whereas non-`LlmDecorator` `AgentProtocol` implementations keep the pre-restore `params.system_prompt` stamped at `1088` unless `_restore_agent_request_settings` runs after `_restore_agent_prompt` (or `_restore_agent_prompt` syncs `default_request_params.system_prompt`).
  - **Task reset subtlety:** Real `McpAgent.reset_events()` (`mcp_aggregator.py:4178-4186`) *already* resets `_tasks` when `self._tasks is not None`. However, non-`EventResettableAgent` `McpAgentProtocol` stubs skip task reset—and touching `agent.aggregator.tasks` unconditionally (`mcp_aggregator.py:3985`) must be avoided because `.tasks` lazily allocates `McpTaskManager` and registers a wake source; check `agent.aggregator.has_tracked_tasks()` before resetting.
- **P1-6 — Loop-bound `asyncio.Lock` & split-brain `SessionManager`s** (`session_manager.py:408, 2007, 2544-2549`, `context.py:235-242`, `core/harness_persistence.py:97-107`):
  - `save_lock` (`asyncio.Lock`) permanently binds `_loop` on first contention; `initialize_context(store_globally=False)` unconditionally calls `set_session_manager()` (closing the active global manager); normal CLI startup instantiates 3 separate `SessionManager`s (`runtime`, throwaway startup helpers, and `harness`).
- **P1-7 — Trace export & trajectory write safety** (`trace_export_codex.py:1171-1174`, `trace_export_atif.py:1229-1230, 1764-1775`, `trace_exporter.py:257-259`, `trajectory.py:97-116`):
  - `CodexTraceWriter.write` truncates `output_path` in place; `write_atif_trajectory` and `_save_trajectory_record_sync` leak `.tmp` files on error and skip `fsync`; `trajectory.py:99` `mkdir` can resurrect deleted session dirs; `trace_exporter.py:257` lacks `is_relative_to` path-containment validation.
- **P2 — Lifecycle, timestamp & hygiene hazards:**
  - `close_terminal_binding_cleanly` (`2347-2356`) clears `_terminal_binding` and unlinks the runtime pointer *before* persisting `active=False` to `session.json`; `terminal_pointers.py:121` uses a PID-only `.tmp` name + post-write `chmod`.
  - Naive local vs. aware UTC `datetime` mix: `snapshot.py:681-684` strips tzinfo to naive while `SessionTerminalAttachmentSnapshot.updated_at` uses aware UTC, causing `TypeError` in `find_interrupted_terminal_session` (`2491-2495`, which also parses every `session.json` 3×) and mismatching `expected_updated_at` in `retire_terminal_binding` (`2445`). Display formatters (`formatting.py:90`, `session_resume.py:188`) also call `.strftime(...)` directly assuming local wall-clock time.
  - Live TUI omits `report_current_session()`; ACP `session/load` omits `resume_durable_processes`; `list_sessions(include_empty=False)` (`1664`) allocates throwaway `Session` objects instead of using `_is_directory_user_visible()`.

---

## Part II: Guiding Type Model, State Machines & Load-Bearing Invariants

Every refactoring decision and every test in Part III is driven by **one strict value-vs-capability type split**, **four explicit state machines**, and **ten non-negotiable invariants**. No compatibility shims or dual representations remain.

### 2.1 Value vs. Capability Type Model (No Unowned Mutable Handles)

Today `Session` is returned both for leased active sessions (`create_session`, `load_session`) and for unleased reads (`get_session`, `list_child_sessions`). Separating **immutable read values** from **leased capability handles** eliminates implicit temporary leases (`retain=False`) at the type level:

| Type | Kind | OS Lock Held | Responsibility & Consumers |
|---|---|---|---|
| **`SessionSnapshot`** | Validated Pydantic model (`schema_version=8`) | None | Sole in-memory and on-disk representation of `session.json`. All timestamps are timezone-aware UTC (`UtcDatetime`); exposes pure derived properties (`.display_title`, `.is_pinned`, `.history_files`, `.is_empty`). |
| **`StoredSession`** | Frozen value dataclass `(directory: Path, snapshot: SessionSnapshot)` | None | Returned by `read_session()`, `list_sessions()`, `list_child_sessions()`, and `find_interrupted_terminal_session()`. Consumed by read-only paths (`formatting.py`, `subagent_runs.py`, `herdr_session.py`, `harness_startup.py`, `trace_exporter.py`, `fork_session` source reads, and `SessionHydrator` transcript/state inspection). **Zero mutator methods.** |
| **`Session`** | Leased capability handle (`OwnedSession`) | Exclusive `owner.lock` while `state != CLOSED` | Constructed *only* by `create_session*`, `load_session`, `create_child_session(acquire_owner=True)`, `create_hc_child_session`, and `fork_session` (for the newly created fork). Sole owner of `save_history()`, `patch_snapshot()`, `save_trajectory_record()`, `close_cleanly()`, `abort()`, and `delete()`. |

- **Unowned one-shot mutations** (`/session pin <other>`, `/session title <other>`, `retire_terminal_binding`, `delete_session_result(<other>)`, non-leased child creation under a parent's `subagents.lock`) execute through `manager.patch_unowned(target_dir_or_id, fn)` / `manager.delete_session_result(...)`, which acquires `owner.lock` + `checkpoint.lock`, commits atomically, and releases both locks **inside one `with` block without ever constructing or returning a detached `Session`**.

---

### 2.2 Four Orthogonal State Machines (Replacing the Boolean Soup)

Today `_SessionPersistenceState` encodes lifecycle via `(lease) × (retained) × (pending_saves) × (deleted) × (_session_states vs _live_states)` ($2^5$ states). Decomposing into four orthogonal machines makes illegal states unrepresentable.

#### Machine A: Owned `Session` Handle Lifecycle

```mermaid
stateDiagram-v2
    [*] --> OPEN : create*() / load_session() / fork_session()<br/>[acquire OS owner.lock + load/init session.json]
    OPEN --> OPEN : save_history() / patch_snapshot() / save_trajectory_record()
    OPEN --> DRAINING : await close_cleanly()<br/>[reject new saves; flush queued saves;<br/>commit terminal active=False & hc completed]
    OPEN --> ABORTED : abort() / delete()<br/>[cancel queued & staged saves;<br/>if delete: acquire checkpoint+subagents locks & rmtree]
    DRAINING --> ABORTED : abort() / delete()
    DRAINING --> CLOSED : queue drained & final patch committed -> release owner.lock
    ABORTED --> CLOSED : in-flight writer unwound -> release owner.lock
    CLOSED --> [*]
```

| Current State | Operation / Event | Guard | Atomic Transition & Side Effects | Next State |
|---|---|---|---|---|
| *(none)* | `create*` / `load_session` | `acquire_owner(dir)` succeeds | Write/read `session.json`; register in `manager._owned_by_dir[dir]` | `OPEN` |
| `OPEN` | `save_history` / `patch_snapshot` / `save_trajectory` | — | Capture Stage-1 payload and enqueue on `_SaveGate` (or run Stage 3–4 patch) | `OPEN` |
| `OPEN` | `await close_cleanly()` | — | Flip `OPEN → DRAINING` under `_state_lock`; await `_SaveGate` drain; while still `DRAINING`, commit `terminal_attachment.active=False` + `hc` `completed` *before* unlinking terminal pointer; release `owner.lock`; pop `_owned_by_dir` | `CLOSED` |
| `DRAINING` | `await close_cleanly()` | — | Join in-flight close barrier (idempotent) | `CLOSED` |
| `OPEN` / `DRAINING` | `abort()` / `release_session()` | — | Flip `→ ABORTED`; set cancellation flag on staged writers & cancel queued `_SaveGate` futures; await active writer exit (or release immediately if idle); release `owner.lock`; clear `saved_ptc_stores` | `CLOSED` |
| `OPEN` / `DRAINING` | `delete()` / `delete_owned_session()` | No live child owns `<dir>/children/*` | Flip `→ ABORTED`; cancel queued/staged writers; wait for active commit exit; under `checkpoint.lock` + `subagents.lock`, `rmtree(dir)` and GC `.locks/<key>.*`; release `owner.lock` | `CLOSED` |
| `DRAINING` / `ABORTED` / `CLOSED` | New `save_history()` | — | Reject immediately (return `None` when `ABORTED`/`CLOSED`; raise `SessionClosedError` on `patch_snapshot` / `save_trajectory`) — **zero disk I/O** | *(unchanged)* |

---

#### Machine B: Persistence, Patch & Fork Transaction Pipeline

```mermaid
stateDiagram-v2
    [*] --> CAPTURED : save_history() on OPEN handle<br/>[sync, 0 disk I/O, 0 subprocesses]
    CAPTURED --> STAGED : acquire _SaveGate turn<br/>[worker thread: git capture (if !checkpoint) +<br/>write & fsync .staging/ history + PTC temps]
    STAGED --> COMMITTING : acquire OS checkpoint.lock (bounded retry)<br/>[sync, 0 awaits: re-check state in {OPEN, DRAINING},<br/>read session.json, non-destructive history rotate,<br/>replace staged files, fsync + replace session.json]
    COMMITTING --> COMMITTED : session.json os.replace succeeded<br/>[advance self._snapshot + saved_ptc_stores]
    CAPTURED --> CANCELLED : task cancelled / handle ABORTED
    STAGED --> CANCELLED : error / task cancelled / handle ABORTED<br/>[unlink .staging/ temps; session dir untouched]
    COMMITTING --> FAILED : OSError before session.json replace<br/>[unlink remaining .staging/ temps; memory caches untouched]
```

**Strict Stage-Ownership Matrix:**

| Stage | Locks Held | Permitted Reads | Permitted Writes | Explicitly Forbidden |
|---|---|---|---|---|
| **Stage 1 (`CAPTURED`)** | `_SaveGate._state_lock` (ns) | In-memory `agent` messages, `agent.name`, usage, context, `ptc_store.to_state()`, `resolved_prompts`, `session_receipt_watermark` | Allocate frozen `_CapturedSaveRequest` | Reading `session.json`; iterating sibling `agent_registry` history filenames from stale cache; shelling out to `git` |
| **Stage 2 (`STAGED`)** | Per-handle `_SaveGate` slot (no OS lock) | Worker-thread `capture_git_metadata` (`if not checkpoint`) | `atomic_stage_file` + `os.fsync` into `<sessions>/.staging/` | Touching `<session_dir>/*`; mutating `self._snapshot` or `saved_ptc_stores` |
| **Stage 3 (`COMMITTING`)** | Per-handle `_SaveGate` + OS `checkpoint.lock` (bounded retry) | `session.json` (single authoritative read); verify `handle.state in {OPEN, DRAINING}` | 1. Copy/hardlink `history_<agent>.json → .prev.tmp` + `os.replace → _previous.json` *(before replacing current)*<br/>2. `os.replace(history_tmp, history_<agent>.json)`<br/>3. `os.replace(ptc_tmp, ptc_store_<agent>.json)` (or `unlink`)<br/>4. Update **only** `continuation.agents[agent_name]`, `metadata` previews, `analysis`, and `last_activity`<br/>5. `atomic_write_bytes` (`fsync` + `os.replace`) `session.json` | `await` points; overwriting sibling `continuation.agents[other]`'s `history_file` / `ptc_store_file` |
| **Stage 4 (`COMMITTED`)** | Per-handle `_SaveGate` | Newly written `SessionSnapshot` | Advance `self._snapshot = committed_snapshot` and `saved_ptc_stores[agent_name] = (weakref(store), rev)` | Mutating caches if Stage 3 raised |

- **Synchronous `session.patch_snapshot(fn)`:** Verifies `state in {OPEN, DRAINING}` (allowing final `close_cleanly()` patches while rejecting `ABORTED`/`CLOSED`), acquires bounded-retry `checkpoint.lock`, loads `session.json`, applies `fn(draft)`, validates, atomically writes + `fsync`s `session.json` (**Stage 3**), and updates `self._snapshot = draft` (**Stage 4**).
- **Fork transaction (`fork_session`):** Acquires **only** source `checkpoint.lock` (with bounded retry—never requiring source `owner.lock`, so live or elsewhere-owned sessions can be forked safely), acquires new `owner.lock` for `new_session_id`, copies history + PTC files into `.staging/<new_id>-<token>/` with `fsync`, writes `clone_session_snapshot_for_fork(...)` (clearing `mcp_tasks`, `execution`, and `analysis.receipt_watermark`), atomically renames `.staging/<new_id>-<token>/ → <sessions>/<new_id>/`, and returns the new `OPEN` `Session`.

---

#### Machine C: `_SaveGate` (Loop-Safe Per-Handle FIFO & Drain Coordinator)

Replaces `save_lock: asyncio.Lock` (which permanently binds `_loop` on contention — **P1-6**), `pending_saves: int`, and the `while pending_saves > 0: sleep(0)` spin loop:

```mermaid
stateDiagram-v2
    [*] --> IDLE : handle OPEN
    IDLE --> BUSY : enter_save() acquires active slot immediately
    BUSY --> BUSY : enter_save() appends (running_loop, Future) to FIFO;<br/>exit_save() wakes head waiter via loop.call_soon_threadsafe
    BUSY --> IDLE : exit_save() with empty FIFO -> notify drain_waiters
    IDLE --> CLOSED_GATE : begin_drain() -> finalize_close() / abort()
    BUSY --> DRAINING_BUSY : begin_drain() [rejects new enter_save(); drains FIFO]
    DRAINING_BUSY --> CLOSED_GATE : last queued writer exits -> wake drain_waiters
    BUSY --> ABORTING_BUSY : abort() [cancels all queued waiter Futures; sets cancel_event]
    DRAINING_BUSY --> ABORTING_BUSY : abort()
    ABORTING_BUSY --> CLOSED_GATE : active writer exits -> wake abort_waiters
```

- **Mechanics (~45 LOC):** Uses one `threading.RLock` guarding `(handle_state, active: bool, waiters: deque[tuple[AbstractEventLoop, asyncio.Future[None]]], drain_waiters: list[...], cancel_event: threading.Event)`. Each contending coroutine creates its `Future` on *its own* `asyncio.get_running_loop()`, so sequential or cross-loop calls never bind a persistent loop reference.

---

#### Machine D: Host Session Binding (`SessionSlot` vs. `LiveSessionRegistry`)

```mermaid
stateDiagram-v2
    [*] --> EMPTY
    EMPTY --> ACTIVE : create / load / resume under TurnOwner<br/>[bind OwnedSession; publish terminal pointer & Herdr metadata]
    ACTIVE --> SWITCHING : /session new | resume | fork | delete-current under TurnOwner<br/>[1. await old.close_cleanly() (drains saves + marks active=False + unlinks pointer)]
    SWITCHING --> ACTIVE : 2. reset agent runtime state -> hydrate/create new OwnedSession<br/>[3. publish new terminal pointer + report_current_session()]
    SWITCHING --> EMPTY : switch failed -> surface error; no dangling unleased session
    ACTIVE --> CLOSING : host shutdown<br/>[await current.close_cleanly()]
    CLOSING --> EMPTY
```

- **Single-session hosts (CLI, Classic TUI, Live TUI):** Serialize all turn execution and `/session` mutations through `TurnOwner` so background wakes (`hc`, MCP events/tasks) cannot interleave with `SWITCHING`.
- **Multi-session ACP (`retain_multiple=True`):** Maps `acp_session_id -> OwnedSession` in `ACPSessionState` / `LiveSessionRegistry`. ACP slash handlers and subagent spawning resolve the session via explicit `acp_session_id`, never `manager.current_session`.

---

### 2.3 Ten Load-Bearing Invariants Driving Refactoring & Tests

Every invariant below is an executable contract: refactoring PRs must preserve it, and **WP-0** tests assert it directly.

| ID | Invariant | Enforced By | Verified By (WP-0) |
|---|---|---|---|
| **INV-1** | **Single Typed Schema & UTC/Local Boundary:** `SessionSnapshot` is the sole session model (`SessionInfo` does not exist). All persisted/in-memory `datetime`s on `SessionSnapshot` are timezone-aware UTC (`UtcDatetime`); legacy naive `session.json` timestamps are interpreted in local timezone on load and normalized to UTC; UI formatters convert `.astimezone()` to local wall-clock time at display boundaries only. | `snapshot.py`, `formatting.py`, `session_resume.py` | Unit round-trip & tz-offset tests + `rg "SessionInfo"` zero-hit gate |
| **INV-2** | **Handle–Lease Bijection:** `session.state in {OPEN, DRAINING, ABORTED}` $\iff$ `session` holds an exclusive OS `SessionOwnerLease` in `manager._owned_by_dir`. Unowned reads return `StoredSession` (`(directory, SessionSnapshot)`), never `Session`. | `Session`, `StoredSession`, `SessionManager` | Fuzzer lease-exclusivity oracle + multi-process contention suite |
| **INV-3** | **Monotonic Forward Lifecycle & Terminal Silence:** `OPEN → DRAINING \| ABORTED → CLOSED` transitions are strictly forward. Once `ABORTED` or `CLOSED` (or deleted), zero bytes or `mkdir` calls ever touch `<session_dir>` (including `trajectories/`) and `.staging/` leaves zero temp files. | `_SaveGate`, `Session`, `trajectory.py` | Fuzzer cancel/abort/delete interleavings + `.staging/` emptiness check |
| **INV-4** | **Stage Isolation & Sibling-Agent Preservation:** Stage 1 (`CAPTURED`) performs zero disk I/O and zero `git` subprocess calls. Stage 3 (`COMMITTING`) is the sole `session.json` read-modify-write point and updates *only* `continuation.agents[saved_agent_name]`, preserving concurrent commits by sibling agents and external `patch_snapshot` calls. | `_capture_save_request`, `_commit_save_request`, `patch_snapshot` | Multi-agent queued save + concurrent `patch_snapshot` fuzzer oracle |
| **INV-5** | **Torn-Free, Non-Destructive File Replacement & `fsync`:** Every JSON/pointer write uses `atomic_write_bytes` (`NamedTemporaryFile` mode `0600` + `flush` + `os.fsync` + `os.replace` + `finally` unlink). History rotation copies/hardlinks `current → .prev.tmp → _previous` *before* `os.replace(history_tmp, current)`, so `history_<agent>.json` never transiently disappears. | `atomic_io.py`, `HistoryExporter`, `terminal_pointers.py`, `trace_export_*` | Subprocess `SIGKILL` crash loop + concurrent lock-free `hc` reader poll |
| **INV-6** | **Post-Commit Memory Advancement:** `self._snapshot` and `saved_ptc_stores` advance *only after* `session.json` `os.replace` succeeds (Stage 4). Failed/cancelled commits leave in-memory caches unchanged so the next save retries full state. | `Session._commit_save_request`, `Session.patch_snapshot` | Fault-injected `OSError` mid-commit unit tests |
| **INV-7** | **Directory-Identity Lock Keying & Non-Disruptive Liveness Probes:** `.locks/` keys derive from canonical path relative to `sessions_dir` (distinguishing `<root>` from `<parent>/children/<child>`). All lock APIs accept `Path` / `StoredSession` (never bare child `session_id: str`). In-process `_owned_by_dir` is checked before OS lock probes, `acquire_owner` / `checkpoint` use bounded retry, and `.locks/<key>.*` files are GC'd under lock on unowned deletion. | `locking.py`, `session_manager.py`, `hc_recovery.py`, `subagent_runs.py` | Nested `hc` grandchild liveness test + multi-process probe/acquire contention test |
| **INV-8** | **Clean-Close Persistence Ordering:** On clean close or session switch, `terminal_attachment.active = False` (and `hc` `execution.status = "completed"` when applicable) is committed to `session.json` *before* unlinking the runtime terminal pointer and *before* releasing `owner.lock`. | `close_cleanly`, `_activate` / `SessionSlot` | Crash-recovery ordering contract test |
| **INV-9** | **Receipt Watermark Monotonicity & Fork Isolation:** Explicit `persist_receipt_watermark(clean)` (including `{}`) and in-memory watermark updates take precedence over stale disk values (or merge per-child `max` on save); `clone_session_snapshot_for_fork` resets `analysis.receipt_watermark = {}`, `execution = SessionExecutionSnapshot()`, and `agent.mcp_tasks = []`. | `snapshot.py`, `Session` | Watermark reset/precedence + fork isolation contract tests |
| **INV-10** | **Host Turn Serialization & Explicit ACP Addressing:** Single-session hosts serialize all turns and idle `/session` commands through `TurnOwner` (preserving `requeue_text`, `should_exit`, and `#` file-mention semantics) and emit `report_current_session()` on every session mutation; multi-session ACP resolves every command, save, and subagent parent via explicit `acp_session_id` without touching shared `current_session`. | `workbench_app.py`, `controller.py`, `acp/slash/handlers/session.py`, `subagent_tool.py`, `identity.py` | `WorkbenchApp` wake-vs-`/session` race test + concurrent two-session ACP contract test |

---

### 2.4 Stepping Stone Toward Streaming Session Events & Live ATIF Trajectories

```mermaid
flowchart LR
    subgraph PreRelease["Pre-Release (This Plan)"]
        TYPED["Single Typed Funnel<br/>(SessionSnapshot + StoredSession;<br/>all mutations via leased Session)"]
        GATE["Ordered Per-Session Writer<br/>(OPEN -> DRAINING -> CLOSED<br/>+ _SaveGate FIFO)"]
        SNAP["Materialized Checkpoint<br/>(session.json + history_*.json)"]
        TYPED --> GATE --> SNAP
    end

    subgraph PostRelease["Post-Release Evolution"]
        EVENTS["Turn / Tool / PTC / Compaction /<br/>Subagent Lifecycle Events"]
        SINK["Append-Only SessionEventSink<br/>(events.jsonl / live ATIF steps)"]
        CKPT["Periodic Checkpoint Header<br/>(session.json + stream cursor)"]
        EVENTS --> SINK --> CKPT
    end

    GATE -. "same writer actor & ordering guarantee" .-> SINK
```

Moving to streaming session events and live ATIF trajectory writing requires:
1. **Zero untyped dict side-channels** (`session.info.metadata[...] = ...`), so every session mutation is an explicit typed event/patch (**INV-1**, **INV-4**).
2. **One strictly ordered, single-owner writer per session** (leased `Session` + `_SaveGate`, **INV-2**, **INV-3**), so monotonic step/event sequence numbers can be appended without out-of-band temporary-lease writers.

Establishing `SessionSnapshot` + `StoredSession` + leased `Session` + `_SaveGate` + `patch_snapshot` **now** lets post-release streaming persistence slot directly behind `_SaveGate` as an append-only `SessionEventSink` / live ATIF writer—without touching the 4,400-line post-hoc `trace_export_*` reconstruction code before shipping `--live`.

---

## Part III: Execution Plan — Pre-Release Refactoring vs. Post-Release Follow-Ups

### 3.1 The Release Cut Line

| Dimension | Pre-Release (`feat/live-tui` Ship Scope — Phase 1) | Post-Release Follow-Ups |
|---|---|---|
| **Primary Goal** | Enforce **INV-1..INV-10** and **Machines A–D** end-to-end; ship `--live` TUI on a race-free persistence core; delete `SessionInfo` & unleased `get_session()` completely | Stream session/ATIF events natively; finish store/slot/resume service split & package decomposition |
| **Type & Handle Model** | **`SessionSnapshot` + `StoredSession` (unowned value) + `Session` (leased handle)** across all callers & tests (`26` external `src/` files + `session_manager.py` + `43` test files; ~450+ LOC legacy shims deleted) | Split `SessionManager` into stateless `SessionStore` + `SessionSlot` + `InMemoryLiveSessionRegistry`; delete global `_session_manager` |
| **Concurrency & Locks** | `HandleState` (`OPEN → DRAINING \| ABORTED → CLOSED`), loop-safe `_SaveGate`, 4-stage commit pipeline, `atomic_io.py`, non-destructive history rotation, directory-keyed `.locks/` across all `hc`/child sites | Plug append-only `SessionEventSink` / live ATIF writer into `_SaveGate` |
| **Hydration & Surfaces** | `TurnOwner` serialization in `WorkbenchApp`, ordinal parity, ACP explicit `session_id` threading, hydration fail-closed & prompt/settings sync | Unify 3 resume flows into `SessionResumeService` + explicit `AgentSessionPersistence` protocol |
| **Trace Exporters** | Surgical safety patch (`atomic_write_bytes`, `is_relative_to`, corrupt trajectory guard, handle liveness check) | Move to `session/export/` and replace post-hoc `reconstruct_history` with event-stream projection |

---

### 3.2 Pre-Release Refactoring Plan (Invariant-Driven, Tests-First, 4 Work Packages)

> **Sequencing rule:** Build **WP-0** invariant tests first (marking currently failing cases `xfail(strict=True)`). Implement **WP-1** as one cohesive core rewrite of `session_manager.py` / `snapshot.py` / `locking.py` so `session_manager.py` is rewritten **once** (not twice across data-model and state-machine passes), followed immediately by **WP-2** caller/test migration and **WP-3** boundary fixes (independent **WP-3** fixes may also land in parallel in isolated `git worktree`s).

#### WP-0: Executable Invariant & State-Machine Test Suite First (`tests/unit/fast_agent/session/`)
1. **Deterministic Seeded State-Machine Fuzzer (`test_session_state_machine_fuzz.py` — proves INV-1..INV-6, INV-9):**
   - Pure-Python seeded model checker (100+ seeds, zero extra dependencies) driving concurrent `{create, load, save_turn(agent_a), save_turn(agent_b), save_checkpoint, cancel_save, patch_title, patch_pinned, patch_watermark, patch_unowned, fork, close_cleanly, abort, delete, list_sessions, read_session}` against an in-memory reference oracle.
   - Asserts after every step: (a) all on-disk JSON files exist and validate (`history_<agent>.json` never transiently missing during rotation), (b) per-agent `continuation.agents[k]` & `metadata` match oracle with zero sibling rollback or stale-handle clobber, (c) zero writes or resurrected dirs after `close_cleanly`/`abort`/`delete` and empty `.staging/`, (d) strict OS lease exclusivity across a second `SessionManager` instance.
2. **Subprocess `SIGKILL` & Multi-Process Contention Suite (`test_session_crash_and_multiprocess.py` — proves INV-2, INV-5, INV-7, INV-8):**
   - Worker subprocess continuously saving multi-agent turns + PTC stores while parent polls `collect_hc_child_usage_rollups()`; random `SIGKILL` mid-save verifies zero parent `FileNotFoundError`/JSON errors and clean immediate resume by a fresh process.
   - Two-process contention across `load_session`, `fork_session` (including forking a session actively owned by process A from process B), `delete_session_result`, nested `hc` grandchild `is_owned` checks, and passive `is_session_owned` probes.
3. **Targeted Boundary Regression Contracts (`test_session_boundary_contracts.py` — proves INV-1, INV-7..INV-10):**
   - `WorkbenchApp` idle `/session` command serialization with `TurnOwner` against concurrent wake, plus `requeue_text`, `should_exit`, and `#` leading-file-mention parity.
   - `/session list` vs. `/session resume|fork|delete <N>` ordinal parity when empty startup sessions exist.
   - `SessionHydrator` non-`LlmDecorator` `resolved_prompt` + `request_settings` preservation (without clobbering `resolved_prompt` during model/MCP attachment restore), non-allocating task reset on non-`EventResettableAgent` stubs, and corrupt `session.json` failing closed.
   - Aware UTC snapshot round-trip + legacy naive-local `session.json` load migration + local wall-clock display formatting.
   - Watermark in-memory precedence + `{}` reset + fork watermark clearing.
   - ACP `resolve_session_for_save` retained lease across turns + ACP `/session new` replacing owned session + ACP `/session pin|unpin|fork` & subagent spawning targeting explicit `acp_session_id`.
4. **Test Decoupling Pass:**
   - Replace private `_state.pending_saves`, `manager._session_states`, `session._save_metadata()`, and `manager._locks` reaching in `test_session_mutation_concurrency.py`, `test_hc_child_sessions.py`, and `test_session_manager.py` with public behavioral assertions (`weakref` GC checks, second `SessionManager` lock checks, public `patch_snapshot`).

#### WP-1: Core State Machines, Atomic I/O, Directory Locks & Type Split (`atomic_io.py`, `snapshot.py`, `locking.py`, `session_manager.py`, `history_exporter.py`, `terminal_pointers.py`)
1. **Shared `atomic_io.py` & `SessionSnapshot` / `StoredSession` Foundation (INV-1, INV-5):**
   - Create `src/fast_agent/session/atomic_io.py` (`atomic_write_bytes`, `atomic_write_json`, `atomic_stage_bytes` with `0o600` mode, `flush`, `os.fsync`, `os.replace`, and `finally` temp cleanup); adopt in `session_manager.py`, `locking.py`, `history_exporter.py` (eliminating double temp-rename), and `terminal_pointers.py`.
   - Normalize all `SessionSnapshot` timestamps to aware UTC (`UtcDatetime`), converting legacy naive timestamps from local timezone to UTC in `load_session_snapshot`. Add `.display_title`, `.is_pinned`, `.history_files`, and `.is_empty` properties on `SessionSnapshot`, and introduce frozen `StoredSession(directory: Path, snapshot: SessionSnapshot)`.
2. **Implement Machine A (`HandleState`), Machine C (`_SaveGate`) & Machine B (4-Stage Commit Pipeline) (INV-2..INV-6, INV-8, INV-9):**
   - Make `Session` exclusively an owned handle (`self._snapshot: SessionSnapshot`, `session.session_id`, `session.snapshot`) holding a `SessionOwnerLease` in `manager._owned_by_dir` from `OPEN` until `CLOSED`. Delete `retained`, `_session_states`, `_live_states` (`WeakValueDictionary`), `incarnation`, and `_is_invalidated()`.
   - Implement loop-safe `_SaveGate` (`threading.RLock` + per-waiter `(loop, Future)` deque + `cancel_event`).
   - Implement Stage 1–4 `save_history` (pure Stage-1 capture with zero disk/`git` I/O; off-lock `asyncio.to_thread` `git` + staged `fsync` writes; bounded-retry `checkpoint.lock` commit with non-destructive `current → .prev.tmp → _previous` rotation before `os.replace(history_tmp, current)`, single-agent `continuation.agents[agent_name]` merge, fixed watermark precedence, and Stage-4 post-commit `self._snapshot` / `saved_ptc_stores` advancement).
   - Implement `session.patch_snapshot(fn)` and `manager.patch_unowned(target, fn)` under bounded-retry `checkpoint.lock`; rewrite `set_title`, `set_pinned`, `set_last_user_prompt`, `set_execution_status`, `set_terminal_attachment`, and `persist_receipt_watermark` onto `patch_snapshot`.
   - Separate `read_session(id) -> StoredSession | None`, `list_sessions() -> list[StoredSession]` (using `_is_directory_user_visible`), `list_child_sessions(parent) -> list[StoredSession]`, and `find_interrupted_terminal_session() -> StoredSession | None` from leased `load_session(id) -> Session | None` and `fork_session(...) -> Session | None` (clearing `receipt_watermark` in `clone_session_snapshot_for_fork`).
   - Enforce clean-close ordering in `close_cleanly()` / `_activate`: commit `active=False` + `hc` `completed` *before* unlinking terminal pointer and releasing `owner.lock`.
3. **Directory-Keyed Locking & Passive Liveness Hardening (INV-7):**
   - Key `.locks/` by canonical relative path from `sessions_dir` (`<root>` vs `<parent>/children/<child>`), check in-process `_owned_by_dir` before OS lock probing, add brief bounded retry on `acquire_owner` and `checkpoint` locks, GC `.locks/<key>.*` under lock on unowned session deletion, and update all 4 cross-process/child lock lookup sites (`cli/runtime/hc_recovery.py:414` via `pointer.session_dir`, `session_manager.py:1558, 1569` via `parent_session_dir`, and `session/subagent_runs.py:114, 418` via `child.directory`).

#### WP-2: Full Caller & Test Migration — Retire `SessionInfo` & Unleased `get_session()` Completely (INV-1, INV-2)
1. **Delete legacy shim layer (~450+ LOC removed):**
   - Delete `SessionInfo`, `get_session()`, `snapshot_from_session_info`, `session_info_from_snapshot`, `_agents_from_session_info`, `_LEGACY_METADATA_KEYS`, `_save_metadata`, `_save_metadata_locked`, `_merge_compatibility_continuation`, and the manual metadata re-merge block in `_save_history_transaction`; remove `SessionInfo` from `src/fast_agent/session/__init__.py`.
2. **Migrate all `src/` callers (26 files outside `session_manager.py`):**
   - **External metadata mutators (3 files):** rewrite `session/identity.py:109-126`, `tools/codex_web_search.py:96, 132, 144-148`, and `agents/workflow/agents_as_tools_agent.py:1133, 1206` to use `session.patch_snapshot(...)` / `read_session(...)`.
   - **Hydration & child inspection (`hydrator.py`, `subagent_runs.py`, `commands/handlers/subagents.py`):** update `SessionHydrator` to accept `StoredSession | Session` (attaching receipt watermarks when given a leased `Session`), and update `subagent_runs.py` + `handlers/subagents.py` to consume `StoredSession` from `list_child_sessions` and `read_session`.
   - **Formatting, summaries, CLI, hooks, Herdr & ACP callers (`formatting.py`, `commands/{context,session_runtime,session_summaries}.py`, `commands/handlers/sessions.py`, `cli/commands/session.py`, `cli/runtime/{agent_setup,harness_startup,hc_recovery,session_resume}.py`, `acp/{slash_commands.py,server/agent_acp_server.py,server/session_store.py}`, `agents/{mcp_shell_controller,subagent_tool}.py`, `core/{agent_app,harness,runtime_finalization}.py`, `hooks/session_history.py`, `integrations/herdr_session.py`, `ui/{interactive_prompt.py,live/runner.py,prompt/completer.py,prompt/input_startup.py}`):** migrate all `.info.*` reads to `.session_id` / `.snapshot.*`, convert timestamps via `.astimezone()` in `formatting.py` and `session_resume.py`, and replace `get_session()` with `read_session()` (for reads), `patch_unowned()` (for unowned `/session pin|title` edits), or `load_session()` (where lease ownership is required).
3. **Migrate all test suites (43 test files, ~365 sites + `tests/support/session_runtime.py`):**
   - Update `tests/support/session_runtime.py` and all unit/integration tests across `tests/unit/fast_agent/session/`, `tests/unit/acp/`, `tests/integration/acp/`, `tests/unit/fast_agent/{agents,cli,core,ui}/`, and `tests/integration/` to assert against `SessionSnapshot`, `StoredSession`, and leased `Session` APIs; verify `rg "\bSessionInfo\b"` across `src/` and `tests/` returns zero hits.

#### WP-3: Targeted `--live` TUI, Hydration, Ordinal, ACP & Trace Boundary Fixes (INV-5, INV-9, INV-10)
1. **Live TUI (`ui/live/workbench_app.py`, `ui/live/controller.py`, `ui/live/command_io.py`):**
   - Route `WorkbenchApp` idle slash commands (`workbench_app.py:2006-2010`) through `TurnOwner` (matching `StreamSession` at `stream_session.py:2505`) so background wakes cannot race `/session` switches; reconcile `controller.execute_turn` (`1285-1309`) with `_handle_slash_command` so `outcome.requeue_text` re-enqueues, `outcome.should_exit` exits `WorkbenchApp`, `is_leading_file_mention` guards `#`, and modal sheets opened from slash commands remain responsive.
   - Call `report_current_session()` after session create/resume/fork/title/pin in Live TUI.
2. **Ordinal Parity (`session_manager.py:2148`, `commands/handlers/sessions.py:370`, `acp/server/session_store.py:341`):**
   - Use `list_sessions(include_empty=False)` consistently for ordinal resolution in `_resolve_session_name` and `handle_clear_sessions`, and filter disposable empty startup sessions in ACP `list_sessions`.
3. **Hydration Fidelity (`hydrator.py`):**
   - Keep `_restore_agent_prompt` *after* `_restore_agent_model` and `_restore_mcp_attachments` (preventing template rebuilds from clobbering `resolved_prompt`), and sync `default_request_params.system_prompt` / run `_restore_agent_request_settings` after `_restore_agent_prompt` so non-`LlmDecorator` agents also retain `resolved_prompt`.
   - For non-`EventResettableAgent` `McpAgentProtocol` implementations, reset tasks only when `agent.aggregator.has_tracked_tasks()` is true (never touching `.aggregator.tasks` unconditionally when `_tasks is None`).
   - Offload `_git_state_warnings` (`156, 232`) to `asyncio.to_thread`.
   - Fail closed on corrupt `session.json` (`1152-1170`) instead of synthesizing a `resumable=True` fallback.
4. **Surgical ACP, Context & Trace Writer Fixes:**
   - `identity.py:63`: use `load_session` (retained lease) instead of unleased `get_session` + `set_current_session`.
   - `commands/session_runtime.py:88-90`: use `delete_owned_session` / `delete_session_result(allow_owned_by_self)` when `replace_existing=True` so ACP `/session new` cleanly replaces its leased session on disk.
   - `acp/slash/handlers/session.py:130-207` & `agents/subagent_tool.py:839-868`: thread explicit `acp_session_id` (and reject or scope `/session resume` / `/session fork` safely without mutating shared `manager.current_session`).
   - `context.py:235-242`: guard `set_session_manager(...)` behind `if store_globally:`.
   - `trace_export_codex.py:1171`, `trace_export_atif.py:1229, 1764`, `trace_exporter.py:257`, `trajectory.py:97`: use `atomic_write_bytes`, guard `trajectories/*.json` parse errors, enforce `resolved_path.is_relative_to(session_dir.resolve())` on history paths, and refuse `trajectory.py` writes on `ABORTED`/`CLOSED` handles.

**Pre-Release Exit Gate:** All **INV-1..INV-10** state-machine fuzz, `SIGKILL`/multiprocess, and boundary regression tests pass with zero `xfail`s; zero `SessionInfo` or unleased `get_session` references remain; full `ruff check`, `ruff format --check`, typecheck, and `uv run pytest` unit + ACP/session integration suites green.

---

### 3.3 Post-Release Follow-Ups

#### Follow-Up 1: Streaming Session Event Log & Live ATIF Trajectory Sink
- Define a versioned `SessionEvent` union (`session_started`, `turn_started`, `user_message`, `assistant_step`, `tool_call`, `tool_result`, `ptc_execution`, `compaction`, `subagent_linked`, `metadata_patched`, `turn_completed`, `session_closed`).
- Attach an append-only `SessionEventSink` (`events.jsonl` and/or streaming ATIF step writer) inside `Session`'s `_SaveGate` FIFO so events flush incrementally with monotonic sequence numbers as the turn runs—eliminating whole-transcript JSON re-serialization on every `after_tool_loop_iteration` checkpoint.
- Store `event_cursor` (last materialized sequence number + byte offset) in `SessionSnapshot` (`session.json`), materialize `history_<agent>.json` only at turn boundaries/compaction (or derive on resume from checkpoint + tail events), and replace post-hoc `reconstruct_history()` in `trace_export_atif.py` with direct streaming/projection from the event log.

#### Follow-Up 2: `SessionStore` / `SessionSlot` / `SessionResumeService` Split & Singleton Removal
- Remove `current_session` from `SessionManager` completely: split stateless workspace `SessionStore` from single-session `SessionSlot` (CLI/TUI/Live) and per-session `InMemoryLiveSessionRegistry` (unifying `HarnessSessions` and `ACPLiveSessionRegistry` and deleting `acp/server/live_session_registry.py`).
- Consolidate the 3 duplicate hydration/resume flows (`cli/runtime/session_resume.py`, `commands/handlers/sessions.py`, `acp/server/session_store.py`) into one `SessionResumeService.resume(...)` (ensuring `resume_durable_processes` runs uniformly across CLI, TUI, Live, and ACP, and deleting `SessionCommandRuntime`).
- Delete global `_session_manager` (`get_session_manager` / `set_session_manager` / `reset_session_manager`) and eliminate redundant `SessionManager` instantiations in `initialize_context` and `harness_startup.py`.

#### Follow-Up 3: Acyclic Module Decomposition & `AgentSessionPersistence` Protocol
- Split `session_manager.py` into `schema.py`, `atomic_io.py`, `store.py`, `handle.py`, and `slot.py` across a strict 4-layer acyclic package graph (`Layer 1: schema, atomic_io, locking, git_metadata, terminal_pointers` → `Layer 2: store, capture, hydrator, subagent_runs, trajectory` → `Layer 3: handle, slot, resume_service, context` → `Layer 4: session/export/`), eliminating all runtime lazy function-body imports across `src/fast_agent/session/`.
- Move the 8 trace export modules into `src/fast_agent/session/export/` and trim `src/fast_agent/session/__init__.py` to core persistence types.
- Introduce the explicit `AgentSessionPersistence` protocol on agents (`capture_persistence_state()`, `restore_persistence_state()`, `reset_session_state()`), retiring private attribute / `getattr` probing in `snapshot.py` and `hydrator.py`.
