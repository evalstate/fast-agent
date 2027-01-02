# Sessions

fast-agent saves sessions in a **v9 journal** under `.fast-agent/sessions-v9/`
on POSIX and Windows. There is no format switch. Remove `FAST_AGENT_SESSION_FORMAT`
and `FAST_AGENT_WINDOWS_JOURNAL_PREVIEW` from old launch scripts.

Run `fast-agent --resume` to continue your most recent conversation.
Use `fast-agent session list` to [find another chat](#find-a-session-folder)
by title, first message or label.

Use the same workspace and home for the CLI, ACP client and `hc` workers.
A session has one writer. Use a private, local filesystem; do not share a
writable store between users or machines. On POSIX, the filesystem must
support locks, hard links, atomic rename and directory sync. In WSL, use
the Linux filesystem rather than a mounted Windows drive.

If you disable `session_history` or run without a home, there is no
persistent journal to rewind. See [configuration](../ref/config_file.md#session-history).

For benchmarks, use `fast-agent go --atif2 run.atif.jsonl` with a fresh
filename per trial. This records an [ATIF v2 trace](atif.md) **without**
saving a session. Add `--atif2-with-session` if you also want to resume
or rewind the run. A trace alone is not a resumable session.

## Native Windows

Use a standard (non-elevated) terminal and a private home on a fixed local
NTFS or ReFS volume with hard links and POSIX rename support. Avoid network
shares, cloud-synced directories, junctions and live WSL stores. Keep the
home path short if Windows long paths are disabled. If a storage check
fails, fix the location or permissions; fast-agent won't fall back to v8.

Native tests cover process termination, not sudden power loss. Use full
IDs for journal maintenance. [Experimental Windows PTC](ptc.md#native-windows-experimental)
supports stored values; use `--ptc --resume FULL_ID` to load them. Saved
`@persist` helpers still require their original supported host.

## Resume or import an older session

Close older fast-agent processes. In the original workspace and home, use
your usual command:

```bash
fast-agent --resume aBc123
```

The CLI looks in v9 first. If the ID or unique short label is missing, it
can copy **one** eligible session tree from `.fast-agent/sessions/` and
continue under the same ID. It reports the copy on stderr. Bare `--resume`
prefers a resumable journal and only looks for the latest older session
when there is none. It compares saved activity times, not folder names or
modification times. A v1–3 checkpoint with a valid ID and timestamp can
be ordered this way, but only v4–8 checkpoints can be imported. If the
latest checkpoint can't be migrated, fast-agent stops rather than opening
an older conversation. If the workspace can't be determined, run
`fast-agent --resume FULL_ID` from the intended workspace.

If you saved the session with shell access enabled, `--resume` keeps it
in the same local workspace. You don't need to repeat `-x`. Pass
`--no-shell` to turn it off. This applies to automatic and bulk migration,
not to separate `session journal import` copies, ACP sessions, or sessions
whose original workspace can't be determined. For older CLI saves without a
working directory, fast-agent checks the saved Git working directory. If
that's also absent, only the workspace's own `.fast-agent` harness store
qualifies, not a shared home.

If the session is **busy**, check for another fast-agent process, including
in a detached terminal. When available, the error shows its local PID.
Continue in that terminal or use `/exit` there before retrying. If a save
is in progress, wait for it to finish instead.

For a parent with nested Herdr workers or built-in subagents, **close
the parent and all its workers first**. Resume the parent as usual.
The upgrade includes the nested conversations under their original IDs
and reports how many were copied. They remain under the parent, not in
the top-level session list. A child with no recorded workspace inherits
its parent's; a different recorded workspace blocks the upgrade. No old
process or terminal is reconnected.

If any child is busy, incomplete or cannot be verified, no part of that
tree is published. Correct the problem and retry. Migration supports up
to 128 sessions including the parent and 16 levels of children; the OS
open-file limit may further restrict large trees. If you only want the
parent conversation, `fast-agent session journal import FULL_ID --start`
makes a separate copy **without** the child sessions.

To review all older sessions, or to use them with ACP or a pinned terminal,
preview the plan and then apply it:

```bash
fast-agent session migrate
fast-agent session migrate --apply
fast-agent session list
```

If interrupted, rerun the command with the original files still in place.
Reconnect clients using the new journal identity rather than a stale pointer.
If a Herdr terminal still points to an old session, choose `n` to start
fresh without recovering or clearing its workers.

Migration copies eligible checkpoints into v9 **under the same IDs**.
It does not rewrite the originals or overwrite an existing journal.
It keeps a migration receipt outside the copied session so repeating the
command won't bring back a copy you later deleted. Run the preview again
to check what remains. Busy, multi-agent, orphaned, other-workspace
and unverifiable checkpoints are skipped rather than silently reduced to
partial histories. For individual exceptions see
[Make a separate copy](#make-a-separate-copy) below.

Keep the old files as backups until you have checked the new sessions.
Deleting a v9 session does not remove the old files. Do not keep using an
older fast-agent to write to the originals: **the two copies do not sync**.

### Find a session folder

```bash
fast-agent session list          # last activity, label, directory and title or preview
fast-agent session path j19b04d  # print the absolute path without resuming
fast-agent --resume j19b04d
```

Sort `.fast-agent/sessions-v9/` by **Name** for creation order among new
chat folders. For example, `20270102-143200-j19b04d80ab123456` was created
at 14:32:00 UTC on January 2, 2027. Its label is `j19b04d`. The list
instead shows this workspace's most recently active sessions first, in
local time.

Existing folders are not renamed. For a 32-character hexadecimal folder
name, the label is `j` plus its first six characters. Older eight-digit
labels such as `j19b04d80` still work. Migrated sessions keep their
original IDs. If a label is ambiguous, use the full directory name.
Journal maintenance always needs exact IDs.

### Make a separate copy

`session journal import` always assigns a fresh ID. In a terminal it shows
a short resume command and asks whether to start chat. Use `--start` to
skip the question or `--no-start` to import without starting. Redirected
output keeps the full ID for scripts:

```bash
fast-agent session journal import aBc123 --start
# Or, for a script:
new_id=$(fast-agent session journal import aBc123)
fast-agent --resume "$new_id"
```

Both migration and explicit import use one agent's v4–8 checkpoint as a baseline. Its messages
appear in `/history show`; only new turns become rewind targets. For
multi-agent sessions, use explicit import with `--name AGENT`. Use
`--source-home PATH` for another home (the directory containing `sessions/`).

Migration and same-home imports keep supported model and PTC startup hints
when possible, including valid `context_window` and `compact_at` options.
Unsupported model options are omitted. These copies do not restore saved
agent instructions, sampling settings (such as temperature), other shell settings,
tool permissions, credentials or endpoint configuration. Imports from
`--source-home` do not carry startup hints, and older checkpoints may not
have saved model information. If no model is saved, resume uses your
configured default or asks you to choose a model in a terminal. For
unattended use, pass an explicit model with
`fast-agent --resume "$new_id" --model MODEL`. Saved helpers still require
their original provider and compatible local PTC settings.

- If helper verification fails, check the original workspace, user and
  local key. `--data-only` explicitly drops executable helper definitions
  while keeping ordinary data.
- If compaction archives cannot be verified, `--visible-only` explicitly
  omits linked archives and their usage. These options are independent.
- `session journal chat` is a separate single-agent host, useful for
  trying the journal with an offline model. Once a session has an
  application profile, use the regular `go`, `session` and `export`
  commands, not the single-agent host.

## Rewind and switch

In an interactive, history-enabled conversation:

```text
/history
/history rewind 2
/history branches
/history branch show b2
/history branch switch b1
/history show
```

`/history` lists retained **typed inputs**, numbered from 1. Rewind opens a
new branch **before** the chosen input, even across compaction. The text is
offered for editing, not sent again. The old branch still exists. Switching
restores the saved messages, sandbox values and verified helpers for that
agent without a model or tool call. `/history show` shows the current
visible transcript. Finish running tasks and handle queued deliveries first.

`/history clear` and `/history load FILE` start a separate branch with
an **empty sandbox**; they do not delete the previous branch. A loaded
transcript is a baseline, not a list of new rewind targets. Removing the
last message edits the current context and cannot strand a tool request.

Rewind does **not** undo files, git changes, external actions, spend, other
agents, model selection or runtime settings. A live [ATIF recording](atif.md)
can contain work from multiple branches. `fast-agent session fork "$id"`
creates an independent session from the saved selection, not a linked
branch. In ACP, open another session through the client instead of
retargeting a live attachment.

The context meter uses the provider’s token count for the selected reply.
If you trim back to an earlier reply, its measurement applies again. After
compaction, or when no measurement applies, the meter shows an estimate.
Session costs include work on other branches; a fork starts its own
accounting.

If a saved sandbox contains values, resume it in a runtime that allows
programmatic tool calling (PTC). A runtime with PTC disabled won’t silently
discard the values to open the conversation.

## Interrupted calls

After a crash, check external effects before retrying anything. An
unacknowledged tool call may already have run. In the live application use
`/history fix`; for a closed session use:

```bash
fast-agent session journal repair "$id" --agent "$agent" --yes
```

Repair closes the interrupted turn and marks missing outcomes **unknown**.
It never runs the calls. If sealing helpers failed, restore access to the
local key and run `/history fix` **before closing the original process**.
Only that live owner can retry sealing from a trusted capture. Offline
repair cannot recreate missing definitions or bypass verification.

## Inspect and reclaim space

The resume window controls display, not automatic deletion of old journals.
Check usage and the oldest restorable input per branch with the exact ID:

```bash
fast-agent session journal stats "$id" --json
```

Close the writer and let active readers finish before maintenance. Preview
the effect first; replace `--dry-run` with `--yes` only after review.

```bash
fast-agent session journal gc "$id" --dry-run
fast-agent session journal purge "$id" --keep-turns 4 --dry-run
fast-agent session journal drop-branch "$id" b2 --agent "$agent" --dry-run
```

- `gc` publishes a new baseline and removes unreachable files **without**
  shortening rewind history. `--sweep-only` just collects leftovers, for
  example after interrupted cleanup.
- `purge` limits rewind targets per branch. The default is **zero**; it
  does not clear current conversations. Add `--agent NAME` to limit scope.
  Shared ancestry can keep more turns than requested.
- `drop-branch` removes one unselected branch and its unshared history.
  It refuses branches with pending input or linked children. Specify the
  agent when there are several.

These operations are **not secure erasure**. Reachable messages, archives
and values, spending records, delivery IDs and allocator high-water marks
can survive. Separate forks, exports, traces and backups are unaffected.

There is no fixed total journal size or commit limit. The journal indexes
long histories automatically without deleting any rewind points. Individual
records still have size limits, and the sandbox store has its own 64 MiB
limit.

Leave physical space and quota on the session filesystem for new results,
staging and cleanup. A low-space warning is advisory. If a write fails,
free space or quota before retrying. In a live session, `/history fix`
can retry pending journal bytes and repair an interrupted turn without
rerunning the model or tools. After a restart, acknowledged history is
still available; interrupted effects may be marked unknown, not replayed.

`gc` can shorten the commit chain and remove unreachable files, not
free reachable history. Use `stats` and `--dry-run` to decide if maintenance
is useful. Only purge or drop branches you intend to lose. Never remove
individual journal files by hand.
