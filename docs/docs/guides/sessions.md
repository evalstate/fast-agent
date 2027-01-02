# Sessions

On POSIX, fast-agent saves new sessions in a **v9 journal** under
`.fast-agent/sessions-v9/`. Use a private, local filesystem with POSIX
locking, atomic rename and sync support. Do not share a writable session
tree between users or machines. A session has one writer. Use the same
workspace, home and format for the CLI, ACP client and `hc` workers.

On other platforms the default is v8 (`.fast-agent/sessions/`). Explicit v9
requires POSIX. If you disable `session_history` or run without a home,
there is no persistent journal to rewind. See [configuration](../ref/config_file.md#session-history).

For [ATIF v2](atif.md) capture, `go --atif2 PATH` turns off session
recording for that run. Add `--atif2-with-session` to save both. A trace
is not a resumable session.

## Resume or import an older session

On POSIX, **migrate once** in the original workspace and home. Close older
fast-agent processes first. Preview the plan, review the skipped sessions,
then apply it:

```bash
fast-agent session migrate
fast-agent session migrate --apply
fast-agent export --list
fast-agent --resume aBc123
```

Migration copies eligible checkpoints into v9 **under the same IDs**.
It does not rewrite the originals or overwrite an existing journal.
It keeps a migration receipt outside the copied session so repeating the
command won't bring back a copy you later deleted. Run the preview again
to check what remains. Busy, multi-agent, parent/child, other-workspace
and unverifiable checkpoints are skipped rather than silently reduced to
partial histories. For individual exceptions see
[Make a separate copy](#make-a-separate-copy) below.

`--resume` (including bare `--resume` for the latest chat) only opens the
active store. It never imports a session on a miss. Don't continue using
the old writer after migration: the copies do not sync. Keep the old files
as backups until you have checked the new sessions. Deleting a v9 session
does not remove the old files.

Use `fast-agent export --list` to see current labels. A label such as
`j19b04d` is `j` plus the first six characters of a v9 UUID. For example,
`fast-agent --resume j19b04d` reopens that session. Older eight-digit
labels such as `j19b04d80` still work. Use the full ID if a label is
ambiguous. Journal maintenance always needs exact IDs.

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
agent instructions, sampling settings (such as temperature), shell settings,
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
