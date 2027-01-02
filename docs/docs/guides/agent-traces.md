---
title: Agent Traces
description: Export a saved session as Codex JSONL or ATIF v1.8, record a live ATIF v2 trajectory, or share a trace on Hugging Face.
social:
  title: Agent Traces
  tagline: Review a session locally or share it on Hugging Face.
  alt: fast-agent social card — Agent Traces
---

# Agent Traces

An agent trace lets you follow a session from the first prompt to the
final answer. You can check which tools the model called, what came back
and how it responded, without running the tools again.

Use **Codex-style JSONL** for the [Hugging Face Agent Trace Viewer](#export-agent-traces-to-hugging-face-urls),
[ATIF v1.8](#export-atif-v18) for Harbor, or [ATIF v2](atif.md) to
capture events as the agent runs.

## Export a saved session

In the workspace where you ran fast-agent, list the saved sessions and
export the latest one:

```bash
fast-agent export --list
fast-agent export latest --output trace.jsonl
```

From the interactive prompt, use:

```text
/session export latest --output trace.jsonl
```

The default format is **Codex-style JSONL**, one JSON record per line.
It works regardless of which model you used. Replace `latest` with a session
ID to pick a particular run. If the session has several agent histories,
add `--agent NAME` to select one.

Export reads [saved session history](../ref/config_file.md#session-history).
For a [v9 session](sessions.md) this means one agent's selected branch, not
every attempt or alternative. To export an older v8 session, run the same
command with `FAST_AGENT_SESSION_FORMAT=8`. A run started with `--no-home`
leaves no session to export.

## Export ATIF v1.8

For Harbor and other readers of the Agent Trajectory Interchange Format
(ATIF), export a saved session as a single JSON document:

```bash
fast-agent export latest --format atif --output run.json
```

`--format atif` writes **v1.8**. The v8 exporter can include recorded
subagents. A saved v9 export does not pull in child files by call ID:
the same ID may have been used on another branch. With
[PTC (Code Mode)](ptc.md), the export can include the Python program and
[the calls it made](../ref/export_command.md#ptc-tool-call-metadata-in-atif)
without every intermediate result.

## Record ATIF v2

Start a new recording with a fresh filename. `--atif2` captures events as
they occur; exporting a saved session cannot reconstruct the journal.
**By default this disables session saving** for that run. Add
`--atif2-with-session` if you also want to resume or rewind, including when
starting a recording with `--resume`.

```bash
fast-agent go --atif2 run.atif.jsonl
```

- `run.atif-e.jsonl` is the append-only event log. If the run is interrupted,
  keep this file to see what happened before it stopped.
- `run.atif.jsonl` is the finished trajectory. Open it after you exit the chat.

To write both versions from the same execution, add `--trajectory-output`
to a one-shot command:

```bash
fast-agent go -m "What is the capital of Italy?" \
  --trajectory-output italy.json --atif2 italy.atif.jsonl
```

The [ATIF v2 reference](atif.md) covers recovery, timing and usage accounting.
[In-process subagents](atif.md#record-in-process-subagents) share the parent's
files. [Herdr workers](atif.md#record-local-herdr-workers) write separate
recordings.

## Review before sharing

Open the trace locally. Check prompts, tool arguments and results for
credentials, private text and file paths. If you enabled `git_aware: true`,
also check the repository and branch information in the trace metadata.

The optional [privacy filter](privacy_filter.md) can redact sensitive text
when exporting a saved session. It can miss secrets and doesn't redact
structured Git metadata. **It doesn't apply to live ATIF v2 recordings.**
Review both the event log and the finished trajectory before sharing either.
Include resolved system instructions and any sibling `blobs/` files in that
review: those blobs can contain the original media even if the provider
adapter resized or omitted it.

## Export agent traces to Hugging Face URLs

You can open a Codex-style JSONL trace in the
[Hugging Face Agent Trace Viewer](https://huggingface.co/changelog/agent-trace-viewer).
You don't need to have used a Hugging Face model.

![A conversation in the Hugging Face Agent Trace Viewer with a secret redacted in a code block](agent-trace.png)

Sign in with `hf auth login` or set `HF_TOKEN` with write access. Replace
`your-name` in the examples and check who can read the destination.
**Don't assume a new repository is private.**

To upload the exact file you reviewed, use the Hugging Face CLI with a
dataset repository:

```bash
hf upload your-name/fast-agent-traces trace.jsonl trace.jsonl --repo-type dataset
```

To **export and upload in one step**, use `--hf-url`. This creates a fresh
export from the saved session; it won't include manual edits to a local file.
Use a specific session ID if you've started another session since reviewing
the trace. Include `--privacy-filter` again if you want redaction.

```bash
# Upload to a bucket, keeping the generated filename
fast-agent export latest --hf-url hf://buckets/your-name/fast-agent-traces/

# Save a local copy and upload to a dataset
fast-agent export latest --output run.jsonl \
  --hf-url hf://datasets/your-name/fast-agent-traces/run.jsonl
```

Inside fast-agent, the same destinations work with `/session export`:

```text
/session export latest --hf-url hf://buckets/your-name/fast-agent-traces/
/session export latest --hf-url hf://datasets/your-name/fast-agent-traces/run.jsonl
```

fast-agent writes a local file before uploading. Without `--output`, the
default filename is `{session_id}__{agent_name}__codex.jsonl`. A URL ending
in `/` uses that local filename. Dataset repositories are created if missing.
Open the uploaded file on the Hub to inspect the trace.
