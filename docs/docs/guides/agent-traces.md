---
title: Agent Traces
description: Review a saved fast-agent session locally or share it with the Hugging Face Agent Trace Viewer.
social:
  title: Agent Traces
  tagline: Review a session locally or share it on Hugging Face.
  alt: fast-agent social card — Agent Traces
---

# Agent Traces

An agent trace lets you follow a session from the first prompt to the
final answer. You can check which tools the model called, what came back
and how it responded, without running the tools again.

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
A run started with `--no-home` leaves no session to export.

## Review before sharing

Open `trace.jsonl` locally. Check prompts, tool arguments and results for
credentials, private text and file paths. If you enabled `git_aware: true`,
also check the repository and branch information in the trace metadata.

The optional [privacy filter](privacy_filter.md) can redact sensitive text
before export. It can miss secrets and doesn't redact structured Git metadata.
Review the filtered file too.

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

## Other trace formats

For evaluation tools that expect **ATIF**, export a saved session with
`fast-agent export latest --format atif --output run.json`. To record a new
run as it happens, start with `fast-agent go --atif2 run.atif.jsonl`.
See [ATIF & Trajectories](atif.md) for the differences.

With [PTC (Code Mode)](ptc.md), the model can filter large results inside
the sandbox. An ATIF export can include the Python program and
[the calls it made](../ref/export_command.md#ptc-tool-call-metadata-in-atif)
without every intermediate result. See the [export reference](../ref/export_command.md)
for all options.
