---
title: Compaction
description: Keep long conversations within the context window by summarizing older turns.
social:
  title: Compaction
  tagline: Summarize older turns to stay within the context window.
  description: Keep long conversations within the context window by summarizing older turns.
  alt: fast-agent social card — Compaction
---

# Compaction

As a conversation grows, its history eventually approaches the model's context
window. **Compaction** keeps a session going by replacing older turns with a
single *checkpoint summary* produced by the agent's own model, while keeping the
most recent turns verbatim. The work done so far is preserved as a concise
handoff; the tokens it used are freed.

Compaction is built in. It runs automatically when context fills up, and you can
also trigger it on demand from the TUI or the [Harness API](../agents/defining/harness-api.md).

For OpenAI and Codex Responses, see [prompt caching and Astra effort changes](responses-caching.md)
for cache behavior across compaction. Fast-agent's summary compaction is distinct
from OpenAI's native compaction endpoints.

## How it works

A compaction does three things:

1. **Plans retention.** Leading template messages (system-prompt-like content)
   are always kept. The most recent `keep_turns` turns are kept verbatim. The
   turns in between are the *compact region*. The boundary always falls on a user
   turn, so an assistant tool call is never separated from its tool result. When
   no whole turn is kept (the context budget is tight, or there is only one turn),
   the latest prompt and its final reply are still kept; mid-turn compaction keeps
   the current prompt in front of its recent tool exchanges. A kept prompt is also
   summarized, so the summary still knows what the work is for.
2. **Summarizes.** The compact region is sent to the agent's model with a
   summarization prompt asking for a handoff summary for "another LLM that will
   resume the work." This is a side-channel call — it does not add the request to
   your history or execute tools. On supported Chat Completions providers,
   automatic summaries reuse the previous step's tool definitions with
   `tool_choice: "none"` to preserve the prompt prefix for caching. If the
   model requests a tool anyway, the summary is rejected.
3. **Replaces.** History becomes `templates + summary + recent turns`. The
   summary is a clearly-marked message (it shows as `compacted` in `/history`),
   not an ordinary user message. With [session history](sessions.md) enabled,
   v9 retains the prior context as journal objects; v8 writes a
   `compacted_*.json` archive in the session directory.

If the summarization call fails or returns nothing, history is left untouched.
With session history enabled, an archive failure also leaves history unchanged.
A v9 compaction publishes the archive references and new context together.
In v8 each new summary records the archive filename, SHA-256 digest and
retention boundaries. Prior summaries in that archive link to earlier archives.

## Automatic compaction

By default (`compaction.auto: true`), fast-agent checks context usage after each
completed turn and compacts when usage crosses `compaction.threshold` (see the
generated default below). The trigger uses **server-observed** token usage from
the last response, not an estimate, so it reflects what the provider actually
charged.

This applies everywhere agents run: the TUI, `fast.run()`, and the Harness API.
There is nothing to enable.

--8<-- "_generated/compaction_config_snippet.md"

To turn auto-compaction off and rely solely on manual `/compact`, set
`compaction.auto: false`.

`compaction.strategy` chooses how the summary is produced. With `auto`, a
provider that compacts natively can take over: if it compacts within normal
requests, fast-agent's own auto-compaction stands aside so the two never compete.
Set `strategy: client` to always use fast-agent's summary. Native provider
compaction is being introduced provider by provider:

- Claude models on [GitHub Copilot](../models/providers/copilot.md#compaction)
  compact within requests when the context window is known. A custom
  `compaction.prompt` selects fast-agent's summary instead.
- OpenAI GPT models on Codex Responses, Responses (API key), and GitHub Copilot use
  [OpenAI provider-native checkpoints](#openai-provider-native-checkpoints).
- xAI Grok models use [xAI provider-native checkpoints](#xai-provider-native-checkpoints).

Elsewhere both settings behave the same.

### OpenAI provider-native checkpoints

On by default for OpenAI GPT models on Codex Responses (`codexresponses.*`),
Responses (`responses.*`, API key), and GitHub Copilot (`copilot.gpt-*`). fast-agent
still decides when to compact and what to keep, but the compacted region is
replaced by an opaque, encrypted checkpoint that OpenAI produces (a request ending
in a `compaction_trigger` item), instead of a written summary.

Choose per model with the model string, or per route in config:

```bash
fast-agent go --model 'sol?compaction=client'                # fast-agent's summary
fast-agent go --model 'copilot.gpt-6-sol?compaction=native'  # provider-native
```

```yaml
codexresponses:      # ChatGPT login (codexresponses.*)
  native_compaction: false
responses:           # OpenAI API key (responses.*)
  native_compaction: false
copilot:             # GitHub Copilot GPT models (copilot.gpt-*)
  native_compaction: false
```

Precedence: `compaction.strategy: client` always uses fast-agent's summary; otherwise
the model string's `compaction=native|client` wins over the route's
`native_compaction` setting, which defaults to `true`. `compaction=native` is rejected
for providers without native compaction. On Copilot Claude models, `compaction=client`
turns off server-side threshold compaction in favour of fast-agent's summary.

- Templates and the most recent `keep_turns` turns stay verbatim around the
  checkpoint, exactly as with a summary. Archiving, `/compact`, `/compact preview`,
  mid-turn compaction, and session save/resume work the same way.
- The checkpoint is not human-readable. The visible history shows its strategy,
  encrypted size and, for v8, the archive filename. The
  compaction result shows `—` for the size afterwards, because an opaque
  checkpoint's token cost is only known once the next request reports usage.
- Compaction quality / recall is model dependent with larger models performing better.
- A native checkpoint takes no prompt. A custom `compaction.prompt` or
  `/compact <instructions>` asks for a written summary, so either uses
  fast-agent's summary instead; `/compact preview` shows which applies.
- For Astra models, including `gpt-6.3-astra`, fast-agent re-sends the desired
  reasoning effort as a `configuration_update` before the next user message.
- Only OpenAI can read the checkpoint. Switching this conversation to another
  provider leaves it with the placeholder text (xAI, which has its own checkpoints,
  stops with an explanation instead); see the recovery options below.
- Checkpoints from `codexresponses` and `responses` can be read on all three routes.
  Copilot's checkpoints can only be read on Copilot: switching a Copilot-compacted
  conversation to `codexresponses` or `responses` stops with an explanation; switch back
  to a Copilot model or use a pre-compaction context.

### xAI provider-native checkpoints

On by default for xAI Grok models (`xai.*`). xAI rejects `compaction_trigger`
items, so fast-agent sends the compact region to xAI's `POST /responses/compact`
endpoint and replays the returned compaction item in its place. Turn it off with
`xai: native_compaction: false`, or per model with `?compaction=client`.

- xAI's compaction **drops tool outputs**: it keeps what the user and model said
  (and the model's reasoning), not tool results. A detail that appeared only in a
  tool result is lost unless the model restated it; the model will typically
  re-run the tool. Use `?compaction=client` where older tool results must survive.
- The checkpoint can only be read by xAI, and xAI cannot read OpenAI's: switching
  provider stops with an explanation; return to the original provider or a
  pre-compaction context.
- The checkpoint is recorded with the `openai_compaction` strategy (the shared item
  format) in history metadata and ATIF; its description names xAI.

## Tuning the trigger

The point at which compaction kicks in is `compaction.threshold`. Lower it to
compact earlier (more headroom, more frequent summarization); raise it to let
context fill closer to the limit before compacting.

To set the trigger for one model, add `compact_at` to the model string, either in
input tokens or as a context-window fraction:

```bash
fast-agent go --model 'grok?compact_at=150k'     # compact at 150,000 tokens
fast-agent go --model 'sonnet?compact_at=0.7'    # or 70% of the context window
```

Precedence: the model string's `compact_at`, then `compaction.threshold` (which applies
to every model), then the model's own default, then 0.85. Most models have no default
of their own; Grok 4.7 compacts at 190,000 tokens to stay below its 200,000-token
long-context rate. A token trigger is independent of the context window, so it holds
when a price tier is an absolute size. Model overlays can set a default with
`metadata.compaction_trigger_tokens`. `/model` and `/compact preview` show the
effective trigger, e.g. `190,000 tokens (38% of context)`.

--8<-- "_generated/compaction_settings_reference.md"

## The summarization prompt

The built-in prompt asks the model for a structured handoff summary covering
goals, decisions, progress, what remains, and any critical data needed to
continue. You can see the exact prompt in use at any time:

```
/compact prompt
```

To customize it, set `compaction.prompt` to either inline text or a path to a
text/markdown file. Relative file paths resolve from the directory of the loaded
config file (not the process working directory):

```yaml
compaction:
  prompt: ./prompts/compaction.md
```

## Manual compaction in the TUI

| Command | Effect |
|---|---|
| `/compact` | Compact now, showing the before → after context usage. |
| `/compact <instructions>` | Steer the summary, e.g. `/compact focus on the database migration`. |
| `/compact preview` | Show what would be kept and dropped — no model call. |
| `/compact prompt` | Print the active summarization prompt. |

`/compact preview` is free: it reports which turns would be summarized and an
estimated before → after token count without calling the model. Use it to decide
whether compaction is worthwhile before paying for it.

While `/compact` runs, the streaming token progress display is shown — the same
live indicator as a normal turn — so you can watch the summary being generated.

After compaction, the before/after context window is visualized, and the summary
remains in history. Because the summary is an ordinary part of the conversation,
you can correct or extend it with your next message if the model missed
something.

## How `/history` behaves after compaction

On v9, `/history show` displays the visible context, including the checkpoint
and recent turns. `/history` lists retained typed inputs even when they have
been summarized. To start an alternative before a particular input, use
`/history rewind N` with its 1-based number. This restores the state before
that input, **not** the instant before summarization. The original branch
remains available. See [Sessions](sessions.md#rewind-and-switch).

On v8, `/history` shows the checkpoint as a `compacted` row. To recover
the pre-compaction transcript, load the archive:

```
/history load compacted_20260613-120000_default.json
```

## ATIF export after compaction

A saved v9 export follows retained compactions on the selected ancestry
only. At an edit, a baseline (including an import or fork), or a purge
boundary it uses the context available there, including any summary.
It does not search sibling branches or follow archive filenames in messages.

For v8 [ATIF v1.8](agent-traces.md#export-atif-v18), `--trajectory-output` and `fast-agent export --format atif`
reconstruct archived history through the same verifier. Original messages and tool results appear once, in
their original positions. Each summary becomes an ATIF `context_management`
boundary (`type: "compaction"`, `boundary: "replace"`) following the ATIF v1.7
convention:

- the boundary step's `observation` holds the summary the model saw;
- the system prompt, templates, and retained recent turns that stayed in the
  model's context follow the boundary as `is_copied_context` steps, which carry
  no usage and are excluded from SFT by spec-following consumers;
- `extra.context_management` lists `removed_step_ids`, `retained_step_ids`, and
  `copied_step_ids`, and each copy records `copied_from_step_id`. When compaction
  happens mid-turn, the original prompt can be both an input to the summary and
  a retained step, even if intervening tool exchanges were removed;
- the summarization model call is embedded in `subagent_trajectories`, referenced
  from the boundary observation, and included in final metrics.

A consumer applying the spec's replace-boundary rule therefore reconstructs the
same context fast-agent sent to the model.

`context_management.strategy` is `summary` for fast-agent's own summary. A
provider-native checkpoint records its strategy (`openai_compaction`): its
observation describes the opaque checkpoint instead of quoting a summary, the
embedded call is the provider's compaction request, and
`final_metrics.extra.provider_checkpoint_compactions` counts these boundaries. Process-poll fold audits are still
expanded, including when reconciling a raw transient final turn.

v8 recovery follows linked archives and verifies exact template and retained-tail
sequences; it does not concatenate current/previous snapshots or globally
deduplicate messages. Legacy unlinked archives require a unique exact positive
tail overlap, timestamped originals, and an archive filename timestamp within
five seconds before the summary. Missing, malformed, conflicting, or ambiguous
evidence fails the full export rather than silently producing a partial trace.
This includes legacy summary-only histories and retained tails whose exact
overlap can no longer be verified.

A v8 session fork copies the verified archive chain for each saved agent. Deleting
the source session does not break the fork's full export. A broken archive link
or ambiguous match stops the fork. If archiving was disabled or a legacy
checkpoint has no matching archive, the fork logs a warning and can still
resume, but full export remains unavailable.

Disabling session history still permits ordinary compaction, but a full ATIF
export cannot recover discarded history. Persisted recovery covers saved
evidence only, not unsaved messages lost on hard termination. It does not merge
existing ATIF files: preserve those separately when they contain extra transient
evidence. Checkpoints written before summary calls were recorded have no
summary usage: their boundaries report `summary_usage: "unavailable"` and
final metrics mark the accounting as excluding those calls.

## Manual compaction from the Harness API

Under the Harness API, auto-compaction is on by default just as in the TUI. To
compact a session explicitly:

```python
result = await session.compact()
print(f"{result.messages_before} → {result.messages_after} messages")
```

`compact()` accepts optional `instructions` (one-off focus for the summary) and
`agent_name` (target a specific agent in the session). It returns a
`CompactionResult` and raises `CompactionSkipped` when there is nothing worth
compacting. See the [Harness API](../agents/defining/harness-api.md#compacting-history)
guide for details.

For building custom triggers or tooling, the primitives in
`fast_agent.history.compaction` are importable directly — including
`plan_compaction` for a model-call-free retention preview and `should_auto_compact`
for the threshold check.

## What is kept, summarized, and archived

| | Kept verbatim | Summarized | Archived |
|---|:---:|:---:|:---:|
| Leading template / system messages | ✅ | | |
| Older turns (the compact region) | | ✅ | ✅ |
| Most recent `keep_turns` turns | ✅ | | |
| Latest prompt (and final reply), when no whole turn is kept | ✅ | ✅ | ✅ |
| Full pre-compaction history | | | ✅ |

The summary itself is retained in the live history as the checkpoint. Tool calls
and their results are summarized together (never split). A single very large turn
is always eligible for compaction, even when `keep_turns` would otherwise retain
it, so a runaway tool loop can still be brought back under the limit; only its
prompt and final reply are kept, and those too are dropped if they alone exceed
the budget.
