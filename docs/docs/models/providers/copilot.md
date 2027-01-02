---
title: GitHub Copilot
description: Use Copilot models with fast-agent
social:
  title: GitHub Copilot
  tagline: Use Anthropic and OpenAI models through native GitHub Copilot authentication with Messages or Responses wire formats.
  description: Use Anthropic and OpenAI models through native GitHub Copilot authentication with Messages or Responses wire formats.
  alt: fast-agent social card — GitHub Copilot
---

# GitHub Copilot

The `copilot` provider uses native GitHub authentication and provides
direct access to Anthropic models via Messages, and OpenAI and xAI models
via Responses, plus Gemini models via Chat Completions. GPT models support websockets.

The native provider sends `Copilot-Integration-Id: copilot-sdk` by default on
Messages, Chat Completions, Responses HTTP/SSE and WebSocket requests.

## Setup

```bash
uv pip install fast-agent-mcp
fast-agent auth provider login copilot
fast-agent --model copilot.claude-sonnet-5
```

Alternatively, you can use `fast-agent go` and login direct from the model
selection screen. When signed out, pressing Enter on a Copilot model starts
the device-code login immediately. Follow the displayed GitHub URL and code;
fast-agent waits for approval. Press Ctrl+C to cancel.

If GitHub rejects a saved refresh token, selecting a Copilot model starts a
fresh device login. To skip the refresh check and sign in directly, run
`fast-agent auth provider login copilot`. You don't need to log out first.

NB: OAuth credentials are **not model entitlement**: your account and
application still need access to the selected model. Routing uses the local
curated model registry, not the remote `/models` catalog. The fast-agent public
OAuth client ID is
`Ov23li9BBH5sVoKopuI6`; no client secret is required.

Credentials use shared provider-auth storage: the OS keyring when writable,
otherwise `~/.fast-agent/auth.json`. Set `FAST_AGENT_AUTH_FILE` to use an explicit
portable provider credential file. Manage the stored Copilot credential with:

```bash
fast-agent auth provider show copilot
fast-agent auth provider token copilot
fast-agent auth provider export copilot ./copilot.auth.json
fast-agent auth provider logout copilot
```

`show` reports credential status. `token` prints a secret and `export` writes a
secret-bearing file: keep both out of chat, logs and version control.

### Headless authentication

Supply either an exported provider file via `FAST_AGENT_AUTH_FILE` or an
appropriately authorized `COPILOT_GITHUB_TOKEN` from your secret manager.
`COPILOT_GITHUB_TOKEN` takes precedence over stored credentials; `GH_TOKEN` and
`GITHUB_TOKEN` are ignored. A rejected environment credential never starts
interactive login or silently falls back to stored credentials. Noninteractive
inference does not launch login.


## Configuration

Optional defaults in `fast-agent.yaml`, generated from `CopilotSettings`:

--8<-- "_generated/copilot_config_snippet.md"

- `base_url`: HTTPS origin, default `https://api.githubcopilot.com`. No path,
  query, credentials or fragment allowed.
- `integration_id`: configurable routing identity, default `copilot-sdk`.
  Validated as a safe HTTP header value and applied consistently across native
  transports. Configure in YAML or with `COPILOT__INTEGRATION_ID` for a custom ID;
  incidental request-header overrides cannot replace it. A valid value does not imply GitHub registration
  or model access.
- `runtime_timeout_seconds`: positive timeout for runtime operations.
- `cache_mode`: Claude Messages caching policy: `auto` caches the stable prompt
  and advances through recent conversation turns; `prompt` caches tools, system
  instructions and prompt templates; `off` disables automatic markers.
- `cache_ttl`: optional Claude Messages TTL override. `null` preserves the model
  default; explicit values are `5m` and `1h`. One-hour caching has not been live
  verified through Copilot. These cache settings do not affect GPT Responses.

When migrating older configuration, rename `direct_base_url` to `base_url` and
remove `backend`, `use_environment_token` and `cli_path`. These obsolete settings
are rejected, not silently ignored. Remove `COPILOT__BACKEND` from runner
configuration too.

## Exact model names

`copilot.astra` selects GPT-6.3 Astra. To stay on 6.2, use `copilot.gpt-6.2-astra`.
Availability depends on your [Copilot plan and policy](https://docs.github.com/en/copilot/reference/ai-models/supported-models).

Use these provider-qualified names; `copilot.opus` and `copilot.opus55` select
Opus 5.5. Unknown IDs
are rejected rather than routed to another provider. `copilot.claude-opus5` is
not canonical and has no alias; use `copilot.claude-opus-5`.

| Model | Wire API |
| --- | --- |
| `copilot.claude-haiku-5.5` (`copilot.haiku`, `copilot.haiku55`) | Messages |
| `copilot.claude-haiku-4.5` | Messages |
| `copilot.claude-sonnet-5.6` (`copilot.sonnet`, `copilot.sonnet56`) | Messages |
| `copilot.claude-sonnet-5.5` (`copilot.sonnet55`) | Messages |
| `copilot.claude-sonnet-5` (pinned older version) | Messages |
| `copilot.claude-opus-4-8` | Messages |
| `copilot.claude-opus-5.6` (`copilot.opus56`) | Messages |
| `copilot.claude-opus-5.5` (`copilot.opus`, `copilot.opus55`) | Messages |
| `copilot.claude-opus-5` (pinned older version) | Messages |
| `copilot.claude-fable-5` | Messages |
| `copilot.claude-fable-5.1` | Messages |
| `copilot.claude-fable-5.2` (`copilot.fable`, `copilot.fable52`, `cp.fable`) | Messages |
| `copilot.gpt-5.6-luna` | Responses |
| `copilot.gpt-5.6-terra` | Responses |
| `copilot.gpt-5.6-sol` | Responses |
| `copilot.gpt-6.3-astra` (`copilot.astra`) | Responses |
| `copilot.gpt-6.2-astra` | Responses |
| `copilot.gpt-6.2-sol` (`copilot.sol`) | Responses |
| `copilot.gpt-6-astra` | Responses |
| `copilot.gpt-6.1-sol` | Responses |
| `copilot.gpt-6.1-terra` | Responses |
| `copilot.gpt-6-sol` | Responses |
| `copilot.gpt-6-luna` | Responses |
| `copilot.gemini-helium` (`copilot.helium`) | Chat Completions (SSE) |
| `copilot.gemini-4-neon` | Chat Completions (SSE) |
| `copilot.gemini-4-argon` (retired) | Chat Completions (SSE) |
| `copilot.gemini-4-carbon` | Chat Completions (SSE) |
| `copilot.gemini-4-hydrogen` | Chat Completions (SSE) |

The Copilot picker lists Opus and Sonnet 5.6 ahead of their 5.5 versions.
Availability varies by account. Use `copilot.opus56` or `copilot.sonnet56` to pin 5.6.
`copilot.sonnet` selects Sonnet 5.6; `copilot.opus` remains on Opus 5.5.

Provider identity stays Copilot regardless of wire API; Anthropic/OpenAI API
keys are not used for these models. The status bar prefixes Copilot model labels
with `(cp)`; this does not change the model name used in configuration.

## Web search

Provider-hosted web search is **opt-in**. Add `?web_search=on` to a supported
model, for example `copilot.gpt-6.2-astra?web_search=on` or `copilot.sol?web_search=on`.

Live checks on December 12, 2026 confirmed completed `web_search_call` events
on all active GPT and Grok Responses routes in the fast-agent Copilot registry.
Copilot rejected the search tool on Claude Messages. Gemini Chat Completions
accepted search options but returned no search calls or grounding metadata,
so search remains disabled there. Copilot reported `gpt-5.6-terra` and
`claude-opus-4-8` as deprecated and unavailable.

## GPT-6.3 Astra

```bash
fast-agent go --model 'copilot.astra?reasoning=high&web_search=on'
```

Reasoning defaults to `medium`. Supported levels are `low`, `medium`, `high`,
`xhigh`, and `max`. Omit `service_tier`: Copilot rejects it, including Fast.
The default context budget is 272,000 tokens with up to 128,000 output tokens.
Copilot lists a 1,050,000-token extended window, but fast-agent does not enable
`long_context` on this route. Copilot rejects `previous_response_id`, so
fast-agent replays the full history with a stable prompt cache key.

Live checks on December 12, 2026 verified Responses over WebSockets and SSE,
web search, native compaction and replay, function and freeform tools, and JSON
schema output with and without tools. Audio works inline (tested with WAV);
use embedded audio rather than remote URLs. Multiple inline images also worked
despite the single-image limit listed in the catalog.

Astra can also listen to audio returned by fast-agent's MCP tools, both
directly and through PTC. Try the [local audio demo](openai.md#gpt-63-astra)
with `--model 'copilot.astra?reasoning=low'`.

## Gemini Chat Completions

Copilot's `/models` catalog lists `gemini-helium` on `/chat/completions`.
Helium supports `minimal`, `low`, `medium`, `high` (default), and `xhigh`.
Use `copilot.gemini-helium?reasoning=minimal` for short turns.
`copilot.helium` and `copilot.gemini-4-helium` are aliases for the same route.
Helium replaces Hydrogen in the picker; `copilot.gemini-4-hydrogen` remains available by ID.

Argon and Carbon advertise `low`, `medium`, and `high` reasoning effort; Neon and
Hydrogen also advertise `xhigh`.

This is an OpenAI-compatible gateway route, not the native Google API. Native
Google thinking configuration, thought-signature replay, Search grounding, and
service tiers are not enabled through Copilot. Neon text, `xhigh` reasoning and
PTC tool calls were smoke-tested on November 18, 2026; structured output has not
been verified for any Gemini route. Catalog availability does not guarantee
entitlement for every account.

Gemini 4 routes use Google's implicit prompt caching (4,096-token minimum, no
cache-write charge, exact `cached_tokens` reported in usage) rather than
`copilot.cache_mode` / `copilot.cache_ttl`. Because implicit caching has no
documented fixed TTL, [prompt-cache warming](../../guides/cache_warming.md)
schedules keep-warm requests from conservative observed retentions (`neon`: 30m,
`hydrogen`/`carbon`: 15m, `argon`: 4m) using `x-initiator: agent`.

## Structured output

GPT-6 Astra/Sol/Luna and GPT-6.1 Sol/Terra use Responses JSON schema (`text.format`).
Opus 5.5 and Sonnet 5.5 select Messages JSON schema (`output_config.format`)
automatically, without direct Anthropic beta headers. Regular tools can coexist
with the schema; explicit `structured_tool_policy` overrides remain supported.
Opus and Sonnet 5.6 also use Messages JSON schema. These models reject legacy
forced-tool output mode.
Fable 5.1 and 5.2 also select Messages JSON schema, since Copilot rejects forced
tool choice for them; both passed schema-only and tool-call-to-schema live smoke
tests on November 10, 2026.

Live schema-only and tool-call-to-schema smoke tests passed for all five models
on September 28, 2026, including the Sonnet 5.5 wire ID `claude-sonnet-5.5` and
its `reasoning=off` setting. These results confirm access for the tested account;
availability can still vary by account. Use `structured_schema()` for the tool
loop. See the [credentialed smoke tests](anthropic.md#structured-output-current-models).

GPT-6.1 Sol (`copilot.gpt-6.1-sol`) passed the same schema-only and
tool-call-to-schema smoke tests on September 29, 2026 (also verified on the Codex
OAuth route via `sol`).

## Claude 5.5 progress visibility

Live-tested on September 28, 2026 through the normal fast-agent tool loop.
Sonnet 5.5 and Opus 5.5 request adaptive thinking with summarized display by default,
on both Copilot and direct Anthropic routes. No request metadata is needed.
The live default-mode demo confirmed 412 between-tool summary characters after
this change, with all three tool calls completing. Opus 5.5's default-mode probe
also passed, showing 507 between-tool summary characters without request metadata.

Explicit request metadata still takes precedence; for example, to keep adaptive
thinking but suppress its summaries:

```python
from fast_agent.types import RequestParams

response = await agent.probe.generate(
    "Inspect the batch and give brief progress updates between tool calls.",
    request_params=RequestParams(
        max_tokens=4096,
        metadata={"thinking": {"type": "adaptive", "display": "omitted"}},
    ),
)
```

Alternatively, select `copilot.sonnet55?reasoning=off`. This uses `between_tools`:
no up-front thinking, but readable between-tool progress summaries. Do **not**
add a `display` field to `between_tools`; the model rejects that combination.
This alternative applies only to Sonnet: Opus 5.5 keeps adaptive thinking always on.

Run the billable synthetic inspection demo:

```bash
uv run examples/copilot/sonnet_progress.py --mode all
# Individual modes: default, summarized, omitted, between_tools
```

The demo uses three sequential local tools, renders the normal terminal output,
and reports timestamps and stream channels. Before changing the default, one observed run produced:

| Mode | Visible thinking-summary characters between tools | Ordinary text characters between tools |
| --- | ---: | ---: |
| Previous default (display omitted) | 0 | 0 |
| Adaptive, display summarized | 473 | 0 |
| between_tools | 314 | 0 |

These counts describe that run, not guarantees. Retesting with Anthropic SDK
1.9.0 also passed all three modes: 0, 369, and 337 between-tool summary characters,
respectively. An earlier shorter-update probe returned ordinary text progress
even without a display override. The longer
probe reproduced the silent gaps and demonstrated summaries arriving **before**
the next tool executed, rather than only in the final answer.

The existing thinking-stream renderer already displays these summaries.
`display: summarized` can also return up-front thinking summaries: it is not a
progress-only channel. Only Sonnet 5.5 and Opus 5.5 defaults changed; other models are unaffected. Signed thinking blocks must
still be replayed unchanged, including empty blocks in omitted-display mode.

## Model parameters

Copilot-routed models inherit the base model's local metadata parameters, so
`copilot.claude-opus-5` gets the same `model_specific` prompt text, edit-tool
contract, poll settings, structured-output policy and tokenizer support as
`anthropic.claude-opus-5`. Only route-specific fields differ:

- `default_provider`, `response_transports`, `response_websocket_providers`:
  set from the curated Copilot model spec, not a remote catalog. Gateway
  acceptance is checked only by actual inference.
- `response_service_tiers`: cleared; Copilot rejects service-tier selection.
- `codex_responses_lite`: off; this is a Codex-only request contract.
- `long_context_window`: cleared; fast-agent does not inherit extended
  context budgets from direct providers.
- `anthropic_web_search_version`, `anthropic_web_fetch_version`,
  `anthropic_required_betas`: cleared; the gateway exposes no Anthropic
  server-side web tools, and forwards only the beta headers fast-agent has
  verified (see [Compaction](#compaction)).

Claude Opus 5, Sonnet 5, and Fable 5/5.1/5.2 have no default file-creation advisory;
older Claude models retain the heredoc guidance. This does not change tool availability.

## Prompt caching

Claude Messages uses the normal Anthropic automatic cache planner **by default**:
markers cover the tools/system prefix and advance through recent conversation
turns while retaining the previous cache boundary. No manual `cache_control`
metadata is needed. The TTL is inherited from the resolved model unless
`copilot.cache_ttl` overrides it; missing TTL metadata falls back to the standard
Anthropic settings default, not your Anthropic account configuration.

Use `copilot.cache_mode` to change this policy. Direct `anthropic.cache_mode`,
`anthropic.cache_ttl` and diagnostic settings do not affect Copilot. Explicit
request cache controls are still forwarded even when automatic planning is off.

## Compaction

Claude Messages models, except Haiku 4.5, Opus 5.6 and Sonnet 5.6, use Anthropic's
**server-side threshold compaction**: when a request's input reaches
`compaction.threshold` of the context window (at least 50,000 tokens, the API
minimum), Claude summarizes the earlier conversation into a `compaction` block and
continues the response. fast-agent keeps the block in history and sends it back;
the API ignores everything before it. fast-agent's own auto-compaction stands
aside for these models, so the two never compete.

- `/compact` still uses fast-agent's summary, on demand.
- Anthropic's on-demand compaction is not available: the gateway does not forward
  its beta header.
- Set `compaction.strategy: client` to use fast-agent's summary instead, or
  `compaction.auto: false` to turn automatic compaction off.

Opus and Sonnet 5.6 use client compaction because threshold compaction on their
Copilot routes is not yet verified.

GPT models, including GPT-6.3 Astra, use OpenAI
[provider-native checkpoints](../../guides/compaction.md#openai-provider-native-checkpoints)
by default (`copilot.native_compaction`, or `?compaction=client` per model).
GPT-6.3 Astra requires at least 20,000 `max_output_tokens` if a limit is set
on a checkpoint request. GPT-6.2 Astra and Sol use client compaction instead.

Add `?compaction=client` to a Claude model string to use fast-agent's summary
instead of threshold compaction.

## Transport and compatibility

GPT models default to **WebSockets**, using static curated capability metadata;
no remote catalog is required. GPT-6.3 Astra, GPT-6.2 Astra and GPT-6.2 Sol
use append-only history like OpenAI Responses: the system prompt
leads the input, and effort and structured-output changes are sent as
`configuration_update` items (see
[Responses prompt caching](../../guides/responses-caching.md)).
Select HTTP/SSE explicitly if needed:

```bash
fast-agent --model 'copilot.astra?transport=sse'
```

The default (and explicit `?transport=websocket`) has **no SSE fallback**.
Explicit `?transport=auto` tries WebSocket first, with SSE fallback on early errors.
Ordinary OpenAI/Codex Responses defaults to `auto`.
Claude models use SSE only. The native runtime does not query `/models`.

## Grok

[GitHub retired Grok 4.6 and Gemini 4 Argon](https://docs.github.com/en/copilot/reference/ai-models/supported-models#model-retirement-history)
on December 14, 2026. The old IDs still parse, but `copilot.grok-4.6` does not
switch to `xai.grok-4.6`.

`copilot.grok-4.7` uses the Responses route over HTTP/SSE only; the gateway
offers no WebSocket endpoint for it. It inherits the `xai.grok-*` model
parameters (reasoning efforts, shell profile, compaction threshold).
Verified through the gateway: streaming,
function tools (parallel and forced), stateless replay with encrypted
reasoning, structured outputs, inline images, prompt caching, reasoning
summaries and `?web_search=on`.

Not available on this route:

- Native compaction: the gateway rejects `compaction_trigger` and has no
  `/responses/compact`, so fast-agent's summary compaction is used.
- PDF input: as with direct `xai.grok-*`, PDF attachments are removed before
  sending, with a notice (the gateway rejects them).
- Custom (freeform) tools.
- xAI `x_search`: the gateway executes it, but fast-agent does not yet enable it
  for Copilot.

## Image attachments

Copilot Messages and Responses upload inline images to GitHub's Copilot chat
attachment service and send the returned URLs to the model. This is separate
from the unsupported Anthropic/OpenAI Files APIs. Uploads use the broker's
Copilot credential; upload failures fall back to inline images.

The adapter retains original image data in saved history. Upload URLs are cached
in memory per adapter and credential (up to 128 entries, refreshed after 30
minutes), not persisted into the session. Resuming a session uploads its images
again as needed. Per request, up to 20 image URLs are used on Messages and up to
50 on Responses (including existing URL images); additional images remain inline.

Inline request images are deterministically normalized (proportionally resized to
1,568 pixels on Messages and 2,048 pixels on Responses, with heavy opaque PNGs
re-encoded as JPEG when smaller; animated Messages images above 2,000 pixels are
flattened to the first frame). If a screenshot-heavy conversation still
approaches the route's HTTP body limit before token compaction triggers, the
oldest request images are omitted in a batch with a text placeholder down to a
low-water mark so subsequent turns preserve prompt caching while canonical
session history stays intact.

Run the live smoke test with existing Copilot credentials (uses inference quota):

```bash
uv run examples/copilot/image_upload_probe.py
```

It checks image recognition and URL reuse through Messages/SSE and
Responses/SSE and WebSocket, without printing credentials or attachment URLs.

## Document attachments

Inline PDFs are supported on Copilot Responses (SSE and WebSocket) and Claude
Messages. Local PDF attachments, including `attach_media` results, are sent
inline without a provider file upload. Responses wraps base64 file bytes in a
MIME data URL; Claude uses its native inline document source. Original history
is retained unchanged. Claude inline text/content document sources are also
allowed.

This does **not** enable the OpenAI or Anthropic Files APIs. Hosted file IDs and
document URL references remain rejected; attach a local copy instead. Gateway
model, file-size and context limits still apply.
