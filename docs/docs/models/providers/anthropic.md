---
title: Anthropic Provider
social:
  title: Anthropic Provider
  tagline: Configure Claude models, prompt caching, reasoning, structured outputs, and Anthropic web tools.
  description: Configure Claude models, prompt caching, reasoning, structured outputs, and Anthropic web tools.
  alt: fast-agent social card — Anthropic
---

Anthropic models support Text, Vision and PDF content. Caching is enabled by default, and Remote MCP is supported.

For Claude on Google Cloud, see [Claude on Vertex AI](vertex.md#claude-on-vertex).

## Streaming timeout

`streaming_timeout` limits HTTP read inactivity for Anthropic Messages, including
Copilot Messages. SSE pings keep a stream alive even when no text or other parsed
events arrive. It is not a total response deadline. Parsed-event timing is still
recorded for diagnostics.

`streaming_timeout=none` disables the read and stream-start timeouts; SDK
connect/write/pool limits remain unchanged. A numeric value also bounds stream
startup as before.

## Claude Opus 5.6 and Sonnet 5.6

| Model | Aliases | Claude API ID | Input / output per million tokens |
| --- | --- | --- | --- |
| Opus 5.6 | `opus`, `opus56` | `claude-opus-5-6` | $4 / $20 |
| Sonnet 5.6 | `sonnet`, `claude`, `sonnet56` | `claude-sonnet-5-6` | $2 / $10 |

Both models have a 1M-token context and 128K maximum output. Use
`anthropic-vertex.opus56` or `anthropic-vertex.sonnet56` on [Vertex](vertex.md).
On [Copilot](copilot.md), select 5.6 in the picker or use `copilot.opus56` or `copilot.sonnet56`.
`copilot.opus` still selects 5.5.

Programmatic tool calling (PTC) is on by default for both 5.6 models in supported
local POSIX environments. Use `sonnet?ptc=off`, `opus?ptc=off` or `--no-ptc`
to use direct tools instead. The 5.5 models still default to direct tools.

Before switching from 5.5:

- [Opus 5.6 requires 30-day data retention](https://platform.claude.com/docs/en/models/opus-5-6/migration-guide#data-retention)
  unless your organization qualifies for zero data retention. Pin `opus55` if needed.
- Both models always use adaptive thinking at `medium` effort by default.
  Use `sonnet?reasoning=high` to keep Sonnet 5.5's default effort, or
  `sonnet?reasoning=low` to minimize thinking. Stay on `sonnet55` for `between_tools`
  via `reasoning=off`. Thinking summaries arrive **after** reasoning finishes.
- Keep the system prompt, tools and conversation prefix unchanged when replaying
  signed thinking. On direct Anthropic and Vertex, fast-agent asks the API to drop
  mismatched thinking blocks rather than reject an edited conversation. This can
  increase token usage.
- For provider-managed MCP, use short server names made of ASCII letters, digits,
  hyphens and underscores. A name like `localhost:8080` can cause a 400 error.
- Use native JSON schema and `auto` or `none` tool choice. Both models reject
  forced tools, fixed thinking budgets and sampling controls. A successful HTTP
  response can still report `schema_enforcement_failed`; fast-agent treats it as
  a failure and does not dispatch the accompanying tools.

See the [Opus migration guide](https://platform.claude.com/docs/en/models/opus-5-6/migration-guide)
and [Sonnet migration guide](https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide).

## Claude Sonnet 5.5

`sonnet55` selects `claude-sonnet-5-5`.
`sonnet5` remains pinned to Sonnet 5.

```bash
# Uses ANTHROPIC_API_KEY (or anthropic.api_key in configuration).
uv run fast-agent go --model sonnet55
# Uses the existing Copilot login, not your Anthropic API key.
uv run fast-agent go --model copilot.sonnet55
```

Sonnet 5.5 has a 1M-token context and 128K maximum output. Adaptive thinking
defaults to `high` effort; `low`, `medium`, `high`, `xhigh`, and `max` are
supported. fast-agent requests `thinking: {"type": "adaptive", "display": "summarized"}`
by default on both API-key and Copilot routes, preserving adaptive thinking while
making progress summaries visible. Explicit request metadata can override display.
`reasoning=off` sends `thinking: {"type": "between_tools"}` rather
than `disabled`. This mode supports only low/medium/high effort; manual thinking
budgets and forced tool choice are rejected locally. Unsupported sampling controls
are removed. Preserve signed thinking blocks unchanged and keep history append-only.

See Anthropic's [Sonnet 5.5 migration notes](https://platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5).

## Structured output: current models

GPT-6 Astra/Sol/Luna and Opus and Sonnet 5.5/5.6 use JSON-schema output by
default on the routes that offer them. GPT-6 uses Responses `text.format`;
Claude uses Messages `output_config.format`. Regular tools may coexist with the
schema (`structured_tool_policy: always`). Request-level `no_tools` and `defer`
remain available. Do not select legacy `tool_use` output mode for Opus or Sonnet 5.5/5.6:
those models reject forced tool choice.

Local mocked-HTTP tests cover schema payloads, tool coexistence, tool suppression,
schema deferral, and Copilot header restrictions. Live Copilot smoke tests passed
on September 28, 2026 for all five models, both schema-only and tool-call-to-schema
round trips, including Sonnet 5.5 with `reasoning=off`. The accepted Sonnet wire ID
is `claude-sonnet-5.5`. Direct API smoke tests remain blocked by missing credentials
in the test environment.

Use `structured_schema()` for structured output through the normal agent tool
loop; `structured()` is the Pydantic-only output path and does not run that loop.
The live tool test reads a randomly generated value from a local function tool
and checks both tool execution and the final schema-validated value.

To verify real responses with your configured credentials and Copilot account
(this makes billable requests):

```bash
uv run pytest tests/e2e/structured/test_current_model_structured_outputs.py -q
# Or test only the 5.6 routes:
uv run pytest tests/e2e/structured/test_current_model_structured_outputs.py -q -k "opus56 or sonnet56"
```

## Claude Haiku 5.5

`haiku` and `haiku55` select `claude-haiku-5-5`. `haiku45` remains pinned to
Haiku 4.5.

```bash
# Uses ANTHROPIC_API_KEY (or anthropic.api_key in configuration).
uv run fast-agent go --model haiku55
# Uses the existing Copilot login, not your Anthropic API key.
uv run fast-agent go --model copilot.haiku55
```

Haiku 5.5 is the fast, low-cost model for high-volume work such as
classification, routing, extraction, and subagents. It has a 1M-token context and
128K maximum output. Adaptive thinking is on by default and defaults to `medium`
effort; `low`, `medium`, `high`, `xhigh`, and `max` are supported, and
`reasoning=off` sends `thinking: {"type": "disabled"}`. fast-agent requests
summarized thinking display, removes unsupported sampling controls, and streams
client tool input with `eager_input_streaming`. Unlike Opus/Sonnet 5.5, forced
tool choice is accepted (the response then starts with the tool call, without
thinking). Native JSON-schema structured output is supported.

Pricing is tiered on prompt size: $0.10/$0.50 per million input/output tokens up
to 100K prompt tokens, and $0.50/$2.50 above. The new tokenizer counts about 30%
more tokens than Haiku 4.5 for the same text. On Copilot the wire ID is
`claude-haiku-5.5`, with the same 1M context and 128K output limits.

See Anthropic's [Haiku 5.5 overview](https://platform.claude.com/docs/en/models/haiku-5-5/overview)
and [migration guide](https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide).

## Claude Opus 5.5

Released September 22, 2026. `opus55` selects `claude-opus-5-5`;
`opus5` remains pinned to Opus 5. Copilot uses `copilot.claude-opus-5.5`
(or `copilot.opus` / `copilot.opus55`).

- 1,000,000-token context and 128,000-token maximum output.
- Adaptive thinking is always on and cannot be disabled or assigned a manual
  token budget. Default effort is `medium`; `auto` leaves effort to the provider.
  Supported effort levels are `low`, `medium`, `high`, `xhigh`, and `max`, as
  confirmed in the [Anthropic effort documentation](https://platform.claude.com/docs/en/build-with-claude/effort).
  Fast-mode pricing is not assumed.
- Forced tool use is unsupported. Use `auto` or `none`, and native JSON mode for
  structured output on both direct Anthropic and Copilot routes. Legacy forced-tool
  output mode is rejected. Unsupported sampling controls
  are removed, as for Fable 5.1.
- Thinking blocks belong to their originating model and conversation. Do not
  transplant them into other conversations or models, or edit earlier history.
  Preserve empty signed thinking blocks and text between tool calls. Thinking
  display is omitted by the provider by default; fast-agent explicitly requests
  `thinking: {"type": "adaptive", "display": "summarized"}` on API-key and Copilot
  routes so progress is visible while adaptive thinking remains on.
- Anthropic pricing per million tokens: input **$4**, output **$20**, 5-minute
  cache writes **$5**, 1-hour cache writes **$8**, cache reads **$0.20**.
  Cache reads are **5%** of input price, not 10%. These are not Copilot charges.

## Claude Fable 5.2

Released November 2026. Use `claude-fable-5-2` (for example,
`fast-agent go --model "claude-fable-5-2?reasoning=xhigh"`); Copilot uses
`copilot.claude-fable-5.2`. `fable` and `fable52` select Fable 5.2; `fable51` and `fable5`
pin the older versions. On Copilot, `copilot.fable` and the short form `cp.fable` select
Fable 5.2.

The request contract matches Fable 5.1: 1M-token context, up to 128K output tokens
(including thinking), always-on adaptive thinking with `auto` leaving effort at the
API default (`high`), sampling controls removed before sending, `auto`/`none` tool
choice only, and native JSON structured output on both direct and Copilot routes.

What differs from Fable 5.1:

- The thinking prefix check applies to **every** account, not only accounts created
  after August 31, 2026. A thinking block is only valid against the exact system
  prompt, tools, and history that preceded it, so changing any of those mid-conversation
  (for example, `/connect` adding MCP tools, or editing the system prompt) would
  otherwise fail every later request. On the direct API, fast-agent sends
  `thinking.block_binding.prefix_mismatch_behavior: "drop_block"` (beta
  `thinking-binding-controls-2026-08-01`) for models that run this check (Fable 5.1/5.2,
  Opus/Sonnet/Haiku 5.5), so the API drops the stale thinking and the conversation
  continues; the next turn may use more output tokens. Copilot does not need this.
- Fable 5.1 and earlier models cannot read Fable 5.2 thinking blocks; switching models
  mid-conversation drops them (the request still succeeds).
- No Priority Tier. Requires 30-day data retention, as for Fable 5.1.
- Anthropic pricing per million tokens: input **$8**, output **$40**, 5-minute cache
  writes **$10**, 1-hour cache writes **$16**, cache reads **$0.20** (2.5% of input).
  Batch is $4/$20. Fast mode ($16/$80) is not enabled by fast-agent.

See the official [migration guide](https://platform.claude.com/docs/en/models/fable-5-2/migration-guide)
and [preserved thinking](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking).

## Claude Fable 5.1

Use `claude-fable-5-1` (for example, `fast-agent go --model "claude-fable-5-1?reasoning=max"`).
`fable51` selects Fable 5.1; `fable` now selects Fable 5.2.

- 1M-token context; up to 128K output tokens, including thinking.
- Adaptive thinking is always on. `auto` leaves effort at the API default (`high`);
  supported levels are `low`, `medium`, `high`, `xhigh`, and `max`. Thinking cannot
  be disabled or configured with a manual token budget.
- Sampling controls (`temperature`, `top_p`, `top_k`) are removed before sending.
- Tool choice supports `auto` and `none`, not forced/required tools. Use native
  JSON structured output rather than `tool_use` mode; unsupported forcing fails locally.
- Preserve thinking blocks unchanged, including empty signed blocks, and keep
  history append-only. Editing earlier turns invalidates thinking; earlier models
  cannot read Fable 5.1 thinking blocks. Assistant prefill is unsupported.
- Requires 30-day data retention unless Anthropic expressly authorizes otherwise.
  Input/output pricing is $10/$50 per million tokens; cache reads are $0.25/MTok.

Per-message effort, turn-scoped system messages, and progress-update betas are
not enabled automatically by this integration.

See the official [overview](https://platform.claude.com/docs/en/models/fable-5-1/overview),
[migration guide](https://platform.claude.com/docs/en/models/fable-5-1/migration-guide),
and [thinking constraints](https://platform.claude.com/docs/en/build-with-claude/thinking).

**YAML Configuration:**

```yaml
anthropic:
  api_key: "your_anthropic_key" # Optional if ANTHROPIC_API_KEY or Anthropic SDK credentials are available
  base_url: "https://api.anthropic.com/v1" # Default, only include if required
  cache_mode: "auto" # Options: off, prompt, auto (default: auto)
  cache_ttl: "5m" # Options: 5m, 1h (default: 5m)
  cache_diagnostics: false # First-party Anthropic cache-miss diagnosis (debug only)
  web_search:
    enabled: false
    # max_uses: 3
    # allowed_domains: ["example.com", "*.docs.example.com"]
    # blocked_domains: ["social.example"]  # mutually exclusive with allowed_domains
    # user_location:
    #   type: approximate
    #   city: "London"
    #   country: "UK"
  web_fetch:
    enabled: false
    citations_enabled: false
    # max_uses: 3
    # max_content_tokens: 4096
    # allowed_domains: ["example.com"]
    # blocked_domains: ["tracking.example"]  # mutually exclusive with allowed_domains
```

**Environment Variables:**

- `ANTHROPIC_API_KEY`: Your Anthropic API key
- `ANTHROPIC_AUTH_TOKEN`: Bearer token auth supported by the Anthropic SDK
- `ANTHROPIC_PROFILE` / `ANTHROPIC_CONFIG_DIR`: Select Anthropic SDK profile credentials
- `ANTHROPIC_BASE_URL`: Override the API endpoint

**Authentication precedence:**

**fast-agent** first uses an explicit `anthropic.api_key`, then `ANTHROPIC_API_KEY`. If neither is
set, it constructs the Anthropic SDK client without an API key so the SDK can use its own credential
chain, including `ANTHROPIC_AUTH_TOKEN`, profile credentials, and workload identity federation
environment variables. `fast-agent check` reports these as Anthropic SDK credentials when the SDK
finds an auth source.

**Caching Options:**

The `cache_mode` setting controls how prompt caching is applied:

- `off`: No caching, even if global `prompt_caching` is enabled
- `prompt`: Caches tools, system prompt, and template content
- `auto`: Also advances cache checkpoints through recent conversation turns (default)

The `cache_ttl` setting controls how long cached content persists:

- `5m`: Standard 5-minute cache (default)
- `1h`: Extended 1-hour cache (additional cost)

The TTL is a user policy choice. A 5-minute cache has a lower write premium and
usually pays off after one future read. A 1-hour cache survives longer gaps but
has a higher write premium and generally needs two future reads to pay off.
For long-running managed processes, pair the extended cache with a model-local
wait such as `opus?poll_period=3000`; the wait returns early if the process
finishes and leaves margin before the one-hour cache expires.
Anthropic silently skips cache writes when the marked prefix is below the
model's minimum cacheable size; check the cache creation/read usage fields
before treating an early request as a cache miss.

Set `cache_diagnostics: true` only while debugging against the first-party
Anthropic API. It enables Anthropic's cache-diagnosis beta and records the
provider's cache-miss reason in the `fast-agent-provider-diagnostics` response
channel. It is disabled by default and is not sent by Anthropic-on-Vertex.

**Reasoning + Structured Outputs:**

Claude reasoning support depends on the model family:

| Model family | fast-agent aliases | Reasoning mode | Effort values | Task budget |
| --- | --- | --- | --- | --- |
| Claude Opus 5.6 | `opus`, `opus56` | adaptive, always on | `auto`, `low`, `medium`, `high`, `xhigh`, `max` | supported |
| Claude Opus 5.5 | `opus55` | adaptive, always on | `auto`, `low`, `medium`, `high`, `xhigh`, `max` | not enabled |
| Claude Opus 5 | `opus5` | adaptive, on by default | `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off` | supported |
| Claude Opus 4.8 | `opus4`, `opus48` | adaptive | `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off` | supported |
| Claude Opus 4.7 | `opus47` | adaptive | `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off` | supported |
| Claude Opus 4.6 | `opus46` | adaptive | `auto`, `low`, `medium`, `high`, `max`, `off` | not supported |
| Claude Sonnet 5.6 | `sonnet`, `claude`, `sonnet56` | adaptive, always on | `auto`, `low`, `medium`, `high`, `xhigh`, `max` | supported |
| Claude Sonnet 5.5 | `sonnet55` | adaptive or `between_tools` | `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off` | not enabled |
| Claude Sonnet 5 | `sonnet5` | adaptive | `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off` | not supported |
| Claude Sonnet 4.6 | `sonnet46` | adaptive | `auto`, `low`, `medium`, `high`, `max`, `off` | not supported |
| Older Claude 4.x / Haiku | `haiku`, pinned older IDs | token budget | `1024+` token budgets, or preset aliases | not supported |

Adaptive models that require an explicit setting use `thinking: {"type": "adaptive"}` under the
hood. Opus 5 has adaptive thinking on by default, so **fast-agent** omits the field for `auto`.
Use effort levels (`low`, `medium`, `high`, `xhigh` where supported, `max`) or `auto` with
`anthropic.reasoning`:

```yaml
anthropic:
  reasoning: "high"
```

`auto` leaves the effort level to the provider. Do not configure fixed thinking budgets for
these models; use effort levels instead.

`task_budget` is available on the models marked **supported** above. It gives the model a visible token
budget for a full agentic loop, so the model can self-moderate. It is different from `max_tokens`,
which is still the enforced ceiling for one response:

```yaml
anthropic:
  reasoning: "xhigh"
  task_budget: 128k
```

Anthropic models using budget-based thinking default to **reasoning on** with a **1024 token budget**.
Use `anthropic.reasoning` to set a budget, map from effort aliases, or disable reasoning entirely:

```yaml
anthropic:
  reasoning: 16000 # Reasoning budget tokens (minimum: 1024)
```

- Disable reasoning with `reasoning: "0"`, `reasoning: "off"`, or `reasoning: false`.
- Budget models also accept `low`/`medium`/`high`/`max` to map to preset budgets.
- The reasoning budget must be less than `max_tokens`. If you set a budget that meets/exceeds
  `max_tokens`, **fast-agent** raises `max_tokens` so the budget fits.

You can also set reasoning per run using the model string:

- `sonnet?reasoning=low`
- `opus5?reasoning=xhigh&task_budget=128k`
- `opus47?reasoning=auto&task_budget=64k`
- `claude-opus-4-6?reasoning=auto`

**Structured output selection (Anthropic JSON schema vs tool_use):**

- Models that support the `structured-outputs-2025-11-13` feature default to JSON schema output
  (`structured_output_mode: json`). This mode **is compatible with reasoning**.
- Older models default to the legacy `tool_use` structured output flow. `tool_use` **is not compatible
  with reasoning** — **fast-agent** disables reasoning when tool-forced structured output is selected.
- On [Vertex AI](vertex.md#optional-claude-features), native JSON schema requires
  Google Cloud policy approval. `auto` uses it for models that reject forced tools
  and uses non-strict `tool_use` otherwise.

You can override the structured output mode explicitly:

```yaml
anthropic:
  structured_output_mode: auto # auto (default), json, or tool_use
```

Deprecated: `thinking_enabled` and `thinking_budget_tokens` are ignored. Use `reasoning`.

**Built-in Anthropic web tools (`web_search` + `web_fetch`):**

**fast-agent** can enable Anthropic server-side web tools directly (these are not MCP tool calls):

- `anthropic.web_search.enabled: true`
- `anthropic.web_fetch.enabled: true`

Optional controls:

- `max_uses`
- `allowed_domains` / `blocked_domains` (mutually exclusive)
- `web_search.user_location` (approximate city/region/country/timezone)
- `web_fetch.max_content_tokens`
- `web_fetch.citations_enabled`

You can override per run in the model string:

- `claude-opus-4-6?web_search=on&web_fetch=on`
- `sonnet?web_search=off`

Supported values are `on`/`off` (also accepts `true`/`false`, `1`/`0`).

Version policy is model-aware:

- Claude Opus 5 supports `web_search_20260209` but does not support `web_fetch`.
- Claude 4.6 models use `web_search_20260209` and `web_fetch_20260209`
  (with required beta header `code-execution-web-tools-2026-02-09`).
- Other supported Anthropic models use legacy versions
  (`web_search_20250305`, `web_fetch_20250910`).

**Provider-managed remote MCP:**

The direct `anthropic` provider supports provider-managed remote MCP servers
declared with `management: provider` under `mcp.servers` or card `mcp_connect`
entries.

- Supported on `anthropic`
- Not supported on `anthropic-vertex`
- Server must be a remote `http`/`sse` URL
- Use `access_token` for bearer auth if required

See [Configuration Reference](../../ref/config_file/#mcp-server-configuration)
for the MCP server schema and
[Agent Cards](../../agents/defining/agent_cards.md#configure-mcp-servers-and-filters)
for card-scoped runtime targets.


**Model Name Aliases:**

--8<-- "_generated/model_aliases_anthropic.md"
