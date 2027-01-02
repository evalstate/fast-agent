---
title: DeepSeek
social:
  title: DeepSeek
  tagline: Configure DeepSeek models, credentials, and model aliases in fast-agent.
  description: Configure DeepSeek models, credentials, and model aliases in fast-agent.
  alt: fast-agent social card — DeepSeek
---

# DeepSeek

Use the `deepseek` provider for fast-agent's native DeepSeek Responses route.
It uses a stateless Responses API over SSE and supports `deepseek-flash`
(DeepSeek V4.1 Flash) and `deepseek-v4-pro`. Flash supports vision, a 1M-token
context window, and up to 384K output tokens.

Programmatic tool calling (PTC) is on by default for Flash and Pro on supported local POSIX systems.
Use `deepseek?ptc=off` or `--no-ptc` to disable it.

The retired API IDs `deepseek-v4-flash` and `deepseek-v4-flash-vision-exp`
remain accepted: DeepSeek redirects them to V4.1 Flash. They are no longer
listed in the model picker.

## Setup

Create a key in the [DeepSeek platform](https://platform.deepseek.com/) and set:

```bash
export DEEPSEEK_API_KEY="..."
```

Then run the built-in alias:

```bash
fast-agent go --model deepseek \
  --message "Explain why 37 × 41 equals 1517."
```

The explicit model string is:

```text
deepseek.deepseek-flash
```

The aliases `deepseek-v41` and `DeepSeek-V4.1-Flash` also select
`deepseek.deepseek-flash`. These are explicit V4.1 selection names, not
immutable snapshot pins: the upstream API ID is still `deepseek-flash`.

Periods in model names are preserved after the provider prefix. However,
`deepseek.DeepSeek-V4.1-Flash` is not an accepted native API ID; use the bare
alias `DeepSeek-V4.1-Flash` or `deepseek-v41` instead. Hugging Face repository
names belong under the separate `hf.` provider prefix.

Select V4 Pro with:

```bash
fast-agent go --model deepseekpro
```

or its explicit model string:

```text
deepseek.deepseek-v4-pro
```

The `deepseekvision` alias also selects V4.1 Flash:

```bash
fast-agent go --model deepseekvision --message "Describe this image."
```

or its explicit model string:

```text
deepseek.deepseek-flash
```

V4.1 Flash accepts JPEG, PNG, GIF, and WebP images from inline data or
public URLs. Attach images through the TUI or other fast-agent input surfaces;
the native adapter sends them as Responses API `input_image` parts.

The native provider rejects other model names such as `deepseek-chat` and
`deepseek-reasoner`.

## Configuration

Only the API key is required:

```yaml
deepseek:
  api_key: "${DEEPSEEK_API_KEY}"
```

The complete provider shape is:

```yaml
deepseek:
  api_key: "${DEEPSEEK_API_KEY}"
  base_url: "https://api.deepseek.com"
  default_model: "deepseek-flash"
  reasoning: "max"
  web_search:
    enabled: false
  # default_headers:
  #   X-Custom-Header: value
```

`base_url`, `default_model`, and `default_headers` are optional. A configured
`default_model` accepts `deepseek-flash`, `deepseek-v4-pro`, and the two
retired Flash IDs above. `deepseek-flash` is the default when omitted.

Run `fast-agent check` after configuring credentials.

## Reasoning

fast-agent intentionally defaults reasoning to `max`; DeepSeek itself defaults
to `high` when effort is omitted. The native Responses payload uses
`reasoning: {"effort": "none|low|high|max"}`, with `none` disabling thinking.
Select an effort in the model string:

```bash
fast-agent go --model "deepseek?reasoning=none" --message "Answer directly."
fast-agent go --model "deepseek?reasoning=low" --message "Solve this problem."
fast-agent go --model "deepseek?reasoning=high" --message "Solve this problem."
fast-agent go --model "deepseek?reasoning=max" --message "Solve this problem."
```

Supported values are `none`, `low`, `high`, and `max`. DeepSeek returns
reasoning separately from visible assistant text; fast-agent preserves it in
the reasoning channel and replays it when continuing a tool-use turn.

By default, fast-agent omits `max_output_tokens` on the native DeepSeek route,
letting the provider choose its output allowance instead of reserving the model's
maximum output capacity on every request. Explicit `max_tokens` request parameters
are still forwarded as `max_output_tokens`. Automatic compaction continues to use
the full context window and the configured threshold.

`max_output_tokens` includes hidden reasoning. Leave enough output headroom
when reasoning is enabled rather than treating the setting as a visible-text
budget.

## Tools, structured output, and web search

The native route supports:

- function tools;
- JSON Schema structured output;
- provider-managed web search.

Enable web search in configuration:

```yaml
deepseek:
  web_search:
    enabled: true
```

Or enable it for one model selection:

```bash
fast-agent go --model "deepseek?web_search=true"
```

DeepSeek currently accepts the web-search enablement toggle. Generic
OpenAI-style search context, domain, and location options are not forwarded by
the adapter.

When forcing a specific function with `tool_choice`, use `reasoning=none`.
Automatic tool selection supports reasoning.

## Stateless Responses behavior

DeepSeek's route differs from OpenAI's stateful Responses API:

- requests use SSE; WebSocket transport is not supported;
- server-side response storage and continuation are not used;
- service tiers are not supported;
- image input is supported by V4.1 Flash, including the retired Flash IDs;
- PDF, audio, video, and general file inputs are not supported;
- OpenAI-only request fields such as `include`, `parallel_tool_calls`,
  `service_tier`, and `store` are omitted.

Conversation and tool continuation still work because fast-agent sends the
required history on each stateless request.

## Hugging Face routes are separate

Aliases such as `deepseek-hf`, `deepseek41-hf` and `deepseek-v41-hf` use
[Hugging Face Inference Providers](huggingface.md), not the native DeepSeek API.
They use the [selected Hub identity](huggingface.md#choosing-a-hub-identity)
and the capabilities of the selected inference provider.

Since December 14, 2026, DeepSeek serves the `DeepSeek-V4.1-Flash-1214`
checkpoint as `deepseek-flash`. `deepseek-hf` runs the same checkpoint
(`hf.deepseek-ai/DeepSeek-V4.1-Flash-1214:fireworks-ai`) via Fireworks on Hugging Face.
`deepseek41-hf` and `deepseek-v41-hf` remain on the original September 10
V4.1 Flash checkpoint.

Use `deepseek` when you want the native DeepSeek Responses route. Use an `hf.`
model string or a `deepseek-*-hf` alias when you want a Hugging Face-hosted
route.

## Model aliases

--8<-- "_generated/model_aliases_deepseek.md"

## Official documentation

- [DeepSeek platform](https://platform.deepseek.com/)
- [DeepSeek API documentation](https://api-docs.deepseek.com/)
- [DeepSeek thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)
- [DeepSeek vision guide](https://api-docs.deepseek.com/guides/vision)
- [DeepSeek models and pricing](https://api-docs.deepseek.com/quick_start/pricing)

See [Models Reference](../models_reference/) for the generated capability row,
context limit, output limit, and supported input modalities.
