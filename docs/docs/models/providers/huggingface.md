---
title: Hugging Face
social:
  title: Hugging Face
  tagline: Configure Hugging Face Inference Providers, routing, and model aliases in fast-agent.
  description: Configure Hugging Face Inference Providers, routing, and model aliases in fast-agent.
  alt: fast-agent social card — Hugging Face
---

# Hugging Face

Use the `hf` provider for [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/en/index).

```yaml
hf:
  api_key: "${HF_TOKEN}"
  # default_provider: groq # optional: groq, fireworks-ai, cerebras, etc.
```

Use `hf.<model_name>[:provider]` to specify models. Without a suffix, fast-agent uses `hf.default_provider` or `HF_DEFAULT_PROVIDER` if set, otherwise Hugging Face auto-routes the request.

```bash
fast-agent --model kimi
fast-agent --model kimi26instant
fast-agent --model hf.openai/gpt-oss-120b
fast-agent --model hf.moonshotai/Kimi-K3:fireworks-ai
fast-agent --model "hf.moonshotai/Kimi-K2.6:deepinfra?reasoning=on"
```

Kimi K3.1 Pro is available via Fireworks using
`hf.moonshotai/Kimi-K3.1-Pro:fireworks-ai` (`HF_TOKEN` required).
This route supports images and top-level
`reasoning_effort` (`low`, `high`, `max`; default `max`), with preserved reasoning
history. It is also the default HF model and the target of `kimi`/`kimithink`.
See the [generated PTC model defaults](../../ref/config_file.md#ptc-model-defaults);
`--no-ptc` or `?ptc=off` disables PTC.
Structured-output requests use standard `json_schema` with local validation.
See [Moonshot](moonshot.md) for the native route and model details.

Curated aliases such as `kimi`, `deepseek-hf`, `glm`, and `qwen35` include provider choices and request defaults. Capabilities and supported parameters vary by backing provider; see the route-specific notes below.

## Inference cost

When Hugging Face Router reports a USD cost for a completion, fast-agent saves it
with the inference usage. The session summary and ATIF export include a total
only when every recorded inference has a known cost. The `usage-tracker` plugin
prefers reported costs and can estimate missing costs using its pricing catalog.

## Tencent Hy4.1 Flash

`hy4.1-flash` selects `hf.tencent/Hy4.1-flash:deepinfra`. The older
`hy4-flash` alias still works but no longer appears in the picker.
Hy4.1 Flash enables PTC by default; use `hy4.1-flash?ptc=off` to disable it.
The new route supports text and
images, tools and structured output, with a 1,048,576-token context and up to
131,072 output tokens. Reasoning defaults to `high`; use `?reasoning=off` to
send `reasoning_effort: none` through HF.

```bash
fast-agent --model hy4.1-flash
fast-agent --model 'hy4.1-flash?reasoning=off'
```

## Inference Provider changes — 23 December 2026

The [HF router catalog](https://router.huggingface.co/v1/models) no longer lists
the previous Together, Novita and Z.ai pins for these presets. **When upgrading
to 0.11.4**, replace retired picker names in saved configurations. For example,
change `Kimi K3.1 Pro (together)` to `kimi` or `GLM 5.3 (novita)` to `glm53`.
The error for a retired name suggests a replacement. Explicit provider suffixes
are not silently redirected.

| Preset | Current backend |
| --- | --- |
| `kimi`, `kimithink`, `deepseek41-hf`, `deepseek-v41-hf` | Fireworks |
| `glm`, `glm54` | Prime Intellect (GLM-5.4, added December 24) |
| `glm53`, `glm53flash`, `glm52`, `glimmer`, `hy4` | DeepInfra |
| `beam` | Reflection |
| `glm5` | Amazon Bedrock (JSON object mode with local validation) |
| `minimax2.5` | DigitalOcean (65,536 context, 58,982 maximum output) |
| `kimi25`, `kimi25instant`, `kimi-2.5` | Auto: Azure rejected images, while Bedrock did not reliably return schema JSON. Leave the default provider unset to allow both. |

Model details show the context and output limits of a pinned backend. If you
set a smaller `context_window`, compaction uses that window. For example,
`minimax2.5?context_window=32k&compact_at=80%` triggers at 25,600 tokens.

The older Kimi K3 picker entry and `inkling` retain their working Fireworks
and DeepInfra routes respectively. `deepseek-hf` still selects the December
checkpoint, not the original September version.

All 22 picker entries tested on December 23 returned text in live fast-agent checks. We
also tested the replacements with tool calls, structured output and, where
supported, images. These were small requests, not full context-window tests.

Hy4 uses a separate schema-only turn after tool execution. It returned a
wrong number in valid JSON once, then passed six repeat checks. It recognized
a 512×512 color swatch but was unreliable on a 64×64 swatch.

Routed requests use top-level `reasoning_effort` rather than backend-specific
thinking controls. Kimi K2.5/K2.6, GLM 5/5.2, Hy4 and Qwen 3.5/3.6 can disable
reasoning with `?reasoning=off` or `?reasoning=none`. MiniMax M2.5 has no
exposed reasoning control.

For Hugging Face effort-based models that cannot disable reasoning, saved or typed
`?reasoning=none` / `?reasoning=off` now maps to the lowest exposed effort,
not the default. This adjustment is logged once per model instance; model-string
adjustments have no separate console notification. `/model reasoning` reports
the effective effort when changed interactively. Reasoning remains enabled.
This fallback is Hugging Face-only; other providers keep their existing behavior.
HF models with a disable control still disable for both `none` and `off`.

## Amazon Ergo

`ergo` selects [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) on Amazon Bedrock through Hugging Face Inference Providers (`hf.Amazon-FMR/Ergo:amazon-bedrock`):

```bash
fast-agent --model ergo
fast-agent --model hf.Amazon-FMR/Ergo:amazon-bedrock
```

Amazon Ergo is **text-only** (image, PDF, audio, and video attachments are not supported and are removed before sending). It has a 1,048,576-token (1M) context window and a 131,072-token (128K) maximum output limit. Fast-agent omits `max_tokens` by default so the backend default applies; `ergo?max_tokens=...` sends an explicit limit (clamped to 131,072).

Reasoning is fixed and always enabled — Amazon Ergo always reasons, and `reasoning_effort: "none"` is rejected upstream, so no reasoning effort or disable toggle is exposed. Streamed reasoning is preserved verbatim and replayed as `reasoning_content`.

Structured output uses `json_schema`. When tools are available, fast-agent uses the two-phase `defer` policy (tools first, then a schema-only final turn without tools), because combined `tools` + `json_schema` requests can skip tool calls. Programmatic tool calling (`ptc`) is off by default; enable it with `ergo?ptc=on` or `--ptc`.

## GLM-5.4

[GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) is first in the Hugging Face
model picker: **GLM 5.4 (primeintellect)** (`glm` or `glm54`), then
**GLM 5.4 (modal)** (`glm:modal`), the higher-throughput alternative. The
[HF router listing](https://router.huggingface.co/v1/models) on December 24
quoted $1.20/$4.00 per million input/output tokens for Prime Intellect and
$1.40/$4.40 for Modal. Use `glm53` to stay on GLM-5.3.

```bash
fast-agent --model glm
fast-agent --model "glm54:modal?reasoning=high"
fast-agent --model "glm?ptc=off"
fast-agent --model "glm?context_window=256k&max_tokens=32768"
```

Both presets enable programmatic tool calling (PTC) by default. Use `?ptc=off`
for direct calls. For structured output with tools, fast-agent runs tools first
and requests `json_schema` separately. These defaults are based on the published
route capabilities, not a live PTC comparison.

HF advertises **text only** and a **1,048,576-token context** shared by input
and output. The default auto-compaction threshold is 85% (891,290 input tokens).
A smaller `context_window` changes the window used for compaction.

By default, fast-agent omits `max_tokens` and lets the backend choose the output
budget. It does not reserve the advertised maximum for every request. Explicit
`max_tokens` values are capped at the route limit below, not dynamically reduced
by the prompt size. Leave enough context for both the prompt and completion.

| HF backend | Maximum completion tokens |
| --- | ---: |
| Prime Intellect, Modal and other listed routes except those below | 943,718 |
| Baseten | 262,144 |
| Amazon Bedrock, Inworld, Mistral, Parasail | 131,072 |

Reasoning is mandatory: `low`, `high` or `max` (default). `off` maps
to `low`. fast-agent replays `reasoning_content` across tool calls, matching
the [chat template](https://huggingface.co/zai-org/GLM-5.4/blob/main/chat_template.jinja).

If a tool-enabled request spends its whole output budget on reasoning, without
an answer or a tool call, fast-agent can retry once with a temporary recovery
note. This is on by default and is not specific to GLM. See
[reasoning exhaustion recovery](../../ref/config_file.md#reasoning-exhaustion-recovery)
for the eligibility checks and how to opt out.

## GLM-5.3 and GLM-5.3-Flash

`glm53` selects `hf.zai-org/GLM-5.3:deepinfra`; `glm53flash` selects
`hf.zai-org/GLM-5.3-Flash:deepinfra`. `glm52` selects GLM-5.2 on DeepInfra.
For the native provider, see [Z.ai](zai.md).

```bash
fast-agent --model glm53
fast-agent --model "glm53flash?reasoning=low"
fast-agent --model "hf.zai-org/GLM-5.3:deepinfra?reasoning=high"
fast-agent --model "hf.zai-org/GLM-5.3-Flash:deepinfra?reasoning=max"
```

Reasoning is always on, with `low`, `high`, and `max` effort levels (default
`max`). `minimal` maps to `low` and `medium` to `high`; requests to disable
reasoning (`none`/off) map to `low` with a one-time logged warning. Each route
sends top-level `reasoning_effort`.

Streamed reasoning is preserved exactly and replayed as `reasoning_content` on
later turns and tool-result continuations.

DeepInfra uses standard `json_schema` with local validation. Other backends
use JSON object mode with schema instructions.
With tools available, structured output uses the two-phase `defer` policy on all
HF routes (tools first, then a schema-only final turn); native [Z.ai](zai.md) is unchanged.

[GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) is text-only.
[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) accepts text and
images through HF; native Z.ai PDF/MOV support is not available on HF routes.
In live checks Flash sometimes lost the tool result when combining PTC and
structured output. Use `glm53flash?ptc=off` for direct function calls in
that workflow.

## DeepSeek V4.1 Flash

`deepseek-hf` selects [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
via Fireworks. Select `deepseek-hf-coreweave` to use the same checkpoint via
CoreWeave. Both routes pin the December 14 checkpoint, which the
[native DeepSeek route](deepseek.md) also serves as `deepseek-flash`.

```bash
fast-agent --model deepseek-hf
fast-agent --model deepseek-hf-coreweave
fast-agent --model "deepseek-hf?reasoning=high"
fast-agent --model "hf.deepseek-ai/DeepSeek-V4.1-Flash-1214:fireworks-ai?reasoning=off"
```

The profile supports text and image input (JPEG, PNG, WebP and GIF), text
output and a 1,048,576-token context window. For the 1214 checkpoint, fast-agent
omits `max_tokens` by default so the provider chooses the output budget. Set an
explicit limit with `?max_tokens=...` on either alias.
The [HF request size limit](#inline-images-and-the-request-size-limit)
still applies to inline images.

Reasoning defaults to `max`. Fast-agent sends `none`, `low`, `high` or `max`
as top-level `reasoning_effort`; `reasoning=off` sends `none`. Generic efforts
map from `minimal` to `low`, `medium` to `high` and `xhigh` to `max`.
Reasoning history is replayed as `reasoning_content`.

Structured output uses `json_schema`. With tools available, the default
`defer` policy runs a tools-only phase before requesting a schema-only final
answer without tools. `?structured_tools=always` requests both together.
Programmatic tool calling (PTC) is on by default for DeepSeek Flash models,
including earlier checkpoints. Use `?ptc=off` or `--no-ptc` to disable it.

Live checks on Fireworks and CoreWeave on December 16, 2026 verified streaming,
all reasoning settings (including no reasoning-channel output for `off` and `none`), PNG
input, two parallel tool calls and their follow-up, and schema output both
directly and after a tool call.

### October 17 checkpoint

To select the October checkpoint explicitly, specify
`hf.deepseek-ai/DeepSeek-V4.1-Flash-1017:fireworks-ai`.
The November 15 checks below describe the former Novita route, not Fireworks.

On Novita, fast-agent omits `max_tokens` by default. An explicit limit is
honored up to 393,216 tokens. Combined schema and tool requests sometimes
produced fenced JSON that failed validation; the two-phase default passed.

PDF, audio and video input are not advertised. Fast-agent removes unsupported
attachments and warns the user, but the request currently does not tell the
model that an attachment was removed. **When no tools are offered, the model
can write tool-call markup as plain text**, including DeepSeek DSML,
`<tool_call>` JSON or `<terminal>` tags. This occurred after an unsupported
PDF was removed and on file-listing prompts without tools. That text is not an
executed tool call. With tools offered, the tested calls were native and
executed correctly.

Live fast-agent onboarding on November 15, 2026 verified streaming, every
exposed reasoning effort including `off`, shell and function tool loops with
parallel calls, multi-turn reasoning replay, PNG input and image tool results,
and schema output directly and after a tool call through
`hf.deepseek-ai/DeepSeek-V4.1-Flash-1017:novita`. Other backends are not covered
by this fast-agent conformance result.

### Original September 10 checkpoint

```bash
fast-agent --model deepseek41-hf
fast-agent --model "deepseek41-hf?reasoning=low"
fast-agent --model "hf.deepseek-ai/DeepSeek-V4.1-Flash:fireworks-ai"
```

`deepseek41-hf` and `deepseek-v41-hf` select
the original `deepseek-ai/DeepSeek-V4.1-Flash` checkpoint on Fireworks; they are
pinned there and do not follow `deepseek-hf`. Omitting the backend uses the
configured HF default provider or HF auto-routing; other backends fall back to
the same model-level request profile, not automatic retry/failover.

The HF profile inherits V4.1's vision support, 1,048,576-token context,
393,216-token output limit, and JSON Schema mode. Backend limits and capabilities
may differ. Reasoning history is replayed as `reasoning_content`. Structured
output with tools uses the same two-phase `defer` policy as `deepseek-hf`: the
combined schema+tools request failed validation intermittently on Novita.

Requests send top-level `reasoning_effort`: `max` by default, with `low`,
`high`, and `max` available. As of 15 November 2026, this checkpoint cannot
disable reasoning: `none` and off are no longer offered. Saved or typed
`?reasoning=none` / `?reasoning=off` maps to `low`, not the default `max`,
with a one-time logged warning. The accepted efforts showed no measurable
difference in the probes. No numeric effort conversion is
made; the README's raw-weights range of 1–100 does not establish API semantics.
The 1017 checkpoint retains working `none`/off support.

Earlier September harness checks passed a tool-call roundtrip and synthetic
image recognition. Their off result predates the OpenRouter routing change
and no longer describes the current route.

## Qwen3.8 27B

Use the canonical [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B)
model ID with the Hugging Face router:

```bash
fast-agent --model "hf.Qwen/Qwen3.8-27B?reasoning=xhigh"
fast-agent --model "hf.Qwen/Qwen3.8-27B?reasoning=low"
fast-agent --model "hf.Qwen/Qwen3.8-27B?reasoning=off"
```

The model has a native 262,144-token context window. Its optional 1M context
requires an explicitly configured YaRN deployment; dedicated endpoints should
use the limit returned by their own `/v1/models` response.

Qwen3.8 thinking is enabled by default. Fast-agent supports the documented
`low`, `medium`, and `xhigh` reasoning efforts. Although the upstream model
defaults to `xhigh`, fast-agent uses `medium`: repeated fixed-answer trials
matched `xhigh` correctness with materially lower completion usage and latency.
Use `reasoning=xhigh` when maximum deliberation matters more than throughput.
`reasoning=off` sends `chat_template_kwargs.enable_thinking: false`. Historical
reasoning is replayed as `reasoning_content`, preserving the model's default
multi-turn thinking behavior.

In direct mode, Qwen3.8 uses the `grok_shell` execution profile by default. It exposes `shell`
with explicit timeout, background, and working-directory fields alongside the
unified `process` tool. Set `shell_execution.tool_profile` explicitly to
override automatic model selection.

The model card recommends `temperature=1.0`, `top_p=0.95`, `top_k=20`,
`min_p=0.0`, `presence_penalty=0.0`, and `repetition_penalty=1.0` for thinking
mode. Put these values in a model overlay when a dedicated endpoint should use
them by default.

The model profile supports text, JPEG/PNG/WebP images, and MP4 video. Live
fast-agent onboarding on August 22, 2026 verified streamed reasoning, reasoning
disable, shell tool execution and continuation, JSON-object structured output,
tool-assisted structured output, local image and video attachments, and usage
accounting on a dedicated Hugging Face OpenAI Chat Completions endpoint. JSON
object mode is advertised; JSON Schema mode is not.

For tool-assisted structured output, fast-agent defers JSON-object enforcement
until after the tool result. In repeated live trials, enforcing JSON while
tools were still active caused the model to fabricate an answer instead of
calling the tool; the deferred workflow called the tool and preserved its
payload reliably. This policy performs one tool-gathering phase followed by a
schema-only final phase; workflows that require sequential dependent tool
rounds should gather those results before requesting the structured final.

## Gemma 4 31B

`hf.google/gemma-4-31B-it` (with or without a backend suffix) exposes reasoning
as an on/off toggle, sent as `chat_template_kwargs.enable_thinking`. Effort
levels such as `reasoning=medium` have no wire representation on these routes.

Fast-agent now sends `enable_thinking: false` explicitly by default. Earlier
versions sent no thinking control unless `reasoning=off` was selected, so the
backend's own default applied. This is a wire change: on a backend whose
template or deployment previously enabled thinking by default, requests now
disable it. Fast-agent has not verified each backend's default, so the new
default should not be read as equivalent to the provider default. Use
`?reasoning=on` to request thinking:

```bash
fast-agent --model "hf.google/gemma-4-31B-it?reasoning=on"
```

## Nemotron Labs Cascade 3 on a dedicated endpoint

Set `hf.base_url` to the endpoint's OpenAI-compatible `/v1` URL and serve
[nvidia/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
under that full model ID. The `cascade3` preset sets temperature 1.0 and
`top_p=0.95`. It doesn't provision an endpoint.

```bash
fast-agent --model cascade3 --shell
fast-agent --model "cascade3?ptc=off" --shell
```

Thinking and programmatic tool calling are on by default. `reasoning=off`
sets `chat_template_kwargs.enable_thinking` to false. The dedicated route
preserves reasoning history and leaves the output limit to the server unless
you specify `max_tokens`.

The model supports up to 1,048,576 tokens. If the server uses a smaller
window, set `context_window` to match. Automatic compaction defaults to
85% of that window; use `compact_at` to choose an earlier threshold.

For vLLM 0.35, use the checkpoint's `nano_v3` reasoning plugin and
`qwen3_coder` tool parser. `--enable-prefix-caching` also enables aligned
Mamba caching; omit the [removed `--mamba-cache-mode` flag](https://github.com/vllm-project/vllm/pull/63830).

## NemoChonk Nano on a dedicated endpoint

NemoChonk Nano defaults to programmatic tool calling (PTC) on supported local POSIX
systems. Use `--no-ptc` or `?ptc=off` to use direct tool calls instead.

If vLLM lists a local path or alias, supply the catalog profile separately:

```bash
fast-agent go --model-url http://localhost:8000 \
  --model-profile mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --model '?reasoning=high'
```

On Chat Completions, `low`, `high` and `max` set the top-level
`reasoning_effort` field. Omit `--model '?reasoning=high'` to keep the
server default. [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview)
documents `low`, while the Hugging Face `:mistral` route advertises `high`.

For a server that supports the [experimental Responses API](custom-endpoints.md#choose-chat-completions-or-responses),
add `--model-api responses` to the same command. This sends the selected
effort as `reasoning.effort` instead.

## Muse Glimmer 1.5 on a dedicated endpoint

Set `hf.base_url` to your endpoint's OpenAI-compatible `/v1` URL and use
the full ID of the deployed checkpoint. The `glimmer` preset still selects
the original 30B model on DeepInfra.

```bash
fast-agent --model "hf.meta-models/Muse-Glimmer-1.5-30B?reasoning=high&ptc=on"
```

For the NVFP4 checkpoint, use `hf.meta-models/Muse-Glimmer-1.5-30B-NVFP4`.
On Chat Completions the dedicated endpoint profile passes `low`, `medium`,
`high` or `xhigh` (default) via `chat_template_kwargs.reasoning_effort`.
It leaves the output limit to the server unless you set `max_tokens`.

To try [Responses](custom-endpoints.md#choose-chat-completions-or-responses)
when the server lists the checkpoint by its catalog ID, omit `--model-profile`:

```bash
fast-agent go --model-url http://localhost:8000 --model-api responses \
  --model 'meta-models/Muse-Glimmer-1.5-30B?reasoning=high'
```

On vLLM 0.36.0, use `--model-api chat` instead. The Responses API can
[duplicate the beginning-of-sequence token](https://github.com/vllm-project/vllm/pull/72260)
when the template already includes it, as Glimmer 1.5's does.

The model supports up to 1,048,576 tokens, but a deployment may serve less.
Use `--model-url` for discovery or set `context_window` to the deployed
limit. The context window doesn't specify a limit on images per prompt.
For a known limit, set `hf.max_prompt_images` alongside the matching
`hf.base_url` (for example, `4` or `HF__MAX_PROMPT_IMAGES=4`). The default
for dedicated endpoints is [adaptive image count fitting](additional.md#images-per-prompt).

## Muse Glimmer via DeepInfra

`glimmer` routes [Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)
through the Hugging Face Inference Providers router using DeepInfra:

```bash
fast-agent --model glimmer
fast-agent --model "glimmer?reasoning=xhigh"
```

The preset resolves to `hf.meta-models/Muse-Glimmer-30B:deepinfra` and applies
Meta's recommended sampling defaults: `temperature=1.0`, `top_p=0.95`, and
`top_k=64`.

Muse Glimmer supports text and image input with text output and a 131,072-token
context window. Fast-agent sends `low`, `medium`, `high`, and `xhigh` as
top-level `reasoning_effort`; the default is `high`. The former chat-template
`reasoning_strength` field has no effect through OpenRouter.
DeepInfra advertises a 16,384-token output limit. Fast-agent omits `max_tokens`
by default and reserves that limit for context monitoring, leaving 114,688
prompt tokens. A smaller explicit output cap increases the prompt budget.

Structured output uses JSON object mode with schema instructions and local
validation because native schema requests sometimes returned `{}`. With tools,
fast-agent defers the schema until after the tool call. If HF reports more
reasoning tokens than completion tokens, fast-agent keeps the usage totals
and cost but treats the reasoning breakdown as unknown.

## Reflection Beam 1.0

`beam` routes [Reflection Beam 1.0](https://huggingface.co/reflection/Beam-1.0-501B-A23B)
through the Hugging Face Inference Providers router, served through OpenRouter
with Reflection as the upstream:

```bash
fast-agent --model beam
fast-agent --model "beam?reasoning=minimal"
```

The preset resolves to `hf.reflection/Beam-1.0-501B-A23B:reflection` and does
not set sampling defaults; the provider's defaults apply. The HF picker lists
it as `Beam 1.0 (reflection)`.

Beam supports text input and output only, with a 1,048,576-token context
window and a 131,072-token output ceiling, including reasoning. Fast-agent
omits `max_tokens` by default and caps explicit requests at that ceiling. Use `beam?max_tokens=...` for a smaller
explicit output cap. Image, PDF, audio and video attachments are not supported
by fast-agent for this model; unsupported content is removed with a warning.

Reasoning is mandatory. Fast-agent accepts `minimal`, `low`, `medium`, `high`,
`xhigh` and `max`, sends the value unchanged as top-level `reasoning_effort`,
and explicitly defaults to `max`. Neither `none` nor off is offered.
A requested `?reasoning=none` or `?reasoning=off` maps to `minimal`, with a
one-time logged warning; that warning is not currently shown on the console.

Reasoning is replayed as `reasoning_content` on every turn, including plain
assistant replies and tool-call turns. A history containing an assistant turn
without reasoning (for example, from another model) is rejected by the provider
with an explanatory error identifying the missing reasoning. Switching models
mid-conversation into Beam is not supported; start a new conversation instead.
Fast-agent does not insert placeholder reasoning or override the provider's
requirement. The shared fatal-error path still prints a traceback.

Structured output uses the standard `json_schema` response format, directly
and with tools; no legacy envelope or separate schema-only final phase is
required. Programmatic tool calling is off by default: the PTC onboarding stage
ran, and despite equal task success it showed systematic PTC interface friction.
That evidence predates the canonical PTC tool names.

**Stop-sequence caveat:** stop sequences can match inside Beam's reasoning
and end a turn with no answer. Fast-agent sends requested stop sequences
unchanged and retries an empty completion once, but the turn can still fail.
Provider token usage is recorded; OpenRouter's reported cost is not currently
exposed as fast-agent `cost_usd`, which remains unknown rather than zero.

Earlier [Beam integration checks](../integration/beam-1.md) describe
other backends. The December Reflection checks covered all six effort settings,
a tool loop and structured output with and without a tool.

## Inkling 2 Small

`inkling` routes [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)
from Thinking Machines through the Hugging Face Inference Providers router using
DeepInfra:

```bash
fast-agent --model inkling
fast-agent --model "inkling?reasoning=max"
```

The preset resolves to `hf.thinkingmachines/Inkling-2-Small:deepinfra` and does
not set sampling defaults; the provider's defaults apply. The HF picker lists it
as `Inkling 2 Small (deepinfra)`.

Inkling 2 Small supports text and image input (JPEG, PNG and WebP) with text
output and a 1,048,576-token context window. PDF, audio and video attachments
are not supported by fast-agent for this model; fast-agent removes them from the
request and shows a warning. No output maximum is published. Fast-agent omits `max_tokens` by
default, so the provider default applies, and uses a nominal 128,000-token
output budget for its own accounting. Use `inkling?max_tokens=...` to send an
explicit output cap.

DeepInfra ends every response at 65,536 output tokens, reasoning included,
whatever `max_tokens` or `max_completion_tokens` requests (verified November
14, 2026), and fast-agent clamps explicit values to that. A turn that spends
the whole allowance on reasoning returns no answer.

Reasoning is controlled by the top-level `reasoning_effort` field. Fast-agent
accepts `minimal`, `low`, `medium`, `high`, `xhigh` and `max`, sends the
value unchanged, and defaults to `high`. Reasoning is mandatory:
`none` now returns HTTP 400, rather than the pre-switch soft minimum. Neither
`none` nor off is offered. Saved or typed `?reasoning=none` / `?reasoning=off`
maps to `minimal`, not the default `high`, with a one-time logged warning.
Reasoning content is replayed unchanged in conversation history.

**15 November 2026:** `none` was removed after the routing change. This
supersedes the "soft minimum" description in the dated
[Inkling 2 Small integration report](../integration/inkling-2-small.md).

Structured output uses the standard `json_schema` response format. When tools
are available, fast-agent runs a tool phase first and then requests the
schema-only final answer without tools, because the schema can stop the model
from calling a tool. DeepInfra streams tool-call continuation fragments with a
`null` type, so fast-agent accumulates this route's streams manually.

On DeepInfra the model sometimes ends a turn with reasoning only and no answer
when no tools are declared; in a probe, a tool-free follow-up turn (a question
about a removed PDF) returned empty replies in most attempts. fast-agent
retries an empty completion once; a turn can still fail. This was not seen on
Together in the same test.

Programmatic tool calling is off by default for this model; enable it with
`inkling?ptc=on` or `--ptc`.

Live fast-agent testing on November 14, 2026 verified streaming, every
reasoning effort (including the then-supported `off`), shell and function tool
loops with parallel calls, multi-turn reasoning replay, JPEG, PNG and WebP image input, image tool
results, and schema output (direct and after a tool call) through
`hf.thinkingmachines/Inkling-2-Small:deepinfra`.

### Un-pinned route

`hf.thinkingmachines/Inkling-2-Small` without a backend lets the router choose.
Fast-agent provisionally applies the DeepInfra settings. Pin `:deepinfra` for
predictable behavior.

## Kimi instant mode

Kimi models that support instant mode can disable reasoning with the `instant` query parameter:

```bash
fast-agent --model "hf.moonshotai/Kimi-K2.5?instant=on"  # thinking disabled
fast-agent --model "hf.moonshotai/Kimi-K2.5?instant=off" # thinking enabled
```

## Hugging Face MCP authentication

`HF_TOKEN` is automatically applied when connecting to Hugging Face MCP servers:

- `hf.co` / `huggingface.co` uses `Authorization: Bearer {HF_TOKEN}`
- `*.hf.space` uses both `Authorization: Bearer {HF_TOKEN}` and
  `X-HF-Authorization: Bearer {HF_TOKEN}`

## Model aliases

The table includes raw model IDs with known fast-agent settings, not just
serverless presets. As of 23 December 2026, HF lists no Inference Provider
for Cascade 3 (`cascade3`), Kimi K2 / K2 Instruct 0905 / K2 Thinking,
Muse Glimmer 1.5 NVFP4 or Qwen4 35B FP8. Use a dedicated endpoint for those
exact weights. Hosted alternatives tested with short text requests include
`qwen38-27b`, `kimi`, `hf.meta-models/Muse-Glimmer-1.5-30B` and
`hf.Qwen/Qwen4-35B-A3B` respectively. These are different models or builds.

--8<-- "_generated/model_aliases_hf.md"


## DeepSeek V4 Flash 0731 route limits

The earlier `deepseek-ai/DeepSeek-V4-Flash-0731` checkpoint is no longer listed
in the model picker or as an alias, but it can still be selected by model ID,
for example `hf.deepseek-ai/DeepSeek-V4-Flash-0731:baseten`. It uses the same
model profile as the 1017 [DeepSeek V4.1 Flash](#deepseek-v41-flash) checkpoint,
not the original `deepseek41-hf` checkpoint: reasoning defaults
to `max` (top-level `reasoning_effort`, `reasoning=off` sends `none`), reasoning
history is replayed as `reasoning_content`, and structured output with tools
uses the two-phase `defer` policy. Unlike V4.1, the 0731 checkpoint is text-only;
image attachments are removed before the request is sent.

Baseten caps output at 384,000 tokens. DeepInfra defaults to 131,072 output
tokens because omission still reserves 384,000 tokens on that backend.
Explicit `max_tokens` overrides are preserved on DeepInfra.

The original V4.1 Flash Fireworks route omits the default output limit while
preserving explicit overrides.

These limits apply to raw model strings and routes selected with
`hf.default_provider`; no `?max_tokens=...` workaround is needed for Baseten.

## Inline images and the request size limit

Upstream inference providers reject oversized request bodies with HTTP 413. Image-heavy
turns (document scans, video frames) can reach that quickly, because every image in
the history is resent on each turn. Fast-agent fits inline images to the limit when
it builds each request; the conversation history is never changed:

1. Images whose longest side exceeds `image_max_dimension` (default 2048 px) are
   downscaled. Images larger than `image_reencode_min_bytes` (default 300 KB) are
   re-encoded as the smaller of their own format and JPEG; images with transparency
   stay PNG. The result is deterministic, so repeated turns keep a stable prompt prefix.
2. If the request is still larger than `max_request_bytes` (default 10 MiB, or
   `HF_MAX_REQUEST_BYTES`), the oldest images are replaced with a short text placeholder
   until it fits.
3. If the router still answers 413, fast-agent removes older images, aiming for
   half the previous request size. It retries once if the body is smaller, even
   when the text alone exceeds that target. See the
   [ATIF retry walkthrough](https://huggingface.co/buckets/evalstate/atif-v2-demo#retry-after-http-413)
   and the [image fitting recordings](https://huggingface.co/buckets/evalstate/atif-v2-demo/tree/02-image-fitting).

These byte and resizing limits apply to the Hugging Face router only.
Dedicated endpoints use a separate [image count limit](additional.md#images-per-prompt).
You can also set `HF_MAX_REQUEST_BYTES` in the environment
(an integer byte limit, or `none`/`0` to disable) when `hf.max_request_bytes` is not
explicitly configured.

```yaml
hf:
  # image_max_dimension: 2048       # null disables downscaling
  # image_reencode_min_bytes: 300000 # null disables re-encoding
  # max_request_bytes: 10485760     # null disables the budget (env: HF_MAX_REQUEST_BYTES)
```
