---
title: Additional Providers
social:
  title: Additional Providers
  tagline: Configure Groq, Aliyun, OpenRouter, TensorZero, and generic endpoints.
  description: Configure Groq, Aliyun, OpenRouter, TensorZero, and generic endpoints.
  alt: fast-agent social card — Additional model providers
---

# Additional Providers

These providers are useful when you want a specific hosted model, a router, or
an OpenAI-compatible endpoint without needing a dedicated first-class provider
guide. For Grok models, see the dedicated [xAI / Grok](xai.md) guide. For native
GLM models, see [Z.ai](zai.md). For Hugging Face Inference Providers, see the
dedicated [Hugging Face](huggingface.md) guide. For the native DeepSeek
Responses route, see [DeepSeek](deepseek.md).

Most entries use the same small configuration shape:

```yaml
<provider>:
  api_key: "${PROVIDER_API_KEY}"
  # base_url: "https://api.example.com/v1" # optional override
  # default_model: "model-name"             # optional
  # default_headers:                        # optional
  #   X-Custom-Header: "value"
```

Run `fast-agent check` after adding credentials to confirm they are visible to fast-agent.

## Quick reference

| Provider | Config key | API key environment variable | Default endpoint | Model string examples |
| --- | --- | --- | --- | --- |
| Groq | `groq` | `GROQ_API_KEY` | `https://api.groq.com/openai/v1` | `groq.openai/gpt-oss-120b` |
| Aliyun | `aliyun` | `ALIYUN_API_KEY` | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` | `qwen-turbo`, `aliyun.qwen3-max` |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` | `openrouter.google/gemini-2.5-pro-exp-03-25:free` |
| Open Responses | `openresponses` | `OPENRESPONSES_API_KEY` | Your Open Responses endpoint | `openresponses.openai/gpt-oss-120b:groq` |
| Generic OpenAI-compatible | `generic` | `GENERIC_API_KEY` | `http://localhost:11434/v1` for Ollama-style local use | `generic.llama3.2:latest` |
| TensorZero | `tensorzero` | None; configure provider credentials in the TensorZero Gateway | `http://localhost:3000` | `tensorzero.test_chat` |

!!! note "Capabilities vary by provider and model"

    Structured outputs, tool calling, reasoning controls, multimodal input, and provider-managed web tools are all model-dependent. Use the [Models Reference](../models_reference/) for fast-agent's known capability metadata.

## OpenAI-compatible hosted providers

Use these when the provider exposes an OpenAI-compatible API but has its own credentials, model catalog, or small behavior differences.

### Groq

```yaml
groq:
  api_key: "${GROQ_API_KEY}"
```

```bash
fast-agent --model groq.openai/gpt-oss-120b
```

Groq is optimized for fast hosted inference. It uses OpenAI-compatible request handling in fast-agent.
The shortcut `gpt-oss` currently resolves through the Hugging Face provider; use the explicit
`groq.` prefix when you want Groq.

--8<-- "_generated/model_aliases_groq.md"

### Aliyun

```yaml
aliyun:
  api_key: "${ALIYUN_API_KEY}"
```

```bash
fast-agent --model qwen-turbo
fast-agent --model aliyun.qwen3-max
```

Aliyun uses the DashScope compatible-mode endpoint by default. Override `base_url` only when you need a different Aliyun region, gateway, or compatible endpoint.

--8<-- "_generated/model_aliases_aliyun.md"

### OpenRouter

```yaml
openrouter:
  api_key: "${OPENROUTER_API_KEY}"
```

```bash
fast-agent --model openrouter.google/gemini-2.5-pro-exp-03-25:free
```

OpenRouter routes requests to many upstream providers. Model names and capabilities are controlled by OpenRouter and the selected upstream model.

## Open Responses endpoints

Open Responses is an open standard for interoperable LLM interfaces. Use the `openresponses` provider for compatible endpoints:

```yaml
openresponses:
  api_key: "${OPENRESPONSES_API_KEY}"
  base_url: "https://api.example.com"
  reasoning: "medium" # minimal, low, medium, high
```

```bash
fast-agent --model openresponses.openai/gpt-oss-120b:groq
```

For a one-off endpoint test, keep the `openresponses` route explicit and
override only its destination:

```bash
OPENRESPONSES_API_KEY=... fast-agent go \
  --model openresponses.deepseek-flash \
  --base-url https://responses.example/v1
```

Provider-managed MCP is not supported by `openresponses`. Use the OpenAI `responses` provider when you need `management: provider`.

## TensorZero

[TensorZero](https://tensorzero.com/) is an open-source framework for production LLM applications. It combines an LLM gateway, observability, optimization, evaluations, and experimentation.

Use TensorZero when you want fast-agent to call task-specific TensorZero functions while the gateway owns model selection, fallbacks, retries, prompt templates, observability, and provider credentials.

The standard fast-agent install uses the gateway’s OpenAI-compatible endpoint. No TensorZero Python SDK or extra is required. To start with the bundled example:

```bash
fast-agent quickstart tensorzero
```

That creates a dockerized example with a TensorZero Gateway, a custom MCP server, MiniIO-backed multimodal support, and a ready-to-run fast-agent example.

Configure the gateway endpoint if you are not using the default `http://localhost:3000`:

```yaml
tensorzero:
  base_url: "http://localhost:3000"
```

Call a TensorZero function with the `tensorzero.` model prefix:

```bash
uv run agent.py --model=tensorzero.test_chat
```

Provider credentials should normally be configured in the TensorZero Gateway, not in fast-agent.

## Generic OpenAI-compatible endpoints

Use `generic` for local or self-hosted OpenAI-compatible APIs, including Ollama-style endpoints.

```yaml
generic:
  base_url: "http://localhost:11434/v1"
  api_key: "ollama"
```

```bash
fast-agent --model generic.llama3.2:latest
```

Use `--base-url` for a one-off Chat Completions endpoint without changing the
configured generic provider:

```bash
GENERIC_API_KEY=... fast-agent go \
  --model generic.deepseek-flash \
  --base-url https://gateway.example/v1
```

`generic` continues to use Chat Completions; `--base-url` changes the host, not
the protocol.

### Images per prompt

Some servers limit the number of images in a request, including earlier
turns and tool results. For `generic`, `openresponses`, and dedicated `hf`
endpoints, `max_prompt_images` controls how fast-agent handles this limit:

- `auto` (default): send normally. If the server returns an HTTP 400 with
  an explicit image count limit, fast-agent retries once with that many
  images. After a successful retry it remembers the limit in memory for
  that endpoint and model on this client. A later rejection can lower it.
  No discovery requests are made.
- A positive integer: apply this limit before sending, including on the
  first turn. Use this when you know the server setting.
- `null`: disable image count fitting and the adaptive retry.

```yaml
generic:
  base_url: http://localhost:8000/v1
  max_prompt_images: 4
```

The newest images stay in order. Older ones are replaced by text notices
in the request only; the saved originals are unchanged. A batch larger
than the limit can lose images **before the model sees them**. For example,
send eight screenshots in two turns of four and ask the model to record
observations after each batch.

Provider settings apply to the configured `base_url`. If `--base-url` or
`--model-url` points elsewhere, that endpoint starts in `auto` mode. To pin
a limit or disable fitting there, set a matching provider `base_url` or use
an explicit [model overlay connection](../model_overlays.md#connection-settings).

This setting doesn't enable vision on a text-only model. A context overflow
(such as llama.cpp's `exceed_context_size_error`) doesn't establish an image
count and won't teach fast-agent a limit.

For SDK integrations, use ordinary JSON lists for messages and multimodal
content. If you replace `messages` or `input` via `extra_body`, fast-agent
can't reliably fit the final payload. `auto` leaves such requests to the
server without adapting; a fixed limit rejects the override before sending.

### Selecting a model profile on `generic`

When serving a local model directory, quantized build, or renamed checkpoint
whose wire name is not in the built-in catalog, attach a `ModelDatabase`
profile with `--model-profile <catalog-model>` (no shell quoting needed for
`?`/`&`) or inline with `?profile=<model_id>`:

```bash
fast-agent go --model generic./tmp/Qwen4-35B-A3B --model-profile qwen/qwen4-35b-a3b
fast-agent go --model-url http://localhost:8000/v1 --model-profile qwen/qwen4-35b-a3b
fast-agent local --model-profile qwen/qwen4-35b-a3b
fast-agent go --model "generic./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b&ptc=on"
fast-agent go --model "generic.my-lora-ckpt-100?profile=qwen/qwen4-35b-a3b"
```

`--model-profile` is pure CLI sugar for `?profile=<catalog-model>` (single-model
runs only; persisted into the session's `model_spec` on save/resume). The wire
model name (`/tmp/Qwen4-35B-A3B`, `my-lora-ckpt-100`) is sent verbatim to the
endpoint, while fast-agent loads the profile's capabilities and fails fast if
the profile ID is unknown.

- **Automatic multi-turn `reasoning_content` replay**: when a `generic.` model
  has no matched catalog profile (neither a known catalog ID, a recognized local
  model path, nor `?profile=`), if the endpoint emits `reasoning_content` (or
  `reasoning` / `reasoning_text`) deltas, fast-agent streams thinking chunks
  live and replays `reasoning_content` on subsequent assistant turns
  automatically. This prevents multi-turn thinking collapse on OpenAI-compatible
  thinking models such as Qwen, DeepSeek, GLM, Kimi, and MiniMax.
- **Why `?profile=` still matters**: unprofiled models default to `text/plain`
  only (keeping `attach_media` vision/PDF input disabled) and have no catalog
  context window, output limits, or structured-output policy. Attaching a
  profile enables those capabilities and validates the profile ID up front.
- **Local path basename fallback**: when `generic.` is given a local filesystem
  path or `.gguf` file (for example `generic./tmp/Qwen4-35B-A3B` or
  `generic../models/Qwen4-35B-A3B-Q4_K_M.gguf`) without `?profile=`, fast-agent
  attempts a basename match against `ModelDatabase` as a convenience fallback
  while keeping the wire model name unchanged. Use explicit `?profile=` for
  renamed checkpoints (`my-lora-ckpt-100`) or fail-fast verification.
- **Reasoning request fields**: unprofiled `generic.` models (and profiles using
  `"reasoning_content"`, such as Qwen4, DeepSeek-R1, Kimi, and GLM) do not send
  an unsolicited top-level `reasoning_effort` request field (whereas selecting
  an OpenAI `reasoning="openai"` profile such as `?profile=gpt-5.4` uses
  OpenAI's reasoning parameter contract). If your endpoint expects a top-level
  request control field such as `reasoning_effort`, configure
  `connection.reasoning_field` in [Model Overlays](../model_overlays.md#connection-settings).

For reusable local names, defaults, metadata, and authentication behavior, prefer [Model Overlays](../model_overlays.md).
