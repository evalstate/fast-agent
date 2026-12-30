---
title: Model Overlays
description: Working with local model overlays in fast-agent
social:
  title: Model Overlays
  tagline: Create local model overlays for aliases, defaults, and provider metadata.
  description: Create local model overlays for aliases, defaults, and provider metadata.
  alt: fast-agent social card — Model Overlays
---


# Model Overlays

A model overlay is a YAML file that gives a model a local name. For example,
`qwen-local` can select a model on your laptop, while `qwen-remote` uses the
same model on a different server.

To create one without editing YAML, [open the model picker](index.md#customise-and-save-a-model),
highlight a model and press **Ctrl+S**. **Save as…** writes a new file. To
make a second version, select the saved model under **My Models**, press
**F3** to adjust it, then **Ctrl+S** to save it under a different name.

## What an overlay does

When you select an overlay token, fast-agent resolves it before model creation.

That means the overlay can supply:

- the **provider** used to dispatch requests
- the **wire model name** sent to the backend
- **connection settings** such as `base_url` and authentication
- **request defaults** that are applied unless you override them explicitly
- **metadata** such as context window and output token limits

For example, this overlay:

```yaml
name: qwen-local
provider: openresponses
model: unsloth/Qwen3.5-9B-GGUF
connection:
  base_url: http://localhost:8080/v1
  auth: none
defaults:
  temperature: 0.8
  top_p: 0.95
  max_tokens: 2048
  streaming_timeout: 300
metadata:
  context_window: 75264
  max_output_tokens: 2048
picker:
  label: Qwen local
  description: Local llama.cpp import
  current: true
```

lets you run:

```bash
fast-agent go --model qwen-local
```

even though the underlying model string sent at runtime is:

```text
openresponses.unsloth/Qwen3.5-9B-GGUF?temperature=0.8&top_p=0.95
```

## Where overlays live

Model overlays are stored in the active home:

- `ENV_DIR/model-overlays/*.yaml` — overlay manifests
- `ENV_DIR/model-overlays.secrets.yaml` — optional companion secrets

With the default home, that usually means:

```text
.fast-agent/model-overlays/
.fast-agent/model-overlays.secrets.yaml
```

If you run with `--home <path>` or configure `home`, overlays are loaded from that home instead.

## Overlay manifest format

An overlay manifest is a YAML document with these top-level sections:

```yaml
name: qwen-local
provider: openresponses
model: unsloth/Qwen3.5-9B-GGUF

connection:
  base_url: http://localhost:8080/v1
  auth: none
  # api_key_env: LLAMA_CPP_TOKEN
  # secret_ref: llama-lab
  # default_headers:
  #   X-My-Header: value

defaults:
  reasoning: off
  temperature: 0.8
  top_p: 0.95
  top_k: 40
  min_p: 0.05
  max_tokens: 2048
  streaming_timeout: 300
  transport: sse
  service_tier: fast
  web_search: false
  web_fetch: false

metadata:
  context_window: 75264
  max_output_tokens: 2048
  tokenizes:
    - text/plain
    - image/jpeg
    - image/png
  default_temperature: 0.8
  managed_process_poll_folding: true
  process_poll_default_wait_seconds: 30
  fast: true

picker:
  label: Qwen local
  description: Imported from llama.cpp
  current: true
  featured: false
```

### Required fields

- `name`: the token you use at the CLI or in config, for example `qwen-local`
- `provider`: the fast-agent provider to use
- `model`: the backend model name sent on the wire

### Optional `profile` inheritance

When serving a renamed, quantized, or fine-tuned checkpoint, set top-level `profile` to a known `ModelDatabase` model ID so the overlay inherits its capabilities, modalities, reasoning contract, and defaults while overriding `connection`, `metadata`, or `defaults`:

```yaml
name: my-inkling-finetune
provider: generic
model: acme/inkling-2-mini-fp8
profile: thinkingmachines/inkling-2-mini
connection:
  base_url: http://localhost:8000/v1
metadata:
  context_window: 65536
```

Unknown `profile` values fail manifest validation.

For one-off CLI runs or automated harnesses without writing an overlay file, pass
`?profile=<model_id>` directly on any model string:

```bash
fast-agent --model "generic.acme/inkling-2-mini-fp8?profile=thinkingmachines/inkling-2-mini"
```

If an overlay already sets `profile:` and you also pass
`<overlay-name>?profile=<other_id>`, the explicit `?profile=` query parameter
overrides `manifest.profile` while retaining any explicit `metadata` overrides
from the overlay.

For one-off runs against vLLM, llama.cpp, or generic OpenAI-compatible endpoints without writing an overlay file, you can also use `fast-agent --model-url "<url>"` (with optional `--model-api-key-env` — preferred to avoid argv visibility — or `--model-auth`).

### Connection settings

Use `connection` for endpoint and authentication settings (the streaming
`transport` is a request default, not a connection setting):

- `base_url`: custom API base URL
- `auth`: one of `none`, `env`, or `secret_ref`
- `api_key_env`: environment variable name to read when `auth: env`
- `secret_ref`: companion secret entry name when `auth: secret_ref`
- `default_headers`: optional headers to send on each request
- `max_prompt_images`: override [images per prompt](providers/additional.md#images-per-prompt)
  for a `generic`, `openresponses`, or dedicated `hf` connection. Use `auto`,
  a positive integer, or `null` to disable count fitting.
- `reasoning_field`: for `provider: generic` overlays, the top-level OpenAI
  Chat Completions request field that receives the final `reasoning` value.
  fast-agent passes the value through the OpenAI SDK's `extra_body` mechanism,
  which serializes it at the request-body top level. The field name must be an
  identifier such as `reasoning_effort`; it is connection configuration, not a
  model-string query parameter.

Endpoint hosting and authentication do not select the provider. For example, a
Hugging Face-hosted OpenAI Chat Completions endpoint that authenticates with
`HF_TOKEN` still uses `provider: generic` unless Hugging Face router-specific
behavior is required.

The unreleased `reasoning_api` connection setting is rejected. Replace
`reasoning_api: reasoning_effort` with `reasoning_field: reasoning_effort`.

### Request defaults

Use `defaults` for model-string-style runtime defaults that should travel with the overlay.

These values behave like query parameters on the resolved model string and are applied unless an explicit run overrides them.

Common examples:

- `temperature`
- `top_p`
- `top_k`
- `min_p`
- `max_tokens`
- `reasoning`
- `context_window`: active token budget, for example `128000`. This leaves the server's capacity in `metadata.context_window` unchanged.
- `compact_at`: when to compact, for example `0.7` for 70% of the active window, or `90000` for a fixed token count.
- `streaming_timeout`: positive seconds between provider stream events, or `none` to disable
- `transport`
- `service_tier`
- `web_search`
- `web_fetch`

### Metadata

`metadata` is used by fast-agent for local model understanding and UI display.

This is especially helpful for self-hosted models that are not part of the built-in catalog.

Common fields:

- `context_window`
- `max_output_tokens`
- `tokenizes`
- `reasoning_effort_spec`: discovery stores the effort levels reported by
  llama.cpp here, or `false` when the endpoint explicitly reports no effort
  selector. Omit this field to inherit the profile's controls. This is distinct
  from `defaults.reasoning`, which selects a value, and does not turn the
  model's thinking on or off.
- `managed_process_poll_folding`: whether automatic folding of repetitive
  quiet `poll_process` exchanges has been validated for this model. This is
  consulted when `shell_execution.managed_process_poll_history_folding` is
  `auto`.
- `process_poll_default_wait_seconds`: default `poll_process` wait when the model
  omits `wait_sec` (`0` keeps polling non-blocking). A value above the default
  260-second wait ceiling raises that ceiling; an explicitly configured
  `shell_execution.process_poll_max_wait_seconds` caps it instead. An explicit
  model-string `poll_period` takes precedence over this metadata and is rejected
  only if it exceeds an explicitly configured maximum.
- `compaction_trigger_tokens`: input tokens at which auto-compaction fires (at least
  1,000), e.g. to stay below a long-context price tier. A model-string `compact_at`
  or `compaction.threshold` in config takes precedence.
- `model_specific`: system-prompt text substituted for `{{model_specific}}` in
  the default instruction. Set it to an empty string to suppress the catalog
  text for the base model.
- `fast`

## Authentication options

There are three supported auth modes.

### No auth

```yaml
connection:
  base_url: http://localhost:8080/v1
  auth: none
```

Use this for local servers with no API key requirement.

### Environment variable auth

```yaml
connection:
  base_url: https://gateway.example/v1
  auth: env
  api_key_env: LAB_MODEL_TOKEN
```

fast-agent reads the API key from `LAB_MODEL_TOKEN` at runtime.

### Secret reference auth

Overlay manifest:

```yaml
connection:
  base_url: https://gateway.example/v1
  auth: secret_ref
  secret_ref: lab-qwen
```

Companion secrets file:

```yaml
lab-qwen:
  api_key: your-secret-token
```

You can also store default headers in the companion secret entry if needed.

## Using overlays

Once an overlay exists, you can use it anywhere you would normally supply a model string:

- `fast-agent go --model qwen-local`
- `default_model: "qwen-local"`
- agent card `model: qwen-local`
- model references such as `$system.local`

Example:

```yaml
default_model: "$system.fast"

model_references:
  system:
    fast: "qwen-local"
    plan: "claude-sonnet-4-6"
```

## Overlays and precedence

Overlay names behave like local runtime presets.

If an overlay name collides with a built-in preset or another preset token, the overlay wins for that environment. `fast-agent check` reports this as informational output so the override is visible.

Overlays are home-local, so different environments can define different overlay sets without changing project config.

## Export a catalog entry

Run `fast-agent model export --dry-run` to search the built-in catalog.
Type part of a name, use **↑** and **↓** and press **Enter** to preview the
YAML. Export reads static capability data, so you can work offline without
provider credentials. To include settings you chose in the
[model picker](index.md#customise-and-save-a-model), use **Ctrl+S** there.

Give the catalog name explicitly in a script or with `--json`. For example,
preview the manifest and then write a copy to the active fast-agent home.

```bash
fast-agent model export gpt-5 --name my-gpt --dry-run --json
fast-agent model export gpt-5 --name my-gpt
```

## Creating overlays from llama.cpp

The easiest way to create a local overlay is the `fast-agent model llamacpp` command.

It queries a llama.cpp-compatible server (probing `LLAMA_ARG_HOST`/`LLAMA_ARG_PORT`, `http://localhost:9931/v1`, and `http://localhost:8080/v1` in order when `--url` is omitted), discovers models from the models endpoint, reads runtime capabilities from the props endpoint, and writes an overlay into the active fast-agent home. The generated overlay uses the `openresponses` provider, the normalized `/v1` base URL, the selected auth mode, the discovered capability metadata, and a matched `profile:` when the model matches fast-agent's model catalog. Sampling defaults (`temperature`, `top_k`, `top_p`, `min_p`) are opt-in via `--include-sampling-defaults` so overlays do not freeze the server's sampling policy by default.

### Discover available models

```bash
fast-agent model llamacpp list --url http://localhost:8080 --json
```

This queries the server's model listing and prints the discovered catalog.

### Import a model as an overlay

```bash
fast-agent model llamacpp import \
  --url http://localhost:8080 \
  unsloth/Qwen3.5-9B-GGUF \
  --name qwen-local
```

fast-agent will:

1. discover models from the server
1. interrogate the selected model for runtime defaults
1. generate an overlay manifest
1. write it to `model-overlays/<name>.yaml`

Selecting the same model and endpoint again in Live reuses the existing
OpenResponses overlay without rewriting it. This preserves credentials,
headers, request defaults, and any custom context window. To refresh a
generated overlay's discovery metadata, run `fast-agent model llamacpp import`
again without `--name`.

### Dry-run and print the generated YAML

```bash
fast-agent model llamacpp preview \
  --url http://localhost:8080/v1 \
  meta-llama/Llama-3.2-3B-Instruct \
  --name llama-local
```

### Import with environment-based auth

```bash
fast-agent model llamacpp import \
  --url https://lab.example \
  unsloth/Qwen3.5-9B-GGUF \
  --name qwen-lab \
  --auth env \
  --api-key-env LLAMA_CPP_TOKEN
```

## Model setup and doctor flows

Use [model references](index.md#set-a-model-reference) to assign one of these names to an agent.

```bash
fast-agent model setup
fast-agent model doctor
```

- `model setup` helps create or update namespaced model references such as `$system.fast`
- `model doctor` inspects model onboarding readiness and reference resolution

These commands work well with overlays, because a reference can point to either a built-in model/preset or a local overlay token.

## Example: local overlay + model reference

```yaml
default_model: "$system.fast"

model_references:
  system:
    fast: "qwen-local"
```

Then run:

```bash
fast-agent go
```

This gives you a stable project-facing token (`$system.fast`) while keeping the actual endpoint wiring in the home-local overlay.

## Troubleshooting

### The overlay is not found

Check that:

- the overlay file is in the active home
- the file has a `.yaml` or `.yml` extension
- the overlay `name` matches the token you are using exactly

### The overlay requires an API key

If `auth: env`, make sure the configured environment variable is set.

If `auth: secret_ref`, make sure the referenced entry exists in `model-overlays.secrets.yaml` and includes `api_key`.

### The model picker does not show my overlay

Check **My Models → Saved** first. **Ready** only lists models with the
required credentials. If the name is missing from both tabs, check the active
home directory and look for a YAML warning at startup.

### I want different endpoints for the same model

That is a good fit for overlays. You can create multiple overlays that point at the same wire model but use different `base_url`, auth, and defaults.

For example:

- `qwen-local`
- `qwen-remote`
- `qwen-fast`

Each can resolve to the same backend model name while carrying distinct runtime settings.

For a one-off test, use `fast-agent go --model <route>.<model> --base-url
<url>` instead of creating an overlay. The CLI URL overrides the selected
overlay's `connection.base_url` for that run only; the overlay manifest is not
modified.
