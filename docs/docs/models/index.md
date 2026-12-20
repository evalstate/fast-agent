---
title: Providers and Models
social:
  title: Providers and Models
  tagline: Pick providers, model aliases, and first-class features quickly.
  description: Pick providers, model aliases, and first-class features quickly.
  alt: fast-agent social card — Getting Started with Models
---

## Selecting a model

Open the fullscreen picker with `fast-agent go --model`. In a chat, press
**Ctrl+X** then **M** to switch, or **Ctrl+X** then **I** to insert a model
name into your draft without switching.

Type to filter. **Tab** changes tabs without clearing the filter. Use **↑** and
**↓** to select a row and **Enter** to choose it.

### Log in to Codex

If you already use the Codex CLI, look for **Codex** on **Ready**. If it's
missing, switch to **Not ready**, type `sol` and press **Enter** on the
**Codex** row. Follow the sign-in instructions.

![Not ready filtered to sol. The highlighted Codex row says Sign in.](../assets/models/picker/01-not-ready-codex.png)

To sign in from the terminal, run:

```bash
fast-agent auth provider login codex
```

If your account doesn't allow device login, add `--method browser`. After
signing in, choose the **Codex** row marked **Plan** to use your subscription.

### Use an API key

Set your provider's [environment variable](llm_providers.md#provider-quick-reference)
in the shell where you run fast-agent. For example, to use the OpenAI API in Bash:

```bash
read -rsp "OpenAI API key: " OPENAI_API_KEY
export OPENAI_API_KEY
fast-agent go --model
```

On **Ready**, type `sol` again. The **OpenAI** row says **$ Metered · API key**.
Selecting it bills your API account, even if you're also signed in to Codex.

![Ready filtered to sol. OpenAI gpt-6.2-sol is highlighted with the metered API key label.](../assets/models/picker/02-ready-openai-api.png)

If the provider still appears under **Not ready**, run `fast-agent check` in
the same shell to see which credentials fast-agent found.

### Enter a model by name

Type `sol` to compare matching models, or paste a complete model string such as
`responses.gpt-6.2-sol?reasoning=high` into the filter. **Use this model**
shows the provider and settings you'll use. Press **Enter** to choose it,
**F3** to adjust it, or **Ctrl+S** to save it under a new name.

![An exact model string in the filter selects the metered OpenAI route with high reasoning.](../assets/models/picker/08-exact-model.png)

To use a short name exactly as you would with `--model`, press **Ctrl+G**.
For example, `sol` now selects the preset rather than filtering the list.
Saved names work here too. **Esc** returns to your previous filter. If a
name isn't recognised, specify the provider, for example `generic.my-model`.

### Connect to llama.cpp or vLLM

From **Ready**, press **Tab** once to open **My Models**. With the filter
empty, you’ll see local servers and their model counts as the picker finds them.
Select **llama.cpp** or **vLLM** and press **Enter** to see its models.
Press **Ctrl+R** to refresh after starting or stopping a server.

![My Models showing one model at localhost:9931 on llama.cpp and a vLLM connection shortcut.](../assets/models/picker/09-local-servers.png)

**Not detected?** Press **Enter** on the **llama.cpp** or **vLLM** row
to edit the suggested URL. The picker checks localhost
ports **9931** and **8080** for llama.cpp, **8000** for vLLM, and configured
loopback addresses. These checks send no credentials or prompts.

**Connect by URL.** For a remote server or custom address, choose
**+ Connect to endpoint…**, press **+** on any tab, or paste a URL directly
into the picker. Leave **Authentication** on **None** for an open server.
Press **Enter** to list its models.

![Connect an endpoint with authentication set to None and Ctrl+R to find local servers.](../assets/models/picker/04-connect-local-endpoint.png)

For a protected server, use HTTPS, even on localhost. Press **Tab** to move
to **Authentication**, then **←** or **→** to choose:

- **Environment variable**: enter the variable's name, not its value. A saved model stores just the name.
- **Session bearer**: paste a token for this session only. You can't save a model with this token.

**Choose a model.** Here, llama.cpp is serving Gemma 4 with a 16,384-token
context window. Press **Enter** to use the selected model for this session.

![Discovered models shows gemma-4-26B-A4B-it on llama.cpp with a 16,384-token context window.](../assets/models/picker/05-discovered-models.png)

For vLLM, the picker uses the served model ID and context limit. An adapter
can inherit the limit from its base model. For llama.cpp, the picker prefers
the running slot's context window. **Configured** and **training** limits
are estimates, not measurements.
Browsing a router doesn't request that it load stopped models.

Press **F3** to check the settings. The endpoint's reported reasoning levels
take precedence over the model profile and are preserved when you save.
A model can still reason even if it offers no adjustable effort levels.

To keep the connection, press **Ctrl+S** on the model row. Name it
`gemma-local` and press **Enter** to save. Press **Esc** to see it under **My Models → Saved**.
Next time the server is running, start it with `fast-agent go --model gemma-local`.

![My Models with gemma-local highlighted under Saved, below Connect to endpoint.](../assets/models/picker/03-my-models.png)

Unsaved connections appear under **My Models → This session**. Save a model
before restarting or passing its name to a worker. The worker needs the same
saved model and access to the server.

Local search also checks `LLAMA_CPP_URL`, `LLAMA_ARG_HOST`/`LLAMA_ARG_PORT`,
`VLLM_BASE_URL`, and the `base_url` settings for `generic`, `openresponses`
and `openai` (including their `*_BASE_URL` environment variables). Only
`localhost`, `127.0.0.1` and `::1` are eligible. Other hosts require an
explicit URL.

For a local [llama.cpp server](providers/llamacpp.md), `fast-agent local`
skips the picker and connects to the active model.

### Customise and save a model

Highlight a model and press **F3**. Use **Tab** to move between fields and
**←** or **→** to change reasoning effort. In this example a `128k` context
window and a compaction point of `70` start compaction at 89,600 tokens.

![Tune model with xhigh reasoning, a 128k context window and the compaction preview at 70 percent.](../assets/models/picker/06-tune-sol.png)

For a one-off change, press **Enter** to apply the settings to the row, then
**Enter** again to use it. **Esc** in Tune discards your edits.

To keep the settings, press **Ctrl+S** in Tune or on the model row. Enter a
new name such as `sol-focus`, check the settings and press **Enter** to save.
**Save as…** always creates a copy. It never replaces the original.

![Save as with the name sol-focus and a preview of the settings to save.](../assets/models/picker/07-save-as.png)

Press **Enter** again to use the copy. You'll find it under **My Models → Saved**
and, when configured, under **Ready**. You can also start it by name:

```bash
fast-agent go --model sol-focus
```

The default file location is `.fast-agent/model-overlays/sol-focus.yaml`.
See [Model overlays](model_overlays.md) for the file format.

Watch the steps from filtering for `sol` to saving `sol-focus`:

<div
  class="fa-terminal-demo"
  data-fa-asciinema-cast="../../assets/models/model-picker.cast"
  data-fa-asciinema-cols="104"
  data-fa-asciinema-rows="22"
  data-fa-asciinema-poster="npt:0:01.5"
  data-fa-asciinema-speed="1"
  data-fa-asciinema-idle-time-limit="1.3"
  data-fa-asciinema-fit="width"
>
  <div class="fa-terminal-theme-switch" aria-label="Terminal theme">
    <button type="button" data-fa-terminal-theme="auto">Auto</button>
    <button type="button" data-fa-terminal-theme="light">Light</button>
    <button type="button" data-fa-terminal-theme="dark">Dark</button>
  </div>
  <div data-fa-asciinema-target></div>
</div>

<!--
Cast asset:
- Source: docs/docs/assets/models/model-picker.cast
- Regenerate: uv run scripts/docs.py cast-build model-picker
- Replay locally: asciinema play docs/docs/assets/models/model-picker.cast
-->

### Model picker and defaults

The fullscreen picker opens automatically when no AgentCard, `--model`,
`default_model` or `FAST_AGENT_MODEL` selects a model. **Ready** lists recent
choices first. `fast-agent go --resume` restores the session's own model.

| To… | In the fullscreen picker |
| --- | --- |
| Use a name exactly as with `--model` | **Ctrl+G**; **Esc** restores the filter |
| Find local servers | Open **My Models**. **Ctrl+R** refreshes the list. |
| Inspect the selected model | **F2** |
| Change reasoning effort | **F6** or **Shift+F6** |
| Toggle long context, where supported | **Alt+C**. A larger window can increase cost. |
| Change tabs while filtering | **Tab** or **F4**. **←** and **→** move the text cursor. |
| Resume at startup | **Ctrl+R** on unfiltered **Ready** for the last session, or **Ctrl+O** for the session list |

In scrollback mode (`--live-mode scrollback`) and the classic interface
(`--tui`), the startup picker opens inline. **Tab** switches between providers
and models, **Enter** selects, and **q** cancels.

### Using presets

Run `fast-agent model presets` to list the built-in names. To skip the picker,
pass a name directly, for example `fast-agent go --model codexplan`.

### Interactive Model Commands

In the TUI or an ACP client, `/model` shows the active agent's resolved model
and supported runtime settings. Use explicit subcommands to make changes or
inspect model configuration:

```text
/model
/model switch
/model reasoning high
/model verbosity low
/model doctor
/model references
/model catalog anthropic --all
```

`/model switch` starts a fresh conversation on the selected model without
restarting the harness. In ACP, pass an explicit model name, for example
`/model switch codex`. If model validation fails, the current conversation
and model are left in place.

### Model Strings and Configuration

Models in **fast-agent** are specified with a model string:

```text
provider.model_name[?reasoning=high&...]
```

The query string allows configuration of provider, model, and sampling parameters.

Custom models and configurations can be defined using [Model Overlays](model_overlays.md).

- [Providers and Models](llm_providers/) lists provider configuration and authentication details.
- [Models Reference](models_reference/) lists generated model capabilities such as structured
  outputs, reasoning, verbosity, and supported input modalities.

## Provider families

Start with the native providers for common use, or use additional providers for hosted OpenAI-compatible APIs, routers, and local endpoints.

| Provider family      | Start with                                               | Main features                                                                                                                                   |
| -------------------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| OpenAI Responses     | `gpt55`, `gpt54`, `gpt52`, `gpt-5-mini`, `codex`         | GPT-5 class models, reasoning, text verbosity, structured outputs, `web_search`, SSE/WebSocket transports, service tiers, connectors            |
| Anthropic            | `fable`, `sonnet`, `opus`, `opus5`, `opus48`, `haiku`    | Claude 4.x/5, prompt caching, adaptive reasoning/effort, structured outputs, `web_search`, `web_fetch` where supported, long context, task budget |
| Google               | `gemini37flash`, `gemini`, `gemini35flash`               | Gemini native API, structured outputs, thinking controls, text/image/PDF/audio/video input, YouTube links through media attachments             |
| [Vertex AI](providers/vertex.md) | `google-vertex.neon`, `google-vertex.hydrogen` | Gemini and Claude on Google Cloud using Application Default Credentials |
| DeepSeek             | `deepseek`, `deepseekpro`                                | Native stateless Responses API, reasoning, function tools, JSON Schema structured output, and web search                                       |
| xAI / Grok           | `grok`, `grok43`, `grok45`, `grok46`, `grok47`, `grok47fast` (OAuth required), `grok-4.3`, `grok-4.5`, `grok-4.6`, `grok-4.7` | Grok models, reasoning controls, `web_search`, `x_search`, SSE/WebSocket transports                                                      |
| Hugging Face         | `kimi`, `kimi26instant`, `deepseek-hf`, `glm`            | Hugging Face Inference Providers routing, curated aliases, and HF MCP authentication                                                            |
| Additional providers | `qwen-turbo`, `gpt-oss`                                  | Groq, Aliyun, OpenRouter, Open Responses, TensorZero, and generic OpenAI-compatible endpoints                                                   |

### OpenAI Responses

Use the `responses` provider for GPT-5 class OpenAI models.

```bash
fast-agent --model "responses.gpt-5.5?reasoning=medium"
fast-agent --model "responses.gpt-5.5?web_search=on"
fast-agent --model "responses.gpt-5.5?verbosity=high&transport=ws"
fast-agent --model "responses.gpt-5.5?service_tier=fast"
```

Useful query parameters:

- `reasoning=none|minimal|low|medium|high|xhigh` depending on model
- `verbosity=low|medium|high`
- `web_search=on|off`
- `transport=sse|ws|auto`
- `service_tier=fast|ultrafast|flex` where supported
- `lite=on|off` (`codexresponses` only): opt in to Codex's internal Responses Lite
  contract for models that support it; the default is the standard contract
- `compaction=native|client`: OpenAI provider-native compaction checkpoints (the default
  on `responses`, `codexresponses` and Copilot GPT models) or fast-agent's own summary;
  see [Compaction](../guides/compaction.md#openai-provider-native-checkpoints)
- `poll_period=10..3600` for the default managed-process wait

Use the `openai` provider for Chat Completions-style models such as `openai.gpt-4.1`.

### Anthropic

Anthropic support includes Claude-specific reasoning, caching, web tools, and structured-output
selection.

```bash
fast-agent --model sonnet
fast-agent --model "sonnet?reasoning=4096"
fast-agent --model "opus?reasoning=auto"
fast-agent --model "opus?reasoning=xhigh"
fast-agent --model "opus?web_search=on"
fast-agent --model "opus48?web_search=on&web_fetch=on"
fast-agent --model "opus?task_budget=128k"
```

Useful query parameters and config:

- `reasoning=auto|low|medium|high|max|off` on adaptive-thinking models
- `reasoning=xhigh` on Opus models that advertise it, such as `opus`, `opus48`, and `opus47`
- `reasoning=<tokens>` on older budget-thinking models, for example `reasoning=4096`
- `web_search=on|off`
- `web_fetch=on|off`
- `task_budget=20k|128k|off` where supported
- `anthropic.cache_mode: auto|prompt|off`
- `anthropic.cache_ttl: 5m|1h`
- `poll_period=10..3600` for the default managed-process wait

`opus` and `opus55` resolve to `claude-opus-5-5`; `opus5` remains pinned to
`claude-opus-5`. Use `opus48`, `opus47`, or `opus46` to pin an older
Opus generation. Opus 5 does not support `web_fetch`, so use `web_search` alone or pin `opus48`
when fetch is required. Claude Opus 4.7+ uses adaptive reasoning rather than fixed thinking budgets:
`reasoning=auto` lets the model choose, effort levels tune depth and token spend, and `task_budget`
sets a model-visible budget for a whole agentic loop. `task_budget` is separate from `max_tokens`,
which remains the enforced per-response ceiling.

Structured outputs default to JSON schema on models that support Anthropic's structured-output
feature. Older models fall back to the legacy `tool_use` flow.

### Google

Use the native Google provider for Gemini models.

On Vertex, `google-vertex.gemini` defaults to Neon (`google-vertex.neon`).
Without verified enterprise access, choose `google-vertex.hydrogen` explicitly.
See [Vertex AI setup](providers/vertex.md) for ADC and
project configuration. Bare `gemini` still uses the Developer API unless you've
enabled the legacy Vertex redirect.

```bash
fast-agent --model gemini
fast-agent --model "gemini3?reasoning=auto"
fast-agent --model "google.gemini-3.1-pro-preview?reasoning=high"
```

Google models support structured outputs and multimodal inputs. Current fast-agent model metadata
advertises text, image, PDF, audio, and video tokenization for Gemini models. YouTube links can be
attached as media links when using a model that supports video input.

Useful query parameters:

- `reasoning=auto|minimal|low|medium|high|off`
- `structured=json`
- sampling controls such as `temperature`, `top_p`, and `top_k` where applicable

### DeepSeek

Use the native [DeepSeek provider](providers/deepseek/) for DeepSeek's
stateless Responses API:

```bash
fast-agent --model deepseek
fast-agent --model deepseekpro
fast-agent --model deepseekvision
fast-agent --model "deepseek?reasoning=high"
fast-agent --model "deepseek?web_search=true"
```

The native route supports `deepseek-flash` (V4.1 Flash) and `deepseek-v4-pro`.
Both provide reasoning,
function tools, JSON Schema structured output, and provider-managed web search.
Flash accepts JPEG, PNG, GIF, and WebP images, with 1M context and up to 384K
output tokens. Both `deepseek` and `deepseekvision` select V4.1 Flash. Retired
Flash API IDs remain accepted and redirect to V4.1 Flash.
Hugging Face aliases such as `deepseek-hf` are separate routes.

### xAI

Use the [xAI provider](providers/xai/) for Grok models.

```bash
fast-agent --model grok
fast-agent --model "xai.grok-4.3?web_search=on"
fast-agent --model "xai.grok-4.3?x_search=on"
```

### Hugging Face

Use the [Hugging Face provider](providers/huggingface/) for Hugging Face Inference Providers routing and curated aliases.

```bash
fast-agent --model kimi
fast-agent --model kimi26instant
fast-agent --model "hf.moonshotai/Kimi-K2.6:novita?reasoning=on"
```

### Additional providers

Use [Additional Providers](providers/additional/) for hosted OpenAI-compatible APIs, routers, and local endpoints such as Groq, Aliyun, OpenRouter, Open Responses, TensorZero, and generic endpoints.

```bash
fast-agent --model qwen-turbo
fast-agent --model groq.openai/gpt-oss-120b
fast-agent --model openrouter.google/gemini-2.5-pro-exp-03-25:free
fast-agent --model generic.llama3.2:latest
```

That page keeps the long-tail reference in one place, including config keys, API key environment variables, default endpoints, and provider-specific notes.

## Model string format

Model strings follow this format:

```text
provider.model_name[?reasoning=value][&query=value...]
```

- **provider**: the LLM provider, for example `responses`, `anthropic`, `google`, `deepseek`, `xai`,
  `hf`, `azure`, `openrouter`, `generic`, or `tensorzero`
- **model_name**: the model or deployment name
- **query parameters**: provider/model-specific overrides such as `profile`, `reasoning`,
  `structured`, `context`, `transport`, `service_tier`, `temperature` (`temp` alias),
  `web_search`, `web_fetch`, `x_search`, `task_budget`, `max_tokens`, `streaming_timeout`,
  `lite`, `compaction`, `compact_at`, `ptc`, and `poll_period`

`ptc=on|true|off|false` (any provider) enables or disables
[programmatic tool calling](../ref/config_file.md#programmatic-tool-calling-ptc).
For example, `glm53flash?ptc=off` disables PTC, while `glm53?ptc=on` enables it.
The CLI flags `--ptc`, `--ptc-search`, `--ptc-all` and `--no-ptc` take precedence over the model string.
`--ptc-search` enables PTC and forces [tool search](../ref/config_file.md#tool-search)
even for small catalogs. `--ptc-all` enables PTC with all function stubs upfront.

--8<-- "_generated/ptc_model_defaults.md"

Canonical PTC uses the same `shell`, `process`, and file functions for every model;
model-specific shell names, profiles, and edit preferences apply only to direct mode.
For temporary matched comparisons, `ptc_names=profile|canonical` overrides
`ptc.function_names` without an environment variable, for example
`kimi?ptc=on&ptc_names=profile`. It does not enable PTC by itself and is scheduled
for removal after the naming evaluation.
See the [PTC vocabulary and temporary comparison switch](../ref/config_file.md#programmatic-tool-calling-ptc).

`compact_at` (any provider) sets when auto-compaction fires for this model: input tokens
(`grok?compact_at=150k`) or a context-window fraction (`sonnet?compact_at=0.7`, `70%`).
It overrides `compaction.threshold`; see [Compaction](../guides/compaction.md#tuning-the-trigger).

!!! Note "Provider delimiter: `.` or `/`"
    `/` is accepted as an equivalent provider delimiter, so `anthropic/claude-opus-5` is the
    same as `anthropic.claude-opus-5`. The slash form is checked first: `hf/Qwen/Qwen3-235B`
    resolves to provider `hf`, model `Qwen/Qwen3-235B`. The leading segment is only treated as
    a provider when it matches a known provider name, so a bare Hugging Face-style `org/model`
    id whose org equals a provider name (e.g. `openai/gpt-oss-120b`) would be read as a provider
    override — prefix such ids explicitly with `hf.` / `hf/`.

Examples:

- `responses.gpt-5.5?reasoning=medium`
- `responses.gpt-5.5?streaming_timeout=300`
- `responses.gpt-5.5?poll_period=240`
- `responses.gpt-5.5?web_search=on`
- `sonnet?reasoning=4096`
- `opus?web_search=on`
- `opus48?web_search=on&web_fetch=on`
- `gemini3?reasoning=auto`
- `deepseek?reasoning=high`
- `xai.grok-4.3?x_search=on`
- `kimi26instant`
- `hf.moonshotai/Kimi-K2.6:novita?reasoning=on`
- `azure.my-deployment`
- `generic.llama3.2:latest`
- `openrouter.google/gemini-2.5-pro-exp-03-25:free`
- `tensorzero.my_tensorzero_function`

### Model-selection vocabulary

A model string selects along four independent dimensions, plus the settings
that travel with the selection:

- **provider** — who fast-agent authenticates to and which SDK/client it uses.
  This is the model-string prefix (`.` or `/` delimited; the `Provider` enum; `provider` in an
  overlay). `copilot.claude-opus-5` is a Copilot-account model, not an
  Anthropic-account model.
- **wire API** — the request/response schema: Anthropic Messages, OpenAI Chat
  Completions, OpenAI Responses, Gemini, and so on. Today this is implicit in
  the provider prefix for most providers (`openai.` is Chat Completions;
  `responses.`, `openresponses.` and `codexresponses.` are
  Responses-style routes) and is only recorded explicitly per model on the
  Copilot route (`wire_api` in its model spec).
- **transport** — the streaming transport for the LLM connection: `sse`,
  `websocket`, or `auto`, chosen with `?transport=` or an overlay's
  `defaults.transport`. This is unrelated to MCP *server* transports
  (`stdio`/`sse`/`http`), which describe how fast-agent talks to tool servers.
- **model name** — the exact name sent on the wire.

Settings live in three tiers:

1. **Catalog capabilities** (`ModelParameters`): context window, tokenizer/MIME
   support, reasoning spec, edit-tool contract, `model_specific` prompt text.
   These describe the model and are shared across provider routes. By default
   they are matched from the wire model name, or selected explicitly with
   `?profile=<model_id>` (or an overlay's `profile:`) independently of the wire
   model name.
2. **Per-selection defaults** (`ModelConfig`): values parsed from the model
   string query or an overlay's `defaults` (`reasoning`, `transport`,
   `temperature`, ...).
3. **Per-call `RequestParams`**: what an agent sends on a given turn, layered
   on top of the defaults.

### Model profiles (`--model-profile` / `?profile=`)

Use `--model-profile <catalog-model>` or inline `?profile=<model_id>` on any
model string to decouple the **wire model name** sent to the endpoint from the
**`ModelDatabase` catalog profile** used by fast-agent:

```bash
# CLI sugar (no shell quoting needed for ? / &)
fast-agent go --model generic./tmp/Qwen4-35B-A3B --model-profile qwen/qwen4-35b-a3b
fast-agent go --model-url http://localhost:8000/v1 --model-profile qwen/qwen4-35b-a3b
fast-agent local --model-profile qwen/qwen4-35b-a3b

# Inline ?profile= query parameter
fast-agent --model "generic./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b&ptc=on&reasoning=high"
fast-agent --model "generic.my-lora-ckpt-100?profile=qwen/qwen4-35b-a3b&streaming_timeout=900"
fast-agent --model "hf./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b&reasoning=high" --base-url https://vllm.example/v1
```

`--model-profile` is pure CLI sugar for `?profile=<catalog-model>`: it works for
single-model runs (including auto-discovered `--model-url` and `local` endpoints
when `--model` is omitted), folds into the resolved model string, and is
persisted in the session's `model_spec` on save/resume.

#### When to use a profile

Use a profile whenever the endpoint's served model name does not match a known
catalog ID — for example:

- local directories served by vLLM or SGLang (`/tmp/Qwen4-35B-A3B`)
- custom `--served-model-name` aliases
- quantized or `.gguf` builds
- fine-tuned or LoRA checkpoints (`my-lora-ckpt-100`)

When `generic.` is given a local filesystem path or `.gguf` filename (such as
`generic./tmp/Qwen4-35B-A3B` or `generic../models/Qwen4-35B-A3B-Q4_K_M.gguf`)
without `?profile=`, fast-agent attempts a basename match against
`ModelDatabase` while keeping the wire model name unchanged. Explicit
`?profile=` is still recommended for renamed checkpoints (`my-lora-ckpt-100`) or
whenever you want fail-fast verification that the expected profile matched.

#### What a profile controls

Catalog profiles (`ModelParameters`) vary significantly across model families
and control:

- **Context window and output token limits** (`32k` up to `1M+`)
- **Input modalities** (`attach_media` vision, video, and PDF support vs text-only)
- **Multi-turn reasoning format** (`reasoning_content`, `gpt_oss`, `tags`, or
  none) and allowed `reasoning` effort levels, toggles, or token budgets
- **Structured output mode** (`schema` vs `object`) and **tool coexistence**
  (`always`, `defer`, `no_tools`)
- **Direct-mode shell and edit contracts**, **`ptc` default**, and
  `{{model_specific}}` system-prompt guidance

#### Ways to attach a profile

| Approach | Best for |
| --- | --- |
| `--model-profile <catalog-model>` or inline `?profile=<model_id>` | Zero-config CLI runs (including `--model-url` and `local`), scripts, CI, and Harbor/OpenEnv harnesses |
| [Model Overlays](model_overlays.md) (`profile:` in `.fast-agent/model-overlays/<name>.yaml`) | Persistent named models with `connection.base_url`, `auth`, `connection.reasoning_field`, or local `metadata` overrides such as `context_window` |
| Live discovery (`fast-agent local` / `--model-url`) | Inspecting a live server's `/v1/models` and `/props` runtime context and modalities |

If an overlay already sets `profile:` and you also pass `?profile=<other_id>` on
the model string, the explicit `?profile=` query parameter overrides the
overlay's `profile:` while retaining any explicit overlay `metadata` overrides.

#### Finding valid profile IDs

Check the [Models Reference](models_reference/) or run
`/model catalog <provider> --all` to find valid `ModelDatabase` IDs — for
example `qwen/qwen4-35b-a3b`, `deepseek-ai/deepseek-v4.1-flash`,
`zai-org/glm-5.3`, `moonshotai/kimi-k2.5`, or `google/gemma-4-31b-it`. Unknown
`?profile=` values fail fast with `ModelConfigError`.

#### Unprofiled defaults and request fields

When no catalog profile matches a model name, fast-agent uses conservative
defaults:

- **Modalities and limits**: defaults to `text/plain` only (keeping
  `attach_media` disabled unless configured) with no assumed context window or
  forced `max_tokens`.
- **Automatic `reasoning_content` streaming and replay on `generic.`**: if an
  unprofiled `generic.<model>` endpoint emits `reasoning_content` (or
  `reasoning` / `reasoning_text`) deltas, fast-agent streams thinking chunks
  live and replays `reasoning_content` on subsequent assistant turns
  automatically. This prevents multi-turn thinking collapse on thinking models
  such as Qwen, DeepSeek, GLM, Kimi, and MiniMax, while leaving known catalog
  reasoning modes (`gpt_oss`, `tags`, `None`, and so on) and strict official
  OpenAI endpoints untouched.
- **Outbound reasoning request fields**: unprofiled `generic.` models (and
  profiles using `"reasoning_content"`, such as Qwen4, DeepSeek-R1, Kimi, and
  GLM) do not inject an unsolicited top-level `reasoning_effort` request field
  unless `connection.reasoning_field` is configured in a
  [Model Overlay](model_overlays.md#connection-settings) (whereas selecting an
  OpenAI `reasoning="openai"` profile such as `?profile=gpt-5.4` uses OpenAI's
  reasoning parameter contract). When targeting a custom Hugging Face or vLLM
  endpoint that expects HF route templates, use `hf.` with `--base-url` or
  `HF__BASE_URL` instead.

### Precedence

Model specifications follow this precedence order, highest to lowest:

1. Explicitly set in agent decorators
1. Command-line arguments with `--model`
1. Default model in `fast-agent.yaml`
1. `FAST_AGENT_MODEL` environment variable

If none of these sources provides a model, interactive startup opens the
picker. Unattended, server, batch, and programmatic runs must configure a model
and otherwise fail with `No model configured`.

### Reasoning

You can also set reasoning directly in the model string query. This is especially useful for provider-specific reasoning modes:

- `responses.gpt-5.5?reasoning=medium`
- `sonnet?reasoning=4096` (budget tokens)
- `opus?reasoning=auto` (adaptive default)
- `opus?reasoning=xhigh&task_budget=128k` (adaptive Opus + task budget)
- `gemini3?reasoning=high`
- `deepseek?reasoning=max`
- `xai.grok-4.3?reasoning=low`

Reasoning, Verbosity and Task Budget settings are also available from the `/model` command, or by using ++f6++ or ++f7++ keys.

### Stream idle timeout

--8<-- "_generated/streaming_timeout_defaults.md"

Set the maximum time between provider stream events with `streaming_timeout`:

- `responses.gpt-5.5?streaming_timeout=300` waits up to 300 seconds between events.
- `responses.gpt-5.5?streaming_timeout=none` disables stream-idle enforcement.

The value must be a positive, finite number of seconds or `none`. An explicit
request-level `RequestParams(streaming_timeout=...)` value takes precedence over the model-string
default. Older saved sessions retain their recorded timeout rather than being
reinterpreted as automatic.

### Managed-process wait period

Set the default wait used when `process(action="wait")` omits `wait_sec`:

- `responses.gpt-5.5?poll_period=240`
- `opus?poll_period=3000` for an intentionally long wait with a one-hour cache policy

`poll_period` is local fast-agent runtime policy and is not sent to the provider.
It must be an integer from 10 through 3600 and overrides catalogue and model-overlay
defaults. By default the ceiling is 260 seconds, so each wait returns while provider prompt caches are still warm; a model wait period above it (catalogue, overlay or `poll_period`) raises the default ceiling to that period. When `shell_execution.process_poll_max_wait_seconds` is set explicitly it is authoritative and a longer `poll_period` is rejected. Model requests above the ceiling are clamped. A wait still returns as soon as the managed process completes.

### Output token limit

Set the positive per-response output-token limit with `max_tokens`:

- `zai/glm-5.2?reasoning=max&max_tokens=48000`
- `responses.gpt-5.5?max_tokens=64000`

The model-string value overrides the model metadata default and an explicit
`RequestParams(maxTokens=...)` value. Providers normalize it to their wire-level request field;
for native Z.ai Chat Completions this is `max_tokens`.

### Temperature and sampling

You can set sampling temperature directly in the model string query:

- `responses.gpt-5.5?temperature=0.2`
- `openai.gpt-4.1?temp=0.7`
- `hf.moonshotai/Kimi-K2.6:novita?temperature=1.0&top_p=0.95`

If temperature is omitted, fast-agent does not send a temperature parameter.
Only explicit values (for example via `?temperature=` / `?temp=` or request
params/config) are forwarded.

### Model presets and model references

For convenience, popular models have built-in **model presets** such as `codex` or `sonnet`.
These are documented on the [LLM Providers](llm_providers/) page.

You can also create local **model overlays**. These are home-local named model entries that
bundle endpoint settings, auth, request defaults, and local metadata under a short token such as
`qwen-local`. See [Model Overlays](model_overlays/).

You can also define your own namespaced **model references** in `fast-agent.yaml` and
reference them with exact tokens like `$system.fast`.

If a configured model reference cannot be resolved, fast-agent logs a warning and automatically falls back
to the next lower-precedence model source.

## Default configuration

You can set a default model for your application in your `fast-agent.yaml`:

```yaml
default_model: "gpt-5-mini?reasoning=low"
```

## History saving

You can save the conversation history to a file by sending a `***SAVE_HISTORY <filename>` message. This can then be reviewed, edited, loaded with `fast_agent.load_prompt`, exposed by an external MCP prompt server, or replayed with the `playback` model.

!!! Note "File Format / MCP Serialization"

    If the filetype is `json`, fast-agent saves a `{"messages": [...]}` JSON container. It can contain either MCP `PromptMessage` objects (legacy) or `PromptMessageExtended` objects (preserves tool calls, channels, etc). `fast_agent.load_prompt` loads either the text or JSON format directly.

This can be helpful when developing applications to:

* Save a conversation for editing
* Set up in-context learning
* Produce realistic test scenarios to exercise edge conditions etc. with the [Playback model](internal_models/#playback)
