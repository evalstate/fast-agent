---
title: llama.cpp
social:
  title: llama.cpp
  tagline: Connect fast-agent directly to a local llama.cpp server.
  description: Connect fast-agent directly to a local llama.cpp server with fast-agent local or saved model overlays.
  alt: fast-agent social card — llama.cpp
---

# llama.cpp

With llama.cpp running locally, connect to the active model without a config file:

```bash
fast-agent local
```

Need to start a server first? Run `llama-server -m ./model.gguf --port 9931`
in a separate terminal, replacing `./model.gguf` with the path to your model.

## Choose a model or enter a URL

Run `fast-agent go --model` to open the [model picker](../index.md#connect-to-llamacpp-or-vllm).
In a chat, press **Ctrl+X** then **M** instead.

Watch how to enter a URL in **My Models** and translate a greeting. The demo
uses an [SSH tunnel](#connect-through-ssh) to reach a remote llama.cpp server
with Qwen4-35B-A3B already warm.

<div
  class="fa-terminal-demo"
  role="group"
  aria-label="Terminal recording: enter a llama.cpp URL, choose Qwen4 and translate a greeting"
  data-fa-asciinema-autoplay="false"
  data-fa-asciinema-cast="../../../assets/models/llamacpp-local.cast"
  data-fa-asciinema-cols="100"
  data-fa-asciinema-rows="20"
  data-fa-asciinema-poster="npt:0:05.0"
  data-fa-asciinema-speed="1"
  data-fa-asciinema-idle-time-limit="3"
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
- Source: docs/docs/assets/models/llamacpp-local.cast
- Record: uv run scripts/docs.py cast-build llamacpp-local
- Replay locally: asciinema play docs/docs/assets/models/llamacpp-local.cast
-->

Press **Tab** to open **My Models**.

- **Local server:** Select **llama.cpp** and press **Enter** to list its models.
  **Ctrl+R** refreshes the list. If the server isn't detected, press **Enter**
  on its row to edit the suggested URL.
- **Another server:** Press **+** and enter the server URL, or paste it directly
  into the picker. Both `https://lab.example` and `https://lab.example/v1` work.
  Press **Enter** to discover models.

Select a model and press **Enter** to use it for this session, or **Ctrl+S**
to save it. For example, save it as `qwen-lab` and reconnect with
`fast-agent go --model qwen-lab`.

![My Models showing a detected llama.cpp server with one model on localhost:9931](../../assets/models/picker/09-local-servers.png)

### Connect through SSH

To follow the recording, keep this tunnel open in another terminal. Replace
`user@server` with your SSH destination. The remote server can stay bound to
its own loopback address.

```bash
ssh -N -L 127.0.0.1:19931:127.0.0.1:9931 user@server
```

Enter `http://localhost:19931` in the picker. Leave **Authentication** set to
**None** if the server doesn't require a key. To skip the picker, run:

```bash
fast-agent local --base-url http://localhost:19931
```

### Connect with an API key

The picker requires HTTPS for credentials, even on localhost. Enter the HTTPS
URL, press **Tab** to focus **Authentication**, then use **←** or **→** to
choose **Environment variable**. Press **Tab** and enter the variable name
(e.g. `LLAMA_CPP_TOKEN`), not the key itself. **Session bearer** accepts a
temporary token, but you can't save that connection.

## Everyday usage

Without an explicit URL, `fast-agent local` (or `fast-agent --local`) and
`fast-agent model llamacpp` check `LLAMA_ARG_HOST`/`LLAMA_ARG_PORT`, then
`http://localhost:9931/v1`, then `http://localhost:8080/v1`. `fast-agent local`
uses the OpenResponses `/v1/responses` API.

`fast-agent local` accepts the same flags as `fast-agent go`:

```bash
# One-shot prompt
fast-agent local -m "Summarize this repo"

# Multimodal input (works automatically when llama-server has --mmproj loaded)
fast-agent local --attach screenshot.png -m "What error is shown?"

# Target a specific server URL or router-mode model
fast-agent local --base-url http://localhost:8080 --model Qwen3.6-35B-A3B
```

On connect, fast-agent reads `/props` for live context length (`n_ctx`), loaded
modalities (`vision`, `audio`, `video`), and supported `reasoning_effort` levels. If the
model matches an entry in fast-agent's model database (for example `Inkling-2-Mini`,
`Qwen3.6-35B-A3B`, or `Gemma-4`), fast-agent applies its harness preferences while
keeping the live server's limits and capabilities authoritative.

In router mode with multiple models, fast-agent picks the single loaded model
automatically or opens the interactive picker without autoloading unloaded models while
browsing.

## Persisted and remote overlays

When you want a saved model name (for `--model <name>`, config files, or authenticated
remote endpoints), import an overlay:

```bash
# Interactive picker (choose "Start now" or write an overlay)
fast-agent model llamacpp

# Non-interactive discovery and import
fast-agent model llamacpp list --json
fast-agent model llamacpp import unsloth/Qwen3.6-35B-A3B-GGUF --name qwen-local
fast-agent go --model qwen-local
```

For remote or authenticated servers, pass `--url` with `--auth env` (`--api-key-env`) or
`--auth secret_ref` (`--secret-ref`):

```bash
fast-agent model llamacpp import \
  --url https://lab.example \
  unsloth/Qwen3.6-35B-A3B-GGUF \
  --name qwen-lab \
  --auth env \
  --api-key-env LLAMA_CPP_TOKEN
```

Overlays store discovered capability metadata and output limits without freezing the
server's sampling policy. Pass `--include-sampling-defaults` to persist `temperature`,
`top_k`, `top_p`, and `min_p`.

## See also

- [Model Overlays](../model_overlays.md) — overlay manifest format and precedence rules.
- [Command switches](../../ref/cmd_switches.md) — CLI flags and examples.
