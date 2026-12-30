---
title: llama.cpp
social:
  title: llama.cpp
  tagline: Connect fast-agent directly to a local llama.cpp server.
  description: Connect fast-agent directly to a local llama.cpp server with fast-agent local or saved model overlays.
  alt: fast-agent social card — llama.cpp
---

# llama.cpp

## Start with `fast-agent local`

If llama.cpp is already running, start a chat with one command:

```bash
fast-agent local
```

fast-agent finds the server and connects to the active model. No config file
or model name is needed. Here it finds Qwen4-35B-A3B on port `9931` and
answers a question with the model already warm.

<div
  class="fa-terminal-demo"
  role="group"
  aria-label="Terminal recording: fast-agent local finds llama.cpp and opens a chat"
  data-fa-asciinema-autoplay="false"
  data-fa-asciinema-cast="../../../assets/models/llamacpp-quickstart.cast"
  data-fa-asciinema-cols="90"
  data-fa-asciinema-rows="18"
  data-fa-asciinema-poster="npt:0:07.788999"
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
- Source: docs/docs/assets/models/llamacpp-quickstart.cast
- Record: uv run scripts/docs.py cast-build llamacpp-quickstart
- Replay locally: asciinema play docs/docs/assets/models/llamacpp-quickstart.cast
-->

To ask one question and exit, add `-m`:

```bash
fast-agent local -m "Name the capital of Italy. One word."
```

Need to start a server first? Run `llama-server -m ./model.gguf --port 9931`
in a separate terminal, replacing `./model.gguf` with the path to your model.

## Choose a model or enter a URL

To switch models without leaving the chat, press **Ctrl+x** then **m**.
To start directly in the [model picker](../index.md#connect-to-llamacpp-or-vllm), run:

```bash
fast-agent go --model
```

Press **Tab** to open **My Models**. This time, the demo connects to a
remote llama.cpp server through an [SSH tunnel](#connect-through-ssh).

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
browsing. Use `fast-agent local --model` to open the local picker even when
only one model is loaded.

Type part of a model ID or alias, then use **↑** and **↓** and press
**Enter** to launch the selected model for this run. **Esc** clears a filter
and a second **Esc** cancels. To reuse the connection later,
[save an overlay](#persisted-and-remote-overlays).

## Resume a local session

For a session started with `fast-agent local` or `fast-agent go --local`,
run `fast-agent --resume` without `--model`. fast-agent checks the original
endpoint for the exact saved model ID. Older local sessions without a saved
URL use the discovery order above.

If the server moved or an older session used a custom port, specify the address:

```bash
fast-agent --resume --base-url http://localhost:19931
```

If you started with `--model-url`, [resume with that flag](custom-endpoints.md#resume-a-session)
instead, even if the server runs llama.cpp. To continue without the old server,
use `fast-agent --resume --model my-saved-model` with a different configured model.

## Persisted and remote overlays

Run `fast-agent model llamacpp` and select a model with **Enter** or **→**.
Check the model ID and context limit below the actions. **Start now** saves
an overlay and opens a chat. **Start now (with shell)** also enables shell
access. **Write overlay only** saves the name for later. Press **←** to
return to the list, or **Enter** to run the highlighted action.

![llama.cpp actions for a selected Qwen model, with runtime and training context limits](../../assets/models/picker/11-llamacpp-actions.png)

For an explicit name or a script, use `list` and `import`.

```bash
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
