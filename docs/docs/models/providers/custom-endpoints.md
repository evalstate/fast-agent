---
title: "Custom Endpoints: vLLM and llama.cpp"
description: Connect fast-agent to vLLM, llama.cpp or another OpenAI-compatible server by URL.
social:
  title: Custom Endpoints
  alt: Connect fast-agent to vLLM, llama.cpp or another OpenAI-compatible server by URL.
---

# Custom Endpoints: vLLM and llama.cpp

Use `--model-url` to connect to **vLLM**, **llama.cpp** (`llama-server`) or
another OpenAI-compatible model server. For a local server, use the port
it listens on:

```bash
# vLLM
fast-agent go --model-url http://localhost:8000

# llama.cpp
fast-agent go --model-url http://localhost:8080
```

If you don't know which port llama.cpp is using, [`fast-agent local`](llamacpp.md)
checks `9931` and `8080` for you.

You don't need to know the model ID or configure a provider. The session
remembers the endpoint. To reuse it in a **new** session, save it with the
[model picker](../index.md#connect-to-llamacpp-or-vllm) or a
[model overlay](../model_overlays.md#connection-settings).

## Resume a session

With the server running, use `fast-agent --resume` or `fast-agent --resume <id>`.
fast-agent looks for the exact saved model ID, even if a different model is
now loaded. You don't need to repeat `--model` or `--model-api`.

If the URL changed or an older session didn't record it, supply it again.
For a private endpoint, repeat the URL and authentication options. fast-agent
doesn't save the token or send an environment key to a URL read from a session.

```bash
fast-agent --resume --model-url http://localhost:9000
fast-agent --resume --model-url https://inference.example.com/v1 --model-api-key-env MY_ENDPOINT_KEY
```

If you started with [`fast-agent local`](llamacpp.md#resume-a-local-session)
instead of `--model-url`, use `--base-url` to change the address.
If the server is no longer available, use `fast-agent --resume --model my-saved-model`
to continue with a different configured model without contacting the old endpoint.

## Select a model and its capabilities

fast-agent reads `GET /v1/models` and picks the first model marked `loaded`,
or the first listed model otherwise. To select another, pass its exact ID
from the listing as `--model`. To keep the selection and change only a
setting, start the model string with `?`.

A server may list a local path or alias instead of the original checkpoint.
For example, if vLLM serves Qwen4 under the name `local-chat`:

```bash
fast-agent go --model-url http://localhost:8000 \
  --model 'local-chat?reasoning=high' --model-profile qwen/qwen4-35b-a3b
```

The server receives `local-chat`. The [model profile](../index.md#model-profiles-model-profile-profile)
tells fast-agent which capabilities and reasoning levels the model supports.
Omit `--model-profile` when the catalog already matches the model's ID,
root or aliases.

### Server detection and limits

- **vLLM:** fast-agent recognizes `owned_by: vllm`, may check `/version`,
  and reads `max_model_len` for the deployed context window.
- **[llama.cpp](llamacpp.md):** fast-agent recognizes `owned_by: llamacpp`
  or `/props` and reads `n_ctx` and `n_predict`.
- **Other compatible servers:** fast-agent uses the generic OpenAI-compatible
  interface.

Reported limits override the catalog context window and cap the output
budget for this run. A model listing does not test generation or establish
which reasoning settings the server accepts.

## Choose Chat Completions or Responses

Start with Chat Completions (`--model-api chat`, the default). If your
server supports `POST /v1/responses`, try the experimental Responses API:

```bash
fast-agent go --model-url http://localhost:8000 --model-api responses \
  --model '?reasoning=high'
```

With `--model-url --model-api responses`, fast-agent sends `store: false`
and only sets `reasoning.effort` when you select an effort. By default it
replays plain reasoning text and item IDs alongside tool calls and results,
even for models outside the catalog. A matched or explicitly selected
profile can require encrypted reasoning instead.

fast-agent never switches APIs after an error. See the examples for
[NemoChonk Nano](#nemochonk-nano) and [Muse Glimmer 1.5](#muse-glimmer-15)
for differences in reasoning defaults and chat templates.

If your server doesn't list models, specify the model and `--base-url`
instead. The provider prefix selects the protocol:
[`generic` for Chat Completions](additional.md#generic-openai-compatible-endpoints)
or [`openresponses` for Responses](additional.md#open-responses-endpoints).

## Authenticate a private endpoint

Pass the **name** of an environment variable, not its value:

```bash
fast-agent go --model-url https://inference.example.com/v1 --model-api-key-env MY_ENDPOINT_KEY
```

An unset or empty variable stops the run. Alternatively, `--model-auth`
accepts a bearer token in memory, but command arguments can be visible to
other processes. Credentials embedded in the URL are rejected.

Without either flag, the host determines which credentials fast-agent uses:

- **Hugging Face Inference Endpoints** (`*.endpoints.huggingface.cloud`)
  require HTTPS, which is assumed if the scheme is omitted. fast-agent
  checks `HF_TOKEN`, then `hf.api_key` in the merged settings. When a
  [Hub profile](huggingface.md#choosing-a-hub-identity) is selected, fast-agent
  skips the implicit `HF_TOKEN` lookup. It never forwards cached login or
  profile tokens. Use `--model-api-key-env` to opt into a specific environment variable.
- **Other hosts** use `GENERIC_API_KEY` only over HTTPS or on loopback
  (`localhost`, `127.0.0.1`, `::1`). Otherwise the request is unauthenticated.

For flag combinations and separate MCP authentication, see
[`fast-agent go --model-url`](../../ref/go_command.md#connecting-directly-to-a-model-endpoint-model-url).

## Dedicated model examples

### NemoChonk Nano

If vLLM lists a local path or alias, supply the catalog ID as the
[model profile](../index.md#model-profiles-model-profile-profile):

```bash
fast-agent go --model-url http://localhost:8000 \
  --model-profile mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --model '?reasoning=high'
```

Omit `--model '?reasoning=high'` to use the server default.
[Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview)
documents `low`, while the HF `:mistral` route advertises `high`.

### Muse Glimmer 1.5

Use the ID advertised by the endpoint. The `glimmer` alias selects the
original 30B checkpoint, not 1.5.

```bash
fast-agent go --model-url http://localhost:8000 --model-api chat \
  --model 'meta-models/Muse-Glimmer-1.5-30B?reasoning=high'
```

On vLLM 0.36.0, prefer Chat Completions: the Responses API can
[duplicate the beginning-of-sequence token](https://github.com/vllm-project/vllm/pull/72260)
when the template already includes it. For the quantized checkpoint, use
`meta-models/Muse-Glimmer-1.5-30B-NVFP4` if that's the ID your server lists.

### Nemotron Labs Cascade 3

The `cascade3` preset sets sampling defaults; it doesn't provision a server.
Unlike `--model-url`, `hf.base_url` uses your HF provider credentials.
Only point it at a trusted endpoint. Set it to the deployment's
OpenAI-compatible `/v1` URL and serve the model as
`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`. Set `context_window` to the deployed
limit, for example `fast-agent --model 'cascade3?context_window=128k'`.

For vLLM 0.35, use the checkpoint's `nano_v3` reasoning plugin and
`qwen3_coder` tool parser. `--enable-prefix-caching` also enables aligned
Mamba caching; omit the [removed `--mamba-cache-mode` flag](https://github.com/vllm-project/vllm/pull/63830).
