---
title: Hugging Face
description: Run models through Hugging Face Inference Providers and use Hub tools, datasets, sandboxes and Spaces with fast-agent.
social:
  title: Hugging Face
  tagline: Run a model, connect Hub tools and choose which identity to use.
  alt: fast-agent social card — Hugging Face
---

# Hugging Face

Use [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/en/index)
to run a model without deploying it yourself. You can also use
[Hub tools, datasets and sandboxes](#hugging-face-integrations) with a model
from another provider.

## Get started

Sign in with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
using an account with access to Inference Providers, then start a chat:

```bash
hf auth login
fast-agent --model kimi
```

If you're already signed in or have set `HF_TOKEN`, skip the login step.
You don't need a `fast-agent.yaml` file. To give the agent tools to search
the Hub as well, add the Hugging Face MCP server:

```bash
fast-agent --model kimi --url https://huggingface.co/mcp
```

## Choosing a Hub identity

Run `hf auth list` to see saved credentials. To add an OAuth profile, choose
browser login in `hf auth login`. If the list shows `oauth-reviewer`, use
`reviewer` without the `oauth-` prefix:

```bash
fast-agent --agent-profile reviewer check
fast-agent --agent-profile reviewer --model kimi --url https://huggingface.co/mcp
```

`--agent-profile` selects one identity for the whole run, not one per agent
card. It doesn't switch your saved login. It's separate from
[`--model-profile`](../index.md#model-profiles-model-profile-profile), which
describes a model's capabilities.

When fast-agent needs a Hub credential:

1. `--agent-profile` overrides `HF_PROFILE`. An unknown name stops the command.
2. `HF_PROFILE` takes precedence over `HF_TOKEN` and the active login. If the
   named profile is missing, the Hub returns no token instead of falling back.
3. Without either selector, the Hub uses its normal login rules, including
   `HF_TOKEN` and the active login. It doesn't pick a profile just because
   one exists.

For example, `HF_PROFILE=reviewer fast-agent --model kimi` selects the
profile from the environment. In Python, set `HF_PROFILE` before importing
`huggingface_hub`.

Explicit credentials still apply to their own connections. **Omit `hf.api_key`**
(including `api_key: "${HF_TOKEN}"`) to let the profile control inference.
Likewise, `--auth` supplies a token for startup URLs and `token:` supplies
one for a sandbox. Selecting a profile doesn't remove environment variables
from shell tools or child processes.

## Choose a model

```bash
# Use a fast-agent alias with its preset provider and settings.
fast-agent --model kimi

# Let the Hub choose a provider, unless you've set a default.
fast-agent --model hf.openai/gpt-oss-120b

# Choose both the model and the provider serving it.
fast-agent --model hf.moonshotai/Kimi-K3.1-Pro:fireworks-ai
```

The first and last examples select the same model and provider. Use `kimi`
for convenience. In scripts, use `hf.<org>/<model>:<provider>` to keep the
same choice even if the alias changes in a later release. fast-agent doesn't
silently switch providers if a pinned route fails.

A `:provider` suffix wins, including one built into an alias. Without a
suffix, fast-agent checks `hf.default_provider` in `fast-agent.yaml`, then
`HF_DEFAULT_PROVIDER` in the environment. Leave both unset for automatic
routing.

A model on the Hub isn't necessarily available for hosted inference.
Check the [Inference Providers catalog](https://huggingface.co/models?inference_provider=all)
or connect to a [dedicated endpoint](#dedicated-endpoints) you run yourself.

- **Browse models:** run `fast-agent go --model` and press **F2** on a model
  to [inspect its limits and settings](../index.md#model-picker-and-defaults).
- **Check a name:** see [Hugging Face models and aliases](../huggingface-models.md)
  for the full model ID, provider and preset options.
- **Compare capabilities:** the [Models Reference](../models_reference.md)
  lists input types, reasoning controls and structured output. These can vary
  between providers serving the same model.

## Hugging Face integrations

| I want to… | Start here |
| --- | --- |
| Search the Hub from a chat | [Connect the Hugging Face MCP server](../../mcp/client-servers.md) with `--url https://huggingface.co/mcp`. |
| Run shell commands and edit files remotely | [Configure a Sandbox](../../agents/environments.md#hugging-face-sandbox-environments) and mount Hub files or buckets. |
| Host an agent on Spaces | Serve [MCP tools](../../mcp/huggingface-spaces.md) or an [A2A agent](../../a2a/host-on-hf.md) with caller authentication. |
| Process a dataset | [Run a batch](../../guides/batch-processing.md#9-use-hugging-face-datasets-as-input) with an `hf://datasets/…` input and write results to a local file. |
| Share a session | [Review and export a trace](../../guides/agent-traces.md#review-before-sharing) to a Hub dataset or bucket. |
| Use Inference Providers in an editor | [Start an ACP agent](../../acp/index.md#hugging-face-inference-acp-hf-inference-acp) with `uvx hf-inference-acp`. |

### Hugging Face MCP authentication

Without `--auth`, fast-agent uses the [selected Hub identity](#choosing-a-hub-identity)
for `--url` connections to `hf.co` and `huggingface.co` (`Authorization`).
On `*.hf.space` it uses `X-HF-Authorization` for the Space proxy. The app
itself may still require [OAuth](../../mcp/mcp-oauth.md).

When you **host** a server, a local profile doesn't authenticate visitors.
Use [caller OAuth](../../mcp/mcp-oauth.md#hosting-fast-agent-mcp-on-hugging-face)
to run on behalf of each user.

## Configuration and limits

### Reasoning and tools

To reduce reasoning effort, try `--model 'kimi?reasoning=low'`. On HF models
that require reasoning but support multiple effort levels, `reasoning=off`
or `none` selects the lowest effort. It doesn't turn reasoning off.
Check `/model reasoning` for the effective setting.

[Programmatic tool calling](../../ref/config_file.md#ptc-model-defaults) is on by default
on supported local POSIX systems. Use `--no-ptc` to call tools directly.

### Inference cost

fast-agent records the cost when the HF router reports it. The session
summary and ATIF export show a total only when every inference has a known
cost. A missing cost doesn't mean the request was free. The `usage-tracker`
plugin can estimate missing costs using its pricing catalog.

### Inline images and the request size limit

For the HF router, fast-agent resizes large images and replaces older images
with text placeholders if the request still exceeds the default **10 MiB**
limit. On HTTP 413 it retries once if it can shrink the request. This changes
what the model sees on that turn, not the saved history. See the
[image settings](../../ref/config_file.md#hugging-face-inference-providers)
to adjust the limits.

### Dedicated endpoints

If you've deployed a model on a Hugging Face Inference Endpoint, use
`--model-url` with its URL rather than a router provider suffix.
For private endpoints, choose a credential explicitly:

```bash
fast-agent go --model-url https://example.endpoints.huggingface.cloud/v1 \
  --model-api-key-env MY_ENDPOINT_TOKEN
```

`--model-url` never forwards cached Hub logins or profile tokens. See
[endpoint authentication](custom-endpoints.md#authenticate-a-private-endpoint)
and [deployment examples](custom-endpoints.md#dedicated-model-examples).
