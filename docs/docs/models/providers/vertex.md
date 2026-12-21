---
title: Vertex AI
social:
  title: Vertex AI
  tagline: Run Gemini and Claude on Google Cloud with Application Default Credentials.
  description: Configure Vertex AI authentication, choose a project and location, and check model access.
  alt: fast-agent social card — Vertex AI
---

# Vertex AI

Use `google-vertex.*` for Gemini or `anthropic-vertex.*` for Claude on Google Cloud.
Both use **Application Default Credentials (ADC)**, not a provider API key.
For Gemini with `GOOGLE_API_KEY` instead, see the [Gemini Developer API](google.md#gemini-developer-api).

## Quickstart

The examples use `google-vertex`. For Claude, use `anthropic-vertex` in the
same commands. Both providers share ADC, but can use different projects and
locations.

1. Choose a Google Cloud project with billing and the Vertex AI API enabled.
   Grant the calling identity permission to use Vertex AI, typically the
   **Vertex AI User** role (`roles/aiplatform.user`).
   See [Google Cloud setup](https://docs.cloud.google.com/gemini/platform/models/start/gcp-auth).
2. Set the project and check your credentials:

    ```bash
    export GOOGLE_CLOUD_PROJECT=my-cloud-project
    fast-agent auth provider show google-vertex
    ```

3. If ADC is unavailable, set it up in an interactive terminal with the
   [Google Cloud CLI](https://docs.cloud.google.com/sdk/docs/install) on your `PATH`:

    ```bash
    fast-agent auth provider login google-vertex
    ```

    This runs `gcloud auth application-default login` when no ADC is configured.
    **`gcloud auth login` alone does not set up ADC.** If you already have ADC,
    skip this step. You don't need `gcloud` to run models with an attached
    service account or a credential configuration supplied through
    `GOOGLE_APPLICATION_CREDENTIALS`.

4. Check the resolved configuration. This does not send a model request:

    ```bash
    fast-agent model doctor --provider google-vertex
    ```

To test inference, choose a model below and send a short prompt. **Inference can incur charges.**

## Gemini on Vertex

In the model picker, select **Google (Vertex)**. `google-vertex.gemini` defaults to
**Gemini 4 Neon**. If your project doesn't have verified enterprise access, select
**Hydrogen** explicitly. fast-agent doesn't switch models automatically.

| Model | Model string | Access |
| --- | --- | --- |
| [Gemini 4 Neon](https://docs.cloud.google.com/gemini/platform/models/gemini/4-neon) | `google-vertex.neon` | Verified enterprise |
| [Gemini 4 Hydrogen](https://docs.cloud.google.com/gemini/platform/models/gemini/4-hydrogen) | `google-vertex.hydrogen` | Publicly available |
| [Gemini Helium](https://docs.cloud.google.com/gemini/platform/models/gemini/helium) | `google-vertex.helium` | Verified enterprise |

```bash
fast-agent go --model google-vertex.gemini --message "Say hello."
```

Use `fast-agent check models google-vertex` to list the curated catalog. The list
doesn't indicate which models your project can access. Gemini supports the same
[reasoning and search options](google.md#reasoning-search-and-multimodal-input)
as the native Google provider where the model supports them.

### Service tiers and caching

Omit `service_tier` for Standard. [Vertex Flex](https://docs.cloud.google.com/gemini/platform/models/consumption-options/paygo/flex)
requires the `global` location and is available on selected Gemini 3.x models,
for example `google-vertex.gemini38flash?service_tier=flex`. It isn't available
for Gemini 4 or Helium.

Google may apply implicit caching on eligible requests. Use `/usage` to see
reported cache reads. Cache hits and savings aren't guaranteed.

## Claude on Vertex

Enable the Claude model you want in [Model Garden](https://docs.cloud.google.com/gemini/platform/models/partner-models/claude/use-claude)
for the project that will send requests. **ADC alone doesn't grant model access.**
Check Claude's configuration separately from Gemini's:

```bash
fast-agent auth provider show anthropic-vertex
# Only if ADC is missing:
fast-agent auth provider login anthropic-vertex
fast-agent model doctor --provider anthropic-vertex
```

Choose **Anthropic (Vertex)** in the picker or pass a qualified alias. Without
the prefix, `sonnet` and the other Claude aliases use the direct Anthropic API.

| Model | Vertex alias | Publisher model ID |
| --- | --- | --- |
| Sonnet 5.6 | `anthropic-vertex.sonnet` | `claude-sonnet-5-6` |
| Opus 5.6 | `anthropic-vertex.opus` | `claude-opus-5-6` |
| Haiku 5.5 | `anthropic-vertex.haiku` | `claude-haiku-5-5` |
| Fable 5.2 | `anthropic-vertex.fable` | `claude-fable-5-2` |

```bash
fast-agent check models anthropic-vertex
fast-agent go --model anthropic-vertex.sonnet --message "Say hello."
```

These models support `global` (the default), `us` and `eu` for online requests.
Sonnet and Opus 5.6 don't support single-region online endpoints. The catalog is
not a list of entitlements. fast-agent won't switch models or locations if a
request fails. To pin version 5.6, use `anthropic-vertex.sonnet56` or
`anthropic-vertex.opus56`. To stay on 5.5, use `anthropic-vertex.sonnet55` or
`anthropic-vertex.opus55`. Older IDs such as `anthropic-vertex.claude-sonnet-4-6`
still work where available.
`anthropic-vertex.haiku45` selects `claude-haiku-4-5@20251001`.

[Opus 5.6 requires 30-day data retention](https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/google-managed#data-retention)
unless your project qualifies to use it with zero data retention. Before
upgrading from Opus 5.5, check your project's eligibility; use
`anthropic-vertex.opus55` if the new requirement doesn't fit your project.

### Optional Claude features

Your administrator may need to allow these features under the Google Cloud
organization policy `constraints/vertexai.allowedPartnerModelFeatures`:

- [Web search](https://docs.cloud.google.com/gemini/platform/models/partner-models/claude/web-search):
  `anthropic-vertex.sonnet?web_search=on` uses `web_search_20250305`. Dynamic
  filtering and web fetch aren't available on this route.
- [Structured outputs](https://docs.cloud.google.com/gemini/platform/models/partner-models/claude/structured-outputs):
  native JSON schema requires `structured_outputs`. For structured requests,
  `auto` uses native JSON on Sonnet and Opus 5.5/5.6 and Fable 5.1/5.2 because
  they reject forced tool calls. On models that allow forced tools, `auto` uses a
  non-strict tool instead. To opt into native JSON on Haiku 5.5, use
  `anthropic-vertex.haiku?structured=json`.

## Project and location

To set the project and location per provider, use `fast-agent.yaml`. Include
only the sections you need:

```yaml
google:
  vertex_ai:
    project_id: "my-cloud-project"
    location: global
anthropic:
  vertex_ai:
    project_id: "my-cloud-project"
    location: global
```

For Gemini, fast-agent uses the first available value in each row:

| Setting | Resolution order |
| --- | --- |
| Project | `google.vertex_ai.project_id` → `GOOGLE_CLOUD_PROJECT` → `GCLOUD_PROJECT` → project supplied by ADC |
| Location | `google.vertex_ai.location` → `GOOGLE_CLOUD_LOCATION` → `global` |

Set the request project explicitly rather than relying on ADC project discovery.
The ADC quota project is not a substitute for the request project. For Claude,
use `anthropic.vertex_ai` or the provider-specific environment variables
`ANTHROPIC_VERTEX_PROJECT_ID` and `ANTHROPIC_VERTEX_LOCATION`.

Explicit `google-vertex.*` models read `base_url`, `default_headers` and
`service_tier` from `google.vertex_ai`, independently of `google.*`.
Leave `google.vertex_ai.enabled` unset to use both providers side by side.
The legacy setting `enabled: true` redirects `google.*` to Vertex. It isn't
required for `google-vertex.*`.

## Troubleshooting

For either Vertex provider, `auth provider show` and `model doctor --provider`
report configuration, not permission to call a model. When ADC is unavailable
and `gcloud` is on `PATH`, they also check for an active CLI account.

| What you see | What to do |
| --- | --- |
| Active CLI account, ADC unavailable | Run `fast-agent auth provider login google-vertex` to set up ADC separately. |
| `gcloud` not found on `PATH` | Add the CLI's `bin` directory to `PATH` for interactive login, or configure ADC separately. |
| `GOOGLE_APPLICATION_CREDENTIALS` cannot be loaded | Check the credential file or unset the variable to use another ADC source. |
| Project not detected | Set `GOOGLE_CLOUD_PROJECT` or the provider's `vertex_ai.project_id`. |
| Access denied (403) or resource not found (404) | Check the API, billing, IAM permissions, model ID and availability in your project's location. |
| Quota exceeded or resource exhausted (429) | Check the project's model quota for the selected location. If capacity is temporarily limited, retry later. |
